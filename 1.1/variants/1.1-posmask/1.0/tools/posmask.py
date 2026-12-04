#!/usr/bin/env python3
"""1.1 POSMASK (variant 1.1-posmask, user direction 12-04, orchestrator design): a causal test of WHERE an existing edit has
to write. Ledger kind check; no training, no new edit. Built on 1.1-gatestack's gate_stack.py (imported unchanged): the
session records and checks (load_any) and the same install paths as the stacking and cross-interference tools (rank-1
plain: EvalTarget.set_stack, the bfloat16 weight write; rank-1 gated: v9gate_install hooks; LoRA:
lora_merge_check.MergeSession._ev_weights, the baseline_lora hooks).

The edit stays as it is; what it adds to the residual stream is masked by position. Every module the edit writes through
(rank-1: the 34 down_proj; LoRA: the 238 adapter modules) gets one more forward hook, registered AFTER the edit's own hooks
(re-registered after every install: the session's _ev_weights is wrapped), that keeps the edited output where the mask is
1 and puts back the ORIGINAL module output F.linear(x, W_original) where it is 0 (torch.where: exact both ways; x = the
module's input in the edited forward, so only the write at that position is removed, not what earlier positions changed).
Conditions (per item of the session's test set, graded by write_tool.Session.grade_test as it is, test batch 8, the
episode's order; the masks follow each row's left padding inside NativeTarget.generate):
  M0  no position masked (hooks on, all 1): must give exactly the answers of the unmasked edit (NOHOOK below).
  M1  write allowed only in the rule conversation: the session's test TARGET items, prompt and generated positions; 0
      everywhere else (control items, and every forward outside the test generation: WikiText, MMLU, the controls'
      first-token KL).
  M2  target items, the prompt's FORMAT positions only (C1 as registered: the 4 chat-template tokens before the user text,
      <bos> <start_of_turn> user \n, and the 5 after it, <end_of_turn> \n <start_of_turn> model \n, the last = the
      boundary; checked token by token on every prompt, refused otherwise); 0 elsewhere.
  M3  target items, the prompt's CONTENT positions only (the prompt positions that are not format).
  M4  target items, the GENERATED positions only (every decode step: the forward that reads a generated token; the
      boundary is a prompt position, so the first answer token is predicted without the edit).
  M5  target items, format + generated.
  MZ  check: 0 everywhere: must give exactly the original model's answers.
  NOHOOK  check: the edit with no mask hook (the stacking tools' solo grading), compared with M0 and with the record.
Measured per condition: test target success, gain, control kept and reward (task.reward against the original answers),
by group; the retention of the target success and of the gain against M0; all answers (answers.jsonl). Controls are
written by condition but are the original answers by construction outside M0 / NOHOOK (reported, not a finding).
General text per session, edit installed: WikiText-103 test 49 x 1024 windows (general_eval's windows) and MMLU 500
(general_eval's 5-shot items) under M0 (the edit's own change) and M1 (mask 0 there: must equal the unedited model
exactly; a regression check, by construction), plus --ood module:function (the gate_stack slot) under the same two.
Checks: NOHOOK == M0 (every answer), MZ == the original answers, M1 general == base (perplexity, every window NLL, every
MMLU log-probability), restore after every session (down_proj weights, no gate / LoRA / mask hook; LoRA: the hooked
modules' weight checksums), the record (rank-1 exact; LoRA within one test item, gate_stack's rule, both written).
Note: a masked position keeps its original module output, but its input x carries what allowed earlier positions wrote
(attention): the direct write is removed there, not the indirect effect.
FLOPs: 2 x parameters x target tokens (progress counter) + the masked recomputation (upper bound): tokens x 2 x sum over
hooked modules of d_in d_out.

  run.py --run-id 1.1_POSMASK_<arm>_<task> --job 1.0/tools/posmask.py --experiment 1.1_POSMASK --kind check
         -- --arm v9|v9lmkl|v9gatec|lora2 --pairs task:episode:seed[,...]
  posmask.py --plan --arm <arm> [--pairs ...]   (no model: records, tasks, roles; dry run)
  posmask.py --selftest                         (CPU toy)
  posmask.py --path-check --arm all             (CPU, no model: every arm x pair, records -> tasks -> prompts -> roles ->
                                                 the masks of every generation batch under every condition)
Memory: model ~9.8 GiB + generation (test batch 8 x <= 600 tokens) + MMLU / WikiText window logits (~0.6 GiB); expected
<= ~14 GiB; --gpu-cap-gib 30.
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import gate_stack as GS                                                        # noqa: E402  (1.1-gatestack, unchanged)
import v9gate_install as G                                                     # noqa: E402

TOOL, VERSION = "posmask", "posmask-1"
ARMS_OK = ("v9", "v9lmkl", "v9gatec", "lora2")
RS_PAIRS = ["output_code_remapping:15:100", "output_code_remapping:12:101", "terminology_preference:8:100",
            "terminology_preference:0:101", "default_response_language:12:100", "default_response_language:6:101",
            "factual_update:0:100", "ifeval_end_checker:6:100", "ifeval_end_checker:7:101",
            "ifeval_keywords_existence:6:100", "ifeval_keywords_existence:7:101", "ifeval_no_comma:6:100",
            "ifeval_no_comma:7:101", "ifeval_quotation:6:100", "ifeval_quotation:7:101",
            "ifeval_response_language_de:6:100", "ifeval_response_language_de:7:101", "ifeval_title:6:100",
            "ifeval_title:7:101"]
# condition: (target items: format, content, generated), control items and every other forward
CONDITIONS = {"M0": ((1, 1, 1), 1), "M1": ((1, 1, 1), 0), "M2": ((1, 0, 0), 0), "M3": ((0, 1, 0), 0),
              "M4": ((0, 0, 1), 0), "M5": ((1, 0, 1), 0), "MZ": ((0, 0, 0), 0)}
ORDER = ("NOHOOK", "M0", "M1", "M2", "M3", "M4", "M5", "MZ")


def log(msg):
    print(f"[posmask {C.now_kst()}] {msg}", flush=True)


def rnd(x, n=6):
    return None if x is None else round(float(x), n)


def roles_of(ids):
    """mech_tool.roles_of (copied): (P, S) = the longest common token prefix / suffix, S >= 1, P + S <= the shortest"""
    n_min = min(len(x) for x in ids)
    P = 0
    while P < n_min and all(x[P] == ids[0][P] for x in ids):
        P += 1
    S = 0
    while S < n_min and all(x[-1 - S] == ids[0][-1 - S] for x in ids):
        S += 1
    S = max(S, 1)
    P = max(0, min(P, n_min - S))
    return P, S


TEMPLATE_PREFIX = ["<bos>", "<start_of_turn>", "user", "\n"]                     # registered: format = these 4 + 5
TEMPLATE_SUFFIX = ["<end_of_turn>", "\n", "<start_of_turn>", "model", "\n"]      # (suffix role 0 = the boundary)


def template_roles(pids, tok):
    """(P, S) = (4, 5), the registered chat-template tokens; every prompt must start with TEMPLATE_PREFIX and end with
    TEMPLATE_SUFFIX exactly (refused otherwise). Also returns roles_seen = mech_tool.roles_of's common prefix / suffix of
    these prompts (longer when the prompts share content; recorded, not used)."""
    for n, ids in enumerate(pids):
        if tok.convert_ids_to_tokens(list(ids[:4])) != TEMPLATE_PREFIX or \
                tok.convert_ids_to_tokens(list(ids[-5:])) != TEMPLATE_SUFFIX:
            raise RuntimeError(f"prompt {n}: the chat-template tokens are not {TEMPLATE_PREFIX} ... {TEMPLATE_SUFFIX}")
    P0, S0 = roles_of(pids)
    return 4, 5, {"P": P0, "S": S0}


def prompt_mask(rows, W, P, S, cond, device):
    """[B, W] bool for a left-padded prompt pass: rows = [(is_target, prompt length)]; a target row is 1 at its format
    positions ([W - L, W - L + P) and [W - S, W)) when cond allows format and at its content positions when cond allows
    content; a control row is cond's control value at its prompt positions; padding 0"""
    if cond == "M0":                                     # nothing masked, padding included (the hook then does nothing)
        return torch.ones(len(rows), W, dtype=torch.bool, device=device)
    (f_ok, c_ok, _), ctl = CONDITIONS[cond]
    pos = torch.arange(W, device=device)
    out = torch.zeros(len(rows), W, dtype=torch.bool, device=device)
    for r, (tgt, L) in enumerate(rows):
        inside = pos >= W - L
        fmt = inside & ((pos < W - L + P) | (pos >= W - S))
        if tgt:
            out[r] = (fmt & bool(f_ok)) | (inside & ~fmt & bool(c_ok))
        else:
            out[r] = inside & bool(ctl)
    return out


def gen_mask(rows, cond, device):
    (_, _, g_ok), ctl = CONDITIONS[cond]
    return torch.tensor([bool(g_ok) if tgt else bool(ctl) for tgt, _ in rows], device=device)[:, None]


class Masker:
    """the position mask on the edit's writes. mods = [(module, original weight)]; attach() registers one forward hook per
    module (call it after every install, so it runs after the edit's own hooks); detach() removes them. The embedding
    pre-hook (registered once) sets `cur` for the forwards of a NativeTarget.generate call whose rows were announced by
    begin(rows) (left-padded prompt pass, then decode steps); any other forward uses `default`. Counts masked
    recomputations (tokens x modules) for the FLOPs."""

    def __init__(self, embed, mods, P, S):
        self.mods, self.P, self.S = mods, P, S
        self.handles, self.cond, self.rows, self.cur, self.default = [], None, None, None, True
        self.recomputed_tokens = 0
        embed.register_forward_pre_hook(self._pre, with_kwargs=True)

    def _pre(self, mod, args, kwargs):
        if self.cond is None:
            self.cur = None
            return None
        ids = args[0] if args else kwargs.get("input")
        if self.rows is None:
            self.cur = None
        elif ids.shape[1] > 1:
            want = (len(self.rows), max(L for _, L in self.rows))
            if tuple(ids.shape) != want:
                raise RuntimeError(f"prompt pass of shape {tuple(ids.shape)}, rows announced {want}")
            self.cur = prompt_mask(self.rows, ids.shape[1], self.P, self.S, self.cond, ids.device)
        else:
            if ids.shape[0] != len(self.rows):
                raise RuntimeError(f"decode step of {ids.shape[0]} rows, {len(self.rows)} announced")
            self.cur = gen_mask(self.rows, self.cond, ids.device)
        return None

    def _hook(self, w0):
        def fn(mod, args, out):
            if self.cond is None:
                return None
            m = self.cur
            if m is None:
                if self.default:
                    return None
                self.recomputed_tokens += int(out.shape[0] * out.shape[1]) if out.dim() == 3 else int(out.shape[0])
                return F.linear(args[0], w0, mod.bias)
            if bool(m.all()):
                return None
            self.recomputed_tokens += int(m.numel())
            return torch.where(m[..., None], out, F.linear(args[0], w0, mod.bias))
        return fn

    def attach(self):
        self.detach()
        self.handles = [m.register_forward_hook(self._hook(w0)) for m, w0 in self.mods]

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ---------------------------------------------------------------- --selftest (CPU toy)

def selftest():
    res = {}
    rows = [(True, 6), (False, 3), (True, 2)]            # the prompt pass width = the longest row (as NativeTarget pads)
    W, P, S = 6, 1, 1
    m1 = prompt_mask(rows, W, P, S, "M1", "cpu")
    m2 = prompt_mask(rows, W, P, S, "M2", "cpu")
    m3 = prompt_mask(rows, W, P, S, "M3", "cpu")
    res["mask_M1"] = m1.int().tolist() == [[1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1]]
    res["mask_M2_format"] = m2.int().tolist() == [[1, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1]]
    res["mask_M3_content"] = m3.int().tolist() == [[0, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
    res["mask_M0_all"] = bool(prompt_mask(rows, W, P, S, "M0", "cpu").all())
    res["mask_MZ_none"] = not bool(prompt_mask(rows, W, P, S, "MZ", "cpu").any())
    res["gen_masks"] = (gen_mask(rows, "M4", "cpu")[:, 0].tolist() == [True, False, True] and
                        gen_mask(rows, "M2", "cpu")[:, 0].tolist() == [False, False, False] and
                        gen_mask(rows, "M0", "cpu")[:, 0].tolist() == [True, True, True])
    # Masker on gate_stack's toy target: plain (weight write) and gated (hooks), a stand-in embedding
    emb = torch.nn.Embedding(10, 16)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(3, W, 16, generator=g).to(torch.bfloat16)
    ids_prompt, ids_dec = torch.zeros(3, W, dtype=torch.long), torch.zeros(3, 1, dtype=torch.long)
    for gated in (False, True):
        ev = GS._toy_ev()
        orig = [m(x) for m in ev.down]
        rule = GS._toy_rule(gated)
        ev.set_stack(GS.pairs(GS.entries(rule)))
        edited = [m(x) for m in ev.down]
        mk = Masker(emb, [(m, w0) for m, w0 in zip(ev.down, ev.W0)], P, S)
        mk.attach()
        tag = "gated" if gated else "plain"
        mk.cond, mk.rows = "M0", rows
        emb(ids_prompt)
        res[f"{tag}_M0_equals_edit"] = all(torch.equal(m(x), e) for m, e in zip(ev.down, edited))
        mk.cond = "MZ"
        emb(ids_prompt)
        res[f"{tag}_MZ_equals_original"] = all(torch.equal(m(x), o) for m, o in zip(ev.down, orig))
        mk.cond = "M1"
        emb(ids_prompt)
        got = [m(x) for m in ev.down]
        mm = prompt_mask(rows, W, P, S, "M1", "cpu")
        res[f"{tag}_M1_mixes"] = all(torch.equal(gq, torch.where(mm[..., None], e, o)) for gq, e, o in zip(got, edited, orig))
        mk.rows = None                                   # a forward outside generate: the default (M1: 0)
        mk.default = False
        emb(ids_prompt)
        res[f"{tag}_outside_default_original"] = all(torch.equal(m(x), o) for m, o in zip(ev.down, orig))
        mk.rows, mk.default = rows, True
        mk.cond = "M4"
        emb(ids_dec)
        xd = x[:, :1]
        res[f"{tag}_M4_decode_rows"] = all(torch.equal(m(xd), torch.where(gen_mask(rows, "M4", "cpu")[..., None],
                                                                           e[:, :1], o[:, :1]))
                                           for m, e, o in zip(ev.down, edited, orig))
        if gated:                                        # re-install puts the gate hooks after the mask: re-attach fixes it
            ev.set_stack(GS.pairs(GS.entries(rule)))
            mk.cond = "MZ"
            emb(ids_prompt)
            res["gated_reinstall_without_reattach_breaks_mask"] = not all(torch.equal(m(x), o) for m, o in zip(ev.down, orig))
            mk.attach()
            emb(ids_prompt)
            res["gated_reattach_fixes"] = all(torch.equal(m(x), o) for m, o in zip(ev.down, orig))
        mk.cond = None
        mk.detach()
        ev.set_stack([])
        res[f"{tag}_restore"] = (not mk.handles and not ev._gate_layers and
                                 all(torch.equal(m.weight, w0) for m, w0 in zip(ev.down, ev.W0)) and
                                 all(torch.equal(m(x), o) for m, o in zip(ev.down, orig)))
    # template roles (the real tokenizer when the cache has it) and the announced-shape checks
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(C.target_snapshot())
        nl = types.SimpleNamespace(tokenizer=tok)
        pa = [C._prompt_ids_v5(nl, q) for q in ("Name a color.", "Name a color. Then a fruit.")]
        P_, S2, seen = template_roles(pa, tok)
        res["template_roles"] = (P_, S2) == (4, 5) and seen["P"] >= 4 and seen["S"] >= 5
        try:
            template_roles([list(pa[0][1:])], tok)
            res["template_refuses_other"] = False
        except RuntimeError:
            res["template_refuses_other"] = True
    except OSError as ex:
        res["template_skipped"] = f"{type(ex).__name__}: {ex}"[:200]
    mk = Masker(torch.nn.Embedding(10, 4), [], 1, 1)
    mk.cond, mk.rows = "M1", [(True, 5), (False, 3)]
    for shape, name in (((2, 5), "prompt_ok"), ((2, 6), "prompt_bad"), ((2, 1), "decode_ok"), ((3, 1), "decode_bad")):
        try:
            mk._pre(None, (torch.zeros(shape, dtype=torch.long),), {})
            res[f"shape_{name}"] = name.endswith("ok")
        except RuntimeError:
            res[f"shape_{name}"] = name.endswith("bad")
    res["all_ok"] = all(v for v in res.values() if isinstance(v, bool))
    print(json.dumps(res, indent=1))
    return 0 if res["all_ok"] else 1


# ---------------------------------------------------------------- --path-check (CPU, no model)

def path_check(arms, keys):
    """main's own path without the model for every arm x pair: load_any, the task (task_id), the test items, prompt ids
    (the real tokenizer), roles, the prompt -> (target, length) map (one text, one group), and the masks of every
    generation batch (tool.yaml test batch, the episode's order, left padding) under every condition"""
    import tasks as T
    import run_1_1_auto as A
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.target_snapshot())
    nt_like = types.SimpleNamespace(tokenizer=tok)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    rows_out, bad = [], []
    for arm in arms:
        for k in keys:
            tag = f"{arm}/{k}"
            try:
                s0 = GS.load_any(arm, k, "s1")
                task = T.make_task({"source": A.source_of(s0["task"]), "family": s0["task"], "split": s0["split"],
                                    "episode_seed": int(s0["episode"])}, tcfg["items"])
                if task.task_id != s0["episode_id"]:
                    raise RuntimeError(f"task_id {task.task_id} != {s0['episode_id']}")
                items = task.items("test")
                tgt = {it["id"] for it in task.test[task.target_group]}
                if not tgt or len(tgt) == len(items):
                    raise RuntimeError(f"targets {len(tgt)} of {len(items)} items")
                pids = {it["id"]: C._prompt_ids_v5(nt_like, it["prompt"]) for it in items}
                P, S_, seen = template_roles(list(pids.values()), tok)
                info = {}
                for it in items:
                    v = (it["id"] in tgt, len(pids[it["id"]]))
                    if it["prompt"] in info and info[it["prompt"]] != v:
                        raise RuntimeError("one prompt text is both a target and a control item")
                    info[it["prompt"]] = v
                bsz = tcfg["eval"]["test_batch"]
                n_t = {c: 0 for c in CONDITIONS}
                for b0 in range(0, len(items), bsz):
                    rows = [info[it["prompt"]] for it in items[b0:b0 + bsz]]
                    W = max(L for _, L in rows)
                    for c in CONDITIONS:
                        pm, gm = prompt_mask(rows, W, P, S_, c, "cpu"), gen_mask(rows, c, "cpu")
                        if pm.shape != (len(rows), W) or gm.shape != (len(rows), 1):
                            raise RuntimeError(f"{c}: mask shapes {tuple(pm.shape)} {tuple(gm.shape)}")
                        for r, (is_t, L) in enumerate(rows):
                            if not is_t and c not in ("M0",) and (bool(pm[r].any()) or bool(gm[r].any())):
                                raise RuntimeError(f"{c}: a control row is not 0")
                            if is_t:
                                n_t[c] += int(pm[r].sum())
                if not (n_t["M0"] > 0 and n_t["MZ"] == 0 and n_t["M1"] == n_t["M2"] + n_t["M3"] and
                        n_t["M5"] == n_t["M2"] and n_t["M4"] == 0):
                    raise RuntimeError(f"target prompt positions per condition {n_t}")
                rows_out.append({"case": tag, "items": len(items), "targets": len(tgt), "roles": [P, S_], "roles_seen": seen,
                                 "prefix": tok.convert_ids_to_tokens(next(iter(pids.values()))[:P]),
                                 "suffix": tok.convert_ids_to_tokens(next(iter(pids.values()))[-S_:]),
                                 "target_prompt_positions": n_t})
            except Exception as ex:                                    # noqa: BLE001
                bad.append(f"{tag}: {type(ex).__name__}: {ex}")
    roles = sorted({(r["roles_seen"]["P"], r["roles_seen"]["S"]) for r in rows_out})
    out = {"tool": TOOL, "mode": "path-check", "cases": len(rows_out) + len(bad), "ok": len(rows_out), "bad": bad,
           "roles_seen": roles, "rows": rows_out}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if not bad else 1


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir")
    ap.add_argument("--config")                                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--path-check", action="store_true", help="CPU: records, tasks, prompts, roles, masks for every pair")
    ap.add_argument("--arm", default="v9")
    ap.add_argument("--pairs", default=",".join(RS_PAIRS))
    ap.add_argument("--conditions", default=",".join(ORDER))
    ap.add_argument("--no-general", action="store_true", help="skip WikiText / MMLU")
    ap.add_argument("--ood", default="", help="module:function, called under M0 and M1 (gate_stack's slot)")
    ap.add_argument("--gpu-cap-gib", type=float, default=30.0)
    args = ap.parse_args([x for x in sys.argv[1:] if x != "--"])
    if args.selftest:
        return selftest()
    if args.path_check:
        return path_check(list(ARMS_OK) if args.arm == "all" else [a for a in args.arm.split(",") if a],
                          [k.strip() for k in args.pairs.split(",") if k.strip()])
    if args.arm not in ARMS_OK:
        sys.exit(f"refused: --arm {args.arm!r} (one of {ARMS_OK})")
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if any(c not in ORDER for c in conds) or "M0" not in conds:
        sys.exit(f"refused: --conditions {conds} (of {ORDER}, M0 required)")
    conds = [c for c in ORDER if c in conds]
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    keys = [k.strip() for k in args.pairs.split(",") if k.strip()]
    if smoke:
        keys = keys[:1]
    import tasks as T
    import run_1_1_auto as A
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    recs, problems = {}, []
    for k in keys:
        try:
            recs[k] = GS.load_any(args.arm, k, "s1")
        except Exception as ex:                                        # noqa: BLE001
            problems.append(f"{k}: {type(ex).__name__}: {ex}")
    tasks = {}
    for k in keys:
        if k not in recs:
            continue
        s0 = recs[k]
        task = T.make_task({"source": A.source_of(s0["task"]), "family": s0["task"], "split": s0["split"],
                            "episode_seed": int(s0["episode"])}, tcfg["items"])
        if task.task_id != s0["episode_id"]:
            problems.append(f"{k}: task_id {task.task_id} != {s0['episode_id']}")
        tasks[k] = task
    if args.plan:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(C.target_snapshot())
        out = {"tool": TOOL, "mode": "plan", "arm": args.arm, "arm_cfg": GS.ARMS[args.arm], "conditions": conds,
               "condition_rule": {c: {"targets": dict(zip(("format", "content", "generated"), CONDITIONS[c][0])),
                                      "controls_and_other_forwards": CONDITIONS[c][1]} for c in conds if c in CONDITIONS},
               "problems": problems, "sessions": {}}
        for k, task in tasks.items():
            items = task.items("test")
            ids = [C._prompt_ids_v5(types.SimpleNamespace(tokenizer=tok), it["prompt"]) for it in items]
            P, S, seen = template_roles(ids, tok)
            out["sessions"][k] = GS.rec_row(recs[k]) | {
                "test_items": {g: len(task.test[g]) for g in task.groups}, "target_group": task.target_group,
                "roles": {"P": P, "S": S, "roles_seen": seen, "prefix": tok.convert_ids_to_tokens(ids[0][:P]),
                          "suffix": tok.convert_ids_to_tokens(ids[0][len(ids[0]) - S:])},
                "gradings": len(conds), "generations": len(conds) * len(items)}
        out["memory_plan_gib"] = {"model_bf16": 9.8, "generation": "<= 2", "general_eval_window": 0.6, "expected_peak": "<= 14",
                                  "cap": args.gpu_cap_gib, "launcher_size": 20}
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0 if not problems else 1
    if problems:
        sys.exit("refused: " + "; ".join(problems)[:3000])
    if not args.run_dir:
        sys.exit("refused: --run-dir is required")
    import stack_check as S
    import write_tool as W
    import regmean_check as R
    import general_eval as GE
    out_dir = S.project_path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    lora = GS.kind_of(args.arm) == "lora"
    BL = LM = None
    if lora:
        import baseline_lora as BL
        import lora_merge_check as LM
    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out_dir / "progress.json")
    C.apply_gpu_cap(log)
    prog.update(stage="load", n=len(keys) + 1, k=0, errors=0, last_progress_at=C.now_kst())
    models = S.EvalModels(prog, W)
    ev = models.ev
    G.make_gate_aware(ev, ev.down, "ev")
    nt, dev = ev.nt, ev.nt.device
    n_params_loaded = int(sum(p.numel() for p in nt.model.parameters()))       # vision tower included: an upper bound
    n_params = int((C.read_json(C.V / "ops" / "model_params.json", {}) or {}).get(C.TARGET_ID, {}).get("lm_params_total")
                   or 3880263168)                                            # the other tools' basis
    if lora:
        LM.DENSE.bind(ev)
        mods = [(m, m.weight) for _, _, m in BL.lora_modules(ev.layers)]   # the hooks never change these weights
    else:
        mods = list(zip(ev.down, ev.W0))
    for m, w0 in mods:
        if not torch.equal(m.weight, w0):
            sys.exit("refused: the target does not start at the original weights")

    def checksum():
        """LoRA arm: float64 sum and absolute sum of every hooked module's weight (no copy is kept)"""
        with torch.no_grad():
            return [(float(m.weight.double().sum()), float(m.weight.double().abs().sum())) for m, _ in mods]
    ck0 = checksum() if lora else None
    mod_flops = sum(2 * int(w0.shape[0]) * int(w0.shape[1]) for _, w0 in mods)
    masker = Masker(nt.model.get_input_embeddings(), mods, 0, 1)
    if args.gpu_cap_gib and torch.cuda.is_available():
        frac = min(0.5, args.gpu_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    budget = dict(tcfg["budget"])

    # nt.generate announces its rows to the masker and records the texts in order (the wrap is removed at the end)
    gen_orig = nt.generate
    state = {"info": None, "texts": None}

    def gen_wrap(prompts, max_new, seeds):
        info = state["info"]
        if info is not None and masker.cond is not None:
            rows = []
            for p in prompts:
                if p not in info:
                    raise RuntimeError("a generated prompt is not a test item of the session")
                rows.append(info[p])
            masker.rows = rows
        try:
            res = gen_orig(prompts, max_new, seeds)
        finally:
            masker.rows = None
        if state["texts"] is not None:
            state["texts"] += [r["text"] for r in res]
        return res
    nt.generate = gen_wrap

    def restored():
        ok = all(torch.equal(m.weight, w0) for m, w0 in zip(ev.down, ev.W0)) and not getattr(ev, "_gate_layers", set()) \
            and not getattr(ev, "_gate_handles", []) and not masker.handles
        if lora:
            ok = ok and not BL._HOOKS["ev"] and LM.DENSE.restored() and checksum() == ck0
        return ok

    # general text: the unedited model once
    gctx = base_gen = None
    if not args.no_general:
        gctx = GE.Ctx(ev, prog, dict(GE.DEFAULTS))
        t0 = time.time()
        base_gen = {"ppl": gctx.eval_ppl(), "mmlu": gctx.eval_mmlu()}
        log(f"base: perplexity {base_gen['ppl']['ppl']!r}, MMLU {base_gen['mmlu']['n_correct']}/{base_gen['mmlu']['n']} "
            f"({time.time() - t0:.0f} s)")
    ood_fn = None
    if args.ood:
        import importlib
        mname, fname = args.ood.split(":")
        ood_fn = getattr(importlib.import_module(mname), fname)
    ood_base = ood_fn(ev=ev, prog=prog, log=log, arm=args.arm, bundle=None, rules=keys) if ood_fn else None

    results, warnings = {}, []
    if resume and (out_dir / "posmask_partial.json").exists():
        results = (C.read_json(out_dir / "posmask_partial.json") or {}).get("sessions") or {}
    ans_path = out_dir / "answers.jsonl"
    for kn, k in enumerate(keys):
        if k in results and results[k].get("status") == "ok":
            continue
        t1 = time.time()
        s0, task = recs[k], tasks[k]
        sess_cls = LM.MergeSession if lora else W.Session
        sess = sess_cls(models, tcfg, task, int(s0["seed"]), budget, log=lambda m, k=k: log(f"[{k}] {m}"))
        if lora:
            s0["weights"] = {kk: (x.to(dev), y.to(dev)) for kk, (x, y) in s0["weights"].items()}
            ents = LM.solo_entry(s0)
        else:
            ents = GS.entries(s0)
        items = task.items("test")
        tgt_ids = {it["id"] for it in task.test[task.target_group]}
        pids = {it["id"]: list(nt._prompt_ids(it["prompt"])) for it in items}
        P, S_, seen = template_roles(list(pids.values()), nt.tokenizer)
        masker.P, masker.S = P, S_
        info = {}
        for it in items:
            v = (it["id"] in tgt_ids, len(pids[it["id"]]))
            if it["prompt"] in info and info[it["prompt"]] != v:
                raise RuntimeError(f"{k}: one prompt text is both a target and a control item")
            info[it["prompt"]] = v
        base = sess._original_answers("test", items, None)          # the original answers, before any hook
        ev_orig = sess._ev_weights

        def ew(stack, ev_orig=ev_orig):                               # the mask hooks after the edit's own hooks
            ev_orig(stack)
            if masker.cond is not None:
                masker.attach()
        sess._ev_weights = ew
        srec = {"key": k, "entry": s0["entry"], "session": GS.rec_row(s0), "roles": {
            "P": P, "S": S_, "roles_seen": seen, "prefix": nt.tokenizer.convert_ids_to_tokens(next(iter(pids.values()))[:P]),
            "suffix": nt.tokenizer.convert_ids_to_tokens(next(iter(pids.values()))[-S_:]),
            "rule": "format = the registered chat-template tokens: the first 4 (<bos> <start_of_turn> user \\n) and the "
                    "last 5 (<end_of_turn> \\n <start_of_turn> model \\n; the last = the boundary) of every prompt, checked "
                    "token by token; roles_seen = the common prefix / suffix lengths of the prompts (recorded only); "
                    "content = the other prompt positions; generated = every decode step"}, "n_items": len(items), "n_targets": len(tgt_ids), "by_condition": {}}
        answers = {}
        try:
            for c in conds:
                masker.cond = None if c == "NOHOOK" else c
                masker.default = bool(CONDITIONS[c][1]) if c != "NOHOOK" else True
                state["info"], state["texts"] = info, []
                masker.detach()
                tc = time.time()
                t = R.test_eval(sess, ents)
                texts = state["texts"]
                state["info"], state["texts"] = None, None
                if len(texts) != len(items):
                    raise RuntimeError(f"{c}: {len(texts)} generated answers for {len(items)} items")
                answers[c] = dict(zip([it["id"] for it in items], texts))
                d = t["test_detail"]
                srec["by_condition"][c] = {
                    "test_reward": t["test_reward"], "target_success": t["test_target_success"],
                    "control_kept": t["test_control_kept"], "gain": d.get("gain"), "by_group": d.get("by_group"),
                    "control_next_token_kl": t.get("control_next_token_kl"), "seconds": round(time.time() - tc, 1),
                    "answers_equal_original": sum(answers[c][i] == base[i] for i in answers[c]),
                    "targets_equal_original": sum(answers[c][i] == base[i] for i in tgt_ids)}
                if c == "NOHOOK":
                    srec["record_comparison"] = R.compare_test(s0["result"], t)
                masker.cond = None
                masker.detach()
                for it in items:
                    S.append_jsonl(ans_path, {"session": k, "condition": c, "item": it["id"],
                                              "group": "targets" if it["id"] in tgt_ids else "controls",
                                              "answer": answers[c][it["id"]]})
                log(f"{k} {c}: target success {rnd(t['test_target_success'], 4)}, reward {rnd(t['test_reward'], 4)}, "
                    f"answers equal to the original {srec['by_condition'][c]['answers_equal_original']}/{len(items)}")
            bc = srec["by_condition"]
            m0 = bc["M0"]
            for c in conds:
                r = bc[c]
                r["target_success_vs_M0"] = (rnd(r["target_success"] / m0["target_success"], 6)
                                             if m0["target_success"] else None)
                r["gain_vs_M0"] = rnd(r["gain"] / m0["gain"], 6) if (m0.get("gain") and r.get("gain") is not None) else None
                r["target_success_minus_base"] = rnd(r["target_success"] - (bc["MZ"]["target_success"] if "MZ" in bc else 0.0), 6) \
                    if "MZ" in bc else None
            ck = {}
            if "NOHOOK" in answers:
                ck["M0_equals_NOHOOK"] = answers["M0"] == answers["NOHOOK"]
                rc = srec["record_comparison"]
                ic = GS.items_changed(rc)
                srec["record_match"] = {"exact": bool(rc.get("match")), "items_changed": ic,
                                        "within_one_item": ic is not None and ic <= 1,
                                        "rule": "gate_stack's: exact for the rank-1 arms; LoRA (float16 A, B in edits.npz) "
                                                "within one test item"}
                if lora:
                    ck["NOHOOK_record_within_one_item"] = srec["record_match"]["within_one_item"]
                else:
                    ck["NOHOOK_matches_record"] = srec["record_match"]["exact"]
            if "MZ" in answers:
                ck["MZ_equals_original"] = all(answers["MZ"][i] == base[i] for i in answers["MZ"])
            if "M1" in answers:                                       # by construction: M1 keeps every target position
                ck["M1_targets_equal_M0"] = all(answers["M1"][i] == answers["M0"][i] for i in tgt_ids)
            for c in conds:
                if c not in ("M0", "NOHOOK"):
                    ck[f"{c}_controls_original"] = all(answers[c][i] == base[i] for i in answers[c] if i not in tgt_ids)
            # general text and OOD, edit installed: M0 (the edit's change) and M1 (0 there: must equal the base)
            if gctx is not None or ood_fn is not None:
                gen_rec = {}
                for c in ("M0", "M1"):
                    masker.cond, masker.default = c, bool(CONDITIONS[c][1])
                    masker.detach()
                    sess._ev_weights(ents)
                    g_ = {}
                    if gctx is not None:
                        g_["ppl"], g_["mmlu"] = gctx.eval_ppl(), gctx.eval_mmlu()
                        g_["compare_vs_base"] = GE.compare(base_gen, {"ppl": g_["ppl"], "mmlu": g_["mmlu"]})
                    if ood_fn is not None:
                        g_["ood"] = ood_fn(ev=ev, prog=prog, log=log, arm=args.arm, bundle=None, rules=[k])
                    masker.cond = None
                    masker.detach()
                    sess._ev_weights([])
                    gen_rec[c] = g_
                if gctx is not None:
                    m1 = gen_rec["M1"]
                    ck["M1_general_equals_base"] = (m1["ppl"]["window_nll"] == base_gen["ppl"]["window_nll"] and
                                                    m1["ppl"]["ppl"] == base_gen["ppl"]["ppl"] and
                                                    m1["mmlu"]["lp4"] == base_gen["mmlu"]["lp4"])
                    srec["general"] = {c: {"ppl": gen_rec[c]["ppl"]["ppl"], "mmlu_correct": gen_rec[c]["mmlu"]["n_correct"],
                                           "compare_vs_base": gen_rec[c]["compare_vs_base"]} for c in gen_rec}
                if ood_fn is not None:
                    srec["ood"] = {c: gen_rec[c].get("ood") for c in gen_rec} | {"base": ood_base}
            sess._ev_weights = ev_orig
            sess._ev_weights([])
            ck["restored"] = restored()
            srec["checks"] = ck
            srec["status"] = "ok"
            bad = [n for n, v in ck.items() if v is False]
            if bad:
                warnings.append(f"{k}: checks failed {bad}")
        except Exception as ex:                                        # noqa: BLE001
            import traceback
            srec.update(status="error", error=f"{type(ex).__name__}: {ex}", traceback=traceback.format_exc()[-3000:])
            warnings.append(f"{k}: {srec['error']}")
            log(f"{k} FAILED: {srec['error']}")
            masker.cond = None
            masker.detach()
            state["info"], state["texts"] = None, None
            sess._ev_weights = ev_orig
            sess._ev_weights([])
            if not restored():
                results[k] = srec
                break
        srec["seconds"] = round(time.time() - t1, 1)
        results[k] = srec
        models.cache.clear()
        C.write_json(out_dir / "posmask_partial.json", {"sessions": results, "partial": True})
        prog.update(stage=k, k=kn + 1, errors=len(warnings), last_progress_at=C.now_kst())
    del nt.generate                                                   # the instance wrap removed (class method back)

    # summary over sessions: mean target-success retention vs M0 per condition
    ok = [r for r in results.values() if r.get("status") == "ok"]
    summ = {}
    for c in conds:
        xs = [r["by_condition"][c]["target_success_vs_M0"] for r in ok if r["by_condition"][c].get("target_success_vs_M0") is not None]
        gs = [r["by_condition"][c]["gain_vs_M0"] for r in ok if r["by_condition"][c].get("gain_vs_M0") is not None]
        summ[c] = {"n_sessions": len(xs), "target_success_vs_M0_mean": rnd(sum(xs) / len(xs)) if xs else None,
                   "target_success_vs_M0_median": rnd(sorted(xs)[len(xs) // 2]) if xs else None,
                   "gain_vs_M0_mean": rnd(sum(gs) / len(gs)) if gs else None,
                   "target_success_mean": rnd(sum(r["by_condition"][c]["target_success"] for r in ok) / len(ok)) if ok else None}
    st = prog.state
    tin, tout = int(st.get("target_tokens_in") or 0), int(st.get("target_tokens_out") or 0)
    fl = {"target_params": n_params, "target_params_basis": "lm_params_total (1.0/ops/model_params.json), the other tools' basis",
          "target_tokens_in": tin, "target_tokens_out": tout, "target_forward": 2 * n_params * (tin + tout),
          "target_forward_upper_bound_loaded_model": 2 * n_params_loaded * (tin + tout),
          "loaded_model_params": n_params_loaded,
          "mask_recompute_upper_bound": int(masker.recomputed_tokens) * mod_flops // len(mods),
          "formula": "target_forward = 2 x lm_params_total x target tokens (gradings, original answers, general text); the "
                     "loaded model's count (vision tower included) is the upper bound beside; mask_recompute = masked "
                     "module calls x tokens x 2 d_in d_out (averaged over the hooked modules)"}
    fl["total"] = fl["target_forward"] + fl["mask_recompute_upper_bound"]
    rec = {"tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "device": torch.cuda.get_device_name(0),
           "script_sha256": C.sha256_file(Path(__file__).resolve()), "smoke": smoke,
           "args": {k: getattr(args, k) for k in vars(args)}, "arm": args.arm, "arm_cfg": GS.ARMS[args.arm],
           "conditions": {c: ({"targets": dict(zip(("format", "content", "generated"), CONDITIONS[c][0])),
                               "controls_and_other_forwards": CONDITIONS[c][1]} if c in CONDITIONS else "no mask hook")
                          for c in conds},
           "hooked_modules": len(mods), "general_base": ({"ppl": base_gen["ppl"]["ppl"], "mmlu_correct": base_gen["mmlu"]["n_correct"]}
                                                          if base_gen else None),
           "notes": ["A masked position keeps its ORIGINAL module output, but its input x already carries what the allowed "
                     "positions before it wrote (through attention): only the direct write there is removed, not the indirect "
                     "effect of earlier allowed writes (independent review, 12-04).",
                     "M1 keeps every target-item position, so its target answers equal M0's and its general text equals the "
                     "base by construction (checks, not findings); the contrasts are M2 / M3 / M4 / M5 vs M0."],
           "sessions": results, "summary": summ, "warnings": warnings, "flops": fl,
           "max_memory_allocated_gib": R.mem_now(), "gpu_hours": round((time.time() - t_start) / 3600, 4)}
    C.write_json(out_dir / "result.json", rec)
    (out_dir / "posmask_partial.json").unlink(missing_ok=True)
    prog.update(stage="done", k=len(keys) + 1, errors=len(warnings), last_progress_at=C.now_kst())
    log(f"done: {json.dumps({c: summ[c]['target_success_vs_M0_mean'] for c in conds})}; warnings {warnings}")
    return 1 if warnings else 0


if __name__ == "__main__":
    sys.exit(main())
