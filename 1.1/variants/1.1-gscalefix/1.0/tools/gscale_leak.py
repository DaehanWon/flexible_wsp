#!/usr/bin/env python3
"""1.1 GSLEAK (variant 1.1-gscalefix, orchestrator 12-05 02:3x): the LEAK-SUM diagnostic of a stack of GATED rank-1 edits.
Ledger kind check; no training, no new edit, forward passes only. Pre-registered in
records/results/2026-12-05_1.1_쌓기_고침_계획.md before any result.

Hypothesis tested (not measured before): at GSCALE N = 20 the cheap-gate sum (v9gatec) keeps WikiText perplexity (+1.5 %) but
general_kept falls 1.00 -> 0.08 because every edit's gate stays a little open on CHAT inputs (single-edit OOD: chat 0.075,
wiki 0.025) and N small leaks add up (sum_i g_i ~ N p). Measured per layer l, at every position x (x = that layer's
down_proj input), over the N edits i of the stack (each rule's gated stack entries):
  sum_g      sum_i g_i(x), g_i = sigmoid(k_i . x + b_i)        (layer-mean reported, and per layer)
  others_g   the same without the edits of the rule whose prompt it is (rule prompts only; = sum_g elsewhere)
  own_g      the rule's own edits' gate sum (rule prompts only)
  write      || sum_i scale_i g_i (v_i . x) u_i ||  (float32, before the cast; summed over layers, mean over positions, as
             xinterf's write_norm_layer_sum) and write_others (the same without the own rule's edits)
  max_g      max_i g_i;  n_open05 / n_open01 = #{i : g_i > 0.5 / > 0.1}
Inputs (each its position sets, by INPUT token: the gate at row p reads token p):
  (a) rule prompts = gate_stack's grading items of every rule of the bundle: the test general_controls group (the items
      general_kept is computed on; primary) and the target group, the episode's order, each followed by the ORIGINAL model's
      own greedy answer from the grading path (xinterf.capture_answers: EvalTarget.generate, tool.yaml test batch and max new
      tokens) teacher-forced. Sets: format = the rule's common chat-template token prefix + suffix (xinterf.roles_of), content
      = the other prompt tokens, gen = the answer tokens (the generated positions).
  (b) wiki = ood_eval's WikiText-103 test windows (general_eval's tokens; the first --windows x 1024).
  (c) chat = ood_eval's held-out UltraChat 200k test_sft conversations (Gemma chat template, the same order and roles;
      --windows x 1024 target tokens). Sets by input-token role: format / content (all turns), user_format, user_content,
      assistant_format, assistant_content. v9gatecn trained its chat negatives on train_sft: the overlap of the sessions'
      recorded chat-negative prompt_ids with these conversations is reported (expected 0).
Two modes, every input: installed = the bundle's stack installed exactly as GSCALE's gated arms (v9gate_install hooks, the
gates read the STACKED model's inputs, earlier layers' writes included); probe = nothing installed, the same gates computed on
the ORIGINAL model's inputs (separates the summed leak N p from its amplification through the layers).
Relation to behaviour: per rule, its general_controls others_g / write_others at format / content / gen beside that rule's
stacked general_kept, solo general_kept and retention read from the matching GSCALE run (1.1_GSCALE_<bundle>_<arm>, read only;
its sessions' edits.npz sha256 must equal the ones read here, else the link is dropped and said so); Spearman rank
correlation over the bundle's rules. Per edit (rule): the mean gate over layers at chat format / content and wiki (the held-out
chat gate means asked for v9gatecn: its 0.019 "non-target chat gate" in the records is a training-curve value).
Checks: install (gate hook layers = the edits' layers, no down_proj weight changed), restore after every mode (weights =
original, no hook), probe-mode none-stack sanity (sum_g of the installed and probe modes on the first sequence's first
layer are equal: layer 0's input does not depend on any edit), the per-position sums (format + content + gen counts =
prompt + answer tokens).
FLOPs: 2 x lm_params_total (3,880,263,168, 1.0/ops/model_params.json) x forward tokens (the original answers' generation and
every teacher-forced / window forward, both modes) + statistics upper bound tokens x entries x (4 d_in + 2 d_out) per layer.

  run.py --run-id 1.1_GSLEAK_<bundle>_<arm> --job 1.0/tools/gscale_leak.py --experiment 1.1_GSLEAK --kind check
         -- --arm v9gatec|v9gatecn --bundle-file <gscale_resolved or gscalefix bundle json>
  gscale_leak.py --plan ...     (no model: sessions, link, item counts)
  gscale_leak.py --selftest     (CPU toy: the statistics hook = the formula, own / others split, masks)
Memory: model ~9.8 GiB + one batch (4 x <= ~700 tokens; the decoder's hidden states only, no vocabulary logits) + the
statistics (N x positions floats per layer); expected peak <= ~14 GiB; --gpu-cap-gib 24.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import gate_stack as GS                                                        # noqa: E402  (1.1-gscalefix's)
import v9gate_install as G                                                     # noqa: E402

TOOL, VERSION = "gscale_leak", "gsleak-1"
ARMS_OK = ("v9gatec", "v9gatecn")
MET = ("sum_g", "others_g", "own_g", "write", "write_others", "max_g", "n_open05", "n_open01")
RULE_SETS = ("format", "content", "gen")
CHAT_SETS = ("all", "format", "content", "user_format", "user_content", "assistant_format", "assistant_content")
WIKI_SETS = ("all",)
LM_PARAMS_TOTAL = 3880263168
GROUPS_READ = ("general_controls", "TARGET")          # TARGET = the task's target group


def log(msg):
    print(f"[gsleak {C.now_kst()}] {msg}", flush=True)


def rnd(x, n=6):
    return None if x is None else round(float(x), n)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def spearman(a, b):
    """Spearman rank correlation of paired lists (None pairs dropped; average ranks for ties); None below 3 pairs"""
    pr = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pr) < 3:
        return None

    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2.0
            i = j + 1
        return r
    ra, rb = ranks([x for x, _ in pr]), ranks([y for _, y in pr])
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return None if den == 0 else num / den


# ---------------------------------------------------------------- statistics hooks

class LeakStats:
    """read-only forward hooks on every down_proj. set_stack(entries) packs per layer the stack's gated entries
    (scale, u, v, k, b) with their rule index; begin(masks [B, T] per set, own rule index per row or -1, n_groups, sets)
    starts one forward's accumulation into acc[name] = sums [groups, sets, layers, MET] (float64) and per-entry gate sums
    egs[name] = [sets, layers, n_entries]"""

    def __init__(self, down):
        self.L = len(down)
        self.packed = {}
        self.cur = None
        self.handles = [m.register_forward_hook(self._hook(l)) for l, m in enumerate(down)]

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def set_stack(self, per_layer, dev):
        """per_layer {layer: [(scale, edit, rule index)]}"""
        self.packed = {}
        for l, lst in per_layer.items():
            t = (lambda a: torch.as_tensor(a).float().to(dev))
            self.packed[l] = {"S": torch.tensor([float(sc) for sc, _, _ in lst], device=dev),
                              "U": torch.stack([t(e["u"]) for _, e, _ in lst]),
                              "V": torch.stack([t(e["v"]) for _, e, _ in lst]),
                              "K": torch.stack([t(e["k"]) for _, e, _ in lst]),
                              "B": torch.stack([t(e["b"]).reshape(()) for _, e, _ in lst]),
                              "owner": torch.tensor([r for _, _, r in lst], dtype=torch.long, device=dev)}

    def begin(self, acc, egs, masks, own, sets):
        self.cur = {"acc": acc, "egs": egs, "masks": masks, "own": own, "sets": sets}

    def end(self):
        self.cur = None

    def _hook(self, l):
        def fn(mod, args, out):
            if self.cur is None or l not in self.packed:
                return None
            P = self.packed[l]
            x = args[0].float()                                   # [B, T, d_in]
            per_pos, g = position_metrics(x, P, self.cur["own"])
            acc, egs = self.cur["acc"], self.cur["egs"]
            own = self.cur["own"]
            rows = torch.clamp(own, min=0)
            for si, s in enumerate(self.cur["sets"]):
                m = self.cur["masks"][s].to(per_pos.dtype)        # [B, T]
                v = (per_pos * m[..., None]).sum(1).double()      # [B, M]
                acc[:, si, l, :].index_add_(0, rows, v)
                if egs is not None:
                    egs[si, l, :g.shape[-1]] += (g * m[..., None]).sum((0, 1)).double()
            return None
        return fn


def position_metrics(x, P, own):
    """x [B, T, d_in] float32, packed layer P, own [B] (rule index or -1) -> per-position metrics [B, T, len(MET)], gates"""
    z = x @ P["K"].T + P["B"]                                     # [B, T, n]
    g = torch.sigmoid(z)
    coef = g * P["S"] * (x @ P["V"].T)                            # [B, T, n]
    is_own = (P["owner"][None, :] == own[:, None]).to(g.dtype)[:, None, :]   # [B, 1, n]
    w_all = coef @ P["U"]
    w_oth = (coef * (1.0 - is_own)) @ P["U"]
    sum_g = g.sum(-1)
    own_g = (g * is_own).sum(-1)
    met = torch.stack([sum_g, sum_g - own_g, own_g, w_all.norm(dim=-1), w_oth.norm(dim=-1), g.max(-1).values,
                       (g > 0.5).sum(-1).to(g.dtype), (g > 0.1).sum(-1).to(g.dtype)], -1)
    return met, g


def rule_masks(plens, alens, T, Pfx, Sfx, device):
    """[B, T] bool: format = [0, P) and [plen - S, plen); content = the rest of the prompt; gen = [plen, plen + alen) (the
    answer tokens as inputs)"""
    B = len(plens)
    pos = torch.arange(T, device=device)[None].expand(B, T)
    pl = torch.tensor(plens, device=device)[:, None]
    al = torch.tensor(alens, device=device)[:, None]
    prompt = pos < pl
    fmt = prompt & ((pos < Pfx) | (pos >= pl - Sfx))
    return {"format": fmt, "content": prompt & ~fmt, "gen": (pos >= pl) & (pos < pl + al)}


def chat_masks(cin, T, device, ood):
    """[1, T] bool per CHAT_SETS from the input-token cell codes of rows 0..T-2 (row T-1 has no code and is left out)"""
    codes = torch.full((T,), -1, dtype=torch.long, device=device)
    codes[:len(cin)] = torch.tensor(cin, dtype=torch.long, device=device)
    turn, cls = codes // 3, codes % 3
    valid = codes >= 0
    fmt = valid & (cls == ood.CLASSES.index("format"))
    con = valid & (cls == ood.CLASSES.index("content"))
    u, a = valid & (turn == ood.TURNS.index("user")), valid & (turn == ood.TURNS.index("assistant"))
    m = {"all": valid, "format": fmt, "content": con, "user_format": u & fmt, "user_content": u & con,
         "assistant_format": a & fmt, "assistant_content": a & con}
    return {k: v[None] for k, v in m.items()}


# ---------------------------------------------------------------- --selftest (CPU toy)

def selftest():
    res, ok = {}, True

    def check(name, cond, detail=None):
        nonlocal ok
        res[name] = {"ok": bool(cond), "detail": detail}
        ok = ok and bool(cond)
    g_ = torch.Generator().manual_seed(3)
    d_in, d_out, n = 12, 6, 5
    P = {"S": torch.rand(n, generator=g_) + 0.5, "U": torch.randn(n, d_out, generator=g_), "V": torch.randn(n, d_in, generator=g_),
         "K": torch.randn(n, d_in, generator=g_), "B": torch.randn(n, generator=g_), "owner": torch.tensor([0, 0, 1, 2, 2])}
    x = torch.randn(2, 4, d_in, generator=g_)
    own = torch.tensor([2, -1])
    met, g = position_metrics(x, P, own)
    b, t = 0, 1
    gg = torch.sigmoid(x[b, t] @ P["K"].T + P["B"])
    w = sum(P["S"][i] * gg[i] * (x[b, t] @ P["V"][i]) * P["U"][i] for i in range(n))
    wo = sum(P["S"][i] * gg[i] * (x[b, t] @ P["V"][i]) * P["U"][i] for i in range(n) if int(P["owner"][i]) != 2)
    check("sum_g", abs(float(met[b, t, 0]) - float(gg.sum())) < 1e-5)
    check("own_others", abs(float(met[b, t, 2]) - float(gg[3] + gg[4])) < 1e-5 and abs(float(met[b, t, 1]) - float(gg[:3].sum())) < 1e-5)
    check("write_norms", abs(float(met[b, t, 3]) - float(w.norm())) < 1e-4 and abs(float(met[b, t, 4]) - float(wo.norm())) < 1e-4)
    check("no_own_row", abs(float(met[1, 0, 1]) - float(met[1, 0, 0])) < 1e-6 and float(met[1, 0, 2]) == 0.0)
    check("max_open", abs(float(met[b, t, 5]) - float(gg.max())) < 1e-6 and float(met[b, t, 6]) == float((gg > 0.5).sum()))
    m = rule_masks([3, 5], [2, 1], 7, 1, 1, "cpu")
    cnt = int(m["format"].sum() + m["content"].sum() + m["gen"].sum())
    check("rule_masks_partition", cnt == 3 + 2 + 5 + 1 and not bool((m["format"] & m["gen"]).any())
          and m["gen"][0].tolist() == [False, False, False, True, True, False, False], cnt)
    # the hook accumulation path on a toy down_proj
    down = [torch.nn.Linear(d_in, d_out, bias=False) for _ in range(2)]
    st = LeakStats(down)
    st.set_stack({1: [(float(P["S"][i]), {"u": P["U"][i], "v": P["V"][i], "k": P["K"][i], "b": P["B"][i]}, int(P["owner"][i]))
                      for i in range(n)]}, "cpu")
    acc = torch.zeros(3, 2, 2, len(MET), dtype=torch.float64)
    egs = torch.zeros(2, 2, n, dtype=torch.float64)
    ms = {"a": torch.ones(2, 4, dtype=torch.bool), "b": torch.zeros(2, 4, dtype=torch.bool)}
    st.begin(acc, egs, ms, torch.tensor([2, 0]), ("a", "b"))
    with torch.no_grad():
        for mod in down:
            mod(x)
    st.end()
    met2, g2 = position_metrics(x, P, torch.tensor([2, 0]))
    check("hook_accumulates", torch.allclose(acc[2, 0, 1], met2[0].sum(0).double(), atol=1e-4)
          and torch.allclose(acc[0, 0, 1], met2[1].sum(0).double(), atol=1e-4) and float(acc[:, :, 0].abs().sum()) == 0.0
          and float(acc[:, 1].abs().sum()) == 0.0 and torch.allclose(egs[0, 1], g2.sum((0, 1)).double(), atol=1e-4))
    st.remove()
    check("spearman", abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12 and abs(spearman([1, 2, 3], [3, 2, 1]) + 1) < 1e-12)
    print(json.dumps({"tool": TOOL, "selftest": res, "ok": ok}, indent=1))
    return 0 if ok else 1


# ---------------------------------------------------------------- link to the stacking run

def gscale_link(run, arm, recs, rules):
    r = C.read_json(C.V / "runs" / run / "result.json")
    if not isinstance(r, dict):
        return {"run": run, "found": False}
    sess = {x.get("rule"): x for x in (r.get("sessions") or {}).get(arm) or []}
    same = {k: (sess.get(k) or {}).get("edits_npz_sha256") == recs[k]["edits_npz_sha256"] for k in rules}
    ar = (r.get("by_arm") or {}).get(arm) or {}
    per = {k: {"stacked_general_kept": ((ar.get("stacked") or {}).get(k) or {}).get("general_kept"),
               "solo_general_kept": ((ar.get("solo") or {}).get(k) or {}).get("general_kept"),
               "retention_test": ((ar.get("stacked") or {}).get(k) or {}).get("retention_test"),
               "stacked_test": ((ar.get("stacked") or {}).get(k) or {}).get("test_reward")} for k in rules}
    return {"run": run, "found": True, "partial": bool(r.get("partial")), "same_sessions": all(same.values()),
            "same_by_rule": same, "per_rule": per, "summary": ar.get("summary"),
            "general": {x: (ar.get("general") or {}).get(x) for x in ("ppl_pct", "mmlu_points")}}


def chat_neg_ids(rec):
    """the chat-negative prompt_ids a v9gatecn session recorded (any 'prompt_ids' list under a key holding 'chat_neg')"""
    out = set()

    def walk(o, inside):
        if isinstance(o, dict):
            for k, v in o.items():
                hit = inside or "chat_neg" in str(k)
                if hit and k == "prompt_ids" and isinstance(v, list):
                    out.update(str(x) for x in v)
                walk(v, hit)
        elif isinstance(o, list):
            for v in o:
                walk(v, inside)
    walk(rec, False)
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir")
    ap.add_argument("--config")                                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--arm", default="v9gatec")
    ap.add_argument("--bundle-file", default="")
    ap.add_argument("--windows", type=int, default=8, help="wiki and chat: windows x 1024 target tokens each")
    ap.add_argument("--batch", type=int, default=4, help="teacher-forced rule sequences per forward")
    ap.add_argument("--smoke-rules", type=int, default=3)
    ap.add_argument("--smoke-items", type=int, default=4)
    ap.add_argument("--modes", default="installed,probe")
    ap.add_argument("--gpu-cap-gib", type=float, default=24.0)
    args = ap.parse_args([x for x in sys.argv[1:] if x != "--"])
    if args.selftest:
        return selftest()
    if args.arm not in ARMS_OK:
        sys.exit(f"refused: --arm {args.arm!r} (one of {ARMS_OK})")
    modes = [m for m in args.modes.split(",") if m]
    if not modes or any(m not in ("installed", "probe") for m in modes):
        sys.exit(f"refused: --modes {args.modes!r}")
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    if not args.bundle_file:
        sys.exit("refused: --bundle-file is required")
    try:
        bfile = json.loads(Path(args.bundle_file).read_text())
    except Exception as ex:                                            # noqa: BLE001
        sys.exit(f"refused: --bundle-file {args.bundle_file}: {type(ex).__name__}: {ex}")
    GS.BUNDLE_SRC.update({r["key"]: r["sources"] for r in bfile["rules"]})
    bname = bfile["name"]
    short = bname.replace("gstack_scale_", "")
    GS.BUNDLES[bname] = [r["key"] for r in bfile["rules"]]
    rules = list(GS.BUNDLES[bname])
    if smoke:
        rules = rules[:args.smoke_rules]
    recs_all, problems = GS.load_all([args.arm], [bname], lambda b: rules, "s1")
    recs = recs_all[bname][args.arm]
    link_run = f"1.1_GSCALE_{short}_{args.arm}"
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    if args.plan:
        out = {"tool": TOOL, "mode": "plan", "arm": args.arm, "bundle": bname, "n_rules": len(rules), "smoke": smoke,
               "problems": problems, "sessions": {k: GS.rec_row(recs[k]) for k in rules if k in recs}}
        if not problems:
            import tasks as T
            import run_1_1_auto as A
            items = {}
            for k in rules:
                s0 = recs[k]
                task = T.make_task({"source": A.source_of(s0["task"]), "family": s0["task"], "split": s0["split"],
                                    "episode_seed": int(s0["episode"])}, tcfg["items"])
                if task.task_id != s0["episode_id"]:
                    problems.append(f"{k}: task_id {task.task_id} != {s0['episode_id']}")
                items[k] = {g: len(task.test[g]) for g in task.groups}
                items[k]["target_group"] = task.target_group
                if "general_controls" not in task.groups:
                    items[k]["note"] = "no general_controls group (left out of the general_kept relation)"
            out["items"] = items
            link = gscale_link(link_run, args.arm, recs, rules)
            out["gscale_link"] = {k: v for k, v in link.items() if k != "per_rule"}
        out["memory_plan_gib"] = {"model_bf16": 9.8, "batch_hidden": "<= 0.2", "stats": "<= 0.5", "expected_peak": "<= 14",
                                  "cap": args.gpu_cap_gib, "launcher_size": 30}
        out["problems"] = problems
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0 if not problems else 1
    if problems:
        sys.exit("refused: " + "; ".join(problems)[:3000])
    if not args.run_dir:
        sys.exit("refused: --run-dir is required")
    import stack_check as S
    import write_tool as W
    import regmean_check as R
    import tasks as T
    import run_1_1_auto as A
    import xinterf as XI                                               # roles_of, capture_answers (unchanged)
    import ood_eval as OE                                              # OODData (unchanged)
    out_dir = S.project_path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "result.json").exists() and not (args.resume or os.environ.get("RUN_RESUME") == "1"):
        sys.exit(f"refused: {out_dir}/result.json exists")
    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out_dir / "progress.json")
    C.apply_gpu_cap(log)
    prog.update(stage="load", n=3 + 3 * len(modes), k=0, errors=0, last_progress_at=C.now_kst())
    models = S.EvalModels(prog, W)
    ev = models.ev
    stats = LeakStats(ev.down)                                         # before the gate hooks (they only read inputs)
    G.make_gate_aware(ev, ev.down, "ev")
    nt, dev = ev.nt, ev.nt.device
    if args.gpu_cap_gib and torch.cuda.is_available():
        frac = min(0.5, args.gpu_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    d_in, d_out, L = int(ev.down[0].weight.shape[1]), int(ev.down[0].weight.shape[0]), len(ev.down)
    warnings, checks, timing, notes = [], {}, {}, []
    pad = nt.generation_config.pad_token_id
    pad = int(pad if pad is not None else nt.tokenizer.eos_token_id)

    # ---- the stack, its per-layer entries with rule indices
    ents = GS.stacked_entries(recs, rules)
    per_layer = {}
    for ri, k in enumerate(rules):
        for edits, scale in recs[k]["stack"]:
            for e in edits:
                if "k" not in e:
                    sys.exit(f"refused: {k} has an ungated entry (arm {args.arm} must be gated)")
                per_layer.setdefault(int(e["layer"]), []).append((float(scale), e, ri))
    stats.set_stack(per_layer, dev)
    n_ent = max(len(v) for v in per_layer.values())
    owner_of_entry = {l: [r for _, _, r in v] for l, v in per_layer.items()}

    # ---- data: rule prompts + original answers, wiki and chat windows
    t0 = time.time()
    ev.set_stack([])
    data = {}
    for ri, k in enumerate(rules):
        s0 = recs[k]
        task = T.make_task({"source": A.source_of(s0["task"]), "family": s0["task"], "split": s0["split"],
                            "episode_seed": int(s0["episode"])}, tcfg["items"])
        if task.task_id != s0["episode_id"]:
            sys.exit(f"refused: rebuilt task_id {task.task_id} != recorded {s0['episode_id']}")
        max_new = getattr(task, "max_new_tokens", None) or tcfg["eval"]["max_new_tokens"]
        rows = []
        for gname in GROUPS_READ:
            g = task.target_group if gname == "TARGET" else gname
            if g not in task.groups:
                continue
            its = list(task.test[g])[:args.smoke_items] if smoke else list(task.test[g])
            if not its:
                continue
            _, aids = XI.capture_answers(ev, [it["prompt"] for it in its], max_new, tcfg["eval"]["test_batch"])
            for it, a in zip(its, aids):
                rows.append({"group": "general_controls" if gname != "TARGET" else "targets", "pids": list(nt._prompt_ids(it["prompt"])),
                             "aids": list(a)})
        if not rows:
            sys.exit(f"refused: {k}: no general_controls / target item")
        P_, S_ = XI.roles_of([r["pids"] for r in rows])
        data[k] = {"ri": ri, "rows": rows, "P": P_, "S": S_, "max_new": max_new}
    ood_set = OE.settings_of(windows=(2 if smoke else args.windows), domains=("wiki", "chat"))
    od = OE.OODData(nt.tokenizer, ood_set)
    timing["data"] = round(time.time() - t0, 1)
    prog.update(stage="data", k=1, last_progress_at=C.now_kst())
    chat_pids = {str(u.get("prompt_id")) for u in od.prov["chat"].get("used") or []}
    overlap = {k: len(chat_neg_ids(recs[k]["result"]) & chat_pids) for k in rules}
    checks["chat_heldout_overlap"] = {"per_rule": overlap, "total": sum(overlap.values()),
                                      "n_chat_conversations": len(chat_pids),
                                      "rule": "chat-negative prompt_ids recorded by the sessions (v9gatecn) vs the chat "
                                              "conversations measured here (test_sft); 0 = held out"}
    if sum(overlap.values()):
        warnings.append(f"chat conversations overlap the sessions' chat negatives: {overlap}")

    @torch.inference_mode()
    def forward(ids_rows):
        T_ = max(len(r) for r in ids_rows)
        ids = torch.full((len(ids_rows), T_), pad, dtype=torch.long, device=dev)
        am = torch.zeros_like(ids)
        for b, r in enumerate(ids_rows):
            ids[b, :len(r)] = torch.tensor(r, device=dev)
            am[b, :len(r)] = 1
        body = getattr(nt.model, "model", None)
        try:
            (body if body is not None else nt.model)(input_ids=ids, attention_mask=am, use_cache=False)
        except TypeError:
            nt.model(input_ids=ids, attention_mask=am, use_cache=False)
        models._count(int(am.sum()), 0)
        return T_

    results = {}
    first_l0 = {}
    for mi, mode in enumerate(modes):
        tm = time.time()
        if mode == "installed":
            ev.set_stack(GS.pairs(ents))
            hook_layers = sorted(getattr(ev, "_gate_layers", set()))
            changed = sorted(R_ for R_ in GS.GE.weight_change(ev))
            checks["install"] = {"gate_hook_layers": hook_layers, "edit_layers": sorted(per_layer), "down_proj_changed": changed,
                                 "ok": hook_layers == sorted(per_layer) and not changed}
            if not checks["install"]["ok"]:
                warnings.append(f"install check failed {checks['install']}")
        else:
            ev.set_stack([])
        calls0 = ev._gate_calls[0]
        res = {}
        # (a) rule prompts
        acc = torch.zeros(len(rules), len(RULE_SETS), L, len(MET), dtype=torch.float64, device=dev)
        cnt = torch.zeros(len(rules), len(RULE_SETS), dtype=torch.float64)
        by_group = {}
        for grp in ("general_controls", "targets"):
            acc.zero_()
            cnt.zero_()
            for k in rules:
                dk = data[k]
                idx = [n for n, r in enumerate(dk["rows"]) if r["group"] == grp]
                idx.sort(key=lambda n: len(dk["rows"][n]["pids"]) + len(dk["rows"][n]["aids"]))
                for bn in range(0, len(idx), args.batch):
                    bi = idx[bn:bn + args.batch]
                    rows_ = [dk["rows"][n] for n in bi]
                    T_ = max(len(r["pids"]) + len(r["aids"]) for r in rows_)
                    msk = rule_masks([len(r["pids"]) for r in rows_], [len(r["aids"]) for r in rows_], T_, dk["P"], dk["S"], dev)
                    for si, s_ in enumerate(RULE_SETS):
                        cnt[dk["ri"], si] += float(msk[s_].sum())
                    if int(sum(int(msk[s_].sum()) for s_ in RULE_SETS)) != sum(len(r["pids"]) + len(r["aids"]) for r in rows_):
                        warnings.append(f"{mode}/{grp}/{k}: position sets do not partition the tokens")
                    stats.begin(acc, None, msk, torch.full((len(rows_),), dk["ri"], dtype=torch.long, device=dev), RULE_SETS)
                    forward([r["pids"] + r["aids"] for r in rows_])
                    stats.end()
            a_ = acc.cpu()
            per_rule = {}
            for k in rules:
                ri = data[k]["ri"]
                per_rule[k] = {}
                for si, s_ in enumerate(RULE_SETS):
                    n_ = float(cnt[ri, si])
                    if n_ == 0:
                        per_rule[k][s_] = None
                        continue
                    v = a_[ri, si] / n_                                   # [L, M] means over positions
                    per_rule[k][s_] = {"positions": int(n_),
                                       **{m: rnd(float(v[:, j].mean()), 6) for j, m in enumerate(MET) if not m.startswith("write")},
                                       **{m: rnd(float(v[:, j].sum()), 6) for j, m in enumerate(MET) if m.startswith("write")},
                                       "others_g_per_layer": [rnd(float(x), 5) for x in v[:, MET.index("others_g")]]}
            pooled = {}
            for si, s_ in enumerate(RULE_SETS):
                n_ = float(cnt[:, si].sum())
                if n_:
                    v = a_[:, si].sum(0) / n_
                    pooled[s_] = {"positions": int(n_),
                                  **{m: rnd(float(v[:, j].mean()), 6) for j, m in enumerate(MET) if not m.startswith("write")},
                                  **{m: rnd(float(v[:, j].sum()), 6) for j, m in enumerate(MET) if m.startswith("write")},
                                  "sum_g_per_layer": [rnd(float(x), 5) for x in v[:, 0]]}
            by_group[grp] = {"per_rule": per_rule, "pooled": pooled}
        res["rule_prompts"] = by_group
        prog.update(stage=f"{mode} rule prompts", k=2 + 3 * mi, last_progress_at=C.now_kst())
        # (b) wiki, (c) chat
        for dom, sets in (("wiki", WIKI_SETS), ("chat", CHAT_SETS)):
            accd = torch.zeros(1, len(sets), L, len(MET), dtype=torch.float64, device=dev)
            egs = torch.zeros(len(sets), L, n_ent, dtype=torch.float64, device=dev)
            cntd = torch.zeros(len(sets), dtype=torch.float64)
            for qn, sq in enumerate(od.seqs[dom]):
                T_ = len(sq["ids"])
                if dom == "chat":
                    msk = chat_masks(sq["cin"], T_, dev, OE)
                else:
                    msk = {"all": torch.ones(1, T_, dtype=torch.bool, device=dev)}
                for si, s_ in enumerate(sets):
                    cntd[si] += float(msk[s_].sum())
                stats.begin(accd, egs, msk, torch.full((1,), -1, dtype=torch.long, device=dev), sets)
                forward([sq["ids"]])
                stats.end()
                if qn == 0 and dom == "wiki":
                    first_l0[mode] = float(accd[0, 0, 0, 0])
            a_, e_ = accd.cpu(), egs.cpu()
            dres = {}
            for si, s_ in enumerate(sets):
                n_ = float(cntd[si])
                if not n_:
                    dres[s_] = None
                    continue
                v = a_[0, si] / n_
                per_edit = {}
                for ri, k in enumerate(rules):                        # the rule's mean gate over its entries and layers
                    vals = [float(e_[si, l, j]) / n_ for l, own_l in owner_of_entry.items() for j, r in enumerate(own_l) if r == ri]
                    per_edit[k] = rnd(mean(vals), 6)
                dres[s_] = {"positions": int(n_),
                            **{m: rnd(float(v[:, j].mean()), 6) for j, m in enumerate(MET)
                               if m in ("sum_g", "max_g", "n_open05", "n_open01")},
                            "write": rnd(float(v[:, MET.index("write")].sum()), 6),
                            "sum_g_per_layer": [rnd(float(x), 5) for x in v[:, 0]],
                            "sum_g_over_n": rnd(float(v[:, 0].mean()) / len(rules), 6),
                            "per_edit_gate_mean": per_edit, "per_edit_gate_mean_mean": rnd(mean(per_edit.values()), 6)}
            res[dom] = dres
            prog.update(stage=f"{mode} {dom}", k=3 + 3 * mi + (1 if dom == "chat" else 0), last_progress_at=C.now_kst())
        res["gate_hook_calls"] = ev._gate_calls[0] - calls0
        ev.set_stack([])
        ok_r = all(torch.equal(m.weight, w0) for m, w0 in zip(ev.down, ev.W0)) and not getattr(ev, "_gate_layers", set()) \
            and not getattr(ev, "_gate_handles", [])
        res["restore_ok"] = ok_r
        if not ok_r:
            warnings.append(f"{mode}: restore check failed")
        if mode == "installed" and not res["gate_hook_calls"]:
            warnings.append("installed: the gate hooks were not called")
        if mode == "probe" and res["gate_hook_calls"]:
            warnings.append("probe: a gate hook was called (nothing should be installed)")
        timing[mode] = round(time.time() - tm, 1)
        results[mode] = res
        log(f"{mode}: chat format sum_g {((res['chat'] or {}).get('format') or {}).get('sum_g')}, wiki sum_g "
            f"{((res['wiki'] or {}).get('all') or {}).get('sum_g')}, general_controls format others_g "
            f"{((res['rule_prompts']['general_controls']['pooled'] or {}).get('format') or {}).get('others_g')}")
    if "installed" in first_l0 and "probe" in first_l0:
        checks["layer0_installed_equals_probe"] = {"installed": first_l0["installed"], "probe": first_l0["probe"],
                                                   "ok": abs(first_l0["installed"] - first_l0["probe"]) <= 1e-6 * max(1.0, abs(first_l0["probe"]))}
        if not checks["layer0_installed_equals_probe"]["ok"]:
            warnings.append(f"layer 0 sum_g differs between modes {checks['layer0_installed_equals_probe']}")

    # ---- relation to behaviour (the GSCALE run of the same sessions)
    link = gscale_link(link_run, args.arm, recs, rules)
    relation = {}
    if link.get("found") and link.get("same_sessions") and not smoke:
        for mode in modes:
            pr = results[mode]["rule_prompts"]["general_controls"]["per_rule"]
            rel = {}
            for s_ in RULE_SETS:
                xs = [((pr.get(k) or {}).get(s_) or {}).get("others_g") for k in rules]
                ws = [((pr.get(k) or {}).get(s_) or {}).get("write_others") for k in rules]
                ys = [link["per_rule"][k]["stacked_general_kept"] for k in rules]
                rs = [link["per_rule"][k]["retention_test"] for k in rules]
                rel[s_] = {"spearman_others_g_vs_general_kept": rnd(spearman(xs, ys), 4),
                           "spearman_write_others_vs_general_kept": rnd(spearman(ws, ys), 4),
                           "spearman_others_g_vs_retention": rnd(spearman(xs, rs), 4),
                           "n_pairs": sum(1 for x, y in zip(xs, ys) if x is not None and y is not None)}
            relation[mode] = rel
        per_rule_table = []
        for k in rules:
            row = {"rule": k, **link["per_rule"][k]}
            for mode in modes:
                pr = (results[mode]["rule_prompts"]["general_controls"]["per_rule"].get(k) or {})
                row[mode] = {s_: {m: (pr.get(s_) or {}).get(m) for m in ("others_g", "own_g", "write_others")} for s_ in RULE_SETS}
            per_rule_table.append(row)
    else:
        per_rule_table = None
        if not smoke and link.get("found") and not link.get("same_sessions"):
            warnings.append(f"{link_run} stacked other sessions: {link.get('same_by_rule')}")
        elif not smoke:                                              # the stacking run is not finished yet: not an error;
            notes.append(f"no finished {link_run} yet: the relation is left to gscalefix_read.py (per-rule values kept)")
    st = prog.state
    tin, tout = int(st.get("target_tokens_in") or 0), int(st.get("target_tokens_out") or 0)
    n_lm = int((C.read_json(C.V / "ops" / "model_params.json", {}) or {}).get(C.TARGET_ID, {}).get("lm_params_total")
               or LM_PARAMS_TOTAL)
    fl = {"lm_params_total": n_lm, "tokens_in": tin, "tokens_out": tout, "forward": 2.0 * n_lm * (tin + tout),
          "stats_upper_bound": float(tin * n_ent * (4 * d_in + 2 * d_out) * L),
          "formula": "forward = 2 x lm_params_total x (tokens in + out: the original answers' generation and every "
                     "teacher-forced / window forward, both modes); stats_upper_bound = tokens in x entries per layer x "
                     "(4 d_in + 2 d_out) x layers"}
    fl["total"] = fl["forward"] + fl["stats_upper_bound"]
    rec = {"tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "script_sha256": C.sha256_file(Path(__file__).resolve()), "smoke": smoke, "args": vars(args), "arm": args.arm,
           "arm_cfg": GS.ARMS[args.arm], "bundle": {"name": bname, "file": args.bundle_file, "n": len(rules), "rules": rules,
                                                    "file_sha256": C.sha256_file(Path(args.bundle_file))},
           "sessions": {k: GS.rec_row(recs[k]) for k in rules}, "modes": modes, "results": results,
           "data": {"rule_prompts": {k: {"n_general_controls": sum(1 for r in data[k]["rows"] if r["group"] == "general_controls"),
                                         "n_targets": sum(1 for r in data[k]["rows"] if r["group"] == "targets"),
                                         "P": data[k]["P"], "S": data[k]["S"], "max_new": data[k]["max_new"]} for k in rules},
                    "ood": {d: {x: od.prov[d].get(x) for x in ("n_sequences", "target_tokens", "ids_sha256")} for d in od.seqs},
                    "ood_settings": ood_set},
           "gscale_link": {k: v for k, v in link.items() if k != "per_rule"}, "per_rule_vs_behaviour": per_rule_table,
           "relation": relation, "checks": checks, "warnings": warnings, "notes": notes, "flops": fl, "timing_s": timing,
           "max_memory_allocated_gib": R.mem_now(), "gpu_hours": round((time.time() - t_start) / 3600, 4),
           "definitions": {"sum_g": "layer mean of sum_i g_i at a position, mean over the set's positions",
                           "others_g": "the same without the prompt's own rule's edits", "write": "sum over layers of the "
                           "mean over positions of || sum_i scale_i g_i (v_i . x) u_i || (float32)",
                           "sets": {"rule prompts": RULE_SETS, "chat": CHAT_SETS, "wiki": WIKI_SETS},
                           "modes": {"installed": "the stack installed (GSCALE's gate hooks), gates of the stacked model's inputs",
                                     "probe": "nothing installed: the same gates on the original model's inputs"}}}
    C.write_json(out_dir / "result.json", rec)
    prog.update(stage="done", k=3 + 3 * len(modes), errors=len(warnings), last_progress_at=C.now_kst())
    log(f"done: warnings {warnings}; relation {json.dumps(relation)[:600]}")
    return 1 if warnings else 0


if __name__ == "__main__":
    sys.exit(main())
