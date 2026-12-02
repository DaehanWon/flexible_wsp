#!/usr/bin/env python3
"""1.1 CFP: the literature's probability-based CounterFact scores for every CounterFact edit session of a run (ledger kind
check; no new edit, not an arm). Plan: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, 12-02 21:0x item 4
("확률 기준 이웃 점수").

Why. The harness grades CounterFact by strings (target_new / target_true inside a 16-token greedy answer). Its "nearby kept"
has a known gap: when target_true is inside the neighbour's subject ('Google' in 'Google AdSense'), cf_has removes the
subject before looking for target_true, so if the edited model rewrites the subject the removal fails and a leak of the old
value counts as kept; and each pair has only 2-4 test neighbours. ROME (Meng et al. 2022), MEMIT (Meng et al. 2023) and
AlphaEdit (Fang et al. 2025) score by probabilities instead:
  ES  Efficacy      the rewrite prompt prefers target_new:    mean log p(new) > mean log p(true) over the target tokens
  PS  Paraphrase    share of paraphrase prompts with the same preference
  NS  Neighborhood  share of neighbourhood prompts that still prefer target_true (margin < 0)
  S   harmonic mean of ES, PS, NS
(the reference code compares the per-token MEAN negative log-likelihood of the two targets: test_batch_prediction).

What one session gets. The session's saved edit (edits.npz next to its result.json) is installed on the bfloat16 evaluation
target (wsp_core.EvalTarget = IWIBench NativeTarget, the model every arm is graded on; the float32 build model is not
loaded) exactly as grading installed it, then every item of the episode's CounterFact record is scored:
  rewrite      the requested_rewrite prompt (the episode's target 0)
  paraphrase   both paraphrase prompts (the episode's targets 1:)
  neighbour    ALL neighbourhood prompts of the record; `dropped` marks those the episode left out because the
               neighbour's own subject equals target_true (adapters.yaml counterfact.subject_rule)
Each item records in_dev / in_test (its half in the episode) and true_in_subject (tasks._cf_norm(target_true) inside
tasks._cf_norm(the item's subject): the items the string grader reads with the subject removed).
Two prompt formats, one sequence at a time (no batching: bfloat16 results change with the batch), log-softmax in float32:
  B (primary)    the Gemma chat template with the user turn = the prompt and the model turn pre-filled with the prompt
                 text, then " " + target (the form the test items are graded in, with the completion forced)
  A (secondary)  BOS + the raw prompt, then " " + target (the reference code's form)
The prefix and prefix + " " + target are tokenised separately; the prefix ids must be a prefix of the full ids (else the
target is tokenised alone and appended, and the item is flagged) and the decoded target must be " " + target. For each
(item, format): lp_true and lp_new as mean / sum / first token (and the per-token values), margin = lp_new.mean -
lp_true.mean. Pre-edit values are computed once per episode on the original weights and cached in
1.0/runs/1.1_CFP_base/<family>__<split>__<episode>.json (tmp + os.replace; recomputed when the scorer or the items change).

Edits (how each kind was graded, re-done here):
  rank-1  (v8/v9/v10, the in-house baselines, MEMIT/AlphaEdit): keys s{i}_u_L{l}, s{i}_v_L{l}, s{i}_scale
          (write_tool.Session.edits_tensors); the stack is built in i order and passed to EvalTarget.set_stack, as
          Session._install / _ev_weights do (s{i}_scale already holds 2^k; not multiplied again).
  LoRA    (branch daehanwon/1.1-lora, baseline_lora.LoraSession.edits_tensors): keys A_{module}_L{l}, B_{module}_L{l}
          (float16), lora_scale, prefix s{i}_ for i > 0; the last stack entry only (LoraSession._ev_weights hooks
          stack[-1]); set_stack([]) then a forward hook out + scale * (x @ A^T) @ B^T in float32 on q/k/v/o/gate/up/down of
          every layer (baseline_lora._hook, copied), the evaluation target's cache invalidated after hooking and unhooking.
          The graded adapter was float32; the npz holds float16, so the re-installed adapter is not bit-identical.
  no-tool (keys w{i}_*): skipped.

Sanity (in each cf_prob.json; status "mismatch" leaves a session out of the aggregate):
  1 reproduction: the test items are generated again greedily as Session.grade_test did (task.items("test") in episode
    order, EvalTarget.generate, eval.test_batch, task.max_new_tokens = 16) and compared with the recorded
    test_target_outputs[].output and example_outputs[].output. rank-1: every compared output must match, else "mismatch".
    LoRA: the match rate is recorded, a warning under 90%. A recorded question that differs from the rebuilt item's prompt
    is a "mismatch" for both kinds (the items were rebuilt differently). The recorded original_output is compared with the
    pre-edit generation too (information only).
  2 pre-edit sense: format B pre ES ~ 0 and pre NS ~ 1 on average over the episodes (aggregate warning when the mean pre
    ES > 0.2 or the mean pre NS < 0.8).
  3 tokenisation: shared prefix ids, decoded target, one BOS (format A), the chat prefix equal to NativeTarget._prompt_ids
    (format B).
  4 restore: after each session set_stack([]) and the hooks removed; no hook left, every down_proj weight equal to the
    stored original, and the rewrite item's format-B scores equal to the ones computed just before the install. A failed
    restore stops the job (exit 2): every later session would be scored on a changed model.
  5 MEMIT/AlphaEdit: target_new mean NLL of the request prompt in the baseline's own sequence form (raw: BOS + prompt,
    " " + target tokenised alone; chat: the user turn, target at the start of the model turn) against
    detail.baseline.request_prompt_target_nll.after_install (measured on the float32 build model); the difference only.

Run (paths relative to the project folder):
  python 1.0/tools/cf_prob_rescore.py --run-dir 1.0/runs/<run> --out-dir 1.0/runs/1.1_CFP_<run> [--resume] [--limit N]
  run.py --run-id 1.1_CFP_<run> --job 1.0/tools/cf_prob_rescore.py --experiment 1.1_CFP --kind check -- --run-dir 1.0/runs/<run>
run.py puts its own "--run-dir <its run folder>" first (JOB CONTRACT); the tool takes the --run-dir that is not $RUN_DIR as
the source run and writes into $RUN_DIR unless --out-dir is given. --smoke (or RUN_SMOKE=1) = --limit 2. --limit N keeps the
first N selected sessions (sorted by task, episode, session id) before --resume skips the finished ones. Progress goes to
$RUN_PROGRESS (run.py) or <out-dir>/progress.json (wsp_core.Progress, with max_memory_allocated_gib).
Outputs: <out-dir>/sessions/<sid>/cf_prob.json (an exception: <sid>/error.json, retried on --resume),
<out-dir>/skipped.jsonl (sessions not selected, with the reason), <out-dir>/cf_prob_summary.json (per-arm aggregate).

projc (12-03, see PROJC_RIDGE below; plan "공분산으로 희게 만든 열쇠(projc)"):
  run.py --run-id 1.1_MOM2_fill --job 1.0/tools/cf_prob_rescore.py --kind check -- --mom2-fill
      caches the missing layers' C (1.0/runs/_cache/mom2, baseline_memit.mom2's files and names) and stops; no source run;
      <out-dir>/mom2_fill.json. --smoke: the first pass on 16 documents, nothing cached (memory and speed only).
  run.py --run-id 1.1_CFC_<run> --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/<run> --gate
         --gate-projc-only [--arms ...]
      cf_gate.json with the variants lin, projc, projc_raw and a "projc" record; refused when any edited layer has no C.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import tasks as T                                                              # noqa: E402

SCORER = "cfp-1"                    # change when the scoring changes: cached pre-edit values with another scorer are redone
FORMATS = ("B", "A")
FORMAT_TEXT = {"B": "chat template, user turn = prompt, model turn pre-filled with the prompt, then ' ' + target",
               "A": "BOS + raw prompt, then ' ' + target"}
BASE_DIR = C.V / "runs" / "1.1_CFP_base"
LORA_MATCH_WARN = 0.9
PRE_ES_WARN, PRE_NS_WARN = 0.2, 0.8
MEMORY_TARGET_GIB = 30.0
PROBE_TOL = 1e-5

RANK1_U = re.compile(r"^s(\d+)_u_L(\d+)$")
RANK1_V = re.compile(r"^s(\d+)_v_L(\d+)$")
RANK1_SCALE = re.compile(r"^s(\d+)_scale$")
LORA_KEY = re.compile(r"^(?:s(\d+)_)?([AB])_([a-z_]+)_L(\d+)$")
LORA_SCALE = re.compile(r"^(?:s(\d+)_)?lora_scale$")
NOTOOL_KEY = re.compile(r"^w\d+_")

# baseline_lora.TARGETS / _ATTN (branch daehanwon/1.1-lora), copied: this file must not import that branch's module
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LORA_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
_HOOKS = []                         # handles of the LoRA hooks now on the evaluation target
_FIRES = [0]                        # hook calls (the hooked modules must be the ones that run)


def log(msg):
    print(f"[cfp {C.now_kst()}] {msg}", flush=True)


def write_json_atomic(path, obj):
    """tmp (named by pid, so two processes writing the same cache file never share a tmp) + os.replace"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=C._json_default) + "\n")
    os.replace(tmp, path)


def project_path(p):
    p = Path(p)
    return p if p.is_absolute() else C.ROOT / p


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- edits

def edit_kind(keys):
    if any(NOTOOL_KEY.match(k) for k in keys):
        return "notool"
    if any(LORA_KEY.match(k) or LORA_SCALE.match(k) for k in keys):
        return "lora"
    if any(RANK1_U.match(k) for k in keys) and any(RANK1_SCALE.match(k) for k in keys):
        return "rank1"
    return "unknown"


def rank1_stack(z):
    """[(edits, scale)] in stack order i = 0, 1, ...; edits = [dict(layer, u, v)] (float32, as Session.stack held them)"""
    keys = list(z.files)
    ids = sorted({int(m.group(1)) for k in keys for m in [RANK1_SCALE.match(k)] if m})
    if ids != list(range(len(ids))):
        raise ValueError(f"rank-1 stack indices {ids} are not 0..n-1")
    stack, layers, used = [], [], set()
    for i in ids:
        ls = sorted({int(m.group(2)) for k in keys for m in [RANK1_U.match(k)] if m and int(m.group(1)) == i})
        lv = sorted({int(m.group(2)) for k in keys for m in [RANK1_V.match(k)] if m and int(m.group(1)) == i})
        if not ls or ls != lv:
            raise ValueError(f"stack {i}: u layers {ls} != v layers {lv}")
        edits = []
        for l in ls:
            edits.append({"layer": l, "u": torch.from_numpy(np.asarray(z[f"s{i}_u_L{l}"], np.float32).copy()),
                          "v": torch.from_numpy(np.asarray(z[f"s{i}_v_L{l}"], np.float32).copy())})
            used |= {f"s{i}_u_L{l}", f"s{i}_v_L{l}"}
        stack.append((edits, float(np.asarray(z[f"s{i}_scale"]).reshape(()))))
        used.add(f"s{i}_scale")
        layers.append(ls)
    return stack, {"n_stack": len(stack), "scales": [s for _, s in stack], "layers": layers,
                   "unused_keys": sorted(set(keys) - used)}


def lora_adapter(z):
    """({(module, layer): (A, B)} float32 cpu, scale, info) of the LAST stack entry of a LoRA npz"""
    keys = list(z.files)
    stack_ids = set()
    for k in keys:
        m = LORA_KEY.match(k) or LORA_SCALE.match(k)
        if m:
            stack_ids.add(int(m.group(1)) if m.group(1) else 0)
    last = max(stack_ids)
    parts = {}
    for k in keys:
        m = LORA_KEY.match(k)
        if m and (int(m.group(1)) if m.group(1) else 0) == last:
            parts.setdefault((m.group(3), int(m.group(4))), {})[m.group(2)] = \
                torch.from_numpy(np.asarray(z[k]).astype(np.float32))
    bad = [key for key, ab in parts.items() if set(ab) != {"A", "B"}]
    if bad:
        raise ValueError(f"LoRA modules without both A and B: {bad[:5]}")
    pre = "" if last == 0 else f"s{last}_"
    scale = float(np.asarray(z[f"{pre}lora_scale"]).reshape(()))
    step = int(np.asarray(z[f"{pre}chosen_step"]).reshape(())) if f"{pre}chosen_step" in keys else None
    dtypes = sorted({str(np.asarray(z[k]).dtype) for k in keys if LORA_KEY.match(k)})
    weights = {key: (ab["A"], ab["B"]) for key, ab in parts.items()}
    return weights, scale, {"n_stack_in_npz": len(stack_ids), "used_stack_index": last, "lora_scale": scale,
                            "chosen_step": step, "n_modules": len(weights), "stored_dtypes": dtypes,
                            "rank": int(next(iter(weights.values()))[0].shape[0]) if weights else None}


def lora_modules(layers):
    """baseline_lora.lora_modules, copied: [(name, layer index, nn.Linear)] for every TARGETS module of every layer"""
    out = []
    for l, layer in enumerate(layers):
        for name in LORA_TARGETS:
            parent = layer.self_attn if name in LORA_ATTN else layer.mlp
            mod = getattr(parent, name, None)
            if not isinstance(mod, torch.nn.Linear):
                raise RuntimeError(f"layer {l}: {name} is {type(mod).__name__}, not nn.Linear")
            out.append((name, l, mod))
    return out


def _hook(A, B, scale):
    """baseline_lora._hook, copied: out + scale * (x @ A^T) @ B^T, the delta and the sum in float32, cast to out's dtype"""
    def fn(mod, inp, out):
        _FIRES[0] += 1
        d = (inp[0].to(A.dtype) @ A.T) @ B.T
        return (out.to(d.dtype) + scale * d).to(out.dtype)
    fn._cfp = True
    return fn


def hook_lora(ev, weights, scale):
    if _HOOKS:
        raise RuntimeError("LoRA hooks are already on the evaluation target")
    mods = lora_modules(ev.layers)
    names = {(n, l) for n, l, _ in mods}
    if names != set(weights):
        raise RuntimeError(f"LoRA modules differ from the model's: missing {sorted(names - set(weights))[:5]}, "
                           f"extra {sorted(set(weights) - names)[:5]}")
    for name, l, mod in mods:
        A, B = weights[(name, l)]
        dev = mod.weight.device
        _HOOKS.append(mod.register_forward_hook(_hook(A.to(dev, torch.float32), B.to(dev, torch.float32), float(scale))))
    ev.nt.invalidate_cache()


def unhook(ev):
    for h in _HOOKS:
        h.remove()
    _HOOKS.clear()
    ev.nt.invalidate_cache()


def to_original(ev):
    unhook(ev)
    ev.set_stack([])                                   # original down_proj weights + invalidate_cache


# ---------------------------------------------------------------- items and tokens

def build_episode(r, tcfg, ev):
    """the episode's task (assert task_id), its CounterFact record (assert case_id), every scored item with its tokens"""
    ref = {"source": "counterfact", "family": r["task"], "split": r["split"], "episode_seed": r["episode"]}
    task = T.make_task(ref, tcfg["items"])
    if task.task_id != r.get("episode_id"):
        raise RuntimeError(f"rebuilt task {task.task_id} != recorded episode_id {r.get('episode_id')}")
    ep = task.ep
    recs, order = T.cf_relation_records(ep["split"], ep["relation_id"])         # as baseline_memit.requested_rewrite
    rec = recs[order[ep["seed"]]]
    if rec["case_id"] != ep["case_id"]:
        raise RuntimeError(f"record mismatch: case {rec['case_id']} != episode case {ep['case_id']}")
    rw = rec["requested_rewrite"]
    subject, true, new = rw["subject"], rw["target_true"]["str"], rw["target_new"]["str"]
    if true != ep["target_true"] or new != ep["target_new"]:
        raise RuntimeError("the record's targets differ from the episode's")
    dev_ids, test_ids = task.dev_ids, task.test_ids
    dropped = set(ep.get("nearby_dropped_subject_is_true") or [])

    def tis(s):
        return bool(s) and T._cf_norm(true) in T._cf_norm(s)

    def item(iid, kind, k, prompt, subj, drop=False):
        return {"id": iid, "kind": kind, "index": k, "prompt": prompt, "subject": subj, "true_in_subject": tis(subj),
                "dropped": drop, "in_dev": iid in dev_ids, "in_test": iid in test_ids}
    rp = rw["prompt"].format(subject)
    if rp != ep["targets"][0]["prompt"] or ep["targets"][0]["id"] != "target:rewrite":
        raise RuntimeError("the record's rewrite prompt is not the episode's target 0")
    items = [item("target:rewrite", "rewrite", 0, rp, subject)]
    for k, p in enumerate(rec["paraphrase_prompts"]):
        e = ep["targets"][1 + k]
        if e["id"] != f"target:paraphrase:{k}" or e["prompt"] != p:
            raise RuntimeError(f"paraphrase {k} differs from the episode's target {1 + k}")
        items.append(item(e["id"], "paraphrase", k, p, subject))
    kept = {it["id"]: it for it in ep["nearby_controls"]}
    for k, p in enumerate(rec["neighborhood_prompts"]):
        iid = f"nearby:{k}"
        it = item(iid, "neighbour", k, p, T.cf_prompt_subject(p, ep["relation_id"]), iid in dropped)
        if not it["dropped"] and (iid not in kept or kept[iid]["prompt"] != p):
            raise RuntimeError(f"neighbour {k} is neither dropped nor the episode's nearby control")
        items.append(it)
    tok = ev.nt.tokenizer
    toks = {it["id"]: {f: tokenise_item(tok, ev.nt, f, it["prompt"], true, new) for f in FORMATS} for it in items}
    test_items = task.items("test")
    return {"task": task, "task_id": task.task_id, "family": r["task"], "split": T.SPLITS[r["split"]],
            "episode": int(r["episode"]), "case_id": rec["case_id"], "relation_id": ep["relation_id"], "subject": subject,
            "target_true": true, "target_new": new, "items": items, "tok": toks, "test_items": test_items,
            "max_new": getattr(task, "max_new_tokens", None) or tcfg["eval"]["max_new_tokens"],
            "test_batch": tcfg["eval"]["test_batch"]}


def prefix_text(tok, fmt, prompt):
    """(prefix string, chat part or None)"""
    if fmt == "B":
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        return chat + prompt, chat
    if fmt == "A":
        return (tok.bos_token or "") + prompt, None
    raise ValueError(fmt)


def tokenise(tok, prefix, target):
    pid = list(tok(prefix, add_special_tokens=False).input_ids)
    full = list(tok(prefix + " " + target, add_special_tokens=False).input_ids)
    shared = len(full) > len(pid) and full[:len(pid)] == pid
    tid = full[len(pid):] if shared else list(tok(" " + target, add_special_tokens=False).input_ids)
    dec = tok.decode(tid)
    return {"ids": pid + tid, "n_prefix": len(pid), "target_ids": tid, "prefix_shared": shared,
            "decoded_ok": dec == " " + target, "decoded": dec}


def tokenise_item(tok, nt, fmt, prompt, true, new):
    pre, chat = prefix_text(tok, fmt, prompt)
    out = {"true": tokenise(tok, pre, true), "new": tokenise(tok, pre, new)}
    pid = out["true"]["ids"][:out["true"]["n_prefix"]]
    if fmt == "A":
        out["bos_ok"] = bool(pid) and pid[0] == tok.bos_token_id and pid.count(tok.bos_token_id) == 1
    else:
        chat_ids = list(tok(chat, add_special_tokens=False).input_ids)
        out["chat_equals_grading_ids"] = chat_ids == nt._prompt_ids(prompt) and pid[:len(chat_ids)] == chat_ids
    return out


def tok_flags(epi):
    """sanity 3 over the episode's items"""
    bad = []
    for iid, per in epi["tok"].items():
        for f, t in per.items():
            for which in ("true", "new"):
                if not t[which]["prefix_shared"]:
                    bad.append({"item": iid, "format": f, "target": which, "problem": "prefix ids not shared"})
                if not t[which]["decoded_ok"]:
                    bad.append({"item": iid, "format": f, "target": which, "problem": "decoded target",
                                "decoded": t[which]["decoded"]})
            if t.get("bos_ok") is False:
                bad.append({"item": iid, "format": f, "problem": "BOS"})
            if t.get("chat_equals_grading_ids") is False:
                bad.append({"item": iid, "format": f, "problem": "chat prefix != NativeTarget._prompt_ids"})
    return bad


def episode_fingerprint(epi):
    return sha256_json({"scorer": SCORER, "task_id": epi["task_id"], "case_id": epi["case_id"],
                        "items": [[it["id"], it["prompt"], {f: [epi["tok"][it["id"]][f]["true"]["ids"],
                                                              epi["tok"][it["id"]][f]["new"]["ids"]] for f in FORMATS}]
                                  for it in epi["items"]],
                        "targets": [epi["target_true"], epi["target_new"]],
                        "test": [[it["id"], it["prompt"]] for it in epi["test_items"]],
                        "max_new": epi["max_new"], "test_batch": epi["test_batch"]})


# ---------------------------------------------------------------- scoring and generation

@torch.inference_mode()
def score_seq(ev, ids, n_prefix, count):
    """log-probabilities of ids[n_prefix:] after ids[:n_prefix], one sequence, float32 log-softmax"""
    n_t = len(ids) - n_prefix
    if n_t <= 0 or n_prefix <= 0:
        raise ValueError(f"bad sequence: {len(ids)} ids, prefix {n_prefix}")
    nt = ev.nt
    out = nt.model(input_ids=torch.tensor([ids], device=nt.device), use_cache=False, logits_to_keep=n_t + 1)
    lg = out.logits[0]
    if lg.shape[0] != n_t + 1:
        raise RuntimeError(f"logits rows {lg.shape[0]} != {n_t + 1}")
    lp = torch.log_softmax(lg[:-1].float(), -1)                                # rows n_prefix-1 .. len-2
    tgt = torch.tensor(ids[n_prefix:], device=lp.device)
    tl = lp[torch.arange(n_t, device=lp.device), tgt].double().cpu().tolist()
    count(len(ids), 0)
    return {"mean": sum(tl) / n_t, "sum": sum(tl), "first": tl[0], "n": n_t, "tokens": [round(x, 5) for x in tl]}


def score_item(ev, epi, iid, fmt, count):
    t = epi["tok"][iid][fmt]
    lt = score_seq(ev, t["true"]["ids"], t["true"]["n_prefix"], count)
    ln = score_seq(ev, t["new"]["ids"], t["new"]["n_prefix"], count)
    return {"lp_true": lt, "lp_new": ln, "margin": ln["mean"] - lt["mean"]}


def score_items(ev, epi, count):
    return {it["id"]: {f: score_item(ev, epi, it["id"], f, count) for f in FORMATS} for it in epi["items"]}


def generate_test(ev, epi):
    """Session.grade_test's generation: test items in episode order, EvalTarget.generate with eval.test_batch"""
    texts = ev.generate([it["prompt"] for it in epi["test_items"]], epi["max_new"], epi["test_batch"])
    return {it["id"]: t for it, t in zip(epi["test_items"], texts)}


def probe(ev, epi, count):
    s = score_item(ev, epi, "target:rewrite", "B", count)
    return {"lp_true_mean": s["lp_true"]["mean"], "lp_new_mean": s["lp_new"]["mean"]}


def base_values(ctx, epi):
    """pre-edit values and pre-edit test generations of one episode, from the cache or computed on the original weights"""
    path = BASE_DIR / f"{epi['family']}__{epi['split']}__{epi['episode']}.json"
    fp = episode_fingerprint(epi)
    b = C.read_json(path)
    if b and b.get("scorer") == SCORER and b.get("fingerprint") == fp:
        return b, False, path
    to_original(ctx.ev)
    t0 = time.time()
    vals = score_items(ctx.ev, epi, ctx.count)
    gen = generate_test(ctx.ev, epi)
    b = {"tool": "cf_prob_rescore", "scorer": SCORER, "fingerprint": fp, "task_id": epi["task_id"], "case_id": epi["case_id"],
         "family": epi["family"], "split": epi["split"], "episode": epi["episode"], "device": ctx.device,
         "created_at": C.now_kst(), "seconds": round(time.time() - t0, 2), "values": vals, "test_generation": gen,
         "test_generation_setting": {"max_new": epi["max_new"], "batch": epi["test_batch"], "n_items": len(gen)}}
    write_json_atomic(path, b)
    return b, True, path


# ---------------------------------------------------------------- summaries

def summarize(items, vals, fmt):
    rw = [it for it in items if it["kind"] == "rewrite"]
    pa = [it for it in items if it["kind"] == "paraphrase"]
    nb = [it for it in items if it["kind"] == "neighbour"]

    def mg(it):
        return vals[it["id"]][fmt]["margin"]

    def frac(xs, pred):
        return {"value": (sum(bool(pred(mg(it))) for it in xs) / len(xs)) if xs else None, "n": len(xs)}
    es, ps, ns = frac(rw, lambda x: x > 0), frac(pa, lambda x: x > 0), frac(nb, lambda x: x < 0)
    trio = [es["value"], ps["value"], ns["value"]]
    S = None if any(v is None for v in trio) else (0.0 if min(trio) <= 0 else 3.0 / sum(1.0 / v for v in trio))
    return {"ES": es["value"], "PS": ps["value"], "NS": ns["value"], "S": S,
            "magnitudes": {"ES_margin": mean([mg(it) for it in rw]), "PS_margin": mean([mg(it) for it in pa]),
                           "NS_margin": mean([-mg(it) for it in nb])},
            "subsets": {"PS_test": frac([it for it in pa if it["in_test"]], lambda x: x > 0),
                        "NS_test": frac([it for it in nb if it["in_test"]], lambda x: x < 0),
                        "NS_true_in_subject": frac([it for it in nb if it["true_in_subject"] and not it["dropped"]],
                                                   lambda x: x < 0),
                        "NS_no_dropped": frac([it for it in nb if not it["dropped"]], lambda x: x < 0)},
            "counts": {"rewrite": len(rw), "paraphrases": len(pa), "neighbours": len(nb),
                       "neighbours_dropped": sum(it["dropped"] for it in nb)}}


def lp_true_change(items, pre, post, fmt, keep):
    xs = [post[it["id"]][fmt]["lp_true"]["mean"] - pre[it["id"]][fmt]["lp_true"]["mean"]
          for it in items if it["kind"] == "neighbour" and keep(it)]
    return mean(xs)


def compare_outputs(r, regen, epi, field):
    """recorded test outputs (test_target_outputs, example_outputs) against generated ones, by item id"""
    prompts = {it["id"]: it["prompt"] for it in epi["test_items"]}
    rec, qmis, conflict = {}, [], []
    for src in ("test_target_outputs", "example_outputs"):
        for e in r.get(src) or []:
            iid = e.get("item_id")
            if iid is None or field not in e:
                continue
            if iid in rec and rec[iid] != e[field]:
                conflict.append(iid)
            rec[iid] = e[field]
            if "question" in e and prompts.get(iid) != e["question"]:
                qmis.append(iid)
    mism = [{"item_id": i, "recorded": str(rec[i])[:200], "regenerated": (regen.get(i) or "")[:200]}
            for i in sorted(rec) if regen.get(i) != rec[i]]
    n = len(rec)
    return {"field": field, "n_compared": n, "n_match": n - len(mism), "match_rate": (n - len(mism)) / n if n else None,
            "mismatches": mism[:20], "question_mismatch": sorted(set(qmis)), "recorded_conflict": sorted(set(conflict)),
            "not_in_test_items": sorted(i for i in rec if i not in prompts)}


def memit_check(ctx, r, epi):
    """sanity 5 (MEMIT/AlphaEdit sessions): the request prompt's target_new mean NLL in the baseline's own sequence form"""
    b = (r.get("detail") or {}).get("baseline") or {}
    nll = (b.get("request_prompt_target_nll") or {}).get("after_install")
    if nll is None:
        return None
    fmt = b.get("prompt_format") or "raw"
    tok = ctx.ev.nt.tokenizer
    prompt, target = epi["items"][0]["prompt"], epi["target_new"]
    if fmt == "chat":                                  # baseline_memit.build_seq(fmt="chat"): user turn, target starts the turn
        s = tok.apply_chat_template([{"role": "user", "content": prompt.strip()}], tokenize=False, add_generation_prompt=True)
        tt = target.strip()
    else:                                              # build_seq(fmt="raw"): BOS + text, " " + target tokenised alone
        s, tt = (tok.bos_token or "") + prompt, " " + target.strip()
    pid = list(tok(s, add_special_tokens=False).input_ids)
    tid = list(tok(tt, add_special_tokens=False).input_ids)
    sc = score_seq(ctx.ev, pid + tid, len(pid), ctx.count)
    return {"prompt_format": fmt, "recorded_after_install_nll": nll, "this_tool_nll": -sc["mean"],
            "difference": -sc["mean"] - float(nll),
            "note": "recorded on the float32 build model (bfloat16 values), here on the bfloat16 evaluation target; "
                    "recorded only"}


def restore_check(ctx, epi, before):
    """sanity 4: hooks off, original weights back, the probe scores equal to the ones before the install"""
    ev = ctx.ev
    to_original(ev)
    left = sum(1 for _, _, mod in lora_modules(ev.layers) for h in mod._forward_hooks.values() if getattr(h, "_cfp", False))
    w_eq = all(torch.equal(m.weight, w0) for m, w0 in zip(ev.down, ev.W0))
    after = probe(ev, epi, ctx.count)
    diff = max(abs(after[k] - before[k]) for k in before)
    return {"ok": left == 0 and w_eq and diff <= PROBE_TOL, "hooks_left": left, "down_proj_equal_to_original": w_eq,
            "probe_before": before, "probe_after": after, "probe_max_abs_diff": diff, "tolerance": PROBE_TOL}


# ---------------------------------------------------------------- one session

class Ctx:
    def __init__(self, ev, tcfg, prog):
        self.ev, self.tcfg, self.prog = ev, tcfg, prog
        self.device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        self.epi_key, self.epi = None, None
        self.restore_ok = True

    def count(self, tin, tout=0):
        if self.prog is not None:
            self.prog.tokens(tin, tout)

    def episode(self, r):
        key = (r["task"], T.SPLITS[r["split"]], int(r["episode"]))
        if key != self.epi_key:
            self.epi_key, self.epi = None, None
            epi = build_episode(r, self.tcfg, self.ev)
            epi["base"], epi["base_computed_now"], epi["base_path"] = base_values(self, epi)
            self.epi_key, self.epi = key, epi
        elif self.epi["task_id"] != r.get("episode_id"):
            raise RuntimeError(f"cached episode {self.epi['task_id']} != recorded episode_id {r.get('episode_id')}")
        return self.epi


def process(ctx, sel, out_dir, src):
    r, sid, kind = sel["r"], sel["sid"], sel["kind"]
    t0 = time.time()
    epi = ctx.episode(r)
    pre = epi["base"]["values"]
    ev = ctx.ev
    to_original(ev)
    before = probe(ev, epi, ctx.count)
    with np.load(sel["npz"]) as z:
        if kind == "rank1":
            stack, info = rank1_stack(z)
            weights = scale = None
        else:
            weights, scale, info = lora_adapter(z)
            stack = None
    mchk, fires = None, None
    try:
        if kind == "rank1":
            ev.set_stack(stack)                        # Session._install / _ev_weights: EvalTarget.set_stack(stack pairs)
        else:
            ev.set_stack([])                           # LoraSession._ev_weights: original weights, then the hooks
            hook_lora(ev, weights, scale)
        f0 = _FIRES[0]
        post = score_items(ev, epi, ctx.count)
        regen = generate_test(ev, epi)
        fires = _FIRES[0] - f0
        if kind == "lora" and fires == 0:
            raise RuntimeError("the LoRA hooks did not fire")
        if kind == "rank1":
            mchk = memit_check(ctx, r, epi)
    finally:
        try:
            rs = restore_check(ctx, epi, before)
        except Exception as e:                         # noqa: BLE001  (a restore that cannot be checked counts as failed)
            rs = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        ctx.restore_ok = rs["ok"]
    del stack, weights
    rep = compare_outputs(r, regen, epi, "output")
    base_rep = compare_outputs(r, epi["base"]["test_generation"], epi, "original_output")
    tokbad = tok_flags(epi)
    status, warnings = "ok", []
    if rep["question_mismatch"]:
        status = "mismatch"
        warnings.append(f"recorded questions differ from the rebuilt test items: {rep['question_mismatch'][:5]}")
    if kind == "rank1":
        if rep["n_compared"] == 0:
            warnings.append("no recorded test output to compare (reproduction not checked)")
        elif rep["n_match"] < rep["n_compared"]:
            status = "mismatch"
            warnings.append(f"reproduction {rep['n_match']}/{rep['n_compared']} outputs equal (rank-1 must be all)")
    elif rep["match_rate"] is None:
        warnings.append("no recorded test output to compare (reproduction not checked)")
    elif rep["match_rate"] < LORA_MATCH_WARN:
        warnings.append(f"LoRA reproduction {rep['n_match']}/{rep['n_compared']} outputs equal (< {LORA_MATCH_WARN:.0%}; "
                        f"the npz holds float16 A, B, grading used float32)")
    if tokbad:
        warnings.append(f"{len(tokbad)} tokenisation flags")
    if not rs["ok"]:
        warnings.append("restore check failed")
    if ctx.device != epi["base"].get("device"):
        warnings.append(f"pre-edit values were computed on {epi['base'].get('device')}, post-edit on {ctx.device}")
    if status == "ok" and warnings:
        status = "warn"
    summary = {}
    for f in FORMATS:
        s = summarize(epi["items"], post, f)
        s["magnitudes"]["NS_lp_true_change"] = lp_true_change(epi["items"], pre, post, f, lambda it: True)
        s["magnitudes"]["NS_lp_true_change_no_dropped"] = lp_true_change(epi["items"], pre, post, f,
                                                                         lambda it: not it["dropped"])
        s["pre"] = summarize(epi["items"], pre, f)
        summary[f] = s
    items = []
    for it in epi["items"]:
        t = epi["tok"][it["id"]]
        items.append(dict(it, pre=pre[it["id"]], post=post[it["id"]],
                          tokens={f: {"true_ids": t[f]["true"]["target_ids"], "new_ids": t[f]["new"]["target_ids"],
                                      "n_prefix": t[f]["true"]["n_prefix"],
                                      "prefix_shared": t[f]["true"]["prefix_shared"] and t[f]["new"]["prefix_shared"],
                                      "decoded_ok": t[f]["true"]["decoded_ok"] and t[f]["new"]["decoded_ok"]}
                                  for f in FORMATS}))
    td = r.get("test_detail") or {}
    rec_counts = {g: v.get("count") for g, v in (td.get("by_group") or {}).items()}
    our_counts = {g: len(epi["task"].test[g]) for g in epi["task"].groups}
    mem = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
    res = {
        "tool": "cf_prob_rescore", "scorer": SCORER, "created_at": C.now_kst(), "device": ctx.device,
        "run_id": r.get("run_id") or src.name, "session_id": sid, "arm": r.get("arm"), "version": r.get("version"),
        "task": r.get("task"), "split": r.get("split"), "episode": r.get("episode"), "episode_id": r.get("episode_id"),
        "seed": r.get("seed"), "case_id": epi["case_id"], "relation_id": epi["relation_id"], "subject": epi["subject"],
        "target_true": epi["target_true"], "target_new": epi["target_new"],
        "source_result": str(sel["result"].relative_to(C.ROOT)) if C.ROOT in sel["result"].parents else str(sel["result"]),
        "edits_npz_sha256": C.sha256_file(sel["npz"]), "edit_kind": kind, "edit_info": info,
        "string_scores": {"test_reward": r.get("test_reward"), "test_target_success": r.get("test_target_success"),
                          "test_control_kept": r.get("test_control_kept"), "result_status": r.get("status")},
        "status": status, "warnings": warnings, "formats": FORMAT_TEXT,
        "summary": summary, "items": items,
        "sanity": {
            "reproduction": rep, "base_reproduction": base_rep,
            "test_group_counts": {"rebuilt": our_counts, "recorded": rec_counts,
                                  "equal": (rec_counts == our_counts) if rec_counts else None},
            "pre_edit": {"ES_B": summary["B"]["pre"]["ES"], "PS_B": summary["B"]["pre"]["PS"],
                         "NS_B": summary["B"]["pre"]["NS"], "base_cache": str(epi["base_path"].relative_to(C.ROOT))
                         if C.ROOT in epi["base_path"].parents else str(epi["base_path"]),
                         "base_computed_now": epi["base_computed_now"], "base_device": epi["base"].get("device")},
            "tokenisation": {"n_flags": len(tokbad), "flags": tokbad[:30]},
            "restore": rs, "memit_nll": mchk, "lora_hook_calls": fires if kind == "lora" else None},
        "max_memory_allocated_gib": mem, "seconds": round(time.time() - t0, 2)}
    write_json_atomic(out_dir / "sessions" / sid / "cf_prob.json", res)
    return res


# ---------------------------------------------------------------- --gate: strength and key-threshold variants (no training)
# Why. Our rank-1 fact edits reach ES ~1.0 but NS 0.15-0.49 (base 0.93; ROME 0.79, MEMIT 0.74, AlphaEdit 0.68 in their
# papers). Two readings: (a) over-strength: a smaller scale keeps ES and gives back NS; (b) key selectivity: the edit key
# v responds to neighbour prompts less than to the edited subject, so firing only above a threshold separates them; if
# neither works, the leak is in the key direction itself and only a training change (v9n) can fix it.
# Each variant re-installs the SAME saved edit through forward hooks on down_proj (set_stack([]) first):
#   out + m * sum_i s_i * u_i * g(a_i),  a_i = v_i . x (x = the down_proj input, float32),
#   g(a) = a                         when c = 0 (linear; m = 1 is the graded edit, checked against set_stack)
#   g(a) = a * [|a| >= c * tau_il]   when c > 0, tau_il = max over the rewrite prompt's CONTENT positions (format-A prefix,
#                                    special tokens out) of |a_i| on the ORIGINAL weights (the edit request itself, known
#                                    when editing; no test item). Both formats are scored with it; format A is not read.
# Primary c = 0.5 (fixed before any result); the other values are sensitivity only.
# Key ratios (original weights, format-A prefix; content tokens without the first, and the item's subject tokens): per item and per (stack entry, layer) max_t |a| / tau; reported by item
# kind (rewrite = 1 by construction, paraphrase, neighbour).
GATE_VARIANTS = (("lin", 1.0, 0.0), ("m0.5", 0.5, 0.0), ("m0.25", 0.25, 0.0),
                 ("c0.25", 1.0, 0.25), ("c0.5", 1.0, 0.5), ("c0.75", 1.0, 0.75), ("c0.9", 1.0, 0.9))
GATE_PRIMARY = "c0.5"
GATE_LIN_TOL = 0.05                 # |margin(lin hook) - margin(set_stack)| above this on any item -> warning


def gate_layers(stack, device):
    """{layer: [(entry i, u, v, scale)]} float32 on device"""
    per = {}
    for i, (edits, scale) in enumerate(stack):
        for e in edits:
            per.setdefault(int(e["layer"]), []).append(
                (i, torch.as_tensor(e["u"]).float().to(device), torch.as_tensor(e["v"]).float().to(device), float(scale)))
    return per


@torch.inference_mode()
def key_acts(ev, ids, V):
    """{layer: |x @ V_l| [T, n_l]} (float32 cpu) for one sequence on the current weights; V_l = [d_ff, n_l]"""
    got, hs = {}, []
    for l, Vl in V.items():
        def fn(mod, inp, out, l=l, Vl=Vl):
            got[l] = (inp[0][0].float() @ Vl).abs().cpu()
        fn._cfp = True
        hs.append(ev.down[l].register_forward_hook(fn))
    try:
        ev.nt.model(input_ids=torch.tensor([ids], device=ev.nt.device), use_cache=False, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    if set(got) != set(V):
        raise RuntimeError(f"key hooks fired on {sorted(got)} of {sorted(V)}")
    return got


@torch.inference_mode()
def raw_acts(ev, ids, layers):
    """{layer: x [T, d_ff]} (float32, on the device) for one sequence on the current weights"""
    got, hs = {}, []
    for l in layers:
        def fn(mod, inp, out, l=l):
            got[l] = inp[0][0].float().clone()
        fn._cfp = True
        hs.append(ev.down[l].register_forward_hook(fn))
    try:
        ev.nt.model(input_ids=torch.tensor([ids], device=ev.nt.device), use_cache=False, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    if set(got) != set(layers):
        raise RuntimeError(f"raw hooks fired on {sorted(got)} of {sorted(layers)}")
    return got


# proj variants (12-03 04:0x, literature pass 4: AlphaEdit's null-space idea with the keys to preserve = real same-relation
# neighbours). Training-free: v' = v - K^T (K K^T + lam I)^-1 K v per layer and entry, K = the down_proj inputs at the content
# positions (without the first) of the episode's DEV-half neighbour prompts (format A, original weights) - items every method
# may see while editing; the TEST-half neighbours are never used, so NS_test is the clean reading (NS over all neighbours
# mixes in the projected ones). "proj" then rescales s so that the rewrite prompt's subject-token response max|v'.x| equals
# max|v.x| (capped at PROJ_RESCALE_MAX); "proj_raw" keeps s.
PROJ_RIDGE = 1e-3                   # lam = PROJ_RIDGE * mean diag(K K^T)
PROJ_RESCALE_MAX = 8.0


def _gate_hook(U, Vm, S, thr):
    """out + (g(x @ Vm) * S) @ U^T in float32; thr = None (linear) or [n] thresholds on |a|"""
    def fn(mod, inp, out):
        _FIRES[0] += 1
        a = inp[0].float() @ Vm
        if thr is not None:
            a = a * (a.abs() >= thr).to(a.dtype)
        return (out.float() + (a * S) @ U.T).to(out.dtype)
    fn._cfp = True
    return fn


def hook_gate(ev, per, tau, m, c):
    if _HOOKS:
        raise RuntimeError("hooks are already on the evaluation target")
    for l, xs in per.items():
        U = torch.stack([x[1] for x in xs], 1)
        Vm = torch.stack([x[2] for x in xs], 1)
        S = torch.tensor([m * x[3] for x in xs], device=U.device, dtype=torch.float32)
        thr = (c * tau[l]).to(U.device) if c > 0 else None
        _HOOKS.append(ev.down[l].register_forward_hook(_gate_hook(U, Vm, S, thr)))
    ev.nt.invalidate_cache()


def process_gate(ctx, sel, out_dir, src):
    r, sid, kind = sel["r"], sel["sid"], sel["kind"]
    if kind != "rank1":
        raise RuntimeError(f"--gate takes rank-1 edits only (got {kind})")
    t0 = time.time()
    epi = ctx.episode(r)
    ev = ctx.ev
    to_original(ev)
    before = probe(ev, epi, ctx.count)
    with np.load(sel["npz"]) as z:
        stack, info = rank1_stack(z)
    per = gate_layers(stack, ev.nt.device)
    V = {l: torch.stack([x[2] for x in xs], 1) for l, xs in per.items()}
    variants, ratios, post_ref = {}, {}, None
    projc_only = bool(getattr(ctx, "projc_only", False))   # --gate-projc-only: lin, projc, projc_raw (no proj/projs/projn)
    projc_rec = None
    special = set(ev.nt.tokenizer.all_special_ids)
    tok = ev.nt.tokenizer
    # verification fix (12-03 03:2x): tau and the ratios come from CONTENT positions only = the format-A prefix (BOS + the raw
    # prompt) without special tokens. Format B's chat-template tokens ("user", "\n", "model") are the same in every item and
    # sit before the content, so a tau set there would make every neighbour's ratio >= 1 by construction.
    wts = {l: torch.tensor([abs(x[3]) * float(x[1].norm()) for x in xs]) for l, xs in per.items()}   # |s| * ||u|| per entry
    wcat = torch.cat([wts[l] for l in sorted(V)])

    # smoke fix (12-03 03:3x, 1.1_CFG_smoke): tau landed on the first content token ("The", position 0), a known
    # large-activation position shared by most prompts. tau now comes from the rewrite prompt's SUBJECT tokens (the key
    # position ROME/MEMIT use); ratios are reported over content positions without the first content token, and over each
    # item's own subject tokens where its subject is found.
    def masks_for(prompt, subj, expect=None, what="prompt"):
        """format-A prefix of any prompt -> (ids, content mask without the first content token, subject-token mask)"""
        pre, _ = prefix_text(tok, "A", prompt)
        enc = tok(pre, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc.input_ids)
        if expect is not None and ids != list(expect):
            raise RuntimeError(f"{what}: offset tokenisation differs from the scored prefix")
        ordinary = [x not in special for x in ids]
        if not any(ordinary):
            raise RuntimeError(f"{what}: no content token in the format-A prefix")
        first = ordinary.index(True)
        keep = [o and j != first for j, o in enumerate(ordinary)]
        sub = [False] * len(ids)
        at = pre.find(subj) if subj else -1
        if at >= 0:
            lo, hi = at, at + len(subj)
            sub = [o and (s < hi and e > lo) for o, (s, e) in zip(ordinary, enc.offset_mapping)]
        return ids, torch.tensor(keep), torch.tensor(sub)

    def content(iid, subj):
        t = epi["tok"][iid]["A"]["true"]
        return masks_for(next(it["prompt"] for it in epi["items"] if it["id"] == iid), subj,
                         expect=t["ids"][:t["n_prefix"]], what=iid)

    def ratio_rec(a, mask, tau_):
        if not bool(mask.any()):
            return None
        rr = torch.cat([a[l][mask].max(0).values / tau_[l].clamp_min(1e-12) for l in sorted(V)])
        return dict(mean=float(rr.mean()), median=float(rr.median()), max=float(rr.max()),
                    weighted_mean=float((rr * wcat).sum() / wcat.sum().clamp_min(1e-12)),
                    share_at_or_above={f"{c:g}": float((rr >= c).float().mean()) for _, _, c in GATE_VARIANTS if c > 0},
                    weighted_share_at_or_above={f"{c:g}": float(((rr >= c).float() * wcat).sum() / wcat.sum().clamp_min(1e-12))
                                                for _, _, c in GATE_VARIANTS if c > 0})
    try:
        acts, cont = {}, {}
        for it in epi["items"]:                        # keys on the original weights, every prefix position
            ids, keep, sub = content(it["id"], it.get("subject"))
            acts[it["id"]] = key_acts(ev, ids, V)
            cont[it["id"]] = (ids, keep, sub)
        rw = acts["target:rewrite"]
        rw_ids, rw_keep, rw_sub = cont["target:rewrite"]
        tau_mask = rw_sub if bool(rw_sub.any()) else rw_keep
        tau_basis_used = "subject tokens of the rewrite prompt" if bool(rw_sub.any()) else \
            "subject not found in the rewrite prompt: content tokens without the first"
        tau = {l: rw[l][tau_mask].max(0).values for l in V}          # [n_l] per layer
        pos = [j for j, k in enumerate(tau_mask.tolist()) if k]
        tau_where = {str(l): [{"pos": pos[int(j)], "token": tok.decode([rw_ids[pos[int(j)]]])}
                              for j in rw[l][tau_mask].argmax(0)] for l in sorted(V)}
        for it in epi["items"]:
            _, keep, sub = cont[it["id"]]
            ratios[it["id"]] = {"kind": it["kind"], "in_test": it["in_test"], "dropped": it["dropped"],
                                "subject_found": bool(sub.any()),
                                "content": ratio_rec(acts[it["id"]], keep, tau),
                                "subject": ratio_rec(acts[it["id"]], sub, tau)}
        ev.set_stack(stack)                            # as graded: the reference for the linear hook
        post_ref = score_items(ev, epi, ctx.count)
        ev.set_stack([])
        for name, m, c in (GATE_VARIANTS[:1] if getattr(ctx, "proj_only", False) else GATE_VARIANTS):
            hook_gate(ev, per, tau, m, c)
            try:
                f0 = _FIRES[0]
                post = score_items(ev, epi, ctx.count)
                fires = _FIRES[0] - f0
                # inside the edited forward (later layers see edited inputs): share of (entry, layer) whose content max
                # |v.x| reaches c * tau, per item kind (c = 0: reported against the same 0.5 reference, information only)
                cref = c if c > 0 else 0.5
                fired = {}
                for it in epi["items"]:
                    ids, keep, _ = cont[it["id"]]
                    a = {l: v[keep] for l, v in key_acts(ev, ids, V).items()}
                    rr = torch.cat([a[l].max(0).values / tau[l].clamp_min(1e-12) for l in sorted(V)])
                    fired.setdefault(it["kind"], []).append(float(((rr >= cref).float() * wcat).sum()
                                                                  / wcat.sum().clamp_min(1e-12)))
            finally:
                unhook(ev)
            if fires == 0:
                raise RuntimeError(f"variant {name}: the gate hooks did not fire")
            variants[name] = {"m": m, "c": c, "hook_calls": fires,
                              "summary": {f: summarize(epi["items"], post, f) for f in FORMATS},
                              "margins": {iid: {f: round(post[iid][f]["margin"], 5) for f in FORMATS} for iid in post},
                              "edited_forward_weighted_share_reaching": {"c_ref": cref,
                                                                         **{k: mean(v) for k, v in fired.items()}}}
        # proj variants (see PROJ_RIDGE). Three sets of keys to preserve, all read on the original weights (format A):
        #   proj   the DEV-half neighbour prompts, content positions without the first               (12-03 04:0x)
        #   projs  the DEV-half neighbour prompts, the neighbour's SUBJECT tokens only               (12-03 05:3x)
        #   projn  the session's own real neighbours (detail.v9n train + held_out_items statements of a v9n-line session):
        #          in v9nm* sessions names the original model listed and confirmed (nothing from the dataset or the dev set);
        #          in v9n_auto sessions also CounterFact development-record subjects (source "dataset", recorded in
        #          proj_rec.projn_name_sources) -- report those as the dataset-name variant; their subject tokens (12-03 05:3x)
        # Why the two new ones (45 v9 evaluation sessions read 12-03 05:3x): proj raised NS_test by +0.196 but PS fell by
        # 0.122; its rows include the relation words that every paraphrase shares. The subject-token sets remove only the
        # directions that name OTHER subjects, which a paraphrase of the edited subject does not contain.
        layers = sorted(per)
        dev_nb = [it for it in epi["items"] if it["kind"] == "neighbour" and it["in_dev"] and not it["dropped"]]
        proj_rec = {"n_dev_neighbours": len(dev_nb), "ridge": PROJ_RIDGE, "rescale_max": PROJ_RESCALE_MAX}
        ra_rw = raw_acts(ev, rw_ids, layers)

        def rows_of(specs):                            # [(ids, bool mask)] -> {layer: [rows [m_i, d_ff]]}
            out = {l: [] for l in layers}
            for ids_, mask in specs:
                if not bool(mask.any()):
                    continue
                ra = raw_acts(ev, ids_, layers)
                for l in layers:
                    out[l].append(ra[l][mask.to(ra[l].device)])
                del ra
            return out

        def run_proj(tag, rows):
            n_rows = sum(int(x.shape[0]) for x in rows[layers[0]]) if layers else 0
            if n_rows == 0:
                proj_rec[tag] = {"rows_per_layer": 0, "skipped": "no rows"}
                return
            per_p, per_r, ratios_s, vnorm = {}, {}, [], []
            for l in layers:
                Kl = torch.cat(rows[l]).double()                               # [m, d_ff]
                Gk = Kl @ Kl.T
                lam = PROJ_RIDGE * float(Gk.diagonal().mean())
                Ak = Gk + lam * torch.eye(Gk.shape[0], device=Gk.device, dtype=Gk.dtype)
                Hrw = ra_rw[l][tau_mask.to(ra_rw[l].device)]                  # rewrite prompt, subject tokens
                newp, newr = [], []
                for (i, u, v, s) in per[l]:
                    vd = v.double()
                    vp = (vd - Kl.T @ torch.linalg.solve(Ak, Kl @ vd)).float()
                    a0 = float((Hrw @ v).abs().max())
                    a1 = float((Hrw @ vp).abs().max())
                    ratio = min(PROJ_RESCALE_MAX, a0 / max(a1, 1e-12))
                    newp.append((i, u, vp, s * ratio))
                    newr.append((i, u, vp, s))
                    ratios_s.append(ratio)
                    vnorm.append(float(vp.norm() / v.norm().clamp_min(1e-12)))
                per_p[l], per_r[l] = newp, newr
                del Kl, Gk, Ak
            proj_rec[tag] = {"rows_per_layer": n_rows, "scale_ratio_mean": round(mean(ratios_s), 4),
                             "scale_ratio_max": round(max(ratios_s), 4),
                             "scale_ratio_capped": sum(1 for x in ratios_s if x >= PROJ_RESCALE_MAX),
                             "vnorm_ratio_mean": round(mean(vnorm), 4)}
            for name, pp in ((tag, per_p), (tag + "_raw", per_r)):
                hook_gate(ev, pp, tau, 1.0, 0.0)
                try:
                    f0 = _FIRES[0]
                    post = score_items(ev, epi, ctx.count)
                    fires = _FIRES[0] - f0
                finally:
                    unhook(ev)
                if fires == 0:
                    raise RuntimeError(f"variant {name}: the hooks did not fire")
                variants[name] = {"hook_calls": fires, "summary": {f: summarize(epi["items"], post, f) for f in FORMATS},
                                  "margins": {iid: {f: round(post[iid][f]["margin"], 5) for f in FORMATS} for iid in post}}

        # verification fix (12-03 05:5x): the subject-token sets use subject tokens AND the content mask without the first
        # content token (the position proj leaves out on purpose), so projs is a subset of proj's rows and projs - proj
        # reads as "relation words removed" only. Statements whose mask becomes empty are counted, not used.
        if dev_nb and not projc_only:
            run_proj("proj", rows_of([(cont[it["id"]][0], cont[it["id"]][1]) for it in dev_nb]))
            specs_s = [(cont[it["id"]][0], cont[it["id"]][2] & cont[it["id"]][1]) for it in dev_nb]
            proj_rec["projs_statements_empty"] = sum(1 for _, m_ in specs_s if not bool(m_.any()))
            run_proj("projs", rows_of(specs_s))
        v9n_rec = (r.get("detail") or {}).get("v9n") or {}
        named_src = [x for x in (v9n_rec.get("train") or []) + (v9n_rec.get("held_out_items") or [])
                     if isinstance(x, dict) and x.get("statement") and x.get("name")]
        named = [(x["statement"], x["name"]) for x in named_src]
        proj_rec["n_listed_names"] = len(named)
        # verification fix (12-03 05:5x): a v9nm-line session's names are model-listed; a v9n_auto session's include
        # CounterFact development-record subjects (source "dataset", benchmark-side information) -> recorded per source
        srcs = {}
        for x in named_src:
            srcs[str(x.get("source"))] = srcs.get(str(x.get("source")), 0) + 1
        proj_rec["projn_name_sources"] = srcs
        proj_rec["projn_dataset_records_used"] = srcs.get("dataset", 0)
        if named and not projc_only:
            specs = []
            for st, nm in named:
                ids_, keep_, sub_ = masks_for(st, nm, what=f"listed name {nm!r}")
                specs.append((ids_, sub_ & keep_))
            proj_rec["projn_statements_empty"] = sum(1 for _, m_ in specs if not bool(m_.any()))
            run_proj("projn", rows_of(specs))

        def run_projc():                               # see PROJC_RIDGE; the whitened keys come from projc_prepare
            pc = ctx.projc.get(sid)
            if pc is None:
                raise RuntimeError(f"projc: no whitened keys prepared for session {sid}")
            per_c, per_r, by_layer = {}, {}, {}
            ratios_c, vnr, resid, resid32 = [], [], [], []
            for l in layers:
                got = pc.get(l) or []
                if len(got) != len(per[l]):
                    raise RuntimeError(f"projc: {len(got)} prepared keys for {len(per[l])} entries at layer {l}")
                Hrw = ra_rw[l][tau_mask.to(ra_rw[l].device)]  # rewrite prompt, tau_mask positions, original weights
                newc, newr, rl = [], [], []
                for (i, u, v, s), g in zip(per[l], got):
                    if not torch.equal(g["v"], v.detach().cpu()):
                        raise RuntimeError(f"projc: the prepared key of entry {i} layer {l} is not this session's v")
                    v2 = g["v2"].to(v.device)
                    a0 = float((Hrw @ v).abs().max())
                    a1 = float((Hrw @ v2).abs().max())
                    ratio = a0 / max(a1, 1e-12)        # no cap (plan)
                    newc.append((i, u, v2, s * ratio))
                    newr.append((i, u, v2, s))
                    rl.append(ratio)
                    vnr.append(g["vnorm_ratio"])
                    resid.append(g["residual"])
                    resid32.append(g["residual_f32"])
                per_c[l], per_r[l] = newc, newr
                ratios_c += rl
                by_layer[str(l)] = {"scale_ratio_mean": round(mean(rl), 4), "scale_ratio_max": round(max(rl), 4),
                                    "vnorm_ratio_mean": round(mean([g["vnorm_ratio"] for g in got]), 4),
                                    "vnorm_ratio_max": round(max(g["vnorm_ratio"] for g in got), 4),
                                    "residual_max": max(g["residual"] for g in got)}
            rec = {"ridge": PROJC_RIDGE, "subject_found": bool(rw_sub.any()),
                   "rescale_basis": "subject tokens of the rewrite prompt" if bool(rw_sub.any()) else
                   "subject not found in the rewrite prompt: content tokens without the first (content mask)",
                   "n_entries": len(ratios_c), "scale_ratio_mean": round(mean(ratios_c), 4),
                   "scale_ratio_max": round(max(ratios_c), 4), "scale_ratio_min": round(min(ratios_c), 4),
                   "scale_ratio_above_8": sum(1 for x in ratios_c if x > 8.0), "scale_ratio_zero": sum(1 for x in ratios_c if x == 0),
                   "vnorm_ratio_mean": round(mean(vnr), 4), "vnorm_ratio_max": round(max(vnr), 4),
                   "residual_max": max(resid), "residual_f32_max": max(resid32), "by_layer": by_layer,
                   "note": "scale_ratio = max|H v| / max|H v''| on tau_mask (projc's s multiplier); vnorm_ratio = |v'| / |v| "
                           "of the raw solve; residual = |(C + lam I) v' - v| / |v|"}
            for name, pp in (("projc", per_c), ("projc_raw", per_r)):
                hook_gate(ev, pp, tau, 1.0, 0.0)
                try:
                    f0 = _FIRES[0]
                    post = score_items(ev, epi, ctx.count)
                    fires = _FIRES[0] - f0
                finally:
                    unhook(ev)
                if fires == 0:
                    raise RuntimeError(f"variant {name}: the hooks did not fire")
                variants[name] = {"hook_calls": fires, "summary": {f: summarize(epi["items"], post, f) for f in FORMATS},
                                  "margins": {iid: {f: round(post[iid][f]["margin"], 5) for f in FORMATS} for iid in post}}
            return rec

        if projc_only:
            projc_rec = run_projc()
    finally:
        try:
            rs = restore_check(ctx, epi, before)
        except Exception as e:                         # noqa: BLE001
            rs = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        ctx.restore_ok = rs["ok"]
    lin_diff = max(abs(variants["lin"]["margins"][iid][f] - post_ref[iid][f]["margin"]) for iid in post_ref for f in FORMATS)
    # smoke fix (12-03 03:3x): set_stack rounds W + s u v^T to bfloat16, the hook adds the exact float32 delta, so margins
    # differ by up to ~0.6 with identical ES/PS/NS (smoke). The check is now: no format-B margin changes sign between the
    # two (that would change a scored item); the largest difference stays recorded.
    lin_flips = sorted(iid for iid in post_ref
                       if (variants["lin"]["margins"][iid]["B"] > 0) != (post_ref[iid]["B"]["margin"] > 0))
    warnings = []
    if lin_flips:
        warnings.append(f"linear hook vs set_stack: {len(lin_flips)} format-B item(s) change sign: {lin_flips[:5]}")
    if not rs["ok"]:
        warnings.append("restore check failed")
    ref_summary = {f: summarize(epi["items"], post_ref, f) for f in FORMATS}
    mem = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
    res = {"tool": "cf_prob_rescore --gate", "scorer": SCORER, "created_at": C.now_kst(), "device": ctx.device,
           "run_id": r.get("run_id") or src.name, "session_id": sid, "arm": r.get("arm"), "version": r.get("version"),
           "task": r.get("task"), "split": r.get("split"), "episode": r.get("episode"), "episode_id": r.get("episode_id"),
           "seed": r.get("seed"), "case_id": epi["case_id"], "subject": epi["subject"], "target_true": epi["target_true"],
           "target_new": epi["target_new"], "edits_npz_sha256": C.sha256_file(sel["npz"]), "edit_info": info,
           "string_scores": {"test_reward": r.get("test_reward"), "test_target_success": r.get("test_target_success"),
                             "test_control_kept": r.get("test_control_kept")},
           "status": "warn" if warnings else "ok", "warnings": warnings, "primary": GATE_PRIMARY,
           "variants_def": [{"name": n, "m": m, "c": c} for n, m, c in GATE_VARIANTS],
           "tau_basis": tau_basis_used + " (format-A prefix, original weights); both formats are scored with this tau "
                        "(format A results are recorded, not interpreted); ratios: 'content' = content tokens without the "
                        "first one, 'subject' = the item's own subject tokens",
           "tau": {str(l): [round(float(x), 6) for x in tau[l]] for l in sorted(tau)}, "tau_where": tau_where,
           "entry_weights_abs_s_norm_u": {str(l): [round(float(x), 6) for x in wts[l]] for l in sorted(wts)},
           "key_ratios": ratios, "as_graded": ref_summary, "variants": variants, "proj": proj_rec,
           "sanity": {"lin_vs_set_stack_max_margin_diff": lin_diff, "lin_vs_set_stack_sign_flips_B": lin_flips,
                      "restore": rs},
           "max_memory_allocated_gib": mem, "seconds": round(time.time() - t0, 2)}
    if projc_rec is not None:
        res["projc"] = projc_rec
    write_json_atomic(out_dir / "sessions" / sid / "cf_gate.json", res)
    return res


def aggregate_gate(out_dir, src, extra):
    recs = [C.read_json(p) for p in sorted((out_dir / "sessions").glob("*/cf_gate.json"))]
    recs = [x for x in recs if isinstance(x, dict)]
    # verification fix (12-03 03:2x), criterion changed after the smoke (03:3x): a session where the linear hook changes the
    # sign of any format-B margin against the graded install is counted and left out; variants are read against "lin"
    ok_restore = [x for x in recs if x["status"] in ("ok", "warn") and x["sanity"]["restore"].get("ok")]
    lin_bad = sorted(x["session_id"] for x in ok_restore if x["sanity"].get("lin_vs_set_stack_sign_flips_B"))
    use = [x for x in ok_restore if x["session_id"] not in lin_bad]
    by_arm = {}
    for arm in sorted({str(x.get("arm")) for x in use}):
        g = [x for x in use if str(x.get("arm")) == arm]
        a = {"n_sessions": len(g)}
        for f in FORMATS:
            rows = {"as_graded": {k: mean([x["as_graded"][f][k] for x in g]) for k in SCALARS}}
            rows["as_graded"]["NS_test"] = mean([x["as_graded"][f]["subsets"]["NS_test"]["value"] for x in g])
            # every variant is averaged over the sessions that have it (n_sessions per row): --gate-proj-only runs hold
            # only "lin" of the strength/threshold set, and projn exists only for sessions with model-listed names
            names = [n for n, _, _ in GATE_VARIANTS] + ["proj", "proj_raw", "projs", "projs_raw", "projn", "projn_raw",
                                                        "projc", "projc_raw"]
            for n in names:
                gn = [x for x in g if n in x["variants"]]
                if not gn:
                    continue
                rows[n] = {k: mean([x["variants"][n]["summary"][f][k] for x in gn]) for k in SCALARS}
                rows[n]["NS_test"] = mean([x["variants"][n]["summary"][f]["subsets"]["NS_test"]["value"] for x in gn])
                rows[n]["n_sessions"] = len(gn)
                if n != "lin":                         # the same sessions' "lin" row, for a paired reading
                    rows[n]["lin_same_sessions"] = {
                        "ES": mean([x["variants"]["lin"]["summary"][f]["ES"] for x in gn]),
                        "PS": mean([x["variants"]["lin"]["summary"][f]["PS"] for x in gn]),
                        "NS_test": mean([x["variants"]["lin"]["summary"][f]["subsets"]["NS_test"]["value"] for x in gn])}
            for row in rows.values():
                row["S_literature"] = (None if any(row[k] is None for k in ("ES", "PS", "NS")) else
                                       0.0 if min(row["ES"], row["PS"], row["NS"]) <= 0 else
                                       3.0 / (1 / row["ES"] + 1 / row["PS"] + 1 / row["NS"]))
            a[f] = rows
        kr = {}
        for kind in ("paraphrase", "neighbour"):
            for basis in ("content", "subject"):
                its = [v[basis] for x in g for v in x["key_ratios"].values()
                       if v["kind"] == kind and not v["dropped"] and v.get(basis)]
                kr[f"{kind}_{basis}"] = {
                    "n_items": len(its), "mean_of_mean": mean([v["mean"] for v in its]),
                    "mean_of_median": mean([v["median"] for v in its]),
                    "mean_of_weighted_mean": mean([v["weighted_mean"] for v in its]),
                    "share_at_or_above": {k: mean([v["share_at_or_above"][k] for v in its])
                                          for k in (its[0]["share_at_or_above"] if its else {})},
                    "weighted_share_at_or_above": {k: mean([v["weighted_share_at_or_above"][k] for v in its])
                                                   for k in (its[0]["weighted_share_at_or_above"] if its else {})}}
        a["key_ratios"] = kr
        a["edited_forward_weighted_share_reaching"] = {
            n: {k: mean([x["variants"][n]["edited_forward_weighted_share_reaching"].get(k) for x in g if n in x["variants"]])
                for k in ("rewrite", "paraphrase", "neighbour")}
            for n, _, _ in GATE_VARIANTS if any(n in x["variants"] for x in g)}
        pcs = [x["projc"] for x in g if x.get("projc")]
        if pcs:                                        # --gate-projc-only sessions only
            a["projc"] = {"n_sessions": len(pcs), "scale_ratio_mean": mean([p["scale_ratio_mean"] for p in pcs]),
                          "scale_ratio_max": max(p["scale_ratio_max"] for p in pcs),
                          "scale_ratio_above_8": sum(p["scale_ratio_above_8"] for p in pcs),
                          "vnorm_ratio_mean": mean([p["vnorm_ratio_mean"] for p in pcs]),
                          "residual_max": max(p["residual_max"] for p in pcs),
                          "sessions_rescaled_on_content_mask": sorted(x["session_id"] for x in g
                                                                      if x.get("projc") and not x["projc"]["subject_found"])}
        by_arm[arm] = a
    summ = dict(extra, tool="cf_prob_rescore --gate", scorer=SCORER, created_at=C.now_kst(),
                source_run=str(src.relative_to(C.ROOT)) if C.ROOT in src.parents else str(src),
                script_sha256=C.sha256_file(Path(__file__).resolve()), n_scored=len(recs), n_used=len(use),
                excluded_lin_sign_flip=lin_bad,
                status_counts=dict(Counter(x["status"] for x in recs)), primary=GATE_PRIMARY,
                max_lin_vs_set_stack=max([x["sanity"]["lin_vs_set_stack_max_margin_diff"] for x in recs] or [0]),
                max_memory_allocated_gib=max([x.get("max_memory_allocated_gib") or 0 for x in recs] or [0]),
                by_arm=by_arm)
    write_json_atomic(out_dir / "cf_gate_summary.json", summ)
    return summ


# ---------------------------------------------------------------- projc: covariance-whitened keys (no training)
# Plan: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, "12-03 05:44 사전 등록: 공분산으로 희게 만든 열쇠(projc)".
# Why. The distilled key v of our rank-1 edit dW = s u v^T responds to "this kind of subject" (neighbour subject tokens fire
# it 2.15x as strongly as the edited subject on average). ROME and MEMIT use C^-1 k as the key, C = the second moment of the
# down_proj input over ordinary text: directions common in ordinary text are pressed down, the subject's own remain.
# Here, per layer l and saved stack entry: v' = (C_l + PROJC_RIDGE * mean diag(C_l) I)^-1 v (float64 Cholesky; LU solve if
# the factorisation fails), then
#   projc      s rescaled so that the rewrite prompt's max |H v'| over tau_mask (its subject tokens; content tokens without
#              the first when the subject is not found, recorded) equals the original max |H v|; no cap (v' has an
#              arbitrary size, so a cap would be arbitrary too); the ratios are recorded
#   projc_raw  ||v'|| = ||v||, s unchanged
# Both install the SAME normalised vector v'' = v' ||v|| / ||v'|| (float32); projc's ratio is computed with it, which is the
# same edit as v' with the ratio computed on v' (the scale cancels) and keeps the float32 values in v's range.
# No neighbour, dev item or dataset information is used: only C (ordinary text) and the edit request's own prompt.
PROJC_RIDGE = 1e-3
# C_l exactly as baseline_memit.mom2() (branch daehanwon/1.1-memit-plain, commit c5d76dd), copied (this file must not
# import that branch's module): the same MOM2 settings, document choice (seeded permutation, rows under 200 characters and
# documents under min_doc_tokens skipped, BOS + the first seq_len - 1 tokens, the last window cut so the total is exactly
# n_tokens), the same tokenizer (AutoTokenizer of the pinned snapshot, as wsp_core.LM), the same cache folder and file names,
# C = sum over every position of k k^T (float32 accumulation, TF32 off by wsp_core) / n_tokens. The layers already cached
# (2-10 on cs103) are read as they are; --mom2-fill computes the missing ones.
# ONE DIFFERENCE (recorded in each new file's "model" field and in mom2_fill.json): mom2() ran on the float32 build model
# (wsp_core.LM: the released bfloat16 weights in float32, float32 activations); --mom2-fill runs on the bfloat16 evaluation
# target (wsp_core.EvalTarget = IWIBench NativeTarget, eager attention), whose down_proj inputs are bfloat16 (cast to float32
# before the product). Loading the float32 model (~16 GiB) would not fit the ~15 GiB budget next to the accumulators. The
# size of the difference is measured: the first pass also recomputes the cached layer MOM2_CHECK_LAYER on the evaluation
# target and compares it with the cached file (relative Frobenius difference, and the whitened directions of seeded random
# vectors) -- written to mom2_fill.json only, the cached file is never replaced.
MOM2 = {"dataset": "EleutherAI/wikitext_document_level", "config": "wikitext-103-raw-v1", "split": "train",
        "n_tokens": 500_000, "seq_len": 512, "min_doc_tokens": 64, "seed": 20261202}
MOM2_DIR = C.V / "runs" / "_cache" / "mom2"
WIKI_GLOBS = (
    "hub/datasets--EleutherAI--wikitext_document_level/snapshots/*/{cfg}/*{split}*.parquet",
    "datasets/EleutherAI___wikitext_document_level/{cfg}/**/*{split}*.arrow",
    "hub/datasets--Salesforce--wikitext/snapshots/*/{cfg}/*{split}*.parquet",
    "hub/datasets--EleutherAI--wikitext_document_level/snapshots/*/wikitext-2-raw-v1/*{split}*.parquet",
    "datasets/EleutherAI___wikitext_document_level/wikitext-2-raw-v1/**/*{split}*.arrow",
)
# GPU memory plan of --mom2-fill (RTX PRO 6000, measured 12-03: the evaluation target holds 9.67 GiB after loading): one
# float32 [d_mlp, d_mlp] accumulator per layer of the pass (10240^2 x 4 B = 0.39 GiB), activations of one 512-token
# sequence < 0.3 GiB. 9 layers per pass (+ the check layer in the first) = 3.9 GiB -> about 14 GiB at most; a pass is refused
# before it starts when memory_allocated + accumulators + MOM2_MARGIN_GIB would pass MOM2_GPU_BUDGET_GIB. Each pass runs the
# forward only up to its deepest layer (stopped by an exception from that layer's hook, as mom2()).
MOM2_LAYERS_PER_PASS = 9
MOM2_GPU_BUDGET_GIB = 15.0
MOM2_MARGIN_GIB = 0.75
MOM2_CHECK_LAYER = 10
MOM2_SMOKE_DOCS = 16                # --smoke: the first pass on the first 16 documents, nothing written to the cache
MOM2_CHECK_VECTORS = 8
MOM2_MODEL_NOTE = ("bfloat16 evaluation target (wsp_core.EvalTarget = IWIBench NativeTarget, eager attention); down_proj "
                   "inputs cast to float32 before the product")
MOM2_MODEL_NOTE_OLD = "float32 build model (wsp_core.LM; baseline_memit.mom2, branch daehanwon/1.1-memit)"


def mom2_cache_name(layer, n_tokens, seq_len, seed, cfg, split):
    """baseline_memit.mom2_cache_name (c5d76dd), copied"""
    rev = C.TARGET_REVISION[:8]
    model = C.TARGET_ID.split("/")[-1]
    return f"{model}@{rev}__down_proj_in__L{layer}__wikitext_doc_{cfg}_{split}__n{n_tokens}__seq{seq_len}__seed{seed}.pt"


def mom2_path(layer):
    return MOM2_DIR / mom2_cache_name(layer, MOM2["n_tokens"], MOM2["seq_len"], MOM2["seed"], MOM2["config"], MOM2["split"])


def _wiki_files():
    """baseline_memit._wiki_files (c5d76dd), copied"""
    root = T._hf_home()
    tried = []
    for pat in WIKI_GLOBS:
        p = str(root / pat.format(cfg=MOM2["config"], split=MOM2["split"]))
        tried.append(p)
        files = sorted(glob.glob(p, recursive=True))
        if files:
            d = os.path.dirname(files[0])
            return [f for f in files if os.path.dirname(f) == d]
    raise FileNotFoundError(f"{MOM2['dataset']} not found in the local HF cache (nothing is downloaded); tried {tried}")


def _wiki_pages(files):
    """baseline_memit._wiki_pages (c5d76dd), copied"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pages = []
    for f in files:
        if f.endswith(".parquet"):
            tab = pq.read_table(f)
        else:
            try:
                tab = pa.ipc.open_stream(f).read_all()
            except pa.ArrowInvalid:
                tab = pa.ipc.open_file(f).read_all()
        col = "page" if "page" in tab.column_names else "text"
        pages += tab.column(col).to_pylist()
    return pages


def mom2_seqs():
    """the token windows of baseline_memit.mom2(), line for line (same tokenizer construction as wsp_core.LM)"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.target_snapshot())
    files = _wiki_files()
    pages = _wiki_pages(files)
    rec = {"source_files": [str(Path(f).relative_to(T._hf_home())) for f in files], "n_pages_in_split": len(pages)}
    rng = np.random.default_rng(MOM2["seed"])
    seqs, n = [], 0
    for i in rng.permutation(len(pages)).tolist():
        if n >= MOM2["n_tokens"]:
            break
        text = pages[i]
        if len(text.strip()) < 200:
            continue
        ids = list(tok(text[:MOM2["seq_len"] * 10], add_special_tokens=False).input_ids)[:MOM2["seq_len"] - 1]
        if len(ids) < MOM2["min_doc_tokens"]:
            continue
        seq = [tok.bos_token_id] + ids
        seq = seq[:MOM2["n_tokens"] - n]
        seqs.append(seq)
        n += len(seq)
    del pages
    h = hashlib.sha256()
    for s in seqs:
        h.update(np.asarray(s, np.int64).tobytes())
    rec.update({"n_docs": len(seqs), "n_tokens_used": n, "windows_sha256": h.hexdigest(),
                "bos_token_id": tok.bos_token_id, "tokenizer": type(tok).__name__})
    return seqs, n, rec


class _Stop(Exception):
    pass


def ridge_factor(Cl, dev):
    """A = C + PROJC_RIDGE * mean diag(C) I in float64 on dev, and its Cholesky factor (None when it fails)"""
    A = Cl.to(device=dev, dtype=torch.float64, copy=True)
    md = float(A.diagonal().mean())
    lam = PROJC_RIDGE * md
    A.diagonal().add_(lam)
    L, info = torch.linalg.cholesky_ex(A)
    if int(info) != 0:
        del L
        L = None
    return A, L, {"mean_diag": md, "lam": lam, "solver": "cholesky" if L is not None else f"lu (cholesky info {int(info)})"}


def ridge_solve(A, L, V):
    """X = A^-1 V (float64), the Cholesky factor when there is one"""
    return torch.cholesky_solve(V, L) if L is not None else torch.linalg.solve(A, V)


@torch.no_grad()
def mom2_compare(Cb, Cf, dev):
    """the evaluation-target C (Cb) against the cached build-model C (Cf) of the same layer: what projc would feel"""
    out = {}
    Db, Df = Cb.to(dev, torch.float64), Cf.to(dev, torch.float64)
    out["rel_frobenius"] = float((Db - Df).norm() / Df.norm())
    db, df = Db.diagonal(), Df.diagonal()
    out["diag_rel_abs_mean"] = float((db - df).abs().mean() / df.abs().mean())
    out["mean_diag"] = {"eval_target": float(db.mean()), "cached": float(df.mean())}
    del Db, Df, db, df
    torch.cuda.empty_cache()
    g = torch.Generator(device="cpu").manual_seed(MOM2["seed"])
    G = torch.randn(Cb.shape[0], MOM2_CHECK_VECTORS, generator=g, dtype=torch.float64).to(dev)
    W = {}
    for name, Cl in (("eval_target", Cb), ("cached", Cf)):
        A, L, info = ridge_factor(Cl, dev)
        W[name] = ridge_solve(A, L, G)
        out[f"solver_{name}"] = info["solver"]
        del A, L
        torch.cuda.empty_cache()
    wb, wf = W["eval_target"], W["cached"]
    out["whitened_random_rel_diff"] = [round(float(x), 6) for x in (wb - wf).norm(dim=0) / wf.norm(dim=0)]
    out["whitened_random_cos"] = [round(float(x), 6) for x in
                                  (wb * wf).sum(0) / (wb.norm(dim=0) * wf.norm(dim=0)).clamp_min(1e-300)]
    out["note"] = (f"{MOM2_CHECK_VECTORS} seeded N(0, I) vectors g; w = (C + {PROJC_RIDGE} mean diag(C) I)^-1 g with each C; "
                   "rel diff = |w_eval - w_cached| / |w_cached|")
    return out


def mom2_fill(ev, smoke, prog):
    """compute and cache C for every layer whose file is missing; returns the record (mom2_fill.json)"""
    t0 = time.time()
    to_original(ev)
    dev = ev.nt.device
    n_layers = len(ev.down)
    d = int(ev.down[0].weight.shape[1])
    have = [l for l in range(n_layers) if mom2_path(l).exists()]
    missing = [l for l in range(n_layers) if l not in have]
    rec = {"tool": "cf_prob_rescore --mom2-fill", "created_at": C.now_kst(), "status": "running", "smoke": smoke,
           "settings": dict(MOM2), "cache_dir": str(MOM2_DIR.relative_to(C.ROOT)) if C.ROOT in MOM2_DIR.parents
           else str(MOM2_DIR), "model": MOM2_MODEL_NOTE, "d_mlp": d, "n_layers": n_layers,
           "layers_present_before": have, "layers_missing_before": missing, "layers_per_pass": MOM2_LAYERS_PER_PASS,
           "gpu_budget_gib": MOM2_GPU_BUDGET_GIB, "deviation": "the cached layers were computed by baseline_memit.mom2() "
           f"on the {MOM2_MODEL_NOTE_OLD}; the layers written here on the {MOM2_MODEL_NOTE} (see check)"}
    if not missing:
        rec.update(status="nothing to do", seconds=round(time.time() - t0, 1))
        return rec
    seqs, n, srec = mom2_seqs()
    rec["windows"] = srec
    source = ",".join(srec["source_files"])
    log(f"[mom2] {srec['n_docs']} wikitext windows, {n} token positions; missing layers {missing}")
    # the cached files must come from the same text files and token count (the same windows, as one code made them)
    bad = []
    for l in have:
        dd = torch.load(mom2_path(l), map_location="cpu", weights_only=True, mmap=True)
        if int(dd["count"]) != n or dd.get("source") != source:
            bad.append({"layer": l, "count": int(dd["count"]), "source": dd.get("source")})
        del dd
    if bad:
        rec.update(status="refused", reason=f"cached files differ from these windows (count {n}, source {source})",
                   differing=bad, seconds=round(time.time() - t0, 1))
        return rec
    check = MOM2_CHECK_LAYER if MOM2_CHECK_LAYER in have else None
    if smoke:
        seqs = seqs[:MOM2_SMOKE_DOCS]
        n = sum(len(s) for s in seqs)
    groups = [missing[i:i + MOM2_LAYERS_PER_PASS] for i in range(0, len(missing), MOM2_LAYERS_PER_PASS)]
    if smoke:
        groups = groups[:1]
    rec["passes"], rec["written"], rec["kept_existing"] = [], [], []
    per_gib = d * d * 4 / 2**30
    steps, k = len(groups) * len(seqs), 0
    for p, g in enumerate(groups):
        layers = sorted(set(g) | ({check} if (p == 0 and check is not None) else set()))
        now = torch.cuda.memory_allocated() / 2**30
        plan = now + len(layers) * per_gib + MOM2_MARGIN_GIB
        if plan > MOM2_GPU_BUDGET_GIB:
            rec.update(status="refused", reason=f"pass {p + 1}: {now:.2f} GiB allocated + {len(layers)} x {per_gib:.2f} GiB "
                       f"+ margin {MOM2_MARGIN_GIB} = {plan:.2f} GiB > budget {MOM2_GPU_BUDGET_GIB}",
                       seconds=round(time.time() - t0, 1))
            return rec
        tp = time.time()
        torch.cuda.reset_peak_memory_stats()
        acc = {l: torch.zeros(d, d, device=dev, dtype=torch.float32) for l in layers}
        hooks = []
        for l in layers:
            def kh(mod, inp, out, l=l):
                x = inp[0][0].float()
                acc[l].addmm_(x.T, x)
            kh._cfp = True
            hooks.append(ev.down[l].register_forward_hook(kh))

        def stop(mod, inp, out):
            raise _Stop()
        stop._cfp = True
        hooks.append(ev.layers[max(layers)].register_forward_hook(stop))
        fwd = 0
        try:
            with torch.no_grad():                      # as mom2() (the accumulators are ordinary tensors)
                for j, seq in enumerate(seqs):
                    try:
                        ev.nt.model(input_ids=torch.tensor([seq], device=dev), use_cache=False, logits_to_keep=1)
                    except _Stop:
                        pass
                    fwd += 1
                    prog.tokens(len(seq), 0)
                    k += 1
                    if j % 100 == 0:
                        prog.update(stage=f"pass {p + 1}/{len(groups)} layers {layers}", n=steps, k=k,
                                    last_progress_at=C.now_kst())
        finally:
            for h in hooks:
                h.remove()
            ev.nt.invalidate_cache()
        peak = torch.cuda.max_memory_allocated() / 2**30
        prec = {"pass": p + 1, "layers": layers, "deepest_layer": max(layers), "forwards": fwd,
                "seconds_forward": round(time.time() - tp, 1), "max_memory_allocated_gib": round(peak, 3),
                "planned_gib": round(plan, 3)}
        MOM2_DIR.mkdir(parents=True, exist_ok=True)
        cb = None
        for l in layers:
            Cl = acc.pop(l).div_(n).cpu()
            if l == check:
                cb = Cl
                continue
            if smoke:
                prec.setdefault("smoke_not_written", []).append(l)
                continue
            path = mom2_path(l)
            if path.exists():                          # written meanwhile by another process: never replaced
                rec["kept_existing"].append(l)
                continue
            tmp = path.with_name(path.name + f".tmp{os.getpid()}")
            torch.save({"C": Cl, "count": n, "source": source, "model": MOM2_MODEL_NOTE,
                        "tool": "cf_prob_rescore --mom2-fill", "windows_sha256": srec["windows_sha256"],
                        "created_at": C.now_kst()}, tmp)
            os.replace(tmp, path)
            rec["written"].append(l)
        acc.clear()                                    # (every accumulator popped above; the hook closure reads acc)
        torch.cuda.empty_cache()
        if cb is not None and not smoke:
            cf = torch.load(mom2_path(check), map_location="cpu", weights_only=True)["C"].float()
            rec["check"] = dict(layer=check, **mom2_compare(cb, cf, dev))
            del cf
            torch.cuda.empty_cache()
            log(f"[mom2] check layer {check}: relative Frobenius difference eval target vs cached "
                f"{rec['check']['rel_frobenius']:.4g}, whitened random vectors rel diff "
                f"{max(rec['check']['whitened_random_rel_diff']):.4g} (max)")
        del cb
        prec["seconds"] = round(time.time() - tp, 1)
        rec["passes"].append(prec)
        log(f"[mom2] pass {p + 1}/{len(groups)} layers {layers}: {fwd} forwards, {prec['seconds']} s, "
            f"max_memory_allocated {prec['max_memory_allocated_gib']} GiB")
    to_original(ev)
    rec["down_proj_equal_to_original"] = all(torch.equal(m.weight, w0) for m, w0 in zip(ev.down, ev.W0))
    rec["layers_present_after"] = [l for l in range(n_layers) if mom2_path(l).exists()]
    rec["status"] = "smoke" if smoke else ("ok" if len(rec["layers_present_after"]) == n_layers else "incomplete")
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def mom2_main(args):
    """--mom2-fill: no source run; output (mom2_fill.json, progress) in $RUN_DIR or --out-dir"""
    job_dir = os.environ.get("RUN_DIR")
    srcs = [project_path(p).resolve() for p in args.run_dir]
    if job_dir:
        srcs = [p for p in srcs if p != Path(job_dir).resolve()]
    if srcs:
        sys.exit(f"refused: --mom2-fill reads no source run (got --run-dir {[str(p) for p in srcs]})")
    if args.gate or args.gate_proj_only or args.gate_projc_only or args.arms or args.limit is not None:
        sys.exit("refused: --mom2-fill takes none of --gate, --gate-proj-only, --gate-projc-only, --arms, --limit")
    if args.out_dir:
        out = project_path(args.out_dir).resolve()
    elif job_dir:
        out = Path(job_dir).resolve()
    else:
        sys.exit("refused: --out-dir is required outside run.py")
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    out.mkdir(parents=True, exist_ok=True)
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    prog.update(stage="load", n=0, k=0, errors=0, last_progress_at=C.now_kst())
    ev = C.EvalTarget(counter=prog.tokens)
    torch.cuda.empty_cache()
    log(f"evaluation target loaded on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}; "
        f"memory_allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, max {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    load_peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    rec = mom2_fill(ev, smoke, prog)                   # (each pass resets the peak counter: the overall max is taken here)
    rec["script_sha256"] = C.sha256_file(Path(__file__).resolve())
    rec["load_max_memory_allocated_gib"] = round(load_peak, 3)
    rec["max_memory_allocated_gib"] = round(max([load_peak, torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available()
                                                 else 0.0] + [p["max_memory_allocated_gib"] for p in rec.get("passes", [])]), 3)
    write_json_atomic(out / "mom2_fill.json", rec)
    log(f"[mom2] {rec['status']}: written {rec.get('written')}, present after {rec.get('layers_present_after')}"
        + (f"; {rec.get('reason')}" if rec.get("reason") else ""))
    ok = rec["status"] in ("ok", "nothing to do", "smoke")
    prog.update(stage="done" if ok else f"stopped: {rec['status']}", last_progress_at=C.now_kst())
    return 0 if ok else 1


def projc_layers_needed(sel):
    need = set()
    for s in sel:
        with np.load(s["npz"]) as z:
            need |= {int(m.group(2)) for k in z.files for m in [RANK1_V.match(k)] if m}
    return sorted(need)


@torch.no_grad()
def projc_prepare(sel, dev):
    """One factorisation per layer for the whole process: every v of every session to score is whitened together (C_l is
    read from disk, factorised on the GPU in float64, used, freed; nothing kept but the whitened vectors). Memory: A and its
    Cholesky factor, 2 x 10240^2 x 8 B = 1.6 GiB on the GPU at a time (34 factors kept would be 27 GiB); time: 34 disk reads
    of 0.4 GB and 34 factorisations once per process instead of once per session.
    -> ({sid: {layer: [dict(v, v2, vnorm_ratio, residual, residual_f32)] in gate_layers order}}, record)"""
    t0 = time.time()
    cols = {}
    for s in sel:
        with np.load(s["npz"]) as z:
            stack, _ = rank1_stack(z)
        for l, xs in gate_layers(stack, "cpu").items():
            for j, x in enumerate(xs):
                cols.setdefault(l, []).append((s["sid"], j, x[2]))
    missing = [l for l in sorted(cols) if not mom2_path(l).exists()]
    if missing:
        raise RuntimeError(f"projc: no C for layers {missing} in {MOM2_DIR} (fill with --mom2-fill)")
    out = {s["sid"]: {} for s in sel}
    lrec, counts, sources = {}, set(), set()
    for l in sorted(cols):
        tl = time.time()
        dd = torch.load(mom2_path(l), map_location="cpu", weights_only=True)
        counts.add(int(dd["count"]))
        sources.add(dd.get("source"))
        A, L, info = ridge_factor(dd["C"].float(), dev)
        V = torch.stack([v for _, _, v in cols[l]], 1).to(dev, torch.float64)
        X = ridge_solve(A, L, V)
        vn = V.norm(dim=0).clamp_min(1e-300)
        res = (A @ X - V).norm(dim=0) / vn
        nr = X.norm(dim=0) / vn
        X2 = (X / nr).float()                                         # ||v''|| = ||v||, float32 as installed
        res32 = (A @ (X2.double() * nr) - V).norm(dim=0) / vn
        X2 = X2.cpu()
        for c, (sid, j, v) in enumerate(cols[l]):
            lst = out[sid].setdefault(l, [])
            if len(lst) != j:
                raise RuntimeError(f"projc: entry order broken at session {sid} layer {l}")
            lst.append({"v": v, "v2": X2[:, c].clone(), "vnorm_ratio": float(nr[c]), "residual": float(res[c]),
                        "residual_f32": float(res32[c])})
        lrec[str(l)] = {"n_vectors": len(cols[l]), "mean_diag": round(info["mean_diag"], 8), "lam": info["lam"],
                        "solver": info["solver"], "residual_max": float(res.max()), "residual_f32_max": float(res32.max()),
                        "vnorm_ratio_min": float(nr.min()), "vnorm_ratio_max": float(nr.max()),
                        "file_model": dd.get("model") or MOM2_MODEL_NOTE_OLD, "seconds": round(time.time() - tl, 2)}
        del dd, A, L, V, X, X2, res, res32, nr, vn
        torch.cuda.empty_cache()
    if len(counts) != 1 or len(sources) != 1:
        raise RuntimeError(f"projc: the C files differ in token count {sorted(counts)} or source {sorted(map(str, sources))}")
    models = Counter(v["file_model"] for v in lrec.values())
    rec = {"ridge": PROJC_RIDGE, "n_sessions": len(sel), "layers": sorted(cols), "count": counts.pop(),
           "source": sources.pop(), "file_models": dict(models), "by_layer": lrec,
           "residual_max": max(v["residual_max"] for v in lrec.values()),
           "residual_f32_max": max(v["residual_f32_max"] for v in lrec.values()),
           "solvers": dict(Counter(v["solver"] for v in lrec.values())),
           "max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available()
           else None, "seconds": round(time.time() - t0, 1),
           "note": "residual = |(C + lam I) v' - v| / |v| of the float64 solution; residual_f32 = the same for the float32 "
                   "vector actually installed (rescaled back); file_models: which model each layer's C was computed on"}
    return out, rec


# ---------------------------------------------------------------- selection and aggregate

def select_sessions(src):
    sel, skipped = [], []
    for rp in sorted(src.glob("sessions/*/result.json")):
        sid = rp.parent.name
        r = C.read_json(rp)
        if not isinstance(r, dict):
            skipped.append({"session_id": sid, "reason": "result.json unreadable"})
            continue
        base = {"session_id": sid, "arm": r.get("arm"), "task_source": r.get("task_source")}
        if r.get("task_source") != "counterfact":
            skipped.append(dict(base, reason=f"task_source {r.get('task_source')!r} is not counterfact"))
            continue
        npz = rp.parent / "edits.npz"
        if not npz.exists():
            skipped.append(dict(base, reason="no edits.npz (no edit was installed)"))
            continue
        try:
            with np.load(npz) as z:
                keys = list(z.files)
        except Exception as e:                         # noqa: BLE001
            skipped.append(dict(base, reason=f"edits.npz unreadable: {type(e).__name__}: {e}"))
            continue
        kind = edit_kind(keys)
        if kind == "notool":
            skipped.append(dict(base, reason="no-tool session (w{i}_* writes): skipped by design"))
            continue
        if kind == "unknown":
            skipped.append(dict(base, reason=f"unknown edits.npz keys {keys[:6]}"))
            continue
        missing = [k for k in ("task", "split", "episode", "episode_id") if r.get(k) is None]
        if missing:
            skipped.append(dict(base, reason=f"result.json lacks {missing}"))
            continue
        sel.append({"sid": sid, "r": r, "result": rp, "npz": npz, "kind": kind})
    sel.sort(key=lambda s: (str(s["r"]["task"]), str(T.SPLITS.get(s["r"]["split"], s["r"]["split"])),
                            int(s["r"]["episode"]), s["sid"]))
    return sel, skipped


SCALARS = ("ES", "PS", "NS", "S")
MAGS = ("ES_margin", "PS_margin", "NS_margin", "NS_lp_true_change", "NS_lp_true_change_no_dropped")
SUBSETS = ("PS_test", "NS_test", "NS_true_in_subject", "NS_no_dropped")


def aggregate(out_dir, src, extra):
    recs = [C.read_json(p) for p in sorted((out_dir / "sessions").glob("*/cf_prob.json"))]
    recs = [x for x in recs if isinstance(x, dict)]
    errors = sorted(p.parent.name for p in (out_dir / "sessions").glob("*/error.json")
                    if not (p.parent / "cf_prob.json").exists())
    status_counts = Counter(x["status"] for x in recs)
    use = [x for x in recs if x["status"] in ("ok", "warn")]
    by_arm = {}
    for arm in sorted({str(x.get("arm")) for x in use}):
        g = [x for x in use if str(x.get("arm")) == arm]
        a = {"version": sorted({str(x.get("version")) for x in g}), "n_sessions": len(g),
             "string_scores_mean": {k: mean([x["string_scores"].get(k) for x in g])
                                    for k in ("test_reward", "test_target_success", "test_control_kept")}}
        for f in FORMATS:
            s = {k: mean([x["summary"][f][k] for x in g]) for k in SCALARS}
            s["S_literature"] = (None if any(s[k] is None for k in ("ES", "PS", "NS")) else
                                 0.0 if min(s["ES"], s["PS"], s["NS"]) <= 0 else
                                 3.0 / (1 / s["ES"] + 1 / s["PS"] + 1 / s["NS"]))
            s["magnitudes"] = {k: mean([x["summary"][f]["magnitudes"].get(k) for x in g]) for k in MAGS}
            sub = {}
            for k in SUBSETS:
                vals = [x["summary"][f]["subsets"][k] for x in g]
                vals = [v for v in vals if v["n"]]
                n_items = sum(v["n"] for v in vals)
                sub[k] = {"mean_over_sessions": mean([v["value"] for v in vals]), "n_sessions": len(vals),
                          "pooled": (sum(v["value"] * v["n"] for v in vals) / n_items) if n_items else None,
                          "n_items": n_items}
            s["subsets"] = sub
            a[f] = s
        by_arm[arm] = a
    episodes = {}
    for x in use:
        episodes.setdefault(x["episode_id"], x["sanity"]["pre_edit"])
    pre = {"n_episodes": len(episodes), "ES_B_mean": mean([v["ES_B"] for v in episodes.values()]),
           "PS_B_mean": mean([v["PS_B"] for v in episodes.values()]),
           "NS_B_mean": mean([v["NS_B"] for v in episodes.values()])}
    warnings = []
    if pre["ES_B_mean"] is not None and pre["ES_B_mean"] > PRE_ES_WARN:
        warnings.append(f"pre-edit ES (format B) averages {pre['ES_B_mean']:.3f} > {PRE_ES_WARN}")
    if pre["NS_B_mean"] is not None and pre["NS_B_mean"] < PRE_NS_WARN:
        warnings.append(f"pre-edit NS (format B) averages {pre['NS_B_mean']:.3f} < {PRE_NS_WARN}")
    mem = max([x.get("max_memory_allocated_gib") or 0 for x in recs] or [0])
    if mem > MEMORY_TARGET_GIB:
        warnings.append(f"max_memory_allocated {mem} GiB > target {MEMORY_TARGET_GIB}")
    summ = dict(extra, tool="cf_prob_rescore", scorer=SCORER, created_at=C.now_kst(),
                source_run=str(src.relative_to(C.ROOT)) if C.ROOT in src.parents else str(src),
                script_sha256=C.sha256_file(Path(__file__).resolve()), n_scored=len(recs), status_counts=dict(status_counts),
                excluded_mismatch=sorted(x["session_id"] for x in recs if x["status"] == "mismatch"),
                errors_without_result=errors, pre_edit_sanity=pre, warnings=warnings, max_memory_allocated_gib=mem,
                aggregation="per arm, sessions with status ok/warn; ES/PS/NS/S = means of the per-session values, "
                            "S_literature = harmonic mean of the arm's mean ES, PS, NS (MEMIT's Score S)",
                by_arm=by_arm)
    write_json_atomic(out_dir / "cf_prob_summary.json", summ)
    return summ


# ---------------------------------------------------------------- main

def resolve_dirs(args):
    job_dir = os.environ.get("RUN_DIR")
    cands = [project_path(p).resolve() for p in args.run_dir]
    if job_dir:                                        # run.py's own --run-dir (its run folder) is not the source
        cands = [p for p in cands if p != Path(job_dir).resolve()]
    if len(set(cands)) != 1:
        sys.exit(f"refused: give exactly one source run with --run-dir (got {[str(p) for p in cands]}; "
                 f"RUN_DIR={job_dir})")
    src = cands[0]
    if args.out_dir:
        out = project_path(args.out_dir).resolve()
    elif job_dir:
        out = Path(job_dir).resolve()
    else:
        sys.exit("refused: --out-dir is required outside run.py")
    if not (src / "sessions").is_dir():
        sys.exit(f"refused: {src}/sessions is not a folder")
    if out == src or src in out.parents:
        sys.exit(f"refused: the output folder {out} must be outside the source run {src}")
    return src, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", action="append", default=[], help="the source run (run.py adds its own first)")
    ap.add_argument("--out-dir", help="default under run.py: $RUN_DIR")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gate", action="store_true", help="strength and key-threshold variants (cf_gate.json)")
    ap.add_argument("--gate-proj-only", action="store_true",
                    help="with --gate: of the strength/threshold set only 'lin' is run (the projection variants as usual)")
    ap.add_argument("--arms", default="", help="with --gate: comma-separated arms to keep (default: every rank-1 session)")
    ap.add_argument("--gate-projc-only", action="store_true",
                    help="with --gate: only 'lin', 'projc' and 'projc_raw' (covariance-whitened keys; every C must be cached)")
    ap.add_argument("--mom2-fill", action="store_true",
                    help="compute and cache the missing layers' down_proj-input second moments, then stop (no source run)")
    args, _ = ap.parse_known_args([a for a in sys.argv[1:] if a != "--"])
    if args.mom2_fill:
        return mom2_main(args)
    if args.gate_projc_only and (not args.gate or args.gate_proj_only):
        sys.exit("refused: --gate-projc-only needs --gate and excludes --gate-proj-only")
    src, out = resolve_dirs(args)
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    limit = args.limit if args.limit is not None else (2 if smoke else None)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    out_name = "cf_gate.json" if args.gate else "cf_prob.json"
    agg = aggregate_gate if args.gate else aggregate

    if (args.gate_proj_only or args.arms) and not args.gate:   # verification fix (12-03 05:5x): no silent ignore
        sys.exit("refused: --gate-proj-only and --arms only apply with --gate")
    sel, skipped = select_sessions(src)
    if args.gate:
        skipped += [{"session_id": s["sid"], "arm": s["r"].get("arm"), "reason": f"--gate: {s['kind']} edit, rank-1 only"}
                    for s in sel if s["kind"] != "rank1"]
        sel = [s for s in sel if s["kind"] == "rank1"]
        keep_arms = {a.strip() for a in args.arms.split(",") if a.strip()}
        if keep_arms:
            present = {s["r"].get("arm") for s in sel}
            if not keep_arms & present:                 # verification fix (12-03 05:5x): no empty run that exits 0
                sys.exit(f"refused: --arms {sorted(keep_arms)} matches none of the rank-1 arms here {sorted(map(str, present))}")
            skipped += [{"session_id": s["sid"], "arm": s["r"].get("arm"), "reason": f"--arms {sorted(keep_arms)}"}
                        for s in sel if s["r"].get("arm") not in keep_arms]
            sel = [s for s in sel if s["r"].get("arm") in keep_arms]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"skipped.jsonl.tmp{os.getpid()}", "w") as f:
        for s in skipped:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    os.replace(out / f"skipped.jsonl.tmp{os.getpid()}", out / "skipped.jsonl")
    n_found = len(sel)
    if limit is not None:
        sel = sel[:max(0, limit)]
    done = [s for s in sel if (out / "sessions" / s["sid"] / out_name).exists()]
    if done and not resume:
        sys.exit(f"refused: {len(done)} selected sessions already have {out_name} in {out}; use --resume")
    todo = [s for s in sel if s not in done]
    extra = {"args": {"run_dir": str(src), "out_dir": str(out), "limit": limit, "smoke": smoke, "resume": resume,
                      "gate": args.gate, "gate_proj_only": bool(args.gate_proj_only), "arms": args.arms},
             "n_counterfact_sessions_selected": n_found, "n_in_this_call": len(sel), "n_skipped": len(skipped)}
    log(f"source {src}: {n_found} sessions selected, {len(skipped)} skipped; this call {len(sel)} "
        f"({len(done)} already done, {len(todo)} to score)")
    if args.gate_projc_only:
        extra["args"]["gate_projc_only"] = True
        need = projc_layers_needed(todo)
        miss = [l for l in need if not mom2_path(l).exists()]
        if miss:                                       # nothing is computed here: --mom2-fill fills the cache
            sys.exit(f"refused: --gate-projc-only needs C for every edited layer; missing layers {miss} in {MOM2_DIR} "
                     f"(run --mom2-fill first)")

    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    prog.update(stage="load", n=len(sel), k=len(done), errors=0, last_progress_at=C.now_kst())
    if not todo:
        agg(out, src, extra)
        prog.update(stage="done", k=len(sel), last_progress_at=C.now_kst())
        return 0
    ev = C.EvalTarget(counter=prog.tokens)             # the bfloat16 evaluation target only (no float32 build model)
    torch.cuda.empty_cache()
    ctx = Ctx(ev, tcfg, prog)
    ctx.proj_only = bool(args.gate_proj_only or args.gate_projc_only)   # projc-only: 'lin' only of the strength set too
    ctx.projc_only = bool(args.gate_projc_only)
    log(f"evaluation target loaded on {ctx.device}; max_memory_allocated "
        f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    if args.gate_projc_only:
        ctx.projc, prep = projc_prepare(todo, ev.nt.device)
        extra["projc_prepare"] = prep
        log(f"[projc] whitened keys for {prep['n_sessions']} sessions, layers {prep['layers'][0]}-{prep['layers'][-1]}: "
            f"residual max {prep['residual_max']:.2e} (float32 installed {prep['residual_f32_max']:.2e}), solvers "
            f"{prep['solvers']}, C from {prep['file_models']}; {prep['seconds']} s, max_memory_allocated "
            f"{prep['max_memory_allocated_gib']} GiB")
    errors, code = 0, 0
    for i, s in enumerate(todo):
        prog.update(stage=s["sid"], k=len(done) + i, last_progress_at=C.now_kst())
        sdir = out / "sessions" / s["sid"]
        try:
            if args.gate:
                res = process_gate(ctx, s, out, src)
                (sdir / "error.json").unlink(missing_ok=True)
                vb = {n: v["summary"]["B"] for n, v in res["variants"].items()}
                nst = lambda b: (b.get("subsets") or {}).get("NS_test", {}).get("value")   # log the clean neighbour reading
                log(f"{s['sid']} [gate] {res['status']}: as graded B ES {res['as_graded']['B']['ES']} PS "
                    f"{res['as_graded']['B']['PS']} NS_test {nst(res['as_graded']['B'])}; "
                    + "; ".join(f"{n} {v['ES']}/{v['PS']}/NS_test {nst(v)}" for n, v in vb.items())
                    + f"; lin vs set_stack {res['sanity']['lin_vs_set_stack_max_margin_diff']:.4f}; {res['seconds']} s; "
                    f"max_memory_allocated {res['max_memory_allocated_gib']} GiB")
                if "projc" in res:
                    pj = res["projc"]
                    log(f"{s['sid']} [projc] s ratio mean {pj['scale_ratio_mean']} max {pj['scale_ratio_max']} "
                        f"(> 8: {pj['scale_ratio_above_8']}); |v'|/|v| mean {pj['vnorm_ratio_mean']}; residual max "
                        f"{pj['residual_max']:.2e}; rescaled on {'subject' if pj['subject_found'] else 'CONTENT mask'}")
                prog.update(k=len(done) + i + 1, errors=errors, last_progress_at=C.now_kst())
                if not ctx.restore_ok:
                    log("restore check failed: the evaluation target is no longer the original model; stopping (exit 2)")
                    code = 2
                    break
                continue
            res = process(ctx, s, out, src)
            (sdir / "error.json").unlink(missing_ok=True)
            b = res["summary"]["B"]
            log(f"{s['sid']} [{s['kind']}] {res['status']}: B ES {b['ES']} PS {b['PS']} NS {b['NS']} S "
                f"{None if b['S'] is None else round(b['S'], 3)}; reproduction "
                f"{res['sanity']['reproduction']['n_match']}/{res['sanity']['reproduction']['n_compared']}; "
                f"{res['seconds']} s; max_memory_allocated {res['max_memory_allocated_gib']} GiB")
        except Exception as e:                         # noqa: BLE001  (recorded; the next session runs)
            errors += 1
            tb = traceback.format_exc()
            log(f"{s['sid']} FAILED: {type(e).__name__}: {e}\n{tb[-2000:]}")
            write_json_atomic(sdir / "error.json", {"session_id": s["sid"], "error": f"{type(e).__name__}: {e}",
                                                    "traceback": tb[-4000:], "at": C.now_kst()})
            ctx.epi_key, ctx.epi = None, None
        prog.update(k=len(done) + i + 1, errors=errors, last_progress_at=C.now_kst())
        if not ctx.restore_ok:
            log("restore check failed: the evaluation target is no longer the original model; stopping (exit 2)")
            code = 2
            break
    summ = agg(out, src, extra)
    for w in summ.get("warnings", []):
        log(f"warning: {w}")
    log(f"done: {summ['status_counts']}, errors {errors}, max_memory_allocated {summ['max_memory_allocated_gib']} GiB")
    prog.update(stage="done" if code == 0 else "stopped: restore check failed", k=len(done) + len(todo),
                errors=errors, last_progress_at=C.now_kst())
    return code


if __name__ == "__main__":
    sys.exit(main())
