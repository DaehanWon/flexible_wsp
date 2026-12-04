#!/usr/bin/env python3
"""gate_cross (variant 1.1-v9gatedz, 12-05 04:0x, orchestrator addendum registered before results): CROSS-RULE OPENING of
gated rank-1 edits. For every pair (A, B) of the given sessions: the gate of A's edit (its k, b per layer, its mode: sigmoid,
dead zone, content-read pool; v9gate_install.gate_nl / chat_structure / pool_lme, the same functions as training and every
evaluation path) on the TEST TARGET prompts of B (B's result.json test_target_outputs[].question, chat-templated with
lm.prompt_ids as the sessions graded them). Base activations (no edit installed), as write_tool.gate_separation measures,
the float32 build LM (wsp_core.LM).

Positions (gate_separation's definition): prefix = template tokens 1..3 (BOS excluded), suffix = the last 5 template tokens
(<end_of_turn> boundary .. model \\n), content = the rest; fmt = prefix + suffix. Per (A, B): mean gate and the share of
EXACT zeros over layers x positions, per position type, and the share of positions open (non-zero) in any layer.
Primary number: the suffix mean gate (the positions that carry into the answer) and ratio = A on B / A on A (self).

Rule kinds (orchestrator 12-05 04:0x): (a) trigger-specific, the target prompts are marked in the content tokens:
output_code_remapping, terminology_preference, factual_update, counterfact_*, resistance_to_false_suggestions; (b) always-on
IFEval rules (ifeval_*): their target prompts are the same pool of short factual questions for every (b) rule, so no gate
can tell one (b) rule's prompts from another's. Pair types: self, same_family (same task family, other episode), aa, bb,
ab (A kind a, B kind b), ba. Registered reading: content-read should lower cross-rule opening for aa / ab / ba pairs against
the self-read gates; for bb pairs it cannot, and that is not a failure.

Edits are read from each session's edits.npz (s{i}_u/v/k/b_L{l}, s{i}_scale, s{i}_gmode, s{i}_gtau; any other key refuses).
With more than one gated stack entry, A's gate at a position is the max over its entries.

Usage (run.py passes --run-dir / RUN_DIR):
  run.py --run-id <id> --job 1.0/tools/gate_cross.py --experiment 1.1_GCROSS --kind check -- --runs r1,r2,... [--plan]
  --plan: list the sessions, kinds, prompt counts and pairs without loading the model.
Outputs: result.json (pairs, summary by arm x pair type, FLOPs = 2 x 3,880,263,168 x forward tokens), progress in log.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                             # noqa: E402
import v9gate_install as G                                                      # noqa: E402

LM_PARAMS_TOTAL = 3880263168
P_PREFIX, S_SUFFIX = 4, 5
KIND_A_PREFIX = ("output_code_remapping", "terminology_preference", "factual_update", "counterfact_",
                 "resistance_to_false_suggestions")
KEY_RE = re.compile(r"^s(\d+)_(u|v|k|b)_L(\d+)$|^s(\d+)_(scale|gmode|gtau)$")


def log(msg):
    print(f"[gate_cross {C.now_kst()}] {msg}", flush=True)


def kind_of(task):
    return "a" if str(task).startswith(KIND_A_PREFIX) else "b"


def read_gates(npz_path):
    """[(entry index, {layer: (k, b)}, mode, tau)] of the gated stack entries"""
    z = np.load(npz_path)
    bad = [k for k in z.files if not KEY_RE.match(k)]
    if bad:
        raise RuntimeError(f"{npz_path}: keys this tool does not read {bad[:6]}")
    ids = sorted({int(m.group(1) or m.group(4)) for k in z.files for m in [KEY_RE.match(k)]})
    out = []
    for i in ids:
        ks = sorted(int(KEY_RE.match(k).group(3)) for k in z.files if re.match(rf"^s{i}_k_L\d+$", k))
        if not ks:
            continue
        gm = G.GATE_MODE_OF[int(np.asarray(z[f"s{i}_gmode"]).reshape(()))] if f"s{i}_gmode" in z.files else "sig"
        tau = float(np.asarray(z[f"s{i}_gtau"]).reshape(())) if f"s{i}_gtau" in z.files else None
        if gm in G.CONTENT_MODES and not (tau and tau > 0):
            raise RuntimeError(f"{npz_path}: stack {i} content mode without s{i}_gtau")
        out.append((i, {l: (np.asarray(z[f"s{i}_k_L{l}"], np.float32), float(np.asarray(z[f"s{i}_b_L{l}"]).reshape(())))
                        for l in ks}, gm, tau))
    if not out:
        raise RuntimeError(f"{npz_path}: no gated stack entry")
    return out


def sessions_of(runs):
    rows = []
    for run in runs:
        d = C.V / "runs" / run / "sessions"
        if not d.is_dir():
            raise SystemExit(f"refused: {d} is not a folder")
        for p in sorted(d.iterdir()):
            r = C.read_json(p / "result.json")
            if not isinstance(r, dict):
                continue
            if r.get("status") != "ok" or not (p / "edits.npz").exists():
                log(f"skip {run}/{p.name}: status {r.get('status')}, edits.npz {(p / 'edits.npz').exists()}")
                continue
            qs = [t["question"] for t in (r.get("test_target_outputs") or []) if t.get("question")]
            rows.append({"run": run, "session": p.name, "arm": r.get("arm"), "task": r.get("task"),
                         "episode": r.get("episode"), "seed": r.get("seed"), "kind": kind_of(r.get("task")),
                         "key": f"{r.get('task')}:{r.get('episode')}:{r.get('seed')}", "questions": qs,
                         "npz": str(p / "edits.npz"), "npz_sha256": C.sha256_file(p / "edits.npz")})
    return rows


def pair_type(A, B):
    """A: a session row, B: a prompt set (key, task, kind)"""
    if A["key"] == B["key"]:
        return "self"
    if A["task"] == B["task"]:
        return "same_family"
    return A["kind"] + B["kind"]


def prompt_sets(rows, max_prompts):
    """one prompt set per rule key (the sessions of different arms with the same key must list the same questions)"""
    sets = {}
    for r in rows:
        qs = r["questions"][:max_prompts]
        if r["key"] in sets:
            if sets[r["key"]]["questions"] != qs:
                raise RuntimeError(f"{r['key']}: sessions list different test target questions")
            continue
        sets[r["key"]] = {"key": r["key"], "task": r["task"], "kind": r["kind"], "questions": qs}
    return [sets[k] for k in sorted(sets)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--run-dir")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--max-prompts", type=int, default=32)
    args = ap.parse_args()
    runs = [r for r in args.runs.split(",") if r]
    rows = sessions_of(runs)
    psets = prompt_sets(rows, args.max_prompts)
    plan = {"sessions": [{k: v for k, v in r.items() if k != "questions"} for r in rows],
            "prompt_sets": [{"key": b["key"], "kind": b["kind"], "n_prompts": len(b["questions"])} for b in psets],
            "pair_types": {}}
    for A in rows:
        for B in psets:
            t = f"{A['arm']}|{pair_type(A, B)}"
            plan["pair_types"][t] = plan["pair_types"].get(t, 0) + 1
    if args.plan:
        print(json.dumps(plan, indent=1))
        return 0
    out = Path(args.run_dir or os.environ.get("RUN_DIR") or "")
    if not str(out):
        raise SystemExit("refused: no --run-dir / RUN_DIR")
    out.mkdir(parents=True, exist_ok=True)
    import torch
    t0 = time.time()
    lm = C.LM()
    cid = G.chat_token_ids(lm.tok)
    dev = lm.device
    gates = {i: read_gates(r["npz"]) for i, r in enumerate(rows)}
    # every distinct prompt set B once: per layer the down_proj inputs' gate pre-activations for every edit A
    col = {}
    hs = [lm.mlp_out[l].register_forward_hook(lambda m, inp, o, l=l: col.__setitem__(l, inp[0][0].float()))
          for l in range(lm.L)]
    tok = 0
    stats = {}
    try:
        with torch.no_grad():
            for b, B in enumerate(psets):
                for q in B["questions"]:
                    ids = list(lm.prompt_ids(q))
                    col.clear()
                    x = torch.tensor([ids], device=dev)
                    lm.body(input_ids=x)
                    tok += len(ids)
                    T = len(ids)
                    pos = torch.arange(T, device=dev)
                    sel = {"prefix": (pos >= 1) & (pos < P_PREFIX), "suffix": pos >= T - S_SUFFIX}
                    sel["fmt"] = sel["prefix"] | sel["suffix"]
                    sel["all"] = pos >= 1
                    sel["content"] = sel["all"] & ~sel["fmt"]
                    cm, sg = G.chat_structure(x, cid)
                    for a in range(len(rows)):
                        gs = []
                        for _, kb, gm, tau in gates[a]:
                            ls = sorted(kb)
                            z = torch.stack([col[l] @ torch.as_tensor(kb[l][0], device=dev) + kb[l][1] for l in ls])  # [L, T]
                            if gm in G.CONTENT_MODES:
                                z = G.pool_lme(z, cm, sg, tau)
                            gs.append(G.gate_nl(z, gm))
                        g = torch.stack(gs).max(0).values
                        st = stats.setdefault((a, b), {k: [0.0, 0, 0, 0, 0] for k in sel})   # sum g, n, zeros, pos, open
                        for k, m in sel.items():
                            if bool(m.any()):
                                gg = g[:, m]
                                s_ = st[k]
                                s_[0] += float(gg.sum()); s_[1] += int(gg.numel()); s_[2] += int((gg == 0).sum())
                                s_[3] += int(m.sum()); s_[4] += int((gg > 0).any(0).sum())
                log(f"prompts of {B['key']} ({len(B['questions'])}) done")
    finally:
        for h in hs:
            h.remove()
    res_pairs = []
    for (a, b), st in sorted(stats.items()):
        A, B = rows[a], psets[b]
        rec = {"A": f"{A['run']}/{A['session']}", "arm": A["arm"], "A_key": A["key"], "B_key": B["key"],
               "A_kind": A["kind"], "B_kind": B["kind"], "pair_type": pair_type(A, B), "n_prompts": len(B["questions"])}
        for k, (sg_, n, zz, npos, nopen) in st.items():
            rec[f"{k}_mean_gate"] = round(sg_ / n, 6) if n else None
            rec[f"{k}_zero_share"] = round(zz / n, 6) if n else None
            rec[f"{k}_open_pos_share"] = round(nopen / npos, 6) if npos else None
        res_pairs.append(rec)
    selfv = {(r["arm"], r["A_key"]): r["suffix_mean_gate"] for r in res_pairs if r["pair_type"] == "self"}
    for r in res_pairs:
        s0 = selfv.get((r["arm"], r["A_key"]))
        r["suffix_ratio_to_self"] = round(r["suffix_mean_gate"] / s0, 6) if (s0 and r["suffix_mean_gate"] is not None) else None
    summ = {}
    for r in res_pairs:
        k = f"{r['arm']}|{r['pair_type']}"
        s = summ.setdefault(k, {"n": 0, "suffix_mean_gate": [], "suffix_ratio_to_self": [], "suffix_zero_share": []})
        s["n"] += 1
        for f in ("suffix_mean_gate", "suffix_ratio_to_self", "suffix_zero_share"):
            if r[f] is not None:
                s[f].append(r[f])
    summary = {k: {"n_pairs": v["n"], **{f: (round(sum(v[f]) / len(v[f]), 6) if v[f] else None)
                                         for f in ("suffix_mean_gate", "suffix_ratio_to_self", "suffix_zero_share")}}
               for k, v in sorted(summ.items())}
    result = {"tool": "gate_cross", "created_at": C.now_kst(), "runs": runs, "plan": plan, "pairs": res_pairs,
              "summary_by_arm_pair_type": summary,
              "note": "B = a rule's test target prompt set (one per rule key, shared by the arms); summaries per A arm and "
                      "pair type",
              "forward_tokens": tok, "flops_forward": 2 * LM_PARAMS_TOTAL * tok,
              "flops_rule": "2 x 3,880,263,168 (1.0/ops/model_params.json lm_params_total) x forward tokens (no backward)",
              "seconds": round(time.time() - t0, 1),
              "max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    log(f"done: {len(res_pairs)} pairs, {tok} forward tokens, summary {json.dumps(summary)[:600]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
