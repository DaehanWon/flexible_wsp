#!/usr/bin/env python3
"""1.1 GSTACK scale bundles (no GPU; run on cs103 in a code tree with the 1.0/runs link): nested stacking bundles of 7 -> 20 -> 50
rules for the collapse curve (orchestrator 12-04 15:5x, user direction), two chains, and which sessions exist per arm.

Chains (each later bundle contains the earlier one, in order):
  I   core = GSTACK A (7: ocr 15:100, tp 8:100, fu 0:100, iec 6:100, ikw 6:100, inc 6:100, itl 6:100)
  II  core = GSTACK B (6: ocr 12:101, tp 0:101, fu 0:100, iec 7:101, ikw 7:101, inc 7:101)
  then the shared additions ADDS (6 rfs), then 4 chain-specific counterfact cases, then counterfact fact edits (one per relation episode,
  v9_auto on cs103 RTX PRO 6000 with a recorded solo test > 0, order numpy default_rng(SEED).permutation; chain I takes the
  first ones, chain II the next ones: the two chains share no counterfact case) up to 20 and 50.
Why these additions (the 06:21 conflict rule on the training instructions): withholding (exact phrase on short factual
questions) and structured_response_default (JSON only, no format request in the prompt) contradict the cores' end checker /
title / keyword rules on the same questions and are left out; ocr, tp, ikw, iec, inc, itl, drl, ide, iqt of other episodes or
seeds repeat a core rule (same text) or contradict it (another code word, Spanish / German, closing quote) and are left out;
development-split rules (1.1_RS2_*) are left out because the cheap gate has no split code tree. rfs (correct a false premise) and
counterfact facts add text-free changes that the scoped format rules leave intact.
Smoke runs and runs of another target model (--target, e.g. Qwen) never count. Arms and their session sources: v9 /
v9regmean = v9_auto; v9gatec = v9_gate_cheap_auto (code/v9gatec_46a94a8); lora2 /
lora2rm = lora_ours_ref at lr 2e-4, accum 2 (code/lora_3c2af4b). Only RTX PRO 6000 sessions with status ok and edits.npz count.
Output: 1.1/prereg/gstack_scale_<chain>_N<n>.json (one per chain and size: rules in order, per rule and source arm the run,
session and commit, or "train") and a JSON summary on stdout (missing sessions, training job drafts).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

SEED = 20261204
CORES = {"I": ["output_code_remapping:15:100", "terminology_preference:8:100", "factual_update:0:100",
               "ifeval_end_checker:6:100", "ifeval_keywords_existence:6:100", "ifeval_no_comma:6:100", "ifeval_title:6:100"],
         "II": ["output_code_remapping:12:101", "terminology_preference:0:101", "factual_update:0:100",
                "ifeval_end_checker:7:101", "ifeval_keywords_existence:7:101", "ifeval_no_comma:7:101"]}
ADDS = ["resistance_to_false_suggestions:68:8", "resistance_to_false_suggestions:6:11", "resistance_to_false_suggestions:76:10",
        "resistance_to_false_suggestions:36:0", "resistance_to_false_suggestions:14:7", "resistance_to_false_suggestions:23:6"]
# 12-04 17:xx (independent check of 22dd436: zsre cannot be built by the three trees, tasks.make_task "Family is not
# implemented: zsre"): the six zsre slots became two shared rfs (v9 sessions in 1.1_RANGE_v9_rfs, e8ef3e7) and four
# counterfact cases per chain taken AFTER both chains' fact lists (so every earlier fact keeps its place and its training)
EXTRA_FACTS = 4
N_FACTS = {"I": 33, "II": 34}        # the chains' fact lists as built at 16:5x (50 - core - 10 additions)
SIZES = (20, 50)
SRC_ARMS = {"v9": "v9_auto", "gc": "v9_gate_cheap_auto", "lora": "lora_ours_ref"}
TRAIN = {"gc": ("code/v9gatec_46a94a8", "v9_gate_cheap_auto", ""),
         "lora": ("code/lora_3c2af4b", "lora_ours_ref", " --lora-lr 2e-4 --lora-accum 2")}


def inventory(runs):
    idx = {}
    for run in sorted(os.listdir(runs)):
        sd = runs / run / "sessions"
        if not sd.is_dir():
            continue
        try:
            st = json.loads((runs / run / "status.json").read_text())
            man = json.loads((runs / run / "manifest.json").read_text())
        except Exception:                                              # noqa: BLE001
            continue
        if "RTX PRO 6000" not in str(st.get("gpu_type")):
            continue
        ja = [str(x) for x in (man.get("job_args") or [])]
        tgt = ja[ja.index("--target") + 1] if "--target" in ja and ja.index("--target") + 1 < len(ja) else ""
        if man.get("smoke") or "smoke" in run.lower() or (tgt and "gemma" not in tgt.lower()):
            continue                                                   # smoke runs and other target models never count
        for s in sorted(os.listdir(sd)):
            try:
                r = json.loads((sd / s / "result.json").read_text())
            except Exception:                                          # noqa: BLE001
                continue
            if r.get("status") != "ok" or not (sd / s / "edits.npz").exists() or r.get("split") != "test":
                continue
            arm = r.get("arm")
            src = next((k for k, v in SRC_ARMS.items() if v == arm), None)
            if src is None:
                continue
            if src == "lora":
                hp = ((r.get("detail") or {}).get("lora") or {}).get("hp") or {}
                if hp.get("lr") is None or abs(float(hp["lr"]) - 2e-4) > 1e-12 or int(hp.get("accum") or 1) != 2:
                    continue
            key = f"{r['task']}:{int(r['episode'])}:{int(r['seed'])}"
            c = (r.get("cost") or {})
            idx.setdefault(key, {}).setdefault(src, []).append(
                {"run": run, "session": s, "commit": str(man.get("git_commit") or "")[:7], "test_reward": r.get("test_reward"),
                 "gpu_hours_target": c.get("gpu_hours_target"), "target_flops": c.get("target_flops")})
    return idx


def pick(cands):
    """one session per source arm: the most recent run name (sorted), recorded so the stacking reads exactly it"""
    return sorted(cands, key=lambda x: (x["run"], x["session"]))[-1] if cands else None


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    runs = root / "1.0" / "runs"
    outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "prereg_out"
    idx = inventory(runs)
    facts = sorted(k for k, v in idx.items() if k.startswith("counterfact_")
                   and any((x["test_reward"] or 0) > 0 for x in v.get("v9", [])))
    seen, uniq = set(), []
    for k in facts:                                                    # one session per (relation, episode)
        t, e, _ = k.split(":")
        if (t, e) not in seen:
            seen.add((t, e))
            uniq.append(k)
    perm = np.random.default_rng(SEED).permutation(len(uniq)).tolist()
    fact_order = [uniq[i] for i in perm]
    problems, bundles = [], {}
    starts = {"I": 0, "II": N_FACTS["I"]}
    tail = N_FACTS["I"] + N_FACTS["II"]
    extra = {"I": fact_order[tail:tail + EXTRA_FACTS], "II": fact_order[tail + EXTRA_FACTS:tail + 2 * EXTRA_FACTS]}
    for chain in ("I", "II"):
        base = CORES[chain] + ADDS + extra[chain]                      # the 10 additions: 6 shared + 4 chain facts
        fs = fact_order[starts[chain]:starts[chain] + N_FACTS[chain]]
        if len(fs) < N_FACTS[chain] or len(extra[chain]) < EXTRA_FACTS:
            problems.append(f"chain {chain}: {len(fs)} facts for {N_FACTS[chain]}, {len(extra[chain])} extra for {EXTRA_FACTS}")
        full = base + fs
        if len(full) != SIZES[-1]:
            problems.append(f"chain {chain}: {len(full)} rules, not {SIZES[-1]}")
        for n in (len(CORES[chain]),) + SIZES:
            bundles[(chain, n)] = full[:n]
    out = {"seed": SEED, "facts_available": len(uniq), "problems": problems, "bundles": {}, "missing": {}, "train_lines": [],
           "cost": {}}
    outdir.mkdir(parents=True, exist_ok=True)
    missing = {}
    for (chain, n), keys in bundles.items():
        rules = []
        for k in keys:
            src = {}
            for a in SRC_ARMS:
                p = pick([x for x in idx.get(k, {}).get(a, []) if a != "v9" or (x["test_reward"] or 0) > 0
                          or k in CORES[chain] or k in ADDS])
                src[a] = p if p else "train"
                if p is None:
                    missing.setdefault(a, set()).add(k)
            rules.append({"key": k, "kind": "fact" if k.startswith("counterfact_") else "behaviour", "sources": src})
        name = f"gstack_scale_{chain}_N{n}"
        (outdir / f"{name}.json").write_text(json.dumps({"name": name, "chain": chain, "n": n, "seed": SEED, "rules": rules,
                                                         "built_by": "1.1-gatestack scale_bundles.py"}, indent=1))
        out["bundles"][name] = {"n": len(keys), "keys": keys}
    for a, ks in missing.items():
        out["missing"][a] = sorted(ks)
        if a in TRAIN:
            tree, arm, extra = TRAIN[a]
            for k in sorted(ks):
                t, e, s = k.split(":")
                rid = f"1.1_SC_{a}_{t.replace('counterfact_', 'cf').replace('resistance_to_false_suggestions', 'rfs')}_{e}_{s}"
                out["train_lines"].append(f"{rid} | <gate> | {tree} | <commit> | <hash> | --run-id {rid} --job 1.0/tools/run_1_1_auto.py "
                                          f"--experiment 1.1_M1 --kind sweep -- --arms {arm} --rule-source description{extra} --pairs {k}")
    for a in ("gc", "lora"):
        h = [x["gpu_hours_target"] for v in idx.values() for x in v.get(a, []) if x.get("gpu_hours_target")]
        f = [x["target_flops"] for v in idx.values() for x in v.get(a, []) if x.get("target_flops")]
        out["cost"][a] = {"sessions_on_record": len(h), "gpu_hours_mean": (sum(h) / len(h)) if h else None,
                          "target_flops_mean": (sum(f) / len(f)) if f else None, "n_to_train": len(missing.get(a, []))}
    print(json.dumps(out, indent=1))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
