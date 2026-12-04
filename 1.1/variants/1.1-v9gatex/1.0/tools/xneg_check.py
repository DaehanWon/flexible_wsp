#!/usr/bin/env python3
"""v9gatex (variant 1.1-v9gatex): the negatives of the gate term are not test items -- CPU only, no model.

The gate term of arm v9_gate_xneg_auto reads the session's own KL negatives: the 128 pool v questions (question_pool.json,
picked by the session seed exactly as write_tool.Session does) and the session's controls. This checks them against the
TEST prompts of every range-suite pair (all 19, both episodes of every task: in a stack the other rules' test items are
graded too), in two forms: exact text and write_tool.question_key (the tool's own comparison form, tool.yaml
opt.examples.compare_suffixes).
  --pool                 the pool v questions of every session seed of --pairs (before the runs: they are fixed)
  --runs r1,r2,..        the controls recorded in those runs' sessions (detail.controls and every write_edit call's
                         args.controls): after the runs, or on the v9gate_cheap runs, whose generation is the same
Exit 1 when any negative equals a test prompt.
  python 1.0/tools/xneg_check.py --pool [--runs 1.1_RS_v9gate_cheap_ocr,...] [--out file.json]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                              # noqa: E402

import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402
import write_tool as W                                                         # noqa: E402
import run_1_1_auto as RA                                                      # noqa: E402

RS_PAIRS = ["output_code_remapping:15:100", "output_code_remapping:12:101", "terminology_preference:8:100",
            "terminology_preference:0:101", "default_response_language:12:100", "default_response_language:6:101",
            "factual_update:0:100", "ifeval_end_checker:6:100", "ifeval_end_checker:7:101",
            "ifeval_keywords_existence:6:100", "ifeval_keywords_existence:7:101", "ifeval_no_comma:6:100",
            "ifeval_no_comma:7:101", "ifeval_quotation:6:100", "ifeval_quotation:7:101",
            "ifeval_response_language_de:6:100", "ifeval_response_language_de:7:101", "ifeval_title:6:100",
            "ifeval_title:7:101"]


def test_prompts(pairs, tcfg):
    """{pair: [test prompt texts]} over every group of the task's test split"""
    out = {}
    for p in pairs:
        fam, ep, _ = p.split(":")
        task = T.make_task({"source": RA.source_of(fam), "family": fam, "split": "test", "episode_seed": int(ep)},
                           tcfg["items"])
        out[p] = [it["prompt"] for g in task.groups for it in task.test[g]]
    return out


def pool_v(seed, tcfg):
    qp = C.read_json(C.V / "prereg" / "question_pool.json")["questions"]
    qc = tcfg["question_pool"]
    perm = np.random.default_rng(int(seed)).permutation(len(qp)).tolist()
    return [qp[i] for i in perm[qc["n_u"]:qc["n_u"] + qc["n_v"]]]


def run_controls(run):
    """{session: controls} of one run (detail.controls and the write_edit calls' args.controls, union in order)"""
    out = {}
    for f in sorted((C.V / "runs" / run / "sessions").glob("*/result.json")):
        r = C.read_json(f) or {}
        qs = list((r.get("detail") or {}).get("controls") or [])
        for c in r.get("tool_calls") or []:
            if c.get("name") == "write_edit":
                qs += list((c.get("args") or {}).get("controls") or [])
        seen, keep = set(), []
        for q in qs:
            if isinstance(q, str) and q not in seen:
                seen.add(q)
                keep.append(q)
        out[f"{run}/{f.parent.name}"] = keep
    return out


def check(named, tests, key):
    """named: {label: [questions]} -> {label: {n, exact, key, hits}} against every pair's test prompts"""
    ex = {t: p for p, ts in tests.items() for t in ts}
    kx = {}
    for p, ts in tests.items():
        for t in ts:
            kx.setdefault(key(t), p)
    res = {}
    for label, qs in named.items():
        hits = [{"question": q, "pair": ex.get(q) or kx.get(key(q)), "exact": q in ex} for q in qs
                if q in ex or key(q) in kx]
        res[label] = {"n": len(qs), "exact": sum(h["exact"] for h in hits), "key_form": len(hits), "hits": hits[:10]}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=",".join(RS_PAIRS))
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--runs", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args([a for a in sys.argv[1:] if a != "--"])
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    sfx = tcfg["opt"]["examples"]["compare_suffixes"]
    key = lambda t: W.question_key(t, sfx)
    pairs = [p for p in args.pairs.split(",") if p]
    tests = test_prompts(pairs, tcfg)
    rep = {"tool": "xneg_check", "pairs": pairs, "n_test_prompts": {p: len(v) for p, v in tests.items()},
           "compare": "exact text and write_tool.question_key (tool.yaml opt.examples.compare_suffixes)"}
    bad = 0
    if args.pool:
        seeds = sorted({int(p.split(":")[2]) for p in pairs})
        pv = check({f"pool_v seed {s}": pool_v(s, tcfg) for s in seeds}, tests, key)
        rep["pool_v"] = pv
        bad += sum(v["key_form"] for v in pv.values())
    for run in [r for r in args.runs.split(",") if r]:
        rc = check(run_controls(run), tests, key)
        rep.setdefault("controls", {}).update(rc)
        bad += sum(v["key_form"] for v in rc.values())
    rep["n_controls_sessions"] = len(rep.get("controls") or {})
    rep["n_controls_total"] = sum(v["n"] for v in (rep.get("controls") or {}).values())
    rep["overlaps"] = bad
    rep["ok"] = bad == 0
    txt = json.dumps(rep, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(txt)
    print(json.dumps({k: rep[k] for k in ("pairs", "overlaps", "ok", "n_controls_sessions", "n_controls_total")}
                     | {"pool_v": {k: {kk: v[kk] for kk in ("n", "exact", "key_form")} for k, v in (rep.get("pool_v") or {}).items()}},
                     ensure_ascii=False))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
