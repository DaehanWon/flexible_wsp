#!/usr/bin/env python3
"""Collect the exact launch record (code version, code hash, run.py arguments) of every run behind the reported numbers.

Usage: python3 build_pipeline_manifest.py <out.json> [extra_runs.json]
Runs included: the expert-training runs named in the resolved bundle files (the edits that get merged), and every
non-smoke run of the stacking, anchored-RegMean, generation-diagnostic and second-model families. Order = launch order in
the job list, which respects the dependencies (a run was launched only after the runs it reads had finished).
extra_runs.json (optional): {run_id: {"tree", "commit", "code_hash", "args"}} for runs started outside the job list.
"""
import glob
import json
import re
import shlex
import sys

OUT = sys.argv[1]
EXTRA = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
ROOT = "/data/daehan/Flexible_WSP"

jobs, order = {}, []
for line in open("1.0/ops/m13/v9_cs103.jobs"):
    p = [x.strip() for x in line.rstrip("\n").split(" | ")]
    if len(p) >= 6 and p[0].startswith("1.1_"):
        args = p[5].split("   #")[0].split("  # ")[0].strip()
        if p[0] not in jobs:
            order.append(p[0])
        jobs[p[0]] = {"tree": p[2].split("/", 1)[1], "commit": p[3], "code_hash": p[4], "args": args}

need = set()
for f in sorted(glob.glob("1.1/prereg/gscale_resolved/*.json")) + ["1.1/prereg/mm2/gstack_mm2b_I_N20.json"]:
    for r in json.load(open(f)).get("rules", []):
        if isinstance(r, dict):
            for s in (r.get("sources") or {}).values():
                if isinstance(s, dict) and s.get("run"):
                    need.add(s["run"])
train_runs = set(need)
FAM = re.compile(r"^1\.1_(GSCALE_(I|II)_N(6|7|20|50)_|RMA_|RMAL_|RMALG_|RMAOOD_|RMALOOD_|RMAROOD_|RMAG_|RMAF_|RMAEXP_|KLD_L_|MM2B_)")
need |= {k for k in jobs if FAM.match(k) and "smoke" not in k}


def stage(r):
    if r.startswith("1.1_MM2B_lora_") or r.startswith("1.1_MM2B_v9_"):
        return "5_second_model_train_edits"
    if r.startswith("1.1_MM2B_"):
        return "6_second_model_merge_and_measure"
    if r in train_runs:
        return "1_train_edits"
    if r.startswith("1.1_GSCALE_"):
        return "2_stack_merge"
    if r.startswith("1.1_KLD_"):
        return "4_generation_diagnostics"
    return "3_anchored_regmean"


out, missing = [], []
for r in order + sorted(EXTRA):
    if r not in need or any(x["run_id"] == r for x in out):
        continue
    j = jobs.get(r) or EXTRA.get(r)
    if not j:
        continue
    a = j["args"] if isinstance(j["args"], list) else shlex.split(j["args"])
    a = [x.replace(ROOT, "{ROOT}") for x in a]
    out.append({"run_id": r, "stage": stage(r), "tree": j["tree"], "commit": j["commit"], "code_hash": j["code_hash"],
                "args": a, "source": "job list" if r in jobs else "the run's own manifest"})
missing = sorted(need - {x["run_id"] for x in out})
json.dump({"root_placeholder": "{ROOT}", "jobs": out, "missing": missing}, open(OUT, "w"), indent=1)
by = {}
for x in out:
    by[x["stage"]] = by.get(x["stage"], 0) + 1
print(f"jobs {len(out)}; per stage {dict(sorted(by.items()))}; trees {len({x['tree'] for x in out})}; missing {missing}")
