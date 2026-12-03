#!/usr/bin/env python3
"""Print merge-run records needed for FLOPs (read only). Run in 1.0/runs on cs103:
   ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < flops_merge_extract.py
For each merge run: constituent sessions (run_id, session_id, arm), RegMean sequence tokens, variant names, prompt cost."""
import glob
import json
import os

FILES = ("mscale.json", "regmean_check.json", "lora_regmean.json", "lora_merge.json", "regmean_test.json")
out = {}
for f in sorted(p for n in FILES for p in glob.glob(os.path.join("1.1_*", n))):
    r = f.split("/")[0]
    if "smoke" in r:
        continue
    try:
        d = json.load(open(f))
    except Exception as e:
        out[r] = {"err": str(e)}
        continue
    rec = {"file": os.path.basename(f), "tool": d.get("tool"),
           "args": {k: v for k, v in (d.get("args") or {}).items()
                    if k in ("from_run", "lora_runs", "ours_run", "ours_variant", "answer_tokens", "control_tokens", "cost_new_tokens")},
           "bundles": []}
    for b in (d.get("bundles") or [d]):
        rg = b.get("regmean") if isinstance(b.get("regmean"), dict) else b
        seq = rg.get("sequences") or {}
        bg = seq.get("by_group", {}) if isinstance(seq, dict) else {}
        rules = [(x.get("run_id"), x.get("session_id"), x.get("arm")) for x in (b.get("rules") or []) if isinstance(x, dict)]
        if not rules and isinstance(b.get("sessions"), list):
            rules = [(x.get("run_id"), x.get("session_id"), x.get("arm")) for x in b["sessions"] if isinstance(x, dict)]
        rec["bundles"].append({
            "N": b.get("N") or b.get("n_rules"), "seed": b.get("seed"), "rules": rules,
            "seq_tokens": sum(v.get("tokens", 0) for v in bg.values() if isinstance(v, dict)), "seq_groups": len(bg),
            "variants": sorted(set(list((b.get("dev_summary_by_variant") or {}).keys())
                                   + list((b.get("test_summary_by_variant") or b.get("test_summary") or {}).keys()))),
            "prompt_cost": {k: v for k, v in (b.get("cost") or {}).items() if k != "by_batch"}})
    out[r] = rec
print(json.dumps(out))
