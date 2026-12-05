#!/usr/bin/env python3
"""1.1-mm2b: the cs103 bundle files of the second-target run (12-05 16:3x, user's narrowed scope, registration H).
Same rules, order and session ids as the registered 1.1/prereg/mm2/gstack_mm2_I_N20.json (2f7762e); only the source RUN
names change, because the experts are trained under new run names: lora -> 1.1_MM2B_lora_<a..e>, v9 (RegMean's question
data, as on the first model) -> 1.1_MM2B_v9_<a..e>, rule i in line 'abcde'[i % 5] (the job lines in v9_cs103.jobs).
The gc sources are dropped (no gate arm here). Writes gstack_mm2b_I_N20.json and the 2-rule smoke bundle
gstack_mm2b_smoke2.json (rules 0 and 1 = the first session of lines a and b; not judged)."""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "prereg" / "mm2"
src = json.loads((D / "gstack_mm2_I_N20.json").read_text())
rules = []
for i, r in enumerate(src["rules"]):
    line = "abcde"[i % 5]
    s = r["sources"]
    rules.append({"key": r["key"], "kind": r["kind"], "sources": {
        "v9": {"run": f"1.1_MM2B_v9_{line}", "session": s["v9"]["session"], "commit": s["v9"]["commit"]},
        "lora": {"run": f"1.1_MM2B_lora_{line}", "session": s["lora"]["session"], "commit": s["lora"]["commit"]}}})
base = {"target": src["target"], "built_by": "1.1-mm2b mm2b_bundles.py from 1.1/prereg/mm2/gstack_mm2_I_N20.json (run names only)"}
out = {"gstack_mm2b_I_N20.json": dict(name="gstack_mm2b_I_N20", chain="I (mm2, cs103 run names)", n=len(rules), **base, rules=rules),
       "gstack_mm2b_smoke2.json": dict(name="gstack_mm2b_smoke2", chain="smoke (mm2b, not judged)", n=2, **base, rules=rules[:2])}
for n, b in out.items():
    (D / n).write_text(json.dumps(b, indent=1, ensure_ascii=False) + "\n")
    print(n, b["n"], [r["key"] for r in b["rules"]][:3])
