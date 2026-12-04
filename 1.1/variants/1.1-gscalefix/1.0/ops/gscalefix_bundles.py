#!/usr/bin/env python3
"""1.1-gscalefix (12-05 02:5x): the registered v9gatecn bundle files 1.1/prereg/gscalefix/gstack_scale_<b>.gcn.json for b in
I_N7, II_N6, I_N20, II_N20. Each = the GSCALE bundle file the v9gatec runs read (gscale_resolved/<b>.gc.json when it exists,
else the registered prereg/gstack_scale_<b>.json), rules and order unchanged, with one more source "gcn" per rule:
  the GSTACK core rules (output_code_remapping, terminology_preference, factual_update, ifeval_*): the 1.1-v9gatecn session
  of 1.1_RS_v9gatecn_<short> (run commit 58428de, arm v9_gate_cn_auto; name m1v9d__<task>__tes<e>__s<s>__v9_gate_cn_auto)
  every other rule (rfs, counterfact): "train" (job line 1.1_SC_gc_cn_<short>, filled by gscalefix_resolve.py gcn)
Standard library only.  python3 1.1/variants/1.1-gscalefix/1.0/ops/gscalefix_bundles.py   (from the repo root)
"""
import hashlib
import json
from pathlib import Path

SHORT = {"output_code_remapping": "ocr", "terminology_preference": "tp", "factual_update": "fu", "ifeval_end_checker": "iec",
         "ifeval_keywords_existence": "ikw", "ifeval_no_comma": "inc", "ifeval_title": "itl"}
COMMIT = "58428de"


def main():
    out_dir = Path("1.1/prereg/gscalefix")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in ("I_N7", "II_N6", "I_N20", "II_N20"):
        src = Path(f"1.1/prereg/gscale_resolved/gstack_scale_{b}.gc.json")
        if not src.exists():
            src = Path(f"1.1/prereg/gstack_scale_{b}.json")
        raw = src.read_bytes()
        d = json.loads(raw)
        n_core = n_train = 0
        for r in d["rules"]:
            t, e, s = r["key"].split(":")
            if t in SHORT:
                r["sources"]["gcn"] = {"run": f"1.1_RS_v9gatecn_{SHORT[t]}", "session": f"m1v9d__{t}__tes{e}__s{s}__v9_gate_cn_auto",
                                       "commit": COMMIT}
                n_core += 1
            else:
                r["sources"]["gcn"] = "train"
                n_train += 1
        d["gscalefix"] = {"from": str(src), "sha256_from": hashlib.sha256(raw).hexdigest(), "source_added": "gcn",
                          "rule": "gcn = arm v9_gate_cn_auto (1.1-v9gatecn, run commit 58428de); core rules from "
                                  "1.1_RS_v9gatecn_<short>, the rest trained by 1.1_SC_gc_cn_<short> (\"train\" until "
                                  "gscalefix_resolve.py fills them)", "core": n_core, "train": n_train,
                          "by": "1.1/variants/1.1-gscalefix/1.0/ops/gscalefix_bundles.py"}
        p = out_dir / f"gstack_scale_{b}.gcn.json"
        p.write_text(json.dumps(d, indent=1))
        rows.append({"bundle": b, "from": str(src), "core": n_core, "train": n_train, "out": str(p),
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
