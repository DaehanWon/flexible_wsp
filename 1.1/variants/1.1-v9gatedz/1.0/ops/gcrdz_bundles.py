#!/usr/bin/env python3
"""1.1-v9gatedz stage 2 (12-05 03:2x): the registered bundle files 1.1/prereg/gscalefix/gstack_scale_<b>.gcrdz.json for b in
I_N20, II_N20. Each = 1.1-gscalefix's gstack_scale_<b>.gcn.json (rules and order unchanged) with one more source "gcrdz"
per rule (arm v9_gate_crdz_auto, run commit b20846f):
  the stage-1 pilot pairs (output_code_remapping 15:100 / 12:101, ifeval_keywords_existence 6:100 / 7:101,
  ifeval_end_checker 6:100 / 7:101): the session of 1.1_RS_v9gate_crdz_<ocr|ikw|iec>
  every other rule: "train" (job line 1.1_SC_gc_crdz_<short>, filled by this variant's ops/gscalefix_resolve.py gcrdz)
Standard library only.  python3 1.1/variants/1.1-v9gatedz/1.0/ops/gcrdz_bundles.py   (from the repo root)
"""
import hashlib
import json
from pathlib import Path

PILOT = {"output_code_remapping": "ocr", "ifeval_keywords_existence": "ikw", "ifeval_end_checker": "iec"}
PILOT_KEYS = {"output_code_remapping:15:100", "output_code_remapping:12:101", "ifeval_keywords_existence:6:100",
              "ifeval_keywords_existence:7:101", "ifeval_end_checker:6:100", "ifeval_end_checker:7:101"}
COMMIT = "b20846f"


def main():
    out_dir = Path("1.1/prereg/gscalefix")
    rows = []
    for b in ("I_N20", "II_N20"):
        src = out_dir / f"gstack_scale_{b}.gcn.json"
        raw = src.read_bytes()
        d = json.loads(raw)
        n_pilot = n_train = 0
        for r in d["rules"]:
            t, e, s = r["key"].split(":")
            if r["key"] in PILOT_KEYS:
                r["sources"]["gcrdz"] = {"run": f"1.1_RS_v9gate_crdz_{PILOT[t]}",
                                         "session": f"m1v9d__{t}__tes{e}__s{s}__v9_gate_crdz_auto", "commit": COMMIT}
                n_pilot += 1
            else:
                r["sources"]["gcrdz"] = "train"
                n_train += 1
        d["v9gatedz"] = {"from": str(src), "sha256_from": hashlib.sha256(raw).hexdigest(), "source_added": "gcrdz",
                         "rule": "gcrdz = arm v9_gate_crdz_auto (1.1-v9gatedz, run commit b20846f); the stage-1 pilot pairs "
                                 "from 1.1_RS_v9gate_crdz_<ocr|ikw|iec>, the rest trained by 1.1_SC_gc_crdz_<short> "
                                 "(\"train\" until gscalefix_resolve.py gcrdz fills them)", "pilot": n_pilot, "train": n_train,
                         "by": "1.1/variants/1.1-v9gatedz/1.0/ops/gcrdz_bundles.py"}
        p = out_dir / f"gstack_scale_{b}.gcrdz.json"
        p.write_text(json.dumps(d, indent=1))
        rows.append({"bundle": b, "pilot": n_pilot, "train": n_train, "out": str(p),
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
