#!/usr/bin/env python3
"""Fill the mechanism-dissection table (experiments/mech_dissect.json) from finished 1.1_MECHP_* runs on penguin.
Idempotent; rows of runs without result.json stay as they are. Track T (1.1_MECHT_*) is added when its runs exist.
    python3 1.0/dashboard/profile_fill/mech.py [--dry-run]"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EXP = REPO / "1.0/dashboard/profile_data/experiments/mech_dissect.json"
RUNS = Path("/home/penguin/Flexible_WSP/1.0/runs")


def f3(x):
    return None if x is None else f"{x:.3f}"


def main():
    dry = "--dry-run" in sys.argv
    e = json.loads(EXP.read_text(encoding="utf-8"))
    n = 0
    for row in e["tables"][0]["groups"][0]["rows"]:
        run = row["runs"][0]
        p = RUNS / run / "result.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        src = f"penguin 1.0/runs/{run}/result.json"
        rg, sc, R, cl = d["reproduction_gate"], d["scores"], d.get("R") or {}, d["classification"]
        sel, ppl, tv = d.get("selectivity") or {}, d.get("perplexity") or {}, d.get("icl_task_vector") or {}
        sg = (sel.get("S_gen") or {}).get("summed")
        sf = (sel.get("S_fmt") or {}).get("summed")
        sec = d.get("R_secondary") or {}
        c = {
            "repro": {"v": f"{f3(rg['ours_full'])} 대 {f3(rg['paper_full'])}", "note": "통과" if rg["pass"] else "재현 안 됨", "src": src},
            "base": {"v": f3(sc["base"]), "src": src}, "full": {"v": f3(sc["full"]), "src": src}, "G": {"v": f3(sc["G"]), "src": src},
            "rc1": {"v": f3(R.get("C1")), "note": f"경계만(C1b) {f3(sec.get('C1b'))} · 2겹 교차 {f3(sec.get('C1_cross_2fold'))}", "src": src},
            "rc2": {"v": f3(R.get("C2")), "src": src}, "rc3": {"v": f3(R.get("C3")), "src": src}, "rc4": {"v": f3(R.get("C4")), "src": src},
            "cls": {"v": cl.get("label"), "note": "맞은 규칙: " + ", ".join(cl.get("matched_rules") or []), "src": src},
            "sgen": {"v": f"{sg:.1f}" if isinstance(sg, (int, float)) else "없음", "note": f"S_fmt {sf:.2f}" if isinstance(sf, (int, float)) else "S_fmt 없음(분모 0)", "src": src},
            "cos": {"v": f3(tv.get("max")), "note": f"층 {tv.get('argmax_layer')}", "src": src},
            "ppl": {"v": f"{ppl.get('base', 0):.2f} → {ppl.get('edited', 0):.2f}", "src": src},
            "flops": {"v": f"{d['cost']['total_flops']:.2e}", "note": "조작 평가 합", "src": src},
        }
        if row.get("cells") != c or row.get("status") != "끝":
            row["cells"], row["status"] = c, "끝"
            n += 1
    print(f"mech_dissect: P rows changed {n}")
    if n and not dry:
        EXP.write_text(json.dumps(e, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
