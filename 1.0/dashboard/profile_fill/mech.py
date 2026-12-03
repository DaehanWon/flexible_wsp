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
        p2 = RUNS / run.replace("1.1_MECHP_", "1.1_MECHP2_") / "result.json"
        if p2.exists():
            s2 = (json.loads(p2.read_text()).get("stage2") or {})
            R2, c2 = s2.get("R") or {}, s2.get("classification") or {}
            src2 = f"penguin 1.0/runs/{p2.parent.name}/result.json"
            for k in ("C5", "C6", "C7"):
                c["rc" + k[1]] = {"v": f3(R2.get(k)), "src": src2}
            c["cls2"] = {"v": c2.get("label") if c2.get("status") == "classified" else "해당 없음(1단계 다른 분류)", "src": src2}
        if row.get("cells") != c or row.get("status") != "끝":
            row["cells"], row["status"] = c, "끝"
            n += 1
    n += fill_t(e)
    print(f"mech_dissect: rows changed {n}")
    if n and not dry:
        EXP.write_text(json.dumps(e, ensure_ascii=False, indent=1), encoding="utf-8")


T_GROUPS = [("gpt-oss-120b 편집자 + 1.0 도구", "B", "gpt-oss-120b", 37), ("gpt-oss-20b 편집자 + 1.0 도구", "B", "gpt-oss-20b", 10),
            ("Qwen3.5-4B 편집자 + 1.0 도구", "B", "qwen3.5-4b", 2), ("Qwen3.5-2B 편집자 + 1.0 도구", "B", "qwen3.5-2b", 2),
            ("무작위 탐색 + 1.0 도구 (참조선)", "ref", "random_search", 12), ("도구만 (참조선)", "ref", "tool_only", 12),
            ("자리 정답 (참조선)", "ref", "position_oracle", 4)]


def q(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    m = xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2
    return f"{m:.3f} [{xs[len(xs) // 4]:.2f}, {xs[(3 * len(xs)) // 4 if len(xs) > 1 else 0]:.2f}]"


def fill_t(e):
    import subprocess
    here = REPO / "1.0/tools/mech_t_extract.py"
    try:
        r = subprocess.run(["timeout", "120", "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "cs103",
                            "cd /data/daehan/Flexible_WSP/1.0/runs && python3 -"], stdin=open(here), capture_output=True, text=True)
        S = json.loads(r.stdout or "[]")
    except Exception as ex:
        print("track T read failed:", ex)
        return 0
    if not S:
        return 0
    tab = e["tables"][1]
    rows = {r_["name"]: r_ for r_ in tab["groups"][0]["rows"]}
    n = 0
    for name, lst, who, total in T_GROUPS:
        ss = [s for s in S if s.get("list") == lst and ((s.get("who") or "").lower() == who if lst == "B" else (s.get("arm") or "") == who)]
        if name not in rows:
            row = {"tag": "ref", "name": name, "desc": "1.0_A_sel_iwb 참조선, CounterFact" if lst == "ref" else "시험 보상 ≥ 0.5 세션",
                   "gpu": "RTX PRO 6000", "runs": [], "n": f"세션 {total}", "status": "아직 없음", "cells": {}}
            tab["groups"][0]["rows"].append(row)
            rows[name] = row
        row = rows[name]
        if not ss:
            continue
        cl = [s for s in ss if s.get("cls")]
        from collections import Counter
        cnt = Counter(s["cls"] for s in cl if s.get("G") is not None and s["G"] >= 0.3)
        src = "cs103 1.0/runs/1.1_MECHT_*/sessions/*/result.json"
        rc = lambda k: q([(s.get("R") or {}).get(k) for s in cl if (s.get("G") or 0) >= 0.3])
        c = {"repro": {"v": f"통과 {sum(1 for s in ss if s.get('gate'))}/{len(ss)}", "src": src},
             "base": {"v": q([s.get("base") for s in ss]), "src": src}, "full": {"v": q([s.get("full") for s in ss]), "src": src},
             "G": {"v": q([s.get("G") for s in ss]), "src": src},
             "rc1": {"v": rc("C1"), "src": src}, "rc2": {"v": rc("C2"), "src": src}, "rc3": {"v": rc("C3"), "src": src}, "rc4": {"v": rc("C4"), "src": src},
             "cls": {"v": ", ".join(f"{k} {v}" for k, v in cnt.most_common()) or "분류 없음(G < 0.3)", "note": f"끝난 세션 {len(ss)}/{total}", "src": src},
             "sgen": {"v": q([s.get("sgen") for s in ss]), "src": src}, "cos": {"v": q([s.get("cos") for s in ss]), "note": "지시 벡터", "src": src},
             "ppl": {"v": (lambda m: f"{m}%" if m else "아직 없음")(q([s.get("dppl") for s in ss])), "note": "Δppl% 중앙값 [사분위], WikiText-103 50,176토큰", "src": "cs103 1.1_MECHT2_*"},
             "rc5": {"v": q([(s.get("R2") or {}).get("C5") for s in ss]), "src": "cs103 1.1_MECHT2_*"},
             "rc6": {"v": q([(s.get("R2") or {}).get("C6") for s in ss]), "src": "cs103 1.1_MECHT2_*"},
             "rc7": {"v": q([(s.get("R2") or {}).get("C7") for s in ss]), "src": "cs103 1.1_MECHT2_*"},
             "cls2": {"v": ", ".join(f"{k} {v}" for k, v in Counter(s.get("cls2") for s in ss if s.get("cls2")).most_common()) or "해당 없음", "src": "cs103 1.1_MECHT2_*"}}
        st = "끝" if len(ss) >= total else "도는 중"
        if row.get("cells") != c or row.get("status") != st:
            row["cells"], row["status"], row["runs"] = c, st, sorted({s["run"] for s in ss})
            n += 1
    return n


if __name__ == "__main__":
    main()
