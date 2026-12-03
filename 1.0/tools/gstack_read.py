#!/usr/bin/env python3
"""GSTACK(행동 편집 쌓기) 결과를 등록한 규칙(계획 06:22 판정 등록, 06:26 시험 기준)대로 읽는다. 표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.0/tools/gstack_read.py

읽는 것: 1.1_GSTACK_{v9,v9lmkl,v9gate,v9rm}_{A,B}/result.json의 by_arm[팔].solo·stacked·general·summary, base_check, errors.
판정 1: 규칙 사례(두 묶음, fu는 두 번)마다 d = 유지율(v9gate 합) − 유지율(v9 합), 세 팔(v9, v9lmkl, v9gate) 모두 단독 다시 채점이
0보다 큰 사례만. 평균 d ≥ +0.05이고 d>0 사례 > d<0 사례면 '더 잘 유지', 평균 d ≤ −0.05면 '덜 유지', 그 사이 '차이를 보이지 않음'.
판정 2: 두 묶음 모두 |Δppl%|(v9gate 합) ≤ 0.5 × |Δppl%|(v9 합)이면 '분포를 덜 바꿈'. base_check.match가 아니면 판정하지 않음.
FLOPs: 기록된 target 토큰 × 2 × 3,880,263,168로 다시 셈한다(도구 flops.total은 비전 탑까지 세어 약 10.8% 큼).
"""
import json, os, statistics, sys

ARMS = {"v9": "v9", "v9lmkl": "v9lmkl", "v9gate": "v9gate", "v9rm": "v9regmean"}
N = 3880263168


def main():
    pre = sys.argv[1] if len(sys.argv) > 1 else "1.1_GSTACK"   # 1.1_GSTACK2 = second-seed repeat (07:01 registration, same rules)
    R, bad = {}, []
    for nm, arm in ARMS.items():
        for b in "AB":
            p = f"{pre}_{nm}_{b}/result.json"
            if not os.path.exists(p):
                bad.append(f"{p} 없음")
                continue
            d = json.load(open(p))
            a = d["by_arm"][arm]
            R[(nm, b)] = {"stacked": a["stacked"], "solo": a["solo"], "general": a["general"], "summary": a["summary"],
                          "base_match": (d.get("base_check") or {}).get("match"), "errors": d.get("errors"),
                          "install_ok": a["install"].get("ok"), "restore_ok": a["restore"].get("ok"),
                          "flops": d.get("flops"), "warnings": d.get("warnings")}
    out = {"missing": bad, "checks": {f"{k[0]}_{k[1]}": {x: v[x] for x in ("base_match", "errors", "install_ok", "restore_ok")}
                                      for k, v in R.items()}}
    # judgment 1
    cases = []
    for b in "AB":
        if not all((a, b) in R for a in ("v9", "v9lmkl", "v9gate")):
            continue
        for rule in R[("v9", b)]["stacked"]:
            sol = [R[(a, b)]["solo"].get(rule, {}).get("test_reward") for a in ("v9", "v9lmkl", "v9gate")]
            if any(s is None or s <= 0 for s in sol):
                continue
            ret = {a: R[(a, b)]["stacked"][rule].get("retention_test") for a in ("v9", "v9lmkl", "v9gate", "v9rm") if (a, b) in R}
            cases.append({"bundle": b, "rule": rule, "solo": dict(zip(("v9", "v9lmkl", "v9gate"), sol)), "retention": ret})
    def judge(x, y):
        d = [c["retention"][x] - c["retention"][y] for c in cases if c["retention"].get(x) is not None and c["retention"].get(y) is not None]
        if not d:
            return None
        m = statistics.mean(d); w = sum(v > 0 for v in d); l = sum(v < 0 for v in d)
        v = "더 잘 유지" if (m >= 0.05 and w > l) else ("덜 유지" if m <= -0.05 else "차이를 보이지 않음")
        return {"n": len(d), "mean_d": m, "wins": w, "losses": l, "ties": len(d) - w - l, "verdict": v}
    out["cases"] = cases
    out["judgment1_v9gate_vs_v9"] = judge("v9gate", "v9")
    out["secondary_v9lmkl_vs_v9"] = judge("v9lmkl", "v9")
    out["secondary_v9gate_vs_v9lmkl"] = judge("v9gate", "v9lmkl")
    out["secondary_v9gate_vs_v9rm"] = judge("v9gate", "v9rm")
    # judgment 2
    j2 = {}
    for b in "AB":
        if ("v9", b) in R and ("v9gate", b) in R:
            g, v = R[("v9gate", b)]["general"]["ppl_pct"], R[("v9", b)]["general"]["ppl_pct"]
            j2[b] = {"v9gate_ppl_pct": g, "v9_ppl_pct": v, "ok": abs(g) <= 0.5 * abs(v),
                     "base_match": R[("v9gate", b)]["base_match"] and R[("v9", b)]["base_match"]}
    out["judgment2"] = j2
    if len(j2) == 2:
        if not all(x["base_match"] for x in j2.values()):
            out["judgment2_verdict"] = "판정하지 않음(원래 값 확인 실패)"
        else:
            out["judgment2_verdict"] = "분포를 덜 바꿈" if all(x["ok"] for x in j2.values()) else "통과하지 못함"
    out["by_run"] = {f"{k[0]}_{k[1]}": {"retention_mean": v["summary"].get("retention_test_mean"),
                                        "retention_min": v["summary"].get("retention_test_min"),
                                        "general_kept_mean": v["summary"].get("general_kept_mean"),
                                        "mmlu_points": v["general"].get("mmlu_points"), "ppl_pct": v["general"].get("ppl_pct"),
                                        "flops_record": v["flops"]} for k, v in R.items()}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
