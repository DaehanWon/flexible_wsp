#!/usr/bin/env python3
"""GSTACK3(쌓기에 싼 게이트·LoRA 2e-4) 결과를 등록한 규칙(계획 08:50 등록, 08:53 시험 기준)대로 읽는다. 표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.0/tools/gstack3_read.py

팔과 실행: v9 합 = 1.1_GSTACK_v9_{A,B}(06:49), v9gate 합 = 1.1_GSTACK_v9gate_{A,B}(06:49),
v9gatec 합·LoRA 2e-4 합·LoRA 2e-4 RegMean = 1.1_GSTACK3_{v9gatec,lora2,lora2rm}_{A,B}. 모두 같은 첫 시드 묶음·도구 경로·GPU 종류.
사례: 네 팔(v9, v9gate, v9gatec, lora2) 모두 그 실행의 단독 다시 채점 점수 > 0인 규칙(두 묶음, fu는 두 번).
판정 A(v9gatec 합 대 v9 합, 06:22 꼴): 평균 d ≥ +0.05 & 이긴 사례 > 진 사례 → 더 잘 유지, ≤ −0.05 → 덜 유지, 그 사이 → 차이 없음;
  분포: 두 묶음 모두 |Δppl|(v9gatec) ≤ 0.5 × |Δppl|(v9).
판정 B(v9gatec 합 대 LoRA 2e-4 합): 같은 꼴의 유지와 분포.
"""
import json, os, statistics, sys

RUNS = {"v9": ("1.1_GSTACK_v9", "v9"), "v9gate": ("1.1_GSTACK_v9gate", "v9gate"),
        "v9gatec": ("1.1_GSTACK3_v9gatec", "v9gatec"), "lora2": ("1.1_GSTACK3_lora2", "lora2"),
        "lora2rm": ("1.1_GSTACK3_lora2rm", "lora2rm")}
CORE = ("v9", "v9gate", "v9gatec", "lora2")


RUNS_S2 = {"v9": ("1.1_GSTACK2_v9", "v9"), "v9gate": ("1.1_GSTACK2_v9gate", "v9gate"),     # second seed (09:30 registration)
           "v9gatec": ("1.1_GSTACK3s2_v9gatec", "v9gatec"), "lora2": ("1.1_GSTACK3s2_lora2", "lora2"),
           "lora2rm": ("1.1_GSTACK3s2_lora2rm", "lora2rm")}


def main():
    runs = RUNS_S2 if (len(sys.argv) > 1 and sys.argv[1] == "s2") else RUNS
    R, bad = {}, []
    for nm, (pre, arm) in runs.items():
        for b in "AB":
            p = f"{pre}_{b}/result.json"
            if not os.path.exists(p):
                bad.append(p)
                continue
            d = json.load(open(p))
            a = d["by_arm"][arm]
            R[(nm, b)] = {"stacked": a["stacked"], "solo": a["solo"], "general": a["general"], "summary": a["summary"],
                          "checks": {"base_match": (d.get("base_check") or {}).get("match"), "errors": d.get("errors"),
                                     "install_ok": a["install"].get("ok"), "restore_ok": a["restore"].get("ok")},
                          "tokens": (d.get("flops") or {}).get("target_tokens_in", 0) + (d.get("flops") or {}).get("target_tokens_out", 0),
                          "flops": d.get("flops")}
    out = {"missing": bad, "checks": {f"{k[0]}_{k[1]}": v["checks"] for k, v in R.items()}}
    cases = []
    for b in "AB":
        if not all((a, b) in R for a in CORE):
            continue
        for rule in R[("v9", b)]["stacked"]:
            sol = {a: R[(a, b)]["solo"].get(rule, {}).get("test_reward") for a in CORE}
            if any(s is None or s <= 0 for s in sol.values()):
                continue
            cases.append({"bundle": b, "rule": rule, "solo": sol,
                          "retention": {a: R[(a, b)]["stacked"][rule].get("retention_test") for a in runs if (a, b) in R}})
    out["cases"] = cases

    def judge(x, y):
        d = [c["retention"][x] - c["retention"][y] for c in cases
             if c["retention"].get(x) is not None and c["retention"].get(y) is not None]
        if not d:
            return None
        m = statistics.mean(d); w = sum(v > 0 for v in d); l = sum(v < 0 for v in d)
        v = "더 잘 유지" if (m >= 0.05 and w > l) else ("덜 유지" if m <= -0.05 else "차이를 보이지 않음")
        dist = {}
        for b in "AB":
            if (x, b) in R and (y, b) in R:
                gx, gy = R[(x, b)]["general"]["ppl_pct"], R[(y, b)]["general"]["ppl_pct"]
                dist[b] = {"x": gx, "y": gy, "ok": abs(gx) <= 0.5 * abs(gy),
                           "base": R[(x, b)]["checks"]["base_match"] and R[(y, b)]["checks"]["base_match"]}
        dv = None
        if len(dist) == 2:
            dv = ("판정하지 않음" if not all(z["base"] for z in dist.values())
                  else ("분포를 덜 바꿈" if all(z["ok"] for z in dist.values()) else "통과하지 못함"))
        return {"n": len(d), "mean_d": m, "wins": w, "losses": l, "ties": len(d) - w - l, "verdict": v,
                "distribution": dist, "distribution_verdict": dv}
    out["A_v9gatec_vs_v9"] = judge("v9gatec", "v9")
    out["B_v9gatec_vs_lora2"] = judge("v9gatec", "lora2")
    out["sec_v9gatec_vs_v9gate"] = judge("v9gatec", "v9gate")
    out["sec_v9gatec_vs_lora2rm"] = judge("v9gatec", "lora2rm")
    out["sec_lora2_vs_v9"] = judge("lora2", "v9")
    out["by_run"] = {f"{k[0]}_{k[1]}": {"retention_mean_all": v["summary"].get("retention_test_mean"),
                                        "general_kept_mean": v["summary"].get("general_kept_mean"),
                                        "mmlu_points": v["general"].get("mmlu_points"), "ppl_pct": v["general"].get("ppl_pct"),
                                        "tokens": v["tokens"], "flops_record": v["flops"]} for k, v in R.items()}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
