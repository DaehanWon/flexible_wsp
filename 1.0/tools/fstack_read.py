#!/usr/bin/env python3
"""FSTACK(4~12층 사실 편집 쌓기, 일반 합 대 게이트 합)를 등록한 규칙(계획 §12-04 15:26)대로 읽는다. 표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.0/tools/fstack_read.py

일반 합 1.1_FSTACK_v9nL412_b{1,2,3}, 게이트 합 1.1_FSTACK_v9nL412g_b{1,2,3}(각 by_arm의 팔 하나).
판정 1: 사례마다 d = 유지율(게이트 합) − 유지율(일반 합), 두 팔 모두 단독 > 0인 사례만. 평균 d ≥ +0.05이고 이긴 사례가 많으면
  '더 남긴다', ≤ −0.05면 '덜 남긴다', 그 사이 '차이를 보이지 않는다'.
판정 2: 세 묶음 모두 |Δppl%|(게이트 합) ≤ 0.5 × |Δppl%|(일반 합)이면 '분포를 덜 바꾼다'. base_check.match가 아니면 판정하지 않음.
주의(17:19 정정): 일반 합은 가중치 경로, 게이트 합은 훅 경로로 설치된다. 경로 차이는 Δppl 0.1~0.3% 크기로 보이므로 판정 2를 읽을 때 함께 적는다.
"""
import json, os, statistics

R = {}
for g, pre in (("plain", "1.1_FSTACK_v9nL412"), ("gate", "1.1_FSTACK_v9nL412g")):
    for b in ("b1", "b2", "b3"):
        p = f"{pre}_{b}/result.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        arm = list(d["by_arm"])[0]
        a = d["by_arm"][arm]
        R[(g, b)] = {"arm": arm, "stacked": a["stacked"], "solo": a["solo"], "general": a["general"], "summary": a["summary"],
                     "base": (d.get("base_check") or {}).get("match"), "errors": d.get("errors"), "warnings": d.get("warnings"),
                     "install": a.get("install", {}).get("ok"), "restore": a.get("restore", {}).get("ok"),
                     "repro": a.get("repro_fmerge"), "flops": d.get("flops")}
out = {"have": sorted(f"{k[0]}_{k[1]}" for k in R)}
cases = []
for b in ("b1", "b2", "b3"):
    if ("plain", b) not in R or ("gate", b) not in R:
        continue
    P, G = R[("plain", b)], R[("gate", b)]
    for rule in P["stacked"]:
        sp = P["solo"].get(rule, {}).get("test_reward"); sg = G["solo"].get(rule, {}).get("test_reward")
        rp = P["stacked"][rule].get("retention_test"); rg = (G["stacked"].get(rule) or {}).get("retention_test")
        cases.append({"b": b, "rule": rule, "solo_p": sp, "solo_g": sg, "ret_p": rp, "ret_g": rg,
                      "used": None not in (sp, sg, rp, rg) and sp > 0 and sg > 0})
out["cases"] = cases
d = [c["ret_g"] - c["ret_p"] for c in cases if c["used"]]
if d:
    m = statistics.mean(d); w = sum(x > 0 for x in d); l = sum(x < 0 for x in d)
    out["j1"] = {"n": len(d), "mean_d": m, "wins": w, "losses": l, "ties": len(d) - w - l,
                 "verdict": "더 남긴다" if (m >= 0.05 and w > l) else ("덜 남긴다" if m <= -0.05 else "차이를 보이지 않는다"),
                 "mean_ret_g": statistics.mean(c["ret_g"] for c in cases if c["used"]),
                 "mean_ret_p": statistics.mean(c["ret_p"] for c in cases if c["used"])}
j2 = {}
for b in ("b1", "b2", "b3"):
    if ("plain", b) in R and ("gate", b) in R:
        gp, gg = R[("plain", b)]["general"]["ppl_pct"], R[("gate", b)]["general"]["ppl_pct"]
        j2[b] = {"plain_ppl_pct": gp, "gate_ppl_pct": gg, "ok": abs(gg) <= 0.5 * abs(gp),
                 "plain_mmlu": R[("plain", b)]["general"].get("mmlu_points"), "gate_mmlu": R[("gate", b)]["general"].get("mmlu_points"),
                 "base": R[("plain", b)]["base"] and R[("gate", b)]["base"]}
out["j2"] = j2
if len(j2) == 3:
    out["j2_verdict"] = ("판정하지 않음" if not all(x["base"] for x in j2.values())
                         else ("분포를 덜 바꾼다" if all(x["ok"] for x in j2.values()) else "통과하지 못함"))
out["by_run"] = {f"{k[0]}_{k[1]}": {"arm": v["arm"], "summary": v["summary"], "errors": v["errors"], "warnings": v["warnings"],
                                    "install": v["install"], "restore": v["restore"],
                                    "repro_fmerge": json.dumps(v["repro"])[:300] if v["repro"] else None,
                                    "flops_total": (v["flops"] or {}).get("total")} for k, v in R.items()}
print(json.dumps(out, ensure_ascii=False, indent=1))
