#!/usr/bin/env python3
"""GSCALE(쌓기 스케일업 N=7/6 → 20 → 50) 결과를 등록 규칙(계획 §12-04 16:57)과 임팩트 곡선(decisions 21:5x)대로 읽는다.
표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.0/tools/gscale_read.py

실행: 1.1_GSCALE_<묶음>_<팔>/result.json. 묶음 사슬 I = I_N7 ⊂ I_N20 ⊂ I_N50, 사슬 II = II_N6 ⊂ II_N20 ⊂ II_N50.
팔: v9, v9regmean, v9gatec, v9gatec_ta, lora2, lora2ta, lora2ties, lora2rm. 각 run의 by_arm에 그 팔 하나.

뽑는 것(사용자 21:5x "붕괴 대 생존" 곡선):
- 팔 × N(7/6, 20, 50)별: 유지율 평균(summary.retention_test_mean), 위키 |Δppl%|(general.ppl_pct), general_kept_mean, MMLU점(general.mmlu_points), base_check.
- 핵심 대비: N=50에서 LoRA 합·RegMean의 |Δppl|·general_kept·MMLU가 붕괴하는데 게이트 합(v9gatec)은 작게 버티는가.
판정(16:57): 유지 = 싼 게이트 합(λ=1)과 LoRA 네 꼴(합/TA/TIES/RegMean) 각각 사례별 차이 d(두 사슬 N=50, 모든 팔 단독>0 사례).
  분포 = 두 사슬 모두 |Δppl%|(싼 게이트 합) ≤ 0.5 × |Δppl%|(그 LoRA 꼴). base_check.match 아니면 판정하지 않음.
"""
import glob, json, os, statistics

ARMS = ("v9", "v9regmean", "v9gatec", "v9gatec_ta", "lora2", "lora2ta", "lora2ties", "lora2rm")
CHAINS = {"I": [("I_N7", 7), ("I_N20", 20), ("I_N50", 50)], "II": [("II_N6", 6), ("II_N20", 20), ("II_N50", 50)]}


def load(bundle, arm):
    p = f"1.1_GSCALE_{bundle}_{arm}/result.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    a = (d.get("by_arm") or {}).get(arm)
    if a is None:
        # by_arm may key by full arm name; take the only entry
        ba = d.get("by_arm") or {}
        a = next(iter(ba.values())) if len(ba) == 1 else None
    if a is None:
        return {"state": "no by_arm"}
    g = a.get("general") or {}
    s = a.get("summary") or {}
    return {"retention": s.get("retention_test_mean"), "retention_min": s.get("retention_test_min"),
            "ppl_pct": g.get("ppl_pct"), "general_kept": s.get("general_kept_mean"), "mmlu": g.get("mmlu_points"),
            "base": (d.get("base_check") or {}).get("match"), "errors": d.get("errors"),
            "install": (a.get("install") or {}).get("ok"), "restore": (a.get("restore") or {}).get("ok"),
            "stacked": a.get("stacked"), "solo": a.get("solo"),
            "sel": (a.get("selection") or {}).get("chosen"), "flops": d.get("flops"),
            "merge_flops": (lambda f: {"regmean_gram": f.get("regmean_gram", 0), "regmean_solve": f.get("regmean_solve", 0),
                                       "regmean_rhs": f.get("regmean_rhs", 0),
                                       "dev_select_tokens": (a.get("selection") or {}).get("dev_tokens") or (a.get("selection") or {}).get("dev_select_tokens"),
                                       "merge_total": f.get("regmean_gram", 0) + f.get("regmean_solve", 0) + f.get("regmean_rhs", 0)})(d.get("flops") or {})}


def main():
    out = {"curve": {}, "missing": []}
    R = {}
    for chain, bns in CHAINS.items():
        for bundle, N in bns:
            for arm in ARMS:
                r = load(bundle, arm)
                if r is None:
                    out["missing"].append(f"1.1_GSCALE_{bundle}_{arm}")
                else:
                    R[(bundle, arm)] = r
    # curve: per arm, per bundle -> |Δppl|, general_kept, retention, mmlu
    for arm in ARMS:
        row = {}
        for chain, bns in CHAINS.items():
            for bundle, N in bns:
                r = R.get((bundle, arm))
                if r and "retention" in r:
                    row[bundle] = {"N": N, "abs_ppl": (abs(r["ppl_pct"]) if r.get("ppl_pct") is not None else None),
                                   "ppl_pct": r.get("ppl_pct"), "general_kept": r.get("general_kept"),
                                   "retention": r.get("retention"), "mmlu": r.get("mmlu"), "sel": r.get("sel"),
                                   "base": r.get("base"), "errors": r.get("errors")}
        out["curve"][arm] = row
    # judgment: retention + distribution at N=50, cheap gate (v9gatec) vs each LoRA form
    def cases(bundle):
        cs = []
        core = ("v9gatec", "lora2", "lora2ta", "lora2ties", "lora2rm")
        if not all((bundle, a) in R and R[(bundle, a)].get("stacked") for a in core):
            return cs
        for rule in R[(bundle, "v9gatec")]["stacked"]:
            sol = {a: (R[(bundle, a)]["solo"].get(rule, {}) or {}).get("test_reward") for a in core}
            if any(s is None or s <= 0 for s in sol.values()):
                continue
            cs.append({"bundle": bundle, "rule": rule,
                       "ret": {a: (R[(bundle, a)]["stacked"].get(rule) or {}).get("retention_test") for a in core}})
        return cs
    allcases = cases("I_N50") + cases("II_N50")
    out["n_cases_N50"] = len(allcases)

    def judge(y):  # cheap gate vs LoRA form y
        d = [c["ret"]["v9gatec"] - c["ret"][y] for c in allcases
             if c["ret"].get("v9gatec") is not None and c["ret"].get(y) is not None]
        if not d:
            return None
        m = statistics.mean(d); w = sum(x > 0 for x in d); l = sum(x < 0 for x in d)
        return {"n": len(d), "mean_d": round(m, 4), "wins": w, "losses": l,
                "verdict": "더 남긴다" if (m >= 0.05 and w > l) else ("덜 남긴다" if m <= -0.05 else "차이 없음")}
    out["retention_judge_N50"] = {y: judge(y) for y in ("lora2", "lora2ta", "lora2ties", "lora2rm")}
    # distribution: |Δppl| cheap gate <= 0.5 x LoRA form, both chains N50
    dist = {}
    for y in ("lora2", "lora2ta", "lora2ties", "lora2rm"):
        ok = {}
        for bundle in ("I_N50", "II_N50"):
            g = R.get((bundle, "v9gatec")); ly = R.get((bundle, y))
            if g and ly and g.get("ppl_pct") is not None and ly.get("ppl_pct") is not None:
                ok[bundle] = {"gate_abs_ppl": round(abs(g["ppl_pct"]), 3), "lora_abs_ppl": round(abs(ly["ppl_pct"]), 3),
                              "gate_kept": g.get("general_kept"), "lora_kept": ly.get("general_kept"),
                              "half_ok": abs(g["ppl_pct"]) <= 0.5 * abs(ly["ppl_pct"]),
                              "base": g.get("base") and ly.get("base")}
        if len(ok) == 2:
            dist[y] = {"detail": ok, "verdict": ("판정 안 함" if not all(v["base"] for v in ok.values())
                                                 else "분포 덜 바꿈" if all(v["half_ok"] for v in ok.values()) else "통과 못 함")}
        else:
            dist[y] = {"detail": ok, "verdict": "아직 없음"}
    out["distribution_judge_N50"] = dist
    # merge overhead per arm per bundle (RegMean Gram/solve FLOPs; TA/TIES dev-select tokens; plain sum ~ 0)
    mc = {}
    for arm in ARMS:
        mc[arm] = {}
        for chain, bns in CHAINS.items():
            for bundle, Nn in bns:
                r = R.get((bundle, arm))
                if r and r.get("merge_flops"):
                    mf = r["merge_flops"]
                    mc[arm][bundle] = {"merge_flops": mf.get("merge_total", 0), "dev_select_tokens": mf.get("dev_select_tokens")}
    out["merge_overhead"] = mc
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
