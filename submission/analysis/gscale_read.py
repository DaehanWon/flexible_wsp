#!/usr/bin/env python3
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

    def judge(y):
        d = [c["ret"]["v9gatec"] - c["ret"][y] for c in allcases
             if c["ret"].get("v9gatec") is not None and c["ret"].get(y) is not None]
        if not d:
            return None
        m = statistics.mean(d); w = sum(x > 0 for x in d); l = sum(x < 0 for x in d)
        return {"n": len(d), "mean_d": round(m, 4), "wins": w, "losses": l,
                "verdict": "더 남긴다" if (m >= 0.05 and w > l) else ("덜 남긴다" if m <= -0.05 else "차이 없음")}
    out["retention_judge_N50"] = {y: judge(y) for y in ("lora2", "lora2ta", "lora2ties", "lora2rm")}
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
