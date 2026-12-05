import json, collections
def fam(k):
    t = k.split(":")[0]
    if t.startswith("counterfact"): return "fact"
    if t.startswith("resistance"): return "rfs"
    return "behaviour"
for b in ("I_N20", "II_N20", "I_N50", "II_N50"):
    try:
        g = json.load(open(f"1.1_GSCALE_{b}_lora2rm/result.json"))["by_arm"]["lora2rm"]["stacked"]
        s = json.load(open(f"1.1_RMAG_{b}_lora2rm_strat_tgt/result.json"))["by_arm"]["lora2rm_strat_tgt"]["grid"]
        u = json.load(open(f"1.1_RMALG_{b}_lora2rm_awc_grid/result.json"))["by_arm"]["lora2rm_awc_grid"]["grid"]
    except Exception as e:
        print(b, "ERR", type(e).__name__, e); continue
    base = {k: v.get("test_reward") for k, v in g.items()}
    n = len(base)
    print(f"== {b}: {n} rules; plain mean {sum(base.values())/n:.4f}; by kind", {f: round(sum(v for k, v in base.items() if fam(k) == f) / max(1, sum(fam(k) == f for k in base)), 3) for f in ("behaviour", "rfs", "fact")}, {f: sum(fam(k) == f for k in base) for f in ("behaviour", "rfs", "fact")})
    pts = [("uni30", (u.get("30") or u.get("30.0") or {}).get("stacked"))] + [(p, (s.get(p) or {}).get("stacked")) for p in ("f1", "f30", "f100", "f300")]
    for name, st in pts:
        if not st: print("  ", name, "missing"); continue
        d = {k: st[k]["test_reward"] - base[k] for k in base}
        tot = sum(d.values()) / n
        by = {f: round(sum(v for k, v in d.items() if fam(k) == f) / n, 4) for f in ("behaviour", "rfs", "fact")}
        chg = sorted(((v, k) for k, v in d.items() if abs(v) > 1e-9))
        big = [f"{k.split(':')[0].replace('counterfact_','cf')}:{v:+.2f}" for v, k in chg if abs(v) >= 0.2]
        print(f"   {name:6s} mean diff {tot:+.4f} | contribution by kind {by} | rules changed {len(chg)}/{n} (down {sum(v<0 for v,_ in chg)}, up {sum(v>0 for v,_ in chg)}) | |diff|>=0.2: {big[:8]}")
