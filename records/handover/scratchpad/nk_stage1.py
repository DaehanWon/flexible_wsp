import json, glob, re, random
# v9nk stage 1: same 16 sessions (relation, item, seed) vs the dataset-neighbour variant (v9n_auto) and v9; formats B and A
def load(pats):
    out = {}
    for pat in pats:
        for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
            m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", f.split("/")[-2])
            if not m: continue
            d = json.load(open(f))
            if d.get("status") != "ok": continue
            for fmt in ("B", "A"):
                s = (d.get("summary") or {}).get(fmt)
                if not s: continue
                sub = s.get("subsets") or {}
                nt = (sub.get("NS_test") or {}).get("value")
                xs = [s["ES"], s["PS"], nt]
                out.setdefault((m.group(4), fmt), {})[(m.group(1), int(m.group(2)), int(m.group(3)))] = {
                    "ES": s["ES"], "PS": s["PS"], "NS_test": nt, "S": 0.0 if None in xs or min(xs) <= 0 else 3 / sum(1 / x for x in xs)}
    return out
new = load(["1.1_CFP_1.1_V9NK_cf*"])
ref = load(["1.1_CFP_1.1_V9NDE_cf*", "1.1_CFP_1.1_V9E_cf*"])
for fmt in ("B", "A"):
    nk = new.get(("v9nk_auto", fmt), {})
    for rarm in ("v9n_auto", "v9_auto"):
        rv = ref.get((rarm, fmt), {})
        keys = sorted(k for k in nk if k in rv)
        print(f"== fmt {fmt}: v9nk vs {rarm}: {len(keys)} shared sessions (v9nk has {len(nk)})")
        for mtr in ("ES", "PS", "NS_test", "S"):
            xs = [(nk[k][mtr], rv[k][mtr]) for k in keys if nk[k][mtr] is not None and rv[k][mtr] is not None]
            if not xs: continue
            d = [a - b for a, b in xs]
            w = sum(1 for x in d if x > 1e-9); l = sum(1 for x in d if x < -1e-9)
            rels = sorted(set(k[0] for k in keys))
            by = {r: [nk[k][mtr] - rv[k][mtr] for k in keys if k[0] == r and nk[k][mtr] is not None and rv[k][mtr] is not None] for r in rels}
            rng = random.Random(20261205); bs = []
            for _ in range(10000):
                smp = [x for r in (rng.choice(rels) for _ in rels) for x in by[r]]
                bs.append(sum(smp) / len(smp) if smp else 0)
            bs.sort()
            print(f"  {mtr}: v9nk {sum(a for a,_ in xs)/len(xs):.3f}  {rarm} {sum(b for _,b in xs)/len(xs):.3f}  diff {sum(d)/len(d):+.3f}  LB95 {bs[500]:+.3f}  W/L {w}/{l}")
