import json, glob, re, sys, random
# per-session format-B paper metrics from cf_prob.json; pair v9n/v9nm2 sessions with v9 sessions on the same (relation, item, seed)
def load(pat):
    out = {}
    for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
        d = json.load(open(f))
        name = f.split("/")[-2]
        m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", name)
        if not m:
            continue
        key = (m.group(1), int(m.group(2)), int(m.group(3)))
        arm = m.group(4)
        met = d.get("summary") or {}
        B = met.get("B") if isinstance(met, dict) else None
        if B is None:
            continue
        sub = B.get("subsets") or {}
        out.setdefault(arm, {})[key] = {"ES": B["ES"], "PS": B["PS"], "NS": B["NS"], "S": B["S"],
                                        "NS_test": (sub.get("NS_test") or {}).get("value"), "PS_test": (sub.get("PS_test") or {}).get("value")}
    return out
if len(sys.argv) > 1 and sys.argv[1] == "keys":
    f = glob.glob("1.1_CFP_1.1_V9NDE_cf1/sessions/*/cf_prob.json")[0]
    d = json.load(open(f))
    print("top", list(d.keys()))
    met = d["formats"]
    print("B keys", list(met["B"].keys()))
    print("B subsets", json.dumps(met["B"]["subsets"])[:600])
    print("B counts", json.dumps(met["B"]["counts"])[:300])
    sys.exit()
ref = {}
for p in sorted(glob.glob("1.1_CFP_1.1_V9E_cf*")):
    for a, v in load(p).items():
        ref.setdefault(a, {}).update(v)
for tag in ("V9NDE", "V9NE"):
    new = {}
    for p in sorted(glob.glob(f"1.1_CFP_1.1_{tag}_cf*")):
        for a, v in load(p).items():
            new.setdefault(a, {}).update(v)
    for a, v in new.items():
        keys = sorted(k for k in v if k in ref.get("v9_auto", {}))
        if not keys:
            print(tag, a, "no shared pairs"); continue
        print(f"== {tag} {a}: {len(keys)} sessions shared with v9 (of {len(v)})")
        for mtr in ("ES", "PS", "NS", "S", "NS_test", "PS_test"):
            xs = [(v[k][mtr], ref["v9_auto"][k][mtr]) for k in keys if v[k][mtr] is not None and ref["v9_auto"][k][mtr] is not None]
            if not xs:
                continue
            d = [x - y for x, y in xs]
            w = sum(1 for x in d if x > 1e-9); l = sum(1 for x in d if x < -1e-9)
            # relation-cluster bootstrap of mean diff
            rels = sorted(set(k[0] for k in keys))
            by = {r: [v[k][mtr] - ref["v9_auto"][k][mtr] for k in keys if k[0] == r and v[k][mtr] is not None and ref["v9_auto"][k][mtr] is not None] for r in rels}
            rng = random.Random(20261205); bs = []
            for _ in range(10000):
                smp = [x for r in (rng.choice(rels) for _ in rels) for x in by[r]]
                bs.append(sum(smp) / len(smp) if smp else 0)
            bs.sort()
            print(f"  {mtr}: new {sum(x for x,_ in xs)/len(xs):.3f}  v9 {sum(y for _,y in xs)/len(xs):.3f}  diff {sum(d)/len(d):+.3f}  LB95 {bs[500]:+.3f}  W/L {w}/{l}")
