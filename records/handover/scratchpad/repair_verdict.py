import json, glob, re
def load(pats):
    out = {}
    for pat in pats:
        for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
            m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", f.split("/")[-2])
            if not m: continue
            d = json.load(open(f))
            if d.get("status") != "ok": continue
            s = (d.get("summary") or {}).get("B") or {}
            sub = s.get("subsets") or {}
            out.setdefault(m.group(4), {})[(m.group(1), int(m.group(2)), int(m.group(3)))] = {"ES": s.get("ES"), "PS": s.get("PS"), "NS_test": (sub.get("NS_test") or {}).get("value")}
    return out
new = load(["1.1_CFP_1.1_V9NM4T_*"]).get("v9nm4_auto", {})
ref = load(["1.1_CFP_1.1_V9NE_cf*"]).get("v9nm2_auto", {})
keys = sorted(k for k in new if k in ref)
print("shared sessions", len(keys), "of", len(new))
for mt in ("ES", "PS", "NS_test"):
    xs = [(new[k][mt], ref[k][mt]) for k in keys if new[k][mt] is not None and ref[k][mt] is not None]
    if not xs: continue
    d = [a - b for a, b in xs]
    print(f"  {mt}: repair {sum(a for a,_ in xs)/len(xs):.3f} names {sum(b for _,b in xs)/len(xs):.3f} diff {sum(d)/len(d):+.3f} W/L {sum(1 for x in d if x>1e-9)}/{sum(1 for x in d if x<-1e-9)}")
