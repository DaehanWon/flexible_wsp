import json, glob, re, random
from math import comb
def load(pats):
    out = {}
    for pat in pats:
        for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
            m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", f.split("/")[-2])
            if not m: continue
            d = json.load(open(f))
            if d.get("status") != "ok": continue
            rep = ((d.get("sanity") or {}).get("reproduction") or {}).get("match_rate")
            s = (d.get("summary") or {}).get("B") or {}
            sub = s.get("subsets") or {}
            out.setdefault(m.group(4), {})[(m.group(1), int(m.group(2)))] = {"ES": s.get("ES"), "PS": s.get("PS"), "NS_test": (sub.get("NS_test") or {}).get("value"), "rep": rep}
    return out
new = load(["1.1_CFP_1.1_V9NL48_cf*", "1.1_CFP_1.1_V9NL412_cf*"])
ref = load(["1.1_CFP_1.1_AEFIX_*", "1.1_CFP_1.1_V9NDE_cf*"])
print("arms new", {a: len(v) for a, v in new.items()}, "ref", {a: len(v) for a, v in ref.items()})
def sign_p(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0
for arm in ("v9nL48_auto", "v9nL412_auto"):
    for rarm in sorted(ref):
        a = new.get(arm, {}); b = ref.get(rarm, {})
        keys = sorted(k for k in a if k in b and (a[k]["rep"] or 0) >= 0.9 and (b[k]["rep"] or 0) >= 0.9)
        if not keys: print(arm, "vs", rarm, "no shared"); continue
        line = f"{arm} vs {rarm} n={len(keys)}"
        for mt in ("ES", "PS", "NS_test"):
            xs = [(a[k][mt], b[k][mt]) for k in keys if a[k][mt] is not None and b[k][mt] is not None]
            d = [x - y for x, y in xs]; w = sum(1 for x in d if x > 1e-9); l = sum(1 for x in d if x < -1e-9)
            line += f" | {mt} {sum(x for x,_ in xs)/len(xs):.3f} vs {sum(y for _,y in xs)/len(xs):.3f} ({sum(d)/len(d):+.3f}, {w}/{l}, p {sign_p(w,l):.3f})"
        print(line)
def hm(e):
    xs=[e["ES"],e["PS"],e["NS_test"]]
    return 0 if any(x is None or x<=0 for x in xs) else 3/sum(1/x for x in xs)
for arm in ("v9nL48_auto","v9nL412_auto"):
    for rarm in sorted(ref):
        a=new.get(arm,{}); b=ref[rarm]
        keys=sorted(k for k in a if k in b and (a[k]["rep"] or 0)>=0.9 and (b[k]["rep"] or 0)>=0.9)
        if not keys: continue
        d=[hm(a[k])-hm(b[k]) for k in keys]; w=sum(1 for x in d if x>1e-9); l=sum(1 for x in d if x<-1e-9)
        print(f"HM {arm} vs {rarm} n={len(keys)}: {sum(hm(a[k]) for k in keys)/len(keys):.3f} vs {sum(hm(b[k]) for k in keys)/len(keys):.3f} diff {sum(d)/len(d):+.3f} W/L {w}/{l} p {sign_p(w,l):.3f}")
