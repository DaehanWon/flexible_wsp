import json, glob, re, random
from math import comb
def load(pats, arm=None):
    out = {}
    for pat in pats:
        for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
            m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", f.split("/")[-2])
            if not m or (arm and m.group(4) != arm): continue
            d = json.load(open(f))
            if d.get("status") != "ok": continue
            if (((d.get("sanity") or {}).get("reproduction") or {}).get("match_rate") or 0) < 0.9: continue
            s = (d.get("summary") or {}).get("B") or {}
            out[(m.group(1), int(m.group(2)))] = {"ES": s.get("ES"), "PS": s.get("PS"), "NS": ((s.get("subsets") or {}).get("NS_test") or {}).get("value")}
    return out
def hm(e):
    xs = [e["ES"], e["PS"], e["NS"]]
    return 0.0 if any(x is None or x <= 0 for x in xs) else 3 / sum(1 / x for x in xs)
def sign_p(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0
def comp(a, b, keys, f, label):
    ds = [(k[0], f(a[k]) - f(b[k])) for k in keys if f(a[k]) is not None and f(b[k]) is not None]
    if not ds: print(label, "no data"); return
    rels = sorted(set(r for r, _ in ds)); by = {r: [x for q, x in ds if q == r] for r in rels}
    rng = random.Random(20261205); bs = []
    for _ in range(10000):
        smp = [x for r in (rng.choice(rels) for _ in rels) for x in by[r]]; bs.append(sum(smp) / len(smp))
    bs.sort(); w = sum(1 for _, x in ds if x > 1e-9); l = sum(1 for _, x in ds if x < -1e-9)
    print(f"{label}: n {len(ds)} diff {sum(x for _, x in ds)/len(ds):+.3f} LB95 {bs[500]:+.3f} W/L {w}/{l} p {sign_p(w, l):.4f}")
import sys
nl = load(["1.1_CFP_1.1_V9NL412_cf*", "1.1_CFP_1.1_V9NL412_ae*"], "v9nL412_auto")
ae = load(["1.1_CFP_1.1_AEFIX_F48p_*"], "alphaedit_mo_plain_ref")
cf = load(["1.1_CFP_1.1_V9CF_*"], "v9cf_auto")
print("rescored cases: v9nL412", len(nl), "| AlphaEdit", len(ae), "| v9cf", len(cf))
keys = sorted(k for k in cf if k in nl)
if keys:
    for nm, d in (("v9cf", cf), ("v9nL412", nl)):
        print("  %s on %d common cases: ES %.3f PS %.3f NS %.3f HM %.3f" % (nm, len(keys), *[sum(d[k][m] for k in keys)/len(keys) for m in ("ES","PS","NS")], sum(hm(d[k]) for k in keys)/len(keys)))
    comp(cf, nl, keys, hm, "  HM v9cf - v9nL412")
    for mt in ("ES", "PS", "NS"): comp(cf, nl, keys, lambda e, m=mt: e[m], "  %s v9cf - v9nL412" % mt)
k2 = sorted(k for k in cf if k in ae)
if k2:
    comp(cf, ae, k2, hm, "  HM v9cf - AlphaEdit")
# fresh 36: v9nL412 vs v9n
fr = load(["1.1_CFP_1.1_V9NL412_F*"], "v9nL412_auto"); v9n = load(["1.1_CFP_1.1_V9Fn_cf*"], "v9n_auto")
k3 = sorted(k for k in fr if k in v9n)
print("fresh cases rescored (4-12 layers / with a 34-layer partner):", len(fr), "/", len(k3))
if k3:
    for mt in ("ES", "PS", "NS"): print("   %s: 4-12 %.3f, 34 layers %.3f" % (mt, sum(fr[k][mt] for k in k3)/len(k3), sum(v9n[k][mt] for k in k3)/len(k3)))
    comp(fr, v9n, k3, lambda e: e["NS"], "   NS 4-12 - 34"); comp(fr, v9n, k3, lambda e: e["PS"], "   PS 4-12 - 34"); comp(fr, v9n, k3, hm, "   HM 4-12 - 34")
