# 12:1x registration: (a) v9nL412 vs fixed AlphaEdit (alphaedit_mo_plain_ref) on the 24 AE-covered cases, per-case HM diff,
# relation-cluster bootstrap 10k seed 20261205 one-sided 95% LB > 0 and one-sided sign test p < 0.05; new 8 reported apart.
# (b) fresh 36: v9nL412 vs v9n (V9Fn) NS_test LB > 0, p < 0.05, ES >= 0.95; HM vs v9n as second verdict.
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
nl = load(["1.1_CFP_1.1_V9NL412_cf*", "1.1_CFP_1.1_V9NL412_ae*"], "v9nL412_auto")
ae = load(["1.1_CFP_1.1_AEFIX_F48p_*"], "alphaedit_mo_plain_ref")
new8 = load(["1.1_CFP_1.1_V9NL412_ae*"], "v9nL412_auto")
keys = sorted(k for k in nl if k in ae)
print("(a) v9nL412 vs fixed AlphaEdit, cases", len(keys), "(new", len([k for k in keys if k in new8]), ")")
for mt in ("ES", "PS", "NS"):
    print(f"   {mt}: ours {sum(nl[k][mt] for k in keys)/len(keys):.3f} AE {sum(ae[k][mt] for k in keys)/len(keys):.3f}") if keys else None
comp(nl, ae, keys, hm, "   HM all")
comp(nl, ae, [k for k in keys if k in new8], hm, "   HM new8")
for mt in ("PS", "NS"): comp(nl, ae, keys, lambda e, m=mt: e[m], f"   {mt} all")
fr = load(["1.1_CFP_1.1_V9NL412_F*"], "v9nL412_auto")
v9n = load(["1.1_CFP_1.1_V9Fn_cf*"], "v9n_auto")
k2 = sorted(k for k in fr if k in v9n)
print("(b) fresh: v9nL412 vs v9n, cases", len(k2))
if k2:
    for mt in ("ES", "PS", "NS"): print(f"   {mt}: ours {sum(fr[k][mt] for k in k2)/len(k2):.3f} v9n {sum(v9n[k][mt] for k in k2)/len(k2):.3f}")
    comp(fr, v9n, k2, lambda e: e["NS"], "   NS")
    comp(fr, v9n, k2, hm, "   HM")
