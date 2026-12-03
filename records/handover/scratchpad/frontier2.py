import json, glob, re, sys, random
from math import comb
# Paired same-pair comparison against the ported AlphaEdit (and MEMIT): per pair, harmonic mean of ES, PS, NS_test (format B
# and A); relation-cluster bootstrap 10k (seed 20261205) one-sided 95% lower bound, one-sided exact sign test.
RUNS = ["1.1_CFP_1.1_V9E_cf*", "1.1_CFP_1.1_V9NDE_cf*", "1.1_CFP_1.1_ICE48_*", "1.1_CFP_1.1_ICEDEV48_*", "1.1_CFP_1.1_AEFIX_F48*"]
data = {}
for pat in RUNS:
    for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
        m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", f.split("/")[-2])
        if not m:
            continue
        d = json.load(open(f))
        if d.get("status") != "ok":
            continue
        rec = {}
        for fmt in ("B", "A"):
            s = (d.get("summary") or {}).get(fmt)
            if s:
                nt = ((s.get("subsets") or {}).get("NS_test") or {}).get("value")
                xs = [s["ES"], s["PS"], nt]
                rec[fmt] = {"ES": s["ES"], "PS": s["PS"], "NS_test": nt,
                            "S": 0.0 if None in xs or min(xs) <= 0 else 3 / sum(1 / x for x in xs)}
        data.setdefault(m.group(4), {})[(m.group(1), int(m.group(2)))] = rec
def sign_p(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0
print({a: len(v) for a, v in data.items()})
for ref in ("alphaedit_mo_plain_ref", "alphaedit_mo_chat_ref", "memit_mo_plain_ref", "ice_ref", "ice_dev_ref"):
    for arm in ("v9n_auto",):
        keys = sorted(set(data.get(arm, {})) & set(data.get(ref, {})))
        if not keys:
            continue
        for fmt in ("B", "A"):
            for met in ("S", "PS", "NS_test"):
                ds = [(k[0], data[arm][k][fmt][met] - data[ref][k][fmt][met]) for k in keys
                      if fmt in data[arm][k] and fmt in data[ref][k] and data[arm][k][fmt][met] is not None and data[ref][k][fmt][met] is not None]
                if not ds:
                    continue
                rels = sorted(set(r for r, _ in ds)); by = {r: [x for q, x in ds if q == r] for r in rels}
                rng = random.Random(20261205); bs = []
                for _ in range(10000):
                    smp = [x for r in (rng.choice(rels) for _ in rels) for x in by[r]]
                    bs.append(sum(smp) / len(smp))
                bs.sort()
                w = sum(1 for _, x in ds if x > 1e-9); l = sum(1 for _, x in ds if x < -1e-9)
                mn = sum(x for _, x in ds) / len(ds)
                print(f"{arm:12s} - {ref[:9]:9s} fmt {fmt} {met:7s} n {len(ds):2d} diff {mn:+.3f} LB95 {bs[500]:+.3f} W/L {w}/{l} p {sign_p(w, l):.4f}")
