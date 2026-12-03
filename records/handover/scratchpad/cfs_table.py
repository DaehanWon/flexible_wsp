import json, glob, re, sys
# CFS (cf_gate.json) per arm x variant: format B ES / PS / NS_test / harmonic mean; plus proj record counts
pats = sys.argv[1:] or ["1.1_CFS_V9E_cf*", "1.1_CFS_V9NE_cf*", "1.1_CFS_V9NDE_cf*"]
rows = {}
extra = {}
for pat in pats:
    for f in glob.glob(pat + "/sessions/*/cf_gate.json"):
        m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", f.split("/")[-2])
        if not m:
            continue
        d = json.load(open(f))
        arm = m.group(4)
        for name, v in (d.get("variants") or {}).items():
            s = (v.get("summary") or {}).get("B")
            if not s:
                continue
            nt = ((s.get("subsets") or {}).get("NS_test") or {}).get("value")
            rows.setdefault((arm, name), []).append((s["ES"], s["PS"], nt))
        pr = d.get("proj") or {}
        for k in ("projs_statements_empty", "n_dev_neighbours", "n_listed_names", "projn_dataset_records_used"):
            if k in pr:
                extra.setdefault((arm, k), []).append(pr[k])
def hm(a, b, c):
    return 0.0 if min(a, b, c) <= 0 else 3 / (1 / a + 1 / b + 1 / c)
print(f"{'arm':14s} {'variant':10s} {'n':>3s} {'ES':>6s} {'PS':>6s} {'NS_t':>6s} {'S_t':>6s}")
for (arm, name) in sorted(rows):
    r = [x for x in rows[(arm, name)] if x[2] is not None]
    if not r:
        continue
    es = sum(x[0] for x in r) / len(r); ps = sum(x[1] for x in r) / len(r); nt = sum(x[2] for x in r) / len(r)
    print(f"{arm:14s} {name:10s} {len(r):3d} {es:6.3f} {ps:6.3f} {nt:6.3f} {hm(es, ps, nt):6.3f}")
for (arm, k), v in sorted(extra.items()):
    print(arm, k, "mean", round(sum(v) / len(v), 2), "n", len(v))
