import json, glob, re, sys
# Same-pair frontier table from cf_prob.json (paper metrics), formats B (chat) and A (raw), per arm, on the pairs common to all arms.
RUNS = sys.argv[1:] or ["1.1_CFP_1.1_V9E_cf*", "1.1_CFP_1.1_V9NDE_cf*", "1.1_CFP_1.1_V9NE_cf*", "1.1_CFP_1.1_MEMIT_V9Ep_*"]
data = {}
for pat in RUNS:
    for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
        name = f.split("/")[-2]
        m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", name)
        if not m:
            continue
        d = json.load(open(f))
        if d.get("status") != "ok":
            continue
        key = (m.group(1), int(m.group(2)))          # pair = (relation, item); seed differs only by arm order
        arm = m.group(4)
        rec = {}
        for fmt in ("B", "A"):
            s = (d.get("summary") or {}).get(fmt)
            if not s:
                continue
            sub = s.get("subsets") or {}
            rec[fmt] = {"ES": s["ES"], "PS": s["PS"], "NS": s["NS"], "S": s["S"],
                        "NS_test": (sub.get("NS_test") or {}).get("value"), "PS_test": (sub.get("PS_test") or {}).get("value")}
        data.setdefault(arm, {})[key] = rec
arms = sorted(data)
common = set.intersection(*[set(v) for v in data.values()]) if data else set()
print("arms:", {a: len(data[a]) for a in arms}, "common pairs:", len(common))
def hm(es, ps, ns):
    xs = [es, ps, ns]
    return 0.0 if min(xs) <= 0 else 3 / sum(1 / x for x in xs)
for fmt in ("B", "A"):
    print(f"-- format {fmt} (common pairs only)")
    print(f"{'arm':28s} {'n':>3s} {'ES':>6s} {'PS':>6s} {'NS':>6s} {'NS_t':>6s} {'S_t':>6s}")
    for a in arms:
        rows = [data[a][k][fmt] for k in sorted(common) if fmt in data[a][k]]
        if not rows:
            continue
        mean = lambda m: sum(r[m] for r in rows if r[m] is not None) / max(1, sum(1 for r in rows if r[m] is not None))
        es, ps, ns, nst = mean("ES"), mean("PS"), mean("NS"), mean("NS_test")
        print(f"{a:28s} {len(rows):3d} {es:6.3f} {ps:6.3f} {ns:6.3f} {nst:6.3f} {hm(es, ps, nst):6.3f}")
