import json, glob, re, random
from math import comb
# 36 fresh pairs (pre-registered 05:16 / 05:45 / 05:50): verdicts A (v9nm2 - v9), D (v9n - v9), E (v9nd5 - v9) on paper-metric NS_test,
# chat format B; one-sided exact sign test (zeros dropped), relation-cluster bootstrap 10k seed 20261205 one-sided 95% LB (zeros kept),
# pairs kept only if both sessions are rescored with reproduction match_rate >= 0.9; Holm over the verdicts present.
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
            out.setdefault(m.group(4), {})[(m.group(1), int(m.group(2)))] = {
                "ES": s.get("ES"), "PS": s.get("PS"), "NS_test": (sub.get("NS_test") or {}).get("value"),
                "graded": (d.get("string_scores") or {}).get("test_reward"), "rep": rep}
    return out
data = load(["1.1_CFP_1.1_V9F_cf*", "1.1_CFP_1.1_V9Fn_cf*", "1.1_CFP_1.1_V9Fd5_cf*"])
print("sessions per arm:", {a: len(v) for a, v in data.items()})
def sign_p(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0
def stat(arm, ref, met):
    keys = sorted(k for k in data.get(arm, {}) if k in data.get(ref, {})
                  and (data[arm][k]["rep"] or 0) >= 0.9 and (data[ref][k]["rep"] or 0) >= 0.9
                  and data[arm][k][met] is not None and data[ref][k][met] is not None)
    if not keys: return None
    ds = [(k[0], data[arm][k][met] - data[ref][k][met]) for k in keys]
    rels = sorted(set(r for r, _ in ds)); by = {r: [x for q, x in ds if q == r] for r in rels}
    rng = random.Random(20261205); bs = []
    for _ in range(10000):
        smp = [x for r in (rng.choice(rels) for _ in rels) for x in by[r]]
        bs.append(sum(smp) / len(smp))
    bs.sort()
    w = sum(1 for _, x in ds if x > 1e-9); l = sum(1 for _, x in ds if x < -1e-9)
    return {"n": len(ds), "new": sum(data[arm][k][met] for k in keys) / len(keys), "ref": sum(data[ref][k][met] for k in keys) / len(keys),
            "diff": sum(x for _, x in ds) / len(ds), "lb": bs[500], "w": w, "l": l, "p": sign_p(w, l)}
res = {}
for tag, arm in (("A", "v9nm2_auto"), ("D", "v9n_auto"), ("E", "v9nd5_auto")):
    r = stat(arm, "v9_auto", "NS_test")
    if r: res[tag] = (arm, r)
# Holm over m = 3 fixed (05:50 registration); E was not judged (10:3x decision) -> enters Holm with p = 1 (11:0x rule)
E_desc = dict(res["E"][1]) if "E" in res else None
if "E" in res: res["E"][1]["p"] = 1.0
else: res["E"] = ("v9nd5_auto", {"n": 0, "new": float("nan"), "ref": float("nan"), "diff": float("nan"), "lb": float("nan"), "w": 0, "l": 0, "p": 1.0})
order = sorted(res, key=lambda t: res[t][1]["p"]); m = 3; passed = {}
print("E descriptive only (not judged):", E_desc)
stop = False
for i, t in enumerate(order):
    thr = 0.05 / (m - i)
    ok = (not stop) and res[t][1]["p"] < thr and res[t][1]["lb"] > 0
    if not (res[t][1]["p"] < thr): stop = True
    passed[t] = (ok, thr)
for t in ("A", "D", "E"):
    if t not in res: print(t, "no data yet"); continue
    arm, r = res[t]
    print(f"{t} {arm} - v9 NS_test: n {r['n']} new {r['new']:.3f} v9 {r['ref']:.3f} diff {r['diff']:+.3f} LB95 {r['lb']:+.3f} W/L {r['w']}/{r['l']} p {r['p']:.4f} Holm thr {passed[t][1]:.4f} -> {'PASS' if passed[t][0] else 'not passed'}")
    for met in ("ES", "PS", "graded"):
        q = stat(arm, "v9_auto", met)
        if q: print(f"    {met}: new {q['new']:.3f} v9 {q['ref']:.3f} diff {q['diff']:+.3f} LB95 {q['lb']:+.3f} W/L {q['w']}/{q['l']}")
# B-type check and frontier ratio C
for arm in ("v9_auto", "v9nm2_auto", "v9n_auto", "v9nd5_auto"):
    v = data.get(arm, {})
    if not v: continue
    ks = [k for k in v if (v[k]["rep"] or 0) >= 0.9]
    mean = lambda mt: sum(v[k][mt] for k in ks if v[k][mt] is not None) / max(1, sum(1 for k in ks if v[k][mt] is not None))
    print(f"C {arm:11s} n {len(ks)} ES {mean('ES'):.3f} PS {mean('PS'):.3f} NS_test {mean('NS_test'):.3f} graded {mean('graded'):.3f}")
low = [(a, k) for a, v in data.items() for k in v if (v[k]["rep"] or 0) < 0.9]
print("reproduction < 0.9:", low)
