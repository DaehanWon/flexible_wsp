import json, glob, re
def load(pats, arm):
    out = {}
    for pat in pats:
        for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
            m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", f.split("/")[-2])
            if not m or m.group(4) != arm: continue
            out[(m.group(1), int(m.group(2)))] = (f, json.load(open(f)))
    return out
a = load(["1.1_CFP_1.1_V9NL412_cf*"], "v9nL412_auto")
b = load(["1.1_CFP_1.1_V9NDE_cf*"], "v9n_auto")
rows = []
for k in a:
    if k not in b: continue
    pa = ((a[k][1].get("summary") or {}).get("B") or {}).get("PS"); pb = ((b[k][1].get("summary") or {}).get("B") or {}).get("PS")
    if pa is not None and pb is not None: rows.append((pa - pb, k))
rows.sort()
print("PS diffs (v9nL412 - v9n):", [(round(d,2), k[0]+":"+str(k[1])) for d, k in rows])
d, k = rows[0]
fa, ca = a[k]; fb, cb = b[k]
print("\nworst case", k, "diff", d)
print("cf_prob keys:", list(ca.keys())[:20])
B = ca.get("B") or (ca.get("per_format") or {}).get("B") or {}
print("B keys:", list(B.keys())[:20] if isinstance(B, dict) else type(B))
for name, c in (("v9nL412", ca), ("v9n", cb)):
    det = c.get("details") or c.get("per_prompt") or (c.get("B") or {})
    s = json.dumps(det)[:1500]
    print("\n==", name, s)
sess = fa.replace("1.1_CFP_1.1_", "1.1_").replace("/cf_prob.json", "/result.json")
try:
    r = json.load(open(sess)); det = r.get("detail") or {}
    print("\ntrain examples:", [str(e.get("q") or e.get("question") or e)[:80] for e in (det.get("examples") or [])[:6]])
    print("layer_set", [e.get("layer_set") for e in r.get("edits") or []], "test", r.get("test_reward"))
except Exception as e: print("no session", sess, e)
