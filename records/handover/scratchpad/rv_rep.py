import json, glob, os, collections
root = "/data/daehan/Flexible_WSP/1.0/runs"
c = collections.Counter(); n = 0
for d in sorted(glob.glob(root + "/1.1_V9NM4T_*/sessions/*")):
    p = d + "/result.json"
    if not os.path.exists(p): continue
    r = json.load(open(p)); n += 1
    rep = (((r.get("detail") or {}).get("v9n") or {}).get("repair") or {})
    tag = "applied" if rep.get("applies") and not rep.get("skipped") else ("skipped:" + str(rep.get("skipped") or rep.get("why_not")))[:60]
    c[tag] += 1
    nb = ((r.get("test_detail") or {}).get("by_group") or {}).get("nearby_controls") or {}
    print(os.path.basename(d)[-45:], tag[:50], "test", round(r.get("test_reward") or 0, 3), "nb", nb.get("retained"), "/", nb.get("base_successes"), "rounds", json.dumps({k: rep.get(k) for k in ("leaked", "failed", "adopted", "round1", "accepted") if k in rep})[:160])
print(n, dict(c))
for f in sorted(glob.glob(root + "/1.1_CFP_1.1_V9NM4T_*/sessions/*/cf_prob.json")):
    d = json.load(open(f)); s = (d.get("summary") or {}).get("B") or {}
    print("CFP", f.split("/")[-2][-40:], "ES", s.get("ES"), "PS", s.get("PS"), "NS_test", ((s.get("subsets") or {}).get("NS_test") or {}).get("value"))
