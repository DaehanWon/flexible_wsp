import json, glob, os
root = "/data/daehan/Flexible_WSP/1.0/runs"
want = ["1.1_V9Fd5_cf*/sessions/*P103__tes15*", "1.1_V9Fd5_cf*/sessions/*P140__tes36*", "1.1_V9Fd5_cf*/sessions/*P106__tes50*",
        "1.1_V9F_cf*/sessions/*P17__tes17*", "1.1_V9Fn_cf*/sessions/*P176__tes9*", "1.1_V9F_cf*/sessions/*P178__tes9*",
        "1.1_V9NM4T_*/sessions/*P138__tes16*", "1.1_V9NM4T_*/sessions/*P108__tes12*", "1.1_V9NM4T_*/sessions/*P19__tes20*"]
def cut(s, n=150): return repr(str(s).replace("\n", " ")[:n])
for w in want:
    for d in sorted(glob.glob(root + "/" + w)):
        p = d + "/result.json"
        if not os.path.exists(p): continue
        r = json.load(open(p))
        print("==", d.split("/runs/")[1][-75:], "test", r.get("test_reward"), "k", [ (e.get("strength_k"), e.get("strength")) for e in (r.get("edits") or [])][:1])
        print("   rule:", cut((r.get("detail") or {}).get("rule"), 160))
        for e in (r.get("test_target_outputs") or [])[:1]:
            print("   TEST Q:", cut(e.get("question"), 140)); print("     OUT:", cut(e.get("output"))); print("     ORIG:", cut(e.get("original_output"), 80), "succ", e.get("success"))
        for e in [x for x in (r.get("example_outputs") or []) if x.get("group") in ("nearby_controls",)][:2]:
            print("   NB Q:", cut(e.get("question"), 100), "OUT:", cut(e.get("output"), 110), "ORIG:", cut(e.get("original_output"), 60), "succ", e.get("success"))
        if "V9NM4T" in d:
            v = ((r.get("detail") or {}).get("v9n") or {})
            print("   v9n keys:", list(v.keys())[:30])
            for k in ("repair", "repair_rounds", "rounds", "failures", "collected"):
                if k in v: print("   ", k, json.dumps(v[k])[:700])
