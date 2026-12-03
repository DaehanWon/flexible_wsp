import json, glob, os
for d in sorted(glob.glob("/data/daehan/Flexible_WSP/1.0/runs/1.1_V9NM4T_A/sessions/*")):
    p = os.path.join(d, "result.json")
    if not os.path.exists(p): continue
    r = json.load(open(p))
    det = r.get("detail") or {}
    v = det.get("v9n") or {}
    rep = v.get("repair") or det.get("repair") or {}
    print("==", os.path.basename(d)[-50:], "test", r.get("test_reward"), "dev", r.get("dev_reward_final"))
    print("   repair keys:", list(rep.keys())[:20] if isinstance(rep, dict) else type(rep))
    print("   repair:", json.dumps(rep)[:900])
    sg = v.get("strength_gate") or {}
    print("   gate:", json.dumps(sg)[:400])
    for e in (r.get("test_target_outputs") or [])[:1]:
        print("   TEST:", str(e.get("question"))[:80], "=>", repr(str(e.get("output") or e.get("answer"))[:80]))
