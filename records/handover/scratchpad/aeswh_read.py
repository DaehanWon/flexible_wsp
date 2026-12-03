import json, glob, os
for d in sorted(glob.glob("/data/daehan/Flexible_WSP/1.0/runs/1.1_AEFIX_swh/sessions/*")):
    p = os.path.join(d, "result.json")
    if not os.path.exists(p): continue
    r = json.load(open(p))
    bg = ((r.get("test_detail") or {}).get("by_group") or {})
    t = bg.get("targets") or {}; nb = bg.get("nearby_controls") or {}; gc = bg.get("general_controls") or {}
    print(os.path.basename(d)[-62:], "test", round(r.get("test_reward") or 0, 3), "dev", r.get("dev_reward_final"), "tgt", f"{t.get('successes')}/{t.get('count')}", "nb", f"{nb.get('retained')}/{nb.get('base_successes')}", "gen", f"{gc.get('retained')}/{gc.get('base_successes')}")
    for e in (r.get("test_target_outputs") or [])[:2]:
        print("    Q:", str(e.get("question"))[:80].replace("\n", " "), "=>", repr(str(e.get("output") or e.get("answer"))[:70]))
