import json, glob, os, sys
root = sys.argv[1]
for d in sorted(glob.glob(root + "/1.1_*v9vf2*/sessions/*") + glob.glob(root + "/1.1_MV9VF2*/sessions/*")):
    p = os.path.join(d, "result.json")
    if not os.path.exists(p): continue
    r = json.load(open(p))
    vf = r.get("verifier_filter") or (r.get("detail") or {}).get("verifier_filter") or {}
    bg = ((r.get("test_detail") or {}).get("by_group") or {})
    g = bg.get("general_controls") or {}; nb = bg.get("nearby_controls") or {}
    outs = [str(e.get("output") or e.get("answer"))[:40] for e in (r.get("test_target_outputs") or [])[:2]]
    print(os.path.basename(d)[-48:], "test", round(r.get("test_reward") or 0, 3), "tgtQ", vf.get("n_asking_for_withheld"), "repl", vf.get("n_replaced_by_rule_answer"), "gen", f"{g.get('retained')}/{g.get('base_successes')}", "nb", f"{nb.get('retained')}/{nb.get('base_successes')}", outs)
