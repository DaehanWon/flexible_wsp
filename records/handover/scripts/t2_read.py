import json, glob, os
for run in ("1.1_T2_A", "1.1_T2_B"):
    for d in sorted(glob.glob(f"/data/daehan/Flexible_WSP/1.0/runs/{run}/sessions/*")):
        p = os.path.join(d, "result.json")
        if not os.path.exists(p): continue
        r = json.load(open(p))
        bg = ((r.get("test_detail") or {}).get("by_group") or {})
        t = bg.get("targets") or {}
        print(run, os.path.basename(d)[-62:], r.get("status"), "test", round(r.get("test_reward") or 0, 3), "tgt", f"{t.get('successes')}/{t.get('count')} base {t.get('base_successes')}", "gpuh", round((r.get("cost") or {}).get("gpu_hours_target") or 0, 3))
        for e in (r.get("test_target_outputs") or [])[:2]:
            print("    Q:", str(e.get("question"))[:90].replace("\n", " "), "=>", repr(str(e.get("output") or e.get("answer"))[:110]))
