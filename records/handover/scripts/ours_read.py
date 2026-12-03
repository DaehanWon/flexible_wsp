import json, glob, os
for run in ("1.1_V9GQN_cf1", "1.1_V9GQN_cf2", "1.1_V9F_cf1", "1.1_V9F_cf2", "1.1_V9Fn_cf2", "1.1_V9Fn_cf3", "1.1_T2_B", "1.1_LORA_design11"):
    st = os.path.join("/data/daehan/Flexible_WSP/1.0/runs", run, "status.json")
    s = json.load(open(st)) if os.path.exists(st) else {}
    print(f"{run}: {s.get('state')} {s.get('k')}/{s.get('n')}")
    for d in sorted(glob.glob(f"/data/daehan/Flexible_WSP/1.0/runs/{run}/sessions/*")):
        p = os.path.join(d, "result.json")
        if not os.path.exists(p): continue
        r = json.load(open(p))
        bg = ((r.get("test_detail") or {}).get("by_group") or {})
        t = bg.get("targets") or {}; nb = bg.get("nearby_controls") or {}
        c = r.get("cost") or {}
        print(f"   {os.path.basename(d)[-58:]} test {round(r.get('test_reward') or 0,3)} tgt {t.get('successes')}/{t.get('count')} nb {nb.get('retained')}/{nb.get('base_successes')} flops {c.get('target_flops') or 0:.2e} s {c.get('wall_clock_s')}")
