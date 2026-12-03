import json, glob, os
R = "/data/daehan/Flexible_WSP/1.0/runs"
runs = ("1.1_V9GQN_cf1", "1.1_V9GQN_cf2", "1.1_V9F_cf1", "1.1_V9F_cf2", "1.1_V9Fn_cf1", "1.1_V9Fn_cf2", "1.1_V9Fn_cf3",
        "1.1_T2_A", "1.1_T2_B", "1.1_LORA_design11")
first = True
for run in runs:
    for d in sorted(glob.glob(f"{R}/{run}/sessions/*")):
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        if first:
            print("KEYS", sorted(r.keys()))
            first = False
        bg = ((r.get("test_detail") or {}).get("by_group") or {})
        t = bg.get("targets") or {}
        nb = bg.get("nearby_controls") or {}
        gc = bg.get("general_controls") or {}
        c = r.get("cost") or {}
        print(f"== {run} {os.path.basename(d)} test {r.get('test_reward')} tgt {t.get('successes')}/{t.get('count')} "
              f"nb {nb.get('retained')}/{nb.get('base_successes')} gen {gc.get('retained')}/{gc.get('base_successes')} "
              f"flops {c.get('target_flops') or 0:.2e} wall {c.get('wall_clock_s')}")
        outs = r.get("test_target_outputs")
        if isinstance(outs, dict):
            outs = list(outs.items())
        for o in (outs or [])[:4]:
            s = json.dumps(o, ensure_ascii=False)
            print("    ", s[:330])
        cf = os.path.join(d, "cf_prob.json")
        if os.path.exists(cf):
            j = json.load(open(cf))
            b = (j.get("summary") or {}).get("B") or {}
            print("    CFP B", {k: b.get(k) for k in ("ES", "PS")}, "NS_test", ((b.get("subsets") or {}).get("NS_test") or {}).get("value"))
