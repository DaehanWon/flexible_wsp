import json, glob, os, re
rows = {}
for run in sorted(glob.glob("/data/daehan/Flexible_WSP/1.0/runs/1.1_V9F*_cf*")) + sorted(glob.glob("/data/daehan/Flexible_WSP/1.0/runs/1.1_V9NM4T_*")):
    for d in sorted(glob.glob(run + "/sessions/*")):
        p = os.path.join(d, "result.json")
        if not os.path.exists(p): continue
        r = json.load(open(p))
        m = re.search(r"__(counterfact_P\d+__tes\d+__s\d+)__(\w+)$", os.path.basename(d))
        if not m: continue
        bg = ((r.get("test_detail") or {}).get("by_group") or {})
        t = bg.get("targets") or {}; nb = bg.get("nearby_controls") or {}
        rows.setdefault(m.group(1), {})[m.group(2)] = (round(r.get("test_reward") or 0, 3), f"{t.get('successes')}/{t.get('count')}", f"{nb.get('retained')}/{nb.get('base_successes')}", os.path.basename(run))
for k in sorted(rows):
    print(k, " | ".join(f"{a}: test {v[0]} tgt {v[1]} nb {v[2]}" for a, v in sorted(rows[k].items())))
