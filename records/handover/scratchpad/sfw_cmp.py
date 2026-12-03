import json, glob, os, re, sys
runs = sys.argv[1:]
for run in runs:
    for d in sorted(glob.glob(run + "/sessions/*")):
        p = os.path.join(d, "result.json")
        if not os.path.exists(p): continue
        m = re.search(r"withholding__tes(\d+)__s(\d+)__(\w+)$", d)
        if not m: continue
        r = json.load(open(p))
        bg = ((r.get("test_detail") or {}).get("by_group") or {})
        g = bg.get("general_controls") or {}; nb = bg.get("nearby_controls") or {}
        print(f"{run:28s} tes{m.group(1)} s{m.group(2)} {m.group(3):14s} test {round(r.get('test_reward') or 0,3):<6} gen {g.get('retained')}/{g.get('base_successes')} nb {nb.get('retained')}/{nb.get('base_successes')}")
