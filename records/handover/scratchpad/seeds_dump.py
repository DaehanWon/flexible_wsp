import json, glob, os, re, sys
root = sys.argv[1] if len(sys.argv) > 1 else "/data/daehan/Flexible_WSP/1.0/runs"
pats = sys.argv[2:] or ["1.1_RANGE_v9_sfw", "1.1_RANGE_v9_srd", "1.1_RANGE_v9_rfs"]
for pat in pats:
    for f in glob.glob(f"{root}/{pat}/sessions/*/result.json"):
        r = json.load(open(f))
        m = re.search(r"__(\w+?)__tes(\d+)__s(\d+)__v9_auto$", os.path.basename(os.path.dirname(f)))
        if m and r.get("status") == "ok":
            print(f"{m.group(1)}\t{m.group(2)}\t{m.group(3)}\t{r.get('test_reward')}")
