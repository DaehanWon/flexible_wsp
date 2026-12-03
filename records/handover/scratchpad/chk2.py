import json, os, collections
import numpy as np
os.chdir("/data/daehan/Flexible_WSP")
p = json.load(open("1.1/prereg/mscale_behav.json"))
rows = []
for x in p["sessions"]:
    rid, sid = x["entry"].split("/")
    z = np.load(f"1.0/runs/{rid}/sessions/{sid}/edits.npz")
    ks = [k for k in z.files if "layer" in k]
    ls = set()
    for k in ks: ls |= set(np.asarray(z[k]).ravel().tolist())
    rows.append((x["task"], int(x["episode"]), sid))
    print(sid[:50], "layer keys", ks[:3], "n distinct layers", len(ls))
rows.sort()
for seed in (0, 1, 2):
    pn = np.random.default_rng(seed).permutation(len(rows)).tolist()
    print("seed", seed, "first8:", [f"{rows[i][0][:12]}{rows[i][1]}" for i in pn[:8]])
mp = json.load(open("code/mergescale_04533e6/1.0/prereg/mergescale_pool.json"))
print("mergescale_pool nonfact:", collections.Counter(s.get("task") for s in mp["sessions"] if not str(s.get("task")).startswith("counterfact_")))
for rid in ("1.1_MSCALE_N32a", "1.1_MSCALE_N64a"):
    for f in (f"1.0/runs/{rid}/result.json", f"code/mergescale_04533e6/1.0/runs/{rid}/result.json"):
        if os.path.exists(f):
            j = json.load(open(f)); print(rid, f[:30], "mem", j.get("max_memory_allocated_gib"), "gpu_h", j.get("gpu_hours"), "errors", j.get("errors"))
