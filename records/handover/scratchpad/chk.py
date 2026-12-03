import json, os, glob, collections
os.chdir("/data/daehan/Flexible_WSP")
p = json.load(open("1.1/prereg/mscale_behav.json"))
for x in p["sessions"]:
    e = x["entry"]; rid, sid = e.split("/")
    d = f"1.0/runs/{rid}/sessions/{sid}"
    r = json.load(open(d + "/result.json")) if os.path.exists(d + "/result.json") else None
    if r is None:
        print("MISSING", e); continue
    layers = set()
    for ed in r.get("edits") or []:
        for k in ("layers", "layer"):
            v = ed.get(k)
            if isinstance(v, list): layers |= set(v)
            elif v is not None: layers.add(v)
    print(sid[:60], r.get("status"), r.get("arm"), "dev", r.get("dev_reward_final"), "test", r.get("test_reward"), "npz", os.path.exists(d + "/edits.npz"), "nlayers", len(layers), "rec_test==pool", r.get("test_reward") == x["recorded_test_reward"])
mp = json.load(open("1.0/prereg/mergescale_pool.json"))
print("mergescale_pool nonfact:", collections.Counter(s.get("task") for s in mp["sessions"] if not str(s.get("task")).startswith("counterfact_")))
for rid in ("1.1_MSCALE_N32a", "1.1_MSCALE_N64a"):
    f = f"1.0/runs/{rid}/result.json"
    if os.path.exists(f):
        j = json.load(open(f)); print(rid, "mem", j.get("max_memory_allocated_gib"), "phases", j.get("memory_by_phase_gib"), "gpu_h", j.get("gpu_hours"), "errors", j.get("errors"))
