import json, glob, os, sys
# read-only: prints status of 1.1 runs (status.json) and counts finished sessions
roots = ["1.0/runs"] + sorted(glob.glob("code/*/1.0/runs"))
seen = {}
for root in roots:
    for d in sorted(glob.glob(os.path.join(root, "1.1_*"))):
        rid = os.path.basename(d)
        sp = os.path.join(d, "status.json")
        if not os.path.exists(sp):
            continue
        try:
            st = json.load(open(sp))
        except Exception as e:
            continue
        key = (rid, os.path.realpath(d))
        if key in seen:
            continue
        seen[key] = 1
        ns = len(glob.glob(os.path.join(d, "sessions", "*")))
        nr = len(glob.glob(os.path.join(d, "sessions", "*", "result.json")))
        gp = ",".join(g[4:10] for g in (st.get("gpus") or []))
        print("%-34s %-9s k=%s/%s err=%s sess=%d res=%d start=%s upd=%s gpu=%s mem=%s stage=%s" % (
            rid, st.get("state"), st.get("k"), st.get("n"), st.get("errors"), ns, nr,
            str(st.get("started_at"))[5:16], str(st.get("updated_at"))[5:16], gp,
            st.get("max_memory_allocated_gib"), str(st.get("stage"))[-60:]))
