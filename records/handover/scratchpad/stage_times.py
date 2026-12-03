import json, glob, sys
# per-session stage times (same split as records/handover/scripts/cost_stages.py)
# usage: python3 - <run dir> [substring ...]   (run from the runs folder)
run = sys.argv[1]; subs = sys.argv[2:]
for f in sorted(glob.glob(run + "/sessions/*/result.json")):
    if subs and not any(s in f for s in subs):
        continue
    try:
        r = json.load(open(f))
    except Exception as e:
        print(f, "unreadable", e); continue
    c = r.get("cost") or {}; wall = c.get("wall_clock_s")
    tc = r.get("tool_calls") or []
    we = [t for t in tc if t.get("name") == "write_edit"]
    out = {"session": f.split("/")[-2], "status": r.get("status"), "wall_s": round(wall) if wall else wall,
           "gpu_s": c.get("gpu_seconds"), "peak_gib": c.get("max_memory_allocated_gib")}
    if we and wall:
        prep = we[0]["t"]; wsec = sum(t.get("seconds") or 0 for t in we)
        tim = {}
        for t in we:
            for k, v in ((t.get("returned_summary") or {}).get("timing_s") or {}).items():
                tim[k] = tim.get(k, 0) + v
        teacher = tim.get("teacher_and_negatives", 0); dev = sum(v for k, v in tim.items() if k.startswith("dev_k"))
        det = r.get("detail") or {}
        gate = (((det.get("v9n") or {}).get("strength_gate") or {}).get("generated") or {}).get("seconds") or 0
        last = max(t["t"] + (t.get("seconds") or 0) for t in tc)
        out.update(prep=round(prep), teacher=round(teacher), train=round(wsec - teacher - dev - gate), dev=round(dev),
                   gate=round(gate), after=round(wall - last), n_write=len(we),
                   tok_in=c.get("target_tokens_in"), tok_out=c.get("target_tokens_out"))
    print(json.dumps(out))
