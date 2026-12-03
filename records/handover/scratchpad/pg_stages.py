import json, glob
# per-session stage times of the penguin smoke run (same split as records/handover/scripts/cost_stages.py)
for f in sorted(glob.glob("1.1_V9NL412_pgsmoke/sessions/*/result.json")):
    try:
        r = json.load(open(f))
    except Exception as e:
        print(f, "unreadable", e); continue
    c = r.get("cost") or {}; wall = c.get("wall_clock_s")
    tc = r.get("tool_calls") or []
    we = [t for t in tc if t.get("name") == "write_edit"]
    out = {"session": f.split("/")[2], "status": r.get("status"), "wall_s": wall}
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
    for k in ("test_score", "score", "test"):
        if k in r: out[k] = r[k]
    print(json.dumps(out))
