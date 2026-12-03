import json, glob, statistics as st, sys
def stages(run_pat):
    rows = []
    for f in glob.glob(run_pat + "/sessions/*/result.json"):
        try: r = json.load(open(f))
        except Exception: continue
        if r.get("status") != "ok": continue
        c = r.get("cost") or {}; wall = c.get("wall_clock_s")
        tc = r.get("tool_calls") or []
        we = [t for t in tc if t.get("name") == "write_edit"]
        if not we or not wall: continue
        prep = we[0]["t"]
        wsec = sum(t.get("seconds") or 0 for t in we)
        tim = {}
        for t in we:
            for k, v in ((t.get("returned_summary") or {}).get("timing_s") or {}).items(): tim[k] = tim.get(k, 0) + v
        teacher = tim.get("teacher_and_negatives", 0); dev = sum(v for k, v in tim.items() if k.startswith("dev_k"))
        det = r.get("detail") or {}
        gate = (((det.get("v9n") or {}).get("strength_gate") or {}).get("generated") or {}).get("seconds") or 0
        train = wsec - teacher - dev - gate
        last = max(t["t"] + (t.get("seconds") or 0) for t in tc)
        rows.append(dict(wall=wall, prep=prep, teacher=teacher, train=train, dev=dev, gate=gate, after=wall - last,
                         n_we=len(we), tok_in=c.get("target_tokens_in") or 0, tok_out=c.get("target_tokens_out") or 0,
                         tok_we=sum(t.get("target_tokens") or 0 for t in we)))
    return rows
for name, pat in (("4-12 layers", "1.1_V9NL412_cf*"), ("34 layers v9n", "1.1_V9NDE_cf*"), ("34 layers v9n fresh", "1.1_V9Fn_cf*")):
    R = stages(pat)
    if not R: print(name, "none"); continue
    m = {k: st.mean(x[k] for x in R) for k in R[0]}
    w = m["wall"]
    print(f"{name}: n {len(R)} wall {w:.0f}s | prep {m['prep']:.0f}s ({m['prep']/w:.0%}) | teacher {m['teacher']:.0f}s ({m['teacher']/w:.0%}) | "
          f"train {m['train']:.0f}s ({m['train']/w:.0%}) | dev sweep {m['dev']:.0f}s | gate {m['gate']:.0f}s | after edits {m['after']:.0f}s ({m['after']/w:.0%}) | "
          f"write_edit calls {m['n_we']:.2f} | tokens in {m['tok_in']:.0f} out {m['tok_out']:.0f}, charged in write_edit {m['tok_we']:.0f} ({m['tok_we']/(m['tok_in']+m['tok_out']):.0%})")
