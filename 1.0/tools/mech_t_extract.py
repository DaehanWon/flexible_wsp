#!/usr/bin/env python3
"""Run on cs103 in 1.0/runs (read only): one compact line per finished 1.1_MECHT_<k> session for the dashboard."""
import glob
import json

out = []
for f in sorted(glob.glob("1.1_MECHT_[1-9]/sessions/*/result.json")):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    s = d.get("session") or {}
    sel = d.get("selectivity") or {}
    sg = sel.get("S_gen_sum", sel.get("S_gen_summed", sel.get("S_gen")))
    if isinstance(sg, dict):
        sg = sg.get("summed")
    iv = d.get("instruction_vector") or {}
    cos = None
    for v in (iv.get("variants") or {}).values():
        if isinstance(v, dict):
            cl_ = [x for x in (v.get("cos_per_layer") or []) if isinstance(x, (int, float))]
            m = v.get("max", max(cl_) if cl_ else None)
            if isinstance(m, (int, float)):
                cos = m if cos is None else max(cos, m)
    cl = d.get("classification") or {}
    fl = d.get("flops") or {}
    out.append({"run": f.split("/")[0], "key": s.get("key"), "list": s.get("list"), "who": s.get("who"), "arm": s.get("arm"),
                "task": s.get("task"), "gate": (d.get("gate") or {}).get("passed"), "base": d.get("base"), "full": d.get("full"),
                "G": d.get("G"), "R": d.get("R"), "cls": cl.get("class_ko") or cl.get("class"), "matched": cl.get("matched"),
                "sgen": sg if isinstance(sg, (int, float)) else None, "cos": cos,
                "flops": fl.get("total") or fl.get("total_flops")})
print(json.dumps(out, ensure_ascii=False))
