import json, glob, os, re
root = "/data/daehan/Flexible_WSP/1.0/runs"
def rec(d):
    for fn in ("record.json", "result.json", "session.json", "summary.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            return json.load(open(p))
    return None
for task in ("selective_factual_withholding", "structured_response_default", "resistance_to_false_suggestions"):
    rows = {}
    for d in glob.glob(root + f"/1.1_RANGE_*/sessions/*{task}*") + glob.glob(root + f"/1.1_MRANGE_*/sessions/*{task}*"):
        r = rec(d)
        if not r or r.get("status") != "ok": continue
        m = re.search(task + r"__(tes\d+__s\d+)__?(.*)$", os.path.basename(d))
        if not m: continue
        pair, arm = m.group(1), m.group(2)
        tr = r.get("test_reward")
        tref = ((r.get("detail") or {}).get("teacher_ref") or {})
        cr = tref.get("cost_ratio_per_query", {})
        rows.setdefault(arm, {})[pair] = (tr, cr.get("calls"), cr.get("gpu_seconds"), (r.get("cost") or {}).get("gpu_hours_target"))
    print("=====", task)
    pairs = sorted(set().union(*[set(v) for v in rows.values()])) if rows else []
    print("pairs:", pairs)
    for arm in sorted(rows):
        v = rows[arm]
        vals = [v[p][0] for p in pairs if p in v and v[p][0] is not None]
        cs = [v[p][1] for p in pairs if p in v and v[p][1]]
        gs = [v[p][2] for p in pairs if p in v and v[p][2]]
        print(f"  {arm[:40]:40s} n {len(vals)} mean {sum(vals)/max(1,len(vals)):.3f} | " + " ".join(f"{v[p][0]:.2f}" if p in v and v[p][0] is not None else " -- " for p in pairs) + (f" | calls {sum(cs)/len(cs):.2f} gpu-s ratio {sum(gs)/len(gs):.2f}" if cs else ""))
