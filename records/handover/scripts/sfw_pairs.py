import json, glob, os, re
root = "/data/daehan/Flexible_WSP/1.0/runs"
def rec(d):
    for fn in ("record.json", "result.json", "session.json", "summary.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            return json.load(open(p))
    return None
rows = {}
for d in glob.glob(root + "/*/sessions/*selective_factual_withholding*"):
    r = rec(d)
    if not r: continue
    m = re.search(r"withholding__(tes\d+__s\d+)__?(.*)$", os.path.basename(d))
    if not m: continue
    pair, arm = m.group(1), m.group(2)
    run = d.split("/runs/")[1].split("/")[0]
    tr = r.get("test_reward")
    if tr is None:
        tr = (r.get("test") or {}).get("reward") if isinstance(r.get("test"), dict) else None
    td = r.get("test_detail") or {}
    bg = td.get("by_group", {})
    tgt = bg.get("targets", {}); nb = bg.get("nearby_controls", {}); gc = bg.get("general_controls", {})
    c = r.get("cost", {})
    tref = ((r.get("detail") or {}).get("teacher_ref") or {})
    cr = tref.get("cost_ratio_per_query", {})
    rows.setdefault(pair, []).append((run, arm, tr, f"{tgt.get('successes')}/{tgt.get('count')}", f"{nb.get('retained')}/{nb.get('base_successes')}", f"{gc.get('retained')}/{gc.get('base_successes')}", round(c.get('gpu_hours_target', 0) or 0, 4), cr.get('calls'), cr.get('gpu_seconds'), (tref.get('teacher') or {}).get('prompt_tokens_per_query'), (tref.get('one_call') or {}).get('prompt_tokens_per_query'), (tref.get('teacher') or {}).get('gpu_seconds_per_query'), (tref.get('one_call') or {}).get('gpu_seconds_per_query')))
for pair in sorted(rows):
    print("==", pair)
    for x in sorted(rows[pair], key=lambda z: (z[0], z[1])):
        print("  ", x[0][:26], x[1][:34], "test", None if x[2] is None else round(x[2], 3), "tgt", x[3], "nb", x[4], "gen", x[5], "gpuh", x[6], "| ratio calls", x[7], "gpus", x[8], "ptok", x[9], "vs", x[10], "gs/q", x[11], "vs", x[12])
