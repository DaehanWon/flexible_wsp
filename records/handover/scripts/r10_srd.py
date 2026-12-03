import json, glob, os, sys
# read-only: structured-response sessions: rule text, how the in-prompt teacher scored with the code fence removed, which teacher was used
def T(s, n=700):
    return str(s).replace("\n", "\\n")[:n]
for p in sorted(glob.glob("1.0/runs/1.1_RANGE_v9_srd/sessions/*/result.json")):
    r = json.load(open(p))
    d = r.get("detail") or {}
    tv = d.get("teacher_v9") or {}
    ns = tv.get("normalizer_scores") or {}
    ti = d.get("teacher_instruction") or {}
    print("##", r.get("episode_id"), "seed", r.get("seed"), "test", r.get("test_reward"), "k", [e.get("strength_k") for e in r.get("edits") or []])
    print("   rule:", T(d.get("rule"), 900))
    print("   in-prompt teacher dev success per candidate:", ti.get("dev_instructed_success"))
    print("   with the code fence removed:", ns.get("fence"), "| chosen teacher:", tv.get("chosen"), "| after:", T(json.dumps(tv.get("after")), 200))
    print("   modes:", T(json.dumps(tv.get("modes"), ensure_ascii=False), 900))
    g = (r.get("test_detail") or {}).get("by_group") or {}
    print("   test groups:", T(json.dumps(g), 500))
    for t in (r.get("example_outputs") or []):
        if t.get("group") in ("nearby_controls", "override_controls"):
            print("     [%s] %s | edited: %s | orig: %s | ok=%s" % (t.get("group"), T(t.get("question"), 110), T(t.get("output"), 80), T(t.get("original_output"), 60), t.get("success")))
