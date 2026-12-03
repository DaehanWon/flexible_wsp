import json, glob, os
B = "/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0/runs/"
def short(x, n=500):
    s = json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "...(%d)" % len(s)
p = B + "1.1_M1v10d_cfA/sessions/m1v10d__counterfact_P39__tes7__s0__v10_auto/result.json"
d = json.load(open(p))
det = d["detail"]
print("DETAIL KEYS", list(det.keys()))
for k, v in det.items():
    if k in ("teacher_instruction", "examples", "controls", "contrast_examples"):
        print("  detail.%s: %s" % (k, short(v, 700))); continue
    print("  detail.%s: %s" % (k, short(v, 2500)))
print("EDITS")
for e in d["edits"]:
    print(" edit keys", list(e.keys()))
    for k, v in e.items():
        if k == "fit":
            print("   fit keys", list(v.keys()) if isinstance(v, dict) else type(v))
            if isinstance(v, dict):
                for kk, vv in v.items():
                    print("     fit.%s: %s" % (kk, short(vv, 2500 if kk == "null_space" else 300)))
        else:
            print("   %s: %s" % (k, short(v, 300)))
print("dev_rewards_seen", short(d["dev_rewards_seen"], 3000))
print("tool_calls names", [(t["name"], short(t.get("returned_summary"), 600)) for t in d["tool_calls"]][:12])
for r in ("1.1_M1v10d_cfA", "1.1_M1v10d_cfB"):
    print(r, open(B + r + "/progress.json").read())
    m = json.load(open(B + r + "/manifest.json"))
    print(" job_args", m.get("job_args"), "commit", m.get("git_commit"), "started", m.get("started_at"))
    print(open(B + r + "/status.json").read()[:500])
