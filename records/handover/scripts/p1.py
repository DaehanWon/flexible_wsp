import json, glob, os, sys
R = "/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0/runs/1.1_MEMIT_smoke"
def short(x, n=400):
    s = json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "...(%d)" % len(s)
first = True
for p in sorted(glob.glob(R + "/sessions/*/result.json")):
    d = json.load(open(p))
    print("=" * 100)
    print(os.path.basename(os.path.dirname(p)))
    if first:
        print("TOP KEYS:", list(d.keys()))
        print("DETAIL KEYS:", list(d.get("detail", {}).keys()))
        first = False
    print("arm", d.get("arm"), "test_reward", d.get("test_reward"), "cost", short(d.get("cost")), "ckl", d.get("control_next_token_kl"), "dev", d.get("dev_rewards_seen"))
    td = d.get("test_detail", {})
    print("test_detail keys:", list(td.keys()))
    print("by_group:", json.dumps(td.get("by_group"), ensure_ascii=False))
    det = d.get("detail", {})
    for k in ("baseline", "deviations", "cost_parts"):
        print("--", k, ":", json.dumps(det.get(k), ensure_ascii=False, indent=1)[:6000])
    for k, v in det.items():
        if k not in ("baseline", "deviations", "cost_parts"):
            print("-- detail.", k, ":", short(v, 600))
    print("-- test_target_outputs:")
    for t in d.get("test_target_outputs", []):
        print("   ", json.dumps(t, ensure_ascii=False)[:900])
    print("-- example_outputs:")
    for t in d.get("example_outputs", [])[:12]:
        print("   ", json.dumps(t, ensure_ascii=False)[:700])
    print("-- edits:", short(d.get("edits"), 1500))
    for k, v in d.items():
        if k not in ("detail", "test_target_outputs", "example_outputs", "edits", "test_detail", "arm", "test_reward", "cost"):
            print("  top.", k, ":", short(v, 300))
