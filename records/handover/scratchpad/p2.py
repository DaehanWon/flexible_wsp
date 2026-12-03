import json, glob, os
B = "/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0/runs_hosts/"
def short(x, n=500):
    s = json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "...(%d)" % len(s)
first = True
for run in ("1.1_M1v10d_devA", "1.1_M1v10d_devB"):
    for p in sorted(glob.glob(B + run + "/sessions/*/result.json")):
        d = json.load(open(p))
        det = d["detail"]
        print("=" * 90)
        print(run, d["arm"], d["task"], "ep", d["episode"], "seed", d["seed"], "status", d["status"], "| test_reward", d["test_reward"], "tgt_succ", d.get("test_target_success"), "ctrl_kept", d.get("test_control_kept"), "| ckl", d["control_next_token_kl"], "| gpu_h", d["cost"]["gpu_hours_target"])
        print(" by_group", json.dumps(d["test_detail"]["by_group"]))
        print(" test_detail", {k: v for k, v in d["test_detail"].items() if k != "by_group"})
        print(" dev_final", d["dev_reward_final"], json.dumps(d["dev_detail_final"].get("by_group")))
        print(" dev_rewards_seen", d["dev_rewards_seen"])
        if first:
            print(" DETAIL KEYS", list(det.keys()))
        for k, v in det.items():
            if k in ("rule",): print("  rule:", short(v, 400)); continue
            print("  detail.%s: %s" % (k, short(v, 1200 if k.startswith("teacher") else 500)))
        print(" edits n", len(d["edits"]))
        for e in d["edits"]:
            print("   edit", {k: (v if not isinstance(v, (dict, list)) else short(v, 300)) for k, v in e.items()})
        print(" final_edit_id", d["final_edit_id"])
        first = False
