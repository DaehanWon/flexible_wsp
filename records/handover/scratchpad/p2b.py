import json, glob, os
B = "/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0/runs_hosts/"
def short(x, n=500):
    s = json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "...(%d)" % len(s)
shown_keys = False
for run, tasks in (("1.1_M1v10d_devA", ["ifeval_keywords_existence"]), ("1.1_M1v10d_devB", ["ifeval_response_language_de"])):
    for p in sorted(glob.glob(B + run + "/sessions/*/result.json")):
        d = json.load(open(p))
        if d["task"] not in tasks: continue
        det = d["detail"]
        print("=" * 90)
        print(run, d["arm"], d["task"], "| test_reward %.3f" % d["test_reward"], "| ckl %.3f" % d["control_next_token_kl"], "| gpu_h", d["cost"]["gpu_hours_target"])
        print(" by_group", json.dumps(d["test_detail"]["by_group"]))
        print(" dev_final %.3f" % d["dev_reward_final"], json.dumps(d["dev_detail_final"].get("by_group")))
        tv = det["teacher_v9"]
        print(" teacher_v9 keys", list(tv.keys()))
        for k, v in tv.items():
            if k in ("normalizer_scores",): continue
            if k == "modes":
                print("  modes keys", list(v.keys()))
                for kk, vv in v.items():
                    print("    modes.%s: %s" % (kk, short(vv, 700)))
            else:
                print("  teacher_v9.%s: %s" % (k, short(v, 600)))
        print(" v10_prefer_rewrite", det.get("v10_prefer_rewrite"), "chosen", det.get("chosen"))
        e = [x for x in d["edits"] if x["edit_id"] == d["final_edit_id"]][0]
        print(" final edit", e["edit_id"], "k", e["strength_k"], "strength", e["strength"], "u_norm %.2f" % e["u_norm"], "instr:", e["instruction_sentence"][:200])
        ws = det["write_summaries"]
        for k, v in ws.items():
            print("  write_summary", k, "best_k", v.get("best_k"), "dev_rewards", v.get("dev_rewards"), "timing total", v.get("timing_s", {}).get("total"), "train", v.get("timing_s", {}).get("train"), "teacher", v.get("timing_s", {}).get("teacher_and_negatives"))
        tt = d["test_target_outputs"]
        if not shown_keys:
            print(" target item keys:", list(tt[0].keys())); shown_keys = True
        print(" n targets", len(tt), "succ", sum(1 for t in tt if t["success"]))
        for t in tt:
            if not t["success"]:
                print("  FAIL %s\n     Q: %r\n     OUT : %r\n     ORIG: %r" % (t["item_id"], t["question"], t["output"], t["original_output"]))
                extra = {k: v for k, v in t.items() if k not in ("item_id", "question", "output", "original_output", "success")}
                print("     extra:", short(extra, 300))
        # also show contrast examples (teacher answers)
        print(" contrast_examples (first 4):")
        for c in det["contrast_examples"][:4]:
            print("    ", short(c, 500))
        # controls lost
        for t in d["example_outputs"]:
            if t["group"] != "targets" and t["group"] != "general_controls":
                print("  EX[%s] succ=%s Q: %r\n     OUT : %r\n     ORIG: %r" % (t["group"], t["success"], t["question"][:150], t["output"][:200], t["original_output"][:200]))
