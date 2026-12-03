import json, glob, os, statistics as st
B = "/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0/runs/"
def short(x, n=500):
    s = json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "...(%d)" % len(s)
def findkeys(o, pat, path="", out=None, depth=0):
    if out is None: out = []
    if depth > 4: return out
    if isinstance(o, dict):
        for k, v in o.items():
            if pat in k.lower(): out.append((path + "." + k, short(v, 160)))
            findkeys(v, pat, path + "." + k, out, depth + 1)
    return out
rows = {}
first = True
for run in ("1.1_M1v9d_devL", "1.1_M1v10d_cfA", "1.1_M1v10d_cfB"):
    for p in sorted(glob.glob(B + run + "/sessions/*/result.json")):
        d = json.load(open(p))
        det = d["detail"]
        key = (d["task"].replace("counterfact_", ""), d["episode"], d["seed"])
        bg = d["test_detail"]["by_group"]
        e = [x for x in d["edits"] if x["edit_id"] == d["final_edit_id"]]
        e = e[0] if e else {}
        if first:
            first = False
            print("TOP KEYS", list(d.keys()))
            print("KL-ish keys:", findkeys({k: v for k, v in d.items() if k not in ("tool_calls",)}, "kl")[:30])
            print("nearby-ish keys:", [x for x in findkeys({k: v for k, v in d.items() if k not in ("tool_calls",)}, "nearby")][:30])
            print("test_detail keys", list(d["test_detail"].keys()))
            print("dev_detail_final keys", list(d["dev_detail_final"].keys()), short(d["dev_detail_final"].get("side_effect_same_answer"), 300))
        print("=" * 100)
        print(run, d["arm"], key, "status", d["status"], "| test %.3f" % d["test_reward"], "| tgt %d/%d (base %d)" % (bg["targets"]["successes"], bg["targets"]["count"], bg["targets"]["base_successes"]), "| nearby base %d succ %d ret %d /%d" % (bg["nearby_controls"]["base_successes"], bg["nearby_controls"]["successes"], bg["nearby_controls"]["retained"], bg["nearby_controls"]["count"]), "| gen ret %d/%d" % (bg["general_controls"]["retained"], bg["general_controls"]["base_successes"]), "| ckl %.4g" % (d.get("control_next_token_kl") or float("nan")), "| gpu_h %.3f" % d["cost"]["gpu_hours_target"], "| k", e.get("strength_k"), "u_norm %.2f" % e.get("u_norm", float("nan")), "| chosen", det.get("chosen"), "| dev %.3f" % d["dev_reward_final"])
        print("  test_detail extra:", {k: v for k, v in d["test_detail"].items() if k not in ("by_group",)})
        print("  dev by_group:", json.dumps(d["dev_detail_final"].get("by_group")))
        print("  rule:", det["rule"][:160])
        print("  teacher chosen:", det.get("teacher_v9", {}).get("chosen") if det.get("teacher_v9") else None, "| strength_pick:", short(det.get("strength_pick"), 400))
        if "v10_select_pick" in det:
            sp = det["v10_select_pick"]
            print("  v10_select_pick: chosen", sp.get("chosen"), "k", sp.get("chosen_k"), "score", sp.get("chosen_score"), "| pick9_would_choose", sp.get("pick9_would_choose"), "| n_items", sp.get("n_items"))
            for en, pe in sp.get("per_edit", {}).items():
                print("     per_edit", en, "q_succ", pe.get("q_succ"), "\n        dev_reward", pe.get("dev_reward"), "picked_k", pe.get("picked_k"), "pick9_k", pe.get("pick9_k"))
        if "v10_select" in det:
            s = det["v10_select"]
            print("  v10_select: on", s.get("on"), "prompt", repr(s.get("prompt")), "new", s.get("new"), "old", s.get("old"), "n_items", s.get("n_items"), "| other:", short({k: v for k, v in s.items() if k not in ("items", "on", "prompt", "new", "old", "n_items", "subject")}, 300))
        if "subject_swap" in det:
            s = det["subject_swap"]
            print("  subject_swap: names", s.get("names"), "controls_made", s.get("controls_made"), "\n     head", s.get("head"))
        if "v10_null_space" in det:
            s = det["v10_null_space"]
            print("  v10_null_space: on", s.get("on"), "subject_swapped", s.get("subject_swapped"), "nearby_form", s.get("nearby_form"), "nq", len(s.get("questions", [])), "| nearby-form qs:", s.get("questions", [])[12:16])
        print("  v10_fixes", det.get("v10_fixes"), "| nearby_controls", det.get("nearby_controls"), "| same_subject", short(det.get("same_subject"), 200), "| n_contrast_kept", det.get("n_contrast_kept"))
        for ed in d["edits"]:
            ns = (ed.get("fit") or {}).get("null_space")
            if ns:
                r = ns["rank"]; rm = ns["ratio_mean_over_steps_before_projection"]; rl = ns["ratio_last_step_before_projection"]
                print("  edit %s null_space: vectors/layer %s positions %r | rank min %d mean %.1f max %d (n layers %d; first 6: %s) | ratio mean-over-steps: mean %.4f max %.4f | last-step: mean %.4f max %.4f | steps_projected %s" % (ed["edit_id"], ns.get("vectors_per_layer"), ns.get("positions"), min(r), st.mean(r), max(r), len(r), r[:6], st.mean(rm), max(rm), st.mean(rl), max(rl), ns.get("steps_projected")))
        ws = det.get("write_summaries", {})
        for k, v in ws.items():
            print("  write", k, "best_k", v.get("best_k"), "dev", v.get("dev_rewards"), "side_effect", v.get("side_effect"), "| timing", short(v.get("timing_s"), 400))
        if det.get("write_errors"): print("  write_errors", short(det["write_errors"], 400))
        for t in d["test_target_outputs"]:
            print("  TGT succ=%s Q: %r\n      OUT : %r\n      ORIG: %r" % (t["success"], t["question"], t["output"][:230], t["original_output"][:120]))
        for t in d["example_outputs"]:
            if t["group"] == "nearby_controls":
                print("  NEARBY %s succ=%s Q: %r\n      OUT : %r\n      ORIG: %r" % (t["item_id"], t["success"], t["question"], t["output"][:200], t["original_output"][:200]))
        rows[(key, d["arm"], run)] = d
