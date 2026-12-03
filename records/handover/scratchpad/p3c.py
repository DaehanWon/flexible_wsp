import json, glob, os, statistics as st
B = "/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0/runs/"
R = {}
for run in ("1.1_M1v10d_cfA", "1.1_M1v10d_cfB"):
    for p in sorted(glob.glob(B + run + "/sessions/*/result.json")):
        d = json.load(open(p))
        R[(d["task"].replace("counterfact_", "") + ":" + str(d["episode"]), d["arm"])] = d
pairs = sorted(set(k[0] for k in R))
tot = {"v9_auto": [0, 0, 0], "v10_auto": [0, 0, 0]}
print("pair | arm | test | tgt | nearby ret/base | gen | ckl | gpu_h | k | u_norm | pick9 | qon | q_succ(k=-1..3) | dev(k=-1..3) | rank min/mean | ratio_mean")
for pr in pairs:
    both = (pr, "v9_auto") in R and (pr, "v10_auto") in R
    for arm in ("v9_auto", "v10_auto"):
        d = R.get((pr, arm))
        if not d: print(pr, arm, "MISSING"); continue
        det = d["detail"]; bg = d["test_detail"]["by_group"]; nb = bg["nearby_controls"]
        e = [x for x in d["edits"] if x["edit_id"] == d["final_edit_id"]][0]
        sp = det.get("v10_select_pick") or {}
        pe = (sp.get("per_edit") or {}).get(sp.get("chosen"), {})
        qs = pe.get("q_succ", {}); dv = pe.get("dev_reward", {})
        ns = (e.get("fit") or {}).get("null_space")
        if both:
            tot[arm][0] += bg["targets"]["successes"]; tot[arm][1] += nb["retained"]; tot[arm][2] += nb["base_successes"]
        print("%s | %s | %.3f | %d/%d | %d/%d | %d/%d | %.2e | %.3f | k=%s | %.2f | %s | %s | %s | %s | %s | %s | chosen=%s edits=%d" % (
            pr, arm[:3], d["test_reward"], bg["targets"]["successes"], bg["targets"]["count"], nb["retained"], nb["base_successes"], bg["general_controls"]["retained"], bg["general_controls"]["base_successes"], d["control_next_token_kl"], d["cost"]["gpu_hours_target"], e["strength_k"], e["u_norm"],
            (sp.get("pick9_would_choose") or {}).get("k", "-"), (det.get("v10_select") or {}).get("on", "-"),
            [qs.get(str(k)) for k in (-1, 0, 1, 2, 3)] if qs else "-", [round(dv.get(str(k), 0), 2) for k in (-1, 0, 1, 2, 3)] if dv else det["write_summaries"][det["chosen"]]["dev_rewards"][2:7],
            ("%d/%.0f" % (min(ns["rank"]), st.mean(ns["rank"]))) if ns else "-", ("%.4f" % st.mean(ns["ratio_mean_over_steps_before_projection"])) if ns else "-", det.get("chosen"), len(d["edits"])))
    # outputs
    for arm in ("v9_auto", "v10_auto"):
        d = R.get((pr, arm))
        if not d: continue
        t = d["test_target_outputs"][0]
        print("    %s TGT succ=%s Q=%r OUT=%r" % (arm[:3], t["success"], t["question"][-60:], t["output"][:90]))
        for x in d["example_outputs"]:
            if x["group"] == "nearby_controls":
                print("    %s NEAR %s succ=%s Q=%r OUT=%r ORIG=%r" % (arm[:3], x["item_id"], x["success"], x["question"][:60], x["output"][:80], x["original_output"][:60]))
    d = R.get((pr, "v10_auto"))
    if d:
        ss = d["detail"].get("subject_swap", {})
        print("    v10 swap forms:", [h[-70:] for h in ss.get("head", [])])
        d9 = R.get((pr, "v9_auto"))
        if d9: print("    v9  swap forms:", [h[-70:] for h in d9["detail"].get("subject_swap", {}).get("head", [])])
        print("    v10 select prompt/new/old:", {k: d["detail"]["v10_select"].get(k) for k in ("prompt", "new", "old", "on", "n_items")}, "| timing:", {k: v for k, v in d["detail"]["write_summaries"][d["detail"]["chosen"]]["timing_s"].items() if not k.startswith("dev_k")})
print("POOLED over pairs with both arms:", tot)
for run in ("1.1_M1v10d_cfA", "1.1_M1v10d_cfB"):
    pg = json.load(open(B + run + "/progress.json"))
    print(run, "progress", pg.get("k"), "/", pg.get("n"), "errors", pg.get("errors"), "peak GiB", pg.get("max_memory_allocated_gib"), "stage", pg.get("stage"))
