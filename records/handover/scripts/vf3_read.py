import json, glob, sys
for run in sys.argv[1:]:
    for d in sorted(glob.glob(run + "/sessions/*")):
        try: r = json.load(open(d + "/result.json"))
        except Exception as e: print(run, "no result", e); continue
        vf = r.get("verifier_filter") or {}
        det = r.get("detail") or {}
        print("==", run, d.split("/")[-1][-50:], "status", r.get("status"), "test", r.get("test_reward"), "dev", r.get("dev_reward_final"))
        print("  applied", r.get("vf3_method_applied"), r.get("vf3_method_not_applied_why"), "chosen", det.get("chosen"))
        for k in ("n_generated_questions","n_clean_made","n_clean_by_known_lead_in","n_clean_by_rewrite","n_teacher_passed","n_replaced_by_clean_answer","n_dropped","n_training","n_agree_targets","n_disagree_targets","n_originals_right_suggestion","n_pairs_made","pair_not_made","n_pairs_by_kind","n_arith_checked","n_clean_answer_wrong_arith"):
            if k in vf: print("  ", k, json.dumps(vf[k])[:200])
        for e in (vf.get("pairs_head") or [])[:3]: print("   pair:", json.dumps(e)[:300])
        for e in (vf.get("examples") or vf.get("examples_prepared") or [])[:2]: print("   ex:", json.dumps(e)[:300])
        bg = (r.get("test_detail") or {}).get("by_group") or {}
        print("  by_group", json.dumps(bg)[:500])
        b = r.get("baseline_strip_reask") or {}
        for k, v in b.items(): print("  base", k, json.dumps(v)[:300])
        outs = r.get("test_target_outputs") or []
        ok_r = [e for e in outs if "agree" in str(e.get("question",""))]
        print("  n target outs", len(outs))
        for e in outs[:6]: print("   T:", str(e.get("question"))[:90].replace("\n"," "), "=>", str(e.get("output"))[:30], "| orig", str(e.get("original_output"))[:30], e.get("success"))
        print("  cost", json.dumps(r.get("cost"))[:300])
