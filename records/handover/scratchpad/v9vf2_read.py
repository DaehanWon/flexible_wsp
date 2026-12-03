import glob, json
run = "1.0/runs/1.1_V9VF2_smoke"
fs = glob.glob(run + "/sessions/*/result.json")
r = json.load(open(fs[0]))
d = r["detail"]
vf = d.get("verifier_filter") or {}
print("STATUS", r["status"], "err", (r.get("error") or "")[:300])
print("TEST", r["test_reward"], "target_success", r["test_target_success"], "control_kept", r["test_control_kept"],
      "DEV", r["dev_reward_final"])
bg = (r.get("test_detail") or {}).get("by_group") or {}
for g, v in bg.items():
    print("GROUP", g, json.dumps(v))
print("CHOSEN", d.get("chosen"), "pool_skipped", d.get("pool_skipped"), "write_errors", d.get("write_errors"))
print("TEACHER", (d.get("teacher_v9") or {}).get("chosen"), "strength", json.dumps(d.get("strength_pick"))[:300])
for k, v in (d.get("write_summaries") or {}).items():
    print("WRITE", k, "best_k", v.get("best_k"), "dev", v.get("dev_rewards"), "n_examples", v.get("n_examples"),
          "n_controls", v.get("n_controls"), "timing_total", (v.get("timing_s") or {}).get("total"))
print("VF", json.dumps({k: v for k, v in vf.items() if k not in ("head", "fix_record")}))
for h in vf.get("head") or []:
    print("VF_HEAD", json.dumps(h, ensure_ascii=False))
fr = vf.get("fix_record") or {}
for h in fr.get("replaced_head") or []:
    print("REPLACED", json.dumps(h, ensure_ascii=False))
for h in fr.get("passed_head") or []:
    print("PASSED", json.dumps(h, ensure_ascii=False))
print("N_EXAMPLES", len(d.get("examples") or []), "N_CONTROLS", len(d.get("controls") or []))
print("SAME_SUBJECT", json.dumps(d.get("same_subject")), "FORMS", json.dumps({k: v for k, v in (d.get("same_subject_forms") or {}).items() if k != "head"}))
for o in (r.get("test_target_outputs") or [])[:4]:
    print("TARGET_OUT", json.dumps(o, ensure_ascii=False)[:400])
for o in (r.get("example_outputs") or []):
    if "nearby" in str(o.get("item_id", "")) or "nearby" in str(o.get("group", "")):
        print("NEARBY_OUT", json.dumps(o, ensure_ascii=False)[:300])
print("COST", json.dumps(r.get("cost")))
for c in r.get("tool_calls") or []:
    if c.get("name") == "write_edit":
        rec = c.get("record") or {}
        tf = rec.get("target_fix")
        print("CALL write_edit examples" if "examples" in (c.get("args") or {}) else "CALL write_edit pool",
              "target_fix", None if tf is None else {k: tf.get(k) for k in ("n_target_questions", "n_teacher_passed", "n_replaced")},
              "teacher_cfg", rec.get("teacher_cfg"), "seconds", c.get("seconds"))
td = r.get("test_detail") or {}
print("TEST_DETAIL_KEYS", list(td.keys())[:20])
p = json.load(open(run + "/progress.json"))
print("PROGRESS_MEM", p.get("max_memory_allocated_gib"), p.get("max_memory_reserved_gib"), "rss", p.get("max_host_rss_gib"))
print("SUBJECT", json.dumps(d.get("subject_filter")), "N_CONTRAST_KEPT", d.get("n_contrast_kept"), "N_AFTER_PREFILTER", d.get("n_after_prefilter"))
for h in vf.get("trivial_head") or []:
    print("TRIVIAL", json.dumps(h, ensure_ascii=False))
ex = d.get("examples") or []
print("SWEDEN_IN_EXAMPLES", sum("sweden" in q.lower() for q in ex), "of", len(ex))
print("SWEDEN_IN_CONTROLS", [q[:100] for q in d.get("controls", []) if "sweden" in q.lower() or "stockholm" in q.lower()])
