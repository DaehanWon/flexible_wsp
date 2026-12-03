cd /data/daehan/Flexible_WSP
echo "== tree 1.0 listing"
ls -la code/loramerge_79aafa3/1.0/ code/lora_3c2af4b/1.0/ 2>&1 | head -40
echo "== file hashes per tree"
for t in loramerge_79aafa3 lora_3c2af4b mergescale_04533e6 regmean_b0f7462; do
  echo "-- $t"
  (cd code/$t/1.0 && sha256sum tools/tasks.py tools/write_tool.py tools/wsp_core.py tools/stack_check.py tools/regmean_check.py tools/run_1_1_auto.py tools/baseline_lora.py tools/run.py configs/tool.yaml prereg/question_pool.json 2>&1 | awk '{print substr($1,1,16), $2}')
done
echo "== records"
python - <<'PY'
import json, os, glob
R = "1.0/runs"
def rj(p):
    try:
        return json.load(open(p))
    except Exception as e:
        return None
t = rj(R + "/1.1_REGMEAN_test16/regmean_test.json")
man = rj(R + "/1.1_REGMEAN_test16/manifest.json") or {}
print("OURS manifest", {k: (str(v)[:300]) for k, v in man.items() if k in ("git_commit", "code_dir", "tree_sha256", "job", "job_args", "code", "tree", "run_id", "smoke", "kind", "experiment")})
print("OURS manifest keys", sorted(man.keys()))
print("OURS args", t.get("args"))
print("OURS partial", t.get("partial"), "n_rules", t.get("n_rules"), "errors", t.get("errors"), "script", str(t.get("script_sha256"))[:16])
print("OURS warnings", t.get("warnings"))
for s in t["sessions"]:
    print("OURS_S", s["session_id"], s["task"], s["episode"], s["seed"], s["episode_id"], s.get("split"), s.get("kind"), "dev", s.get("dev_reward_final"), "test", s.get("test_reward"), str(s.get("git_commit"))[:8], s.get("run_id"))
sel = t.get("selection") or {}
print("OURS selection", sel.get("ta"), sel.get("ties"))
print("OURS ta_table", json.dumps(sel.get("ta_table")))
print("OURS ties_table", json.dumps(sel.get("ties_table")))
for v, sm in (t.get("test_summary_by_variant") or {}).items():
    print("OURS_TEST", v, sm.get("retention_test_mean"), {k: x.get("retention_test_mean") for k, x in sm.get("retention_by_kind", {}).items()}, "test_mean", sm.get("test_mean"), "solo_mean", sm.get("solo_test_mean"), "general", sm.get("general_kept_mean"), "solo_general", sm.get("solo_general_kept_mean"), "KL", sm.get("control_next_token_kl_mean"), "n_solo_pos", sm.get("n_rules_solo_test_positive"))
for v, sm in (t.get("dev_summary_by_variant") or {}).items():
    print("OURS_DEV", v, sm.get("retention_dev_mean"), "general", sm.get("general_kept_mean"), "dev_mean", sm.get("dev_mean"), "solo_mean", sm.get("solo_dev_mean"))
print("OURS reading", json.dumps(t.get("reading"), ensure_ascii=False)[:2500])
print("OURS mem", t.get("max_memory_allocated_gib"), t.get("memory_by_phase_gib"), t.get("timing_s"))
print("OURS repro", json.dumps(t.get("reproduction"))[:600])
for run in ("1.1_LORA_lr2e4", "1.1_RANGE_lora_sfw1", "1.1_RANGE_lora_sfw2"):
    man = rj(R + "/" + run + "/manifest.json") or {}
    st = rj(R + "/" + run + "/status.json") or {}
    print("LRUN", run, str(man.get("git_commit"))[:10], str(man.get("job_args"))[:400], st.get("gpu_type"), st.get("state"), "mem", st.get("max_memory_allocated_gib"))
    for p in sorted(glob.glob(R + "/" + run + "/sessions/*")):
        r = rj(p + "/result.json")
        if not isinstance(r, dict):
            print("  no result", p)
            continue
        lo = ((r.get("detail") or {}).get("lora") or {})
        hp = lo.get("hp") or {}
        ch = lo.get("chosen") or {}
        ed = (r.get("edits") or [{}])[0]
        npz = p + "/edits.npz"
        print("LS", os.path.basename(p), r.get("arm"), r.get("status"), r.get("task"), r.get("episode"), r.get("seed"), r.get("episode_id"), r.get("split"), "dev", r.get("dev_reward_final"), "test", r.get("test_reward"), "lr", hp.get("lr"), "acc", hp.get("accum"), "step", ch.get("step"), "dnorm", ch.get("delta_norm"), "k", ed.get("chosen_checkpoint_index"), "npz", os.path.getsize(npz) if os.path.exists(npz) else None, r.get("rule_source"), "steps_dev", [(c.get("step"), c.get("dev_reward")) for c in (lo.get("checkpoints") or [])])
PY
