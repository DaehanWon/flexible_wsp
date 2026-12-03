"""v4 smoke check (p.md §4.4): every session record of a run folder has the §12 keys, a final status, the v4 fields
(generation, controls, chosen, write_errors), no held-out item among the examples or controls (the tool refuses those,
so a refusal would show in write_errors), and the run's peak memory. usage: check_smoke.py <run folder under runs_hosts>"""
import json, sys, glob, os

KEYS = ["run_id", "experiment", "task", "episode", "seed", "budget_used", "tool_calls", "edits", "dev_rewards_seen",
        "final_edit_id", "test_reward", "test_target_success", "test_control_kept", "control_next_token_kl",
        "example_outputs", "cost", "started_at", "finished_at", "status"]
d = sys.argv[1]
pj = os.path.join(d, "progress.json")
if os.path.exists(pj):
    p = json.load(open(pj))
    print("progress:", {k: p.get(k) for k in ("stage", "k", "n", "errors", "max_memory_allocated_gib", "last_progress_at")})
files = sorted(glob.glob(os.path.join(d, "sessions", "*", "result.json")))
print(len(files), "session records")
for f in files:
    r = json.load(open(f))
    x = r.get("detail") or {}
    missing = [k for k in KEYS if k not in r]
    g = ((r.get("test_detail") or {}).get("by_group") or {})
    print("=" * 90)
    print(r.get("session_id"), "| status", r.get("status"), "| error", str(r.get("error"))[:200])
    print("  missing §12 keys:", missing or "none")
    print("  test", r.get("test_reward"), "| dev", r.get("dev_reward_final"), "| groups",
          {k: (v.get("successes"), v.get("count"), v.get("base_successes")) for k, v in g.items()})
    print("  generated lines pos/neg:", (x.get("generation") or {}).get("n_lines_pos"), (x.get("generation") or {}).get("n_lines_neg"),
          "| prefilter pos", x.get("prefilter"), "| prefilter controls", x.get("prefilter_controls"))
    print("  contrast kept", x.get("n_contrast_kept"), "/", x.get("n_after_prefilter"), "| examples", len(x.get("examples") or []),
          "| controls", len(x.get("controls") or []), "| chosen", x.get("chosen"), "| write_errors", x.get("write_errors"))
    print("  sample examples:", json.dumps((x.get("examples") or [])[:3], ensure_ascii=False)[:400])
    print("  sample controls:", json.dumps((x.get("controls") or [])[:4], ensure_ascii=False)[:400])
    for n, s in (x.get("write_summaries") or {}).items():
        print("  write", n, "best_dev", s.get("best_dev_reward"), "best_k", s.get("best_k"), "dev_by_k", s.get("dev_rewards"))
    print("  cost", r.get("cost"))
