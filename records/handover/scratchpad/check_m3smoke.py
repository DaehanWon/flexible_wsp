"""M3 smoke check (p.md §4.4, main reads before the M3 main run): for each run folder given (1.0/runs/1.1_M3smoke_*),
the record's status and §12 keys, the editor's tool calls in order (name, rule sentence, what the tool returned), format
errors, the test reward and groups, a few target outputs beside the original, and the peak memory."""
import json, sys, os

KEYS = ["run_id", "experiment", "editor", "task", "episode", "seed", "budget_used", "tool_calls", "format_errors", "edits",
        "dev_rewards_seen", "final_edit_id", "test_reward", "test_target_success", "test_control_kept",
        "control_next_token_kl", "example_outputs", "cost", "started_at", "finished_at", "status"]
for d in sys.argv[1:]:
    rp = os.path.join(d, "result.json")
    if not os.path.exists(rp):
        print("no result yet:", d)
        continue
    r = json.load(open(rp))
    pg = json.load(open(os.path.join(d, "progress.json"))) if os.path.exists(os.path.join(d, "progress.json")) else {}
    g = ((r.get("test_detail") or {}).get("by_group") or {})
    print("=" * 100)
    print(r.get("run_id"), "| status", r.get("status"), "| error", str(r.get("error"))[:200], "| peak", pg.get("max_memory_reserved_gib"))
    print("  missing §12 keys:", [k for k in KEYS if k not in r] or "none", "| format_errors", r.get("format_errors"),
          r.get("format_error_categories"), "| end", r.get("end_reason"), "| budget_used", r.get("budget_used"))
    print("  test", r.get("test_reward"), "| groups", {k: (v.get("successes"), v.get("count"), v.get("base_successes")) for k, v in g.items()})
    for t in r.get("tool_calls") or []:
        a = t.get("args") or {}
        rs = t.get("returned_summary")
        print(f"  CALL {t.get('name'):12s} | {repr(a.get('instruction', ''))[:150]} | -> {json.dumps(rs, ensure_ascii=False)[:300] if not isinstance(rs, str) else rs[:200]}")
    for x in (r.get("test_target_outputs") or [])[:4]:
        print("   T", x.get("success"), "|", repr(str(x.get("question"))[-80:]), "| ORIG", repr(str(x.get("original_output"))[:50]), "| EDIT", repr(str(x.get("output"))[:80]))
