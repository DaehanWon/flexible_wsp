"""print, for every M3 smoke run folder given, each tool result: the editor's rule sentence and what write_rule returned.
usage (on cs103, in the project folder): python3 m3_calls.py 1.0/runs/1.1_M3smoke2_* ..."""
import json, sys, os
for r in sys.argv[1:]:
    p = os.path.join(r, "transcript.jsonl")
    if not os.path.exists(p):
        print(r, "(no transcript yet)")
        continue
    done = os.path.exists(os.path.join(r, "result.json"))
    print("==", os.path.basename(r), "DONE" if done else "running")
    n = 0
    for line in open(p):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("type") != "tool_result":
            continue
        n += 1
        try:
            j = json.loads(d.get("content") or "{}")
        except Exception:
            j = {"raw": str(d.get("content"))[:200]}
        ins = (d.get("args") or {}).get("instruction")
        if d.get("name") == "write_rule":
            ex = (j.get("answers_before_after") or [{}])[0]
            print(f"  [{n}] write_rule | INS: {str(ins)[:300]}")
            print(f"       dev {j.get('new_edit_best_dev_reward')} kept {j.get('kept_new_edit')} changed {j.get('rule_changed_answer_on')}/{j.get('practice_questions')} on {j.get('trained_on')} err {j.get('write_errors') or j.get('error') or j.get('raw')}")
            print(f"       teacher: {str(ex.get('with_rule'))[:120]!r}")
        else:
            print(f"  [{n}] {d.get('name')} | {str(d.get('content'))[:160]}")
    if done:
        res = json.load(open(os.path.join(r, "result.json")))
        print("  RESULT test", res.get("test_reward"), "format_errors", res.get("format_errors"), "end", res.get("end_reason"),
              "wall", (res.get("budget_used") or {}).get("wall_clock_s"))
