#!/bin/bash
# Prints the smoke's result fields on penguin (same fields as the cs103 reference read earlier).
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
scripts/penguin.sh run 'R=code/v9_e8ef3e7/1.0/runs/1.1_PG_smoke_cf; cat $R/progress.json; grep -v "^Loading" $R/log.txt | cut -c1-300 | tail -8; python3 -c "
import json
r=json.load(open(\"$R/sessions/m1v9d__counterfact_P39__tes7__s0__v9_auto/result.json\"))
print({k:r.get(k) for k in [\"status\",\"test_reward\",\"test_target_success\",\"test_control_kept\",\"dev_reward_final\",\"started_at\",\"finished_at\",\"final_edit_id\",\"cost\",\"budget_used\"]})
print(\"picked\", (r[\"detail\"].get(\"strength_pick\") or {}).get(\"picked\"), json.dumps(r[\"detail\"].get(\"strength_pick\"))[:300])
print(\"first test target output\", json.dumps((r.get(\"test_target_outputs\") or [None])[0])[:800])
print(\"dev_rewards_seen\", [(d[\"k\"], round(d[\"dev_reward\"],4)) for d in r.get(\"dev_rewards_seen\") or []])
print(\"control_next_token_kl\", r.get(\"control_next_token_kl\"))
print(\"test_detail\", json.dumps(r.get(\"test_detail\"))[:600])
e=(r.get(\"edits\") or [{}])[0]
print(\"edit0\", {k:e.get(k) for k in [\"strength_k\",\"strength\",\"u_norm\",\"members_matched\",\"instruction_sentence\"]})
print(\"chosen\", r[\"detail\"].get(\"chosen\"), \"pool_skipped\", r[\"detail\"].get(\"pool_skipped\"))
print(\"teacher_v9\", json.dumps(r[\"detail\"].get(\"teacher_v9\"))[:400])
"' < /dev/null
