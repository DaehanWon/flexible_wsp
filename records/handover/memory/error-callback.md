---
name: error-callback
description: Square_Attention — always keep an error monitor armed; on any run error immediately diagnose, fix, re-verify, relaunch; runners retry transient failures once
metadata:
  type: feedback
---
Always keep a Monitor armed that emits an event on any new run error (status "error" in dashboard/status.json, current design only). Re-arm it on every expiry. When an error event arrives:
1. diagnose it right away;
2. fix the cause;
3. re-verify with a fresh agent;
4. relaunch, so the run resumes from last.pt;
5. log it in the research log.

New notebooks' run_all should retry a failed run once from last.pt (for transient OOM or other transient errors), after checking that memory is free.

**Why:** The user said: "오류가 뜨면 콜백으로 다시 해가지고 이거 고친 다음에 다시 올리고 해야 될 거 아니야".

**How to apply:** Arm the monitor whenever runs are going. Related: [[fix-dont-abandon]], [[oom-zero-tolerance]], [[workflow-strict]].
