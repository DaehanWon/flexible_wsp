---
name: fix-dont-abandon
description: When an experiment hits an issue (OOM, design flaw, crash), fix it and rerun; never just stop/abandon it
metadata:
  type: feedback
---
When an experiment has a problem, such as OOM, a design flaw or a crash, fix the cause and run it again. Do not stop it and drop it. Show it on the dashboard as "고치는 중" (status building or verifying) until the fixed version runs.

**Why:** On 2026-11-28 I stopped 0.4_C, which had an OOM and an untied k/v design flaw, and moved on instead of fixing it. The user said: "이슈가 생기면 픽스를 해야 될 거 아니야… 그냥 버려 이러면 어쩌자는 거야?" and "오류가 생겼으면 고쳐야 될 거 아니야… 당장 고쳐".

**How to apply:**
- After any failure: diagnose, fix, re-verify, rerun.
- Archive stale logs so the dashboard does not show dead errors.
- Related: [[workflow-strict]], [[oom-zero-tolerance]].
