---
name: research-loop-90
description: "Main's 90% is ONE loop — limits/problems → fix → notebook → launch at once → kill hopeless → repeat until GPUs are short; ops only via agents that audit each other"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-29T13:28:21.119Z
---

User, 2026-11-29 22:2x (angry, repeated): main spends its time on ops (GPU placement, ledgers, probes) and analyses only when asked. The user wants this workflow to take 90% of main's thinking:
1. State the current limits, architectural and methodological, and the concrete problems. "In ML a problem is never unclear; it can always be pinned down."
2. For each problem, work out a fix that clearly solves it.
3. Generate the notebook at once (narrow builder agent) and launch it at once.
4. Keep checking every running run. Kill hopeless ones immediately, and build and launch new ones in their place.
5. Repeat so fast that GPUs become scarce. Idle GPUs mean main is failing at this loop.

Ops (placement, queue, sync, memory) are a given. Agents do them: the launch agent plus a standing ops auditor that audit each other. Main does not focus on them.

**Why:** a whole evening went to plumbing while no performance gain appeared. The user judges main by research progress.

**How to apply:**
- Each turn, look first at results and problems, not at the ledger.
- Every report leads with limits → problems → fixes → which runs were killed or started.
- Numbers go in "기존 대비 % 나음/나쁨" (perplexity), never raw nats. See [[performance-only-criterion]], [[main-does-analysis]], [[no-execution-lead]], [[stop-when-decided]].
