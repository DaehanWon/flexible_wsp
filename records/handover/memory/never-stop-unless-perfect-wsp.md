---
name: never-stop-unless-perfect-wsp
description: "Flexible_WSP (theo 2026-12-01 17:4x): never end a turn or pause unless EVERYTHING objectively runs perfectly (GPUs in band, runs healthy, dashboard exact, analyses current); otherwise keep working"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-01T08:41:48.791Z
---

Do not stop. Ending a turn or idling counts as stopping. The only allowed stop is when, objectively, everything runs perfectly:
- every cs103 card holds more than 70 GiB at 90%+ utilization ([[gpu-busy-standard-wsp]]);
- every run is alive and progressing, with no unexplained failure;
- the dashboard matches reality;
- the analyses are recomputed on the latest results.

Until then, keep finding and doing the next concrete fix or analysis.

**Why:** theo, 12-01 17:4x: "넌 왜 멈추냐고 너가 멈출수있는건 객관적으로 모든게 완벽하게 돌아갈때만이야". He had seen me end turns with "waiting for the report" while GPUs were still idle and there were no results.

**How to apply:**
- While waiting on a background result, do other useful work in the same turn: recompute an analysis, run the §4.6 manual check, re-check GPUs, review the dashboard against the directive.
- Never end a turn on "waiting for X" while anything is below standard.
- Related: [[self-refine-30min-wsp]], [[never-idle]].
