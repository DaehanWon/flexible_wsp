---
name: no-restart-running
description: "Square_Attention — never stop-and-resume or restart running cs103 training runs (critical action), not even to lower memory caps"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-29T06:43:44.615Z
---

User, 2026-11-29 15:1x, after I planned to TERM the 14 running 0.8_J/0.8_L runs and resume them from last.pt with a lower memory cap (eval batch 8) to fit more runs per card: "참고로 CS103 재시작이나 이런 리스타트 그런 크리티컬 액션 절대로 하면 안 된다고."

**Why:** stopping and resuming judged runs on the shared server is a critical action with risk to results and the server; the user forbids it outright.

**Update 15:4x:** "바로 스탑하는 거나 이런 크리티컬 행위는 하지 마" — no reactive stops of running processes at all (heat, issues); report to the user and let the user order a stop.

**How to apply:** Never TERM/kill-and-relaunch running training runs on cs103 to change caps, flags or placement. Memory gains come only from new launches (smaller caps such as eval batch 8 in new notebooks) into the room that is free. Stopping a run is only for a decided verdict ([[stop-when-decided]]) or a safety guard (memwatch, heat), and the user's sentence about critical actions still applies to everything else. Related: [[cs103-rules]], [[gpu-80-hard-rule]].
