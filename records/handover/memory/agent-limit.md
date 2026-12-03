---
name: agent-limit
description: "HARD (theo 2026-12-03 05:3x restated): at most THREE agents at once, coordinator (me) included; verification agents were declared separate at 05:0x"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-02T20:31:36.830Z
---

At most three WORKING agents run at the same time, me (the coordinator) included, so at most TWO other working agents may be alive at any moment. theo 12-03 05:0x: "제대로해 에이전트 제한 3개", "에이전트 총 3개제한이라고 너포함해서", "항상말하지만 자가검증을 위한건 별개야"; restated 05:3x: "모든에이전트 opus, 최대 3개제한(코디네이터포함)".

**Exact rule (theo 12-03 05:3x, final): "검증까지포함해서는 최대 에이전트 너포함 5개로제한. 독립검증에이전트제외 너포함 3개제한".**
- Non-verification agents (me + builders/ops/research): ≤ 3 including me.
- All agents including independent verifiers: ≤ 5 including me.
- So with 2 other working agents, at most 2 verifiers; with fewer workers, up to 4 − workers verifiers.

**Why:** theo's explicit instruction. The 04:4x rule still holds: a fresh independent verifier before every launch ("독립검증은 예외지 당연히"), including re-use of verified code on a new kind of input (gap found 12-03 05:3x: rescoring launched by hand on new session types without a check). Research never stops within the cap.

**How to apply:**
- Before every Agent call, count live agents (ListAgents / task notifications); never exceed two other working agents.
- Order slots by urgency: pre-launch verifier > builder for a queued experiment > analysis/research.
- All agents on Opus ([[agent-models]]). No workflows.
- After a Mac reboot, restart the loops in 1.0/ops/m13 (v9_cs103d.sh, mlml_queue_g.sh, hostsync.sh).

- **theo 12-03 13:0x restated: "에이전트 총 5개로제한 너포함" — at most 5 agents in total including me, at every moment.** Also "이런 실무적인거 다 에이전트한테 전담시켜": practical work (repo docs, staging, penguin, readers) goes to agents; I check, decide, analyse. When the cap is full, the next due job (30-min independent check first, then verification of finished builds) takes the next free slot.
