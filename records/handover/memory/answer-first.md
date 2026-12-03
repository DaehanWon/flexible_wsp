---
name: answer-first
description: "Square_Attention — answer the user's question immediately in text, first, short; never run tools or keep working before replying"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-29T06:12:09.918Z
---

User, 2026-11-29 15:0x–15:1x, repeatedly interrupting: "당장 내 말에 먼저 대답해. 내가 물어본 거. 항상 내 말이 최우선이야", "저 문장 신테시스 하는 게 그렇게 어려워? … 몇 초면 바로 되는 거잖아. 근데 왜 이렇게 오래 생각해? 너 지금 개 비효율적인 거 알아?", "왜 계속 내 말 하나도 대답을 안 하면서 계속 딴 거 하고 있냐고."

**Why:** I kept running tool calls (probes, builds, launches) while the user's direct question (what data and benchmarks were decided; why the token budget was so small) went unanswered for many minutes; every interrupt also killed the running agents.

**How to apply:** When a user message contains a question, the first thing in my reply is the answer in plain Korean text, from what I already know, before any tool call; keep it short and decide-ready. Only then continue the work (relaunching anything the interrupt killed). Do not deliberate long over wording. Never present an agent's design choice (e.g. a token budget) as settled without flagging it to the user first. Related: [[no-execution-lead]], [[decide-dont-ask]].
