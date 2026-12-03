---
name: agent-models
description: "FIRST (theo 12-03 14:0x, latest): ALL agents on Opus — builders, verifiers, independent checks, analysis, ops; replaces the 13:1x Fable/Opus split"
metadata:
  type: feedback
---

theo 12-03 14:0x: "그리고 모든에이전트 opus로". Every Agent call uses `model: "opus"`, whatever the job (independent 30-min checks, pre-launch verification, design review, analysis, builders, repo/ops work). This replaces 13:1x ("연구 및 think 해야하는 에이전트 -> fable / 나머지 -> opus"), which itself had replaced 05:3x ("모든에이전트 opus").

**Why:** theo's call; the order went Opus-all (05:3x) → Fable for thinking (13:1x) → Opus-all again (14:0x).

**How to apply:** model "opus" on every spawn; total agents still <= 5 including me ([[agent-limit]]). If an agent dies on a usage limit, restart the same brief as a new Opus agent (or do the step myself if spawning keeps failing) — never leave the step undone.
