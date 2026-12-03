---
name: agent-models
description: "FIRST (theo 12-03 05:3x): ALL agents on Opus (research, verification, builders, ops) — replaces the 05:1x Fable/Opus split"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-02T20:31:01.630Z
---

- **Every agent → `model: "opus"`**: analysis, independent verification (pre-launch verifiers, the hourly independent self-val agent), ideation, design, literature, builders, ops.
- theo 12-03 05:3x: "이제부터 모두 opus로 진행해", then "모든에이전트 opus, 최대 3개제한(코디네이터포함)". Replaces 12-03 05:1x "연구관련(분석/검증/ideation/설계) 에이전트 -> fable / 나머지 -> opus".
- History: 05:1x research→Fable, rest→Opus; 01:2x all Opus; 12-02 18:0x Fable for analysis/design; 11-28 all Opus. The rule has flipped several times — the latest word wins.

**Why:** theo's explicit instruction; the latest word wins.

**How to apply:** pass `model: "opus"` on every Agent call. Agents already running when the rule changed may finish (the three Fable verifiers alive at 05:3x were left to finish); every new agent, including re-checks, is Opus. Agent count: [[agent-limit]].
