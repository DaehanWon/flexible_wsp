---
name: research-log-always
description: Always record every idea/plan/experiment/result/decision/change/incident in time order (Square_Attention docs/research_log.csv) and checkpoint training periodically
metadata:
  type: feedback
---
Record everything as it happens: ideas, what was tried, what improved, the current state of the approach, results, decisions, incidents — one row each in `docs/research_log.csv` via `scripts/note.sh <kind> "<title>" "<detail>" <tag>` (KST time). Never batch it later; include failures. Training must checkpoint periodically and on stop signals (server/network may drop); weights/data saved selectively (best + recent).

**Why:** 2026-11-28 the user stressed this is non-negotiable ("내가 다시 말하지 말게 해. 절대로 실수해서는 안 돼").
**How to apply:** every step of research work ends with a log row; keep docs/FINDINGS.md updated on big results. Write prose for readers without context, fluent Korean, no "see file X" references. Related: [[no-script-sprawl]], [[background-by-default]], [[cs103-rules]].
