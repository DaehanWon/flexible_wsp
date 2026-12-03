---
name: limit-panel-standard-record
description: Square_Attention dashboard — from period 0.7 every notebook writes one standard result record that the per-limit panel reads; no per-candidate parsing rules
metadata:
  type: project
---

The per-limit panel ("한계별 현황") kept going stale on 2026-11-28/29: each 0.6 candidate wrote results in its own log format, and the page needed a new parsing rule per candidate (0.6_K's cost line, 0.6_J's whole-model line, 0.6_N's per-task records all showed old numbers or sentences until a rule was added by hand). The status word (진행 중/달성) lives in notes/한계 현황.md and only changes when someone edits it. The user asked (2026-11-29 ~00:30) why it never updates in real time and said to do it properly from 0.7 ("0.7때 제대로 그 이후에 쓰면 되잖아").

**Why:** the panel is the user's main view of progress; stale or wrong tiles cost trust repeatedly.

**How to apply:** at the start of 0.7, before any candidate notebook is built, define one standard record (limit, metric, value, comparison value, setting, seeds, verdict) that every notebook writes with the project's record writer; the panel reads only that record and derives the status word from value vs target. Until then (UI frozen) only fix wrong numbers. See [[dashboard-main-abstract]] and [[dashboard-verified-single-source]].
