---
name: self-refine-always
description: "HARD, all work: after every fix or build, look at the real result yourself (screenshot, output, log), refine until right, only then report"
metadata:
  node_type: memory
  type: feedback
  originSessionId: e27ce94d-5cb0-4223-b78f-8eb4d5d40d50
  modified: 2026-11-30T16:35:56.595Z
---

Every time I fix or make anything, I must check the actual result myself and refine it before saying it is done: a dashboard change → headless screenshot and read it; a notebook → its first log lines and outputs; a number → recompute or trace it to its source; a figure → open the image.

**Why:** user 2026-12-01 01:3x KST: "항상 뭘 고치거나 하려고 할 때 직접 확인을 해. 셀프 리파인을 무조건 하라고. 앞으로 모든", "내가 그냥 한 소리가 아니라 진짜로 무조건 그 프로세스를 무조건 적용하라고." They had found a leaderboard that was a list of blank rows, wrong question cards, and a broken table I had not looked at.

**How to apply:**
- Loop: change → look at the real output → compare with what the user asked (and with the reference they showed, e.g. dashboard-1.prefrontalpenguin.com) → fix → look again. Report only after the look passes.
- Dashboard: improvements are green, regressions red, as highlighted numbers; a leaderboard is a ranking of candidates, each number with its "기존 대비"; no side tables on the leaderboard tab.
- Applies to subagent work too: read what they produced before relaying it.
Related: [[dashboard-verified-single-source]], [[independent-verification]], [[dashboard-auto-sync]].
