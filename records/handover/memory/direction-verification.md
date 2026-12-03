---
name: direction-verification
description: "Every minor version (period) bump gets an independent, context-free agent review of the research direction (forest view vs local optimization, coverage of the clear limitations, enough genuinely new ideas)"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 1ab7483f-a6a6-4cec-901c-209615397be7
  modified: 2026-11-28T04:41:22.247Z
---

At every minor version increase (A.B → A.B+1, including the plan of a new period before it runs), spawn a fresh agent with no conversation context to audit the direction: does the period's candidate set target the known limitations (forest), or is it local optimization drilling one approach / only incremental continuations of earlier work with no new ideas? Give it the limitation map, the period note, candidate notes, results so far, literature notes. Same loop as notebook verification: builder checks each point, adopts only valid ones (records rejections), new fresh agent re-reviews until OK.

**Why:** 2026-11-28 user (toy-neo): "메터드마다 … 로컬 옵티마이제이션 하고 있는 거 아닌지 … 마이너 버전 … 증가할 때마다 그거 독립검증하게 시켜야 돼."
**How to apply:** do it before launching a new period's runs; record verdicts in the period note and research_log. Related: [[see-the-forest]], [[independent-verification]], [[agent-limit]].
