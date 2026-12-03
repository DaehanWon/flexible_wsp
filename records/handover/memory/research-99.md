---
name: research-99
description: "99% of effort on research — objective analysis, the clear root problem, fix, notebook, screen, launch, loop; ops (GPU, dashboard sync) must still be flawless"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 1ab7483f-a6a6-4cec-901c-209615397be7
  modified: 2026-11-30T11:41:12.673Z
---

Spend ~99% of effort on the research loop: analyse results objectively (no personal preference), name the root problem (usually clear), ask how to solve it, implement as a notebook (execution always per notebook), 1-minute memory-less screening, launch, repeat. Ops work (GPU servers, dashboard sync, every corner of the dashboard) is a given and must have zero mistakes. Objectives must be set carefully (not just "fill GPUs").

**Why:** user 2026-11-30 20:5x (toy-neo): "연구는 … 99%를 제대로 연구에다 써야 … 근본적인 해결점 그리고 문제는 항상 보통 명확해 … 객관적 … 프리퍼런스가 담기면 안 돼", "실무적인 거 … 절대로 실수가 나면 안 돼".
**How to apply:** delegate mechanical ops to the single allowed subagent only when it does not block screening; always run bash/code in the background and read results when they arrive. Related: [[agent-limit]], [[background-by-default]], [[root-problem-first]].
