---
name: workflow-strict
description: Square_Attention fixed workflow per notebook, plus a per-turn independent direction review — re-verify after ANY edit
metadata:
  type: feedback
---
Every notebook goes through this fixed pipeline. Never skip a step.

1. Write the note (status planned) so that it shows on the dashboard.
2. Write the notebook (status building).
3. Independent verification by a fresh, memory-less agent (status verifying). Critically check its feedback before applying it. Apply the valid parts, then send the **final edited version** to verification again. Repeat until it PASSes. **Any edit after a PASS**, even a FLAGS, token-count, PER_GPU or rename change, means another verification before launch.
4. Run a smoke test on the server and measure memory at the real scale.
5. Launch in the background (status running). Confirm that every run logs steps.
6. Monitor, analyze, and write the notes.

Separately, every turn: have a fresh agent independently review whether the overall direction is right, using the research map, the notes and the log. Act on what it says.

**Why:** On 2026-11-28 I launched 0.4_C after editing it post-PASS (tokens, PER_GPU), and left 0.4_B with no final re-verification. The user asked "노트북 만들 때마다 독립검증하는 거 하고 있는 거야?", "매턴마다 독립검증시켜 지금 방향이 맞는지", and said the workflow "딱 단순하잖아".

Related: [[independent-verification]], [[dashboard-first]], [[oom-zero-tolerance]].

- **Update 2026-11-29 20:2x:** the verify step is no longer a gate. The order is now note → notebook → launch by priority with a parallel independent verification → fix and relaunch if it fails. See [[independent-verification]]. Periods: 0.10 started 2026-11-29 20:2x (user: "0.10으로 올려. 0.9에 다 너무 넣지 말고").
