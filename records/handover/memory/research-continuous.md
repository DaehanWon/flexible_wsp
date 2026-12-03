---
name: research-continuous
description: "Frontier papers are read steadily, not once (theo 2026-12-02 18:2x, also 11-28); with the 2-agent cap, a Fable literature task runs whenever the second slot frees, at least every few hours, and before every new version"
metadata:
  node_type: memory
  type: feedback
  modified: 2026-12-02T09:24:28.903Z
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
---

Keep reading frontier papers throughout the research, and do the analysis properly.

**Why:** theo 2026-12-02 18:2x: "제대로 프론티어 논문도 계속 꾸준히 보면서 하고 분석도 제대로 하고, 연구 확실히제대로해". Earlier, 11-28: "논문 리서치는 계속해야 된다", "자만하지 마". The user compares the work with frontier results and wants it at top-tier conference level.

**How to apply:**
- Literature work counts as analysis/ideation, so it goes to a spawned agent on Fable ([[agent-models]]). With the two-agent cap ([[agent-limit]]), it cannot hold a slot permanently. Instead, start a Fable literature task whenever the second slot frees. It may share the slot with result analysis in one brief. Do this at least every few hours, and always before a new version or a main evaluation is launched ([[read-papers-before-launch]]: full text of the papers that could refute the direction).
- Topics for this project (Flexible_WSP): knowledge editing and its locality (ROME, MEMIT, AlphaEdit and later work), rule and behaviour distillation into weights (context distillation, prompt internalisation), low-rank edits and their generalisation, and evaluation practice (CounterFact metrics, IFEval).
- Record findings in `Flexible_WSP/records/results/` (a dated literature note) and in research_log.csv. Use them in the next design.
