---
name: wsp-frontier-standard
description: "FIRST (theo 12-03 05:2x): in Flexible_WSP every result is judged against frontier methods + models and the other latest frontier WSP papers; gains over our own earlier versions are not the achievement"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-03T01:23:28.983Z
---

The yardstick for every Flexible_WSP result is the frontier: frontier methods on frontier models, and the other latest weight-space-programming papers (MEMIT, AlphaEdit, ROME and newer editing work; Prompt Baking / LoRA context distillation; Steer2Edit-type training-free edits; T2L / D2L hypernetworks; SEAL; whatever newer WSP paper the literature passes find). theo 12-03 05:2x: "항상기준은 프론티어 방법론+모델 및 다른 최신 프론티어wsp논문들기준이야". Earlier the same day: "항상 성과는 프론티어 기준이야", "탑티어 학회 급으로 성과 제대로 나와야해".

theo 12-03 10:2x: today's deadline moved to 14:00 KST ("오늘 오후 2시까지 탑티어 학회 급으로"); for tomorrow 12-04 the bar is "프론티어급 탑티어학회 spotlight급", overcoming the current problems (neighbour retention far below ROME, range only equal to the teacher, seed sensitivity, weak transfer to other models). Also "방향성맞는지도 체크 한번 제대로하고" — run an explicit direction check (independent agent + my own map to cost↓/range↑) whenever the plan changes. And 08:1x: "다른거 재현이런실험말고 우리실험을 제대로해" — no reproduction runs of other methods; frontier comparison from results in hand + paper numbers.

**Why:** I kept reporting "+0.18 over our previous version" as a result. theo counts only what beats the frontier on cost, performance or range; an internal improvement is progress, not an achievement.

**How to apply:**
- Lead every status and report with the frontier comparison (same benchmark and metric as the papers, paper-reported numbers verified from the source tables, same-model ports where we have them). Put comparisons with our own earlier versions after it, labelled as internal.
- When a number is below the frontier (e.g. neighbourhood specificity), say so first and make closing that gap the priority.
- Keep the literature current: each pass looks for newer WSP papers and their reported numbers ([[research-continuous]], [[read-papers-before-launch]]).
- Related: [[wsp-objective-cost-range]], [[compare-vs-existing]], [[plain-words-no-jargon]].
