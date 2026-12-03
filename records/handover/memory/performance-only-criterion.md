---
name: performance-only-criterion
description: "The only criterion for what runs and in what order is \"can it clearly raise LM performance\"; research-direction check every 15 min, repeated, not one-off"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-29T11:07:34.030Z
---

From 2026-11-29 ~20:00 KST the user set one criterion for every decision about what to run: "확실하게 성능을 더 높일 수 있는가 없는가. 그게 유일한 기준이야." Fundamental limits that were ignored while developing gradually, and things that drifted, must be taken into account; the surest performance axes go first ("성능 올릴 수 있는 축, 확실한 축들부터 바로"). Low-priority runs may be stopped to make room ("우선순위 낮은 것들은 중지해도 되니까"). Then (20:0x): "한번 단회성으로만 연구적으로 전반적인 것들 체크하지 말고 계속 반복해서 15분마다 계속 제대로 성능 향상 최우선으로 연구 진행되고 있는지 제대로."

**Why:** the user found that literature-backed axes had never run while weak ideas held the GPUs, and that a one-off direction review is not enough.

**How to apply:**
- Order the queue by expected sure gain: literature-backed axes with replicated LM-loss gains, then their stack, then direct root-cause tests, then reading-only tweaks.
- Stop runs whose verdict is already clear under the pre-registered rules.
- A recurring cron job (minutes 13, 28, 43, 58) launches a fresh "[Opus] 15분 연구 점검" agent with scripts/research15_brief.md. Main applies its TOP 3 at once and reports briefly.
- This is separate from the 15-min ops/quality audit ([[audit-every-15min]]).
- Related: [[see-the-forest]], [[forest-not-local]], [[stop-when-decided]], [[limits-redefined-1129]].

- **Metrics (user, 2026-11-29 20:3x):** "현재 performance metric 정말 뭔지 모르겠어. 저게 맞는지. Metric 이것도 제대로 계속 연구해 주고" — then "지표도 항상 통일시키려고 고집하지 말고 각 노트북별로 제대로 골라서 해도 되고". Each notebook picks the metric that best measures its own question (e.g. tracking accuracy, recall-position loss, per-distance loss, mean loss). The dashboard's standard record line stays, but it names the chosen metric. Metric validity is part of the research: noise vs threshold, does it see the positions the layer helps, answer-in-context, agreement with the 1.2B metrics. It is checked in research15 item 8 and studied in notes/0.10/지표: 구조를 가르는 성능 지표.md.

- **Clear superiority only, vs GDN only (user, 2026-11-30 ~10:35 KST):** "기존보다 나아졌다는 우위가 아니야. 확실하게 나아져야지 우위인 거지." / "소수점 미만은 일반적으로 성과라고 안 쳐. PPL도 한 -2% 정도는 돼야 성과로 치지." / "GDN이랑만 이거를 비교해." A gain counts only if perplexity is ≥2% better than same-seed GDN in every seed; <1% = no difference. Performance has priority over cost. Never headline comparisons against other references (standard LoRA, weak controls). Dashboard: no cost before/after % numbers; the % vs GDN is the large number and the absolute score small.
