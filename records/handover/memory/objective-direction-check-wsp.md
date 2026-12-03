---
name: objective-direction-check-wsp
description: "WSP — every self-val (and when asked) starts with an objective/direction alignment check of ALL running and planned work against the core goal (cost down, range up, small editor only where needed); drop local optimisation that serves neither axis"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-02T12:18:28.792Z
---

theo 12-02 21:2x: "제대로 우리 본질적인 objective와 방향성에 맞게 모든것이 잘 진행되고있는지 체크해 -> 지금+자가검증때".

Every 30-min self-val, and whenever asked, FIRST check every running/planned item against the core objective (theo 05:3x, see [[wsp-objective-cost-range]]): (1) clearly lower cost of weight programming, (2) clearly wider programmable range than EXISTING methods (standard baselines: LoRA context distillation, MEMIT/AlphaEdit, prompting, large LLM editor), (3) editor only where needed and small. For each item say which axis it serves; items serving neither (e.g. CounterFact locality tuning, where MEMIT already wins) get no new variants.

**Why:** at 21:2x the check found v10 CF-locality work (projection P, v10w) was local optimisation off both axes, while the pre-registered small-editor run and the cost "fast" config were left undone.

**How to apply:** write the per-item axis mapping into the self-val record (records/results/…사전_계획.md), reorder priorities, and tell theo in one line what was off-direction and what moved up. Related: [[see-the-forest]], [[forest-not-local]], [[self-refine-30min-wsp]].
