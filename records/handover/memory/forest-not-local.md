---
name: forest-not-local
description: Square_Attention autoresearch — avoid local optimization; every limitation gets several diverse approaches; self-review the whole map every turn
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-28T04:18:34.669Z
---

In autoresearch, do not dig one approach deeper and deeper (local optimization). The important limitations are obvious: baselines, LM performance, cost, representational capacity, accuracy. Attack each with several diverse approaches at once: creative new ideas plus extensions of existing nodes.

**Why:** The user saw me spend periods polishing training tricks on an already-solved synthetic task while the core claims (baseline comparison, LM gain, cost) were untouched. They said: "숲을 봐야 된다", "한쪽에만 파고들지 말라고", "한 턴마다 제대로 하고 있는지 검사해".

**How to apply:**
- Every turn, run a short self-review against notes/연구 지도.md. For each limitation, check that it has ≥2 live, different approaches, that no agent is idle, and that nothing low-value is running.
- Fix the map before continuing.
- Update the map when results arrive.
- Related: [[research-continuous]], [[independent-verification]].
