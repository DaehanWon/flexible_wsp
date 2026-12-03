---
name: read-papers-before-launch
description: "Before a main experiment launches, read in FULL TEXT the papers that could refute its direction; abstracts/search snippets are not enough"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-11-30T17:07:44.530Z
---

Before launching a main experiment, read the full text of every paper that bears on whether the direction is right, especially the evidence AGAINST the hypothesis. Abstracts or search summaries are not enough. Record the read level per paper in the period's 문헌 조사 note, and write a "방향 판단" (direction check) that may change the experiment.

**Why:** On 2026-12-01 02:1x the user asked "논문은 다 제대로 읽고 하는 건 맞아? 맞는 방향인지를 제대로 확인해야 될 거 아니야." For Flexible_WSP, the papers closest to our hypothesis had only been skimmed:
- 2611.26841: insertion via near-silent MLP units, the same idea as our (d) tool. Abstract only.
- 2611.07847: "computation, not weight access". Abstract only.
- SAEs-as-stethoscopes: search summary only.
- AxBench: missing entirely.
- 0.2 문헌 조사: not written.

The main experiment 0.2_J had been built without these checks.

**How to apply:**
- Each period starts with a full-text 문헌 조사. Re-check it before launching every main experiment.
- Keep one agent slot on literature when possible (see [[research-continuous]]).
- Report honestly which papers were only skimmed.

Related: [[forest-not-local]], [[direction-verification]], [[research-objective-first]].
