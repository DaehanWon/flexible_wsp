---
name: project-direction
description: Square_Attention is in the architecture-fixing phase; real benchmarks (multi-hop QA) come after; everything must be saved for a paper
metadata:
  node_type: memory
  type: project
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-28T08:27:52.342Z
---

As of 2026-11-28 the user described the plan for Square_Attention like this:

- **Now: fix the architecture.** The goal is a layer that lowers cost while performing clearly better than existing layers. The user intends to fix the overall final structure tonight (2026-11-28 night), but does not want work to hang on that alone: keep improving the open limits and converge on the structure by then.
- **After the architecture is fixed: real benchmarks.** Commercial-grade evaluation and data (the user mentioned multi-hop QA). As of this date no real multi-hop QA dataset is used; all multi-hop tasks are synthetic (birth-year chain documents, assignment programs). Real multi-hop QA training and evaluation is to be a candidate of period 0.6, not added in the middle of 0.5 ([[period-discipline]]).
- **The 340M language model is a moderate intermediate check**, not the final run; a much larger model comes later ([[no-jumping-ahead]]). The user wants to know how long the 340M training takes.
- **Target venue: ICML.** The user said the work is aimed at ICML (said on 2026-11-28). ICML 2027 deadlines, read from icml.cc/Conferences/2027/Dates by an independent reviewer agent on 2026-11-28 (re-check before relying on them): abstract 2027-01-14, full paper 2027-01-22, both AoE. A three-reviewer ICML-style panel on 2026-11-28 scored the 0.6 plan 3/4/3 (reject); its report is `drafts/notes_0.6/ICML 심사 관점 검토.md`. Its main points: the multi-hop read is inherited (Sukhbaatar 2015, Schlag 2021, Irie 2022; closest 2026 work LatentHarness arXiv 2609.39740, MuRA 2610.25250) and y <- unit(y + S y) repeated k times equals (I+S)^k q normalised; the standard evidence in this field is 340M params / 15B tokens with several baselines, which needs 10-15 GPU-days and must start within about a week of fixing the layer; a write-side baseline (Gated DeltaProduct) and compute-matched baselines are mandatory; the auxiliary loss must not be placed using task knowledge. So novelty against prior work must be checked, baselines must be fair, and after the architecture is fixed the scaled-up evaluation needs varied experiments. The user wants several independent agents used for diverse analysis and new perspectives (independent reviewers, not one agent confirming my view): run plan proposals, literature checks and paper-style reviews as panels of independent agents ([[independent-verification]], [[direction-verification]]).
- **Deadline for fixing the architecture: the morning of 2026-11-29.** On the evening of 2026-11-28 the user said the larger run starts during 2026-11-29, so every experiment and improvement of the limits has to be done by that morning ("내일 아침까지는 해줘야 되는 거야"). Two conditions came with it: do not give a candidate the verdict 기각 because time ran out (a verdict comes from its criterion; if a run is not finished, keep it running or carry it on, and say so), and do not leave GPUs idle while work is waiting ([[gpu-full-every-turn]]). The user reads the dashboard header: when it showed one notebook running they took it as almost nothing running, although that notebook had 13 runs at 90% GPU use, so report runs and GPU use, not only notebooks.
- **A paper will be written.** Every result, log and decision must be kept: research log, per-run results and logs, notes, commits. Originals of results and logs live on the servers; they must be copied back and committed regularly so nothing exists in one place only.

**Why:** The user said so directly ("아키텍처를 지금 확정… 어느 정도 확정이 되면 그 이후에 벤치마크… 340은 그냥 적당히… 나중에 논문 써야 되니까 다 세이브 해놔야 되고").

**How to apply:** Judge each candidate by whether it moves the architecture toward "cheaper and clearly better"; propose the final structure from the adopted pieces when the evidence is in; keep real-benchmark work in the next period's plan; check that server results are backed up before reporting a period as closed.
