---
name: seeds-combos
description: Square_Attention — when a grid crosses settings (e.g. learning rate × seed), use 2 seeds per combination and launch everything in parallel; no sequential "pick then run" chains
metadata:
  type: feedback
---
When an experiment crosses settings, for example learning-rate candidates × seeds, use **2 seeds per combination** and start every combination **in parallel** from the beginning. Do not run seed 0 for each setting first, pick the best, and only then start more seeds; that wastes compute and wall-clock time. Choose the setting afterwards, from the finished runs, by the in-distribution metric.

Without such a crossing (a single setting per row), the earlier rule of 3 seeds still applies unless the user says otherwise.

**Why:** On 2026-11-28 the user saw 0.4_B's LR×seed chain and said: "저런 컴비네이션을 할 거면 그냥 시드 2개씩 해… 컴퓨테이션 낭비… 패러럴하게 하면 되잖아".

**How to apply:** Write grids as product(settings) × seeds{0,1} with no dependency logic in run_all. Related: [[workflow-strict]].
