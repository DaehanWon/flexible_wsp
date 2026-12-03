---
name: gpu-full-every-turn
description: While research runs, every turn check that our cs103 GPUs (1-4 only since 2026-11-30 15:10) and penguin are fully used; paused while research is stopped
metadata:
  type: feedback
---
**NOW (2026-11-30): paused while research is stopped; when it resumes check GPUs 1–4 + penguin only (never 5–7). The older text below about "GPU 6, GPU 7" is superseded.**

Every turn, check the actual utilization of cs103 GPU 6, GPU 7 and the penguin GPU (nvidia-smi util %, plus running runs). Report it, and fill any idle GPU with meaningful, already-verified work.

**Why:** GPUs sat idle repeatedly. Penguin did nothing during the whole of 0.1 because the GPU guard rejected it and nobody noticed, and later GPUs were idle while notebooks were being written. The user said "매턴마다 제대로 다 GPU 다 제대로 풀로 다 활용하고 있는지 제대로 확인해".

**How to apply:**
- Check all three GPUs at the start of each turn, not only after a launch.
- Right after every launch, verify that every run prints training steps.
- Plan work so that verified notebooks are ready before the GPUs free up. Never leave a gap.
- Size penguin work to its speed: the GB10 is about 4× slower.
- Related: [[forest-not-local]], [[cs103-rules]].
- **Update 2026-11-30:** check cs103 GPUs 1–4 (5–7 were handed over; never query them) and penguin. Paused while the user has research stopped (15:1x); resume only when the user restarts research.
