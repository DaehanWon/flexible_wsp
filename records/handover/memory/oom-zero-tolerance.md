---
name: oom-zero-tolerance
description: "OOM and GPU mistakes are serious incidents — hard in-process GPU cap in every notebook, measure real scale first, budgets not current use; penguin is paused by the owner after it hung on 2026-11-28"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-29T08:01:15.875Z
---

OOM on the shared servers is an incident with zero tolerance. So is any GPU-rule mistake, and so is breaking any piece of feedback the user has already given. Before every launch, check: free memory per GPU (nvidia-smi per process), the measured memory of one run at the real scale (not smoke scale), the peak during eval or checkpointing, and that concurrent runs × peak plus other jobs leaves a clear margin (≥15% of GPU memory). If any of these is unknown, measure first and launch after. Never launch on an estimate.

Rules added after the second incident (2026-11-28, about 20:47 KST): penguin (NVIDIA DGX Spark, 121 GiB shared by CPU and GPU) became unreachable while the only job of ours on it was 0.6_K's timing measurement at context 16,384. The cause was not established that evening (recorded torch peaks were 11–13 GiB). What was wrong regardless: the timing notebook had no memory cap of its own, relied on a cgroup limit that is not known to count GPU allocations on unified memory, had never been run at that context length, and left no trace when the machine hung. The user: "절대로 그거는 실수해서는 안 된다고 했잖아", "애초에 펭귄은 CPU랑 GPU 통합 메모리야", "다시는 GPU 관련된 이런 불미스러운 일 절대로 있어서는 안 돼".

- **Every process that touches a GPU sets a hard per-process GPU memory cap inside the process, tested by an allocation, before its first GPU tensor.** This includes timing and measurement notebooks, smoke runs and probes. A cgroup or launcher limit alone is never the guard.
- **On a unified-memory machine** also run a watchdog that samples machine memory every few seconds, writes it with fsync, and exits the process well before the machine limit.
- **A size never run before is measured first**: one untimed pass at the new size with the peak recorded, and a projection from the previous size, before the full run. A quick check at a smaller size does not count as a measurement of the full size.
- **Evidence must survive a hang**: write a record before each step (not only after) and fsync.
- **Count budgets, not current use**: on a GPU shared by several launchers, the sum of every live launcher's budget plus any probe's cap must fit before anything new starts.
- **penguin after the power loss**: the user found penguin powered off, repaired it and said at 21:28 "펭귄 복구됐어. 바로 지금 진행해줘"; the pause file was removed. The journal of the previous boot ends at 20:46:06 with no shutdown, OOM or thermal line; recorded torch peaks were at most 11.4 GB; cause unknown (not a commanded shutdown, not memory, not disk). The user: "크리티컬 액션 하지 말라고" (never a shutdown, reboot, power or driver command on any server) and "불미스러운 일 절대로 일어나서는 안 된다". Since then: a hardware logger (temperature, power, memory every 2 s, fsynced) runs before any GPU job on penguin; the resident GPU process there is gnome-remote-desktop-daemon and its PID changes at every boot (was 13553, became 4605 on 2026-11-28 21:20), so identify it by name and pass the current PID in NB_GPU_IGNORE_PIDS; if penguin needs pausing again, create `penguin.paused` in the Square_Attention repo root (scripts/penguin.sh then refuses every call).

- **Update 2026-11-29 16:59 (supersedes the 90°C reference below):** after peaks of 91–93.7°C the user said "냅둬. 95도로 하자. 제한 딱 95도." Penguin's heat limit is exactly 95°C: below it keep running (and fill it); at/above it start nothing new there and report at once. Then (17:0x): "95도 넘으면 … 너 판단 하에 하나 내려 … 그러지 않으면 그냥 냅둬. 그냥 모니터링만" — above 95°C stop ONE thing of my choice (implemented: penguin-side loop tmp/ops/heatloop.sh → tmp/ops/heatguard.sh act, every 10 s, ≥180 s between actions; order: the backup tokenizer, then the newest training run by TERM to its scope so it saves last.pt; never probes, never PID 4605; log logs/heatguard.out, reported by the Mac pwatch); requeue a stopped run on cs103. Below 95°C only watch.
- **Update 2026-11-29 15:4x (supersedes the 86°C line below):** the user: "90도 펭귄은 90도 제한만 해. 90도 제한으로만." Then: "90도 조금 넘더라도 … 멈추진 말고 나한테 먼저 보고한 다음에 … 내가 중지시키라고 내가 말할 테니까 그냥 바로 스탑하는 거나 이런 크리티컬 행위는 하지 마." Penguin's heat reference is 90°C, and above it I REPORT to the user at once and do not stop anything myself; the user decides stops. No 84/86°C start or throttle rules. Same for agents. (The cs103 88 GiB memwatch TERM guard is an open question put to the user at 15:4x; keep it until answered.)
- **penguin's limit is heat, not memory.** On 2026-11-28 its hottest zone (a CPU-side zone; critical trip 104°C) reached 94–96°C twice with about ten small training processes (each pins one CPU core), 86–94°C with five, about 80°C with two, 71–75°C with one; the GPU stayed at 70–78°C. The external cooling had been broken and was repaired that evening, and the full load still reached 95°C. The user then decided: keep penguin at or below 86°C ("86도까지는 괜찮다니까?", 22:20; winter window opened for cooling) (about three runs), do not fill it to 115 GiB, and use it for big runs that need much memory and little CPU ("메모리 많이 필요한 큰 거 돌려야 될 때 … 그런 거 써"). The hardware log (logs/hw_penguin.log on penguin, 2-second lines with hottest_zone_c) must be running before any GPU job there; above 90°C stop the newest runs by PID (TERM) and tell the user at once.

**Why (first incident):** On 2026-11-28 I put three 60M LM runs on one 96 GB GPU (31 GB each) without measuring, and two of them crashed with OOM. The independent verifier had told me to measure first. The user said: "OOM … 정말로 심각한 문제야", "피드백 하나라도 어긴 거 … 치명적인 실수", "한번 확인한 다음에 하라고".

**How to apply:**
- Each turn, re-read MEMORY.md rules before acting.
- When stacking jobs on a GPU, add up the caps and budgets, not the current use.
- A verifier's brief for any notebook must include "is there an in-process hard cap before the first GPU allocation, for every stage including measurement".
- When you are unsure, wait and measure.
- Related: [[cs103-rules]], [[gpu-full-every-turn]], [[mlml-servers]].
- **Update 2026-11-29 20:4x (penguin memory):** the user: "115까지 위험이 아니라니까? 내가 애초에 여유 잡아서 한 거야." The penguin machine limit of 115 GiB already includes the safety margin. Use up to 115 GiB of committed budgets. Do not treat 106 GiB as danger, and do not stop runs below 115. I had stopped 0.9_E and a probe at 106 GiB; that was an over-reaction. pfill v4 now caps at 115 (budgets of live jobs + new ≤ 115, used + new ≤ 115).
