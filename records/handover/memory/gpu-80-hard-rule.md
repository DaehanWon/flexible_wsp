---
name: gpu-80-hard-rule
description: Square_Attention HARD RULE while research runs — every one of our GPUs (now 1-4 only) holds at least 80 GiB of real experiment memory; suspended while the user has research stopped (2026-11-30 15:1x)
metadata:
  type: feedback
---

**NOW (2026-11-30): suspended — research is stopped by the user, and only GPUs 1–4 are ours (5–7 handed over). The older text below ("Give every launcher ALL cards", "88 GiB watch") is superseded; memwatch4 now watches GPUs 1–4 at 94 GiB.**

User, 2026-11-29 about 01:36, after four hours of asking for full GPUs: "GPU 기본 무조건 80기가 이상 점유하도록. 하드룰로 박아놔." Every card we may use on cs103 (GPUs 1, 2, 3, 6, 7; 95.6 GiB each) must show at least 80 GiB of actual memory in use by real experiment runs at all times (a card running a timing that must be alone is the only exception, and only for the minutes of that timing). The user judges idleness by the memory bar, not by utilisation: "메모리로 따져 유틸라이제이션 말고". Never fill with dummy allocations.

**Why:** I kept reporting "budgets raised" while actual memory sat at 25–45 GiB: I split each notebook onto one GPU with a small budget, counted hard caps (1.25× the measured peak) against the limit, and relayed everything through a lead agent instead of checking the numbers myself.

**How to apply:** (1) Give every launcher ALL cards and a large per-card budget: a launcher is already a scheduler that starts a run wherever its own check finds room (this took 0.6_D from 1 run to 11 in one step). (2) New notebooks must read the per-card limit from NB_GPU_LIMIT_GB (max 90) so they can fill a card to about 85 GiB actual; the 0.6 notebooks hard-code 74.5 (actual + own caps), which tops out near 70. (3) Keep the 88 GiB actual-memory watch armed (TERM the newest run above it); OOM is still never acceptable and every run keeps its hard in-process cap. (4) Read the actual per-card memory myself (dashboard/status.json "gpus") every few minutes and after every launch; a card under 80 GiB is an incident to fix at once, not to explain. (5) Keep a queue of verified work deep enough to fill five cards; "waiting" notebooks while a card is under 80 is a contradiction. Related: [[cs103-rules]], [[gpu-full-every-turn]], [[main-does-analysis]].

**Update 2026-11-30:** "our cards" are now cs103 GPUs 1–4 only (5–7 handed over at 15:10, see [[cs103-rules]]). The user stopped research at 15:1x ("너는 연구 멈춰 … 돌리고 있는건 넵두되"); while research is stopped do not fill cards — the rule applies again only when the user restarts research.
