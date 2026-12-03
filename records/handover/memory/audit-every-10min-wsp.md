---
name: audit-every-10min-wsp
description: "Flexible_WSP — every 10 min (cron job) audit GPUs idle, run liveness, dashboard vs real state, new results → notes; any idle GPU or wrong dashboard number is a serious incident"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-11-30T16:22:13.006Z
---

User 2026-12-01 01:2x, after finding cs103 GPU3 idle, the dashboard showing sub-stage counts as 100%, and a stale "finished" 0.1_E: "10분마다 한 번씩 이런 검사랑 감사 다 진행해 … 이후로도 이딴 사태 반복 시 각오해. 절대 없어서야 돼." Earlier the same night: "GPU 다 놀고 있잖아", "대시보드 동기화는 당연히 돼야", "실무적인 건 당연히 완벽하게 이미 진행돼야지", "결과가 하나도 안 나왔냐", and "base 비교 모델 기준선 그것만 측정하면 어쩌자는 거야" (baselines alone are not research: our method must be running on the GPUs).

**Why:** I let a GPU idle while polishing a notebook. The dashboard misreported progress and results. Most GPU time went to baselines and material, not to our method.

**How to apply:**
- Keep the 10-minute cron audit running. Every Bash call goes to the background.
- Each tick does five things:
  1. Read the GPU memory and utilisation of cs103 GPU3/4, our bengio jobs and penguin.
  2. Launch the next reviewed notebook the moment any of those GPUs is idle.
  3. Check that every run's last log line is fresh, and that dead runs have a record.
  4. Screenshot the dashboard and compare it with the real state and the records.
  5. Fold new results into the notes.
- Always keep a queue of reviewed "our method" notebooks ready, so no GPU waits on a build or a fix.

Related: [[never-idle]], [[dashboard-verified-single-source]], [[independent-verification]], [[background-by-default]].
