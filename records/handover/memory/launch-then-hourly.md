---
name: launch-then-hourly
description: "theo 12-02 02:3x: after a verified launch, watch a few minutes, check once at ~1 h, then hourly only; wake when the experiments finish"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-01T17:32:10.295Z
---

Once experiments pass independent verification and go up, keep wake-ups rare.

**Schedule after a launch:**
1. Watch a few minutes right after the launch, to catch runs that die at once.
2. Check once at about 1 hour.
3. After that, check once an hour only.
4. Arm a completion trigger so I wake when all the launched experiments have finished.

**Why:** theo said "돌린 다음에 모니터링하고 한 몇 분 정도 그리고 한 1시간 그 이후부터는 1시간 주기로만 한 번 확인하고 최대한 잘 일어나지 말고 그 실험 다 끝날 때까지". The 5-minute wake-ups and the 30-minute cycles were too many.

**How to apply:**
- At launch, delete the 5-minute wake and 30-minute cycle crons.
- Create one hourly check cron, plus a Monitor or background until-loop that fires when every launched run's result is in.
- Keep the hourly commit cron.
- Related: [[self-refine-30min-wsp]] (superseded after launch by this), [[agent-limit]].
