---
name: stop-when-decided
description: "Once a candidate's conclusion is clear (adopt or reject), stop its running runs immediately instead of waiting for them to finish"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-28T07:04:26.280Z
---

When the analysis of a candidate is effectively done and the verdict is clear (adopted or rejected), stop its still-running runs right away and write the verdict. Keeping checkpoints or not is my call.

The user said this on 2026-11-28 while 0.4_H sat at "끝난 실행 0 / 6" for a long time although its interim numbers already showed the outcome: "앞으로 확실하게 이건 채택한 걸로 이미 분석이 다 끝나면 바로 실행 중인 거 바로 중지시켜. 체크포인트 남기는 거 뭐 이런 것들은 알아서 하고."

**Why:** Runs whose outcome is already clear hold GPU share, slow the runs that still matter, and leave the dashboard showing an old period as unfinished for hours.

**How to apply:** Each turn, look at the interim numbers of every running candidate. If no plausible end-of-training value would change the verdict, kill its runs by exact PID/PGID ([[cs103-rules]]), log the decision with the numbers at the stop point, and write the verdict into the note at once. Do not start a new period's work behind an old period that is only "running" for form's sake. Related: [[fix-dont-abandon]] is about failed or flawed experiments and does not conflict; this is about finished questions.
