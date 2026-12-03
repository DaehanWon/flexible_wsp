---
name: period-discipline
description: One period at a time — never start period B+1 while any run of period B is still running; plan candidates at period start; fixes and reruns belong to the next period
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-28T08:23:37.420Z
---

Square_Attention versions are `A.B_C`. Rules for the period (B):

1. **No overlap between periods.** Do not start anything of the next period (notes, notebooks, runs) while any run of the current period is still running or pending. Finish or stop every run of the period, write every verdict, then move on. The user allowed 0.4 and 0.5 to overlap on 2026-11-28 as a one-time exception: "이제부터는 그 전 단계 마이너 버전 하나라도 실행 중이거나 뭐 돌아가면 그 다음 거 진행 못하게. 지금은 0.5랑 0.4 동시에 돌아가는 거 지금만 예외적으로 하고 다음부터 절대로 안 되게."
   A second one-time exception followed the same evening for 0.5 → 0.6: once the 0.5 verdicts were mostly in, the user allowed 0.6 to be drafted, built and run in parallel with the slow remaining 0.5 runs ("0.5 어느 정도 전반적으로 다 되면 0.6이랑 0.5 남은 거 동시에 돌리는 거 내가 허용할게"). A third grant came the same night for 0.6 → 0.7 ("0.5와 비슷하게 0.6도 판정 어느 정도 전반적으로 나오면 0.7 해가지고 커스트랑 전반적인 한계에 대해서 최대한 빨리 낮춰줘"): start 0.7 once the 0.6 verdicts are mostly in, overlapping the remaining 0.6 runs, aimed at lowering cost and every other open limit as fast as possible. Each overlap so far was granted explicitly; do not assume it for later periods — when a period's remaining runs are slow and its verdicts are mostly in, say so and propose the overlap rather than starting it silently.
2. **Plan at the start.** At the start of a period, plan all candidates (direction review + independent verification of the plan), covering every unsolved limit with at least two approaches ([[forest-not-local]]). Do not add candidates mid-period; new ideas go into results/개선점 and `drafts/` for the next period. Exception: when the user points out the plan is too thin (as on 2026-11-28, when 0.5 had only two candidates), add what is missing at once.
3. **Changes to a finished candidate belong to the next period.** Re-measurements, fixes and follow-ups of a candidate whose verdict is written are done as a candidate of the next period, not by reopening the old one. The user objected when 0.4_G (already 채택) showed "코드 수정 중" because I re-measured it inside 0.4: "그거 뒤쪽으로 바꿔야지. 0.5에서 반영을 해야지. 그걸 여기서 하면 어떡해."
4. **A candidate with a written verdict and no live runs is finished** — its stage must read 끝남, never 코드 수정 중 or 실행 중. Stop runs whose outcome is already clear ([[stop-when-decided]]).

**Why:** Overlapping periods left 0.4 "unfinished" for hours while 0.5 work piled up, and the dashboard could not show a clean state; mid-period additions hijacked the dashboard earlier the same day.

**How to apply:** Before creating the first note of a new period, check that the previous period has zero running runs and every candidate has a verdict. If something of the old period would take long and its outcome is clear, stop it and write the verdict; if its outcome is not clear, wait or carry the question into the next period as a new candidate.

**Update 2026-11-28 ~23:00.** Even with the user's earlier "후보 … 조금 더 만들어도 되고" (≈21:30), adding four candidates in about an hour (0.6_O, P, Q, R) drew "왜 이렇게 노트북만 많아졌어 실행대기 왤케 많아", right after the user had said to focus on solving ONE limitation definitively. My reading: a new notebook is justified only when it directly serves the single current focus and has a GPU slot within the hour; otherwise the idea goes to drafts/. Keep the waiting queue short and say plainly which notebooks wait and why.
