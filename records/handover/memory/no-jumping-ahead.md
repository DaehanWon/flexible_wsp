---
name: no-jumping-ahead
description: Large-LM (340M) training is allowed after checking and verification; not forbidden. Keep fixing the unsolved limits in parallel.
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-28T07:29:01.904Z
---

Large language model training (340M) is allowed. The user's rule is "check and verify first, then run", not "do not run".

On 2026-11-28 the user first said (about a 340M preparation candidate) "앞서 나가지 마… 큰 언어 모델 학습 괜찮겠다 싶을 때 나한테 물어보라고… 340밀리언 필요하면 해도 돼", and I shelved the candidate in `drafts/later/`. Later the same day the user corrected me: "340밀리언 거 어디 갔어? 학습해도 된다니까? 내가 언제 하지 말라고 했어? 그냥 나는 체크한 다음에 확인한 다음에 하라고 한 거잖아."

The user also wants to be told the moment the project is ready for the real, larger language model: "이 정도면 이제 진짜 LLM 준비가 된 것 같다, 기존 한계들 많이 개선됐다 싶으면 바로 나한테 알려달라고" (2026-11-28). Each time a verdict changes the limits table (`notes/한계 현황.md`), judge readiness and say so plainly, including "not yet, because …".

**Why:** I over-read a caution as a ban, removed a candidate and left a period with only two candidates while GPUs sat idle.

**How to apply:** Keep the 340M candidate in the current period. Before launching: independent verification, real-scale memory measurement with headroom ([[oom-zero-tolerance]]), and a stated reason why it is meaningful now. The unsolved small-scale limits (cost, capacity, in-range accuracy, comparison, gain in a small LM) must keep being attacked in parallel with at least two approaches each ([[forest-not-local]]); do not let a period shrink to two candidates. My interpretation: when an instruction sounds like a caution, do the checking it asks for and proceed, rather than dropping the work.
