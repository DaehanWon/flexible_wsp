---
name: test-data-always
description: Square_Attention — every performance number (tiles, verdicts, tables) is measured on held-out test data, never training data; all five limits must be decisively beyond target by the 10:00 deadline
metadata:
  type: feedback
---

User, 2026-11-29 about 02:09 KST (verbatim core): "10시까지 모든 것들 다 해결돼야 되는 거는 명심해. … 성능은 항상 테스트 데이터로 해야 돼 … 특수한 케이스가 아닌 이상 학습 데이터가 아니라 테스트 데이터로 하는 거야. … 표현 용량, 정답률, 비교, 이득, 코스트, 모두 다 확실하게 개선돼야 돼. 목표를 뛰어넘어서 … ICML급이 (10시까지는) 다 끝내놔야 돼. 그러면 내가 이제 드디어 LLM 학습을 시작할 수 있을 거야. … 내가 말한 규칙들 완벽하게 다 준수해야 돼."

**Why:** numbers on trained names/frames looked solved (e.g. 98% on trained frames) while held-out frames were at chance; the user judges only generalisation. The user plans to start real LLM training once all five limits are solved.

**How to apply:** every metric shown on the dashboard, in verdicts and in result records uses the held-out split (unseen names, unseen frames, longer depths, held-out validation text, test split of MQAR/parity/etc.). A training-data number may appear only labelled as such and never decides a status. Any candidate whose verdict reads training data gets fixed. Target: all five limits (cost, capacity, chain accuracy, comparison, LM gain) beyond target with clear margins by 2026-11-29 10:00 KST. Related: [[project-direction]], [[limit-panel-standard-record]], [[dashboard-main-abstract]].
