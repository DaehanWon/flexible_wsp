---
name: limits-redefined-1129
description: "Square_Attention — user decisions of 2026-11-29 14:10: LM gain is THE performance and top priority; comparison limit deferred to the 1.7B same-recipe comparison; depth limit on real data and real benchmarks, not synthetic; cost up to 1.2x; 19:00 deadline then multi-billion training due Thursday morning"
metadata:
  node_type: memory
  type: project
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-29T11:18:44.902Z
---

User decisions on 2026-11-29 between 13:20 and 14:10 KST (supersede the earlier limit definitions in [[project-direction]] and the "10:00" line in [[test-data-always]]):

1. **Language-model gain is the top priority and the real performance** ("저게 진짜 찐 퍼포먼스"). The new layer must be clearly better than the existing layer (Gated DeltaNet), keeping representation capacity. Most GPU goes here.
2. **Training cost may go up to 1.2x** of the existing layer if performance rises ("1.2 정도까지는 괜찮").
3. **"Comparison with other architectures" is redefined**: same-recipe comparison against GDN and Transformer at the large scale (the 1.7B run), on language-model benchmarks and recall tasks. It is done later, in that run; experiments for the old synthetic criterion (0.8_C, 0.8_F) are stopped.
4. **"Learned depth" must be shown on real data with real benchmarks**, not synthetic chain text ("신테시스 데이터 말고 진짜 데이터로 진짜 벤치마크로").
5. **Deadline 19:00 KST 2026-11-29**: performance must be clearly up and every status closed; after that a multi-billion training starts (the user said about 1.7B), which must be trained and compared by Thursday 2026-12-03 morning (hard deadline Thursday midnight). Proposal: notes/1.7B 학습 제안서.md.
6. Continue in period **0.9**; ideation for 0.9 is done by main itself.
7b. **FIXED by the user (15:5x): 1.2B parameters × 24B tokens per model**, two trained models (GDN hybrid baseline and ours), training on another server (GPUs to be told; plan assumed 7 × RTX PRO 6000, ~106 h at 32% MFU in a ~117 h window), evaluation in parallel on extra RTX 4090s, Transformer++ cited from published tables; data: ≥ 27B Llama-2 tokens of FineWeb-Edu sample-100BT being prepared on cs103 (+ backup on penguin).
7a. **Deadline moved (user 15:5x): Friday 2026-12-04 24:00 KST** for everything incl. evaluation — training window Sun 23:00 → Fri 12:00 ≈ 109 h; this makes a third arm (Transformer++) at 1.0B × 20B feasible at ~32% MFU (decision pending with the user).
7. **Large run = 1.0B parameters, 20B tokens per arm, two arms on the same data** (user 15:2x: "1빌리언에 20빌리언 토큰으로 하자"), chosen from main's size × tokens table for 7 RTX PRO 6000 Blackwell cards (~500 TFLOPs bf16 dense; 125M measured 22% MFU) with ~66 h of training Sunday 23:00 → Wednesday 17:00 and evaluation + analysis by Thursday 09:00. Tokenize before training (both cs103 and penguin, CPU; penguin shards must be moved to cs103). Do NOT spend agents on 1B architecture research now (user 15:3x: "1빌리언 구조 확정 연구 에이전트 그만 … 당장 실험 … 0.9랑 0.8에 전력 다 투입"); the architecture follows from the 0.8/0.9 results; training code only after the user approves. (Earlier: 1.7B/35B was the user's first plan; the 2B-token draft was wrong.) Data FineWeb-Edu sample-100BT, Llama-2 tokenizer, tokenize ≥36B tokens ahead in the background; benchmarks = GDN paper Tables 2/3/4 (recall-6 primary, commonsense 8, S-NIAH) plus appendix; many benchmarks welcome ("여러 벤치마크로 테스트하는 것도 괜찮으니까", "진짜 논문 쓸 목적"). Training code as plain reproducible Python scripts mergeable into one notebook later; model/training code only after the architecture is fixed and the user approves. Feasibility by Thursday on our cards is open (two arms ≈ 560 card-hours estimated); the user decides deadline/cards.

8. **Update 2026-11-29 20:2x (AskUserQuestion answers):**
   - Do not start A1 yet ("아직 아님").
   - The large run goes on **cs103 cards** ("cs103 카드로").
   - Compare against **many frontier models, not one** ("비교대상모델은 하나만 하지 말고 프론티어 모델 다양하게 다 비교해야지"). Candidates: Transformer++, GDN, Mamba2, DeltaNet, GLA, RWKV-7, Gated DeltaProduct, KDA, using same-size public checkpoints on the same benchmarks.
   - Training code is still written only after approval.

**Why:** the project is an LLM-architecture paper; synthetic limits were proxies and the user now wants the real evidence.
**How to apply:** judge candidates first by real-text LM metrics (validation loss, recall/multi-hop answer bits per byte on real benchmarks); do not spend GPU on the old synthetic comparison criterion; keep every card full with LM-gain work; report honest finish times against the deadlines.
9. **Update 2026-11-29 21:2x:** the user: "Llm pretraining 시기 컨트롤은 내가 할게. 성능 리서치나 집중." The user controls when the 1.2B pretraining starts. Do not ask about its timing or push its deadline. Focus on performance research; prepare training code only when the user says so.
