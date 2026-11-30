# GPU 계획 (지시 v2 4.3)

cs103의 GPU1~4에 무엇을, 얼마의 메모리로 올리는지 적는 표다. 올릴지는 카드의 남은 메모리(`memory.free`)로 정한다. 필요한 메모리는 모델 가중치 + KV 캐시 상한 + 여유 10%다. 한 카드에 편집자 서버와 대상 모델을 함께 올리면 둘의 상한 합이 카드의 90%(약 88,000 MiB)를 넘지 않게 한다. 계획을 바꿀 때마다 이 표를 고친다. 아직 정하지 않은 칸은 "–"다. 이전 배치는 git 기록에 있다.

| 카드 | UUID 앞부분 | 종류 | 전체 메모리 | 쓴 메모리 (12-01 KST, 칸마다 잰 시각) | 지금 올라 있는 것 | 필요한 메모리 | 다음 |
|---|---|---|---|---|---|---|---|
| GPU1 | GPU-50776127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 57.1 GiB, 90% (07:52) | IFEval seed 2 짝 s2_g1(json·german·title·keywords, 07:19:34) + λ=64 진단 lam64_g1(end_checker_b2·json_b2, 07:48:44) | 진단 둘, 각 약 31 GiB = 약 62 GiB ≤ 86 GiB | 진단이 끝나면 CounterFact 또는 학습 seed 진단(게이트 뒤). 1.0_A 참조선 워커는 theo의 도구 결정 뒤 |
| GPU2 | GPU-37da427c | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 30.7 GiB, 81% (07:52) | λ=16 진단 lam16_g2b(quotation·lowercase·german b2, 07:43:36). λ=4 진단 lam4_g2는 07:47에 끝남 | 진단 하나 약 31 GiB, 한 자리 더 비어 있음 | 진단이 끝나면 다음 게이트 통과 진단. 1.0_B 대기열 카드는 theo 결정 뒤 |
| GPU3 | GPU-a7b392fa | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 29.4 GiB, 86% (07:52) | IWIBench λ=16 진단 diag_opt_lam16_g3(json_b·code_b·lang_b, 기본 사례, 07:51:40). seed 2 짝 s2_g3는 07:50에 끝남 | 진단 하나 약 31 GiB(λ=1 실측 30.4 GiB) | CounterFact 분명한 지시문 진단 자리(게이트 뒤). 1.0_B 본 대기열은 theo 결정 뒤 |
| GPU4 | GPU-6c3df329 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 31.2 GiB, 46% (07:52) | λ=16 진단 lam16_g4b(no_comma·title·keywords b2, 07:46:07). lam16_g4(end_checker_b2·json_b2)는 끝남. 120b 서버는 07:26에 내림 | 진단 하나 약 31 GiB, 한 자리 더 비어 있음 | 게이트 통과 진단(CounterFact 또는 학습 seed). 1.0_A 참조선 워커는 theo의 도구 결정 뒤 |

- **카드 분할(규칙):** 1.0_A는 GPU1·GPU4, 1.0_B 대기열은 GPU2·GPU3이 기본이다. 다른 스케줄러의 메모리 증가가 계획 없이 한 카드에 겹치지 않게 하기 위해서다(04:35 메모리 초과 사고의 원인). **지금의 예외:** 1.0_B 대기열이 theo의 도구 결정 전이라 꺼져 있다. 그래서 GPU1~4 모두에 1.0_A 짧은 학습 진단(개발 문항만 씀)을 올린다. 다른 스케줄러가 없으니 겹침 위험이 없다. 1.0_B 대기열을 켜는 날에는 이 예외를 거두고 GPU2·GPU3의 진단을 먼저 끝낸다.
- **1.0_A 실행기는 카드마다 하나만(검증 4a4ae57 조건).** 실행기는 자기 워커만 보고 "앞 워커가 첫 세션을 마쳤는가"를 판단한다. 그래서 실행기마다 `--slots`/`CS103_DEVICES`가 겹치지 않게 한다.
- **짧은 학습 진단(D6) 투입 규칙:** 한 진단의 정점은 약 31 GiB(실측 30.4 GiB reserved)이고 스스로 47.8 GiB로 묶인다. 대기 작업은 GPU2, GPU1, GPU3 순서로 1분마다 빈 메모리를 보고 48,128 MiB 이상일 때만 하나씩, 2분 30초 간격을 두고 띄운다. 빈 메모리 47 GiB 이상이면 그 카드의 사용량은 51 GiB 이하이고, 여기에 31 GiB를 더해도 82 GiB ≤ 86 GiB다. 대기 루프는 bash로 쓴다(zsh는 `for g in $cards`를 단어로 나누지 않아 06:24 json_b 대기 작업이 아무것도 띄우지 못했다).
- **GB10 서버(115 GiB 관문):** seed 1 짝 진단 s1_pg(title·keywords의 c와 b2, 07:22:40~). 머신 사용 36 GiB, 72°C(07:44). 110 GiB에 닿으면 샘플러가 스스로 멈춘다. 끝나면 게이트 통과 진단 하나.
- **MLML bengio(최대 4장, Slurm):** seed 3 짝 진단 셋, job 3363(s3_m1), 3364(s3_m2), 3365(s3_m3). 각 A6000 1장, 상한 0.78 × 48 GiB = 37.4 GiB, 코드 0a283777. 4번째 장은 λ=16 seed 1 확인 job 3366(lam16_s1_m4, end_checker_b2·json_b2, --episode 1, 코드 3ed3c96c, 07:50대 제출, 셋이 모두 시작한 것을 07:48:47에 확인한 뒤). 셋이 모두 시작한 뒤에만 새 코드를 올린다. 해시 검사 때문이다.
