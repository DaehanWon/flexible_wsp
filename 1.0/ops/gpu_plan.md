# GPU 계획 (지시 v2 4.3)

cs103의 GPU1~4에 무엇을, 얼마의 메모리로 올리는지 적는 표다. 올릴지는 카드의 남은 메모리(`memory.free`)로 정한다. 필요한 메모리는 모델 가중치 + KV 캐시 상한 + 여유 10%다. 한 카드에 편집자 서버와 대상 모델을 함께 올리면 둘의 상한 합이 카드의 90%(약 88,000 MiB)를 넘지 않게 한다. 계획을 바꿀 때마다 이 표를 고친다. 아직 정하지 않은 칸은 "–"다. 이전 배치는 git 기록에 있다.

| 카드 | UUID 앞부분 | 종류 | 전체 메모리 | 쓴 메모리 (12-01 KST, 칸마다 잰 시각) | 지금 올라 있는 것 | 필요한 메모리 | 다음 |
|---|---|---|---|---|---|---|---|
| GPU1 | GPU-50776127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 62.5 GiB (09:19) | 끝 토큰 진단 ke_lam1_b(λ=1, --keep-end, title·keywords·json·end_checker b2, 09:11) + λ=16 채점 seed 3 앞 넷 lam16_e3a(09:06) | 진단 둘, 각 약 31 GiB = 약 62 GiB ≤ 86 GiB | 진단이 끝나면 다음 게이트 통과 진단(CounterFact 같은 관계 음성은 채점 수정 검증 뒤). 1.0_A 참조선 워커는 theo의 도구 결정 뒤 |
| GPU2 | GPU-37da427c | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 56.7 GiB (09:19) | 끝 토큰 진단 ke_lam1_a(λ=1, --keep-end, quotation·lowercase·german·no_comma b2, 09:16) + λ=16 채점 seed 3 뒷 넷 lam16_e3b(09:08) | 진단 둘, 각 약 31 GiB | 진단이 끝나면 다음 게이트 통과 진단. 1.0_B 대기열 카드는 theo 결정 뒤 |
| GPU3 | GPU-a7b392fa | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 31.5 GiB (09:19) | 끝 토큰 진단 ke_lam16_b(λ=16, --keep-end, 묶음 b, 09:13). e2a_r은 09:13:30에 끝남 | 진단 둘, 각 약 31 GiB | 끝 토큰 없는 λ=1 대조 ctl_lam1_b(09:21 무렵). 1.0_B 본 대기열은 theo 결정 뒤 |
| GPU4 | GPU-6c3df329 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 25.4 GiB (09:19, 올리는 중) | 끝 토큰 진단 ke_lam16_a(λ=16, --keep-end, 묶음 a, 09:18). e2b_r은 09:19 전에 끝남 | 진단 둘, 각 약 31 GiB | 끝 토큰 없는 λ=1 대조 ctl_lam1_a(09:23 무렵). 1.0_A 참조선 워커는 theo의 도구 결정 뒤 |

- **카드 분할(규칙):** 1.0_A는 GPU1·GPU4, 1.0_B 대기열은 GPU2·GPU3이 기본이다. 다른 스케줄러의 메모리 증가가 계획 없이 한 카드에 겹치지 않게 하기 위해서다(04:35 메모리 초과 사고의 원인). **지금의 예외:** 1.0_B 대기열이 theo의 도구 결정 전이라 꺼져 있다. 그래서 GPU1~4 모두에 1.0_A 짧은 학습 진단(개발 문항만 씀)을 올린다. 다른 스케줄러가 없으니 겹침 위험이 없다. 1.0_B 대기열을 켜는 날에는 이 예외를 거두고 GPU2·GPU3의 진단을 먼저 끝낸다.
- **1.0_A 실행기는 카드마다 하나만(검증 4a4ae57 조건).** 실행기는 자기 워커만 보고 "앞 워커가 첫 세션을 마쳤는가"를 판단한다. 그래서 실행기마다 `--slots`/`CS103_DEVICES`가 겹치지 않게 한다.
- **짧은 학습 진단(D6) 투입 규칙:** 한 진단의 정점은 약 31 GiB(실측 30.4 GiB reserved)이고 스스로 47.8 GiB로 묶인다. 대기 작업은 GPU2, GPU1, GPU3 순서로 1분마다 빈 메모리를 보고 48,128 MiB 이상일 때만 하나씩, 2분 30초 간격을 두고 띄운다. 빈 메모리 47 GiB 이상이면 그 카드의 사용량은 51 GiB 이하이고, 여기에 31 GiB를 더해도 82 GiB ≤ 86 GiB다. 대기 루프는 bash로 쓴다(zsh는 `for g in $cards`를 단어로 나누지 않아 06:24 json_b 대기 작업이 아무것도 띄우지 못했다).
- **GB10 서버(115 GiB 관문):** IWIBench 학습 seed 잡음 재기 iwts_l1_t3_pg(λ=1, 학습 seed 3, json_b·code_b·lang_b 기본 사례, 09:02:57~, 한도 75 GiB, PRELAUNCH 사용 4 GiB·47°C). 110 GiB에 닿으면 샘플러 iwts_t3_sampler가 스스로 멈춘다. λ=16 학습 seed 2 ts2b_pg는 08:59:55에 끝남. 다음은 끝 토큰 진단.
- **MLML bengio(최대 4장, Slurm):** 4/4(09:11). IWIBench 학습 seed 잡음 재기 λ=1 학습 seed 1(job 3375)·2(job 3376), 끝 토큰 진단 IWIBench 기본 사례 ke_lam1_m(job 3377)·ke_lam16_m(job 3378). 각 A6000 1장, 상한 0.78 × 48 GiB = 37.4 GiB. 대기 중인 제출이 모두 시작한 뒤에만 main에 새 코드를 합친다. 해시 검사 때문이다.
