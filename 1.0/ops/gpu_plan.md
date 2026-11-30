# GPU 계획 (지시 v2 4.3)

cs103의 GPU1~4에 무엇을, 얼마의 메모리로 올리는지 적는 표다. 올릴지는 카드의 남은 메모리(`memory.free`)로 정한다. 필요한 메모리는 모델 가중치 + KV 캐시 상한 + 여유 10%다. 한 카드에 편집자 서버와 대상 모델을 함께 올리면 둘의 상한 합이 카드의 90%(약 88,000 MiB)를 넘지 않게 한다. 계획을 바꿀 때마다 이 표를 고친다. 아직 정하지 않은 칸은 "–"다. 이전 배치는 git 기록에 있다.

| 카드 | UUID 앞부분 | 종류 | 전체 메모리 | 쓴 메모리 (12-01 KST, 칸마다 잰 시각) | 지금 올라 있는 것 | 필요한 메모리 | 다음 |
|---|---|---|---|---|---|---|---|
| GPU1 | GPU-50776127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 62.4 GiB (08:38) | 학습 seed 2 ts2a_g1(lowercase·no_comma·quotation·end_checker의 c와 b2, λ=1, 08:07:16) + CounterFact pre·ans cfv_P17_g1(λ=16, 08:35:13). lam16_s1_g1은 끝남 | 진단 둘, 각 약 31 GiB = 약 62 GiB ≤ 86 GiB | 진단이 끝나면 다음 게이트 통과 진단. 1.0_A 참조선 워커는 theo의 도구 결정 뒤 |
| GPU2 | GPU-37da427c | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 30.8 GiB (08:38) | λ=16 학습 seed 2 앞 넷 lam16_ts2a_g2(quotation·lowercase·german·no_comma b2, 08:27:35, MLML에서 옮김). ts1b_g2는 끝남 | 진단 하나 약 31 GiB, 한 자리 더 비어 있음 | 다음 게이트 통과 진단. 1.0_B 대기열 카드는 theo 결정 뒤 |
| GPU3 | GPU-a7b392fa | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 61.1 GiB (08:38) | 학습 seed 2 ts2b_g3(title·json·german·keywords의 c와 b2, λ=1, 08:09:49) + CounterFact pre·ans cfv_P103_g3(λ=16, 08:30:07) | 진단 둘, 각 약 31 GiB | 진단이 끝나면 다음 게이트 통과 진단. 1.0_B 본 대기열은 theo 결정 뒤 |
| GPU4 | GPU-6c3df329 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 56.7 GiB (08:38, P176 올리는 중) | CounterFact pre·ans cfv_P19_g4(λ=16, 08:32:40) + cfv_P176_g4(λ=16, 08:37:45). ts1a_g4는 끝남. 120b 서버는 07:26에 내림 | 진단 둘, 각 약 31 GiB | 진단이 끝나면 다음 게이트 통과 진단. 1.0_A 참조선 워커는 theo의 도구 결정 뒤 |

- **카드 분할(규칙):** 1.0_A는 GPU1·GPU4, 1.0_B 대기열은 GPU2·GPU3이 기본이다. 다른 스케줄러의 메모리 증가가 계획 없이 한 카드에 겹치지 않게 하기 위해서다(04:35 메모리 초과 사고의 원인). **지금의 예외:** 1.0_B 대기열이 theo의 도구 결정 전이라 꺼져 있다. 그래서 GPU1~4 모두에 1.0_A 짧은 학습 진단(개발 문항만 씀)을 올린다. 다른 스케줄러가 없으니 겹침 위험이 없다. 1.0_B 대기열을 켜는 날에는 이 예외를 거두고 GPU2·GPU3의 진단을 먼저 끝낸다.
- **1.0_A 실행기는 카드마다 하나만(검증 4a4ae57 조건).** 실행기는 자기 워커만 보고 "앞 워커가 첫 세션을 마쳤는가"를 판단한다. 그래서 실행기마다 `--slots`/`CS103_DEVICES`가 겹치지 않게 한다.
- **짧은 학습 진단(D6) 투입 규칙:** 한 진단의 정점은 약 31 GiB(실측 30.4 GiB reserved)이고 스스로 47.8 GiB로 묶인다. 대기 작업은 GPU2, GPU1, GPU3 순서로 1분마다 빈 메모리를 보고 48,128 MiB 이상일 때만 하나씩, 2분 30초 간격을 두고 띄운다. 빈 메모리 47 GiB 이상이면 그 카드의 사용량은 51 GiB 이하이고, 여기에 31 GiB를 더해도 82 GiB ≤ 86 GiB다. 대기 루프는 bash로 쓴다(zsh는 `for g in $cards`를 단어로 나누지 않아 06:24 json_b 대기 작업이 아무것도 띄우지 못했다).
- **GB10 서버(115 GiB 관문):** λ=16 학습 seed 2 lam16_ts2b_pg(title·keywords·json·end_checker b2, 08:14:32~, 한도 75 GiB, PRELAUNCH 사용 4 GiB·46°C). 110 GiB에 닿으면 샘플러 dopt_ts2b_sampler가 스스로 멈춘다. seed 1 짝 s1_pg는 08:09에 끝남.
- **MLML bengio(최대 4장, Slurm):** 4/4(08:33). λ=16 학습 seed 1 lam16_ts1a_m(job 3368)·lam16_ts1b_m(job 3369), IWIBench λ=16 diag_opt_lam16_jsonb_ep0_m(job 3370)·jsonb_ep21_m(job 3371, pyn 첫 호출 08:30:53). 각 A6000 1장, 상한 0.78 × 48 GiB = 37.4 GiB. 물결 스크립트가 장이 비는 대로 json_b 9, lang_b 1·15·9, code_b 0·5·8을 pyn으로 올린다(한 번에 최대 3, 상태 파일만 읽음). ts2a는 squeue 도장에 막혀 cs103 GPU2로 옮김. 대기 중인 제출이 모두 시작한 뒤에만 main에 새 코드를 합친다. 해시 검사 때문이다.
