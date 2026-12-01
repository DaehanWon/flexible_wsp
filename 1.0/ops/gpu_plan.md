# GPU 계획 (지시 v2 4.3)

cs103의 GPU1~4에 무엇을, 얼마의 메모리로 올리는지 적는 표다. 올릴지는 카드의 남은 메모리(`memory.free`)로 정한다. 필요한 메모리는 모델 가중치 + KV 캐시 상한 + 여유 10%다. 한 카드에 편집자 서버와 대상 모델을 함께 올리면 둘의 상한 합이 카드의 90%(약 88,000 MiB)를 넘지 않게 한다. 계획을 바꿀 때마다 이 표를 고친다. 아직 정하지 않은 칸은 "–"다. 이전 배치는 git 기록에 있다.

| 카드 | UUID 앞부분 | 종류 | 전체 메모리 | 쓴 메모리 (12-01 KST, 칸마다 잰 시각) | 지금 올라 있는 것 | 필요한 메모리 | 다음 |
|---|---|---|---|---|---|---|---|
| GPU1 | GPU-50776127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 62.7 GiB (14:52) | 1.0_A 선택용 묶음 CounterFact shard 0/4(1.0_A_sel_cf_s0, 13:24~, 실행기 하나, worker 2): CounterFact 거르기의 도구만 값(theo start-b-early (가)) | worker 2, 실측 약 30 GiB씩 ≤ 88 GB | 18시 무렵 끝나면 1.0_B·1.0_C 대기열 몫(세션 카드) |
| GPU2 | GPU-37da427c | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 31.8 GiB (14:56) | 14:52에 CounterFact 선택 shard 1~3을 멈춤(theo start-b-early (가)). IFEval 거르기 진단 1.0_A_filt_ife_a_g2(끝 14:59), _c_g2(14:56~) | 진단 하나 정점 약 31 GiB, 스스로 47.8 GiB로 묶음 | 진단이 끝나면 4.9 검토 뒤 합친 코드의 점검(1.0_C 도구 없음, gpt-5, controls 메모리), 그다음 1.0_B·1.0_C 대기열 |
| GPU3 | GPU-a7b392fa | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 27.2 GiB (14:58) | IFEval 거르기 진단 1.0_A_filt_ife_b_g3(끝 15:02), _d_g3(14:58~) | 위와 같음 | 위와 같음 |
| GPU4 | GPU-6c3df329 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 0 GiB (15:00, 올리기 직전) | 1.0_A 본 실행용 참조선 JSON(1.0_A_main_json, 15:00~, 도구만·무작위 탐색·자리 정답 짝 k0~k3 + 자리 정답 검증, 실행기 하나, worker 2) | worker 2, 약 30 GiB씩 | 1.0_A 몫(카드 분할 규칙): JSON 다음은 거르기를 통과한 CounterFact 과제의 참조선(CounterFact는 cs103에서만), 합친 코드로 도구만 k4~k7 추가(theo power-alloc (가)) |

- **카드 분할(규칙):** 1.0_A는 GPU1·GPU4, 1.0_B 대기열은 GPU2·GPU3이 기본이다. 다른 스케줄러의 메모리 증가가 계획 없이 한 카드에 겹치지 않게 하기 위해서다(04:35 메모리 초과 사고의 원인). **12-01 15시부터:** GPU2·3의 1.0_A 작업은 14:52에 끝냄(theo start-b-early (가)). 1.0_B 대기열은 GPU2·GPU3과, 18시 무렵 선택용 shard 0이 끝난 뒤의 GPU1을 쓴다(120b 서버 80.3 GiB는 카드 하나를 혼자 씀). 1.0_A는 GPU4와 MLML.
- **실행기가 도는 카드에는 다른 투입 금지(12-01 13:08 사고 뒤):** 1.0_A 실행기나 1.0_B 대기열처럼 자기 memory.free로 worker·세션 배치를 정하는 실행기가 도는 카드에는 다른 투입 주체(진단 투입 스크립트 등)가 job을 올리지 않는다. 두 주체가 서로의 투입을 모른 채 같은 빈 메모리를 보고 올리면 카드 합계가 90%를 넘는다(13:07 GPU1 88,581 MiB). 진단은 실행기가 쓰지 않는 카드나 MLML·GB10에 올린다.
- **1.0_A 실행기는 카드마다 하나만(검증 4a4ae57 조건).** 실행기는 자기 워커만 보고 "앞 워커가 첫 세션을 마쳤는가"를 판단한다. 그래서 실행기마다 `--slots`/`CS103_DEVICES`가 겹치지 않게 한다.
- **짧은 학습 진단(D6) 투입 규칙:** 한 진단의 정점은 약 31 GiB(실측 30.4 GiB reserved)이고 스스로 47.8 GiB로 묶인다. 대기 작업은 GPU2, GPU1, GPU3 순서로 1분마다 빈 메모리를 보고 48,128 MiB 이상일 때만 하나씩, 2분 30초 간격을 두고 띄운다. 간격 규칙(12-01 09:43 다듬음): 2분 30초는 같은 카드에 올릴 때의 간격이다. 막 올린 job의 메모리가 보이기 전에 같은 카드에 겹쳐 올리지 않으려는 것이기 때문이다. 다른 카드끼리는 앞 투입과 60초 이상이면 된다. 두 투입 스크립트(빌더 C 진단, 빌더 D 보정)는 투입마다 카드와 시각을 서로 알리고, 상대가 올린 카드에는 2분 30초 동안 올리지 않는다. 까닭: 09:39~09:43에 두 스크립트가 같은 간격을 지키느라 투입을 멈춘 사이 cs103 네 카드가 모두 비었다. 빈 메모리 47 GiB 이상이면 그 카드의 사용량은 51 GiB 이하이고, 여기에 31 GiB를 더해도 82 GiB ≤ 86 GiB다. 대기 루프는 bash로 쓴다(zsh는 `for g in $cards`를 단어로 나누지 않아 06:24 json_b 대기 작업이 아무것도 띄우지 못했다).
- **GB10 서버(115 GiB 관문):** 거르기 (가) 진단 filt_iwb_pg(IWIBench 코드·버티기·숨기기, 14:43~, 코드 끝). IFEval 진단은 15시 전 cs103 GPU2·3으로 옮김(대기열 5는 14:5x에 멈춤). 선택용·참조선 실행기는 GB10에서 돌릴 수 없다(nvidia-smi memory.free가 값을 주지 않음).
- **MLML bengio(최대 4장, Slurm):** IFEval 선택용 Slurm job 넷(--shard i/4, worker 1, 17시 무렵 끝). 그다음 거르기를 통과한 IWIBench·IFEval 과제의 본 실행용 참조선(run_1_0_A --sources iwibench,ifeval_short, CounterFact는 cs103에서만). opt 상한 0.78 x 47.4 GiB = 37.0 GiB.
