# GPU 계획 (지시 v2 4.3)

cs103의 GPU1~4에 무엇을, 얼마의 메모리로 올리는지 적는 표다. 올릴지는 카드의 남은 메모리(`memory.free`)로 정한다. 필요한 메모리는 모델 가중치 + KV 캐시 상한 + 여유 10%다. 한 카드에 편집자 서버와 대상 모델을 함께 올리면 둘의 상한 합이 카드의 90%(약 88,000 MiB)를 넘지 않게 한다. 계획을 바꿀 때마다 이 표를 고친다. 아직 정하지 않은 칸은 "–"다. 이전 배치는 git 기록에 있다.

| 카드 | UUID 앞부분 | 종류 | 전체 메모리 | 쓴 메모리 (12-01 KST, 칸마다 잰 시각) | 지금 올라 있는 것 | 필요한 메모리 | 다음 |
|---|---|---|---|---|---|---|---|
| GPU1 | GPU-50776127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 27.2 GiB (07:19, 투입 전) | IFEval seed 1 짝 s1_g1(json·german, 07:15:18) + seed 2 짝 s2_g1(json·german·title·keywords, 07:19:31) | 진단 둘, 각 약 31 GiB = 약 62 GiB ≤ 86 GiB | 1.0_A 참조선 워커(theo의 도구 결정 뒤) |
| GPU2 | GPU-37da427c | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 56.9 GiB, 93% (07:19) | 120b JSON 점검 세션의 대상 모델(23/24턴) + IFEval seed 1 짝 s1_g2(lowercase·no_comma, 07:10) | 대상 약 28 GiB + 진단 약 31 GiB | 120b 점검이 끝나면 1.0_B 대기열 카드 |
| GPU3 | GPU-a7b392fa | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 64.1 GiB, 97% (07:19) | IFEval seed 1 짝 s1_g3(quotation·end_checker, 07:12) + seed 2 짝 s2_g3(lowercase·no_comma·quotation·end_checker, 07:16:59) | 진단 둘, 각 약 31 GiB | 1.0_B 본 대기열(theo 결정 뒤) |
| GPU4 | GPU-6c3df329 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB (95.6 GiB) | 80.2 GiB, 호출 사이 0% | 편집자 서버 gpt-oss-120b(혼자 한 카드, 점검 세션 둘이 호출) | 서버 고정 메모리 약 80 GiB | 120b 점검이 끝나면 서버를 내리고 1.0_A 카드로 돌아감 |

- **카드 분할(규칙):** 1.0_A는 GPU1·GPU4, 1.0_B 대기열은 GPU2·GPU3이 기본이다. 다른 스케줄러의 메모리 증가가 계획 없이 한 카드에 겹치지 않게 하기 위해서다(04:35 메모리 초과 사고의 원인). **지금의 예외:** 06:02에 옛 대기열(queue7)이 GPU4가 비자 120b 점검을 스스로 띄웠다. 서버가 카드 하나를 다 쓰므로 그대로 끝내게 두었고, 그동안 1.0_A 진단은 GPU1~3에서 정점 전체가 이 표에 잡힌 것만 올린다. 1.0_B 본 대기열은 theo의 도구 결정 전에는 켜지 않는다.
- **1.0_A 실행기는 카드마다 하나만(검증 4a4ae57 조건).** 실행기는 자기 워커만 보고 "앞 워커가 첫 세션을 마쳤는가"를 판단한다. 그래서 실행기마다 `--slots`/`CS103_DEVICES`가 겹치지 않게 한다.
- **짧은 학습 진단(D6) 투입 규칙:** 한 진단의 정점은 약 31 GiB(실측 30.4 GiB reserved)이고 스스로 47.8 GiB로 묶인다. 대기 작업은 GPU2, GPU1, GPU3 순서로 1분마다 빈 메모리를 보고 48,128 MiB 이상일 때만 하나씩, 2분 30초 간격을 두고 띄운다. 빈 메모리 47 GiB 이상이면 그 카드의 사용량은 51 GiB 이하이고, 여기에 31 GiB를 더해도 82 GiB ≤ 86 GiB다. 대기 루프는 bash로 쓴다(zsh는 `for g in $cards`를 단어로 나누지 않아 06:24 json_b 대기 작업이 아무것도 띄우지 못했다).
- **GB10 서버(115 GiB 관문):** b2_g(lowercase, no_comma, 07:02:22~), 끝나면 seed 1 짝 진단 하나. 머신 사용 최고 약 42 GiB(계획 62). 110 GiB에 닿으면 샘플러가 스스로 멈춘다.
- **MLML bengio(최대 4장, Slurm):** IFEval 과제 모양 판 b2(c9a3739, 게이트 통과): job 3360(quotation, end_checker), 3361(json, german), b2_m3(keywords, title) 제출 중, 각 A6000 1장, 상한 0.78 × 48 GiB = 37.4 GiB. 4번째 장은 seed 1 짝 진단.
