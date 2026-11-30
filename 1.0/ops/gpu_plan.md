# GPU 계획 (지시 v2 4.3)

cs103의 GPU1~4에 무엇을, 얼마의 메모리로 올리는지 적는 표다. 올릴지는 카드의 남은 메모리(`memory.free`)로 정한다. 필요한 메모리는 모델 가중치 + KV 캐시 상한 + 여유 10%다. 한 카드에 편집자 서버와 대상 모델을 함께 올리면 둘의 상한 합이 카드의 90%(약 88,000 MiB)를 넘지 않게 한다. 계획을 바꿀 때마다 이 표를 고친다. 아직 정하지 않은 칸은 "–"다.

| 카드 | UUID 앞부분 | 종류 | 전체 메모리 | 남은 메모리 (잰 시각) | 올릴 것 | 필요한 메모리 (가중치 + KV 상한 + 10%) | 상한 설정 (`--gpu-memory-utilization` / `max_memory`) |
|---|---|---|---|---|---|---|---|
| GPU1 | GPU-50776127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 97.9 GiB (12-01 04:04 KST) | 1.0_A (Builder A): 1.0_A_smoke4 now (1–2 write_tool workers); then the 1.0_A reference lines, 2 workers | worker = build model fp32 + IWIBench target bf16; measured peak allocated 35.4 GiB (1.0_A_smoke1, oracle session) → planned 40 GiB per worker, 2 per card = 80 GiB | workers.per_gpu 2 in configs/1_0_A.yaml; launch only when memory.free ≥ 80 GiB |
| GPU2 | GPU-37da427c | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 97.9 GiB (12-01 04:01 KST) | 1.0_B 점검 실행(Builder B): 편집자 서버 Qwen3.5-0.8B/2B/4B, gpt-oss-20b를 차례로(1.0_smoke*_server_*) + 세션 프로세스(대상, write_tool.Models) | 서버: 0.12/0.12/0.18/0.30 × 카드 = 11.7/11.7/17.6/29.4 GiB; 세션 하나 32 GiB(1.0_A_smoke1에서 잰 최대 27.7 GiB + 10%). 카드의 90% 안에서만 올린다 | `--gpu-memory-utilization` 위 값 (configs/editors.yaml) / 세션은 memory.free ≥ 32 GiB일 때만 |
| GPU3 | GPU-a7b392fa | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 97.9 GiB (12-01 04:01 KST) | 1.0_B 점검 실행(Builder B): 편집자 서버 gpt-oss-120b 혼자 (대상 세션은 다른 카드) | 0.88 × 카드 = 84.1 GiB (가중치 65.9 GiB + KV). 0.79로는 카드에 13.3 GiB만 남아 세션 하나(27.7 GiB)도 못 올라간다 | `--gpu-memory-utilization 0.88` |
| GPU4 | GPU-6c3df329 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 97.9 GiB (12-01 04:04 KST) | 1.0_A (Builder A): the 1.0_A reference lines after the smoke, 2 write_tool workers (120b + target check of 03:43 is finished) | 40 GiB per worker (as GPU1), 2 per card = 80 GiB | workers.per_gpu 2; launch only when memory.free ≥ 80 GiB |

- 1.0_A_calibrate_test (Builder A, 12-01 04:01–): IWIBench test-split calibration on GPU2, 4 children × 8.1 GiB measured (calibrate_and_split.py PER_GPU 4) = 33 GiB, inside the GPU2 row above; ends within minutes.
