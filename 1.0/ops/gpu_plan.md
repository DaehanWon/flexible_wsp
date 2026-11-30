# GPU 계획 (지시 v2 4.3)

cs103의 GPU1~4에 무엇을, 얼마의 메모리로 올리는지 적는 표다. 올릴지는 카드의 남은 메모리(`memory.free`)로 정한다. 필요한 메모리는 모델 가중치 + KV 캐시 상한 + 여유 10%다. 한 카드에 편집자 서버와 대상 모델을 함께 올리면 둘의 상한 합이 카드의 90%(약 88,000 MiB)를 넘지 않게 한다. 계획을 바꿀 때마다 이 표를 고친다. 아직 정하지 않은 칸은 "–"다.

| 카드 | UUID 앞부분 | 종류 | 전체 메모리 | 남은 메모리 (잰 시각) | 올릴 것 | 필요한 메모리 (가중치 + KV 상한 + 10%) | 상한 설정 (`--gpu-memory-utilization` / `max_memory`) |
|---|---|---|---|---|---|---|---|
| GPU1 | GPU-50776127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 97.9 GiB (12-01 04:04 KST) | 1.0_A (Builder A): 1.0_A_smoke4 now (1–2 write_tool workers); then the 1.0_A reference lines, 2 workers. 1.0_B 점검 세션(Builder B)도 memory.free가 될 때 올라간다 | worker = build model fp32 + IWIBench target bf16; measured peak allocated 35.4 GiB (1.0_A_smoke1, oracle session) → planned 40 GiB per worker, 2 per card = 80 GiB. 1.0_B 세션 하나도 같은 40 GiB | workers.per_gpu 2 in configs/1_0_A.yaml; launch only when memory.free ≥ 80 GiB / 1.0_B 세션은 memory.free ≥ 40 GiB (configs/schedule.yaml) |
| GPU2 | GPU-37da427c | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 72.7 GiB (12-01 04:09 KST) | 1.0_B 점검(Builder B): 편집자 서버 Qwen3.5-0.8B, Qwen3.5-2B + 세션 프로세스 | 서버 0.12 + 0.15 × 카드 = 11.7 + 14.7 GiB; 세션 하나 32 GiB. 카드 합 88 GB 안 | `--gpu-memory-utilization 0.12 / 0.15`, `--max-num-seqs 64` |
| GPU3 | GPU-a7b392fa | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 68.5 GiB (12-01 04:09 KST) | 1.0_B 점검(Builder B): 편집자 서버 Qwen3.5-4B, gpt-oss-20b + 세션 프로세스 | 서버 0.22 + 0.30 × 카드 = 21.5 + 29.4 GiB; 세션 하나 32 GiB. 카드 합 88 GB 안 | `--gpu-memory-utilization 0.22 / 0.30`, `--max-num-seqs 64` |
| GPU4 | GPU-6c3df329 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 97.9 GiB (12-01 04:04 KST) | 지금: 1.0_B 점검(Builder B)의 편집자 서버 gpt-oss-120b 혼자(04:05부터, 점검 세션이 끝나면 내린다). 그 뒤: 1.0_A (Builder A) reference lines, 2 write_tool workers | 120b: 0.82 × 카드 = 80.3 GiB(가중치 65.9 GiB + KV; 0.79의 KV 4.82 GiB는 131072토큰 한 줄이 겨우 들어감; 나머지 17 GiB에는 세션 하나도 못 올라가 120b 세션의 대상은 다른 카드). 1.0_A: 40 GiB per worker, 2 per card = 80 GiB | `--gpu-memory-utilization 0.82`, `--max-num-seqs 64` / workers.per_gpu 2; launch only when memory.free ≥ 80 GiB |

- 1.0_A_calibrate_test (Builder A, 12-01 04:01–): IWIBench test-split calibration on GPU2, 4 children × 8.1 GiB measured (calibrate_and_split.py PER_GPU 4) = 33 GiB, inside the GPU2 row above; ends within minutes.
