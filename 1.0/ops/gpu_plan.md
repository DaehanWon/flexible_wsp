# GPU 계획 (지시 v2 4.3)

cs103의 GPU1~4에 무엇을, 얼마의 메모리로 올리는지 적는 표다. 올릴지는 카드의 남은 메모리(`memory.free`)로 정한다. 필요한 메모리는 모델 가중치 + KV 캐시 상한 + 여유 10%다. 한 카드에 편집자 서버와 대상 모델을 함께 올리면 둘의 상한 합이 카드의 90%(약 88,000 MiB)를 넘지 않게 한다. 계획을 바꿀 때마다 이 표를 고친다. 아직 정하지 않은 칸은 "–"다.

| 카드 | UUID 앞부분 | 종류 | 전체 메모리 | 남은 메모리 (잰 시각) | 올릴 것 | 필요한 메모리 (가중치 + KV 상한 + 10%) | 상한 설정 (`--gpu-memory-utilization` / `max_memory`) |
|---|---|---|---|---|---|---|---|
| GPU1 | GPU-50776127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 95.6 GiB (12-01 03:38 KST) | 1.0_check_toolcall_qwen_small: Qwen3.5-0.8B → 2B 차례로 vLLM | 약 29 GiB (0.30 × 카드) | `--gpu-memory-utilization 0.30` |
| GPU2 | GPU-37da427c | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 97.9 GiB (12-01 04:01 KST) | 1.0_B 점검 실행(Builder B): 편집자 서버 Qwen3.5-0.8B/2B/4B, gpt-oss-20b를 차례로(1.0_smoke*_server_*) + 세션 프로세스(대상, write_tool.Models) | 서버: 0.12/0.12/0.18/0.30 × 카드 = 11.7/11.7/17.6/29.4 GiB; 세션 하나 32 GiB(1.0_A_smoke1에서 잰 최대 27.7 GiB + 10%). 카드의 90% 안에서만 올린다 | `--gpu-memory-utilization` 위 값 (configs/editors.yaml) / 세션은 memory.free ≥ 32 GiB일 때만 |
| GPU3 | GPU-a7b392fa | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 97.9 GiB (12-01 04:01 KST) | 1.0_B 점검 실행(Builder B): 편집자 서버 gpt-oss-120b 혼자 (대상 세션은 다른 카드) | 0.88 × 카드 = 84.1 GiB (가중치 65.9 GiB + KV). 0.79로는 카드에 13.3 GiB만 남아 세션 하나(27.7 GiB)도 못 올라간다 | `--gpu-memory-utilization 0.88` |
| GPU4 | GPU-6c3df329 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 95.6 GiB (12-01 03:38 KST) | – (120b + 대상 점검 03:43 끝: 함께 올라감, 대상 최대 8.05 GiB, 카드 남은 13.3 GiB) | 약 75.5 + 10 = 85.5 GiB (카드의 89%; 0.72에서는 가중치 65.9 GiB + 활성값 뒤 KV −1.8 GiB로 실패) | `0.79` / `max_memory 10GiB` |
