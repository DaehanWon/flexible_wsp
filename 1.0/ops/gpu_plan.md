# GPU 계획 (지시 v2 4.3)

cs103의 GPU1~4에 무엇을, 얼마의 메모리로 올리는지 적는 표다. 올릴지는 카드의 남은 메모리(`memory.free`)로 정한다. 필요한 메모리는 모델 가중치 + KV 캐시 상한 + 여유 10%다. 한 카드에 편집자 서버와 대상 모델을 함께 올리면 둘의 상한 합이 카드의 90%(약 88,000 MiB)를 넘지 않게 한다. 계획을 바꿀 때마다 이 표를 고친다. 아직 정하지 않은 칸은 "–"다.

| 카드 | UUID 앞부분 | 종류 | 전체 메모리 | 남은 메모리 (잰 시각) | 올릴 것 | 필요한 메모리 (가중치 + KV 상한 + 10%) | 상한 설정 (`--gpu-memory-utilization` / `max_memory`) |
|---|---|---|---|---|---|---|---|
| GPU1 | GPU-50776127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 95.6 GiB (12-01 03:38 KST) | 1.0_check_toolcall_qwen_small: Qwen3.5-0.8B → 2B 차례로 vLLM | 약 29 GiB (0.30 × 카드) | `--gpu-memory-utilization 0.30` |
| GPU2 | GPU-37da427c | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 95.6 GiB (12-01 03:38 KST) | 1.0_check_toolcall_qwen4b: Qwen3.5-4B vLLM | 약 33 GiB | `--gpu-memory-utilization 0.35` |
| GPU3 | GPU-a7b392fa | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 95.6 GiB (12-01 03:38 KST) | 1.0_check_toolcall_qwen_think: Qwen3.5-0.8B → 2B (생각 켬) 차례로 vLLM | 약 29 GiB | `--gpu-memory-utilization 0.30` |
| GPU4 | GPU-6c3df329 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 97,887 MiB | 95.6 GiB (12-01 03:38 KST) | 1.0_check_toolcall_oss120b: gpt-oss-120b vLLM + 대상 Gemma 3 4B IT(HF) 함께 | 약 75.5 + 10 = 85.5 GiB (카드의 89%; 0.72에서는 가중치 65.9 GiB + 활성값 뒤 KV −1.8 GiB로 실패) | `0.79` / `max_memory 10GiB` |
