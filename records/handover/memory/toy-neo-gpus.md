---
name: toy-neo-gpus
description: toy-neo runs only on cs103 GPU 1 and GPU 2 (0-based) since 2026-11-30 20:2x; SA venv read-only + toy-neo/pylib; /data nearly full
metadata:
  node_type: memory
  type: project
  originSessionId: 1ab7483f-a6a6-4cec-901c-209615397be7
  modified: 2026-11-30T11:25:14.569Z
---

toy-neo (Introduction_LLM/toy-neo) uses cs103 GPU1 (GPU-50776127-27b1-9aa1-3419-85b292da4f04) and GPU2 (GPU-37da427c-e23c-7d0f-9283-075083ce9ac9) only. toy-neo/scripts/cs103.sh allows just these two, blocks nvidia-smi without --id and process listing; gpu_grant.txt (git-ignored) holds the two lines the notebook guard needs. Python: Square_Attention's venv used read-only (never pip install into it); toy-neo packages (h5py) in /data/daehan/toy-neo/pylib via PYTHONPATH. cs103 /data had ~11 GiB free at 20:24 — keep data/ckpt small, df before writes.

**Why:** user 2026-11-30 20:2x "진행해줘 1,2번 (0번부터 시작한 인덱싱에서) 만써", after the Square_Attention system handover (notes/인수인계/2026-11-30 시스템 운영 인계).
**How to apply:** every toy-neo GPU job on cs103 → GPU1/GPU2 only; never 0, never 5–7. Related: [[cs103-rules]], [[mlml-servers]], [[oom-zero-tolerance]].
