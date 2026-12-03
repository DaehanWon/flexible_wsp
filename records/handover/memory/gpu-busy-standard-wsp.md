---
name: gpu-busy-standard-wsp
description: "Flexible_WSP (theo 2026-12-01 17:0x): a cs103 card with memory <= 70 GiB counts as IDLE; utilization must be >= 90%; cap 90% (~86 GiB) and zero OOM still hold"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-01T08:01:58.727Z
---

On cs103 every card must hold more than 70 GiB and run at 90% utilization or more. A card at 70 GiB or below counts as idle even when it is computing. The 90% memory cap (about 86 GiB of 95.6) and zero OOM stay, so the target band per card is 70 to 86 GiB.

**Why:** theo was angry about idle GPUs all afternoon on 12-01. He said "mem으로 cs103은 각각 70이하이면 노는걸로쳐. 사용률은 당연히 90퍼 이상으로".

**How to apply:**
- Judge every GPU check against this band, not against "something is running".
- Pack each card with a mix of work. Agentic B·C sessions mostly wait on the editor, so they give low utilization. Compute-bound A reference workers or diagnostics give high utilization.
- Never let two launchers race for the same free memory: pin one side and reserve its peak memory in the other.
- Related: [[gpu-full-every-turn]], [[flexible-wsp]].
