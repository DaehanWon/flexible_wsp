---
name: no-script-sprawl
description: "ALL projects (Square_Attention, Flexible_WSP, …): notebook is the unit of work; .py file sprawl absolutely forbidden; no shared code modules; every experiment notebook self-contained"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-11-30T11:33:52.518Z
---

Never create shared code modules/packages for experiments. Each experiment is one notebook containing all code it needs (data, model, training, evaluation, analysis); notebooks must run independently and not import each other or any repo .py. Duplicated code across notebooks is fine. Notebooks run on the server by executing the notebook itself (or a mechanical conversion kept outside the repo, e.g. Square_Attention's scripts/nbrun.sh). Only server-ops/logging shell scripts live in scripts/.

**Why:** 2026-11-28 the user first objected to ~30 scattered .py files, then strongly to the shared `sqattn` package I made ("공유되는 모듈 자체를 만들지 말라니까"): editing a shared module to try an idea silently changes every experiment. 2026-11-30 20:3x, at the start of Flexible_WSP, repeated for every project: "노트북 단위로 / .py 파일 남발 절대금지".
**How to apply:** to try a variant, copy the closest notebook and edit its code cells. No helper .py, no one-off .py on the server either (no `offline_queue.py`, `newest_term.py`-style files); if logic is needed, it goes in the notebook. Be fast; don't over-engineer. Related: [[server-folders-tidy]], [[background-by-default]], [[research-log-always]].
