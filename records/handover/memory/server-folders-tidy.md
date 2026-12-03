---
name: server-folders-tidy
description: "On every server, one folder per project, and everything that project writes stays inside it, neatly organized — always (no scattering into shared tmp)"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-11-30T11:33:56.910Z
---

On each server, make one folder per project (cs103 `/data/daehan/<project>`, penguin `~/<project>`, MLML `/work/daehan/<project>`) and keep every file that project writes inside it, in a clear layout (code/, runs/<notebook>/, results/, ckpt/, logs/, tmp/, .venv). Do not drop project files into shared places like `/data/daehan/tmp` (Square_Attention scattered nbrun conversions, queues and watchers there; the user disliked that mess). Shared caches that are not project data (e.g. `/data/daehan/hf_home` model weights) may stay shared.

**Why:** user 2026-11-30 20:3x, right after the Square_Attention server folders were wiped: "서버각각에는 각 폴더 만들어서 제대로 정돈되게 써야해 항상제대로".
**How to apply:** set TMPDIR, caches and run outputs to paths under the project folder; one subfolder per notebook run; clean up a run's temp files when it ends. Related: [[no-script-sprawl]], [[flexible-wsp]].
