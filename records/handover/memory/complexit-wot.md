---
name: complexit-wot
description: "ComplexiT_WoT (theo 후보 1): ALL STOPPED 12-01 02:45 by the user; server folders deleted after verified archive (server_archive/); was bengio ≤2 + cs103 GPU1·2; repo DaehanWon/compexliT_WoT"
metadata:
  node_type: memory
  type: project
  originSessionId: e27ce94d-5cb0-4223-b78f-8eb4d5d40d50
  modified: 2026-11-30T16:20:40.011Z
---

**STOPPED 2026-12-01 02:4x KST (user: "WT 정리해줘 … 실행 중인 것들은 싹 다 올스탑 … 확실하게 검증까지 한 다음에 삭제").** All 4 GPU jobs stopped, crons/agents/collector/dashboard (8768, 8772, tunnel cwot-dashboard) stopped. Server code·logs·data·runs (+cs103 scripts) pulled to ComplexiT_WoT/server_archive/{bengio,cs103}/ (git-ignored), per-dir file counts + sha256 manifests matched, then ONLY /work/daehan/ComplexiT_WoT (bengio) and /data/daehan/ComplexiT_WoT (cs103) were deleted; models/tmp/.venv/hf_home not kept (regenerable). Note: scripts/cs103.sh recreates its folder (MKD) on every call — don't call it unless resuming. Resume only on the user's word; GPU rules below then need re-confirming.

User (2026-11-30 21:4x–22:0x KST): "complexwot진행해", "mlml gpu 쓰면돼", "MLML GPU … 최대 4개 … 너 2개 써" (this project ≤ 2 GPUs, account ≤ 4), repo "https://github.com/DaehanWon/compexliT_WoT" (note the spelling), "커밋이나 푸시 … 앞으로 이 레포에서".

**GPU update 2026-12-01 01:2x KST (supersedes the old "never cs103"):** the user said "내가 CS103 GPU 12를 쓰라고 했는데 벤지오만 … 당장 제대로 하라" → this project ALSO uses cs103 GPU 1 and GPU 2 (0-based; UUIDs GPU-50776127…, GPU-37da427c…; both empty at 01:2x) via ComplexiT_WoT/scripts/cs103.sh, folder /data/daehan/ComplexiT_WoT, plus MLML bengio 2 cards. And "라쿤은 사용하지 마. MLML에서" → never use MLML lecun. Same cards are recorded as toy-neo's in [[toy-neo-gpus]]; the user's latest word wins for this project — if toy-neo jobs appear on them, never touch those processes, tell the user.
**Why:** the user was angry that only bengio ran while the cs103 cards sat idle ("몇 억을 날린 거야").
**How to apply:** keep all 4 cards (bengio ×2, cs103 #1·#2) busy at all times; cs103 rules from [[cs103-rules]] (query only those UUIDs, no process listing, no other GPU mentioned).

- Server: bengio (A6000 48GB; hinton/lecun were full at 21:5x), folder /work/daehan/ComplexiT_WoT, venv there (vllm 0.34.0, torch 2.14+cu130, transformers 5.22). Everything via ComplexiT_WoT/scripts/mlml.sh (Slurm nb jobs named cwot_<A.B_C>, 2/4 GPU guards, squeue ≤ 1/min, HF_HUB_OFFLINE=1 in jobs).
- Old minjunjee clone and old .py code moved to ComplexiT_WoT/legacy_1116/ (git-ignored); prior results copied into notes/0.0/.
- Proposal source: Google Drive "후보 1 표 v3" (saved verbatim as notes/연구 제안 (theo 후보 1).md); the README's artifact link 8EESDJcf1moq5oDsSRWrbS is not readable.
- Dashboard: localhost:8768, gate 8772, tunnel cwot-dashboard → dash-cwot.prefrontalpenguin.com (user runs the cloudflared commands; password via scripts/dashboard_public.sh password).
- Research frame (23:0x, after an independent objective audit at the user's demand "오브젝티브 제대로 확인 … 독립검증"): root problem = stopping is decoupled from "answer settled". Goal = find, by the proposal's CAUSAL criterion ("ablating it leaves the answer unchanged"), the weight components that keep thinking going after the answer settles; edit only them without training; accuracy non-inferior to the strongest training-free edit (sorted edit 2611.21432, re-measured on our items; paired diff 95% CI lower bound > −2%p) while post-settlement thinking tokens drop ≥50%; beat budget forcing, always-push and Steer2Edit-style edits; two models. Token-count/early-exit framing was WRONG (proposal makes length auxiliary; field crowded; decode-time stop NEAT/DEER would dominate). Core experiment 0.1_G (attribution-patching ablation screen + real ablation check). Novelty threats: Halt Vector 2608.28859, NEAT 2602.02010, Steer2Edit 2602.09870, SWEET 2611.10974.

Related: [[agent-limit]], [[background-by-default]], [[mlml-servers]], [[compare-vs-existing]].
