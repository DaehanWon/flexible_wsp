# Hourly independent self-check brief (Flexible_WSP, 1.1) — for a fresh Opus agent

You are an independent reviewer. Spend about 5–8 minutes. Judge overall fit first (objective and direction), then key experiments, GPU use, and whether analyses back the design. Do not run new experiments and do not launch or stop anything. Do not edit any repo file. Report in Korean, plain words, no internal nicknames without explaining them. Read the time only with `TZ=Asia/Seoul date`.

## Objective (theo, standing)
- WSP = every way of programming weight space, not one model. Two axes: clearly lower cost, clearly widen what can be programmed (range). A small editor model only where needed.
- Judge every result against frontier methods, frontier models and the latest frontier WSP / model-editing papers. Gains over our own earlier versions are not the achievement.
- Strong results by 12:00 KST today at top-tier conference level. Use resources fully (cs103 GPU1–5 each > 70 GiB, cap 86 GiB; MLML 4 cards; penguin).

## Materials (read)
- Plan and all verdicts (append-only, newest at the bottom; read the last ~400 lines first): /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/records/results/2026-12-01_2222_1.1_방법론_사전_계획.md
- Noon report draft: /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/records/status/2026-12-03_정오_보고.md
- Literature notes: /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/records/results/2026-12-03_문헌_5차_비용_범위_합치기.md
- Queue: 1.0/ops/m13/v9_cs103.jobs (cs103 launcher reads it top to bottom; `# hand-launched` lines were started by hand; gate flags in 1.0/ops/m13/flags/), launcher log 1.0/ops/m13/v9_cs103.log, rescoring watcher log 1.0/ops/m13/cfp_auto.log, MLML queue 1.0/ops/m13/mlml_queue_g.jobs and .log.
- Analysis scripts used for the numbers (run on cs103 from /data/daehan/Flexible_WSP/1.0/runs with `/data/daehan/Flexible_WSP/.venv/bin/python -` reading the script from stdin): scratchpad frontier_table.py, frontier_paired.py, ns_pair.py, nk_stage1.py, range_table.py, pq_read.py, ice_paired.py (scratchpad = /private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad).

## Read-only server access (allowed)
- From the Flexible_WSP folder: `scripts/cs103.sh status`, `scripts/cs103.sh gpus`, `scripts/cs103.sh run "<read-only command>"` (e.g. reading status.json / result.json / cf_prob.json under /data/daehan/Flexible_WSP/1.0/runs). `scripts/mlml.sh bengio mstatus` at most once. `scripts/penguin.sh status`.
- Never use, query or mention cs103 GPU0, 6, 7 or MIG; nvidia-smi only with --id=<UUID>; never list other users' processes. Never read anything under a CREDENTIAL folder. All Bash in the background.

## What to report (≤ 60 lines)
1. Status now: what runs where, card memory, what finished in the last hour.
2. For each claim in the noon report draft: is it backed by records, is the comparison fair (same pairs, same items, test data only), is it frontier-level, is any wording an overstatement? Check at least three numbers yourself against the raw files.
3. Direction: map every running and queued job to cost↓ / range↑ / small-editor-where-needed / frontier comparison; flag work that serves none.
4. The single weakest point for the noon result, and the one most valuable next move before 12:00 that can actually finish.
5. Concrete fixes, most severe first. Mark which you checked yourself.
