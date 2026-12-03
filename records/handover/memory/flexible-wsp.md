---
name: flexible-wsp
description: "Flexible_WSP: since 2026-12-01 03:2x follow ONLY the 1.0 directive v2 (1.0/directive_v2.md): small editor vs Gemma 3 4B, cost ledger, strict dashboard; cs103 GPU1–4; deadline Sat 12-05 KST"
metadata:
  node_type: memory
  type: project
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-11-30T18:20:24.539Z
---

**Governing rule (theo, 2026-12-01 ~03:15 KST, pasted "Flexible WSP 1.0 시작 지시 (v2)").** The verbatim file `Flexible_WSP/1.0/directive_v2.md` replaces EVERY earlier WSP instruction, and overrides any memory that conflicts with it for this project. Overridden: notebook-only/no-.py, copy-SA-dashboard, the review-every-notebook loop, the 0.2_J interface ladder, the old audit cron wording, and the 12-01 02:4x priorities (0.2_M sweep, reduced 0.2_J). theo added: "제대로 하나하나 완벽하게 하나하나 제대로 읽고 진행해". So read each section fully and do exactly what is written. If something can't be done as written, don't improvise; tell theo in one line.

Key points (read the file itself before acting):
- **Question.** Can an editor SMALLER than the target (Gemma 3 4B IT) insert a new behaviour, holding a structured write tool? The tool is a conditional rank-1 edit: the editor picks an instruction sentence, a firing position from a fixed grammar, a strength from 8 candidates, and stacks up to 4 edits. Editors: Qwen3.5-0.8B/2B/4B, gpt-oss-20b/120b.
- **Role.** Run experiments, compute analyses, keep the dashboard exactly equal to reality. Write no unrequested documents. theo owns the timeline. Deadline Sat 2026-12-05 KST.
- **Order (§13).**
  1. init
  2. run.py, ledger, watch.py, gpu_plan
  3. dashboard skeleton (send theo the link)
  4. model downloads
  5. question pool and pair list
  6. tools
  7. 1.0_A
  8. smoke runs n=2
  9. prereg criteria and ONE independent review
  10. 1.0_B + 1.0_C
  11. analyses
  12. 1.0_D
- **Cost ledger.** `1.0/cost/ledger.jsonl` records every run, including failed and smoke runs. 0.x used 27.6 GPU-h (`archive/0.x/cost_final.jsonl`).
- **Dashboard.** Pipeline: data.json → render → check_dashboard (Playwright) → publish to the ONE existing public URL, https://dash-wsp.prefrontalpenguin.com. That URL is the Cloudflare tunnel + gate on this Mac, which proxies 127.0.0.1:8767. The watch daemon republishes every 5 min. Use the exact CSS from the directive's appendix A.

Unchanged infra/safety (not in the directive):
- **cs103 GPUs.** GPU1–4 only: GPU1 GPU-50776127…, GPU2 GPU-37da427c…, GPU3 GPU-a7b392fa…, GPU4 GPU-6c3df329… (full UUIDs in scripts/cs103.sh). Never GPU0, GPU5–7 or MIG.
- **Cards (theo 12-01 03:4x).** cs103 GPU1–4 + penguin fully; MLML at most 4 cards (the cap is MLML only), never lecun. penguin: only ~/Flexible_WSP, 115 GiB, 95 °C guard.
- **Credentials and processes.** Never read CREDENTIAL/DONOTREAD. Kill only our own processes, by PID.
- **Boundaries.** No model code on the Mac. Never touch other projects.
- **Hugging Face.** The HF login exists only on cs103, and Gemma is gated.

0.x is frozen in archive/0.x: freeze commit b8c81e8, move commit 577ed04. Repo: github.com/DaehanWon/flexible_wsp.
