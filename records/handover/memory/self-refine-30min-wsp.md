---
name: self-refine-30min-wsp
description: "FIRST (theo 12-03 05:0x): self-val+refine every 15 min by myself AND every hour by an independent agent; each one must include a real status assessment and analysis, not only checks"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-03T03:04:26.645Z
---

Self-validation and refinement of the research runs on two clocks (theo 12-03 12:1x, replacing the hourly independent cadence of 05:0x):
- **Every 15 minutes, by me** ("앞으로 self-val+refine 15분마다 self로 진행").
- **HARD (theo 12-03 13:0x, "15분·30분 점검 크론 절대로 하네스말고 hard하게 타이머/콜백 방식으로 항상"): NO harness crons for the 15/30-min checks (deleted fd77d701, c07fc71e).** Only background sleep timers whose completion notification is the callback: `sleep 840` (15-min self) and `sleep 1740` (30-min independent), re-armed FIRST thing on every firing. Check `ps aux | grep '[s]leep (840|1740)'` in every check that both are alive.
- **Resources are part of every check (theo 13:0x "리소스 풀로 사용하고 있는지 이거까지"):** read cs103 GPU1–4 (`scripts/cs103.sh gpus 2>&1` — the card lines go to stderr) + GPU5 (UUID query), MLML 4 cards, penguin; table in the record; fill any gap in that same check (agents do the practical work; total agents ≤5 incl. me).

- **Every 30 minutes, by a fresh independent agent** ("앞으로 self-val+refine 30분마다 독립에이전트로 진행"). Independent verification agents do not count toward the agent cap ([[agent-limit]]: "자가검증을 위한건 별개야").
- **Hard timers, no exceptions** ("이건 걍 완전히 하드하게 무조건 타이머로 제대로 돌아가게해야해"): background `sleep 840` (self) and `sleep 1740` (independent) timers re-armed at every firing, plus crons at :07/:22/:37/:52 and :26/:56. Never turn a timer off because a cron exists.
- **Scope of every check, as the baseline** (theo 12-03 12:2x "이것들이 기본이라는거야. 이거말고도 싹다 제대로확인해야해"): (1) 방향성, (2) 모든 게 제대로 도는지 — read live in that check, never carried over (I once wrote "MLML 4장 돈다" unchecked while it was 0/4), (3) 연구 퀄리티, (4) 문제 분석, (5) 현재 상황 분석, (6) ideation, (7) 실험 설계, (8) 실험 진행 — review and refine each, and check everything else too.
- **Each one must include a proper assessment of the current state and analysis** ("self-val+refine은 현재 현황파악및 분석도 제대로 해야해"): what is running where, what finished, what the new numbers say against the frontier, which of theo's directions moved and which did not.

Each check then covers: (1) do the running experiments answer the two axes (cost down, range up) directly, (2) are the baselines strong enough, (3) do the statistics carry the conclusion, (4) is any card spent on something useless, (5) were failing answers read directly and the cause narrowed, (6) are the resources used in full (cs103 GPU1–5 near 80 GiB each within the 86 GiB cap, MLML 4 cards, penguin), and it ends with a fix that actually raises performance, written to records before results, and a three-line report to theo.

**Why:** theo asked repeatedly "30분마다 self-val+refine 제대로 하고있는거 맞아? 지금도 바로해" and "왜 아무작업도안하고있어" when I ended turns only waiting for runs (12-03 04:4x–05:0x). He wants the check to be research validation with a real picture of the state, never an ops ping, and he never wants a turn that only waits.

**How to apply:**
- **The checks must fire on the clock whether I am mid-work or idle** (theo 12-03 05:2x, angry: "타이머로 제대로 진행해야지. 너가 돌아가고있든아니든다 제대로 되도록. 지금까지이런식이었어?"). Session crons fire only while I am idle, so a long working turn silently delays them. Mechanism that works in both states: one-shot background timers (`sleep 840; echo SELFVAL15_DUE …` and `sleep 3300; echo INDEP_SELFVAL_DUE …`, run_in_background) — their completion notification reaches me even in the middle of a turn. On each notification: do the check at once (or spawn the independent Fable agent), then re-arm the same timer immediately. Keep the crons as the second layer. After a context summary, re-arm both timers first.
- Session crons: 15-minute self check and hourly independent-agent check; re-create them when the session changes.
- Never end a turn just waiting for results: read partial results, diagnose failures, build the next experiment, fill idle cards.
- Name methods in plain words in every report ([[plain-words-no-jargon]]). Related: [[wsp-objective-cost-range]], [[verify-quick-overall]], [[gpu-busy-standard-wsp]].
