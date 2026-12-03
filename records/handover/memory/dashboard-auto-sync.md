---
name: dashboard-auto-sync
description: "ALL projects: results/status reach the dashboard only by script, never by hand; notebooks write record+figs per stage; collector pulls every server; analyses are notebooks; 10-min audit agent"
metadata:
  node_type: memory
  type: feedback
  originSessionId: e27ce94d-5cb0-4223-b78f-8eb4d5d40d50
  modified: 2026-11-30T16:29:51.891Z
---

Every dashboard element must update automatically from the runs. Never copy figures, write record.json, or grade outputs by hand / with one-off commands.

**Why:** user 2026-12-01 01:3x KST (ComplexiT_WoT), after seeing an empty leaderboard for hours: "너가 직접 수동으로 하면 안 된다니까. 절대로. 알아서 스크립트적으로 결과 나오고 … 대시보드에 있는 모든 요소가 알아서 반영이 되게", "시스템적으로 난리 난 거 2시까지 확실하게 고쳐놔", and "10분마다 에이전트 타이머 걸어서 전반적인 감사".

**How to apply:**
- Notebooks write `record.json` (status running, rows so far) and `figs/<version>_*.png` after EVERY stage, not only at the end; baselines appear on the leaderboard as soon as their generations are graded.
- The collector pulls record/progress/figs from every server in use (bengio, cs103) on its own cycle; figures land where notes reference them.
- Any analysis (grading, loop stats, upper bounds) is a notebook run on the server, with its own record and figures.
- Keep a recurring 10-minute independent audit (CronCreate → fresh agent following notes/운영/10분 감사 지침.md): GPUs busy, no dead runs, results visible, measurements sane, research moving.
- Also: research is never one experiment then wait — keep ≥3 lines moving and analyze existing data while GPUs run. Related: [[dashboard-first]], [[dashboard-verified-single-source]], [[never-idle]], [[audit-every-15min]].
