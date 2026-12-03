---
name: audit-every-15min
description: Square_Attention — run an independent audit of the main session every 15 minutes (direction, every piece of feedback, dashboard, resources); deadline 2026-11-29 10:00 KST for all five limits
metadata:
  type: feedback
---

User, 2026-11-29 about 01:10: "너가 시간이 갈수록 까먹고 점점 이상하게 나아갈 때가 많아. 그러니까 계속 독립검증시켜. 너가 지금 하고 있는 방향이 맞는지, 내가 지금 모든 피드백 다 다시 하나하나 보면서 잘못된 게 있는지 … 대시보드든 전반적인 거든 다 하나씩 보면서 바로 잡아내. (15분마다) 그거를 꼭 진행시켜. 무조건." Same message: deadline 오전 10시 (2026-11-29 10:00 KST) to have all five limits solved decisively; nothing idle (GPUs, CPUs); answer the user at once whenever they speak.

**Why:** over a long session I drift: I forget standing rules (figures in detail views, abstract main screen, sync), relay agents instead of judging, and let things wait.

**How to apply:** keep a recurring 15-minute job (CronCreate "*/15 * * * *", session-only: re-create it at the start of every session and after any restart) that spawns a fresh independent auditor with the brief in the repo at scripts/audit15_brief.md (feedback memory one by one, direction vs the period plan and the deadline, resources, dashboard vs server truth, broken promises). When its report arrives, fix its top items myself at once and tell the user briefly what was wrong and what I fixed. Do not skip a round because I am busy. Related: [[main-does-analysis]], [[direction-verification]], [[dashboard-verified-single-source]].

**Update, user 2026-11-29 about 02:04 (verbatim):** "15분마다 독립 검증하는 에이전트는 주는 피드백은 너도 받고 다른 그거 전담 에이전트를 사용해. 걔가 시킨 거 바로 고치도록 하는 에이전트 만들어. 물론 그것도 그 피드백 먼저 확인한 다음에 고쳐야 되겠지만 이거 정말 당연한 거야."
**How to apply:** every audit report gets a dedicated fixer agent ("[Opus] 점검 지적 고치기 HH:MM") right away. It checks each finding against the primary state first, fixes the valid ones within its scope (notes, log, figures, dashboard data/collector, docs), and lists server actions for main with exact commands. Main reads the audit report too, does the server actions and direction decisions at once, and the next audit checks the fixes. Session crons fire only when main is idle, so main launches the audit itself when 15 minutes have passed.
