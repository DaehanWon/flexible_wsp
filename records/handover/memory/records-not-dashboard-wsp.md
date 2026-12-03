---
name: records-not-dashboard-wsp
description: "Flexible_WSP (theo 12-01 18:0x): never touch the dashboard again; always keep tidy records in the local folder Flexible_WSP/records/ (overrides all dashboard memories for WSP)"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-01T10:56:15.938Z
---

Do not touch the dashboard anymore. That covers its code, publishing, and screenshot checks, and the ops agent too. Instead, always keep neat, organized records in the local folder `Flexible_WSP/records/`:
- `README.md`: what each file holds.
- `status/<date>_<HHMM>.md`: GPU, run, and progress snapshots.
- `results/`: numbers, analyses, and interpretation.
- `decisions.md`: what was decided and why.
- `ops/<date>.md`: the ops agent's event log.

**Why:** theo, 12-01 18:0x: "너 이제 대시보드는 만지지 말고 로컬 폴더에 정돈되게 잘 기록해 놔 항상". The dashboard churn kept consuming effort.

**How to apply:**
- Since 12-01 19:5x one dedicated session owns the dashboard ([[wsp-dashboard-owner]]); this rule binds the research main and the ops agent, not that owner.
- For WSP, this overrides [[dashboard-first]], [[dashboard-verified-single-source]], [[dashboard-auto-sync]], [[dashboard-auto-from-records]], [[dashboard-main-abstract]], and the dashboard parts of [[audit-every-10min-wsp]].
- Write every result, decision, and status into records/ as it happens.
- Commit records/ with the hourly commits.
- research_log.csv stays the append-only log.
