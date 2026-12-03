---
name: dashboard-auto-from-records
description: "ALL projects — dashboard status, verdicts and numbers must flow automatically from run state + record.json; never hand-edit note status or tables to sync; verdicts are adopted/partial/rejected only"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-11-30T16:29:58.829Z
---

User 2026-12-01 01:4x (Flexible_WSP): "모든 게 다 … 내가 시켜서 동기화 되게 하면 안 된다 … 너가 직접 수동으로 하면 안 된다. 절대로. 알아서 스크립트적으로 결과 나오고 … 상태가 대시보드에 있는 모든 요소에 알아서 반영이 되게 돼야 된다." Same night: "실패가 뭐야? … 오르면 오르고 잘못된 거면 기각 … 고친 버전은 0.2에서 내야지."

**Why:** I was hand-editing note frontmatter `status:`, HOME tables and result lines to match reality. They drifted, and the dashboard showed stale or wrong states.

**How to apply:**
- Pipeline only: notebook → `record.json` (with `verdict_label` adopted|partial|rejected, `headline`, rows) and `progress.json` → collector → every dashboard panel.
- Status is derived:
  - alive → 실행 중;
  - dead without a record → 멈춤 (an incident: fix and rerun);
  - record with a verdict → 채택 / 일부 채택 / 기각;
  - record without a verdict → 분석 중.
  The note `status:` is used only before a run exists.
- No "실패·고치는 중" state. A candidate that misses its bar is rejected and closed. A fixed method is a new candidate in the next period.
- Never put statuses or result numbers by hand in HOME or plan tables. Notes hold design and analysis.
- The collector runs a self-check and shows a "동기화 오류" pill on any mismatch.

Related: [[dashboard-verified-single-source]], [[audit-every-10min-wsp]], [[limit-panel-standard-record]].
