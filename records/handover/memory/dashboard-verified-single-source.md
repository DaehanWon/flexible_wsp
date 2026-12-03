---
name: dashboard-verified-single-source
description: Square_Attention dashboard — every panel must render from one per-candidate state; dashboard changes are deployed after my own test, then independently verified and fixed until they pass; check all panels myself whenever a new kind of candidate appears
metadata:
  type: feedback
---

Two rules for the Square_Attention dashboard (dashboard/index.html, dashboard/collect.sh), from the user on 2026-11-28 evening:

1. Do not patch panels one at a time. Every panel (summary card, verdict table, performance table, limit tiles, period tabs, detail windows, figures) must be computed from one per-candidate state derived from run records and notes, so panels cannot disagree and nothing depends on me editing it ("수정을 하나하나 하지 말라고 … 하나하나 다 동기화되게 제대로 맞춰놓으라고").
2. Dashboard code is code, and it gets an independent verification, but the order is: deploy first (after my own test passes), then independent verification of the deployed page, then keep fixing and redeploying until the verification passes. Minutes later the same evening the user corrected me when I had told the agent to hold the fix back until it was verified while the live page was still wrong ("먼저 바로 반영해 놓은 다음에 … 반영한 다음에 끝이 아니라 반영한 다음에 독립검증한 다음에 … 안 됐으면 계속 픽스를 하고"). This order is for the dashboard, where a wrong page is already in front of the user; notebooks keep verification before launch ([[workflow-strict]]).

**Why:** When period 0.6 added new kinds of candidates (cost-only notebooks, small-LM ablations with new row names), the old performance table and summary card kept their own status logic and showed a finished, rejected candidate as "learning" with "not applicable" cells, and mixed one candidate's number with another's label. I had deployed about ten small patches that day after only my own test, and had not looked at the whole page after adding the first 0.6 candidate. The user found it.

**How to apply:** After the first candidate of a new period or kind appears, take screenshots of the overview, the period tab and a detail window (desktop and phone) and read them before doing anything else. Keep a consistency test that fails when two panels show a different stage or number for the same candidate. Route every dashboard change through build to .tmp, test, deploy, independent verification, fix loop ([[dashboard-first]], [[independent-verification]]).
