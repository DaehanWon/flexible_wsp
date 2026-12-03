---
name: wsp-dashboard-owner
description: "Flexible_WSP dashboard has ONE dedicated owner session (since theo 12-01 19:5x); it keeps https://dash-wsp.prefrontalpenguin.com live and makes it easy, intuitive, uncluttered, clean and abstract"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 3fc551f6-dc90-4fb9-b4e6-eb80570d8d18
  modified: 2026-12-01T16:39:17.046Z
---

theo, 2026-12-01 19:5x KST, to the session that also runs their server status page: "너가 이제 wsp 대시보드 전담해서 실시간으로 띄워줘 https://dash-wsp.prefrontalpenguin.com/#compare", with a handoff (roles: research main = analysis and records/, ops = GPUs, queues, hourly commits, dashboard owner = everything in `1.0/dashboard/` from data to publish, plus the public URL). Minutes later: "상대가 잘알아들을수있게 쉽고 직관적이며 난잡하지 않고 깔끔하고 abstract하게."

**Why:** the dashboard kept going stale or failing checks while the research and ops agents also had to keep it alive; theo split it off to one owner. The second sentence is the standard the page is judged by: a reader without context understands it at a glance.

**How to apply:**
- Only the dashboard owner touches `1.0/dashboard/` code and publishing; research and ops sessions still follow [[records-not-dashboard-wsp]].
- The owner does not start or stop runs, and does not edit `1.0/configs/`, `1.0/tools/`, `1.0/prereg/` or `records/`. A missing number goes as one line into `Flexible_WSP/records/dashboard_requests.md`.
- Keep the publish pipeline green (watch.py every 180 s: build_data, render, check_dashboard, publish). A failing check is the first thing to fix.
- Every screen change aims at easy, intuitive, uncluttered, clean, abstract: short labels and numbers first, explanations folded away ([[dashboard-main-abstract]], [[explain-for-reader]]). Look at the headless screenshots myself after each change.
- Must run with nobody watching (theo 12-02 01:3x): launchd agent `com.flexiblewsp.dashboard` runs `scripts/dashboard_keepalive.sh` (every 60 s restarts watch loop, dash_server 8767, gate 8771, tunnel; caffeinate). Log `1.0/ops/keepalive.log`. After a reboot it comes back by itself; check that log first when the page is stale.
- Next asked and not yet done: rebuild the page in the style of https://minjunjee.com/dashboard/cMeMo/ (theo 12-02: "이런식으로 확실하게 intuitive하게 걍 그대로해"): tabs 한눈에 + one per experiment; question, example box, 같은 조건, result bars (ours accent), table with (ours)/(paper) tags and cost column, 판정 with pre-set criteria, 읽는 법. Also show the 1.1_* runs.
- Commits start with `dashboard: ...`; never include theo's status page files (`1.0/status/`, `scripts/status_page.sh`, `scripts/penguin.sh`, `.gitignore`).
