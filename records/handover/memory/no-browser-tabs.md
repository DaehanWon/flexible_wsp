---
name: no-browser-tabs
description: Never open browser tabs (dashboard or anything else); the user already keeps the dashboard open in Chrome
metadata:
  type: feedback
---
Never open browser tabs or windows, for the dashboard (localhost:8765) or for anything else. The user already has the dashboard open in Chrome. It refreshes itself every 15 s and reloads when index.html changes.

**Why:** The user complained that many tabs had piled up: "계속 열지 말라고 턴마다".

**How to apply:**
- No `open http://...`, no browser automation that creates tabs.
- If a screenshot is truly needed for UI self-refinement, use a headless capture that opens no window.
