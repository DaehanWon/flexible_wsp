---
name: dashboard-first
description: Square_Attention — wire every new work item into the dashboard before building it, and show its lifecycle stage (준비 중 → 노트북 만드는 중 → 독립 검증 중 → 실행 대기 → 실행 중 → 완료)
metadata:
  type: feedback
---
Before writing a notebook, create its note, with frontmatter `status` set to planned or building, so that it appears on the dashboard right away. Make sure the dashboard can parse the new logs and results before launching. Update `status` at every stage: planned, building, verifying, verified, running, then a final status. Also check every turn that dashboard/status.json is fresh, by its file age, and that a single collector is running.

**Why:** On 2026-11-28 the new experiments (0.4, 1.0) never appeared. Their log formats differed, and the collector had been hung for 4 hours unnoticed. The user had already asked for this early in the morning: "노트북 만들기 전에 대시보드는 연동시켜야", "노트북 생성 중 이런 식으로 현재 상태를 말해줘야지", "새벽에 썼던 말 다시 해줘야 돼?".

**Automation (2026-11-28):** The collector now derives each stage from facts by itself: notebook present, `verify` rows in research_log (written with `scripts/note.sh verify ... <tag> pass|fail`), the notebook's mtime against the last pass, and the server runs, including `logs/nb_<tag>.out` for notebooks that have no per-run logs. Folders like `0.4_C_tie` group under `0.4_C`. A failed ssh keeps the last good list. The collector runs inside an auto-restart loop (scripts/dashboard.sh). The page shows a red '데이터 수집 멈춤' badge when the data is more than 90 s old. Never hand-edit status to fake progress; log verify results instead.

**Visual check is mandatory:** after ANY dashboard-related change, including new runs, new periods or collector edits, take a headless Chrome screenshot, which opens no window (`--headless=new --screenshot`), and LOOK at it before claiming it works. Data-file checks are not enough. On 2026-11-28 I said it worked from status.json, while the page showed every 0.4 candidate as '대기'.

**Atomic deploys:** the open tab auto-reloads when index.html changes. Always write to a tmp file, run `node --check` plus the render smoke test (all tabs and 0.4 modals, using live status.json), then `mv` it into place and take a screenshot. On 2026-11-28 a half-written file gave the user a blank page. The same goes for collect.sh: tmp file, `bash -n`, then mv. Every number shows its scope (task, state size, seeds) and its seed spread.

**Approved overview design (2026-11-28 15:10, user: "이런 식으로 대시보드를 만들어야지"):** commit d9e45e9 of dashboard/index.html. Do not regress it.
- Top: "한계별 현황" — one conclusion sentence, then five tiles (limitation, status chip, key number, one-line next step); the evidence opens on click. Source: notes/한계 현황.md.
- Right: "후보별 판정 · 기존보다 나아졌는가" — a table, one row per candidate: 달라진 것 / 판정 / 다음 버전에 가져갈 것 (note frontmatter gain_s, verdict, adopt_s). Candidates are NOT ranked against each other; research adopts improvements and merges them into the next version.
- Cards and the bottom table show the result as plain sentences (frontmatter headline), never lists of run names and numbers. Column names are written out in plain Korean, with one sentence explaining the task.
- Details only in the window that opens on click; no per-run lists.

**How to apply:** Note first, then notebook. Test the dashboard parsing before launch. Check status.json freshness each turn. Related: [[gpu-full-every-turn]], [[forest-not-local]].
