---
name: korean-primary
description: "HARD: every user-facing line in Korean — final replies AND short mid-turn status lines; explanations self-contained for readers without context"
metadata:
  node_type: memory
  type: user
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-11-30T23:16:49.922Z
---

The user wants Korean as the primary language for replies and documents. This covers EVERY line the user sees: final answers, the one-line status updates between tool calls, and text after a context summary. Only code, commands, identifiers and quoted model output stay as they are. Writing for others must be fluent and self-contained: explain every concept before using it, avoid pointing readers to other files/sections, so a reader without context can discuss engineering choices right away.

**Why:** theo corrected this twice on 2026-12-01 ("primary lang 한국어로", then "한국어로 프라이머리 랭귀지 한국어라고 했잖아") after several replies and status lines went out in English, especially right after a context summary.

**How to apply:** before sending any text, check it is Korean. After a context compaction, the first reply is the most likely to slip into English — check it twice. Related: [[research-log-always]], [[requests-on-dashboard]].

**Recurring lapse (12-01 07:4x–08:1x, same session):** five closing reports of short wake turns went out in English after long tool-heavy turns (status tables, "Next:" lines). The slip happens in the FINAL message of a turn, when the preceding tool output and agent reports were English. Rule: the last message of every turn is written in Korean from its first word; if it starts in English, rewrite it before sending. Never let tool-output language set the reply language.
