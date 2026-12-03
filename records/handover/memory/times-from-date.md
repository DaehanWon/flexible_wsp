---
name: times-from-date
description: Never write a clock time into any document or log unless it was read from `date` in the same command; never pre-write a guessed time
metadata:
  type: feedback
---

Every time written into notes, logs or rules must come from `date` run in the same command (or be written after reading it). Never type a guessed or "about now" time.

**Why:** On 2026-11-29 I wrote future times into notes/한계 현황.md three times (04:05 for 04:01, 04:27 for 04:25, 04:45 for 04:43), plus earlier ones; the user had already corrected this.

**How to apply:** In any edit that stamps a time, compute it with `$(date +%H:%M)` inside the same shell command, or leave the time out. Related: [[research-log-always]].
