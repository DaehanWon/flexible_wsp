---
name: baselines-side-by-side-wsp
description: "Flexible_WSP — other methods (AlphaEdit, MEMIT, ...) are never reproduced on their own, but may be run side by side on the same cases/conditions as ours for comparison (theo 12-03 13:0x)"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-03T03:53:20.300Z
---

theo 12-03 08:1x said "다른 방법의 재현 실험은 하지 말고 우리 실험을 제대로 한다". At 13:0x theo clarified: "AlphaEdit 재현 -> 이거 단독으로는 하지말라는거고 병렬적이든어케해서 같은 조건하에 비교하는용도로는 해도돼".

**Why:** GPU time goes to our method, but a frontier claim needs the strongest baseline on the same cases ([[wsp-frontier-standard]], [[independent-verification]] design strength).

**How to apply:** never queue a baseline-only study; whenever our method runs on new cases, queue the fixed AlphaEdit/MEMIT lines (code aefix_8c0b7a8, arms alphaedit_mo_chat_ref,memit_mo_chat_ref) on exactly those cases and seeds, next to ours, and rescore both the same way. Data-matched AlphaEdit control is also allowed.
