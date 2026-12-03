---
name: figure-style-approved
description: Square_Attention — the 0.7 structure-diagram style (matplotlib kit, exact notation, restrained palette, real mechanism) is what the user approved; every new diagram follows it
metadata:
  type: feedback
---

User, 2026-11-29 about 03:30 KST, after the 0.7_A/B/C/D/E/F diagrams were redrawn with the kit (scratchpad/diag07/src/kit.py): "피규어는 그래도 괜찮아졌네. 이런 식으로 만들어야지." Earlier (02:03) the old box-and-text SVGs were called "AI 슬롭 … 저퀄리티".

**Why:** the user wants paper-grade figures that show the actual mechanism, not generic AI-looking box diagrams.

**How to apply:** every structure diagram is drawn with matplotlib in the kit's style: exact math notation (S_t, q_t, (I+S_t)^n q_t, gate g), the real tensor/head/layer layout of the candidate, 2–3 restrained colours (orange = Square, blue = attention/held-out, grey = existing), thin strokes, aligned grid, Korean labels in Pretendard with glyph outlines, no decorative boxes, no overlapping text (the kit's check() must pass), checked by a headless screenshot in the detail view. Keep the kit and reuse it. Related: [[figures-and-docs-mandatory]].
