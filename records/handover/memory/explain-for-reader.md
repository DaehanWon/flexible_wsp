---
name: explain-for-reader
description: "ALL writing (notes, dashboard text, reports): self-contained for a reader with NO context — no internal labels, define on the spot, concrete example; reader should reach \"why designed this way?\" not \"what does this mean?\""
metadata:
  node_type: memory
  type: feedback
  originSessionId: e27ce94d-5cb0-4223-b78f-8eb4d5d40d50
  modified: 2026-11-30T13:33:59.646Z
---

User, 2026-11-30 22:5x KST (ComplexiT_WoT), after several complaints that notes/dashboard text were "난잡", "AI slop", "토큰 뱉어놓은 것", "나무위키 보라":
"AI 티는 퀄리티의 문제 … 플라우저블하고 저퀄리티 … 문장을 보면 뭔 내용인지 안 잡혀 … 단어를 쉽게 하라는 말이 아니야. 상대방의 컨텍스트가 없는데 이걸 자기 컨텍스트에 있다고 막 설명하는 거야 … 상대방이 위아래를 마구 찾아보게 하면 안 된다 … 상대방이 '이게 왜 이런 방식으로 되는 걸까' 같은 엔지니어링 질문을 할 수 있게 해줘야 된다 … '이게 뭔 말이지?'(이해 단계)부터 거치게 하면 안 된다. 리서치가 중요하지만 설명(전달력)이 정말 중요하다."

**Why:** I wrote from inside my own context: coined codes (E1/E2, M0/M1/M2, Q1–Q3, t*, 0.1_B used as nouns), definitions living in other files, dense one-line paragraphs packing several ideas. Correct content, but unreadable.

**How to apply (every note, dashboard string, report, agent brief that produces user-facing text):**
- Each document stands alone: first a one-line plain statement of what it finds out; then why (the context the reader needs, stated here, with the key prior number); then how (numbered concrete steps, one worked example); then the decision table (result → meaning → next step).
- No internal labels as nouns. If a version or symbol must appear, say what it is in the same sentence ("0.1_B(신호 측정 실험)").
- Define every term where it first appears; never "see other note" for something needed to understand this one.
- One idea per paragraph; short sentences; tables for comparisons; Namuwiki-style 개요 → 상세 structure.
- Before handing over, reread as a stranger: would they have to look anything up? If yes, rewrite.
Related: [[figures-and-docs-mandatory]], [[plain-words-no-jargon]], [[korean-primary]].
