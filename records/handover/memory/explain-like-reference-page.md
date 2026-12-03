---
name: explain-like-reference-page
description: "Status pages and summaries must follow the user's reference page structure (example-first, ordered findings, one core table with reading direction, 읽는 법/한계, glossary, next)"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-11-30T17:22:42.422Z
---

When writing a status summary, a 현 상황 정리 panel, or any explanation of results, follow the structure of the reference page the user shared on 2026-12-01: https://claude.ai/artifact/9vpp9LdcGGARXBCjaL9NzN#paper ("Correctable Memory as a Model").

1. **무엇을 하는 연구인가.** Walk through ONE concrete example from start to end: real strings, then the numbered steps of what happens.
2. **지금까지의 결론.** Order: 된 것 → 한계가 보인 것 → 약한 것 → 못 하는 것, each with a chip.
3. **핵심 실험.** One table. Rows are the measured quantities, each with its direction ("높을수록 좋다"). Columns are the conditions, with ours marked. Below the table, a "읽는 법" paragraph and an "이 표의 한계" paragraph.
4. **Per-part progress.** Put what each number measures right next to the number.
5. **Comparison with existing methods.** Concrete examples, and compare only like with like.
6. **이 페이지에서 쓰는 말.** A glossary of every coined name.
7. **다음에 할 것.** Most important first.

**Why:** The user said "이렇게 제대로 깔끔하게 상대방에게 설명을 잘 전달하도록 하라고." My earlier summaries were status lists that a reader without context could not follow.

**How to apply:** Apply this to every 결과와 인사이트.md / situation panel and every report to the user. Label invented illustrative strings as 예시. Related: [[explain-for-reader]], [[idea-abstract-first]], [[plain-words-no-jargon]].
