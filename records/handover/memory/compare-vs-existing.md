---
name: compare-vs-existing
description: Flexible_WSP (and research generally): every result is judged against the strongest EXISTING method/number, must beat it clearly, and is shown as "기존 대비 ×N / +X%p"; dashboard stays abstract and intuitive
metadata:
  type: feedback
---
Always compare against the existing (strongest published or standard) result on the same task, and aim for a clear win, shown intuitively: "기존 대비 N배" or "+X%p" (big number), absolute values small. In an immature field with several new papers a week, a marginal gain is not enough; the gain must be unmistakable. The dashboard front page stays abstract and intuitive (headline ratios, chips), with details in the note view.

**Why:** user 2026-11-30 21:3x: "항상 비교 대상은 기존에 비해서 … 성숙한 분야가 아니다 보니까 … 일주일에도 몇 편씩 … 성능을 기존 대비 확실하게 올려야 돼 … 몇 퍼센트 아니면 몇 배 이런 식으로 인투이티브하게 … 대시보드는 앱스트랙하고 인투이티브하게".
**How to apply:** each task note names its "기존" (e.g. loop: MIT editor 48.1 / LLM-free best Tree-Ising 55.1 MATH-500; addition: IWIBench best editor scores) before results; record.json rows carry `baseline` = that existing value; dashboard headline = metric/baseline and metric−baseline. Related: [[flexible-wsp]], [[research-objective-first]].
