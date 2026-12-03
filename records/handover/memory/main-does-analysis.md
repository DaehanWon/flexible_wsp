---
name: main-does-analysis
description: Square_Attention — the main session itself does the major work (objective analysis of results, judgements, direction, key fixes); agents get only small mechanical tasks
metadata:
  type: feedback
---

On 2026-11-29 about 00:45–01:00 the user, after hours of relayed agent reports: "떠넘기지 말라니까 에이전트한테", "쓰잘데기 없는 짜잘한 것들을 에이전트 시켜야지. 메이저한 거를 애들 시키면 어떡해? 메이저한 건 너가 해야지", "객관적으로 너가 분석한 거를 알려달라고 … 너 줏대 있게 행동하라고".

**Why:** I had been forwarding agents' summaries and echoing the user's own wording back (e.g. marking a limit 해결됨 because the user said 98% was fine) instead of reading the records and stating my own judgement; the dashboard showed four limits solved when my own reading of the data said one.

**How to apply:** Read the result records myself (server logs/records via the project scripts) and give my own objective verdict per limit, including where it differs from what the user said; decide direction, priorities, stop/continue and period plans myself; make key fixes (e.g. the dashboard's status rule) directly and check the rendered screen myself before reporting. Hand agents only mechanical work: notebook edits to a precise spec, independent verification, launching/stopping runs, data-path fixes from a list. Also from the same exchange: judge as early as possible and stop decided runs at once so the next experiment starts; move to the next period promptly instead of piling candidates into the current one (0.6 reached 18 candidates: "이건 좀 심하지 않았냐"); results must be decisively better, not slightly better (ICML level). Related: [[stop-when-decided]], [[period-discipline]], [[decide-dont-ask]].

**Superseded in part (theo 2026-12-02 18:0x, see [[agent-models]]):** analysis, experiment design and ideation are now done by a spawned agent on Fable, one at a time. Main still reads the records itself to check the agent's conclusions against the numbers, decides, and stops decided runs.
