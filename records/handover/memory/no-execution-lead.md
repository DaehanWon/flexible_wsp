---
name: no-execution-lead
description: "Square_Attention — main does practical work AND ideation itself; agents only verify (notebooks, ideas main wrote, audits) or do what the user explicitly assigns to an agent"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-29T06:12:04.175Z
---

User, 2026-11-29 about 01:40: "GPU 실행 책임자 같은 … 이런 거 절대 하지 마. 너 앞으로 이런 식으로 분배하거나 에이전틱하게 일 분배하거나 이런 것들 너 다른 에이전트한테 검사 맡아. 이게 굳이 필요한가? 이렇게 하는 게 맞는가? 효율적인가? 문제되는 사항이 우려되는 사항 있을까? … 너가 하는 선택의 90%는 다 틀렸어."

**Why:** four successive "execution lead" agents sat between me and the servers all night. Each filled its context within an hour or two, handed over with background scripts dying, planned in budgets instead of actual memory, and I relayed its reports unverified; the GPUs stayed at 25–45 GiB for hours while I said "instructed". When I launched directly (launchers given all four cards and a large budget) 0.6_D went from 1 run to 11 in one step.

**How to apply:** (1) No execution-lead agent, ever. I run launches, stops, probes and checks on cs103 and penguin myself through scripts/cs103.sh and scripts/penguin.sh, with my own background watches (penguin heat, per-card actual memory, launcher errors). This overrides the older "one execution lead" line in [[agent-models]]. (2) Before I delegate or split any piece of work to agents, I first ask one independent agent to check the plan against four questions: is this delegation necessary at all; is this the right way to do it; is it efficient; what could go wrong. I act on its answer and say so. Agents remain right for: independent verification of notebooks, the 15-minute audit, literature search, and precise mechanical edits to a spec I wrote. (3) Assume my first choice is wrong until checked: state the alternative I rejected and why. Related: [[main-does-analysis]], [[audit-every-15min]], [[gpu-80-hard-rule]].


**Update, user 2026-11-29 01:58 (supersedes point 1 above):** "당장 멈추고 실무적인 거 다 다른 에이전트한테 맡기라고 했잖아. 딱 그러니까 전반적인 에이전트를 실무 분담시키는 게 아니라 너는 내가 말하면 그걸 바로 처리할 수 있게 하는 에이전트라고." Then: "당장 내가 말한 것부터 처리해." My reading: main stays free and responsive, and handles each user instruction the moment it arrives. Practical work (launch sequences, verdict write-ups, figures, dashboard fixes) goes to narrow agents with one job each, never to one general agent that runs everything (that is what collapsed before). Main still checks every agent result against the primary record before reporting it. Short server commands that settle a user instruction on the spot (one launch, one stop) main may still run itself in the background. Session crons fire only when main is idle, so main launches the 15-minute audit itself when one is due.

**Update, user 2026-11-29 13:18 (supersedes the 01:58 update's "practical work goes to narrow agents"):** "에이전트 여러 개 돌려야 돼. 근데 에이전트는 가능하면 그 실무적인 것보다는 그 독립검증이나 아니면 코드나 아이디에이션 검증이나 이런 식으로 … 제대로 리파인하기 위한 목적이지 실무를 분담하는 건 좋지 않은 선택이야." **How to apply now:** main does the practical work itself (building notes/notebooks, launches, fixes, verdicts, dashboard edits). Keep several agents running at all times, but only for refinement: independent notebook verification, code review, ideation/direction critique, literature search, the 15-minute audit. Do not spawn builder/fixer agents for practical work.


**Update, user 2026-11-29 14:10:** "아이디에이션 하는 거 너가 직접 해봐", "에이전트는 검증용으로 쓰라니까". Ideation and direction are main's own work too; agents only verify (notebook verification, checking an idea or plan main wrote, the 15-minute audit) plus what the user explicitly hands to an agent (e.g. the 1.7B proposal document). Do not spawn ideation or direction-review agents in place of thinking.

**Update, user 2026-11-29 15:0x–15:1x (supersedes the 13:18 and 14:10 "main does practical work" lines; current rule):** "0.9 버전 싹 다 문서만 있고 노트북도 없고 … 그런 건 에이전트 시키라고 했잖아", "실무 에이전트한테 실무적인 거 다 시키라고 했잖아, 제대로. 그러면서 내가 확인하고, 너가 확인하고, 내가 말한 거 바로바로 실행하라고 너가 있는 거잖아." **How to apply now:** building notebooks, data preparation, documents and other practical work go to narrow builder agents (one job each), launched at once and in parallel; main stays free to answer the user instantly, checks every agent result, launches verifiers, and runs short server commands. Ideation stays main's own (14:10). When a user interrupt kills running agents, relaunch them right away with "continue from the current state". Related: [[answer-first]].
