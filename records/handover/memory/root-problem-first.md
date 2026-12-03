---
name: root-problem-first
description: Square_Attention — stop small add/remove tweaks; find the one clear root problem, then ideation + inter-agent debate + independent judge, then launch by priority; external (Gemini) + internal direction critique every two period bumps
metadata:
  type: feedback
---

User, 2026-11-30 10:3x KST (repeated feedback, angry): "연구 방향성이 잘못됐어 계속. 계속 뭔가 그냥 조그만 거 넣었다 뺐다 이따운 거밖에 안 하고 있어. 근본적인 해결점을… 문제 파악하고 항상 문제는 명확해. 너가 분석을 제대로 잘해야 된다니까… 아이디에이션이랑 논의를 정말 제대로 해야 될 거 아니야. 그런 다음에 우선순위 맞춰서 GPU 바로 돌게." Also "서로 에이전트 간 서로 논의하면서 이게 맞는 방향인지 그리고 독립적인 에이전트 두어서". And: "제미나이가 크리틱을 되게 잘하거든… 마이너 버전 두 번 업데이트 될 때마다 방향성 크리틱 받고 갈 거야… 그거 프롬프트 작성 제대로 해… 대시보드에 띄워." Periods 0.19–0.21 were removed and 0.18 restarted at 2026-11-30 10:31 KST ("후보 0.18부터 당장").

**Why:** for days the loop produced stacks of known tricks and one-switch variants, and the user saw no clear gain from ~3억 원 of GPU time.

**How to apply:** (1) Before any new candidate, state the ONE root problem with evidence (which layer loses what information). (2) Ideation and direction through a council: ≥3 independent analysts with different lenses (records, literature, first principles) → they debate each other → a fresh judge who did not take part sets the priority (workflow root-problem-council). (3) Launch at once in that priority; tweaks only if cheap and certain. (4) At every even period (0.18, 0.20, 0.22 …) refresh notes/인수인계/외부 방향 크리틱 프롬프트.md (self-contained: goal, criterion, from-scratch numbers the 전수기록 lacks, collaborator views, current plan, questions, answer format); the dashboard shows it with a copy button; the user forwards it to Gemini with the 전수기록. Related: [[performance-only-criterion]], [[forest-not-local]], [[direction-verification]], [[research-loop-90]].
