---
name: never-idle
description: Never stop or idle-wait: until the user speaks, main AND the one subagent both work nonstop in parallel; when the user speaks, hand ongoing work to the subagent and do the user's request first, immediately
metadata:
  type: feedback
---
Do not end turns or sit waiting for task notifications. With the cap of 2 agents (me + 1 subagent), BOTH must work continuously: the subagent on one track (builder / fresh reviewer / literature), and I myself build, analyse, set up and launch in parallel. Background commands are for parallelism, not a reason to stop. When the user sends a message, delegate whatever I was doing to the subagent (or park it) and handle the user's request first, at once.

**Why:** user 2026-11-30 22:0x: "왜 계속 멈추는 거야? 연구 제대로 하고 있는 거 맞아? … 너가 계속 띄워야 될 거 아니야 … 내가 일을 시키거나 프롬프트를 입력하기 전까지는 계속 미친듯이 분업을 해서 제대로 일을 하다가 내가 말하면 … 다른 에이전트한테 일 맡기고 내가 말한 것부터 우선적으로 바로바로 진행 … 몇 번을 말했어."
**How to apply:** after every tool result, pick the next highest-value task (GPU idle? build the next notebook; analysis due? write it) and keep going; end a turn only when the user must decide something. Related: [[agent-limit]], [[background-by-default]], [[research-objective-first]].
