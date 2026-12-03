---
name: no-message-to-workflow-agents
description: SendMessage to an agent that is running inside a Workflow starts a second instance of it; change a workflow agent's task by stopping and relaunching instead
metadata:
  type: feedback
---

Do not use SendMessage on the agentId of an agent that is running inside a Workflow (ids found in the workflow's journal.jsonl). The tool answers "Resuming agent …" and starts a second instance from the same transcript as a plain subagent, while the original keeps running inside the workflow. Both then write the same files.

**Why:** On 2026-11-28 I sent a spec addition to the 0.6_F notebook builder (a workflow agent). Two builders then worked on the same notebook for about 25 minutes; one of them noticed foreign edit scripts in its work folder and reported it. I had to stop the workflow and keep the resumed instance's build.

**How to apply:** To change what a workflow agent is doing, stop the workflow (TaskStop) and relaunch it with new args, or make the change afterwards as a fix followed by re-verification ([[workflow-strict]]). SendMessage is fine for agents started with the Agent tool. If a duplicate does appear, ListAgents shows the resumed instance as a subagent; decide which build to keep before either one writes again.
