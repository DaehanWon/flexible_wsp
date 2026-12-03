---
name: no-local-runtime
description: "Never execute code on the local Mac (no smoke tests, no CPU steps, no parity checks); only editing and static parsing; all runs on the GPU server"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 1ab7483f-a6a6-4cec-901c-209615397be7
  modified: 2026-11-28T04:33:14.040Z
---

Never use the local Mac as a runtime: no training, no "tiny" CPU smoke tests, no running converted notebooks, no parity/forward checks, no synthetic-data runs. Allowed locally: editing, git, static checks that do not execute model code (ast.parse, nbformat validate), the lightweight dashboard page. Smoke/resume/parity tests go to the GPU server.

**Why:** 2026-11-28 user, strongly ("로컬 런타임 절대 쓰면 안돼"), after I briefed an agent to run CPU smoke tests locally.
**How to apply:** say so explicitly in every subagent brief that touches code. Related: [[cs103-rules]], [[background-by-default]].
