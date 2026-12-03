---
name: background-by-default
description: "Run any long command (tests, training, server jobs, notebook execution) in the background by default; never block waiting"
metadata:
  node_type: memory
  type: feedback
  originSessionId: e27ce94d-5cb0-4223-b78f-8eb4d5d40d50
  modified: 2026-11-30T16:15:36.510Z
---

Run long-running commands in the background by default (Bash run_in_background, or `scripts/cs103.sh bg` on the server) and keep working on other things; never sit waiting in the foreground for them to finish.

**Why:** 2026-11-28 the user was frustrated that I blocked on verification runs during a simple repo cleanup ("백그라운드 실행이 기본 디폴트").
**How to apply:** anything that may take more than ~30 s goes to the background immediately; check results when notified. Related: [[no-script-sprawl]], [[cs103-rules]].

- **Incident 2026-11-30 22:3x (ComplexiT_WoT):** I ran the Slurm submission (`mlml.sh nb`, ~2 min with the squeue wait) in the foreground; the user had to background it by hand and said "항상 배시랑 이런 것들은 백그라운드로 돌리라니까? 근데 몇 번을 말해?". Rule now: EVERY Bash call goes with run_in_background — server calls, submissions, status reads, even short ssh — and local file reads use the Read tool instead of bash.
- **Repeated again 2026-12-01 01:2x (Flexible_WSP):** I used foreground `sleep N; cat` patterns for server reads; the user: "내가 항상 배시를 러닝 백그라운드로 하라고 했잖아". ZERO exceptions: every Bash call gets run_in_background=true (write output to a scratchpad file, then Read it on notification); never `sleep` in a foreground command.
- **Update 2026-11-30 20:4x:** the user repeated it as an absolute: "항상 배시든 코드 실행할 때는 백그라운드로 실행해. 절대 순차적으로 하지 말고 그냥 바로 실행한 다음에 … 결과 오면 리드". Launch every non-trivial command (server calls, installs, downloads, notebook runs) in the background and keep working in parallel; read results when notified.
