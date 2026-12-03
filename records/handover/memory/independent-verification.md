---
name: independent-verification
description: "Every experiment notebook must pass verification by a fresh, memory-less agent before running; loop until OK; critically check its feedback before applying"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-03T03:23:19.886Z
---

Before running any notebook: spawn a fresh agent with no conversation memory, give it only the candidate's note (idea, experiment, criteria) and the notebook, and have it verify the design and code match the intent and that the experiment design itself is sound. If it fails, the coding side (keeps memory) checks each feedback item itself, fixes only valid ones (records why others are rejected), then a NEW fresh agent re-verifies. Repeat until pass; only then launch.

**Why:** 2026-11-28 user: experiment design errors can silently produce wrong results; verification must be independent.
**How to apply:** respect the agent limit ([[agent-limit]], max 5 total). Record pass/fixes in the note and research_log. Related: [[no-script-sprawl]], [[research-log-always]].

- **Update 2026-11-29 20:2x (supersedes the "verify before running" gate):** the user: "이제부터 노트북 독립검증 필수 없앨게. 해당 노트북 자체의 우선순위에 따라 우선적으로 바로 올리고, 동시에 병렬로 독립검증 모니터링 진행." Launch a finished notebook at once by its priority. Start a fresh independent verifier in parallel. If the verifier finds a problem, fix it, relaunch, and log it ([[error-callback]], [[fix-dont-abandon]]). Safety stays mandatory without exception: the in-process GPU cap before the first GPU tensor, OOM checks, and the probe before the first real-scale run ([[oom-zero-tolerance]]).
- **Update 2026-11-29 20:3x:** before each launch, a very light ~1-minute self-check by the builder replaces the gate (user: "독립검증 대신에 self validate 1분 정도로 전반적인 자가체크는 진행하도록 해줘. Very light하게. 제대로된 독립검증은 백그라운드로. 성능 확실히 향상하는 게 가장 중요"). The checklist is scripts/selfcheck.md (7 items: sha, pyflakes, the four safety lines, rows match note, reference identity, start-equals-baseline self-test, rule written before results). Full independent verification still runs in the background.

- **Update 2026-11-30 20:1x (any deliverable the user asked to have verified, e.g. a handover doc):** keep looping — fix every valid finding, then a NEW fresh verifier — until a PASS, without stopping to ask or offering "원하시면 한 번 더". I handed over a doc after round 4 failed and asked whether to run round 5; the user: "뭔 개소리야 검증 통과할때까지 제대로 하라고 … 당연한거잖아". If the user asks for it mid-loop, give the current file with one line on which round is running, and keep the loop going.

- **Update 2026-11-30 20:4x (Flexible_WSP, current rule):** build the notebook, then hand it to ONE fresh memory-less agent for a light ~1-minute screening (objective eyes: does the code do what the note says, any leak/wrong comparison/crash risk), fix what is valid, then launch immediately. Do not drag verification out. User: "노트북 만들 때는 … 일단 만든 다음에 독립검증으로 그냥 간단하게 스크리닝 한 1분 정도로 진짜 가볍게 스크리닝 시키고, 그런 다음에 넘겨. 그런 다음에 바로 실행시켜." Agent cap: [[agent-limit]] (me + 1).

- **HARD 2026-12-03 12:4x (Flexible_WSP): design strength is part of design AND of verification** (theo: "실험 제대로 설계되는 거 맞아? 빈약하게 설계됐다는데? 독립검증 다 거쳐서 하는거 아냐?", "설계제대로하도록제대로해. 당장 제대로. 독립검증때 제대로 잡아. 설계할때도 제대로하고"). My verifiers had checked only code/leak/pre-registration match, so thin designs passed (16 cases, 6 countries × 2 test questions, "general" = 32 add/copy items, one model, one seed). From now on:
  - **When designing (every pre-registration):** sample size and why it is enough, the strongest baselines on the SAME cases, a standard general-ability eval (MMLU subset / perplexity) for any edit, ≥2 seeds, a second model or an explicit limit, known confounds (selection on seen cases, scorer artifacts).
  - **In every verifier brief:** an explicit item "can this design support the registered claim at frontier/top-tier standard? (power, baselines, eval breadth, confounds)" — the verifier must return FAIL if not, even when the code is correct.
- **HARD again 2026-11-30 22:4x (Flexible_WSP):** runs failing mid-execution are unacceptable; the user: "실행을 하다가 실패된다는 게 말이 된다고 생각해? … 독립검증 진행한 다음에 진행하라고 했는데 그걸 안 하면 어쩌자는 거야? … 그룹보다 뒤처지면". I launched 0.1_C/0.1_E fixes and 0.1_D without a fresh screening, and 0.1_B/0.1_C crashed on start. Rule: NO launch (new notebook or a fix) before a fresh memory-less reviewer screens it (minutes); every API/path used later in a notebook is exercised in its first cells. If both subagent slots are busy, the screening takes the next free slot before anything else.
