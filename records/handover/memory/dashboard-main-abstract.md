---
name: dashboard-main-abstract
description: "Square_Attention dashboard — main screen is glanceable (names, chips, big numbers with tiny labels), never prose; explanations live in the detail view, which renders the note's markdown as a document"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-28T13:29:55.299Z
---

Form of the Square_Attention dashboard, from the user on 2026-11-28 (said several times; the last time at about 20:26 after the limit tiles had been rewritten as sentences):

- **Main ("한눈에") screen is abstract.** No prose anywhere on it ("메인 화면인데 앱스트랙하게 보여달라고 했잖아 … 줄글로 표현하면 … 난독증 온다"). A limit tile or a candidate card shows a name, a status chip, one big comparison such as "48% → 96%" with a tiny label under each number, a short target tag and a bar. Nothing a reader has to read as a sentence.
- **Explanations appear when a tile or card is opened** ("상세 보기 했을 때 보이게 해야 될 거 아니야"): what is measured, the comparison, the criterion, the candidates attacking it, figures.
- **Detail views render markdown documents** ("HTML 있잖아. MD로 보이게 하라고 했잖아"): the candidate's note (.md) rendered as a document, with the automatic figure and numbers table inserted in its results section; never hand-built HTML fragments or visible raw markup. My reading of that sentence; the 0.5 detail windows are the reference the user called good.
- The earlier wording rules still hold in both places: no shorthand that needs a legend, no slash-packed numbers, no internal row codes ([[korean-primary]]). Making the main screen abstract must not bring shorthand back: the tiny labels under the numbers carry the meaning.
- **Do not add things.** At about 20:40 the same evening I had per-server lines with running notebook names and memory added to the header, and the user objected at once: "상단에다가 … 서버별로 현재 실행 중인 노트북은 왜 띄우는 걸까? 점점 투머치가 돼 … 난잡하게 하지 말라고 내가 몇 번을 말하는데". Nothing goes on the main screen that the user did not ask for; when a fix seems to need more information shown, it goes into a detail view. The header is one short line (counts, and at most a small utilisation chip per server).
- **Server chip colours (user, 2026-11-28 ~22:22):** server not answering = red ("끊긴 거를 빨간색으로"); over temperature (penguin hottest zone shown > 86°C) = yellow; otherwise white. Low utilisation is never a colour reason.
- A server with a running notebook is never shown as waiting or idle (the user saw "모델 대기" for penguin while it was working); fix the wrong text, do not answer it with more text.

- **UI frozen from 2026-11-28 about 20:55.** After an evening of layout changes the user said "이제 더 이상 UI 바꾸지 말고" and asked for experiments instead. From then on the dashboard's layout, panels and wording patterns stay as they are; only wrong numbers or wrong states are fixed (and said so in one line). A new UI change needs the user to ask for it.

**Why:** Fixing "shorthand" by writing full sentences into the tiles overcorrected; the user wants both at once (glanceable and self-explanatory), and had asked for the abstract main screen long before.

**How to apply:** Any change to the main screen keeps a test that fails on a sentence ending or more than about 70 characters in a tile. After each deploy an independent verifier looks at screenshots of the main screen and of detail views ([[dashboard-verified-single-source]]). Do not change an approved layout without saying what changes ([[dashboard-first]]).
- **Per-limit panel (한계별 현황), user 2026-11-29 ~00:45–00:55, after pointing at it since about 18:00 the day before ("6시간 동안 이거를 못 고친"):** each limit tile must show at a glance where that limit stands right now: the current numbers and a filled progress bar toward the target. Status is only two plain states in the user's words: "해결됨" / "아직 부족함" — no 진행 중/확인 중 chips (I let an agent introduce those at 00:40 unasked; the user rejected them: "진행 중 확인 중 표시 그거 이상하다"). A tile may never say "비교 대기" or show an empty bar when comparable numbers exist, including interim numbers from running experiments (label them as interim). The user wants an objective reading: some limits solved, some not, some close — never "all unsolved" by default. My part of the failure: I relayed fixes one symptom at a time and did not look at the rendered panel myself after each verdict; check the screenshot every time a result lands.
