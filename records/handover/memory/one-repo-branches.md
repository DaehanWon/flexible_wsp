---
name: one-repo-branches
description: "Flexible_WSP — the ONE repository is github.com/DaehanWon/flexible_wsp (there is no minjunjee/Flexible_WSP: never write that address); main only, no new branches; variants in 1.1/variants/<name>/; work→commit→push in one command; never create sibling folders"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6f269fa5-46aa-43c8-9cb6-5fdd3f792d63
  modified: 2026-12-03T03:53:15.839Z
---

theo 12-02 23:1x: "폴더 왜 이렇게 많아졌어", "한 Flexible_WSP에서 버전관리했어야지", "바꾸는데 시간 걸리니까 앞으로 잘해", "다음부터 제대로 해". I had created 14 git worktree folders (Flexible_WSP_v9, _v10, _memit, _lora, _fast, _v9r, _cfp, _steer, ...) directly under Introduction_LLM/.

**Why:** the workspace must stay one folder per project ([[server-folders-tidy]]); scattered folders look like chaos and cost theo time.

**How to apply:**
- Every code version or baseline is a branch (daehanwon/1.1-<name>) in Flexible_WSP; nothing new next to Flexible_WSP.
- Stage code for servers from the main repo: `git archive --format=tar.gz <commit> 1.0/tools 1.0/configs 1.0/prereg` (no worktree needed).
- If an agent must edit files on a branch, give it a temporary worktree at `Flexible_WSP/.worktrees/<name>` (excluded in .git/info/exclude) and remove it (`git worktree remove`) right after the commit is pushed; at most one or two at a time.
- **HARD, supersedes the line below (theo 12-03 12:4x, angry, second time): NO NEW GIT BRANCHES. Everything lives in main** ("git push 및 repo, 저장소관리 제대로해. all 다 들어가있는걸로해야할거아냐. 다시는 이따구로 branch 계속 파서 난리피우지마. 내가 앞서도이미말했잖아. 제대로 hard하게 박아놔"). theo merged daehanwon/1.1-all into main (PR #1), so main is the single complete copy. Rules:
  - Every code change, by me or any agent, is committed to main. A method variant goes in `1.0/tools/branches/<name>/` (repo-relative paths inside, as in the 1.1-all layout) or edits main's own files; add one line to `1.0/tools/branches/INDEX.txt`.
  - Servers are staged from a main commit (`git archive <main-commit>` then place the variant's files at their real paths in `code/<name>_<commit>/`).
  - Before every push: `git pull --rebase --autostash origin main`; after: confirm local == origin. Never leave a commit unpushed; never force push.
  - Every agent brief says "새 브랜치 금지, main에 커밋". Existing remote branches stay (no deletion without theo).
  - Every launch adds a line to records/results/2026-12-03_1.1_실험_목록.md.
  - **theo 12-03 13:0x ("commit및 push 다 제대로 한꺼번에 합친repo로 하고있는거맞지? 절대로 작업 부터 push까지절대로 나눠서 진행금지"):** one unit of work = edit → commit → `pull --rebase --autostash` → push → verify local == origin, all in ONE command/script, never split across turns or left half-done. Builders are told the same. Checked 13:0x: all 37 daehanwon/1.1-* branches' code is inside main's 1.0/tools/branches/, 1.0_A-fixes content already in main's diag_opt.py.
- (superseded) **Keep one integration branch per version current** (theo 12-03 12:0x: "daehanwon/1.1-v9vf3 여기에 모든 실험들까지 다 되어있는거야?" → "다음부턴 이따구로 난리나면안돼"). By 12-03 the 1.1 code was spread over 20+ branches with no single place. Rule: every new experiment branch is merged into `daehanwon/<version>-all` (e.g. daehanwon/1.1-all) right after its push, and every launch appends one line to `records/results/2026-12-03_1.1_실험_목록.md` (experiment in plain words | branch·commit·code folder | server run-ids | records section with the verdict | state). theo must be able to see every experiment from one branch and one list.
- The old sibling worktrees were moved into Flexible_WSP/.worktrees/ (8 at 23:1x; the rest when the agents using them finished). Do not spend more time reorganising old ones.
- **theo 12-03 13:1x ("뭔소리야 https://github.com/DaehanWon/flexible_wsp 이거잖아. 다음부턴 이딴 불미스러운일만들지마", "minjunjee/Flexible_WSP 이건 모든 문서에서 다없애. 이건 없는거야", "이거하나야"):** I had written the wrong address (copied from the workspace CLAUDE.md table). The only remote is `https://github.com/DaehanWon/flexible_wsp`. Before naming the repo anywhere, read `git remote -v`. All documents were cleaned 13:1x (workspace CLAUDE.md, repo, old worktree copies).
- **theo 12-03 13:1x ("근데 1.1인데 왜 1.0밖에없어? repo에"):** top-level `1.1/` created 13:2x: `1.1/README.md`, `1.1/variants/` (moved from 1.0/tools/branches), `1.1/prereg/`. Shared run code stays in `1.0/tools|configs|prereg` (server code hashes) and the launcher folder stays in `1.0/ops/m13` (live loops). New 1.1 material goes under `1.1/`.
