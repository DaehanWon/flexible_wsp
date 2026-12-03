#!/bin/bash
# scan (cs103) -> build 1.1/prereg/factmerge*.json -> commit + push (main) -> stage the 7 files on cs103 -> job lines
set -euo pipefail
SP=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad
REPO=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP
cd "$REPO"
NOW=$(TZ=Asia/Seoul date +%Y-%m-%dT%H:%M)
CMD="cd /data/daehan/Flexible_WSP && python3 - <<'PYEOF'
$(cat $SP/fm_scan.py)
PYEOF"
scripts/cs103.sh run "$CMD" 2>&1 | grep '^{' > $SP/fm_scan_final.jsonl
[ "$(wc -l < $SP/fm_scan_final.jsonl)" -eq 72 ] || { echo "scan incomplete"; exit 1; }
python3 $SP/fm_build.py $SP/fm_scan_final.jsonl "$REPO" "$NOW"
FILES="1.1/prereg/factmerge.json 1.1/prereg/factmerge_b1_l412.json 1.1/prereg/factmerge_b1_l34.json 1.1/prereg/factmerge_b2_l412.json 1.1/prereg/factmerge_b2_l34.json 1.1/prereg/factmerge_b3_l412.json 1.1/prereg/factmerge_b3_l34.json"
git add $FILES
git commit -q -m "1.1 FMERGE: fact merging on layers 4-12 vs 34 layers — cases, shuffle (seed 20261205) and 3 disjoint bundles fixed before any merge result

Registered 12-03 12:2x (records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, '4~12층 사실 편집으로 합치기').
1.1/prereg/factmerge.json: the 36 registered cases, inclusion rule (status ok + edits.npz in both materials),
relation-order sort, numpy default_rng(20261205) permutation, bundles of 12, verdict rule.
1.1/prereg/factmerge_b{1,2,3}_{l412,l34}.json: regmean_check.py --scale pools (mergescale_pool.json form).
No code change: cs103 code/mergescale_04533e6 (code hash 407b3360...).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull -q --rebase --autostash origin main
git push -q origin main
git fetch -q origin
H=$(git rev-parse HEAD); O=$(git rev-parse origin/main)
echo "HEAD $H origin/main $O"; [ "$H" = "$O" ] || { echo "HEAD != origin/main"; exit 1; }
for f in $FILES; do scripts/cs103.sh put "$f"; done
python3 $SP/fm_jobs.py "$REPO" $SP/fmerge_jobs.txt "commit ${H:0:7}"
TZ=Asia/Seoul date
