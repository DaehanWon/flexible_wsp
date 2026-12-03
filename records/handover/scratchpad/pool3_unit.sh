#!/bin/bash
# One unit: pool3 plan + same-condition AlphaEdit/MEMIT lines + queue + rescoring loop + records + theo rules -> commit -> pull --rebase -> push -> verify
set -e
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP
SP=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad
NOW=$(TZ=Asia/Seoul date '+%m-%d %H:%M')
J=1.0/ops/m13/v9_cs103.jobs

# 1) same-condition AlphaEdit/MEMIT lines on the 39 short-group cases (3 lines of 13), same code as the 24-case comparison
grep '^1.1_V9NL412_P3s_' $SP/pool3_jobs.txt | sed 's/.*--pairs //' | tr ',' '\n' > $SP/p3s_pairs.txt
n=$(wc -l < $SP/p3s_pairs.txt | tr -d ' '); [ "$n" = 39 ] || { echo "pairs $n != 39"; exit 1; }
AEHEAD='aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6'
: > $SP/p3ae_lines.txt
for i in 1 2 3; do
  p=$(sed -n "$(( (i-1)*13+1 )),$(( i*13 ))p" $SP/p3s_pairs.txt | paste -sd, -)
  echo "1.1_AEFIX_P3s_$i | pool3_ok | code/$AEHEAD | --run-id 1.1_AEFIX_P3s_$i --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_chat_ref,memit_mo_chat_ref --rule-source description --pairs $p" >> $SP/p3ae_lines.txt
done
grep -q "^1.1_AEFIX_F48c_1 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a8" $J || { echo "AEFIX format check failed"; exit 1; }

# 2) insert block after the 1.1_V9NL412_F9 line (calibration, same-condition baselines, then the 4-12/34 layer lines)
grep -q '^1.1_V9NL412_P3s_01 ' $J && { echo "pool3 lines already in jobs"; exit 1; }
{
  echo "# $NOW pool3 (main 3e1efc9 v9n_eval_pairs3.json; independent check conditional pass, analysis plan registered first): calibration, then fixed AlphaEdit/MEMIT on the same 39 cases (theo $NOW: other methods only side by side under the same conditions), then 4-12 vs 34 layers"
  grep -v '^#' $SP/pool3_jobs.txt | grep '^1.1_CF16_cal '
  cat $SP/p3ae_lines.txt
  grep '^1.1_V9\(NL412\|Fn\)_P3s_' $SP/pool3_jobs.txt
} > $SP/p3_block.txt
awk -v blk="$SP/p3_block.txt" '{print} /^1\.1_V9NL412_F9 /{while((getline l < blk)>0) print l}' $J > $SP/jobs.new
[ $(( $(wc -l < $SP/jobs.new) - $(wc -l < $J) )) = $(wc -l < $SP/p3_block.txt) ] || { echo "insert count mismatch"; exit 1; }
cp $SP/jobs.new $J

# 3) rescoring loop for the pool3 sources (copy of cfp_auto5 with its own sources, stop flag and log)
SRC6="$(grep -o '^1.1_[A-Za-z0-9_]*P3s_[0-9]*' $SP/p3_block.txt | paste -sd' ' -)"
sed -e "s/^SRC=.*/SRC=\"$SRC6\"/" -e 's/cfp_auto5_stop/cfp_auto6_stop/g' -e 's/cfp_auto5.log/cfp_auto6.log/g' \
    -e 's/^# main 12-03 12:1x: fifth instance.*/# main 12-03 13:xx: sixth instance of cfp_auto.sh, for the pool3 lines (39 short-group cases: 4-12 layer, 34 layer, fixed AlphaEdit\/MEMIT). Same logic as cfp_auto5.sh./' \
    -e 's/seq 400/seq 900/' 1.0/ops/m13/cfp_auto5.sh > 1.0/ops/m13/cfp_auto6.sh
chmod +x 1.0/ops/m13/cfp_auto6.sh
bash -n 1.0/ops/m13/cfp_auto6.sh

# 4) analysis plan (before any result)
sed "s/__NOW__/$NOW/g" $SP/pool3_plan.md >> records/results/2026-12-01_2222_1.1_방법론_사전_계획.md
# 5) experiment list, one line per launch
cat >> records/results/2026-12-03_1.1_실험_목록.md <<EOF
| 새 사례 보정(설계 관계 24개, 9번째 이후 eligible 사례) | main 3e1efc9, code/cf16_3e1efc9 | cs103 1.1_CF16_cal | 계획 "$NOW 사전 등록: 새 사례 묶음 분석 계획" | 대기 |
| 고친 AlphaEdit·MEMIT, 짧은 묶음 39사례(같은 조건 비교) | aefix 8c0b7a8, code/aefix_8c0b7a8 | cs103 1.1_AEFIX_P3s_1~3 | 같은 절 | 대기 |
| 4~12층 대 34층, 짧은 묶음 39사례(관계 7개, 처음 씀) | main ad7180f / 141061f, code/v9nL_ad7180f, code/v9n_141061f | cs103 1.1_V9NL412_P3s_01~10, 1.1_V9Fn_P3s_01~10 | 같은 절 | 대기 |
EOF
# 6) theo's two new instructions into the handover file
cat >> records/handover/theo_지시_12-03.md <<EOF
- ($NOW) AlphaEdit 등 다른 방법을 따로(단독으로) 재현하는 실험은 하지 않는다. 우리 방법과 같은 사례·같은 조건에서 나란히 비교하는 용도로는 돌려도 된다(08:1x 지시를 고친 것).
- ($NOW) 커밋·푸시는 하나로 합친 저장소의 main에만 한다. 작업부터 푸시까지를 나눠서 하지 않는다: 고치기 → 커밋 → pull --rebase → push → 원격과 같은지 확인을 한 번에 끝낸다.
EOF

git add $J 1.0/ops/m13/cfp_auto6.sh 1.0/ops/m13/fc_cards.txt records/results/2026-12-01_2222_1.1_방법론_사전_계획.md records/results/2026-12-03_1.1_실험_목록.md records/handover/theo_지시_12-03.md
git commit -q -m "1.1 pool3: analysis plan registered before results; calibration + same-condition fixed AlphaEdit/MEMIT (39 cases) + 4-12 vs 34 layer lines queued (gate pool3_ok); cfp_auto6 for their rescoring; theo rules (baselines only side by side, one-shot commit-push)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull -q --rebase --autostash origin main
git push -q origin main
git fetch -q origin
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] && echo "PUSH_OK $(git log --oneline -1)" || { echo "PUSH_MISMATCH"; exit 1; }
echo "block lines: $(wc -l < $SP/p3_block.txt)"; echo "SRC6: $SRC6"
