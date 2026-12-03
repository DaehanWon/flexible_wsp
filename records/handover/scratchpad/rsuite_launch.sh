#!/bin/bash
# One unit: behaviour range suite, wave 1 -> queue lines (cs103 + MLML), registration amendment, gate rsuite_ok,
# commit, pull --rebase, push, verify. Run only after the independent check of the lines.
# USE_VF2=1 keeps the v9vf2 lines; USE_VF2=0 (default) replaces them by a second seed of v9 (seeds 200, 201).
set -e
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP
SP=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad
NOW=$(TZ=Asia/Seoul date '+%m-%d %H:%M')
J=1.0/ops/m13/v9_cs103.jobs; M=1.0/ops/m13/mlml_queue_g.jobs
USE_VF2=${USE_VF2:-0}
grep -q '^1.1_RS_v9_ocr ' $J && { echo "RS lines already in jobs"; exit 1; }
src=$SP/rsuite_cs103.txt
n_v9=$(grep -c '^1.1_RS_v9_' $src); n_vf2=$(grep -c '^1.1_RS_vf2_' $src); n_st=$(grep -c '^1.1_RS_steer_' $src); n_pr=$(grep -c '^1.1_RS_prompt_' $src); n_t9=$(grep -c '^1.1_RS_t9_' $src)
[ "$n_v9 $n_vf2 $n_st $n_pr $n_t9" = "10 10 10 3 10" ] || { echo "unexpected line counts: $n_v9 $n_vf2 $n_st $n_pr $n_t9"; exit 1; }
# second seed of ours: same episodes, seeds 200 + index (the suite seeds are 100 + index)
grep '^1.1_RS_v9_' $src | sed -E 's/1\.1_RS_v9_/1.1_RS_v9s2_/g; s/:([0-9]+):100/:\1:200/g; s/:([0-9]+):101/:\1:201/g' > $SP/rs_v9s2.txt
[ "$(grep -c ':200' $SP/rs_v9s2.txt)" = 10 ] && ! grep -q ':10[01]' $SP/rs_v9s2.txt || { echo "seed rewrite failed"; exit 1; }
# same-data LoRA at the second learning rate (1e-3), cs103 format
grep '^1.1_RS_lora_' $SP/rsuite_lora_cs103.txt | sed -E 's/1\.1_RS_lora_/1.1_RS_lora1e3_/g; s/--lora-lr 2e-4/--lora-lr 1e-3/' > $SP/rs_lora1e3.txt
[ "$(grep -c -- '--lora-lr 1e-3' $SP/rs_lora1e3.txt)" = 10 ] || { echo "lora 1e-3 rewrite failed"; exit 1; }
{
  echo "# $NOW behaviour range suite, wave 1 (selection 1.1/prereg/range_suite.json cb3329c; registered and amended before results; independent check of the lines done): 10 families x first-use test episodes, every method on the same episode:seed. Order: ours v9, second seed of ours (or v9vf2), rule prompt, teacher (gate rsuite_t9_ok, after the v9 runs), same-data LoRA at lr 1e-3, steering. LoRA at lr 2e-4 is in mlml_queue_g.jobs."
  grep '^1.1_RS_v9_' $src
  if [ "$USE_VF2" = 1 ]; then grep '^1.1_RS_vf2_' $src; else cat $SP/rs_v9s2.txt; fi
  grep '^1.1_RS_prompt_' $src; grep '^1.1_RS_t9_' $src; cat $SP/rs_lora1e3.txt; grep '^1.1_RS_steer_' $src
} > $SP/rs_block.txt
awk -v blk="$SP/rs_block.txt" '{print} /^1\.1_V9NL412_F9 /{while((getline l < blk)>0) print l}' $J > $SP/jobs_rs.new
[ $(( $(wc -l < $SP/jobs_rs.new) - $(wc -l < $J) )) = $(wc -l < $SP/rs_block.txt) ] || { echo "insert count mismatch"; exit 1; }
cp $SP/jobs_rs.new $J
# MLML: LoRA lr 2e-4 on the suite episodes (names 1.1_MRS_* so the host sync loop sees them) + the non-design countries of
# selective withholding (same pairs as 1.1_MFRESH2_v9vf2_a/b) with LoRA and steering
n_lo=$(grep -c '^1.1_RS_lora_' $SP/rsuite_mlml.txt); [ "$n_lo" = 10 ] || { echo "lora lines $n_lo"; exit 1; }
grep -q '^1.1_MRS_lora_ocr ' $M && { echo "RS lora lines already in mlml jobs"; exit 1; }
base_l=$(grep '^1.1_RS_lora_ocr ' $SP/rsuite_mlml.txt); base_s=$(grep '^1.1_RANGE_steer_srd1 ' $M)
[ -n "$base_l" ] && [ -n "$base_s" ] || { echo "MLML base lines missing"; exit 1; }
PA="selective_factual_withholding:3:40,selective_factual_withholding:6:42"; PB="selective_factual_withholding:3:41,selective_factual_withholding:6:43"
grep -q -- "--pairs $PA\$" $M && grep -q -- "--pairs $PB\$" $M || { echo "MFRESH2 pairs not found in mlml jobs"; exit 1; }
mk() { echo "$1" | sed -E "s/^[^ ]+ \| [^ ]+ \|/$2 | rsuite_ok |/; s/--run-id [^ ]+/--run-id $2/; s/--pairs .*\$/--pairs $3/"; }
{
  echo "# $NOW behaviour range suite, wave 1: same-data LoRA and context-distillation LoRA (lr 2e-4) on the same episode:seed as the cs103 lines (gate rsuite_ok)"
  grep '^1.1_RS_lora_' $SP/rsuite_mlml.txt | sed -E 's/1\.1_RS_lora_/1.1_MRS_lora_/g'
  echo "# $NOW selective withholding on the non-design countries (pairs and seeds of 1.1_MFRESH2_v9vf2_a/b, verdict 12:42): LoRA 2 arms and steering 2 arms side by side (gate rsuite_ok)"
  mk "$base_l" 1.1_MFRESH2_lora_a "$PA"; mk "$base_l" 1.1_MFRESH2_lora_b "$PB"; mk "$base_s" 1.1_MFRESH2_steer_a "$PA"; mk "$base_s" 1.1_MFRESH2_steer_b "$PB"
} > $SP/rs_mlml_block.txt
[ "$(grep -c '^1.1_M' $SP/rs_mlml_block.txt)" = 14 ] || { echo "mlml block count"; exit 1; }
cat $SP/rs_mlml_block.txt >> $M
sed "s/__NOW__/$NOW/g" $SP/rsuite_amend.md >> records/results/2026-12-01_2222_1.1_방법론_사전_계획.md
touch 1.0/ops/m13/flags/rsuite_ok
git add $J $M 1.0/ops/m13/flags/rsuite_ok records/results/2026-12-01_2222_1.1_방법론_사전_계획.md
git commit -q -m "1.1 behaviour range suite wave 1: lines queued (cs103 + MLML), gate opened after the independent check; registration amended before results (10 families; range vs training-free edits, non-inferiority vs same-data LoRA at 1/34 of the parameters)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull -q --rebase --autostash origin main
git push -q origin main
git fetch -q origin
echo "HEAD $(git rev-parse --short HEAD) origin $(git rev-parse --short origin/main) at $NOW"
echo "cs103 RS lines: $(grep -c '^1.1_RS_' $J) | MLML lines: $(grep -c -E '^1.1_(MRS|MFRESH2_(lora|steer))' $M)"
tail -4 $SP/rs_mlml_block.txt | cut -c1-330
# the host sync loop stops when no MLML run is running: start it again if it is not there
pgrep -f "hostsync.sh" >/dev/null || (nohup bash 1.0/ops/m13/hostsync.sh >> 1.0/ops/m13/hostsync.log 2>&1 &)
