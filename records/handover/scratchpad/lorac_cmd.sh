R=/home/penguin/Flexible_WSP; OUT=$R/runs/1.1_GENEVAL_rs_lora
cd $R/code/genevallora_d82d398 || exit 1
RUNS=$(ls -d $R/1.0/runs/1.1_MRS_lora_* $R/1.0/runs/1.1_RS_lora2e4_* | tr '\n' ',' | sed 's/,$//')
echo "[lorac] $(date -u +%FT%TZ) lora_ours_ref, 7 sessions that arrived after 15:31 (not in lorab round 1)"
python 1.0/tools/general_eval.py --run-dir $OUT --runs $RUNS --resume --arms lora_ours_ref --pairs ifeval_response_language_de:6:100,ifeval_response_language_de:7:101,ifeval_keywords_existence:7:101,ifeval_no_comma:7:101,ifeval_quotation:7:101,ifeval_title:6:100,ifeval_title:7:101
echo "[lorac] general_eval exit $? $(date -u +%FT%TZ)"
