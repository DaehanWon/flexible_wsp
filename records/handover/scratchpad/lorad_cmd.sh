R=/home/penguin/Flexible_WSP; OUT=$R/runs/1.1_GENEVAL_rs_lora
cd $R/code/genevallora_d82d398 || exit 1
RUNS=$(ls -d $R/1.0/runs/1.1_MRS_lora_* $R/1.0/runs/1.1_RS_lora2e4_* | tr '\n' ',' | sed 's/,$//')
echo "[lorad] $(date -u +%FT%TZ) lora_cd_ref, 4 sessions that arrived after 15:31 (not in lorab round 1)"
python 1.0/tools/general_eval.py --run-dir $OUT --runs $RUNS --resume --arms lora_cd_ref --pairs ifeval_response_language_de:7:101,ifeval_quotation:7:101,ifeval_title:6:100,ifeval_title:7:101
echo "[lorad] general_eval exit $? $(date -u +%FT%TZ)"
while systemctl --user is-active --quiet fwsp-geneval_rs_lorac.scope || systemctl --user is-active --quiet fwsp-geneval_rs_lorab.scope; do sleep 20; done
echo "[lorad] final aggregate over all 38 (and any session still unscored) $(date -u +%FT%TZ)"
python 1.0/tools/general_eval.py --run-dir $OUT --runs $RUNS --resume
echo "[lorad] final general_eval exit $? $(date -u +%FT%TZ)"
