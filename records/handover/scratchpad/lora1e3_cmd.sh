R=/home/penguin/Flexible_WSP; OUT=$R/runs/1.1_GENEVAL_rs_lora1e3; END=1796309940
while systemctl --user is-active --quiet fwsp-geneval_rs_lorab.scope; do sleep 20; done
cd $R/code/genevallora_d82d398 || exit 1
i=0
while :; do
  i=$((i + 1))
  [ -f $OUT/STOP ] && { echo "[loop] STOP flag"; break; }
  [ $(date +%s) -ge $END ] && { echo "[loop] past 23:59 KST"; break; }
  runs=""; todo=0
  for d in $R/1.0/runs/1.1_RS_lora1e3_*; do
    [ -d $d/sessions ] || continue
    runs="$runs,$d"
    for s in $d/sessions/*; do
      [ -f $s/edits.npz ] && [ -f $s/result.json ] || continue
      [ -f $OUT/sessions/$(basename $d)__$(basename $s)/general_eval.json ] || todo=$((todo + 1))
    done
  done
  n=$(ls $OUT/sessions/*/general_eval.json 2>/dev/null | wc -l)
  echo "[loop] $(date -u +%FT%TZ) round $i: scored $n, to score $todo"
  [ $n -ge 38 ] && { echo "[loop] all 38 LoRA 1e-3 sessions scored"; break; }
  if [ $todo -gt 0 ]; then
    python 1.0/tools/general_eval.py --run-dir $OUT --runs ${runs#,} --resume; rc=$?
    echo "[loop] general_eval exit $rc"
    [ $rc -ne 0 ] && break
  else
    sleep 60
  fi
done
echo "[loop] end $(date -u +%FT%TZ)"
