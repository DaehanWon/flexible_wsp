#!/bin/bash
# main 12-02 05:5x: the v7 jobs that run on cs103 GPU2, from a separate code folder (branch daehanwon/1.1-m3p). 06:2x: folder
# code/m3p_995b264 (commit 995b264, code hash 513b205f...: v7 f, a one-subject rule trains only on questions naming the
# subject); smoke A ran on a827dab, identical for its families (no subject); the CounterFact smoke is rerun as smoke2.
# 06:4x: smokes X and B moved to the MLML queue (next free seats), so GPU2 goes on to the CounterFact range map. The main code folder (hash bb3972a4..., frozen until main_13,
# M3, e120 and E3-na end) is not touched. CounterFact may run only on cs103 (configs source_hosts: its pairs were calibrated
# on cs103's cards), so its range-map share runs here; the IWIBench / IFEval smokes run here too because MLML is 4/4 until
# ~07 and GB10's live limits already sum to 114 of 115 GiB.
# Order: (the CounterFact smoke 1.1_MAPcf_smoke, started by hand at 05:46) -> smokes A, X, B (05:5x: X first, v7x is an arm
# of every range-map job) -> [flags/cfmap_smoke_ok]
# CounterFact range map: the 8 M3 P131 pairs (k0, k1 serve the map) and the other 24 families x k0, k1; three arms each
# (v7_auto, v7x_auto, tool_only_ref) in one job, so the three arms are measured on the same card.
# Admission: GPU2 memory.used + EST <= 86 GiB (cs103 card cap), at most MAXC of these jobs at once, 5 min between launches
# so a new job's memory shows before the next check. A job whose manifest exists counts as started (never relaunched).
#   nohup bash 1.0/ops/m13/v7_cs103.sh >> 1.0/ops/m13/v7_cs103.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
G2=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
G1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
# 08:4x (independent review 08:4x: the range map is the main answer, so it goes first on the cards main_13 and M3 driver b
# left): "index:uuid:the run that must have ended before this card is used (- = none)". GPU4 is kept for the 120b server of
# the e120 run (m3_fill.sh), whose sessions take GPU3 or GPU1 when one is free again. Each card takes at most 2 of these jobs,
# none on GPU2 while D runs there (09:5x: D's validation stage holds ~63 GiB; job d, stopped there, is resumed elsewhere).
CARDS="1:$G1:- 3:$G3:- 2:$G2:-"
PLACED=1.0/ops/m13/v7_cards.txt; touch "$PLACED"
H=995b26404f2f4221a925d956136df5339263e126
C=513b205fbd7e20ae37be66bc7c44ec636c75c2e12950a70cbe6efebb36493b41
TREE=code/m3p_995b264
FLAGS=1.0/ops/m13/flags
EST=${EST:-30}; CAP=86; MAXC=${MAXC:-2}   # 06:0x: 2 alone (2 x 30.1 GiB peak), 1 while D runs (D ~31-37 GiB)
ts() { TZ=Asia/Seoul date +%T; }
used_gib() { local v; v=$(scripts/cs103.sh gpus 2>/dev/null | awk -F', *' -v i="${1:-2}" '$1 == i {print int(($2+0)/1024)}' | head -1); echo "${v:-999}"; }
running_list() { scripts/cs103.sh gpus 2>/dev/null | awk '/^RUNNING /{print $2}'; }
started() { [ "$(scripts/cs103.sh run "test -e 1.0/runs/$1/manifest.json && echo YES" 2>/dev/null | tail -1)" = YES ]; }
tree_ok() { [ "$(scripts/cs103.sh run "cd $TREE && /data/daehan/Flexible_WSP/.venv/bin/python 1.0/tools/run.py --code-hash" 2>/dev/null | tail -1)" = "$C" ]; }
M="--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep"
A3="v7_auto,v7x_auto,tool_only_ref"
cf() { local f out=""; for f in "$@"; do out="$out,counterfact_$f"; done; echo "${out#,}"; }
# name | gate flag (- = none) | run.py args after the common ones
JOBS=(
  "1.1_M1v7_smokeA|-|--run-id 1.1_M1v7_smokeA --smoke $M -- --arms v7_auto --pairs output_code_remapping:8:1,ifeval_json_format:4:4"
  "1.1_MAPcf_smoke2|-|--run-id 1.1_MAPcf_smoke2 --smoke $M -- --arms v7_auto --pairs $(cf P131:2:0 P131:5:1)"
  "1.1_MAPcf_m3|cfmap_smoke_ok|--run-id 1.1_MAPcf_m3 $M -- --arms $A3 --pairs $(cf P131:2:0 P131:5:1 P131:6:2 P131:10:3 P131:11:4 P131:15:5 P131:16:6 P131:17:7)"
  "1.1_MAPcf_a|cfmap_smoke_ok|--run-id 1.1_MAPcf_a $M -- --arms $A3 --pairs $(cf P103:0:0 P103:1:1 P106:5:0 P106:18:1 P108:1:0 P108:2:1 P127:5:0 P127:6:1)"
  "1.1_MAPcf_b|cfmap_smoke_ok|--run-id 1.1_MAPcf_b $M -- --arms $A3 --pairs $(cf P136:4:0 P136:19:1 P138:0:0 P138:4:1 P140:0:0 P140:3:1 P1412:14:0 P1412:16:1 P159:0:0 P159:3:1)"
  "1.1_MAPcf_c|cfmap_smoke_ok|--run-id 1.1_MAPcf_c $M -- --arms $A3 --pairs $(cf P17:4:0 P17:7:1 P176:0:0 P176:3:1 P178:1:0 P178:3:1 P19:6:0 P19:8:1 P27:0:0 P27:10:1)"
  "1.1_MAPcf_d|cfmap_smoke_ok|--run-id 1.1_MAPcf_d $M -- --arms $A3 --pairs $(cf P276:1:0 P276:2:1 P30:0:0 P30:1:1 P36:0:0 P36:2:1 P364:2:0 P364:3:1 P37:0:0 P37:4:1)"
  "1.1_MAPcf_e|cfmap_smoke_ok|--run-id 1.1_MAPcf_e $M -- --arms $A3 --pairs $(cf P39:7:0 P39:8:1 P407:2:0 P407:4:1 P413:1:0 P413:6:1 P495:3:0 P495:12:1 P641:0:0 P641:1:1)"
  "1.1_MAPcf_d@resume|-|"
)
tree_ok || { echo "$(ts) ALERT $TREE code hash is not $C: stop"; exit 2; }
echo "$(ts) start: ${#JOBS[@]} jobs, EST $EST GiB, cap $CAP GiB, at most $MAXC at once"
DONE=" "
for t in $(seq 2000); do
  left=0; launched=0
  run=$(running_list)
  nrun=$(echo "$run" | grep -c -E '^1\.1_(M1v7_smoke|MAPcf_)')
  # 06:0x (GPU2 reached 93.2 GiB: smoke A was admitted while the CounterFact smoke was still loading, so memory.used
  # under-counted it): while D runs on GPU2 only one of these jobs at a time; the memory.used check stays as a second guard
  maxc=$MAXC; echo "$run" | grep -q '^1\.0_A_main_cf6_D$' && maxc=1
  for j in "${JOBS[@]}"; do
    name=${j%%|*}; r=${j#*|}; gate=${r%%|*}; args=${r#*|}
    case "$DONE" in *" $name "*) continue ;; esac
    left=$((left + 1))
    [ "$gate" = "-" ] || [ -f "$FLAGS/$gate" ] || continue
    rid=${name%@resume}
    if [ "$rid" != "$name" ]; then                       # a run main stopped (GPU2 over the cap): resume it, never twice
      echo "$run" | grep -q "^$rid\$" && { DONE="$DONE$name "; continue; }
      st=$(scripts/cs103.sh run "python3 -c \"import json; print(json.load(open('1.0/runs/$rid/status.json')).get('state'))\"" 2>/dev/null | tail -1)
      [ "$st" = ok ] && { echo "$(ts) $rid is ok: no resume"; DONE="$DONE$name "; continue; }
      args="--run-id $rid --resume"
    elif started "$name"; then echo "$(ts) $name already started: counted"; DONE="$DONE$name "; continue; fi
    pick=""
    for cd in $CARDS; do
      ci=${cd%%:*}; rest=${cd#*:}; cu=${rest%%:*}; need=${rest#*:}
      [ "$need" = "-" ] || ! echo "$run" | grep -q "^$need\$" || continue
      onc=0; for nm in $(awk -v i="$ci" '$2 == i {print $1}' "$PLACED"); do echo "$run" | grep -q "^$nm\$" && onc=$((onc + 1)); done
      mc=2; [ "$ci" = 2 ] && echo "$run" | grep -q '^1\.0_A_main_cf6_D$' && mc=0   # 09:5x: D's validation stage holds ~63 GiB
      [ "$onc" -lt "$mc" ] || continue
      u=$(used_gib "$ci"); [ $((u + EST)) -le $CAP ] || continue
      pick="$ci $cu $u"; break
    done
    [ -n "$pick" ] || break
    set -- $pick; ci=$1; cu=$2; u=$3
    out=$(CS103_DEVICES=$cu scripts/cs103.sh bg "$rid" "cd $TREE && /data/daehan/Flexible_WSP/.venv/bin/python 1.0/tools/run.py --git-commit $H --expect-code-hash $C --gpus $cu $args" 2>&1 | tail -1)
    echo "$rid $ci" >> "$PLACED"
    echo "$(ts) $name on GPU$ci: ${u} GiB used before; $out"
    DONE="$DONE$name "; launched=1
    break
  done
  [ "$left" = 0 ] && { echo "$(ts) every job started"; exit 0; }
  if [ "$launched" = 1 ]; then sleep 300; else sleep 120; fi
done
echo "$(ts) ALERT time limit with jobs left"
