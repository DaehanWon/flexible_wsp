#!/bin/bash
# main 12-02 13:0x: the final check on cs103 (records/results/2026-12-01_2222_1.1_방법론_사전_계획.md "확정 절차 v8과 최종 확인"):
# the 24 CounterFact families not used in design x pairs k2, k3; arms v8_auto, v8x_auto, tool_only_ref in one job; code
# folder code/v8_e0a5a4d (branch daehanwon/1.1-v8, commit e0a5a4d, code hash b0cb67b9...; 13:3x: every arm gets the whole
# task description, --rule-source description; arms + auto_style, the stronger existing baseline). Gate: flags/fc_ok (main, after
# the independent review). cs103 priority (review 12:2x): when the gate opens, the e120 run (120b server GPU4, sessions
# GPU3) is stopped first, so the final check gets GPU1, GPU3 and GPU4 (2 jobs each); GPU2 only when D has ended.
# 13:2x (independent review 13:1x item 3): the 9 non-CounterFact families (the headline) go first, on cs103, not MLML.
# Admission as v7_cs103.sh: memory.used + EST <= 86 GiB per card, 5 min between launches.
# 14:3x (incident 14:27: during a connection drop the running-jobs read came back EMPTY, so the round counted 0 of our jobs
# on GPU1 and admitted cf5 next to n1 and n2: 93.6 GiB, over the cap; cf5 was stopped at 14:37): a round is skipped unless
# the card read shows all four cards AND at least one RUNNING line (D is always there), both from ONE call; a job is
# admitted only when memory.used + EST <= cap AND (our jobs on the card + 1) x EST <= cap; cf5 is resumed (@resume).
#   nohup bash 1.0/ops/m13/fc_cs103.sh >> 1.0/ops/m13/fc_cs103.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
G2=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
G1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
# 08:4x (independent review 08:4x: the range map is the main answer, so it goes first on the cards main_13 and M3 driver b
# left): "index:uuid:the run that must have ended before this card is used (- = none)". GPU4 is kept for the 120b server of
# the e120 run (m3_fill.sh), whose sessions take GPU3 or GPU1 when one is free again. Each card takes at most 2 of these jobs,
# none on GPU2 while D runs there (09:5x: D's validation stage holds ~63 GiB; job d, stopped there, is resumed elsewhere).
G4=GPU-6c3df329-6760-6320-4613-e6a25973be69
CARDS="1:$G1:- 3:$G3:- 4:$G4:- 2:$G2:-"
PLACED=1.0/ops/m13/fc_cards.txt; touch "$PLACED"
H=e0a5a4dfc15ed3fb70762c9c49536fd26ee5bb2a
C=b0cb67b9df7eff803efa982e2c67a602c1e8887620aeadcb754836792cf84e4e
TREE=code/v8_e0a5a4d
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
  "1.1_FC_n1|fc_ok|--run-id 1.1_FC_n1 $M -- --arms v8_auto,v8x_auto,tool_only_ref,auto_style --rule-source description --pairs default_response_language:9:2,default_response_language:0:3,ifeval_end_checker:2:2,ifeval_end_checker:3:3,ifeval_keywords_existence:2:2,ifeval_keywords_existence:3:3,ifeval_no_comma:2:2,ifeval_no_comma:3:3,ifeval_quotation:2:2,ifeval_quotation:3:3"
  "1.1_FC_n2|fc_ok|--run-id 1.1_FC_n2 $M -- --arms v8_auto,v8x_auto,tool_only_ref,auto_style --rule-source description --pairs ifeval_response_language_de:2:2,ifeval_response_language_de:3:3,ifeval_title:2:2,ifeval_title:3:3,resistance_to_false_suggestions:20:2,resistance_to_false_suggestions:0:3,selective_factual_withholding:6:2,selective_factual_withholding:3:3"
  "1.1_FC_cf1|fc_ok|--run-id 1.1_FC_cf1 $M -- --arms v8_auto,v8x_auto,tool_only_ref,auto_style --rule-source description --pairs counterfact_P103:3:2,counterfact_P103:8:3,counterfact_P106:19:2,counterfact_P106:26:3,counterfact_P108:9:2,counterfact_P108:10:3,counterfact_P127:7:2,counterfact_P127:10:3"
  "1.1_FC_cf2|fc_ok|--run-id 1.1_FC_cf2 $M -- --arms v8_auto,v8x_auto,tool_only_ref,auto_style --rule-source description --pairs counterfact_P136:29:2,counterfact_P136:32:3,counterfact_P138:5:2,counterfact_P138:10:3,counterfact_P140:9:2,counterfact_P140:10:3,counterfact_P1412:17:2,counterfact_P1412:24:3"
  "1.1_FC_cf3|fc_ok|--run-id 1.1_FC_cf3 $M -- --arms v8_auto,v8x_auto,tool_only_ref,auto_style --rule-source description --pairs counterfact_P159:4:2,counterfact_P159:5:3,counterfact_P17:10:2,counterfact_P17:11:3,counterfact_P176:4:2,counterfact_P176:5:3,counterfact_P178:5:2,counterfact_P178:6:3"
  "1.1_FC_cf4|fc_ok|--run-id 1.1_FC_cf4 $M -- --arms v8_auto,v8x_auto,tool_only_ref,auto_style --rule-source description --pairs counterfact_P19:10:2,counterfact_P19:11:3,counterfact_P27:11:2,counterfact_P27:13:3,counterfact_P276:10:2,counterfact_P276:11:3,counterfact_P30:3:2,counterfact_P30:4:3"
  "1.1_FC_cf5@resume|fc_ok|--run-id 1.1_FC_cf5 $M -- --arms v8_auto,v8x_auto,tool_only_ref,auto_style --rule-source description --pairs counterfact_P36:3:2,counterfact_P36:4:3,counterfact_P364:5:2,counterfact_P364:15:3,counterfact_P37:5:2,counterfact_P37:6:3,counterfact_P39:16:2,counterfact_P39:18:3"
  "1.1_FC_cf6|fc_ok|--run-id 1.1_FC_cf6 $M -- --arms v8_auto,v8x_auto,tool_only_ref,auto_style --rule-source description --pairs counterfact_P407:5:2,counterfact_P407:6:3,counterfact_P413:8:2,counterfact_P413:15:3,counterfact_P495:17:2,counterfact_P495:18:3,counterfact_P641:2:2,counterfact_P641:4:3"
)
until [ -f "$FLAGS/fc_ok" ]; do sleep 120; done
if scripts/cs103.sh gpus 2>/dev/null | grep -q "RUNNING 1.1_M3e120_driver "; then
  echo "$(ts) fc_ok: stopping the e120 driver (and its 120b server and sessions) for the final check"
  scripts/cs103.sh stop 1.1_M3e120_driver 2>&1 | tail -2
  sleep 30
fi
tree_ok || { echo "$(ts) ALERT $TREE code hash is not $C: stop"; exit 2; }
echo "$(ts) start: ${#JOBS[@]} jobs, EST $EST GiB, cap $CAP GiB, at most $MAXC at once"
DONE=" "
for t in $(seq 2000); do
  left=0; launched=0
  snap=$(scripts/cs103.sh gpus 2>/dev/null)
  if [ "$(echo "$snap" | grep -c -E '^[1-4], ')" != 4 ] || ! echo "$snap" | grep -q '^RUNNING '; then
    echo "$(ts) card read incomplete (connection?): round skipped"; sleep 120; continue
  fi
  run=$(echo "$snap" | awk '/^RUNNING /{print $2}')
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
      u=$(echo "$snap" | awk -F', *' -v i="$ci" '$1 == i {print int(($2+0)/1024)}' | head -1); u=${u:-999}
      [ $((u + EST)) -le $((CAP - 8)) ] || continue        # 78: two jobs below their peak (2 x 26 = 52-60 GiB) must not
      [ $(((onc + 1) * EST)) -le $CAP ] || continue        # look like room for a third (55 + 30 = 85 passed the old rule)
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
