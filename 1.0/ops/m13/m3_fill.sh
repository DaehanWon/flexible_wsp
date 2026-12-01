#!/bin/bash
# main 12-02 05:0x (independent review 04:5x item 1: the cards M3 leaves must not stand idle; the code under 1.0/tools stays
# frozen until D and R end, so the filler is the same M3 interface with another editor, set by m3_driver.py arguments only).
# Exploratory (pre-registered in records/results/2026-12-01_2222_1.1_방법론_사전_계획.md 05:0x): Qwen3.5-0.8B + write_rule on the
# same 32 pairs, experiment 1.1_M3_e08, run ids 1.1_M3e08_qwen3.5-0.8b_*, bg names 1.1_M3e08_driver_<tag> (go.sh's R gate looks
# for 1.1_M3_driver*, so R is not held by the filler).
# Card choice: a card an M3 driver has left (GPU4 = a, GPU3 = b), < 3 GiB used, that E3-나 has not taken. E3-나 picks first:
# while E3-나 has no card yet (1.0/ops/m13/e3na_card.txt absent) the filler takes a card only when BOTH M3 cards are free (E3-나
# prefers GPU4, the filler then takes GPU3). Smoke gate: the driver runs one smoke per task kind and waits for
# tmp/ops_agent/m3_smoke_ok_e08<tag> on cs103, written by main after reading them.
#   nohup bash 1.0/ops/m13/m3_fill.sh >> 1.0/ops/m13/m3_fill.log 2>&1 &
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
G4=GPU-6c3df329-6760-6320-4613-e6a25973be69
ts() { TZ=Asia/Seoul date +%T; }
read -r H C < 1.0/ops/m13/cs103_code.txt
used_mib() { local v; v=$(scripts/cs103.sh gpus 2>/dev/null | awk -F', *' -v i="$1" '$1 == i {print $2+0}' | head -1); echo "${v:-99999}"; }
running() { scripts/cs103.sh gpus 2>/dev/null | grep -q "RUNNING $1 "; }
m3_left() {  # $1 tag a|b, $2 index: the M3 driver ran and ended, its card < 3 GiB
  ! running "1.1_M3_driver_$1" && [ "$(scripts/cs103.sh run "ls 1.0/runs | grep -c '^1.1_M3_server_qwen3.5-2b_$1'" 2>/dev/null | tail -1)" != 0 ] \
    && [ "$(used_mib "$2")" -lt 3072 ]
}
started=""
for t in $(seq 288); do
  e3=""; [ -s 1.0/ops/m13/e3na_card.txt ] && e3=$(cat 1.0/ops/m13/e3na_card.txt)
  if running 1.1_M1v4_cf_smoke || running 1.1_M1v4_cf_smoke2; then sleep 300; continue; fi   # review 7 item 2: its card is not recorded
  e3_over=""; [ -s 1.0/ops/m13/e3na_done.txt ] && e3_over=1                                   # review 7 item 3
  for pair in "a $G4 4 output_code_remapping,ifeval_english_lowercase" "b $G3 3 ifeval_json_format,counterfact_P131"; do
    set -- $pair
    case " $started " in *" $1 "*) continue ;; esac
    m3_left "$1" "$3" || continue
    if [ -z "$e3" ] && [ -z "$e3_over" ]; then
      other=$([ "$1" = a ] && echo "b 3" || echo "a 4"); set -- $pair; o_tag=${other% *}; o_idx=${other#* }
      m3_left "$o_tag" "$o_idx" || continue       # E3-나 has no card yet: leave this one to it unless both are free
      [ "$1" = a ] && continue                    # both free: E3-나 takes GPU4 (its first choice), the filler GPU3
    elif [ "$e3" = "$2" ] && { running 1.1_M1v4_cf1 || running 1.1_M1v4_cf2 || ! [ -s 1.0/ops/m13/e3na_done.txt ]; }; then
      continue                                    # E3-나's card while E3-나 runs there (or has not finished)
    fi
    [ "$(scripts/cs103.sh run ".venv/bin/python 1.0/tools/run.py --code-hash" 2>/dev/null | tail -1)" = "$C" ] \
      || { echo "$(ts) ALERT cs103 code hash is not $C: not starting"; exit 4; }
    scripts/cs103.sh run "cat > tmp/ops_agent/m3_driver_e08.py" < 1.0/ops/m13/m3_driver.py >/dev/null 2>&1   # review 7 item 4: own file
    scripts/cs103.sh bg "1.1_M3e08_driver_$1" ".venv/bin/python tmp/ops_agent/m3_driver_e08.py --uuid $2 --tasks $4 --tag e08$1 --editor qwen3.5-0.8b --pairs-editor qwen3.5-2b --experiment 1.1_M3_e08 --run-prefix 1.1_M3e08 --smoke-prefix 1.1_M3e08smoke_ --commit $H --code $C" 2>&1 | tail -1
    echo "$(ts) filler driver $1 (0.8B) started on card $3"
    started="$started $1"
  done
  [ "$(echo $started | wc -w)" -ge 2 ] && { echo "$(ts) both filler drivers started"; exit 0; }
  sleep 300
done
echo "$(ts) 24 h passed (started:$started)"
