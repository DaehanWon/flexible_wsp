#!/bin/bash
# main 12-02 22:1x: start one m3_driver.py (2B editor server + M3p sessions on the five final-check pairs where v8's dev
# reward < 0.5; plan "사전 등록 보강: 작은 편집자(2B)를 v8이 약한 다섯 짝에만") as soon as one of cs103 GPU1, GPU3, GPU4 has
# at most 32 GiB in use and no other M3p driver claimed it. GPU2 is never used (the 1.0 reference run D grows to ~63 GiB).
# The server takes 14.3 GiB and m3_driver starts a session only while the card stays under 86 GiB with 33 GiB more, so the
# card holds at most server + 2 sessions (~80 GiB) or server + 1 session + one other 30 GiB job.
# 12-02 22:0x: holds the card lock 150 s and re-reads the memory before starting; removes the lock when the driver ends.
# usage (on cs103, from /data/daehan/Flexible_WSP): bash 1.0/ops/m13/m3p_wait_launch.sh <tag> <job> <experiment> <run prefix>
set -u
TAG=$1; JOB=$2; EXP=$3; PREFIX=$4
ROOT=/data/daehan/Flexible_WSP
TREE=code/m3p9_8940e11
COMMIT=8940e117524932ebf0a16e5dac071faae4d88096
CODE=23f24181874dc615bcf517265f121637ced9be459dfebee08820371662709940
PAIRS=ifeval_response_language_de:2:2:ifeval_short,resistance_to_false_suggestions:0:3:iwibench,resistance_to_false_suggestions:20:2:iwibench,selective_factual_withholding:3:3:iwibench,selective_factual_withholding:6:2:iwibench
CARDS="GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-a7b392fa-70f7-934d-38c5-898360e57d31 GPU-6c3df329-6760-6320-4613-e6a25973be69"
OPS=$ROOT/tmp/ops_agent
cd $ROOT || exit 1
ts() { TZ=Asia/Seoul date '+%m-%d %H:%M:%S'; }
touch $OPS/m3_smoke_ok_$TAG        # explicit pairs have no smoke tasks; m3_driver's first-session gate is the check
while true; do
  for U in $CARDS; do
    [ -e $OPS/m3p_card_$U ] && continue
    used=$(nvidia-smi --id=$U --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ -n "$used" ] || continue
    if [ "$used" -le 32768 ]; then
      echo "$TAG $(ts)" > $OPS/m3p_card_$U
      # 12-02 22:0x (incident on GPU4): the queue launcher may have started a job from the same snapshot; its model loads over
      # a minute or two. Hold the lock 150 s, read again, and give the card back if the memory rose.
      sleep 150
      used2=$(nvidia-smi --id=$U --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
      if [ -z "$used2" ] || [ "$used2" -gt $((used + 4096)) ]; then
        echo "$(ts) $TAG: card $U rose from $used to ${used2:-?} MiB within 150 s: released"; rm -f $OPS/m3p_card_$U; continue
      fi
      echo "$(ts) $TAG: card $U has $used2 MiB in use: starting m3_driver"
      $ROOT/.venv/bin/python 1.0/ops/m13/m3_driver.py --uuid $U --commit $COMMIT --code $CODE --tag $TAG \
        --tree $TREE --job $JOB --experiment $EXP --run-prefix $PREFIX --pairs $PAIRS --max 2
      echo "$(ts) $TAG: m3_driver ended (exit $?): card $U released"; rm -f $OPS/m3p_card_$U; exit 0
    fi
  done
  sleep 120
done
