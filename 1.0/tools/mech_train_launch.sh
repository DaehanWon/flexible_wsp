#!/bin/bash
# 1.1 MECHS (experiment S: same model and tasks as track P, only the editing method changes) launcher.
# Run it ON penguin, from /home/penguin/Flexible_WSP/repo.
#
#   bash 1.0/tools/mech_train_launch.sh dry [task]      job --dry-run (tokenizer only), foreground
#   bash 1.0/tools/mech_train_launch.sh smoke           1.1_MECHS_smoke: antonym, methods rank1,lora,raw, detached
#   bash 1.0/tools/mech_train_launch.sh main [task ...] 1.1_MECHS_<task>_<method> for rank1, lora, raw (default: all
#                                                       6 tasks), one after another, then 1.1_MECHS_agg; detached
#   bash 1.0/tools/mech_train_launch.sh agg             only 1.1_MECHS_agg, detached
#
# Same procedure as mech_patch_launch.sh: refuse unless HEAD == origin/main and the files are committed; code snapshot
# /home/penguin/Flexible_WSP/code/mechp_<commit>; penguin gates (memory in use + limit <= 115 GiB, our live limits +
# limit <= 115 GiB, hottest < 95 C); systemd user scope fwsp-mechs-<mode>, MemoryMax=24G, no swap; through run.py.
# Stop (our scope only): systemctl --user kill --signal=TERM fwsp-mechs-<mode>.scope
set -eu
R=/home/penguin/Flexible_WSP
REPO=$R/repo
LIMIT=24; CAP=115; HOT=95
TASKS="add_7 times_2 antonym capital past_tense en_fr"
FILES="1.0/tools/mech_train.py 1.0/tools/mech_patch.py 1.0/tools/mech_patch_tasks.py 1.0/tools/mech_train_launch.sh"
die() { echo "[mechs-launch] $*" >&2; exit 65; }
MODE=${1:-}; [ "$#" -gt 0 ] && shift
case "$MODE" in
  dry) SEL=${1:-} ;;
  smoke) [ "$#" -eq 0 ] || die "smoke takes no argument" ;;
  main) SEL=${*:-$TASKS}; for t in $SEL; do case " $TASKS " in *" $t "*) ;; *) die "unknown task $t" ;; esac; done ;;
  agg) ;;
  *) die "usage: $0 dry [task] | smoke | main [task ...] | agg" ;;
esac
export HF_HOME=$R/hf_home TMPDIR=$R/tmp XDG_CACHE_HOME=$R/tmp/xdg TRITON_CACHE_DIR=$R/tmp/triton \
  CUDA_CACHE_PATH=$R/tmp/nv TORCHINDUCTOR_CACHE_DIR=$R/tmp/inductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
PY=$R/.venv/bin/python
cd "$REPO"

if [ "$MODE" = dry ]; then
  if [ -n "$SEL" ]; then "$PY" 1.0/tools/mech_train.py --dry-run --task "$SEL" --mem-limit-gib $LIMIT
  else "$PY" 1.0/tools/mech_train.py --dry-run --mem-limit-gib $LIMIT; fi
  exit 0
fi

git fetch -q origin main
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] || die "HEAD != origin/main: pull (or push) first"
git diff --quiet HEAD -- $FILES || die "uncommitted changes in $FILES"
C=$(git rev-parse --short=7 HEAD)
SNAP=$R/code/mechp_$C
if [ ! -d "$SNAP" ]; then
  rm -rf "$SNAP.part"; mkdir -p "$SNAP.part/1.0/ops"
  git archive "$C" 1.0/tools 1.0/configs 1.0/prereg | tar -x -C "$SNAP.part"
  git show "$C:1.0/ops/model_params.json" > "$SNAP.part/1.0/ops/model_params.json"
  ln -s $R/1.0/runs "$SNAP.part/1.0/runs"; ln -s $R/1.0/cost "$SNAP.part/1.0/cost"; ln -s $R/data "$SNAP.part/data"
  mv "$SNAP.part" "$SNAP"
fi
for f in $FILES; do cmp -s "$REPO/$f" "$SNAP/$f" || die "snapshot $SNAP/$f differs from the working tree"; done

NAME=mechs-$MODE
systemctl --user is-active --quiet fwsp-$NAME.scope && die "fwsp-$NAME.scope is already running"
USED=$(free -g | awk '/Mem:/ {print $3}')
OURS=0
for f in $R/logs/*.limit; do
  [ -f "$f" ] || continue; n=$(basename "$f" .limit)
  systemctl --user is-active --quiet fwsp-$n.scope && OURS=$((OURS + $(cat "$f")))
done
TEMP=$( { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | grep -E '^[0-9]+$';
          for z in /sys/class/thermal/thermal_zone*/temp; do [ -r "$z" ] && echo $(( $(cat "$z") / 1000 )); done; } | sort -n | tail -1)
case "$USED$OURS$TEMP" in *[!0-9]*|'') die "could not read memory/temperature ($USED, $OURS, $TEMP)" ;; esac
[ "$TEMP" -lt $HOT ] || die "heat gate: $TEMP C >= $HOT C"
[ $((USED + LIMIT)) -le $CAP ] || die "memory gate: $USED GiB in use + $LIMIT GiB > $CAP GiB"
[ $((OURS + LIMIT)) -le $CAP ] || die "memory gate: our live limits $OURS GiB + $LIMIT GiB > $CAP GiB"
echo "[mechs-launch] gates ok: $USED GiB in use, our limits $OURS GiB, +$LIMIT GiB, hottest $TEMP C; snapshot $SNAP"

RUNPY="'$PY' 1.0/tools/run.py --job 1.0/tools/mech_train.py --experiment 1.1_MECHS --kind check --gpus 0 --git-commit $C"
AGG="$RUNPY --run-id 1.1_MECHS_agg -- --agg"
case "$MODE" in
  smoke) CMD="$RUNPY --run-id 1.1_MECHS_smoke --task antonym --smoke -- --task antonym --methods rank1,lora,raw" ;;
  main) CMD="for t in $SEL; do for m in rank1 lora raw; do $RUNPY --run-id 1.1_MECHS_\${t}_\$m --task \$t -- --task \$t \
--methods \$m; done; done; $AGG" ;;
  agg) CMD="$AGG" ;;
esac
mkdir -p $R/logs $R/tmp/xdg $R/tmp/nv
cd "$SNAP"
systemctl --user reset-failed fwsp-$NAME.scope 2>/dev/null || true
echo $LIMIT > $R/logs/$NAME.limit
setsid nohup systemd-run --user --scope --quiet --unit=fwsp-$NAME -p MemoryMax=${LIMIT}G -p MemorySwapMax=0 -- \
  bash -c "$CMD" > $R/logs/$NAME.out 2>&1 < /dev/null &
echo $! > $R/logs/$NAME.pid
echo "[mechs-launch] started fwsp-$NAME (pid $(cat $R/logs/$NAME.pid)), commit $C, log $R/logs/$NAME.out"
