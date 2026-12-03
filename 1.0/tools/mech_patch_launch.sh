#!/bin/bash
# 1.1 MECHP (mechanism dissection, track P) launcher. Run it ON penguin, from /home/penguin/Flexible_WSP/repo.
#
#   bash 1.0/tools/mech_patch_launch.sh dry [patch ...]           job --dry-run (no model) from the working tree, foreground
#   bash 1.0/tools/mech_patch_launch.sh smoke [run-id] [patch]    smoke, detached (default: id 1.1_MECHP_smoke2,
#                                                                 patch antonym_gemini150_s0)
#   bash 1.0/tools/mech_patch_launch.sh main [patch ...]          1.1_MECHP_<patch> one after another (default: all 7),
#                                                                 detached. Primary controls = block direct writes
#                                                                 (amended registration 12-03 20:5x); the three readings
#                                                                 of the original wording are recorded as secondary.
#   --stage2 before the mode: stage 2 (registration 12-03 22:5x): the job also runs C5, C6, C7 and the extended
#   classification (--stage2); run ids 1.1_MECHP2_<patch> / 1.1_MECHP2_smoke*, experiment 1.1_MECHP2, scope
#   fwsp-mechp2-<mode>. Example: bash 1.0/tools/mech_patch_launch.sh --stage2 smoke 1.1_MECHP2_smoke times_2_opus_s0
#
# smoke/main: refuse unless HEAD == origin/main and the MECHP files are committed; build the code snapshot
# /home/penguin/Flexible_WSP/code/mechp_<commit> (git archive of 1.0/tools, 1.0/configs, 1.0/prereg and
# 1.0/ops/model_params.json; 1.0/runs, 1.0/cost and data are links to the shared folders, as code/fmdiag_42e7150);
# check the penguin gates (memory in use now + this job's limit <= 115 GiB, our live scope limits + this one <= 115 GiB,
# hottest GPU / thermal zone < 95 C); start the job in a systemd user scope fwsp-<name> with MemoryMax=16G and no swap,
# through 1.0/tools/run.py (manifest, status, ledger lines). Log: /home/penguin/Flexible_WSP/logs/<name>.out.
# Stop (our scope only): systemctl --user kill --signal=TERM fwsp-<name>.scope
set -eu
R=/home/penguin/Flexible_WSP
REPO=$R/repo
LIMIT=16; CAP=115; HOT=95
ALL="add_7_astra_s0 times_2_opus_s0 antonym_gemini150_s0 capital_fable_s2 past_tense_astra_s0 past_tense_fable_p50 en_fr_opus_s0"
FILES="1.0/tools/mech_patch.py 1.0/tools/mech_patch_tasks.py 1.0/tools/mech_patch_launch.sh"
die() { echo "[mechp-launch] $*" >&2; exit 65; }
PREFIX=1.1_MECHP; JOBX=""; NAMEP=mechp
if [ "${1:-}" = --stage2 ]; then PREFIX=1.1_MECHP2; JOBX="--stage2"; NAMEP=mechp2; shift; fi
MODE=${1:-}; [ "$#" -gt 0 ] && shift
case "$MODE" in
  dry) PATCHES=${*:-$ALL} ;;
  smoke) [ "$#" -le 2 ] || die "smoke takes at most a run id and a patch"
         if [ "$PREFIX" = 1.1_MECHP ]; then SMOKE_ID=${1:-1.1_MECHP_smoke2}; else SMOKE_ID=${1:-1.1_MECHP2_smoke}; fi
         PATCHES=${2:-antonym_gemini150_s0}
         case "$SMOKE_ID" in ${PREFIX}_smoke*) ;; *) die "smoke run id must start with ${PREFIX}_smoke" ;; esac ;;
  main) PATCHES=${*:-$ALL} ;;
  *) die "usage: $0 [--stage2] dry [patch ...] | smoke [run-id] [patch] | main [patch ...]" ;;
esac
for p in $PATCHES; do case " $ALL " in *" $p "*) ;; *) die "unknown patch $p" ;; esac; done
export HF_HOME=$R/hf_home TMPDIR=$R/tmp XDG_CACHE_HOME=$R/tmp/xdg TRITON_CACHE_DIR=$R/tmp/triton \
  CUDA_CACHE_PATH=$R/tmp/nv TORCHINDUCTOR_CACHE_DIR=$R/tmp/inductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
PY=$R/.venv/bin/python
cd "$REPO"

if [ "$MODE" = dry ]; then
  for p in $PATCHES; do "$PY" 1.0/tools/mech_patch.py --dry-run --patch "$p" --mem-limit-gib $LIMIT $JOBX; done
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

NAME=$NAMEP-$MODE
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
echo "[mechp-launch] gates ok: $USED GiB in use, our limits $OURS GiB, +$LIMIT GiB, hottest $TEMP C; snapshot $SNAP"

if [ "$MODE" = smoke ]; then
  CMD="'$PY' 1.0/tools/run.py --run-id $SMOKE_ID --job 1.0/tools/mech_patch.py --experiment $PREFIX --kind check \
--task $PATCHES --gpus 0 --git-commit $C --smoke -- --patch $PATCHES $JOBX"
else
  CMD="for p in $PATCHES; do '$PY' 1.0/tools/run.py --run-id ${PREFIX}_\$p --job 1.0/tools/mech_patch.py \
--experiment $PREFIX --kind check --task \$p --gpus 0 --git-commit $C -- --patch \$p $JOBX; done"
fi
mkdir -p $R/logs $R/tmp/xdg $R/tmp/nv
cd "$SNAP"
systemctl --user reset-failed fwsp-$NAME.scope 2>/dev/null || true
echo $LIMIT > $R/logs/$NAME.limit
setsid nohup systemd-run --user --scope --quiet --unit=fwsp-$NAME -p MemoryMax=${LIMIT}G -p MemorySwapMax=0 -- \
  bash -c "$CMD" > $R/logs/$NAME.out 2>&1 < /dev/null &
echo $! > $R/logs/$NAME.pid
echo "[mechp-launch] started fwsp-$NAME (pid $(cat $R/logs/$NAME.pid)), commit $C, log $R/logs/$NAME.out"
