#!/bin/bash
# Flexible_WSP on penguin (NVIDIA DGX Spark: GB10, aarch64, 121 GiB memory shared by CPU and GPU; user penguin).
# ONE project folder holds everything this project writes there, every cache and TMPDIR included:
#   /home/penguin/Flexible_WSP/{code,runs/<A.B_C>,data,models,logs,tmp,hf_home,.venv}
#
#   scripts/penguin.sh run '<cmd>'                     short command in the project folder (foreground)
#   scripts/penguin.sh bg <name> <GiB> '<cmd>'         detached, in a systemd scope with a hard memory limit; logs/<name>.out
#   scripts/penguin.sh put <repo-relative file>        upload one file (sha256 checked on both sides)
#   scripts/penguin.sh nb <code/A.B/x.ipynb> <GiB>     upload and execute the notebook with nbconvert under that limit
#                                                      (RUN_DIR=runs/<A.B_C>, log logs/<A.B_C>.out; failed -> runs/<A.B_C>/failed)
#   scripts/penguin.sh push <repo-relative dir>        copy a local folder to the same path in the project folder (rsync)
#   scripts/penguin.sh get <A.B_C>                     copy runs/<A.B_C>/ back (files under 20 MB)
#   NB_VENV=.venv_vllm scripts/penguin.sh nb ...       run a notebook in the vLLM venv (vLLM 0.34 + torch 2.14 cu130)
#   scripts/penguin.sh stop <name>                     end one of OUR jobs (its systemd scope fwsp-<name>)
#   scripts/penguin.sh status                          for the dashboard: memory, temperature, our jobs (name, alive/dead, log time, last line)
#   scripts/penguin.sh syncruns                        small run files (record, progress, stamps) into the repo's runs/
#
# HARD RULES enforced here (CREDENTIAL/CANREAD/PENGUIN.md, coordinator 2026-11-30 22:4x):
#   - the whole machine stays at or under 115 GiB: before a launch, memory in use now + the new job's limit <= 115,
#     and the limits of our live jobs + the new one <= 115. Every job runs in a scope with MemoryMax and no swap.
#   - heat guard: no launch while any GPU or thermal zone reads >= 95 C.
#   - the password is passed with sshpass -f only; never read or printed. No sudo, no kill-all; only our own scopes are stopped.
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PW_FILE="$REPO/../CREDENTIAL/DONOTREAD/PENGUIN"
HOST=penguin; USER=penguin
R=/home/penguin/Flexible_WSP
CAP=115            # GiB, whole machine
HOT=95             # degrees C
[ -f "$PW_FILE" ] || { echo "credential file missing" >&2; exit 66; }
SSH_OPTS="-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30"
ssh_() { sshpass -f "$PW_FILE" ssh $SSH_OPTS "$USER@$HOST" "$@"; }
q() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }
die() { echo "[penguin] $*" >&2; exit 65; }
guard_cmd() {
  case "$1" in
    *sudo*|*systemctl\ stop*|*reboot*|*shutdown*|*"apt "*|*apt-get*|*dpkg*|*"kill -9 -1"*|*pkill*|*killall*|*"rm -rf /"*|*passwd*)
      die "blocked by HARD RULE" ;;
  esac
}
ENV="export HF_HOME=$R/hf_home TMPDIR=$R/tmp XDG_CACHE_HOME=$R/tmp/xdg TRITON_CACHE_DIR=$R/tmp/triton PIP_CACHE_DIR=$R/tmp/pip \
UV_CACHE_DIR=$R/tmp/uv TORCHINDUCTOR_CACHE_DIR=$R/tmp/inductor CUDA_CACHE_PATH=$R/tmp/nv TORCH_EXTENSIONS_DIR=$R/tmp/torch_ext \
VLLM_CACHE_ROOT=$R/tmp/vllm FLASHINFER_WORKSPACE_BASE=$R/tmp/flashinfer MPLCONFIGDIR=$R/tmp/mpl IPYTHONDIR=$R/tmp/ipython \
JUPYTER_RUNTIME_DIR=$R/tmp/jupyter_runtime JUPYTER_DATA_DIR=$R/tmp/jupyter_data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=\${OMP_NUM_THREADS:-8} PATH=$R/.venv/bin:\$PATH \
CPATH=$R/tmp/uv_python/cpython-3.12.16-linux-aarch64-gnu/include/python3.12"
MKD="mkdir -p $R/code $R/runs $R/data $R/models $R/logs $R/hf_home $R/tmp/xdg $R/tmp/nv $R/tmp/mpl $R/tmp/ipython"

preflight() {      # $1 = GiB the new job may use; prints the reason and exits when the launch would break a rule
  ssh_ "used=\$(free -g | awk '/Mem:/ {print \$3}'); \
    ours=0; cd $R/logs 2>/dev/null && for f in *.limit; do [ -f \"\$f\" ] || continue; n=\${f%.limit}; \
      systemctl --user is-active --quiet fwsp-\$n.scope && ours=\$((ours + \$(cat \"\$f\"))); done; \
    t=\$( { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | grep -E '^[0-9]+\$'; \
           for z in /sys/class/thermal/thermal_zone*/temp; do [ -r \"\$z\" ] && echo \$(( \$(cat \"\$z\") / 1000 )); done; } | sort -n | tail -1); \
    echo \"\$used \$ours \${t:-0}\""
}
check_launch() {
  GB=$1
  read -r USED OURS TEMP <<EOF2
$(preflight)
EOF2
  case "$USED$OURS$TEMP" in *[!0-9]*|'') die "could not read memory/temperature ($USED, $OURS, $TEMP); not launching" ;; esac
  [ "$TEMP" -lt $HOT ] || die "heat guard: $TEMP C >= $HOT C; not launching"
  [ $((USED + GB)) -le $CAP ] || die "memory: ${USED} GiB in use + ${GB} GiB > ${CAP} GiB; not launching"
  [ $((OURS + GB)) -le $CAP ] || die "memory: our live limits ${OURS} GiB + ${GB} GiB > ${CAP} GiB; not launching"
  echo "[penguin] preflight ok: ${USED} GiB in use, our limits ${OURS} GiB, +${GB} GiB, hottest ${TEMP} C"
}

case "${1:-}" in
  run)
    [ "$#" -eq 2 ] || { echo "usage: $0 run '<cmd>'" >&2; exit 64; }
    guard_cmd "$2"
    ssh_ "$MKD && cd $R && $ENV; $2"
    ;;
  bg)
    [ "$#" -eq 4 ] || { echo "usage: $0 bg <name> <GiB> '<cmd>'" >&2; exit 64; }
    NAME=$2; GB=$3
    case "$NAME" in *[!A-Za-z0-9_.-]*|'') die "bad name" ;; esac
    case "$GB" in ''|*[!0-9]*) die "GiB must be an integer" ;; esac
    guard_cmd "$4"
    check_launch "$GB"
    ssh_ "$MKD && cd $R && $ENV; systemctl --user is-active --quiet fwsp-$NAME.scope && { echo 'job $NAME is already running'; exit 1; }; \
      systemctl --user reset-failed fwsp-$NAME.scope 2>/dev/null; echo $GB > logs/$NAME.limit; \
      setsid nohup systemd-run --user --scope --quiet --unit=fwsp-$NAME -p MemoryMax=${GB}G -p MemorySwapMax=0 -- bash -c $(q "$4") \
        > logs/$NAME.out 2>&1 < /dev/null & echo \$! > logs/$NAME.pid; echo started $NAME limit ${GB}G pid \$(cat logs/$NAME.pid)"
    ;;
  put)
    [ "$#" -eq 2 ] && [ -f "$REPO/$2" ] || { echo "usage: $0 put <repo-relative file>" >&2; exit 64; }
    want=$(shasum -a 256 "$REPO/$2" | cut -d' ' -f1)
    ssh_ "$MKD && mkdir -p $(q "$R/$(dirname "$2")") && cat > $(q "$R/$2.part")" < "$REPO/$2"
    got=$(ssh_ "sha256sum $(q "$R/$2.part") | cut -d' ' -f1")
    [ "$want" = "$got" ] || { ssh_ "rm -f $(q "$R/$2.part")"; die "sha256 mismatch for $2"; }
    ssh_ "mv -f $(q "$R/$2.part") $(q "$R/$2")"; echo "put $2 sha256 ${want:0:12}"
    ;;
  nb)
    [ "$#" -eq 3 ] && [ -f "$REPO/$2" ] || { echo "usage: $0 nb code/A.B/<A.B_C title>.ipynb <GiB>" >&2; exit 64; }
    NB=$2; GB=$3; V=$(basename "$NB" .ipynb | cut -d' ' -f1); VENV=${NB_VENV:-.venv}
    case "$VENV" in .venv|.venv_vllm) ;; *) die "NB_VENV must be .venv or .venv_vllm" ;; esac
    case "$GB" in ''|*[!0-9]*) die "GiB must be an integer" ;; esac
    check_launch "$GB"
    "$0" put "$NB"
    sha=$(shasum -a 256 "$REPO/$NB" | cut -d' ' -f1)
    FRAC=$(awk -v g="$GB" 'BEGIN { printf "%.3f", (g - 6) / 119.6 }')      # torch's own cap, below the scope limit (6 GiB for the CPU side)
    "$0" bg "$V" "$GB" "mkdir -p runs/$V && rm -f runs/$V/failed && echo $sha > runs/$V/source.sha256 && date -u +%FT%TZ > runs/$V/started && \
      if RUN_DIR=$R/runs/$V NB_VERSION=$V NB_GPU_FRAC=$FRAC PATH=$R/$VENV/bin:\$PATH $VENV/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=python3 --output-dir runs/$V --output $(q "$(basename "$NB")") $(q "$NB"); \
      then date -u +%FT%TZ > runs/$V/finished; echo NOTEBOOK DONE; else echo \$? > runs/$V/failed; echo NOTEBOOK FAILED; fi"
    ;;
  push)          # copy a repo-relative folder to the same place in the project folder (rsync)
    [ "$#" -eq 2 ] && [ -d "$REPO/$2" ] || { echo "usage: $0 push <repo-relative dir>" >&2; exit 64; }
    case "$2" in /*|*..*) die "bad path" ;; esac
    ssh_ "$MKD && mkdir -p $(q "$R/$2")"
    sshpass -f "$PW_FILE" rsync -az --checksum -e "ssh $SSH_OPTS" "$REPO/$2/" "$USER@$HOST:$R/$2/" && echo "pushed $2"
    ;;
  get)
    [ "$#" -eq 2 ] || { echo "usage: $0 get <A.B_C>" >&2; exit 64; }
    mkdir -p "$REPO/runs/$2"
    sshpass -f "$PW_FILE" rsync -az --max-size=20m -e "ssh $SSH_OPTS" "$USER@$HOST:$R/runs/$2/" "$REPO/runs/$2/"
    ;;
  stop)
    [ "$#" -eq 2 ] || { echo "usage: $0 stop <name>" >&2; exit 64; }
    case "$2" in *[!A-Za-z0-9_.-]*|'') die "bad name" ;; esac
    ssh_ "systemctl --user is-active --quiet fwsp-$2.scope || { echo 'no such running job'; exit 1; }; systemctl --user kill --signal=TERM fwsp-$2.scope; \
      sleep 10; systemctl --user is-active --quiet fwsp-$2.scope && systemctl --user kill --signal=KILL fwsp-$2.scope; echo stopped $2"
    ;;
  status)
    ssh_ "echo '#mem'; free -g | awk '/Mem:/ {print \$2, \$3}'; echo '#temp'; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null; \
      echo '#jobs'; cd $R/logs 2>/dev/null || exit 0; for f in *.limit; do [ -f \"\$f\" ] || continue; n=\${f%.limit}; a=dead; \
      systemctl --user is-active --quiet fwsp-\$n.scope && a=alive; w=''; for lf in \$(ls -t ../runs/\$n/logs/*.log 2>/dev/null); do w=\$(grep -h '^\[worker\]' \$lf 2>/dev/null | tail -1); [ -n \"\$w\" ] && break; done; w=\$(printf '%s' \"\$w\" | cut -c1-160 | tr '\t' ' '); \
      echo \"\$n	\$a	\$(stat -c %Y \$n.out 2>/dev/null || echo 0)	\${w:-\$(tail -c 300 \$n.out 2>/dev/null | tr '\r\n' '  ' | cut -c1-160)}\"; done"
    ;;
  hw)                                                       # status page (1.0/status), read only: memory (MiB), GPU, every thermal zone, load, disk, our live jobs
    ssh_ "echo '#mem'; free -m | awk '/Mem:/ {print \$2, \$3, \$7}'; \
      echo '#gpu'; nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null; \
      echo '#zones'; for z in /sys/class/thermal/thermal_zone*; do [ -r \$z/temp ] && echo \"\$(cat \$z/type 2>/dev/null)	\$(cat \$z/temp 2>/dev/null)\"; done; \
      echo '#load'; echo \$(nproc) \$(cut -d' ' -f1-3 /proc/loadavg); echo '#disk'; df -BG --output=avail,size $R | tail -1; \
      echo '#jobs'; cd $R/logs 2>/dev/null || exit 0; for f in *.limit; do [ -f \"\$f\" ] || continue; n=\${f%.limit}; \
        systemctl --user is-active --quiet fwsp-\$n.scope || continue; echo \"\$n	\$(cat \$f)	\$(stat -c %Y \$n.out 2>/dev/null || echo 0)\"; done; true"
    ;;
  hwstream)                                                 # status page, read only: memory, GPU, every thermal zone and load about every
                                                            # 3 s on ONE connection ('#end <epoch>' after each sample); the remote loop
                                                            # ends by itself after 10 minutes or at once when the connection drops
    ssh_ "end=\$((\$(date +%s) + 600)); while [ \$(date +%s) -lt \$end ]; do echo '#mem'; free -m | awk '/Mem:/ {print \$2, \$3, \$7}'; \
      echo '#gpu'; nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null; \
      echo '#zones'; for z in /sys/class/thermal/thermal_zone*; do [ -r \$z/temp ] && echo \"\$(cat \$z/type 2>/dev/null)	\$(cat \$z/temp 2>/dev/null)\"; done; \
      echo '#load'; echo \$(nproc) \$(cut -d' ' -f1-3 /proc/loadavg); echo \"#end \$(date +%s)\"; sleep 2.5; done"
    ;;
  syncruns)                                                 # small run files only (record, progress, stamps) into the repo's runs/
    mkdir -p "$REPO/runs"
    sshpass -f "$PW_FILE" rsync -azu -e "ssh $SSH_OPTS" --include='*/' --include='record.json' --include='progress.json' \
      --include='started' --include='finished' --include='failed' --include='source.sha256' --exclude='*' "$USER@$HOST:$R/runs/" "$REPO/runs/" 2>/dev/null || true
    ;;
  *) echo "usage: $0 {run|bg|put|push|nb|get|stop|status|hw|hwstream|syncruns}" >&2; exit 64 ;;
esac
