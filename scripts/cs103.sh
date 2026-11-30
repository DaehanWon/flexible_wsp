#!/bin/bash
# Flexible_WSP on cs103 (user ubuntu). Everything this project writes on the server lives in ONE folder:
#   /data/daehan/Flexible_WSP/
#     code/<A.B>/<name>.ipynb   notebooks as uploaded (never edited on the server)
#     runs/<A.B_C>/              one folder per notebook run: the executed notebook, record.json, small outputs
#     data/                      datasets (MATH-500, GSM8K, IWIBench, ...)
#     models/                    edited weights, SAEs, decompositions (large)
#     logs/<name>.out|.pid       background job output and pid
#     tmp/                       TMPDIR and every cache (triton, vllm, uv, pip, xdg)
#     .venv/                     python environment
# Only the shared model cache /data/daehan/hf_home is outside (HF_HOME), because it is not project data.
#
#   scripts/cs103.sh run '<cmd>'            foreground, in the project folder, on CS103_DEVICES (default GPU3,GPU4)
#   scripts/cs103.sh bg <name> '<cmd>'      detached (setsid nohup); logs/<name>.out, logs/<name>.pid
#   scripts/cs103.sh put <repo-relative file> upload one file, sha256 checked on both sides
#   scripts/cs103.sh nb <code/A.B/x.ipynb>  upload the notebook and execute it in the background with nbconvert
#                                           (NB_GPU_FRAC set by the caller, 0 < f <= 0.95, is passed to the kernel)
#                                           (output notebook -> runs/<A.B_C>/, log -> logs/<A.B_C>.out)
#   scripts/cs103.sh get <A.B_C>            copy runs/<A.B_C>/ back to the repo (files under 20 MB)
#   scripts/cs103.sh pull <remote> <local>  rsync from inside the project folder only
#   scripts/cs103.sh gpus                   memory of GPU3/GPU4 only, /data free space, our background jobs
#
# HARD RULES enforced here (user, 2026-11-30 20:3x: "너 3,4번 쓰면돼 / cs103 / 저 두개만써"):
#   - GPU1-GPU4 only (user 2026-12-01 02:4x: "0번만 제외하고 1,2,3,4 풀로 써"), always by UUID. GPU0, MIG and other cards are never used or queried.
#   - nvidia-smi only with --id=<GPU1-4 UUID>; no --query-compute-apps; no MIG commands.
#   - no sudo/systemctl/apt/kill -9 -1/pkill -f/killall. Processes are ended by PID only, and only ours.
#   - no OOM: measure peak memory before a long run; check `gpus` before launching.
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PW_FILE="$REPO/../CREDENTIAL/DONOTREAD/CS103"          # passed with sshpass -f only; never read or printed
HOST=$(sed -n 's/^- host: *\([0-9.]*\).*/\1/p' "$REPO/../CREDENTIAL/CANREAD/CS103.md" | head -1)   # kept out of git
[ -n "$HOST" ] || { echo "cs103 host not found in CREDENTIAL/CANREAD/CS103.md" >&2; exit 66; }
USER=ubuntu
WORK=/data/daehan
R=$WORK/Flexible_WSP
GPU1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
GPU2=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
GPU3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
GPU4=GPU-6c3df329-6760-6320-4613-e6a25973be69
[ -f "$PW_FILE" ] || { echo "credential file missing" >&2; exit 66; }
SSH_OPTS="-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -p 22"
ssh_() { sshpass -f "$PW_FILE" ssh $SSH_OPTS "$USER@$HOST" "$@"; }
q() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }   # single-quote for the remote shell

guard_cmd() {
  case "$1" in
    *sudo*|*" su "*|*systemctl*|*reboot*|*shutdown*|*poweroff*|*"apt "*|*apt-get*|*dpkg*|*mount\ *|*mkfs*|*"kill -9 -1"*|*"pkill"*|*killall*|*"rm -rf /"*|*chown*|*usermod*|*passwd*|*"nvidia-smi -i"*|*"nvidia-smi mig"*|*"nvidia-smi -mig"*|*query-compute-apps*|*"nvidia-smi -q"*)
      echo "[cs103] blocked by HARD RULE" >&2; exit 65 ;;
  esac
  case "$1" in *nvidia-smi*)
    ids=$(printf '%s' "$1" | grep -o -- '--id=[^ ]*' || true)
    [ -n "$ids" ] || { echo "[cs103] HARD RULE: nvidia-smi needs --id=<GPU1-4 UUID>" >&2; exit 65; }
    for x in $(printf '%s' "$ids" | sed 's/--id=//' | tr ',' ' '); do
      case "$x" in "$GPU1"|"$GPU2"|"$GPU3"|"$GPU4") ;; *) echo "[cs103] HARD RULE: --id may name only GPU1-4" >&2; exit 65 ;; esac
    done ;;
  esac
}

devices() {
  DEVS="${CS103_DEVICES:-$GPU3,$GPU4}"
  for d in $(printf '%s' "$DEVS" | tr ',' ' '); do
    case "$d" in "$GPU1"|"$GPU2"|"$GPU3"|"$GPU4") ;; *) echo "[cs103] HARD RULE: only GPU1-4 by UUID (got $d)" >&2; exit 65 ;; esac
  done
}

ENV="export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HOME=$WORK/hf_home TMPDIR=$R/tmp XDG_CACHE_HOME=$R/tmp/xdg \
TRITON_CACHE_DIR=$R/tmp/triton VLLM_CACHE_ROOT=$R/tmp/vllm UV_CACHE_DIR=$R/tmp/uv PIP_CACHE_DIR=$R/tmp/pip \
TORCHINDUCTOR_CACHE_DIR=$R/tmp/inductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
FLASHINFER_WORKSPACE_BASE=$R/tmp/flashinfer CUDA_CACHE_PATH=$R/tmp/nv TORCH_EXTENSIONS_DIR=$R/tmp/torch_ext \
MPLCONFIGDIR=$R/tmp/mpl IPYTHONDIR=$R/tmp/ipython JUPYTER_RUNTIME_DIR=$R/tmp/jupyter_runtime JUPYTER_DATA_DIR=$R/tmp/jupyter_data \
OMP_NUM_THREADS=\${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=\${MKL_NUM_THREADS:-4} PATH=$R/.venv/bin:\$HOME/.local/bin:\$PATH"
MKD="mkdir -p $R/code $R/runs $R/data $R/models $R/logs $R/tmp/xdg $R/tmp/flashinfer $R/tmp/nv $R/tmp/mpl $R/tmp/ipython"

case "${1:-}" in
  run)
    [ "$#" -eq 2 ] || { echo "usage: $0 run '<cmd>'" >&2; exit 64; }
    guard_cmd "$2"; devices
    ssh_ "$MKD && cd $R && $ENV CUDA_VISIBLE_DEVICES=$DEVS; $2"
    ;;
  bg)
    [ "$#" -eq 3 ] || { echo "usage: $0 bg <name> '<cmd>'" >&2; exit 64; }
    case "$2" in *[!A-Za-z0-9_.-]*|'') echo "bad name: $2" >&2; exit 64 ;; esac
    guard_cmd "$3"; devices
    ssh_ "$MKD && cd $R && $ENV CUDA_VISIBLE_DEVICES=$DEVS; setsid nohup bash -c $(q "$3") > logs/$2.out 2>&1 < /dev/null & echo \$! > logs/$2.pid; echo started $2 pid \$(cat logs/$2.pid)"
    ;;
  put)
    [ "$#" -eq 2 ] && [ -f "$REPO/$2" ] || { echo "usage: $0 put <repo-relative file>" >&2; exit 64; }
    want=$(shasum -a 256 "$REPO/$2" | cut -d' ' -f1)
    ssh_ "$MKD && mkdir -p $(q "$R/$(dirname "$2")") && cat > $(q "$R/$2.part")" < "$REPO/$2"
    got=$(ssh_ "sha256sum $(q "$R/$2.part") | cut -d' ' -f1")
    [ "$want" = "$got" ] || { echo "[cs103] sha256 mismatch for $2" >&2; ssh_ "rm -f $(q "$R/$2.part")"; exit 70; }
    ssh_ "mv -f $(q "$R/$2.part") $(q "$R/$2")"; echo "put $2 sha256 ${want:0:12}"
    ;;
  nb)
    [ "$#" -eq 2 ] && [ -f "$REPO/$2" ] || { echo "usage: $0 nb code/A.B/<A.B_C title>.ipynb" >&2; exit 64; }
    V=$(basename "$2" .ipynb | cut -d' ' -f1)                # A.B_C
    FR=""                                                    # NB_GPU_FRAC from the caller's environment goes to the kernel
    if [ -n "${NB_GPU_FRAC:-}" ]; then
      awk -v f="$NB_GPU_FRAC" 'BEGIN { exit !(f + 0 > 0 && f + 0 <= 0.95) }' || { echo "bad NB_GPU_FRAC=$NB_GPU_FRAC" >&2; exit 64; }
      FR="NB_GPU_FRAC=$NB_GPU_FRAC "
    fi
    "$0" put "$2"
    sha=$(shasum -a 256 "$REPO/$2" | cut -d' ' -f1)
    "$0" bg "$V" "mkdir -p runs/$V && echo $sha > runs/$V/source.sha256 && date -u +%FT%TZ > runs/$V/started && ${FR}RUN_DIR=$R/runs/$V NB_VERSION=$V .venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 --output-dir runs/$V --output $(q "$(basename "$2")") $(q "$2") && date -u +%FT%TZ > runs/$V/finished && echo NOTEBOOK DONE"
    ;;
  get)
    [ "$#" -eq 2 ] || { echo "usage: $0 get <A.B_C>" >&2; exit 64; }
    mkdir -p "$REPO/runs/$2"
    sshpass -f "$PW_FILE" rsync -az --max-size=20m -e "ssh $SSH_OPTS" "$USER@$HOST:$R/runs/$2/" "$REPO/runs/$2/"
    ;;
  pull)
    [ "$#" -eq 3 ] || { echo "usage: $0 pull <remote> <local>" >&2; exit 64; }
    case "$2" in "$R"/*) ;; *) echo "[cs103] remote path must be under $R" >&2; exit 65 ;; esac
    case "$2" in *..*) echo "[cs103] bad path" >&2; exit 65 ;; esac
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$USER@$HOST:$2" "$3"
    ;;
  gpus)
    ssh_ "nvidia-smi --id=$GPU1,$GPU2,$GPU3,$GPU4 --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader; df -h $WORK | tail -1; \
      mkdir -p $R/logs; cd $R/logs && for f in *.pid; do [ -f \"\$f\" ] || continue; p=\$(cat \"\$f\"); if kill -0 \"\$p\" 2>/dev/null; then echo \"RUNNING \${f%.pid} pid \$p\"; fi; done"
    ;;
  stop)                                                     # end one of OUR background jobs: its whole process tree, by PID
    [ "$#" -eq 2 ] || { echo "usage: $0 stop <name>" >&2; exit 64; }
    case "$2" in *[!A-Za-z0-9_.-]*|'') echo "bad name: $2" >&2; exit 64 ;; esac
    ssh_ "cd $R && [ -f logs/$2.pid ] || { echo 'no such job'; exit 1; }; P=\$(cat logs/$2.pid); \
      desc() { for c in \$(ps -o pid= --ppid \$1); do echo \$c; desc \$c; done; }; \
      T=\"\$P \$(desc \$P | tr '\n' ' ')\"; echo \"stopping $2: \$T\"; kill -TERM \$T 2>/dev/null; sleep 10; \
      for p in \$T; do kill -0 \$p 2>/dev/null && { echo \"still alive \$p, KILL\"; kill -KILL \$p; }; done; echo stopped"
    ;;
  status)                                                   # for the dashboard: one machine-readable block
    ssh_ "echo '#gpu'; nvidia-smi --id=$GPU1,$GPU2,$GPU3,$GPU4 --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits; \
      echo '#disk'; df -BG --output=avail,size $WORK | tail -1; echo '#sizes'; mkdir -p $R/logs; for f in $R/logs/*.pid; do n=\$(basename \$f .pid); kill -0 \$(cat \$f) 2>/dev/null && [ -d $R/runs/\$n ] && echo \"\$n \$(du -sm $R/runs/\$n | cut -f1)\"; done; echo '#jobs'; mkdir -p $R/logs; cd $R/logs && for f in *.pid; do [ -f \"\$f\" ] || continue; \
      n=\${f%.pid}; p=\$(cat \"\$f\"); a=dead; kill -0 \"\$p\" 2>/dev/null && a=alive; \
      w=''; for lf in \$(ls -t ../runs/\$n/logs/*.log 2>/dev/null); do w=\$(grep -h '^\[worker\]' \$lf 2>/dev/null | tail -1); [ -n \"\$w\" ] && break; done; \
      l=\${w:-\$(tail -c 2000 \"\$n.out\" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*\$' | grep -v -E 'IPKernelApp|NbConvertApp' | tail -1)}; l=\$(printf '%s' \"\$l\" | cut -c1-160 | tr '\t' ' '); \
      echo \"\$n	\$a	\$(stat -c %Y \"\$n.out\" 2>/dev/null || echo 0)	\$l\"; done"
    ;;
  syncruns)                                                 # small run files only (record, progress, stamps)
    mkdir -p "$REPO/runs"
    sshpass -f "$PW_FILE" rsync -azu -e "ssh $SSH_OPTS" --include='*/' --include='record.json' --include='progress.json' \
      --include='started' --include='finished' --include='source.sha256' --exclude='*' "$USER@$HOST:$R/runs/" "$REPO/runs/"
    ;;
  *) echo "usage: $0 {run|bg|put|nb|get|pull|gpus|stop|status|syncruns}" >&2; exit 64 ;;
esac
