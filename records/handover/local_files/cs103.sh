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
#   1.0 (directive v2 §3.2, §4.1, §4.5): code lives in 1.0/ on the server too; the server copy has no git.
#   scripts/cs103.sh push10                 rsync 1.0/tools, 1.0/configs, 1.0/prereg (+ 1.0/ops/model_params.json) up
#   scripts/cs103.sh pull10                 liveness of every run lock -> 1.0/runs/_alive.json, then rsync back the small
#                                           files: 1.0/runs/*/{status,result,manifest}.json, .lock, 1.0/cost/ledger.jsonl,
#                                           and the 1.0_A diagnostics' 1.0/runs/*/diag_opt*.json (10-45 KB each)
#                                           and the 1.0_A selection summaries 1.0/runs/*/selection_summary.json (dashboard plan)
#   scripts/cs103.sh launch10 <run.py args> refuse if 1.0/tools|configs|prereg has uncommitted changes (except --dry-run),
#                                           push10, then start 1.0/tools/run.py on the server as background job <run_id>
#                                           (CS103_DEVICES picks the GPUs; `stop <run_id>` ends it)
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
# Shown on the status page only (theo 12-01 16:2x: "서버현황 5,6,7번까지 뜨게 해줘 cs103"): card-level numbers in hw/hwstream,
# no process lists. Never used to run anything: run/bg/nb/launch10 and the nvidia-smi guard still accept GPU1-4 only.
SHOW5=GPU-446f0d79-347a-62cb-f394-be4a9f8b410e
# theo 12-03 02:2x: "gpu cs103 5번도 써도돼. process 다 없어지면 사용 바로시작" -> GPU5 joins the run/query allowlist below.
# Launchers start on GPU5 only after its memory shows no other process (the 1.0/ops/m13/flags/gpu5_free gate).
GPU5=$SHOW5
SHOW6=GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419
SHOW7=GPU-cff86157-308b-5bfb-7f38-3a9801628cf9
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
      case "$x" in "$GPU1"|"$GPU2"|"$GPU3"|"$GPU4"|"$GPU5") ;; *) echo "[cs103] HARD RULE: --id may name only GPU1-5" >&2; exit 65 ;; esac
    done ;;
  esac
}

devices() {
  DEVS="${CS103_DEVICES:-$GPU3,$GPU4}"
  for d in $(printf '%s' "$DEVS" | tr ',' ' '); do
    case "$d" in "$GPU1"|"$GPU2"|"$GPU3"|"$GPU4"|"$GPU5") ;; *) echo "[cs103] HARD RULE: only GPU1-5 by UUID (got $d)" >&2; exit 65 ;; esac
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
    # a second launch under the same name must not overwrite the log and pid file of a run that is still alive
    # (12-01 09:52: two dispatchers launched one run id seconds apart; run.py refused the second, but its bg wrapper had
    # already replaced logs/<name>.pid, so status showed the live run as dead)
    ssh_ "$MKD && cd $R && if [ -s logs/$2.pid ] && [ -d /proc/\$(cat logs/$2.pid) ]; then echo \"[cs103] refused: $2 is already running (pid \$(cat logs/$2.pid))\"; exit 75; fi; $ENV CUDA_VISIBLE_DEVICES=$DEVS; setsid nohup bash -c $(q "$3") > logs/$2.out 2>&1 < /dev/null & echo \$! > logs/$2.pid; echo started $2 pid \$(cat logs/$2.pid)"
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
    ssh_ "nvidia-smi --id=$GPU1,$GPU2,$GPU3,$GPU4,$GPU5 --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader; df -h $WORK | tail -1; \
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
      echo '#disk'; df -BG --output=avail,size $WORK | tail -1; echo '#sizes'; mkdir -p $R/logs; for f in $R/logs/*.pid; do n=\$(basename \$f .pid); kill -0 \$(cat \$f) 2>/dev/null && grep -qaF -- \"\$n\" /proc/\$(cat \$f)/cmdline 2>/dev/null && [ -d $R/runs/\$n ] && echo \"\$n \$(du -sm $R/runs/\$n | cut -f1)\"; done; echo '#jobs'; mkdir -p $R/logs; cd $R/logs && for f in *.pid; do [ -f \"\$f\" ] || continue; \
      n=\${f%.pid}; p=\$(cat \"\$f\"); a=dead; kill -0 \"\$p\" 2>/dev/null && grep -qaF -- \"\$n\" /proc/\$p/cmdline 2>/dev/null && a=alive; \
      w=''; for lf in \$(ls -t ../runs/\$n/logs/*.log 2>/dev/null); do w=\$(grep -h '^\[worker\]' \$lf 2>/dev/null | tail -1); [ -n \"\$w\" ] && break; done; \
      l=\${w:-\$(tail -c 2000 \"\$n.out\" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*\$' | grep -v -E 'IPKernelApp|NbConvertApp' | tail -1)}; l=\$(printf '%s' \"\$l\" | cut -c1-160 | tr '\t' ' '); \
      echo \"\$n	\$a	\$(stat -c %Y \"\$n.out\" 2>/dev/null || echo 0)	\$l\"; done"
    ;;
  hw)                                                       # status page (1.0/status), read only: GPU1-7 numbers, host memory,
                                                            # /data space, our live jobs and the GPU UUIDs each was started with
    ssh_ "echo '#gpu'; nvidia-smi --id=$GPU1,$GPU2,$GPU3,$GPU4,$SHOW5,$SHOW6,$SHOW7 --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit --format=csv,noheader,nounits; \
      echo '#host'; free -m | awk '/Mem:/ {print \$2, \$3, \$7}'; echo \$(nproc) \$(cut -d' ' -f1-3 /proc/loadavg); \
      echo '#disk'; df -BG --output=avail,size $WORK | tail -1; \
      echo '#jobs'; cd $R/logs 2>/dev/null || exit 0; for f in *.pid; do [ -f \"\$f\" ] || continue; p=\$(cat \"\$f\"); kill -0 \"\$p\" 2>/dev/null || continue; \
        d=\$(tr '\0' '\n' < /proc/\$p/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p'); \
        echo \"\${f%.pid}	\$p	\$(stat -c %Y \"\${f%.pid}.out\" 2>/dev/null || echo 0)	\$d\"; done; true"
    ;;
  hwstream)                                                 # status page, read only: GPU1-7 numbers about every 3 s on ONE connection
                                                            # ('#gpu' rows, then '#end <epoch>' per sample). The remote loop ends by
                                                            # itself after 10 minutes, or at once when the connection drops (SIGPIPE);
                                                            # 1.0/status/collect.py then opens a new one.
    ssh_ "end=\$((\$(date +%s) + 600)); while [ \$(date +%s) -lt \$end ]; do echo '#gpu'; \
      nvidia-smi --id=$GPU1,$GPU2,$GPU3,$GPU4,$SHOW5,$SHOW6,$SHOW7 --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit --format=csv,noheader,nounits || exit 1; \
      echo \"#end \$(date +%s)\"; sleep 2.5; done"
    ;;
  syncruns)                                                 # small run files only (record, progress, stamps)
    mkdir -p "$REPO/runs"
    sshpass -f "$PW_FILE" rsync -azu -e "ssh $SSH_OPTS" --include='*/' --include='record.json' --include='progress.json' \
      --include='started' --include='finished' --include='source.sha256' --exclude='*' "$USER@$HOST:$R/runs/" "$REPO/runs/"
    ;;
  push10)
    cd "$REPO"
    ssh_ "mkdir -p $R/1.0/tools $R/1.0/configs $R/1.0/prereg $R/1.0/runs $R/1.0/cost $R/1.0/ops"
    for d in tools configs prereg; do
      sshpass -f "$PW_FILE" rsync -az --delete --exclude=__pycache__ --exclude='*.pyc' --exclude=.DS_Store \
        -e "ssh $SSH_OPTS" "1.0/$d/" "$USER@$HOST:$R/1.0/$d/"
    done
    if [ -f 1.0/ops/model_params.json ]; then
      sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" 1.0/ops/model_params.json "$USER@$HOST:$R/1.0/ops/model_params.json"
    fi
    echo "pushed 1.0/tools 1.0/configs 1.0/prereg"
    ;;
  pull10)
    ssh_ "cd $R && mkdir -p 1.0/runs 1.0/cost && touch 1.0/cost/ledger.jsonl && if [ -f 1.0/tools/run.py ]; then \
      .venv/bin/python 1.0/tools/run.py --alive > 1.0/runs/_alive.json.part && mv -f 1.0/runs/_alive.json.part 1.0/runs/_alive.json; fi; \
      nvidia-smi --id=$GPU1,$GPU2,$GPU3,$GPU4 --query-gpu=uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits > 1.0/runs/_gpus.csv.part 2>/dev/null && mv -f 1.0/runs/_gpus.csv.part 1.0/runs/_gpus.csv || true"
    mkdir -p "$REPO/1.0/runs" "$REPO/1.0/cost"
    # counts-only summaries of large outputs (calibration records hold private items; only counts leave the server)
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$REPO/1.0/ops/summarize_runs.py" "$USER@$HOST:$R/1.0/ops/summarize_runs.py" \
      && ssh_ "cd $R && .venv/bin/python 1.0/ops/summarize_runs.py 1.0/runs" || true
    sshpass -f "$PW_FILE" rsync -az --delete -e "ssh $SSH_OPTS" --exclude='/mlml_*/' --include='*/' --include='status.json' \
      --include='result.json' --include='manifest.json' --include='.lock' --include='_alive.json' \
      --include='calibration_summary.json' --include='progress.json' --include='_gpus.csv' --include='diag_opt*.json' \
      --include='selection_summary.json' --include='queue.json' --include='pairs.json' --exclude='*' \
      "$USER@$HOST:$R/1.0/runs/" "$REPO/1.0/runs/"
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$USER@$HOST:$R/1.0/cost/ledger.jsonl" "$REPO/1.0/cost/ledger.jsonl"
    ;;
  launch10)
    shift
    [ "$#" -ge 1 ] || { echo "usage: $0 launch10 --run-id <id> --job <noop|1.0/tools/x.py> [run.py args]" >&2; exit 64; }
    RID=""; prev=""; DRY=0
    for a in "$@"; do
      [ "$prev" = "--run-id" ] && RID=$a
      case "$a" in --run-id=*) RID=${a#--run-id=} ;; --dry-run) DRY=1 ;; esac
      prev=$a
    done
    case "$RID" in *[!A-Za-z0-9_.-]*|'') echo "launch10: bad or missing --run-id" >&2; exit 64 ;; esac
    cd "$REPO"
    DIRTY=0
    git diff --quiet HEAD -- 1.0/tools 1.0/configs 1.0/prereg || DIRTY=1
    [ -z "$(git ls-files --others --exclude-standard -- 1.0/tools 1.0/configs 1.0/prereg)" ] || DIRTY=1
    if [ "$DIRTY" = 1 ] && [ "$DRY" = 0 ]; then
      echo "[cs103] refused: uncommitted changes in 1.0/tools, 1.0/configs or 1.0/prereg (directive v2 §4.1); commit first" >&2; exit 67
    fi
    H=$(git rev-parse HEAD)
    C=$(python3 1.0/tools/run.py --code-hash)
    "$REPO/scripts/cs103.sh" push10
    # what code the server now runs (Builder B's queue follows it with --follow-pushes); only for a clean tree
    if [ "$DIRTY" = 0 ]; then
      ssh_ "mkdir -p $R/1.0/ops && printf '{\"commit\": \"%s\", \"code_hash\": \"%s\", \"at\": \"%s\"}\n' '$H' '$C' \"\$(TZ=Asia/Seoul date '+%Y-%m-%dT%H:%M:%S+09:00')\" > $R/1.0/ops/pushed.json.part && mv -f $R/1.0/ops/pushed.json.part $R/1.0/ops/pushed.json" || true
    fi
    A=""; for a in "$@"; do A="$A $(q "$a")"; done
    D=""; [ "$DIRTY" = 1 ] && D=" --git-dirty"
    CMD=".venv/bin/python 1.0/tools/run.py --git-commit $H --expect-code-hash $C$D$A"
    if [ "$DRY" = 1 ]; then "$REPO/scripts/cs103.sh" run "$CMD"; else "$REPO/scripts/cs103.sh" bg "$RID" "$CMD"; fi
    ;;
  *) echo "usage: $0 {run|bg|put|nb|get|pull|gpus|stop|status|hw|hwstream|syncruns|push10|pull10|launch10}" >&2; exit 64 ;;
esac
