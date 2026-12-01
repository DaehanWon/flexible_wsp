#!/bin/bash
# Flexible_WSP on the MLML lab servers (bengio, and hinton if ever needed; never lecun: user rule 2026-12-01; user daehan), with the lab's rules enforced
# (CREDENTIAL/CANREAD/MLML.md and each server's /etc/slurm/templates/gpu-agent-guide.md, which wins).
# Passwords are passed with sshpass -f only; never read or print the credential files.
#
# ONE project folder per server: /work/daehan/Flexible_WSP/{code,runs/<A.B_C>,data,models,logs,tmp,.venv}
#
#   scripts/mlml.sh <server> status                 our jobs and all my jobs on every MLML cluster (sq-all), GPUs per node, /work
#   scripts/mlml.sh <server> run '<cmd>'            short shell command, CPU only, in the project folder
#   scripts/mlml.sh <server> cpu <name> '<cmd>'     long CPU-only command, detached, nice -n 10, threads <= 16; logs/<name>.out
#   scripts/mlml.sh <server> put <repo-relative file>   upload one file (sha256 checked)
#   scripts/mlml.sh <server> nb <code/A.B/x.ipynb> --mem <M> --time <T> [--cpus C]
#                                                   one Slurm batch job, ONE GPU, executing the notebook with nbconvert
#                                                   (RUN_DIR=runs/<A.B_C>, log logs/<A.B_C>.out, --requeue, TERM 10 min before the limit)
#   scripts/mlml.sh <server> py --mem <M> --time <T> [--cpus C] -- <run.py args>
#                                                   1.0: one Slurm batch job, ONE GPU, running 1.0/tools/run.py (like cs103.sh launch10)
#   scripts/mlml.sh <server> pyn [--dry-run] <spec file>
#                                                   1.0: up to 3 such jobs, one per spec line, with one queue count before
#                                                   and one after (--dry-run: print the sbatch texts and GPU count only)
#   scripts/mlml.sh <server> pull10 <run_id>        1.0: that run folder (files under 20 MB) and the server ledger -> 1.0/runs/mlml_<server>/
#   scripts/mlml.sh <server> cancel <jobid>         cancels one of OUR jobs (mine on this server and named fwsp_*)
#   scripts/mlml.sh <server> push <repo-relative dir>  copies a local folder to the same path in the project folder (rsync)
#   scripts/mlml.sh <server> get <A.B_C>            copies runs/<A.B_C>/ back (files under 20 MB)
#   scripts/mlml.sh <server> syncruns               small run files (record, progress, stamps) into the repo's runs/
#
# HARD RULES enforced here:
#   - GPU only through Slurm batch jobs submitted on the server itself (never srun --pty / salloc / picking a GPU).
#   - Flexible_WSP holds at most 4 MLML GPUs (theo 2026-12-01 04:0x), and all my jobs together at most 4. Counted with sq-all
#     before every submission and again a minute after it; over the limit (or unreadable) -> the new job is cancelled
#     (pyn: one count before and one after for all its jobs; over the limit -> all of them are cancelled). Cancelling uses
#     the job ids this call got from sbatch only (scancel <id>), never another queue read.
#   - squeue / sq-all at most once a minute (stamp shared with the other projects); never sacct, sacctmgr, sshare, sprio, scontrol.
#     Submissions go first (theo 2026-12-01 10:00, request mlml-squeue-share (가)): every queue reader but hw (py, pyn, nb,
#     status, cancel) leaves a marker
#     ../.mlml_submit_waiting.<pid> (epoch, pid, server) from the moment it waits for a queue read until right after it (and
#     during the minute before the recount); every exit removes it (trap). While any marker is at most 3 minutes old, hw does
#     not read the queue: it repeats its last good read (../.mlml_hw_queue_cache.<server>, at most 10 minutes old) under a
#     '#cached' section, so the status page shows MLML a little late instead of pushing a submission back by a minute.
#   - every job has -t; memory per GPU <= 80% (the notebook gets NB_GPU_FRAC=0.78); --mem is given explicitly.
#   - files only under /work/daehan (never /data, the shared NFS); no sudo/systemctl/kill -9 -1/pkill/killall.
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
CRED="$REPO/../CREDENTIAL"
SERVER=${1:-}; shift || true
case "$SERVER" in
  hinton|bengio) ;;
  lecun) echo "[mlml] lecun is not used (user rule 2026-12-01 01:2x): use bengio, or hinton if ever needed" >&2; exit 65 ;;
  *) echo "usage: $0 {hinton|bengio} <command> ..." >&2; exit 64 ;;
esac
HOST=$(awk -F'|' -v s="$SERVER" '{gsub(/ /, "", $2); gsub(/ /, "", $3)} $2 == s {print $3}' "$CRED/CANREAD/MLML.md" | head -1)
[ -n "$HOST" ] || { echo "host of $SERVER not found in CREDENTIAL/CANREAD/MLML.md" >&2; exit 66; }
PW_FILE="$CRED/DONOTREAD/MLML_$(printf '%s' "$SERVER" | tr '[:lower:]' '[:upper:]')"
[ -f "$PW_FILE" ] || { echo "credential file missing for $SERVER" >&2; exit 66; }
USER=daehan
WORK=/work/daehan
R=$WORK/Flexible_WSP
MAX_TOTAL=4          # all my jobs on every MLML cluster (every project)
MAX_OURS=4           # Flexible_WSP's share (theo 2026-12-01 04:0x: MLML up to 4 cards)
PREFIX=fwsp_
SQ_STAMP="$REPO/../.mlml_squeue_stamp"; SQ_GAP=61
SUB_MARK="$REPO/../.mlml_submit_waiting"; SUB_FRESH=180; SUB_ON=0      # + .<pid>; SUB_ON=1 in every queue reader but hw
HW_CACHE="$REPO/../.mlml_hw_queue_cache.$SERVER"; HW_CACHE_MAX=600     # hw's last good sq-all lines; line 1 = read time
SSH_OPTS="-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -p 22"
ssh_() { sshpass -f "$PW_FILE" ssh $SSH_OPTS "$USER@$HOST" "$@"; }
q() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }
die() { echo "[mlml] $*" >&2; exit 65; }
ENV="export TMPDIR=$R/tmp XDG_CACHE_HOME=$R/tmp/xdg HF_HOME=$WORK/hf_home TRITON_CACHE_DIR=$R/tmp/triton VLLM_CACHE_ROOT=$R/tmp/vllm \
FLASHINFER_WORKSPACE_BASE=$R/tmp/flashinfer CUDA_CACHE_PATH=$R/tmp/nv TORCH_EXTENSIONS_DIR=$R/tmp/torch_ext UV_CACHE_DIR=$R/tmp/uv \
PIP_CACHE_DIR=$R/tmp/pip MPLCONFIGDIR=$R/tmp/mpl IPYTHONDIR=$R/tmp/ipython JUPYTER_RUNTIME_DIR=$R/tmp/jupyter_runtime \
JUPYTER_DATA_DIR=$R/tmp/jupyter_data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=$R/.venv/bin:\$HOME/.local/bin:\$PATH"
MKD="mkdir -p $R/code $R/runs $R/data $R/models $R/logs $R/tmp/xdg $R/tmp/flashinfer $R/tmp/nv $R/tmp/mpl $R/tmp/ipython"

guard_cmd() {
  case "$1" in
    *sudo*|*systemctl*|*reboot*|*shutdown*|*"apt "*|*apt-get*|*dpkg*|*"kill -9 -1"*|*pkill*|*killall*|*"rm -rf /"*|*passwd*|\
    *scontrol*|*sacct*|*sshare*|*sprio*|*srun*|*salloc*|*sbatch*|*scancel*|*squeue*|*sq-all*|*nvidia-smi*|*CUDA_VISIBLE_DEVICES*|\
    *SLURM_CONF*|*docker*|*" /data/"*|*"=/data/"*|*"'/data/"*|*'"/data/'*)
      die "blocked by HARD RULE (GPU only via 'nb'; queue via 'status'; never /data, Slurm admin or kill-all commands)" ;;
  esac
}
mark_on()  { [ "$SUB_ON" != 1 ] || echo "$(date +%s) $$ $SERVER" > "$SUB_MARK.$$"; }   # waiting for a queue read
mark_off() { [ "$SUB_ON" != 1 ] || rm -f "$SUB_MARK.$$"; }                            # that read is done
sq_wait() {    # every squeue/sq-all: at most once a minute (servers' guide); the stamp is shared with the other projects.
               # 'sq_wait peek' only waits (no stamp): callers wait in their own shell before $(counts), because bash holds
               # a TERM back while it reads a $( ) once an EXIT trap is set, so a wait inside $(counts) could not be killed
  mark_on
  while :; do
    now=$(date +%s); last=$(cat "$SQ_STAMP" 2>/dev/null || echo 0); case "$last" in ''|*[!0-9]*) last=0 ;; esac
    left=$((last + SQ_GAP - now)); [ "$left" -gt 0 ] || break
    echo "[mlml] the queue was read $((now - last)) s ago; waiting $left s" >&2; sleep "$left"
    [ ! -f "$SUB_MARK.$$" ] || mark_on    # keep it fresh, but never re-create it (a killed py's orphaned $(counts) subshell)
  done
  [ "${1:-}" = peek ] || date +%s > "$SQ_STAMP"
}
sub_waiting() {  # true when a py/pyn call (any project folder, any pid) waits for its queue read: a marker <= SUB_FRESH s old
  local f t now; now=$(date +%s)
  for f in "$SUB_MARK".*; do
    [ -f "$f" ] || continue
    read -r t _ 2>/dev/null < "$f" || continue
    case "$t" in ''|*[!0-9]*) continue ;; esac
    [ $((now - t)) -ge 0 ] && [ $((now - t)) -le "$SUB_FRESH" ] && return 0
  done
  return 1
}
hw_cache_ok() {  # true when hw has a usable earlier read: the cache exists, its first line is the read time, <= HW_CACHE_MAX s old
  local t now; [ -f "$HW_CACHE" ] || return 1
  read -r t 2>/dev/null < "$HW_CACHE" || return 1
  case "$t" in ''|*[!0-9]*) return 1 ;; esac
  now=$(date +%s); [ $((now - t)) -ge 0 ] && [ $((now - t)) -le "$HW_CACHE_MAX" ]
}
hw_turn() {    # hw's queue read: the same once-a-minute stamp as sq_wait, but it steps aside (returns 1, no read, stamp
               # untouched) whenever a py/pyn call is waiting and a usable cache exists, also when that call starts mid-wait
  local said=0 now last left
  while :; do
    if sub_waiting && hw_cache_ok; then return 1; fi
    now=$(date +%s); last=$(cat "$SQ_STAMP" 2>/dev/null || echo 0); case "$last" in ''|*[!0-9]*) last=0 ;; esac
    left=$((last + SQ_GAP - now)); [ "$left" -gt 0 ] || break
    [ "$said" = 1 ] || echo "[mlml] the queue was read $((now - last)) s ago; waiting $left s" >&2; said=1
    sleep $((left < 5 ? left : 5))
  done
  date +%s > "$SQ_STAMP"
}
my_jobs() {    # all my jobs on every cluster: 'id|name|gres|partition|state'; ERR when any cluster did not answer
  sq_wait
  out=$(ssh_ "{ sq-all -u $USER -h -o '%i|%j|%b|%P|%T' 2>&1 1>&3 | sed 's/^/SQERR /'; } 3>&1; echo SQUEUE_OK" 2>/dev/null) || { mark_off; echo ERR; return 0; }
  mark_off
  case "$out" in *SQUEUE_OK*) ;; *) echo ERR; return 0 ;; esac
  printf '%s\n' "$out" | grep -q '^SQERR' && { echo ERR; return 0; }
  printf '%s\n' "$out" | grep -v '^SQUEUE_OK$' | grep . || true
}
count_gpus() { awk -F'|' '{ n = 0; if (match($3, /gpu(:[A-Za-z0-9_.-]+)?[:=][0-9]+/)) { s = substr($3, RSTART, RLENGTH); sub(/.*[:=]/, "", s); n = s + 0 }
                            if ($1 ~ /\[/) arr = 1; t += n } END { if (arr) print "ARRAY"; else print t + 0 }'; }
counts() {     # prints "<all my GPUs> <ours>" or dies when unreadable
  J=$(my_jobs); [ "$J" != ERR ] || die "cannot read the queues (sq-all); not submitting"
  A=$(printf '%s\n' "$J" | grep . | count_gpus); O=$(printf '%s\n' "$J" | grep . | awk -F'|' -v p="$PREFIX" 'index($2, p) == 1' | count_gpus)
  case "$A$O" in *ARRAY*|*[!0-9]*) die "job array or unreadable count ($A, $O)" ;; esac
  echo "$A $O"
}

# ---- 1.0 run.py jobs (py: one job; pyn: up to 3 jobs with one count before and one after). Both build and submit the
# sbatch text with the same functions, so the two paths cannot drift apart.
py_parse() {   # one py argument set "--mem M --time T [--cpus C] -- <run.py args>" -> PY_MEM PY_TIME PY_CPUS PY_RID PY_ARGS
  PY_MEM=""; PY_TIME=""; PY_CPUS=8
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do case "$1" in --mem) PY_MEM=$2; shift 2 ;; --time) PY_TIME=$2; shift 2 ;; --cpus) PY_CPUS=$2; shift 2 ;; *) die "unknown option $1" ;; esac; done
  [ "${1:-}" = "--" ] && shift
  case "$PY_MEM" in [0-9]*G) ;; *) die "--mem like 64G is required (measure first; no OOM)" ;; esac
  case "$PY_TIME" in [0-9]*:[0-9][0-9]:[0-9][0-9]|[0-9]*-[0-9]*:[0-9][0-9]:[0-9][0-9]) ;; *) die "--time [D-]HH:MM:SS is required (never infinite)" ;; esac
  case "$PY_CPUS" in *[!0-9]*|'') die "bad --cpus" ;; esac
  PY_RID=""; prev=""; for a in "$@"; do [ "$prev" = "--run-id" ] && PY_RID=$a; prev=$a; done
  case "$PY_RID" in *[!A-Za-z0-9_.-]*|'') die "py: bad or missing --run-id" ;; esac
  PY_ARGS=""; for a in "$@"; do PY_ARGS="$PY_ARGS $(q "$a")"; done
  guard_cmd "$PY_ARGS"
}
py_code() {    # refuses uncommitted 1.0/tools|configs|prereg (directive v2 §4.1); sets PY_H (commit) and PY_C (code hash)
  cd "$REPO"
  git diff --quiet HEAD -- 1.0/tools 1.0/configs 1.0/prereg && [ -z "$(git ls-files --others --exclude-standard -- 1.0/tools 1.0/configs 1.0/prereg)" ] \
    || die "refused: uncommitted changes in 1.0/tools, 1.0/configs or 1.0/prereg (directive v2 §4.1); commit first"
  PY_H=$(git rev-parse HEAD); PY_C=$(python3 1.0/tools/run.py --code-hash)
}
py_push() {    # the committed code (+ 1.0/ops/model_params.json) to the server's project folder
  ssh_ "$MKD && mkdir -p $R/1.0/tools $R/1.0/configs $R/1.0/prereg $R/1.0/runs $R/1.0/cost $R/1.0/ops"
  for d in tools configs prereg; do
    sshpass -f "$PW_FILE" rsync -az --delete --exclude=__pycache__ --exclude='*.pyc' --exclude=.DS_Store -e "ssh $SSH_OPTS" "1.0/$d/" "$USER@$HOST:$R/1.0/$d/"
  done
  if [ -f 1.0/ops/model_params.json ]; then sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" 1.0/ops/model_params.json "$USER@$HOST:$R/1.0/ops/model_params.json"; fi
}
py_batch() {   # the sbatch text of one run.py job: $1 run id, $2 --mem, $3 --time, $4 --cpus, $5 quoted run.py args
  local RID=$1 MEM=$2 TIME=$3 CPUS=$4 A=$5 H=$PY_H C=$PY_C NAME="${PREFIX}$1"
  printf '%s' "#!/bin/bash
#SBATCH --job-name=$NAME
#SBATCH --partition=$SERVER
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=$CPUS
#SBATCH --mem=$MEM
#SBATCH --time=$TIME
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@600
#SBATCH --output=$R/logs/$RID.out
cd $R
$ENV WSP_GPU_FRAC=0.78 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$CPUS MKL_NUM_THREADS=$CPUS CUDA_DEVICE_ORDER=PCI_BUS_ID
echo \"[slurm] job \$SLURM_JOB_ID on \$(hostname) gpu \$CUDA_VISIBLE_DEVICES start \$(TZ=Asia/Seoul date '+%F %T KST')\"
( while :; do echo \"[mem] \$(TZ=Asia/Seoul date +%T) gpu \$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1) MiB, host RSS \$(ps -o rss= -u $USER | awk '{s+=\$1} END {printf \"%.1f\", s/1048576}') GiB\"; sleep 60; done ) &
MEMPID=\$!
if [ -f 1.0/runs/$RID/manifest.json ]; then
  .venv/bin/python 1.0/tools/run.py --resume --run-id $RID &
else
  .venv/bin/python 1.0/tools/run.py --git-commit $H --expect-code-hash $C$A &
fi
PYPID=\$!
trap 'echo \"[slurm] TERM: forwarding to run.py\"; kill -TERM \$PYPID 2>/dev/null' TERM
wait \$PYPID; rc=\$?; wait \$PYPID 2>/dev/null; kill \$MEMPID 2>/dev/null
echo \"[slurm] run.py exit \$rc\"
exit \$rc"
}
py_submit() {  # $1 run id, $2 sbatch text -> prints the job id (exit status of the remote sbatch)
  ssh_ "$MKD && cat > $R/logs/$1.sbatch && cd $R && sbatch --parsable $R/logs/$1.sbatch" <<<"$2"
}
cancel_own() { # py/nb over the limit: cancels the job THIS call just submitted by its id only, like pyn (no queue read, so
               # no squeue outside the once-a-minute rule); prints what happened, for the die message
  case "$1" in
    ''|*[!0-9]*) echo "NOT cancelled: sbatch returned '$1', not a job id (check with 'status')" ;;
    *) if ssh_ "scancel '$1'" >&2; then echo "cancelled job $1"; else echo "scancel $1 FAILED (check with 'status')"; fi ;;
  esac
}
sub_start() {  # every queue reader but hw (py, pyn, nb, status, cancel): from here on each of its queue reads leaves the
               # waiting marker while it waits (hw steps aside); any exit removes it
  SUB_ON=1     # (bash runs the EXIT trap on an untrapped TERM too and still dies at once; INT/HUP get an explicit exit)
  trap mark_off EXIT; trap 'exit 129' HUP; trap 'exit 130' INT
}
counts_before() {  # sets NA (all my GPUs) and NO (ours) before a submission; call it directly, not in $( ), so that an
  local c          # unreadable queue stops THIS shell (a die inside $(counts) alone would only end the subshell)
  sq_wait peek
  c=$(counts) || die "cannot read the queues (sq-all); not submitting"
  case "$c" in *[!0-9\ ]*|'') die "unreadable count '$c'; not submitting" ;; esac
  read -r NA NO <<<"$c"
}

case "${1:-}" in
  status)
    sub_start; sq_wait peek     # like py/pyn: hw steps aside while we wait, so a status call gets the next free minute
    J=$(my_jobs)
    echo "my jobs on every MLML cluster (id|name|gres|partition|state):"; [ "$J" = ERR ] && echo "  (unreadable)" || printf '%s\n' "$J" | sed 's/^/  /'
    if [ "$J" != ERR ]; then
      echo "GPUs: all my jobs $(printf '%s\n' "$J" | grep . | count_gpus) / $MAX_TOTAL, Flexible_WSP $(printf '%s\n' "$J" | grep . | awk -F'|' -v p="$PREFIX" 'index($2, p) == 1' | count_gpus) / $MAX_OURS"
    fi
    ssh_ "sinfo-all -N -O NodeList:12,StateLong:12,Gres:26,GresUsed:34 2>/dev/null | grep -E '^(NODELIST|hinton|bengio|lecun) '; df -h $WORK | tail -1"
    ;;
  run)
    [ "$#" -eq 2 ] || { echo "usage: $0 $SERVER run '<cmd>'" >&2; exit 64; }
    guard_cmd "$2"
    ssh_ "$MKD && cd $R && $ENV CUDA_VISIBLE_DEVICES=''; $2"
    ;;
  cpu)
    [ "$#" -eq 3 ] || { echo "usage: $0 $SERVER cpu <name> '<cmd>'" >&2; exit 64; }
    case "$2" in *[!A-Za-z0-9_.-]*|'') die "bad name" ;; esac
    guard_cmd "$3"
    ssh_ "$MKD && cd $R && $ENV CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=16 MKL_NUM_THREADS=16; setsid nohup nice -n 10 bash -c $(q "$3") > logs/$2.out 2>&1 < /dev/null & echo \$! > logs/$2.pid; echo started $2 pid \$(cat logs/$2.pid)"
    ;;
  put)
    [ "$#" -eq 2 ] && [ -f "$REPO/$2" ] || { echo "usage: $0 $SERVER put <repo-relative file>" >&2; exit 64; }
    want=$(shasum -a 256 "$REPO/$2" | cut -d' ' -f1)
    ssh_ "$MKD && mkdir -p $(q "$R/$(dirname "$2")") && cat > $(q "$R/$2.part")" < "$REPO/$2"
    got=$(ssh_ "sha256sum $(q "$R/$2.part") | cut -d' ' -f1")
    [ "$want" = "$got" ] || { ssh_ "rm -f $(q "$R/$2.part")"; die "sha256 mismatch for $2"; }
    ssh_ "mv -f $(q "$R/$2.part") $(q "$R/$2")"; echo "put $2 sha256 ${want:0:12}"
    ;;
  nb)
    [ "$#" -ge 2 ] && [ -f "$REPO/$2" ] || { echo "usage: $0 $SERVER nb <code/A.B/x.ipynb> --mem <M> --time <T> [--cpus C]" >&2; exit 64; }
    NB=$2; shift 2; MEM=""; TIME=""; CPUS=8
    while [ "$#" -gt 0 ]; do case "$1" in --mem) MEM=$2; shift 2 ;; --time) TIME=$2; shift 2 ;; --cpus) CPUS=$2; shift 2 ;; *) die "unknown option $1" ;; esac; done
    case "$MEM" in [0-9]*G) ;; *) die "--mem like 64G is required (measure first; no OOM)" ;; esac
    case "$TIME" in [0-9]*:[0-9][0-9]:[0-9][0-9]|[0-9]*-[0-9]*:[0-9][0-9]:[0-9][0-9]) ;; *) die "--time [D-]HH:MM:SS is required (never infinite)" ;; esac
    case "$CPUS" in *[!0-9]*|'') die "bad --cpus" ;; esac
    V=$(basename "$NB" .ipynb | cut -d' ' -f1); NAME="$PREFIX$V"
    sub_start; sq_wait peek
    read -r A O <<EOF2
$(counts)
EOF2
    [ $((A + 1)) -le $MAX_TOTAL ] || die "HARD RULE: my MLML GPUs would be $((A + 1)) > $MAX_TOTAL"
    [ $((O + 1)) -le $MAX_OURS ] || die "HARD RULE: Flexible_WSP MLML GPUs would be $((O + 1)) > $MAX_OURS"
    "$0" "$SERVER" put "$NB"
    sha=$(shasum -a 256 "$REPO/$NB" | cut -d' ' -f1)
    BATCH="#!/bin/bash
#SBATCH --job-name=$NAME
#SBATCH --partition=$SERVER
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=$CPUS
#SBATCH --mem=$MEM
#SBATCH --time=$TIME
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@600
#SBATCH --output=$R/logs/$V.out
cd $R
$ENV NB_GPU_FRAC=0.78 RUN_DIR=$R/runs/$V NB_VERSION=$V OMP_NUM_THREADS=$CPUS
mkdir -p runs/$V
echo \"[slurm] job \$SLURM_JOB_ID on \$(hostname) gpu \$CUDA_VISIBLE_DEVICES start \$(TZ=Asia/Seoul date '+%F %T KST')\"
( while :; do echo \"[mem] \$(TZ=Asia/Seoul date +%T) gpu \$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1) MiB, host RSS \$(ps -o rss= -u $USER | awk '{s+=\$1} END {printf \"%.1f\", s/1048576}') GiB\"; sleep 60; done ) &
MEMPID=\$!
echo $sha > runs/$V/source.sha256; date -u +%FT%TZ > runs/$V/started
.venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 --output-dir runs/$V --output $(q "$(basename "$NB")") $(q "$NB") &
NBPID=\$!
trap 'echo \"[slurm] TERM: forwarding to the notebook kernel\"; kill -TERM \$(cat runs/$V/kernel.pid 2>/dev/null) \$NBPID 2>/dev/null' TERM
wait \$NBPID; rc=\$?; kill \$MEMPID 2>/dev/null
if [ \$rc -eq 0 ]; then date -u +%FT%TZ > runs/$V/finished; echo NOTEBOOK DONE; else echo \$rc > runs/$V/failed; echo \"[slurm] notebook failed rc \$rc\"; fi
exit \$rc"
    JID=$(ssh_ "$MKD && cat > $R/logs/$V.sbatch && cd $R && sbatch --parsable $R/logs/$V.sbatch" <<<"$BATCH") || die "sbatch failed"
    echo "[mlml] submitted $NAME as job $JID on $SERVER; recounting in a minute"
    mark_on      # this minute is the wait for the recount: hw steps aside, so the recount needs no extra minute
    sleep 61; sq_wait peek
    read -r A2 O2 <<EOF3
$(counts || echo "ERR ERR")
EOF3
    if [ "$A2" = ERR ] || [ "$A2" -gt $MAX_TOTAL ] || [ "$O2" -gt $MAX_OURS ]; then
      die "HARD RULE: after submission all=$A2/$MAX_TOTAL ours=$O2/$MAX_OURS (or unreadable): $(cancel_own "$JID")"
    fi
    echo "[mlml] GPUs now: all $A2/$MAX_TOTAL, Flexible_WSP $O2/$MAX_OURS"
    ;;
  py)            # 1.0 (directive v2 §3.2, §4.1): one Slurm batch job, ONE GPU, running 1.0/tools/run.py like cs103.sh launch10
                 #   scripts/mlml.sh <server> py --mem <M> --time <T> [--cpus C] -- <run.py args incl. --run-id ID>
                 # refuses uncommitted 1.0/tools|configs|prereg, pushes them (+ 1.0/ops/model_params.json), passes --git-commit and
                 # --expect-code-hash; a requeued job continues with run.py --resume. GPU memory cap: WSP_GPU_FRAC=0.78 (<= 80%).
    shift
    py_parse "$@"
    py_code
    sub_start
    counts_before
    echo "[mlml] GPUs before: all $NA/$MAX_TOTAL, Flexible_WSP $NO/$MAX_OURS; submitting 1"
    [ $((NA + 1)) -le $MAX_TOTAL ] || die "HARD RULE: my MLML GPUs would be $((NA + 1)) > $MAX_TOTAL"
    [ $((NO + 1)) -le $MAX_OURS ] || die "HARD RULE: Flexible_WSP MLML GPUs would be $((NO + 1)) > $MAX_OURS"
    py_push
    RID=$PY_RID; NAME="${PREFIX}$RID"
    BATCH=$(py_batch "$PY_RID" "$PY_MEM" "$PY_TIME" "$PY_CPUS" "$PY_ARGS")
    JID=$(py_submit "$RID" "$BATCH") || die "sbatch failed"
    echo "[mlml] submitted $NAME as job $JID on $SERVER; recounting in a minute"
    mark_on      # this minute is the wait for the recount: hw steps aside, so the recount needs no extra minute
    sleep 61; sq_wait peek
    read -r A2 O2 <<EOF5
$(counts || echo "ERR ERR")
EOF5
    if [ "$A2" = ERR ] || [ "$A2" -gt $MAX_TOTAL ] || [ "$O2" -gt $MAX_OURS ]; then
      die "HARD RULE: after submission all=$A2/$MAX_TOTAL ours=$O2/$MAX_OURS (or unreadable): $(cancel_own "$JID")"
    fi
    echo "[mlml] GPUs now: all $A2/$MAX_TOTAL, Flexible_WSP $O2/$MAX_OURS"
    ;;
  pyn)           # 1.0: up to 3 run.py jobs at once (coordinator 12-01 08:2x): py runs the queue count twice per job, each
                 # waiting for the shared once-a-minute stamp, so three jobs took over ten minutes while cards stood idle.
                 #   scripts/mlml.sh <server> pyn [--dry-run] <spec file>
                 # spec file: one job per line, each line one py argument set "--mem M --time T [--cpus C] -- <run.py args>"
                 # (words split on spaces, no quoting: run.py arguments may not contain spaces); blank and '#' lines skipped.
                 # One count before (all+N <= MAX_TOTAL, ours+N <= MAX_OURS), one code push, N sbatch in a row, one count 61 s
                 # later: over the limit or unreadable -> every job of this call is cancelled (scancel by id, no extra queue
                 # read). --dry-run prints the N sbatch texts and the GPU count only: no queue read, no push, no submission.
    shift; DRY=0
    if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
    [ "$#" -eq 1 ] && [ -f "$1" ] || { echo "usage: $0 $SERVER pyn [--dry-run] <spec file>" >&2; exit 64; }
    SPEC="$(CDPATH= cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
    N=0; SEEN=" "
    while IFS= read -r line || [ -n "$line" ]; do
      case "$line" in ''|'#'*) continue ;; esac
      read -r -a W <<<"$line"
      [ "${#W[@]}" -gt 0 ] || continue
      py_parse "${W[@]}"
      case "$SEEN" in *" $PY_RID "*) die "pyn: run id $PY_RID appears twice" ;; esac
      SEEN="$SEEN$PY_RID "
      N=$((N + 1)); [ "$N" -le 3 ] || die "pyn: at most 3 jobs per call"
      L_RID[$N]=$PY_RID; L_MEM[$N]=$PY_MEM; L_TIME[$N]=$PY_TIME; L_CPUS[$N]=$PY_CPUS; L_ARGS[$N]=$PY_ARGS
    done < "$SPEC"
    [ "$N" -ge 1 ] || die "pyn: no job lines in $SPEC"
    py_code
    i=1; while [ "$i" -le "$N" ]; do
      L_BATCH[$i]=$(py_batch "${L_RID[$i]}" "${L_MEM[$i]}" "${L_TIME[$i]}" "${L_CPUS[$i]}" "${L_ARGS[$i]}"); i=$((i + 1))
    done
    if [ "$DRY" -eq 1 ]; then
      i=1; while [ "$i" -le "$N" ]; do
        echo "===== job $i/$N: ${PREFIX}${L_RID[$i]} (--mem ${L_MEM[$i]} --time ${L_TIME[$i]} --cpus ${L_CPUS[$i]}, 1 GPU) -> $R/logs/${L_RID[$i]}.sbatch"
        printf '%s\n' "${L_BATCH[$i]}"; i=$((i + 1))
      done
      echo "[mlml] pyn dry run on $SERVER: $N job(s) = $N GPU(s), commit ${PY_H:0:7}, code ${PY_C:0:8}; a real call would read the queue once (all+$N <= $MAX_TOTAL, ours+$N <= $MAX_OURS), push once, sbatch $N times, and read the queue once more 61 s later"
      exit 0
    fi
    sub_start
    counts_before
    echo "[mlml] GPUs before: all $NA/$MAX_TOTAL, Flexible_WSP $NO/$MAX_OURS; submitting $N"
    [ $((NA + N)) -le $MAX_TOTAL ] || die "HARD RULE: my MLML GPUs would be $((NA + N)) > $MAX_TOTAL"
    [ $((NO + N)) -le $MAX_OURS ] || die "HARD RULE: Flexible_WSP MLML GPUs would be $((NO + N)) > $MAX_OURS"
    py_push
    JIDS=""
    i=1; while [ "$i" -le "$N" ]; do
      if JID=$(py_submit "${L_RID[$i]}" "${L_BATCH[$i]}"); then
        case "$JID" in ''|*[!0-9]*) [ -n "$JIDS" ] && ssh_ "scancel$JIDS" || true; die "sbatch for ${L_RID[$i]} returned '$JID'; cancelled this call's jobs:${JIDS:- none}" ;; esac
        JIDS="$JIDS $JID"; echo "[mlml] submitted ${PREFIX}${L_RID[$i]} as job $JID on $SERVER"
      else
        [ -n "$JIDS" ] && ssh_ "scancel$JIDS" || true
        die "sbatch failed for ${L_RID[$i]}; cancelled this call's jobs:${JIDS:- none}"
      fi
      i=$((i + 1))
    done
    echo "[mlml] $N job(s) submitted (${JIDS# }); recounting in a minute"
    mark_on      # this minute is the wait for the recount: hw steps aside, so the recount needs no extra minute
    sleep 61; sq_wait peek
    read -r A2 O2 <<EOF6
$(counts || echo "ERR ERR")
EOF6
    if [ "$A2" = ERR ] || [ "$A2" -gt $MAX_TOTAL ] || [ "$O2" -gt $MAX_OURS ]; then
      ssh_ "scancel$JIDS" || true
      die "HARD RULE: after submission all=$A2/$MAX_TOTAL ours=$O2/$MAX_OURS (or unreadable): cancelled jobs$JIDS"
    fi
    echo "[mlml] GPUs now: all $A2/$MAX_TOTAL, Flexible_WSP $O2/$MAX_OURS"
    ;;
  pull10)        # 1.0: copy a run folder's small files back (result/status/manifest json, transcripts) and its ledger lines
    [ "$#" -eq 2 ] || { echo "usage: $0 $SERVER pull10 <run_id>" >&2; exit 64; }
    case "$2" in *[!A-Za-z0-9_.-]*|'') die "bad run id" ;; esac
    mkdir -p "$REPO/1.0/runs/mlml_$SERVER/$2"
    sshpass -f "$PW_FILE" rsync -az --max-size=20m -e "ssh $SSH_OPTS" "$USER@$HOST:$R/1.0/runs/$2/" "$REPO/1.0/runs/mlml_$SERVER/$2/"
    sshpass -f "$PW_FILE" rsync -az -e "ssh $SSH_OPTS" "$USER@$HOST:$R/1.0/cost/ledger.jsonl" "$REPO/1.0/runs/mlml_$SERVER/ledger.jsonl" 2>/dev/null || true
    echo "pulled $2 -> 1.0/runs/mlml_$SERVER/$2"
    ;;
  cancel)
    [ "$#" -eq 2 ] || { echo "usage: $0 $SERVER cancel <jobid>" >&2; exit 64; }
    case "$2" in *[!0-9]*|'') die "bad job id" ;; esac
    sub_start; sq_wait    # this one needs the queue (is it ours?): once a minute, and like py/pyn hw steps aside while it waits
    ssh_ "squeue -u $USER -h -o '%i %j' | awk '\$1 == \"$2\" && index(\$2, \"$PREFIX\") == 1 {f = 1} END {exit !f}' && scancel '$2' && echo cancelled $2" || die "not one of our jobs on $SERVER: $2"
    ;;
  push)          # copy a repo-relative folder (e.g. data/ext/..., runs/0.1_A/gen) to the same place in the project folder
    [ "$#" -eq 2 ] && [ -d "$REPO/$2" ] || { echo "usage: $0 $SERVER push <repo-relative dir>" >&2; exit 64; }
    case "$2" in /*|*..*) die "bad path" ;; esac
    ssh_ "$MKD && mkdir -p $(q "$R/$2")"
    sshpass -f "$PW_FILE" rsync -az --checksum -e "ssh $SSH_OPTS" "$REPO/$2/" "$USER@$HOST:$R/$2/" && echo "pushed $2"
    ;;
  get)
    [ "$#" -eq 2 ] || { echo "usage: $0 $SERVER get <A.B_C>" >&2; exit 64; }
    mkdir -p "$REPO/runs/$2"
    sshpass -f "$PW_FILE" rsync -az --max-size=20m -e "ssh $SSH_OPTS" "$USER@$HOST:$R/runs/$2/" "$REPO/runs/$2/"
    ;;
  syncruns)
    mkdir -p "$REPO/runs"
    sshpass -f "$PW_FILE" rsync -azu -e "ssh $SSH_OPTS" --include='*/' --include='record.json' --include='progress.json' \
      --include='started' --include='finished' --include='source.sha256' --exclude='*' "$USER@$HOST:$R/runs/" "$REPO/runs/" 2>/dev/null || true
    ;;
  hw)            # status page (1.0/status), read only: my jobs on every cluster (sq-all, at most once a minute via the shared
                 # stamp), GPUs per node (sinfo-all), then the newest [slurm]/[mem] lines of every job log on THIS server.
                 # While a py/pyn call waits for its queue read (marker <= 3 min old) and a read <= 10 min old is cached, the
                 # jobs come from that cache instead, after a '#cached' section 'age_s=<s> read_at=<epoch> reason=submission_waiting'
                 # (collect.py reads only the jobs/nodes/disk/mem sections, so the extra section changes nothing it parses).
    NODES="echo '#nodes'; sinfo-all -N -h -O NodeList:40,StateLong:24,Gres:80,GresUsed:120 2>/dev/null | grep -E '^(hinton|bengio|lecun) '; \
      echo '#disk'; df -BG --output=avail,size $WORK | tail -1"
    if hw_turn; then
      T_READ=$(date +%s)
      OUT=$(ssh_ "echo '#jobs'; { sq-all -u $USER -h -o '%i|%j|%b|%P|%T|%N|%M|%l' 2>&1 1>&3 | sed 's/^/SQERR /'; } 3>&1; $NODES")
      printf '%s\n' "$OUT"
      JOBS=$(printf '%s\n' "$OUT" | awk '/^#/ { s = ($0 == "#jobs"); next } s && NF')
      if printf '%s\n' "$OUT" | grep -qx '#nodes' && ! printf '%s\n' "$JOBS" | grep -q '^SQERR'; then   # a good read: cache it
        { echo "$T_READ"; [ -z "$JOBS" ] || printf '%s\n' "$JOBS"; } 2>/dev/null > "$HW_CACHE.part.$$" \
          && mv -f "$HW_CACHE.part.$$" "$HW_CACHE" || rm -f "$HW_CACHE.part.$$"
      fi
    else
      C=$(cat "$HW_CACHE"); T_READ=${C%%$'\n'*}; AGE=$(( $(date +%s) - T_READ ))
      echo "[mlml] hw: a submission is waiting for its queue read; repeating the queue as read $AGE s ago" >&2
      echo '#cached'; echo "age_s=$AGE read_at=$T_READ reason=submission_waiting"
      echo '#jobs'; printf '%s\n' "$C" | tail -n +2
      ssh_ "$NODES"
    fi
    "$0" "$SERVER" memlines
    ;;
  memlines)      # newest [slurm] start line and [mem] line of every job log on this server (no queue access)
    ssh_ "echo '#mem $SERVER'; cd $R/logs 2>/dev/null || exit 0; for f in *.out; do [ -f \"\$f\" ] || continue; \
      s=\$(grep -a '^\[slurm\] job ' \"\$f\" | tail -1 | cut -c1-200 | tr '\t' ' '); m=\$(grep -a '^\[mem\]' \"\$f\" | tail -1 | cut -c1-200 | tr '\t' ' '); \
      [ -n \"\$s\$m\" ] && echo \"\${f%.out}	\$(stat -c %Y \"\$f\")	\$s	\$m\"; done; true"
    ;;
  mstatus)       # for the dashboard, without touching the queue: each run folder's state, newest [worker] line, log age
    ssh_ "cd $R 2>/dev/null || exit 0; for d in runs/*/; do v=\$(basename \$d); [ -f runs/\$v/started ] || continue; \
      st=running; [ -f runs/\$v/finished ] && ! [ runs/\$v/started -nt runs/\$v/finished ] && st=done; [ runs/\$v/failed -nt runs/\$v/started ] && st=failed; w=''; for lf in \$(ls -t runs/\$v/logs/*.log 2>/dev/null); do w=\$(grep -h '^\[worker\]' \$lf 2>/dev/null | tail -1); [ -n \"\$w\" ] && break; done; w=\$(printf '%s' \"\$w\" | cut -c1-160 | tr '\t' ' '); \
      m=\$(stat -c %Y logs/\$v.out 2>/dev/null || echo 0); [ -n \"\$w\" ] || w=\$(tail -c 2000 logs/\$v.out 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | tr '\r' '\n' | grep -a -v '^\s*\$' | tail -1 | cut -c1-160 | tr '\t' ' '); echo \"\$v	\$st	\$m	\$w\"; done"
    ;;
  *) echo "usage: $0 $SERVER {status|hw|memlines|mstatus|run|cpu|put|push|nb|py|pyn|pull10|cancel|get|syncruns}" >&2; exit 64 ;;
esac
