#!/bin/bash
# 12-04 18:0x KST mlml_q.sh: the MLML (bengio) Slurm queue, run on penguin. User 12-04: "MLML GPU를 써 차라리".
# The server guide /etc/slurm/templates/gpu-agent-guide.md comes first; read it with ssh bengio 'cat ...'. Rules kept here:
#   - access: ssh bengio only (key; no password, no sshpass); folder /work/ddddewang/Flexible_WSP (B below).
#   - GPUs only through sbatch: -p bengio --gres=gpu:1 -c 8 -t <time> --mem=<mem> -J fwsp_<name>, -o/-e in B/logs. No srun
#     --pty, no salloc, never scontrol show assoc_mgr, never another user's job, no scancel here at all.
#   - at most 4 of our jobs (name fwsp_*), running + pending, counted from this round's squeue plus this round's submissions.
#   - squeue at most once a minute for the whole script: one squeue per round, rounds >= 120 s apart (MIN_SQ_GAP 60 s checked).
#   - never the same job twice: not submitted while fwsp_<name> is in the queue, when B/1.0/runs/<name>/manifest.json exists,
#     or when the name is in this script's ledger 1.0/ops/m13/mlml_q.placed (a job submitted once is never resubmitted by
#     this script; remove its ledger line by hand after reading why it failed).
# Jobs: 1.0/ops/m13/mlml.jobs, read again every round, in order, one per line (the cs103 form + time and memory columns):
#     name | gate flag in flags/ (- = none) | code folder under B | git commit | code hash | -t time | --mem | run.py args
#   Before a submission (one ssh): the code folder's run.py --code-hash must equal the line's (else ALERT, skipped) and its
#   1.0/runs and 1.0/cost must be links to B/1.0/runs, B/1.0/cost (else ALERT, skipped).
# The job (sbatch file B/ops/sbatch/fwsp_<name>.sbatch, written by this script): HF_HOME=B/hf_home, TMPDIR=B/tmp,
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd B/<code folder>; the allocated GPU's UUID is read INSIDE the job
#   (GPUs are visible only in a job): nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid (Slurm's index, or the cgroup's
#   only device), exactly one GPU-... line or the job stops (exit 3); then B/.venv/bin/python 1.0/tools/run.py --git-commit C
#   --expect-code-hash H --gpus <that UUID> <args>. run.py records the UUID in the manifest, queries nvidia-smi --id=<UUID>
#   for the GPU type and sets CUDA_VISIBLE_DEVICES=<UUID> for the tool: the same allocated device, not a bypass.
# Finished jobs (in the ledger, no longer in squeue): the run folder's files under 20 MB are copied once to penguin
#   /home/penguin/Flexible_WSP/1.0/runs/mlml_bengio/<name> (rsync --max-size=20m; status, result, manifest, sessions/*/result.json).
# Start: setsid nohup bash 1.0/ops/m13/mlml_q.sh >> 1.0/ops/m13/mlml_q.log 2>&1 < /dev/null &
# Stop:  touch 1.0/ops/m13/flags/mlml_q_stop      Dry run (no ssh, prints the sbatch files): bash 1.0/ops/m13/mlml_q.sh --dry-run
cd "$(dirname "$0")/../../.." || exit 1
B=/work/ddddewang/Flexible_WSP
U=ddddewang
PY=${MLML_PY:-$B/.venv/bin/python}
JOBF=1.0/ops/m13/mlml.jobs; FLAGS=1.0/ops/m13/flags; PLACED=1.0/ops/m13/mlml_q.placed
LOCAL_RUNS=/home/penguin/Flexible_WSP/1.0/runs/mlml_bengio
MAXJ=4; ROUND=${MLML_ROUND:-120}; MIN_SQ_GAP=60
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --jobs) JOBF=$2; shift ;;
    --flags) FLAGS=$2; shift ;;
    --placed) PLACED=$2; shift ;;
    *) echo "usage: $0 [--dry-run] [--jobs file] [--flags dir] [--placed file]"; exit 2 ;;
  esac
  shift
done
ts() { TZ=Asia/Seoul date '+%m-%d %T'; }
trim() { printf '%s' "$1" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'; }
SSH() { timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=25 bengio "$@"; }
sbatch_text() {   # name tree commit chash time mem args
  cat <<EOF
#!/bin/bash
#SBATCH -J fwsp_$1
#SBATCH -p bengio
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t $5
#SBATCH --mem=$6
#SBATCH -o $B/logs/fwsp_$1-%j.out
#SBATCH -e $B/logs/fwsp_$1-%j.err
# written by penguin 1.0/ops/m13/mlml_q.sh $(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M KST')
set -uo pipefail
export HF_HOME=$B/hf_home HF_HUB_OFFLINE=1 TMPDIR=$B/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "\$TMPDIR"
cd $B/$2 || exit 3
echo "[fwsp] host \$(hostname) job \${SLURM_JOB_ID:-?} CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L
UUID=\$(nvidia-smi -i "\${CUDA_VISIBLE_DEVICES:?no GPU allocated}" --query-gpu=uuid --format=csv,noheader | grep -E '^GPU-' || true)
if [ "\$(printf '%s\n' "\$UUID" | grep -c '^GPU-')" != 1 ]; then echo "[fwsp] not exactly one allocated GPU: '\$UUID'"; exit 3; fi
echo "[fwsp] allocated GPU \$UUID"
"$PY" 1.0/tools/run.py --git-commit $3 --expect-code-hash $4 --gpus "\$UUID" $7
rc=\$?
echo "[fwsp] run.py exit \$rc"
exit \$rc
EOF
}
mkdir -p "$(dirname "$PLACED")"; touch "$PLACED"
if [ "$DRY" = 0 ]; then
  mkdir "$FLAGS/mlml_q.lock" 2>/dev/null || { echo "$(ts) another mlml_q holds $FLAGS/mlml_q.lock: refusing to start"; exit 1; }
  trap 'rmdir "$FLAGS/mlml_q.lock" 2>/dev/null' EXIT
fi
echo "$(ts) start$([ "$DRY" = 1 ] && echo ' (DRY RUN: no ssh, no sbatch)'): jobs $JOBF, at most $MAXJ fwsp_* jobs, one squeue per round, rounds $ROUND s"
last_sq=0
for round in $(seq 100000); do
  [ -f "$FLAGS/mlml_q_stop" ] && { echo "$(ts) stop flag: end"; exit 0; }
  [ -f "$JOBF" ] || { [ "$DRY" = 1 ] && { echo "no $JOBF"; exit 1; }; sleep "$ROUND"; continue; }
  # ---- one read of the queue and of the started runs (one squeue per round, >= 60 s apart)
  if [ "$DRY" = 1 ]; then
    q=""; started=""
  else
    now=$(date +%s); [ $((now - last_sq)) -ge $MIN_SQ_GAP ] || sleep $((MIN_SQ_GAP - now + last_sq))
    last_sq=$(date +%s)
    snap=$(SSH "squeue -u $U -h -o '%i|%j|%T'; echo SQ_OK; cd $B/1.0/runs 2>/dev/null && for d in */; do [ -e \"\${d}manifest.json\" ] && echo \"M \${d%/}\"; done; echo RUNS_OK" 2>/dev/null)
    if ! echo "$snap" | grep -q '^SQ_OK$' || ! echo "$snap" | grep -q '^RUNS_OK$'; then
      echo "$(ts) queue / run list read incomplete (connection?): round skipped"; sleep "$ROUND"; continue
    fi
    q=$(echo "$snap" | sed '/^SQ_OK$/,$d'); started=$(echo "$snap" | awk '/^M /{print $2}')
  fi
  ours=$(echo "$q" | awk -F'|' '$2 ~ /^fwsp_/' | grep -c . )
  # ---- finished jobs of the ledger: copy their small files once
  if [ "$DRY" = 0 ]; then
    while read -r pname pid pstate; do
      [ "$pstate" = submitted ] || continue
      echo "$q" | awk -F'|' -v n="fwsp_$pname" '$2 == n' | grep -q . && continue
      mkdir -p "$LOCAL_RUNS/$pname"
      if timeout 600 rsync -az --max-size=20m -e "ssh -o BatchMode=yes -o ConnectTimeout=25" "bengio:$B/1.0/runs/$pname/" "$LOCAL_RUNS/$pname/" 2>/dev/null; then
        st=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('state'))" "$LOCAL_RUNS/$pname/status.json" 2>/dev/null)
        echo "$pname $pid synced ${st:-no-status}" >> "$PLACED"
        echo "$(ts) $pname (job $pid) left the queue: state '${st:-no status.json}', small files copied to $LOCAL_RUNS/$pname"
      else
        echo "$(ts) $pname (job $pid) left the queue: rsync failed, retried next round"
      fi
    done < <(awk '{s[$1]=$0} END {for (k in s) print s[k]}' "$PLACED")
  fi
  # ---- submissions, in order, while we hold fewer than MAXJ jobs
  submitted=0
  while IFS= read -r line <&3; do
    case "$line" in ''|'#'*) continue ;; esac
    IFS='|' read -r name gate tree commit chash tlim mem args <<EOF
$line
EOF
    name=$(trim "$name"); gate=$(trim "$gate"); tree=$(trim "$tree"); commit=$(trim "$commit"); chash=$(trim "$chash")
    tlim=$(trim "$tlim"); mem=$(trim "$mem"); args=$(trim "$args")
    [ -n "$name" ] || continue
    if [ -z "$args" ] || ! echo "$tlim" | grep -qE '^([0-9]+-)?[0-9]{1,2}:[0-9]{2}:[0-9]{2}$' || ! echo "$mem" | grep -qE '^[0-9]+[GM]$'; then
      echo "$(ts) ALERT $name: malformed line (time '$tlim', mem '$mem', args empty: $([ -z "$args" ] && echo yes || echo no)): skipped"; continue
    fi
    case "$name" in *[!A-Za-z0-9._-]*) echo "$(ts) ALERT $name: name has characters outside [A-Za-z0-9._-]: skipped"; continue ;; esac
    [ "$gate" = "-" ] || [ -f "$FLAGS/$gate" ] || continue
    awk -v n="$name" '$1 == n' "$PLACED" | grep -q . && continue                        # submitted once by this script
    echo "$q" | awk -F'|' -v n="fwsp_$name" '$2 == n' | grep -q . && continue           # in the queue
    echo "$started" | grep -q -x -F -- "$name" && { echo "$(ts) $name: B/1.0/runs/$name/manifest.json exists: not submitted"; echo "$name - started-elsewhere" >> "$PLACED"; continue; }
    [ $((ours + submitted)) -lt $MAXJ ] || break                                         # 4 of ours: the order is kept
    text=$(sbatch_text "$name" "$tree" "$commit" "$chash" "$tlim" "$mem" "$args")
    if [ "$DRY" = 1 ]; then
      echo "---- $(ts) DRY: would check on bengio: cd $B/$tree && $PY 1.0/tools/run.py --code-hash == $chash; 1.0/runs, 1.0/cost -> $B/1.0/{runs,cost}"
      echo "---- DRY: would write $B/ops/sbatch/fwsp_$name.sbatch and run sbatch --parsable on it:"
      echo "$text"
      submitted=$((submitted + 1)); continue
    fi
    chk=$(SSH "cd $B/$tree 2>/dev/null || { echo NO_TREE; exit 0; }; for x in runs cost; do [ -L 1.0/\$x ] && [ \"\$(readlink -f 1.0/\$x)\" = \"\$(readlink -f $B/1.0/\$x)\" ] || echo BAD_LINK_\$x; done; echo HASH \$($PY 1.0/tools/run.py --code-hash 2>/dev/null | tail -1)" 2>/dev/null)
    if echo "$chk" | grep -q NO_TREE; then echo "$(ts) ALERT $name: no code folder $B/$tree: skipped this round"; continue; fi
    if echo "$chk" | grep -q BAD_LINK; then echo "$(ts) ALERT $name: $tree $(echo "$chk" | grep BAD_LINK | tr '\n' ' '): skipped this round"; continue; fi
    h=$(echo "$chk" | awk '/^HASH /{print $2}')
    [ "$h" = "$chash" ] || { echo "$(ts) ALERT $name: $tree code hash '$h' is not $chash: skipped this round"; continue; }
    out=$(printf '%s\n' "$text" | SSH "mkdir -p $B/ops/sbatch $B/logs $B/tmp && cat > $B/ops/sbatch/fwsp_$name.sbatch && cd $B && sbatch --parsable $B/ops/sbatch/fwsp_$name.sbatch" 2>&1 | tail -1)
    jid=$(echo "$out" | grep -oE '^[0-9]+' | head -1)
    if [ -n "$jid" ]; then
      echo "$name $jid submitted" >> "$PLACED"
      submitted=$((submitted + 1))
      echo "$(ts) $name submitted as job $jid (fwsp_$name, -t $tlim, --mem=$mem, code $tree ${commit:0:7}); ours now $((ours + submitted))/$MAXJ"
    else
      echo "$name - submit-failed" >> "$PLACED"
      echo "$(ts) ALERT $name: sbatch did not return a job id ('$out'): recorded, NOT retried (read the reason, then remove its ledger line)"
    fi
  done 3< "$JOBF"
  [ "$DRY" = 1 ] && { echo "$(ts) DRY: $submitted job(s) would be submitted (ours in queue assumed 0)"; exit 0; }
  sleep "$ROUND"
done
echo "$(ts) ALERT round limit reached"
