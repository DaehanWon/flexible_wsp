#!/bin/bash
# ops agent (12-01 19:3x, again 22:4x after the Mac restart wiped the scratchpad copy): when the six IFEval reference pool
# jobs on MLML bengio (1.0_A_main_ife_s{0,1,2,3,4,7}_m: shards 0/8, 1/4, 2/4, 3/8, 4/8, 7/8 = every episode once) have
# all ended ok, copy the four selection-shard session folders (1.0_A_sel_ife_s{0..3}_m/sessions: selection records + the
# pool's main sessions; no session id in two of them) into 1.0/merge/ife_all/sessions on MLML (outside 1.0/runs so the
# host fetch does not copy them twice; cp -an: copies only, never overwrites or deletes), then submit two --stages all
# jobs, one per task (disjoint sessions): the pool is done, so each runs the position-answer validation (§9.2 5) and
# writes its summary. MLML holds at most 4 of our cards: the submission is retried every 2 min until it fits (1.1 M1
# jobs go first; since 23:5x one job per free card). Stops without submitting if a pool job ended not ok. Every 2 min,
# at most 12 h. Restartable: the copy never overwrites, and run.py refuses a run id that already exists.
# usage: nohup bash 1.0/ops/m13/ife_merge.sh >> 1.0/ops/m13/ife_merge.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
SPEC=$(mktemp "${TMPDIR:?}/ife_val_spec.XXXXXX")
cat > "$SPEC" <<'S'
--mem 64G --time 10:00:00 --cpus 8 -- --run-id 1.0_A_main_ife_all_low_m --job 1.0/tools/run_1_0_A.py --config 1.0/configs/1_0_A.yaml -- --stages all --sources ifeval_short --only-tasks ifeval_english_lowercase --sessions-dir /work/daehan/Flexible_WSP/1.0/merge/ife_all/sessions
--mem 64G --time 10:00:00 --cpus 8 -- --run-id 1.0_A_main_ife_all_json_m --job 1.0/tools/run_1_0_A.py --config 1.0/configs/1_0_A.yaml -- --stages all --sources ifeval_short --only-tasks ifeval_json_format --sessions-dir /work/daehan/Flexible_WSP/1.0/merge/ife_all/sessions
S
merged=0
for t in $(seq 360); do
  st=$(scripts/mlml.sh bengio run 'for i in 0 1 2 3 4 7; do f=1.0/runs/1.0_A_main_ife_s${i}_m/status.json; s=$( [ -f $f ] && grep -o "\"state\": \"[a-z_]*\"" $f | head -1 | cut -d\" -f4 || echo missing); echo "$i:$s"; done' 2>/dev/null | tr '\n' ' ')
  echo "$(TZ=Asia/Seoul date +%T) pools: $st"
  case "$st" in *failed*|*killed*|*crashed*) echo "ALERT a pool job ended not ok ($st): no merge"; exit 3 ;; esac
  if [ "$(echo "$st" | grep -o ':ok' | wc -l | tr -d ' ')" = 6 ]; then
    if [ "$merged" = 0 ]; then
      scripts/mlml.sh bengio run 'D=1.0/merge/ife_all/sessions; mkdir -p $D && for i in 0 1 2 3; do cp -an 1.0/runs/1.0_A_sel_ife_s${i}_m/sessions/. $D/; done; echo "merged sel $(ls $D | grep -c ^sel__) main $(ls $D | grep -c ^main__) total $(ls $D | wc -l)"; for i in 0 1 2 3; do echo "src s$i $(ls 1.0/runs/1.0_A_sel_ife_s${i}_m/sessions | wc -l)"; done'
      merged=1
    fi
    # 12-01 23:5x: one job per free card (each task's job on its own), so a single free card is used at once
    for k in 1 2; do
      [ -f "$SPEC.done$k" ] && continue
      sed -n "${k}p" "$SPEC" > "$SPEC.$k"
      rid=$(grep -o -- '--run-id [^ ]*' "$SPEC.$k" | cut -d' ' -f2)
      # 23:5x: a restart must not submit a job whose run already exists (run.py would refuse it inside a Slurm job)
      if scripts/mlml.sh bengio run "test -e 1.0/runs/$rid/manifest.json" 2>/dev/null; then touch "$SPEC.done$k"; echo "$rid already exists"; continue; fi
      out=$(scripts/mlml.sh bengio pyn "$SPEC.$k" 2>&1); echo "$out" | tail -3
      if echo "$out" | grep -q "job(s) submitted"; then touch "$SPEC.done$k"; echo "$(TZ=Asia/Seoul date +%T) validation job $k submitted"; fi
      break
    done
    [ -f "$SPEC.done1" ] && [ -f "$SPEC.done2" ] && { echo "$(TZ=Asia/Seoul date +%T) both validation jobs submitted"; exit 0; }
  fi
  sleep 120
done
echo "$(TZ=Asia/Seoul date +%T) ife_merge ends without submitting"
