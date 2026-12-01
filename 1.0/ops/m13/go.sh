#!/bin/bash
# ops agent (12-01; main 19:0x and 19:1x decisions, records/decisions.md): the main_12 -> main_13 hand-over at the stage
# boundary (every gpt-oss-120b and qwen3.5-2b session of 1.0_BC_main_12 ended; only 4B, 20b, 0.8B left).
#   bash 1.0/ops/m13/start.sh                 copy this folder to a frozen run copy, start `go.sh auto` with nohup, log
#                                             to 1.0/ops/m13/go.log (a running script is never edited in place)
#   bash <copy>/go.sh auto [HH:MM KST]        wait for the boundary (check every 5 min, deadline default 09:00), then all
#   bash <copy>/go.sh all                     now (refuses when not at the boundary)
# Steps (each checks before it acts, stops at the first unexpected thing, cuts no running session; server reads retry
# while the connection gives nothing, launches check the run's manifest on cs103 before trying again):
#  1 boundary (check.py: no 120b/2B session left, none a fresh queue would bring back), Mac repo on main and clean
#  2 merge branch ops/main13 into main and push to GitHub (main_13 config: queue on GPU4 only, 4b server 0.20 resident,
#    4B x 2 and first, GPU1-3 external 64.4 for the 1.0_A runners; run_1_0_A --defer-main-arms; tests) - before anything
#    is ended, so a failed merge stops here. The first launch10 below pushes the Mac tree to cs103, with it every tool
#    committed on main since main_12 (1.1_M1 run_1_1_auto.py, 1.1_M3 session_m3.py).
#  3 TERM main_12's run.py (its sessions and servers keep running), then 1.0_A_main_cf5's run.py (its driver ends; the
#    worker running finishes its episode group)
#  4 stop, when no session of theirs runs, the servers main_13 must not adopt as they are: any on GPU1-3 (120b, 2b,
#    0.8b) and the 0.22 4b server on GPU4 (main_13 starts its own at 0.20). Meanwhile runner D starts once GPU2-3 are clear.
#  5 launch main_13 (--adopt-servers main_12)
#  6 runner D = 1.0_A_main_cf6_D: the seven 1.0_D candidate tasks (P131, P19, P27, P30, P364, P495, P138), position
#    answer and validation first (--defer-main-arms tool_only,random_search), GPU2-3 x 2 workers, once both cards have
#    no B·C session or server and < 2 GiB used, and cf5's worker holds no session D runs first
#  7 runner R = 1.0_A_main_cf6_R: P1412, P159, P36, P37 on GPU1 x 2 workers, after cf5's last worker and GPU1 clear;
#    meanwhile an ALERT if D reaches its last stage while a cf5 session it runs there is still open
set -u
SP=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)   # this folder: check.py, smallsrv.py
REPO=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP
cd "$REPO" || exit 1
PHASE=${1:-all}
DEADLINE=${2:-09:00}
G1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
G2=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
TASKS=structured_response_default,output_code_remapping,ifeval_english_lowercase,ifeval_json_format,counterfact_P131,counterfact_P138,counterfact_P1412,counterfact_P159,counterfact_P19,counterfact_P27,counterfact_P30,counterfact_P36,counterfact_P364,counterfact_P37,counterfact_P495
D=counterfact_P131,counterfact_P19,counterfact_P27,counterfact_P30,counterfact_P364,counterfact_P495,counterfact_P138
R=counterfact_P1412,counterfact_P159,counterfact_P36,counterfact_P37
DID=1.0_A_main_cf6_D
RID=1.0_A_main_cf6_R
SD=/data/daehan/Flexible_WSP/1.0/runs/1.0_A_sel_iwb/sessions
A_COMMON="--stages all --sources counterfact --selection-shard 0/4 --selection-shard-sources counterfact --sessions-dir $SD"
ts() { TZ=Asia/Seoul date '+%H:%M:%S'; }
say() { echo "$(ts) $*"; }
# 12-01 20:1x (the Mac's network dropped twice for 0.5-2.5 min): every server read retries until it gets a full answer,
# and every launch checks on the server whether it already started before trying again
check1() { scripts/cs103.sh run "cat > tmp/ops_agent/m13_check.py && .venv/bin/python tmp/ops_agent/m13_check.py $*" < "$SP/check.py" 2>/dev/null; }
check() {  # a JSON line from check.py, retried up to 10 times 30 s apart while the connection gives nothing
  local o i
  for i in $(seq 10); do o=$(check1 "$@"); case "$o" in '{'*) echo "$o"; return 0 ;; esac; sleep 30; done
  echo '{}'
}
field() { python3 -c "import json,sys; d=json.loads(sys.stdin.read() or '{}'); print(json.dumps(d.get('$1')))"; }
on_server() {  # YES/NO answer of a test on cs103, retried while the connection gives nothing
  local o i
  for i in $(seq 10); do o=$(scripts/cs103.sh run "if $1; then echo YES; else echo NO; fi" 2>/dev/null); case "$o" in *YES*) echo YES; return 0 ;; *NO*) echo NO; return 0 ;; esac; sleep 30; done
  echo UNKNOWN
}
term_run() {  # TERM the run.py wrapper of a run after checking its cmdline names that run; retried while no answer
  local rid=$1 out i
  for i in $(seq 10); do
    out=$(scripts/cs103.sh run "pid=\$(head -1 1.0/runs/$rid/.lock 2>/dev/null); [ -n \"\$pid\" ] || { echo NOLOCK; exit 0; }; c=\$(tr '\0' ' ' < /proc/\$pid/cmdline 2>/dev/null); case \"\$c\" in *run.py*--run-id\ $rid\ *) kill -TERM \$pid && echo TERM \$pid ;; *) echo MISMATCH \$pid \"\$c\" ;; esac" 2>/dev/null)
    [ -n "$out" ] && break
    sleep 30
  done
  say "term $rid: ${out:-no answer}"
  case "$out" in TERM*|NOLOCK*) return 0 ;; *) return 1 ;; esac
}
launch_retry() {  # run id, then the launch10 command words: try up to 5 times; before a retry, a run that already has
  local rid=$1 i a; shift   # its manifest on cs103 counts as started (a cut connection after the start)
  for i in $(seq 5); do
    "$@" && return 0
    sleep 30
    a=$(on_server "test -e 1.0/runs/$rid/manifest.json")
    [ "$a" = YES ] && { say "launch $rid: the call failed but the run exists on cs103: started"; return 0; }
    say "launch $rid: try $i failed (manifest: $a)"
  done
  return 1
}

if [ "$PHASE" = auto ]; then
  while :; do
    c=$(check 1.0_BC_main_12); b=$(echo "$c" | field boundary)
    say "auto: boundary=$b left=$(echo "$c" | field left) risk=$(echo "$c" | field fresh_queue_risk)"
    [ "$b" = true ] && break
    now=$(TZ=Asia/Seoul date '+%H%M'); dl=$(echo "$DEADLINE" | tr -d ':')
    if [ "$now" -ge "$dl" ] && [ "$now" -lt 1200 ]; then say "auto: deadline $DEADLINE passed: stop"; exit 20; fi
    sleep 300
  done
  PHASE=all
fi
[ "$PHASE" = all ] || { echo "usage: $0 auto [HH:MM] | all"; exit 64; }

# 1. boundary
[ "$(git branch --show-current)" = main ] || { say "1 the Mac repo is not on main: stop"; exit 3; }
c=$(check 1.0_BC_main_12); say "1 precheck: $c"
[ "$(echo "$c" | field boundary)" = true ] || { say "1 NOT at the boundary (120b or 2B sessions left, or a fresh queue would bring one back): stop"; exit 2; }
git fetch -q origin && git rev-parse -q --verify ops/main13 >/dev/null || { say "1 branch ops/main13 missing"; exit 3; }
[ -z "$(git status --porcelain -- 1.0/tools 1.0/configs 1.0/prereg)" ] || { say "1 uncommitted tools/configs/prereg on the Mac: stop"; exit 3; }
# 2. the prepared branch into main and GitHub first (cs103 gets it only with the first launch10 below), so a
# merge that fails stops everything before any wrapper is ended
git merge -q --no-ff -m "ops: 1.0_BC main_13 (단계 경계 교체) - 4B·20b·0.8B는 GPU4, GPU1~3은 CounterFact 참조선

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" ops/main13 || { say "2 merge failed"; git merge --abort; exit 6; }
for i in $(seq 5); do git push -q origin main && break; [ "$i" = 5 ] && { say "2 push failed 5 times"; exit 7; }; sleep 30; done
# 3. the queue's wrapper (its sessions and servers were started with start_new_session and keep running; main_12
# starts nothing new from here), then the old CounterFact runner's wrapper (its driver ends; the worker running keeps
# going to the end of its episode group)
term_run 1.0_BC_main_12 || exit 4
for i in $(seq 30); do [ "$(on_server "test -e 1.0/runs/1.0_BC_main_12/.lock")" = NO ] && break; sleep 5; done
term_run 1.0_A_main_cf5 || exit 5
for i in $(seq 30); do [ "$(on_server "test -e 1.0/runs/1.0_A_main_cf5/.lock")" = NO ] && break; sleep 5; done
c=$(check 1.0_BC_main_12); say "3 cf5 workers left running (D and R do not run their sessions meanwhile): $(echo "$c" | field cf5_unfinished_workers)"
launch_D() {
  say "6 cf5 sessions D runs only in its last stage (must be done before D's stage main): $(echo "$c" | field d_later)"
  launch_retry $DID env CS103_DEVICES=$G2,$G3 scripts/cs103.sh launch10 --run-id $DID --job 1.0/tools/run_1_0_A.py \
    --config 1.0/configs/1_0_A.yaml -- $A_COMMON --only-tasks $D --defer-main-arms tool_only,random_search \
    --slots $G2:2,$G3:2 || { say "6 ALERT launch D failed (main_13 goes on; D is tried again in step 6)"; return 1; }
  DUP=1
  say "6 D launched on GPU2-3"
}
DUP=0
# 4. servers main_13 must not adopt as they are (any on GPU1-3, the 0.22 4b one on GPU4): stopped when no session
# of theirs runs (a 4B session ends within ~18 min). Meanwhile D starts as soon as GPU2-3 are clear (step 6 rule).
for i in $(seq 40); do
  o=$(scripts/cs103.sh run "cat > tmp/ops_agent/m13_smallsrv.py && .venv/bin/python tmp/ops_agent/m13_smallsrv.py 1.0_BC_main_12 --do" < "$SP/smallsrv.py" 2>/dev/null)
  say "4 servers: ${o:-no answer}"
  if [ "$DUP" = 0 ]; then
    c=$(check 1.0_BC_main_12)
    [ "$(echo "$c" | field clear_D)" = true ] && launch_D
  fi
  echo "$o" | grep -q DONE && ! echo "$o" | grep -q KEEP && break    # a full answer with nothing kept
  [ "$i" = 40 ] && { say "4 ALERT a server still has sessions after 40 tries: main_13 adopts it as it is (report to main)"; break; }
  sleep 30
done
# 5. main_13 (adopts the servers still live: 20b/0.8b on GPU4)
launch_retry 1.0_BC_main_13 scripts/cs103.sh launch10 --run-id 1.0_BC_main_13 --job 1.0/tools/schedule.py --config 1.0/configs/schedule.yaml \
  --kind sweep --gpus none -- --only-tasks $TASKS --adopt-servers 1.0_BC_main_12 || { say "5 ALERT launch10 main_13 failed 5 times: the B·C queue is down, report to main"; exit 8; }
sleep 90
scripts/cs103.sh run "grep -E 'adopted|stop |launched|slot|refused|PAUSED|ERROR' 1.0/runs/1.0_BC_main_13/log.txt | tail -12; python3 -c \"import json;q=json.load(open('1.0/runs/1.0_BC_main_13/queue.json'));from collections import Counter;print(Counter(s['state'] for s in q['sessions']))\""
# 6. runner D on GPU2-3 (two workers each) once both cards are clear and cf5's worker runs nothing D runs first
if [ "$DUP" = 0 ]; then
  for i in $(seq 120); do
    c=$(check 1.0_BC_main_13); say "6 wait D: clear_D=$(echo "$c" | field clear_D) cards=$(echo "$c" | field cards) d_conflict=$(echo "$c" | field d_conflict)"
    [ "$(echo "$c" | field clear_D)" = true ] && { launch_D && break; }
    [ "$i" = 120 ] && { say "6 ALERT GPU2-3 not clear after 120 min: no D; R goes on (report to main)"; break; }
    sleep 60
  done
fi
sleep 120
[ "$DUP" = 1 ] && scripts/cs103.sh run "tail -n 6 1.0/runs/$DID/log.txt"
# 7. runner R on GPU1 (two workers) after cf5's last worker ended and GPU1 is clear; meanwhile D must not reach its
# last stage while a cf5 session it will run there is still open
for i in $(seq 240); do
  c=$(check 1.0_BC_main_13 1.0_A_main_cf5 $DID)
  st=$(echo "$c" | field d_stage); later=$(echo "$c" | field d_later)
  say "7 wait R: clear_R=$(echo "$c" | field clear_R) GPU1=$(echo "$c" | python3 -c "import json,sys;print(json.load(sys.stdin)['cards']['GPU1'])") d_stage=$st d_later=$later"
  if [ "$st" = '"main"' ] && [ "$later" != "[]" ]; then say "7 ALERT: D reached its last stage while cf5 sessions $later are open: report to main"; fi
  [ "$(echo "$c" | field clear_R)" = true ] && break
  [ "$i" = 240 ] && { say "7 GPU1 not clear after 240 min: stop, report"; exit 12; }
  sleep 60
done
launch_retry $RID env CS103_DEVICES=$G1 scripts/cs103.sh launch10 --run-id $RID --job 1.0/tools/run_1_0_A.py \
  --config 1.0/configs/1_0_A.yaml -- $A_COMMON --only-tasks $R --slots $G1:2 || { say "7 ALERT launch R failed 5 times"; exit 11; }
sleep 150
scripts/cs103.sh run "tail -n 6 1.0/runs/$RID/log.txt"
say "hand-over done: main_13 on GPU4, $DID on GPU2-3, $RID on GPU1"
