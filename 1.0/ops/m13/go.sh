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
#    worker running finishes its episode group); push10 (the code with session_m3.py to cs103)
#  4 stop every server main_12 left, each when no session of its editor runs (main_13 starts its own on GPU1, the 4b
#    at 0.20; M3 starts its own 2B server on GPU4)
#  5-7 (12-01 22:5x plan, main) in one loop, each when its cards are clear (no B·C session or server, < 2 GiB used):
#    runner D = 1.0_A_main_cf6_D on GPU2-3 x 2 workers: the seven 1.0_D candidate tasks (P131, P19, P27, P30, P364, P495,
#      P138), position answer and validation first (--defer-main-arms tool_only,random_search), and only while cf5's
#      worker holds no session D runs first
#    1.1 M3 on GPU4: m3_driver.py on cs103 - a 2B editor server + two M3 sessions (smoke-first, the 1.0_B 2B pairs:
#      code remapping 8, IFEval lowercase 8, IFEval JSON 8, P131 8)
#    main_13 (the queue, 4B/20b/0.8B left) on GPU1 once cf5's last worker is done
#    runner R = 1.0_A_main_cf6_R (P1412, P159, P36, P37) on GPU1 x 2 workers after main_13 has ended
#    and an ALERT if D reaches its last stage while a cf5 session it runs there is still open
set -u
SP=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)   # this folder: check.py, smallsrv.py
REPO=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP
cd "$REPO" || exit 1
PHASE=${1:-all}
DEADLINE=${2:-09:00}
G1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
G2=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
G4=GPU-6c3df329-6760-6320-4613-e6a25973be69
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
wait_clean() {  # launch10 refuses uncommitted 1.0/tools|configs|prereg: wait (5 min steps, up to 3 h) until they are committed
  local i
  for i in $(seq 36); do
    [ -z "$(git status --porcelain -- 1.0/tools 1.0/configs 1.0/prereg)" ] && return 0
    say "waiting: uncommitted changes in 1.0/tools|configs|prereg on the Mac ($(git status --porcelain -- 1.0/tools 1.0/configs 1.0/prereg | head -3 | tr '\n' ' '))"
    sleep 300
  done
  return 1
}
launch_retry() {  # run id, then the launch10 command words: try up to 5 times; before a retry, a run that already has
  local rid=$1 i a; shift   # its manifest on cs103 counts as started (a cut connection after the start)
  for i in $(seq 5); do
    wait_clean || { say "launch $rid: the Mac tree stayed dirty for 3 h"; return 1; }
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

# 1. boundary (12-01 23:0x: a dirty Mac tree or another branch checked out is waited out, 5 min steps, up to 3 h, instead
# of ending the watcher - main commits code at night)
for i in $(seq 36); do
  c=$(check 1.0_BC_main_12); say "1 precheck: $(echo "$c" | cut -c1-300)"
  [ "$(echo "$c" | field boundary)" = true ] || { say "1 NOT at the boundary (120b or 2B sessions left, or a fresh queue would bring one back): stop"; exit 2; }
  git fetch -q origin && git rev-parse -q --verify ops/main13 >/dev/null || { say "1 branch ops/main13 missing"; exit 3; }
  if [ "$(git branch --show-current)" = main ] && [ -z "$(git status --porcelain -- 1.0/tools 1.0/configs 1.0/prereg)" ]; then break; fi
  say "1 waiting: repo on $(git branch --show-current), uncommitted: $(git status --porcelain -- 1.0/tools 1.0/configs 1.0/prereg | head -3 | tr '\n' ' ')"
  [ "$i" = 36 ] && { say "1 ALERT the Mac repo was not on a clean main for 3 h: stop, report"; exit 3; }
  sleep 300
done
# 2. the prepared branch into main and GitHub first (cs103 gets it only with the first launch10 below), so a
# merge that fails stops everything before any wrapper is ended
git merge -q --no-ff -m "ops: 1.0_BC main_13 (단계 경계 교체) - 4B·20b·0.8B는 GPU4, GPU1~3은 CounterFact 참조선

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" ops/main13 || { say "2 merge failed"; git merge --abort; exit 6; }
for i in $(seq 5); do git push -q origin main && break; [ "$i" = 5 ] && { say "2 push failed 5 times"; exit 7; }; sleep 30; done
# 3. the queue's wrapper (its sessions and servers were started with start_new_session and keep running; main_12
# starts nothing new from here), then the old CounterFact runner's wrapper (its driver ends; the worker running keeps
# going to the end of its episode group); then the code to cs103 (push10: session_m3.py for M3 before any launch10)
term_run 1.0_BC_main_12 || exit 4
for i in $(seq 30); do [ "$(on_server "test -e 1.0/runs/1.0_BC_main_12/.lock")" = NO ] && break; sleep 5; done
term_run 1.0_A_main_cf5 || exit 5
for i in $(seq 30); do [ "$(on_server "test -e 1.0/runs/1.0_A_main_cf5/.lock")" = NO ] && break; sleep 5; done
for i in $(seq 5); do scripts/cs103.sh push10 >/dev/null 2>&1 && break; sleep 30; done
H=$(git rev-parse HEAD); C=$(python3 1.0/tools/run.py --code-hash)
[ "$(on_server "[ \"\$(.venv/bin/python 1.0/tools/run.py --code-hash)\" = $C ] && test -f 1.0/tools/session_m3.py")" = YES ] \
  && say "3 code pushed to cs103 (commit $H, hash $C)" || say "3 ALERT the code on cs103 is not $C after push10 (M3 waits; launch10 pushes again)"
c=$(check 1.0_BC_main_12); say "3 cf5 workers left running (D and R do not run their sessions meanwhile): $(echo "$c" | field cf5_unfinished_workers)"
start_m3() {  # main 12-02 02:2x (independent review): start one M3 driver ($1 tag, $2 card UUID, $3 tasks), confirm it
  # (the cs103.sh bg pid file is alive, or its editor server folder exists) and try again up to 5 times; never a second
  # copy while one is alive
  local k C H
  C=$(python3 1.0/tools/run.py --code-hash); H=$(git rev-parse HEAD)
  for k in 1 2 3 4 5; do
    if scripts/cs103.sh gpus 2>/dev/null | grep -q "RUNNING 1.1_M3_driver_$1 "; then say "8 M3 driver $1 already running"; return 0; fi
    scripts/cs103.sh run "cat > tmp/ops_agent/m3_driver.py" < "$SP/m3_driver.py" >/dev/null 2>&1
    scripts/cs103.sh bg 1.1_M3_driver_$1 ".venv/bin/python tmp/ops_agent/m3_driver.py --uuid $2 --tasks $3 --tag $1 --commit $H --code $C" >/dev/null 2>&1
    sleep 120
    if scripts/cs103.sh gpus 2>/dev/null | grep -q "RUNNING 1.1_M3_driver_$1 " \
       || [ "$(scripts/cs103.sh run "ls 1.0/runs | grep -c '^1.1_M3_server_qwen3.5-2b_$1'" 2>/dev/null | tail -1)" != 0 ]; then
      say "8 M3 driver $1 started on $2 ($3), commit $H"; return 0
    fi
    say "8 ALERT M3 driver $1 not confirmed (try $k)"; sleep 60
  done
  return 1
}
launch_D() {
  say "6 cf5 sessions D runs only in its last stage (must be done before D's stage main): $(echo "$c" | field d_later)"
  launch_retry $DID env CS103_DEVICES=$G2 scripts/cs103.sh launch10 --run-id $DID --job 1.0/tools/run_1_0_A.py \
    --config 1.0/configs/1_0_A.yaml -- $A_COMMON --only-tasks $D --defer-main-arms tool_only,random_search \
    --slots $G2:2 || { say "6 ALERT launch D failed (tried again later)"; return 1; }
  DUP=1
  say "6 D launched on GPU2 (main 12-02 02:1x: GPU3 goes to the second M3 driver)"
  # main 12-02 02:1x (theo "GPU를 많이 줬으면 그에 걸맞게"): the second M3 driver on GPU3 (JSON + CounterFact P131 pairs)
  start_m3 b $G3 ifeval_json_format,counterfact_P131 && M3BUP=1
}
launch_M3() {  # 12-01 22:5x (main): 1.1 M3 on GPU4 - a 2B editor server + two M3 sessions (m3_driver.py, on cs103)
  C=$(python3 1.0/tools/run.py --code-hash); H=$(git rev-parse HEAD)
  o=$(scripts/cs103.sh run "cat > tmp/ops_agent/m3_driver.py && .venv/bin/python tmp/ops_agent/m3_driver.py --uuid $G4 --dry-run 2>&1 | tail -3" < "$SP/m3_driver.py" 2>/dev/null)
  say "8 M3 dry run: $o"
  echo "$o" | grep -q "dry run: server" || { say "8 ALERT M3 dry run failed (tried again later)"; return 1; }
  start_m3 a $G4 output_code_remapping,ifeval_english_lowercase && M3UP=1
}
DUP=0; M3UP=0; M3BUP=0; Q13UP=0
# 4. every editor server main_12 left: stopped when no session of theirs runs (a 4B session ends within ~18 min).
# Meanwhile D starts as soon as GPU2-3 are clear and M3 as soon as GPU4 is clear (step 6 rules).
for i in $(seq 40); do
  o=$(scripts/cs103.sh run "cat > tmp/ops_agent/m13_smallsrv.py && .venv/bin/python tmp/ops_agent/m13_smallsrv.py 1.0_BC_main_12 --do" < "$SP/smallsrv.py" 2>/dev/null)
  say "4 servers: ${o:-no answer}"
  c=$(check 1.0_BC_main_12)
  [ "$DUP" = 0 ] && [ "$(echo "$c" | field clear_D)" = true ] && launch_D
  [ "$M3UP" = 0 ] && [ "$(echo "$c" | field clear_M3)" = true ] && launch_M3
  echo "$o" | grep -q DONE && ! echo "$o" | grep -q KEEP && break    # a full answer with nothing kept
  [ "$i" = 40 ] && { say "4 ALERT a server still has sessions after 40 tries (report to main)"; break; }
  sleep 30
done
# 5-7. one loop: D (GPU2-3) and M3 (GPU4) when their cards clear; main_13 on GPU1 when GPU1 is clear and cf5's last
# worker is done; R on GPU1 when main_13 has ended. ALERT if D reaches its last stage while a cf5 session it runs there is
# open. At most 14 h.
RUP=0
for i in $(seq 840); do
  if [ "$Q13UP" = 1 ]; then c=$(check 1.0_BC_main_13 1.0_A_main_cf5 $DID); else c=$(check 1.0_BC_main_12 1.0_A_main_cf5 $DID); fi
  say "5 D=$DUP M3=$M3UP Q13=$Q13UP R=$RUP clear_D=$(echo "$c" | field clear_D) clear_M3=$(echo "$c" | field clear_M3) clear_Q13=$(echo "$c" | field clear_Q13) q13=$(echo "$c" | field q13_state) d_stage=$(echo "$c" | field d_stage)"
  st=$(echo "$c" | field d_stage); later=$(echo "$c" | field d_later)
  if [ "$st" = '"main"' ] && [ "$later" != "[]" ] && [ "$later" != "null" ]; then say "7 ALERT: D reached its last stage while cf5 sessions $later are open: report to main"; fi
  [ "$DUP" = 0 ] && [ "$(echo "$c" | field clear_D)" = true ] && launch_D
  [ "$M3UP" = 0 ] && [ "$(echo "$c" | field clear_M3)" = true ] && launch_M3
  [ "$DUP" = 1 ] && [ "$M3BUP" = 0 ] && start_m3 b $G3 ifeval_json_format,counterfact_P131 && M3BUP=1
  if [ "$Q13UP" = 0 ] && [ "$(echo "$c" | field clear_Q13)" = true ]; then
    launch_retry 1.0_BC_main_13 scripts/cs103.sh launch10 --run-id 1.0_BC_main_13 --job 1.0/tools/schedule.py --config 1.0/configs/schedule.yaml \
      --kind sweep --gpus none -- --only-tasks $TASKS --adopt-servers 1.0_BC_main_12 \
      && { Q13UP=1; say "5 main_13 launched on GPU1"; sleep 90; scripts/cs103.sh run "grep -E 'adopted|stop |launched|slot|refused|PAUSED|ERROR' 1.0/runs/1.0_BC_main_13/log.txt | tail -8"; } \
      || say "5 ALERT launch10 main_13 failed 5 times: the B·C queue is down, report to main"
  fi
  # review 02:3x: R's launch10 pushes the Mac tree; never while an M3 driver (or the CounterFact v4 run) still runs on cs103,
  # whose sessions are checked against the code hash of the boundary push
  if [ "$Q13UP" = 1 ] && [ "$RUP" = 0 ] && [ "$(echo "$c" | field clear_R)" = true ] \
     && ! scripts/cs103.sh gpus 2>/dev/null | grep -q -E "RUNNING (1.1_M3_driver|1.1_M1v4_cf)"; then
    launch_retry $RID env CS103_DEVICES=$G1 scripts/cs103.sh launch10 --run-id $RID --job 1.0/tools/run_1_0_A.py \
      --config 1.0/configs/1_0_A.yaml -- $A_COMMON --only-tasks $R --slots $G1:2 && { RUP=1; say "7 R launched on GPU1"; } \
      || say "7 ALERT launch R failed 5 times"
  fi
  [ "$DUP" = 1 ] && [ "$M3UP" = 1 ] && [ "$M3BUP" = 1 ] && [ "$Q13UP" = 1 ] && [ "$RUP" = 1 ] && break
  sleep 60
done
say "hand-over done: D=$DUP ($DID, GPU2-3) M3=$M3UP (GPU4) main_13=$Q13UP (GPU1) R=$RUP ($RID, GPU1 after main_13)"
