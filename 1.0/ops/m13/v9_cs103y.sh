#!/bin/bash
# 12-05 16:3x KST v9_cs103y.sh = x + 작업 크기 하나: 1.1_MM2B_smoke_lora, 1.1_MM2B_lora_* (Qwen2.5-3B LoRA 전문가 학습; 실측 최대 21.1 GiB, 1.1_MM2_smoke_lora) 22 GiB. x는 이 줄들을 30으로 세어 카드당 둘까지만 올렸다(카드마다 40 ~ 60 GiB가 비어 있었다). 하드리밋 20:00 때문에 지금 도는 줄 옆에 셋째로 올린다(크기 합 30 + 30 + 22 = 82 <= CAP 86, 실측 사용량 + 22 <= 78). 멈춤 v9_cs103y_stop. x가 도는 동안에는 시작을 거부한다.
# 12-05 03:5x KST v9_cs103x.sh = w + 띄우기 확인: 원격 시작 응답("started …")을 받았을 때만 그 줄을 DONE으로 적는다. w는 띄우는 ssh가 시간 초과돼도 DONE으로 적어 그 줄이 영영 안 돌았다(1.1_SC_gc_cfP37_12_5, 00:58 → II_N50 게이트 묶음이 1개 모자람). 응답이 없으면 그 회차를 끝내고 다음 회차에 다시 본다(이미 떠 있으면 실행 목록·started 확인이 걸러 준다). 멈춤 v9_cs103x_stop.
# 12-05 00:3x KST v9_cs103w.sh = v + tree_ok 강인화: 코드 해시 읽기를 3번까지 재시도하고, 빈값(ssh 끊김)은 "unreadable"로 그 회차만 건너뛴다(영구 skip 금지). 진짜 해시 불일치만 ALERT+DONE. v는 일시 ssh 오류로 sc_train2 lora 줄(cfP37_14_6·rfs_23_6)을 영영 건너뛰어 GSCALE 묶음이 안 찼다. 재시작으로 DONE을 비워 그 줄을 다시 돌린다. 멈춤 v9_cs103w_stop.
# 12-04 18:0x KST v9_cs103v.sh = u + up to 4 launches per round (u placed one job per round and short jobs drained cards faster than that; GPUs 1/5/6 sat idle with SC training not yet reached). Each launch still re-reads its card memory right before starting. Own stop flag v9_cs103v_stop; refuses while u runs.
# 12-04 17:2x KST v9_cs103u.sh = t + each read of cards, locks and the run list is retried up to 3 times 10 s apart before a round is skipped (t lost a 120 s round about every 3 minutes to cs103 ssh drops while cards 2·4·6 sat empty). Own stop flag v9_cs103u_stop; refuses to start while t runs.
# 12-04 17:1x KST v9_cs103t.sh = s + (1) each round tries the least-used card first (memory.used from that round's read), (2) sizes from the verifications: 1.1_SC_gc_* 36, XINTERF/POSMASK LoRA 24, other XINTERF/OOD/POSMASK 16. Own stop flag v9_cs103t_stop; refuses to start while s runs.
# 12-04 14:5x KST v9_cs103s.sh = r + GPU6 alone while flags/gpu6_ok exists (user: "6번까지 써도 돼"; GPU7 stays out unless gpu67_ok); own stop flag v9_cs103s_stop; refuses to start while r runs. Everything else as r.
# 12-03 17:4x (ddddewang, handover): v9_cs103l.sh = k run from penguin with ssh-key access (scripts/cs103k.sh, no password file);
# 12-04 01:1x (ddddewang: GPU 최적화 점검): n = m + 해부·누수 작업 크기를 실측(최대 21.6 GiB)에 맞춰 24 GiB로 잡아 카드당 3개까지 올림.
# 12-04 01:5x: o = n + 실험 B 참조선 작업(1.1_MECHB_ref_*, 카드에서 약 31 GiB)을 33 GiB로 잡음.
# 12-04 02:5x: p = o + Qwen2.5-0.5B 작업(1.1_MECHG_*, 1.1_MECHS_*, 실측 최대 6.6 GiB)을 10 GiB로 잡음.
# 12-04 03:1x: q = p + 방법 G 팔별 크기(kl·gatekl 28 GiB, gate 14 GiB; 시험 실행 실측 24.5·11.0 GiB).
# 12-04 04:2x: r = q + 1.1_MECHG2_*(실측 4~11 GiB) 14 GiB, 1.1_RS_v9gate_*(v9lmkl 실측 29.7 GiB 기준) 36 GiB.
# GPU6/7 join only while 1.0/ops/m13/flags/gpu67_ok exists (another study holds them now); own stop flag v9_cs103t_stop; refuses to start while k runs.
# 12-03 16:2x: v9_cs103j.sh = i + job size 40 GiB for 1.1_LMERGE_grid2 and 1.1_LREGMEAN_main/smoke (independent check 16:2x: the tool peaks at 31.6 GiB allocated, ~33-35 GiB on the card); own stop flag v9_cs103k_stop; refuses to start while i runs.
# 12-03 14:5x: v9_cs103i.sh = h with the per-card wait after our own launch cut from 300 s to 120 s. Short lines (teacher
# references ~4 min) left cards idle up to 5 min; the summed-size rule (ledger sizes + new size <= CAP) already bounds memory.
# Own stop flag v9_cs103k_stop; refuses to start while h runs.
# 12-03 14:3x: v9_cs103h.sh = g + job size of the 4-12-layer fact merging lines (1.1_FMERGE_*) 16 GiB like the other
# merge-scale runs (measured peak 15.6 GiB at 32 rules). Own stop flag v9_cs103h_stop; refuses to start while g runs.
# 12-03 13:5x: v9_cs103g.sh = f with updated job sizes: range-suite lines of ours 36 GiB (a 35.5 GiB peak is on record),
# the LoRA merge tool 40, LoRA on filtered data 32. Own stop flag v9_cs103g_stop; refuses to start while f runs.
# 12-03 13:3x: v9_cs103f.sh = e + job sizes by name (est_of): rescoring / general eval / calibration 12 GiB, merge-scale 16 GiB,
# range-suite v9 and v9vf2 32 GiB, everything else EST (30). A card admits a job when measured used + its size <= CAP - 8 AND
# the summed sizes of our running ledger jobs on it + its size <= CAP (so 2 big + 1 small fit, 3 big never do); at most 4 jobs
# per card. Before, every job counted as one of two big slots, so two 10-GiB jobs blocked a card. Own stop flag v9_cs103f_stop.
# 12-03 13:1x: v9_cs103e.sh = d + (1) the 5-minute wait is kept PER CARD (a card is not used again within 300 s of our
# last launch on it) instead of globally, so empty cards fill at about one launch a minute; (2) the "already started" check
# reads one list of run folders per round instead of one ssh per job line (fails closed: no list, no round). Admission
# rules (used + EST <= CAP - 8, at most 2 of our jobs per card by the ledger, locks, code hash) are unchanged.
# Own stop flag v9_cs103e_stop; refuses to start while d runs.
# main 12-02 14:4x: the cs103 launcher for v9 runs. It places a job only while the final-check launcher (fc_cs103.sh) is NOT
# running, so that one loop at a time decides about the cards (two loops reading the same free card in the same minute would
# put three jobs on it). Admission is the one fc_cs103.sh has had since the 14:27 incident:
#   - one read per round (cards + running jobs from ONE call); the round is skipped unless all four cards and at least one
#     RUNNING line came back (an empty job list during a connection drop must not read as "nothing runs");
#   - memory.used + EST <= CAP - 8 (78 GiB) AND (our jobs on the card + 1) x EST <= CAP (86 GiB); at most 2 of our jobs
#     per card; nothing on GPU2 while the 1.0 reference run D is there; 5 minutes between two launches.
# Placements go to the same ledger as the final check (fc_cards.txt), so the jobs of both are counted per card.
# 12-02 22:0x (incident: the M3p9 driver and this loop admitted on the same snapshot of GPU4, 94 GiB): cards that an M3p
# driver holds (cs103 tmp/ops_agent/m3p_card_<UUID>, written by m3p_wait_launch.sh) are skipped, and the lock list is read
# again right before a launch. v9_cs103b.sh is this file with that change (the running v9_cs103.sh was not edited in place).
# 12-02 23:4x (review of the ops scripts): v9_cs103c.sh = b + (1) the lock read fails CLOSED (a remote marker LOCKS_OK must come
# back, else the round is skipped / nothing is launched), (2) right before a launch the card memory is read again and the
# admission rule re-checked, (3) its own stop flag v9_cs103c_stop, and it refuses to start while another launcher runs.
# Jobs: 1.0/ops/m13/v9_cs103.jobs, read again every round (lines can be appended while this runs), one job per line:
#   name | gate flag in flags/ (- = none) | code folder on cs103 | git commit | code hash | run.py args after the common ones
# name@resume = a run that was stopped and is continued with --resume. A job whose run folder already has a manifest is
# never started twice. Stop this loop: touch 1.0/ops/m13/flags/v9_cs103_stop
#   nohup bash 1.0/ops/m13/v9_cs103.sh >> 1.0/ops/m13/v9_cs103.log 2>&1 &
# 12-03 02:3x: v9_cs103d.sh = c + GPU5 (theo "gpu cs103 5번도 써도돼. process 다 없어지면 사용 바로시작"): GPU5 joins the
# cards only while 1.0/ops/m13/flags/gpu5_free exists (written by gpu5_watch.sh after two idle reads: < 1 GiB, 0 %); the card
# list is rebuilt every round; same admission rules; own stop flag v9_cs103d_stop; refuses to start while c runs.
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
G1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
G2=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
G4=GPU-6c3df329-6760-6320-4613-e6a25973be69
G5=GPU-446f0d79-347a-62cb-f394-be4a9f8b410e
G6=GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419
G7=GPU-cff86157-308b-5bfb-7f38-3a9801628cf9
BASE_CARDS="1:$G1 3:$G3 4:$G4 2:$G2"
CARDS="$BASE_CARDS"
PLACED=1.0/ops/m13/fc_cards.txt; touch "$PLACED"
JOBF=1.0/ops/m13/v9_cs103.jobs
FLAGS=1.0/ops/m13/flags
PY=/data/daehan/Flexible_WSP/.venv/bin/python
EST=${EST:-30}; CAP=86
ts() { TZ=Asia/Seoul date +%T; }
est_of() { case "$1" in 1.1_SC_gc_*) echo 36;; 1.1_XINTERF_lora2_*|1.1_POSMASK_lora*|1.1_POSMASK_*_lora*) echo 24;; 1.1_XINTERF_*|1.1_OOD_*|1.1_POSMASK_*) echo 16;; 1.1_MECHG2_*) echo 14;; 1.1_RS_v9gate_*) echo 36;; 1.1_MECHG_*kl) echo 28;; 1.1_MECHG_*) echo 14;; 1.1_MECHS_*) echo 10;; 1.1_MECHB_ref_*) echo 33;; 1.1_MECHT_*|1.1_MECHT2_*|1.1_MECHB_*|1.1_LEAK_*) echo 24;; 1.1_CFP_*|1.1_GENEVAL*|1.1_CF16_cal*) echo 12;; 1.1_MSCALE_*|1.1_FMERGE_*) echo 16;; 1.1_LMERGE_main|1.1_LMERGE_smoke|1.1_LMERGE_grid2|1.1_LREGMEAN_main|1.1_LREGMEAN_smoke) echo 40;; 1.1_RS_v9_*|1.1_RS_v9lmkl_*|1.1_RS2_v9_*|1.1_RS2_vf2_*|1.1_RS2_smoke|1.1_V9NLNS_*) echo 36;; 1.1_LORAVF_*) echo 32;; 1.1_MM2B_smoke_lora|1.1_MM2B_lora_*) echo 22;; *) echo $EST;; esac; }
trim() { printf '%s' "$1" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'; }
fc_alive() { ps -axww -o command | grep -q "[b]ash 1.0/ops/m13/fc_cs103.sh"; }
locks() { scripts/cs103k.sh run "ls /data/daehan/Flexible_WSP/tmp/ops_agent/ 2>/dev/null | grep '^m3p_card_' | sed 's/^m3p_card_//'; echo LOCKS_OK" 2>/dev/null | grep -E '^(GPU-|LOCKS_OK$)'; }
started() { echo "$slist" | grep -q -x -F -- "$1"; }
# w (12-05): read the code hash up to 3 times; echo "match" / "mismatch:<hash>" / "unreadable" (empty reads = ssh hiccup, not a real mismatch)
tree_ok() {
  local h i=0
  while [ $i -lt 3 ]; do
    h=$(scripts/cs103k.sh run "cd $1 && $PY 1.0/tools/run.py --code-hash" 2>/dev/null | tail -1)
    case "$h" in
      "$2") echo match; return 0 ;;
      "") i=$((i+1)); sleep 5 ;;
      *) echo "mismatch:$h"; return 1 ;;
    esac
  done
  echo unreadable; return 2
}
if ps -axww -o command | grep -E "[b]ash 1.0/ops/m13/(v9_cs103|v9_cs103b|v9_cs103c|v9_cs103d|v9_cs103e|v9_cs103f|v9_cs103g|v9_cs103h|v9_cs103i|v9_cs103j|v9_cs103k|v9_cs103r|v9_cs103s|v9_cs103t|v9_cs103u|v9_cs103v|v9_cs103w|v9_cs103x|fc_cs103|v7_cs103)\.sh" >/dev/null; then echo "$(ts) another launcher is running: refusing to start"; exit 1; fi
mkdir 1.0/ops/m13/flags/cs103_launcher.lock 2>/dev/null || { echo "$(ts) another launcher holds 1.0/ops/m13/flags/cs103_launcher.lock: refusing to start"; exit 1; }
trap 'rmdir 1.0/ops/m13/flags/cs103_launcher.lock 2>/dev/null' EXIT
echo "$(ts) start: jobs from $JOBF, EST $EST GiB, cap $CAP GiB (admission at $((CAP - 8))), waits while fc_cs103.sh runs"
DONE=" "; said=0
for t in $(seq 5000); do
  [ -f "$FLAGS/v9_cs103y_stop" ] && { echo "$(ts) stop flag: end"; exit 0; }
  if [ -f "$FLAGS/gpu5_free" ]; then CARDS="$BASE_CARDS 5:$G5"; else CARDS="$BASE_CARDS"; fi
  [ -f "$FLAGS/gpu67_ok" ] && CARDS="$CARDS 6:$G6 7:$G7"
  [ -f "$FLAGS/gpu6_ok" ] && [ ! -f "$FLAGS/gpu67_ok" ] && CARDS="$CARDS 6:$G6"   # s (12-04 14:5x, user): GPU6 only, GPU7 stays out
  if fc_alive; then [ "$said" = 1 ] || echo "$(ts) the final-check launcher is still placing jobs: waiting"; said=1; sleep 120; continue; fi
  [ -f "$JOBF" ] || { sleep 120; continue; }
  for _try in 1 2 3; do   # u: retry a failed read after 10 s (cs103 ssh drops now and then) instead of losing a 120 s round
    snap=$(scripts/cs103k.sh gpus 2>/dev/null)
    [ "$(echo "$snap" | grep -c -E '^[1-4], ')" = 4 ] && echo "$snap" | grep -q '% /data' && break
    sleep 10
  done
  if [ "$(echo "$snap" | grep -c -E '^[1-4], ')" != 4 ] || ! echo "$snap" | grep -q '% /data'; then
    echo "$(ts) card read incomplete (connection?): round skipped"; sleep 120; continue
  fi
  # t (12-04 17:1x): try the least-used card first (by memory.used in this round's read). s tried cards in the fixed order
  # 1 3 4 2 5 6, and with one launch per round and a 120 s per-card wait, cards 1·3·4 took every job while 2·5·6 stayed empty.
  CARDS=$(for cd in $CARDS; do ci=${cd%%:*}; cu0=$(echo "$snap" | awk -F', *' -v i="$ci" '$1 == i {print int(($2+0)/1024)}' | head -1); echo "${cu0:-999} $ci $cd"; done | sort -n -k1,1 -k2,2 | awk '{print $3}' | tr '\n' ' ')
  run=$(echo "$snap" | awk '/^RUNNING /{print $2}')
  for _try in 1 2 3; do held=$(locks); echo "$held" | grep -q '^LOCKS_OK$' && break; sleep 10; done
  echo "$held" | grep -q '^LOCKS_OK$' || { echo "$(ts) lock read failed (connection?): round skipped"; sleep 120; continue; }
  for _try in 1 2 3; do
    slist=$(scripts/cs103k.sh run "cd 1.0/runs && for d in */; do [ -e \"\${d}manifest.json\" ] && echo \"\${d%/}\"; done; echo SLIST_OK" 2>/dev/null)
    echo "$slist" | grep -q '^SLIST_OK$' && break; sleep 10
  done
  echo "$slist" | grep -q '^SLIST_OK$' || { echo "$(ts) run list read failed (connection?): round skipped"; sleep 120; continue; }
  now=$(date +%s)
  launched=0
  while IFS= read -r line <&3; do
    case "$line" in ''|'#'*) continue ;; esac
    IFS='|' read -r name gate tree commit chash args <<EOF
$line
EOF
    name=$(trim "$name"); gate=$(trim "$gate"); tree=$(trim "$tree"); commit=$(trim "$commit"); chash=$(trim "$chash"); args=$(trim "$args"); only=""
    [ -n "$name" ] && [ -n "$args" ] || continue
    case "$DONE" in *" $name "*) continue ;; esac
    [ "$gate" = "-" ] || [ -f "$FLAGS/$gate" ] || continue
    rid=${name%@resume}
    if [ "$rid" != "$name" ]; then
      echo "$run" | grep -q "^$rid\$" && { DONE="$DONE$name "; continue; }
      st=$(scripts/cs103k.sh run "python3 -c \"import json; print(json.load(open('1.0/runs/$rid/status.json')).get('state'))\"" 2>/dev/null | tail -1)
      [ "$st" = ok ] && { echo "$(ts) $rid is ok: no resume"; DONE="$DONE$name "; continue; }
      [ "$st" = killed ] || [ "$st" = crashed ] || { echo "$(ts) $rid: state '$st' is neither killed nor crashed: not resumed this round"; continue; }
      args="--run-id $rid --resume"
      # 12-02 16:5x (incident 16:41: run.py --resume runs on the card in the run's manifest, whatever --gpus says, so the
      # final-check launcher's "cf5 on GPU3" ran on GPU1 next to two jobs): a resume is placed only on its manifest card.
      mcard=$(scripts/cs103k.sh run "python3 -c \"import json; print((json.load(open('1.0/runs/$rid/manifest.json')).get('gpus') or [''])[0])\"" 2>/dev/null | tail -1)
      only=""; for cd in $CARDS; do [ "${cd#*:}" = "$mcard" ] && only="$cd"; done
      [ -n "$only" ] || { echo "$(ts) $rid: manifest card '$mcard' is not one of ours: not resumed"; DONE="$DONE$name "; continue; }
    elif echo "$run" | grep -q "^$rid\$"; then DONE="$DONE$name "; continue
    elif started "$name"; then echo "$(ts) $name already started: counted"; DONE="$DONE$name "; continue; fi
    pick=""; only=${only:-}; je=$(est_of "$rid")
    for cd in ${only:-$CARDS}; do
      ci=${cd%%:*}; cu=${cd#*:}
      eval "last=\${LAST_$ci:-0}"; [ $((now - last)) -ge 120 ] || continue      # per-card wait after our own launch
      [ "$ci" = 2 ] && echo "$run" | grep -q '^1\.0_A_main_cf6_D$' && continue       # D's later stage holds ~63 GiB
      echo "$held" | grep -q "^$cu\$" && continue                                     # an M3p driver holds this card
      onc=0; wsum=0; for nm in $(awk -v i="$ci" '$2 == i {print $1}' "$PLACED" | sort -u); do if echo "$run" | grep -q "^$nm\$"; then onc=$((onc + 1)); wsum=$((wsum + $(est_of "$nm"))); fi; done
      [ "$onc" -lt 4 ] || continue
      u=$(echo "$snap" | awk -F', *' -v i="$ci" '$1 == i {print int(($2+0)/1024)}' | head -1); u=${u:-999}
      [ $((u + je)) -le $((CAP - 8)) ] || continue
      [ $((wsum + je)) -le $CAP ] || continue
      pick="$ci $cu $u"; break
    done
    [ -n "$pick" ] || break                                # no card now: the jobs keep their order, try again next round
    set -- $pick; ci=$1; cu=$2; u=$3
    held2=$(locks)
    echo "$held2" | grep -q '^LOCKS_OK$' || { echo "$(ts) $name: lock re-read failed: not launched this round"; break; }
    echo "$held2" | grep -q "^$cu\$" && { echo "$(ts) $name: GPU$ci was just taken by an M3p driver: not launched this round"; break; }
    snap2=$(scripts/cs103k.sh gpus 2>/dev/null)
    u2=$(echo "$snap2" | awk -F', *' -v i="$ci" '$1 == i {print int(($2+0)/1024)}' | head -1); u2=${u2:-999}
    [ $((u2 + je)) -le $((CAP - 8)) ] || { echo "$(ts) $name: GPU$ci now ${u2} GiB (was ${u}): not launched this round"; break; }
    tk=$(tree_ok "$tree" "$chash"); trc=$?
    if [ $trc -eq 2 ]; then echo "$(ts) $name: $tree code hash unreadable (ssh?): not launched this round"; break; fi
    [ $trc -eq 0 ] || { echo "$(ts) ALERT $name: $tree code hash is not $chash ($tk): skipped"; DONE="$DONE$name "; continue; }
    out=$(CS103_DEVICES=$cu scripts/cs103k.sh bg "$rid" "cd $tree && $PY 1.0/tools/run.py --git-commit $commit --expect-code-hash $chash --gpus $cu $args" 2>&1 | tail -1)
    echo "$rid $ci" >> "$PLACED"
    eval "LAST_$ci=$(date +%s)"
    echo "$(ts) $name on GPU$ci (size $je): ${u} GiB used before, $onc of our jobs there; $out"
    case "$out" in
      *started*|*"already running"*) DONE="$DONE$name "; launched=$((launched + 1)) ;;
      *) echo "$(ts) $name: launch not confirmed (ssh?): not marked done, retried next round"; break ;;   # x: w marked the line done even when the ssh that starts it timed out (1.1_SC_gc_cfP37_12_5, 12-05 00:58), so it never ran
    esac
    [ "$launched" -ge 4 ] && break        # v (12-04 18:0x): up to 4 launches per round so short jobs do not leave cards idle; each still re-reads its card's memory just before launch
  done 3< "$JOBF"
  if [ "$launched" -gt 0 ]; then sleep 40; else sleep 90; fi
done
echo "$(ts) ALERT round limit reached"
