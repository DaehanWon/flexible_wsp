#!/bin/bash
# ops agent (12-01 23:5x): one 10-minute round, read only on the servers: cs103 GPU1-4 (10 x 30 s), the main_12 queue
# counts, the newest host-sync block and the watcher's last line; appends one records/ops line and one audit line.
# usage: bash 1.0/ops/m13/round.sh [wait s]
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
sleep "${1:-0}"
G="GPU-50776127-27b1-9aa1-3419-85b292da4f04,GPU-37da427c-e23c-7d0f-9283-075083ce9ac9,GPU-a7b392fa-70f7-934d-38c5-898360e57d31,GPU-6c3df329-6760-6320-4613-e6a25973be69"
T0=$(TZ=Asia/Seoul date '+%H:%M')
S=$(scripts/cs103.sh run "for i in \$(seq 10); do nvidia-smi --id=$G --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 30; done" 2>/dev/null)
T1=$(TZ=Asia/Seoul date '+%H:%M')
Q=$(scripts/cs103.sh run "python3 -c \"import json;from collections import Counter;q=json.load(open('1.0/runs/1.0_BC_main_12/queue.json'));c=Counter(s['state'] for s in q['sessions']);l=Counter(s['editor'].replace('qwen3.5-','').replace('gpt-oss-','') for s in q['sessions'] if s['state'] in ('pending','running'));print(q['updated_at'][11:16], c.get('done'), len(q['sessions']), dict(l))\"" 2>/dev/null)
H=$(awk '/^===/{blk=""} {blk=blk"\n"$0} END{print blk}' 1.0/ops/m13/hostsync.log 2>/dev/null | grep -E "running k" | sed 's/^ *//' | tr '\n' ';' | cut -c1-500)
W=$(tail -1 1.0/ops/m13/go.log 2>/dev/null | cut -c1-40)
printf '%s\n' "$S" | python3 -c '
import sys, json, datetime as dt
t0, t1, q, h, w = sys.argv[1:6]
d = {}
for ln in sys.stdin:
    p = [x.strip() for x in ln.split(",")]
    if len(p) == 3 and p[0].isdigit():
        d.setdefault(int(p[0]), []).append((float(p[1]) / 1024, float(p[2])))
g = ", ".join(f"GPU{i} {sum(x[0] for x in v)/len(v):.1f} GiB {sum(x[1] for x in v)/len(v):.0f}%" for i, v in sorted(d.items()) if 1 <= i <= 4)
low = [f"GPU{i}" for i, v in sorted(d.items()) if 1 <= i <= 4 and sum(x[0] for x in v)/len(v) < 30]
g2 = g or "cs103 읽기 실패"; q2 = q or "읽기 실패"; h2 = h or "-"
verdict = ("문제: 평균 30 GiB 아래 " + ",".join(low)) if low else ("문제: cs103 읽기 실패" if not g else "이상 없음")
line = f"- {t1} 10분 점검({t0}~{t1}): {g2}. main_12(갱신 시각, 끝, 전체, 남은 편집자) {q2}. 호스트: {h2}. 감시 고리: {w}. {verdict}."
open("records/ops/2026-12-01.md", "a").write(line + "\n")
at = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
items = [{"what": "cs103 GPU", "state": "ok" if g and not low else "문제", "detail": g2, "action": "main_12 유지, 경계 감시"},
         {"what": "B·C main_12", "state": "ok" if q else "문제", "detail": q2, "action": "go.sh auto"},
         {"what": "호스트(GB10·MLML)", "state": "ok", "detail": h2[:300], "action": "hostsync 10분"}]
open("1.0/ops/audit.jsonl", "a").write(json.dumps({"at": at, "ok": bool(g) and not low and bool(q), "by": "실무 에이전트", "items": items}, ensure_ascii=False) + "\n")
print(line)
' "$T0" "$T1" "$Q" "$H" "$W"
