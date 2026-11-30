#!/bin/bash
# Flexible_WSP dashboard collector. Every ~20 s it writes dashboard/www/data/ (served by the web server):
#   index.json   updated time, page stamp, GPU3/GPU4, /data free, our background jobs, list of notes and runs
#   notes/...    copies of notes/**/*.md and notes/research_log.csv (the page parses frontmatter and sections)
#   runs/<v>/    record.json and progress.json of each run (pulled small files only)
# It reads only canonical sources: notes/, runs/ (synced from the servers), `scripts/cs103.sh status`, `scripts/mlml.sh bengio mstatus`
# and `scripts/penguin.sh status`.
# Nothing else is kept here; a candidate that shows wrong means its note or record breaks the rules.
cd "$(dirname "$0")/.."
W=dashboard/www; D=$W/data
mkdir -p "$D/notes" "$D/runs"
TO() { perl -e 'alarm shift; exec @ARGV' "$@"; }
while true; do
  # 1. server: GPU3/4, disk, jobs (never longer than 40 s)
  if S=$(TO 40 scripts/cs103.sh status 2>/dev/null) && printf '%s' "$S" | grep -q '^#gpu'; then
    printf '%s\n' "$S" > "$D/server.txt.tmp" && mv "$D/server.txt.tmp" "$D/server.txt"; date +%s > "$D/server_ok"
  fi
  # 2. servers: small run files into runs/ (repo), then into the web data folder; MLML bengio once a minute (no queue reads)
  TO 60 scripts/cs103.sh syncruns >/dev/null 2>&1
  if [ $(( $(date +%s) - $(cat "$D/mlml_at" 2>/dev/null || echo 0) )) -ge 60 ]; then
    date +%s > "$D/mlml_at"
    TO 60 scripts/mlml.sh bengio syncruns >/dev/null 2>&1
    M=$(TO 40 scripts/mlml.sh bengio mstatus 2>/dev/null) && printf '%s\n' "$M" > "$D/mlml.txt.tmp" && mv "$D/mlml.txt.tmp" "$D/mlml.txt"
  fi
  # penguin (GB10): once a minute, small run files and our jobs, memory and temperature
  if [ $(( $(date +%s) - $(cat "$D/penguin_at" 2>/dev/null || echo 0) )) -ge 60 ]; then
    date +%s > "$D/penguin_at"
    TO 60 scripts/penguin.sh syncruns >/dev/null 2>&1
    PG=$(TO 40 scripts/penguin.sh status 2>/dev/null) && printf '%s\n' "$PG" | grep -q '^#jobs' && printf '%s\n' "$PG" > "$D/penguin.txt.tmp" && mv "$D/penguin.txt.tmp" "$D/penguin.txt"
  fi
  rsync -a --delete --include='*/' --include='record.json' --include='progress.json' --include='started' --include='finished' --exclude='*' runs/ "$D/runs/" 2>/dev/null
  # a host that starts a new run in an existing runs/<V> leaves the previous run's finished/record.json behind (the syncs never
  # delete): the web copy drops a finished stamp older than started, and a record.json written before the current start
  for rd in "$D"/runs/*/; do
    s=$(cat "$rd/started" 2>/dev/null); [ -n "$s" ] || continue
    se=$(date -j -u -f "%Y-%m-%dT%H:%M:%SZ" "$s" +%s 2>/dev/null) || continue
    f=$(cat "$rd/finished" 2>/dev/null)
    if [ -n "$f" ]; then fe=$(date -j -u -f "%Y-%m-%dT%H:%M:%SZ" "$f" +%s 2>/dev/null || echo 0); [ "$fe" -ge "$se" ] || rm -f "$rd/finished"; fi
    [ -f "$rd/record.json" ] && [ "$(stat -f %m "$rd/record.json")" -lt "$se" ] && rm -f "$rd/record.json"
  done
  # 3. notes (markdown + research log)
  rsync -a --delete --include='*/' --include='*.md' --include='research_log.csv' --exclude='*' notes/ "$D/notes/" 2>/dev/null
  # 4. index.json
  now=$(date +%s); ok=$(cat "$D/server_ok" 2>/dev/null || echo 0)
  gpus=$(sed -n '/^#gpu/,/^#disk/p' "$D/server.txt" 2>/dev/null | grep -E '^[0-9]' | jq -R -s -c 'split("\n") | map(select(length>0) | split(", ") | {index:(.[0]|tonumber), used:(.[1]|tonumber), total:(.[2]|tonumber), util:(.[3]|tonumber)})')
  sizes=$(sed -n '/^#sizes/,/^#jobs/p' "$D/server.txt" 2>/dev/null | grep -v '^#' | jq -R -s -c 'split("\n") | map(select(length>0) | split(" ") | {key:.[0], value:(.[1]|tonumber? // 0)}) | from_entries')
  disk=$(sed -n '/^#disk/{n;p;}' "$D/server.txt" 2>/dev/null | awk '{gsub("G","",$1); gsub("G","",$2); printf "{\"free_g\":%s,\"size_g\":%s}", $1, $2}')
  jobs=$( { sed -n '/^#jobs/,$p' "$D/server.txt" 2>/dev/null | tail -n +2 | sed 's/$/\tcs103/';
            awk -F'\t' '{st = ($2 == "running") ? "alive" : "dead"; print $1 "\t" st "\t" $3 "\t" $4 "\tbengio"}' "$D/mlml.txt" 2>/dev/null;
            sed -n '/^#jobs/,$p' "$D/penguin.txt" 2>/dev/null | tail -n +2 | sed 's/$/\tpenguin/'; } \
          | jq -R -s -c 'split("\n") | map(select(length>0) | split("\t") | {name:.[0], state:.[1], mtime:((.[2]//"0")|tonumber? // 0), last:(.[3]//""), host:(.[4]//"cs103")})')
  notes=$(cd "$D/notes" && find . -name '*.md' | sed 's|^\./||' | sort | jq -R -s -c 'split("\n") | map(select(length>0))')
  runs=$(cd "$D/runs" && for v in */; do v=${v%/}; [ -d "$v" ] || continue; printf '%s\t%s\t%s\t%s\n' "$v" "$([ -f "$v/record.json" ] && echo 1 || echo 0)" "$(cat "$v/started" 2>/dev/null)" "$(cat "$v/finished" 2>/dev/null)"; done | jq -R -s -c 'split("\n") | map(select(length>0) | split("\t") | {key:.[0], value:{record:(.[1]=="1"), started:.[2], finished:.[3]}}) | from_entries')
  pmem=$(sed -n '/^#mem/{n;p;}' "$D/penguin.txt" 2>/dev/null | awk 'NF == 2 {printf "{\"total_g\":%s,\"used_g\":%s}", $1, $2}')
  ptemp=$(sed -n '/^#temp/{n;p;}' "$D/penguin.txt" 2>/dev/null | grep -E '^[0-9]+$' || true)
  penguin=$(jq -n -c --argjson mem "${pmem:-null}" --argjson temp "${ptemp:-null}" --argjson at "$(cat "$D/penguin_at" 2>/dev/null || echo 0)" '{mem:$mem, temp:$temp, at:$at}')
  stamp=$(md5 -q "$W/index.html" 2>/dev/null | cut -c1-12)
  build=$(sed -n 's/^const BUILD = "\([^"]*\)".*/\1/p' "$W/index.html" | head -1)
  jq -n -c --arg updated "$(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S')" --arg stamp "$stamp" --arg build "$build" --argjson age "$((now - ok))" \
     --argjson gpus "${gpus:-[]}" --argjson disk "${disk:-null}" --argjson jobs "${jobs:-[]}" --argjson notes "${notes:-[]}" --argjson runs "${runs:-{\}}" \
     --argjson penguin "${penguin:-null}" --argjson sizes "${sizes:-{\}}" \
     '{updated:$updated, page_stamp:$stamp, page_build:$build, server_age_s:$age, gpus:$gpus, disk:$disk, jobs:$jobs, notes:$notes, runs:$runs, penguin:$penguin, run_mb:$sizes}' > "$D/index.json.tmp" \
     && mv "$D/index.json.tmp" "$D/index.json"
  # 5. derived state (the only status the page shows): per candidate, from jobs, run folders and records; verdict labels for
  #    records that predate verdict_label (written into the web copy only, recomputed every cycle); data/status.md; audit
  python3 - "$D" <<'DERIVE' 2>>dashboard/.derive.log || echo "derive failed $(date)" >> dashboard/.derive.log
import json, os, re, sys, statistics
D = sys.argv[1]
idx = json.load(open(f"{D}/index.json"))
jobs, runs = idx.get("jobs", []), idx.get("runs", {})
def fm(path):
    try:
        t = open(path, encoding="utf-8").read()
    except OSError:
        return {}
    m = re.match(r"^---\n(.*?)\n---", t, re.S)
    out = {}
    for line in (m.group(1).split("\n") if m else []):
        k = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if k:
            out[k.group(1)] = k.group(2).strip().strip("'\"")
    return out
cands = {}
for rel in idx.get("notes", []):
    f = fm(f"{D}/notes/{rel}")
    if f.get("type") == "candidate" and f.get("version"):
        cands[f["version"]] = {"note": rel, "note_status": f.get("status", ""), "title": os.path.basename(rel)[len(f["version"]) + 1:-3]}
def rec_of(v):
    try:
        return json.load(open(f"{D}/runs/{v}/record.json"))
    except (OSError, ValueError):
        return None
def prog_of(v):
    try:
        p = json.load(open(f"{D}/runs/{v}/progress.json"))
        return f"{p.get('stage', '')}" + (f" ({p.get('done')}/{p.get('total')})" if p.get("total") else "")
    except (OSError, ValueError):
        return ""
def label_of(r):
    """adopted / partial / rejected from the record's own fields and the criteria it stores; None when it cannot tell."""
    if not r or r.get("status") not in ("done",):
        return None, "기록이 끝나지 않음"
    if r.get("verdict_label") in ("adopted", "partial", "rejected"):
        return r["verdict_label"], "verdict_label"
    v = r.get("verdict")
    if isinstance(v, dict) and v.get("adopted") is True:
        return "adopted", "verdict.adopted"
    rows, crit = r.get("rows") or [], (r.get("config") or {}).get("criteria") or {}
    if r.get("criterion_pass") is True:
        return "adopted", "criterion_pass"
    if any(str(x.get("metric_name", "")).startswith("FVU") for x in rows) and crit.get("causal_rate") is not None:
        cz = [1 if c.get("ok") else 0 for c in r.get("causal") or []]   # component: the causal handle is usable on its own
        rate = sum(cz) / len(cz) if cz else 0
        fv = statistics.median([x["metric"] for x in rows if str(x.get("metric_name", "")).startswith("FVU")])
        ok_c, ok_f = rate >= crit["causal_rate"], fv <= crit.get("fvu_median", 0)
        return ("adopted" if ok_c and ok_f else "partial" if ok_c or ok_f else "rejected"), "criteria (component)"
    if any(x.get("task") == "backdoor" for x in rows) and r.get("criterion_pass") is False:
        return "rejected", "criterion_pass (task needs every criterion)"
    summ = r.get("summary")
    if isinstance(summ, dict) and any(isinstance(f, dict) and "reached_without_training" in f for f in summ.values()):
        return ("adopted" if any(f.get("reached_without_training") for f in summ.values() if isinstance(f, dict)) else "rejected"), "reached_without_training"
    if r.get("criterion_pass") is False:
        return "rejected", "criterion_pass"
    return None, "판정 필드 없음"
alive = {}
for j in jobs:
    if j.get("state") == "alive":
        alive.setdefault(j["name"], j)
derived, audit, rows_md = {}, [], []
for v in sorted(cands, key=lambda x: [int(t) if t.isdigit() else t for t in re.split(r"[._]", x)]):
    c = cands[v]
    olds = sorted([k for k in runs if re.fullmatch(re.escape(v) + r"_v\d+", k)], key=lambda k: int(k.rsplit("_v", 1)[1]))
    r = rec_of(v) if v in runs else None
    lab, why = label_of(r)
    prev = None
    for k in reversed(olds):
        pl, _ = label_of(rec_of(k))
        if pl:
            prev = {"ver": k, "label": pl}
            break
    j = alive.get(v)
    if j:
        st = {"state": "running", "stage": prog_of(v), "host": j.get("host"), "prev": prev or ({"ver": v, "label": lab} if lab else None)}
    elif v in runs:
        if r is None and not runs[v].get("finished"):
            st = {"state": "halted", "stage": prog_of(v)}
        elif r is None:
            st = {"state": "analyzing"}
        elif lab:
            st = {"state": lab, "label_source": why}
        else:
            st = {"state": "analyzing", "label_source": why}
            if r.get("status") == "done":
                audit.append(f"{v}: 판정 필드 없음 (record에 verdict_label이 없고 유도할 수 없음)")
        if r is not None:
            st["headline"] = r.get("headline", "")
            if lab and not r.get("verdict_label"):
                r["verdict_label"] = lab                       # the web copy only; the notebook's own record is the source
                r["verdict_label_derived"] = why
                json.dump(r, open(f"{D}/runs/{v}/record.json", "w"), ensure_ascii=False)
    elif olds:
        pr = rec_of(olds[-1])
        pl, why = label_of(pr)
        st = {"state": pl or "analyzing", "headline": (pr or {}).get("headline", ""), "from": olds[-1]}
    else:
        st = {"state": c["note_status"] or "planned", "from_note": True}
    if st.get("state") in ("failed",):
        st["state"] = "halted"
    derived[v] = st
    host = (j or {}).get("host") or next((x.get("host") for x in jobs if x["name"] == v), "")
    LBL = {"running": "실행 중", "halted": "멈춤 · 다시 돌림", "analyzing": "분석 중", "adopted": "채택", "partial": "일부 채택",
           "rejected": "기각", "planned": "계획", "building": "준비 중"}
    one = (st.get("stage") if st["state"] in ("running", "halted") else st.get("headline")) or ""
    rows_md.append(f"| {v} {c['title']} | {LBL.get(st['state'], st['state'])} | {one.replace('|', '/')[:160]} | {host or '–'} |")
# self-check: every alive experiment job has a note, every record is readable, no candidate shows a removed status
for name in alive:
    if re.fullmatch(r"\d+\.\d+_[A-Z]+", name) and name not in cands:
        audit.append(f"{name}: 실행 중인데 후보 노트가 없음")
for v, st in derived.items():
    if st["state"] == "running" and v not in alive:
        audit.append(f"{v}: 실행 중으로 유도됐는데 작업이 없음")
    if st["state"] not in ("running", "halted", "analyzing", "adopted", "partial", "rejected", "planned", "building"):
        audit.append(f"{v}: 알 수 없는 상태 {st['state']}")
idx["derived"], idx["audit"] = derived, audit
json.dump(idx, open(f"{D}/index.json.tmp", "w"), ensure_ascii=False)
os.replace(f"{D}/index.json.tmp", f"{D}/index.json")
open(f"{D}/status.md.tmp", "w").write("| 후보 | 상태 | 결과 한 줄 | 실행 위치 |\n|---|---|---|---|\n" + "\n".join(rows_md) + "\n")
os.replace(f"{D}/status.md.tmp", f"{D}/status.md")
DERIVE
  sleep 20
done
