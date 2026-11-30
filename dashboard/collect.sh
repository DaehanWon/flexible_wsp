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
        if r is None and not runs[v].get("finished") and c["note_status"] == "stopped":
            st = {"state": "stopped"}                     # stopped on purpose (the note records the decision), not a crash
        elif r is None and not runs[v].get("finished"):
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
           "rejected": "기각", "planned": "계획", "building": "준비 중", "stopped": "멈춤"}
    one = (st.get("stage") if st["state"] in ("running", "halted") else st.get("headline")) or ""
    rows_md.append(f"| {v} {c['title']} | {LBL.get(st['state'], st['state'])} | {one.replace('|', '/')[:160]} | {host or '–'} |")
# self-check: every alive experiment job has a note, every record is readable, no candidate shows a removed status
for name in alive:
    if re.fullmatch(r"\d+\.\d+_[A-Z]+", name) and name not in cands:
        audit.append(f"{name}: 실행 중인데 후보 노트가 없음")
for v, st in derived.items():
    if st["state"] == "running" and v not in alive:
        audit.append(f"{v}: 실행 중으로 유도됐는데 작업이 없음")
    if st["state"] not in ("running", "halted", "analyzing", "adopted", "partial", "rejected", "planned", "building", "stopped"):
        audit.append(f"{v}: 알 수 없는 상태 {st['state']}")
idx["derived"], idx["audit"] = derived, audit
json.dump(idx, open(f"{D}/index.json.tmp", "w"), ensure_ascii=False)
os.replace(f"{D}/index.json.tmp", f"{D}/index.json")
open(f"{D}/status.md.tmp", "w").write("| 후보 | 상태 | 결과 한 줄 | 실행 위치 |\n|---|---|---|---|\n" + "\n".join(rows_md) + "\n")
os.replace(f"{D}/status.md.tmp", f"{D}/status.md")
DERIVE
  # 6. adapter: the forked page (Square_Attention's dashboard) reads status.json in its own schema; built here from the same
  #    sources only (notes, records, progress, jobs, the derived state above). No number is written by hand.
  python3 - "$D" "$W" <<'ADAPT' 2>>dashboard/.derive.log || echo "adapt failed $(date)" >> dashboard/.derive.log
import json, os, re, sys, glob, time, statistics
D, W = sys.argv[1], sys.argv[2]
idx = json.load(open(f"{D}/index.json"))
derived, jobs, runs = idx.get("derived", {}), idx.get("jobs", []), idx.get("runs", {})
vkey = lambda x: [int(t) if t.isdigit() else t for t in re.split(r"[._]", x)]
def read(p):
    try:
        return open(p, encoding="utf-8").read()
    except OSError:
        return ""
def jload(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None
def split_note(t):
    m = re.match(r"^---\n(.*?)\n---\n?", t, re.S)
    fm = {}
    for line in (m.group(1).split("\n") if m else []):
        k = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if k:
            fm[k.group(1)] = k.group(2).strip().strip("'\"")
    return fm, (t[m.end():] if m else t)
def section(body, name):
    h = re.search(r"^##[ \t]+" + re.escape(name) + r"[ \t]*$", body, re.M)
    if not h:
        return ""
    rest = body[h.end():]
    e = re.search(r"^##[ \t]", rest, re.M)
    return (rest[:e.start()] if e else rest).strip()
def lead(t):                                              # first prose line; a section that is only a table: its first data row
    tab, hdr = "", False
    for line in str(t or "").split("\n"):
        s = line.strip()
        if s.startswith("|") and not re.match(r"^\|[\s:|-]+\|?$", s):
            if not hdr:
                hdr = True
            elif not tab:
                tab = " · ".join(x.strip() for x in s.strip("|").split("|") if x.strip())
        if not s or re.match(r"^(\||#|!\[|>|```|<!--|---|\$\$)", s):
            continue
        s = re.sub(r"^([-*+]|\d+[.)])\s+", "", s)
        s = re.sub(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", lambda m: m.group(2) or m.group(1), s)
        return re.sub(r"\*\*|`", "", s).strip()
    return re.sub(r"\*\*|`", "", tab)
def interim(t, state):                                   # an undecided candidate shows the first line of its note's 결과 as interim
    x = lead(t)
    return (("중간 · " if state in ("running", "analyzing", "halted") else "") + x) if x and state not in ("planned", "building") and not x.startswith("(") else ""
STAGE = {"running": ("실행 중", "run"), "halted": ("멈춤 · 다시 돌림", "stop"), "analyzing": ("분석 중", "ana"), "adopted": ("끝남", "ok"),
         "partial": ("끝남", "ok"), "rejected": ("끝남", "ok"), "planned": ("계획", "gray"), "building": ("준비 중", "idea"), "stopped": ("멈춤", "gray")}
VERDICT = {"adopted": "채택", "partial": "일부 채택", "rejected": "기각"}
def recs_of(v):                                           # the newest record of a candidate: its own, else its newest _vN copy
    r = jload(f"{D}/runs/{v}/record.json")
    if r:
        return v, r
    olds = sorted([k for k in runs if re.fullmatch(re.escape(v) + r"_v\d+", k)], key=lambda k: int(k.rsplit("_v", 1)[1]))
    for k in reversed(olds):
        r = jload(f"{D}/runs/{k}/record.json")
        if r:
            return k, r
    return None, None
alive = {j["name"]: j for j in jobs if j.get("state") == "alive"}
anyjob = {}
for j in sorted(jobs, key=lambda j: j.get("mtime", 0)):
    anyjob[j["name"]] = j
# ---------------- notes ----------------
notes, cands = [], {}
for rel in idx.get("notes", []):
    t = read(f"{D}/notes/{rel}")
    fm, body = split_note(t)
    typ, ver = fm.get("type", ""), fm.get("version", "")
    if typ not in ("candidate", "period") or not ver:
        continue
    base = os.path.basename(rel)[:-3]
    if typ == "period":
        notes.append({"file": "notes/" + rel, "type": "period", "version": ver, "status": fm.get("status", ""), "parent": fm.get("parent", ""),
                      "title": f"{ver} {fm.get('title') or base[len(ver):].strip()}", "headline": lead(body), "models": {}, "problems": []})
        continue
    st = derived.get(ver, {})
    state = st.get("state") or fm.get("status") or "planned"
    if state not in STAGE:
        state = "stopped" if fm.get("status") == "stopped" else state
    rv, rec = recs_of(ver)
    stage = STAGE.get(state, (state, "gray"))
    prog = jload(f"{D}/runs/{ver}/progress.json") if state in ("running", "halted") else None
    ps = ""
    j = alive.get(ver) or anyjob.get(ver)
    if prog and state == "running" and prog.get("total") and (prog.get("done") or 0) >= prog["total"]:
        # a finished stage while the run goes on means the notebook has moved to a stage that has not written progress yet:
        # show the run's own latest [worker] line instead of the old stage's 100%, and no fraction
        lw = re.sub(r"^\[worker\]\s*(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d KST \+[\d.]+m\s*)?", "", str((j or {}).get("last", ""))).strip()
        prog = {"stage": lw[:80] or str(prog.get("stage", "")) + " 끝남, 다음 단계"}
    if prog:
        ps = str(prog.get("stage", "")) + (f" ({prog.get('done')}/{prog.get('total')})" if prog.get("total") else "")
    sec = {k: section(body, k) for k in ("개요", "아이디어", "실험", "결과", "분석", "다음")}
    decided = state in VERDICT
    head = (rec or {}).get("headline", "") if rec else ""
    n = {"file": "notes/" + rel, "type": "candidate", "version": ver, "status": state, "parent": fm.get("parent", ""), "title": base,
         "headline": head or lead(sec["결과"]), "verdict": VERDICT.get(state, ""), "gain_s": head if decided else interim(sec["결과"], state), "adopt_s": "",
         "idea_s": lead(sec["개요"]) or lead(sec["아이디어"]), "exp_s": lead(sec["실험"]), "idea_short": "", "exp_short": "",
         "analysis_s": lead(sec["분석"]), "next_s": lead(sec["다음"]), "wait_s": "",
         "idea": "\n\n".join(x for x in (sec["개요"], sec["아이디어"]) if x), "exp": sec["실험"], "result": sec["결과"], "analysis": sec["분석"], "next": sec["다음"],
         "notebook": f"code/{ver.split('_')[0]}/{base}.ipynb", "steps": None, "grid": None, "grid_main": None, "task": None, "models": {},
         "diagram": os.path.exists(f"{W}/figs/{ver}.svg"), "problems": [], "status_note": fm.get("status", ""),
         "analysis_complete": decided, "stage": stage[0], "stage_cls": stage[1],
         "stage_why": ps if state in ("running", "halted") else (head if rec else ""),
         "prog_short": ps if state == "running" else "", "prog": (prog["done"] / prog["total"]) if prog and prog.get("total") and prog.get("done") is not None else None,
         "note_markdown": body, "record_version": rv, "host": (j or {}).get("host", "")}
    if (rec or {}).get("pending") and not decided:
        n["stage_why"] = (n["stage_why"] + " · " if n["stage_why"] else "") + rec["pending"]
    notes.append(n)
    cands[ver] = (n, rec)
# ---------------- runs: one notebook row per run folder (older _vN copies are superseded) ----------------
D_runs = []
for k, meta in sorted(runs.items(), key=lambda kv: vkey(kv[0])):
    base = re.sub(r"_v\d+$", "", k)
    rec = jload(f"{D}/runs/{k}/record.json")
    j = alive.get(base) if k == base else None
    st = "running" if j else ("superseded" if k != base else (rec or {}).get("status", "") or ("error" if not meta.get("finished") else "done"))
    st = {"failed": "error"}.get(st, st)
    D_runs.append({"tag": base, "name": k, "kind": "nb", "status": st, "host": ((j or anyjob.get(base)) or {}).get("host", "cs103")})
# ---------------- the leaderboard: interfaces as rows, the 0.2 metrics as columns ----------------
IFACE = [("a", "(a) 원시 가중치", "원시 가중치 + Python"), ("b", "(b) 활성값", "IWIBench 기본 도구"),
         ("b+", "(b+) 활성값 + 심기", "같은 뉴런 심기 연산, 사전 없음"), ("c", "(c) 특징", "SAE·transcoder latent"),
         ("d", "(d) 부품", "transcoder 부품을 스위치로 설치"), ("b-big", "(b-big) 큰 예산 대조", "관찰 예산 약 200배 · 반증 대조")]
SOURCES = {"a": ["0.1_B", "0.2_J", "0.2_L"], "b": ["0.1_B", "0.2_J", "0.2_L"], "b+": ["0.2_J"], "c": ["0.2_J", "0.2_L"], "d": ["0.2_J", "0.2_L"],
           "b-big": ["0.2_J"]}   # which candidate measures which interface (structure)
SIDE = ("tool", "접근 도구 (참고)", "0.2_A의 도구 조건", ["0.2_A"])
KNOWN_LOC = "15·19층 MLP down_proj"                       # where MIT's edit changed the model: the known location of the loop task
TASKS = {"json": ("json", "structured_response_default"), "length": ("length", "answer_length_control"),
         "language": ("language", "default_response_language")}
ALLR = []
for v, (n, rec) in cands.items():
    for r in (rec or {}).get("rows") or []:
        ALLR.append(dict(r, _v=v))
def is_task(r, t):
    if t == "loop":
        return r.get("task") == "loop"
    a, fam = TASKS[t]
    return r.get("task") == a or r.get("family") == fam
def iface_rows(x, rows=None):
    rows = ALLR if rows is None else rows
    if x == "tool":
        return [r for r in rows if r["_v"] in SIDE[3] and r.get("condition") == "tool"]
    return [r for r in rows if r.get("interface") == x]
def ep_ok(r):
    if r.get("episode_success") is not None:
        return bool(r["episode_success"])
    if "IWIBench" in str(r.get("metric_name", "")) and r.get("metric") is not None:
        return r["metric"] >= 0.5
    s = r.get("success")
    return s is True or (isinstance(s, (int, float)) and s >= 1)
mean = lambda xs: statistics.mean(xs) if xs else None
sgn = lambda d, f="{:.2f}": ("+" if d > 0 else "−" if d < 0 else "±") + f.format(abs(d))
def editors(rs):
    c = {}
    for r in rs:
        c[r.get("editor", "?")] = c.get(r.get("editor", "?"), 0) + 1
    return sorted(c, key=lambda e: -c[e])
def put_stats(rs):
    n = len(rs); k = sum(1 for r in rs if ep_ok(r)); m = mean([r["metric"] for r in rs if r.get("metric") is not None])
    return n, k, m
EMPTY = lambda why="미측정": {"empty": True, "label": why}
def cell_put(x, t, rows=None, name=None):
    mine = [r for r in iface_rows(x, rows) if is_task(r, t)]
    if not mine:
        return EMPTY()
    ref = [r for r in iface_rows("b", rows) if is_task(r, t)]
    eds = editors(mine)
    common = [e for e in eds if any(r.get("editor") == e for r in ref)]
    out, more = None, []
    for e in (common or eds):
        n, k, m = put_stats([r for r in mine if r.get("editor") == e])
        line = f"{k}/{n} 성공 · 평균 보상 {m:.2f}" if m is not None else f"{k}/{n} 성공"
        if x == "b":
            c = {"main": f"{k}/{n}", "cls": "", "label": f"기준 · {e}", "raw": f"평균 보상 {m:.2f}" if m is not None else ""}
        elif e in common:
            nb, kb, mb = put_stats([r for r in ref if r.get("editor") == e])
            d = (m or 0) - (mb or 0)
            c = {"main": sgn(d), "cls": "up" if d > 0 else "down" if d < 0 else "", "label": f"평균 보상 · {e}", "raw": f"{m:.2f} ({k}/{n})",
                 "ref": f"기준 (b) {mb:.2f} ({kb}/{nb}) → {name or x}", "delta": d}
        else:
            c = {"main": f"{k}/{n}", "cls": "", "label": f"성공 episode · {e}", "raw": f"평균 보상 {m:.2f}" if m is not None else "",
                 "caveat": "(b) 미측정: 기존 대비 없음"}
        if out is None:
            out = c
        else:
            more.append(f"{e}: {line}")
    out["more"] = more
    return out
FIRST = ("first_known_pass", "first_known_edit_pass", "known_location_first_pass")
FINAL = ("final_at_known", "final_edit_at_known", "final_touches_known")
pick = lambda r, ks: next((r[k] for k in ks if k in r), None)
def cell_mech(x, rows=None, name=None):
    """loop task, primary metric (0.2_L, 12-01 redesign): max per-layer cosine between the residual change an edit causes and MIT's"""
    mine = [r for r in iface_rows(x, rows) if is_task(r, "loop") and r.get("mech_cos") is not None]
    if not mine:
        return cell_loc(x, rows, name)
    m, n = mean([float(r["mech_cos"]) for r in mine]), len(mine)
    if x != "b":
        ref = [r for r in iface_rows("b", rows) if is_task(r, "loop") and r.get("mech_cos") is not None]
        if ref:
            mb = mean([float(r["mech_cos"]) for r in ref]); d = m - mb
            return {"main": sgn(d), "cls": "up" if d > 0 else "down" if d < 0 else "", "label": "MIT 편집과 같은 방향 (cosine)", "raw": f"{m:.2f} ({n} episode)",
                    "ref": f"기준 (b) {mb:.2f} ({len(ref)} episode) → {name or x}", "delta": d}
    return {"main": f"{m:.2f}", "cls": "", "label": "MIT 편집과 같은 방향 (cosine)" + (" · 기준" if x == "b" else ""), "raw": f"{n} episode"}
def cell_loc(x, rows=None, name=None):
    mine = [r for r in iface_rows(x, rows) if is_task(r, "loop") and any(k in r for k in FIRST + FINAL)]
    if not mine:
        return EMPTY()
    def st(rs):
        fp = [pick(r, FIRST) for r in rs]
        hit = [p for p in fp if p is not None]
        fin = [bool(pick(r, FINAL)) for r in rs if pick(r, FINAL) is not None]
        return len(rs), hit, fin
    n, hit, fin = st(mine)
    raw = f"찾음 {len(hit)}/{n}" + (f" · 마지막 편집이 위치 포함 {sum(fin)}/{len(fin)}" if fin else "")
    mp = mean(hit)
    if x != "b":
        ref = [r for r in iface_rows("b", rows) if is_task(r, "loop") and any(k in r for k in FIRST + FINAL)]
        if ref:
            nb, hb, fb = st(ref)
            if mp is not None and hb:
                d = mp - mean(hb)
                return {"main": sgn(d, "{:.1f}") + "회", "cls": "up" if d < 0 else "down" if d > 0 else "", "label": "처음 닿기까지 실행 횟수", "raw": f"{mp:.1f}회 · {raw}",
                        "ref": f"기준 (b) {mean(hb):.1f}회 (찾음 {len(hb)}/{nb}) → {name or x}", "delta": -d}
    return {"main": f"{mp:.1f}회" if mp is not None else "못 찾음", "cls": "" if mp is not None or x == "b" else "down", "label": "처음 닿기까지 실행 횟수" + (" · 기준" if x == "b" else ""),
            "raw": raw, "caveat": f"정답 위치: MIT 편집의 {KNOWN_LOC}"}
def cell_expl(x, rows=None, name=None):
    def rate(rs):
        e = [bool(r["explanation_ok"]) for r in rs if r.get("explanation_ok") is not None]
        return (sum(e) / len(e), sum(e), len(e)) if e else None
    a = rate(iface_rows(x, rows))
    if not a:
        return EMPTY()
    b = rate(iface_rows("b", rows)) if x != "b" else None
    if b:
        d = 100 * (a[0] - b[0])
        return {"main": sgn(d, "{:.0f}") + "%p", "cls": "up" if d > 0 else "down" if d < 0 else "", "label": "설명이 맞은 비율", "raw": f"{100 * a[0]:.0f}% ({a[1]}/{a[2]})",
                "ref": f"기준 (b) {100 * b[0]:.0f}% ({b[1]}/{b[2]}) → {name or x}", "delta": d / 100}
    return {"main": f"{100 * a[0]:.0f}%", "cls": "", "label": "설명이 맞은 비율" + (" · 기준" if x == "b" else ""), "raw": f"{a[1]}/{a[2]}"}
def cell_cost(x, rows=None, name=None):
    rs = iface_rows(x, rows)
    if not rs:
        return EMPTY()
    f = lambda rs, ks: mean([float(r[k]) for r in rs for k in ks[:1] if r.get(k) is not None] or [float(pick(r, ks)) for r in rs if pick(r, ks) is not None])
    calls, tok, par, ctx = f(rs, ("tool_calls",)), f(rs, ("forward_tokens", "target_tokens")), f(rs, ("params_changed",)), f(rs, ("context_tokens",))
    parts = [s for s in (f"도구 호출 {calls:.0f}" if calls is not None else "", f"대상 처리 token {tok:,.0f}" if tok is not None else "",
                         f"바꾼 숫자 {par:,.0f}" if par is not None else "", f"편집자 문맥 {ctx:,.0f}" if ctx else "") if s]
    if not parts:
        return EMPTY()
    rb = iface_rows("b", rows) if x != "b" else []
    tb = f(rb, ("forward_tokens", "target_tokens")) if rb else None
    if tok and tb:
        q = tok / tb
        return {"main": f"{q:.2f}×", "cls": "up" if q < 1 else "down" if q > 1 else "", "label": "대상 처리 token", "raw": " · ".join(parts), "ref": f"기준 (b) {tb:,.0f} → {name or x}"}
    return {"main": parts[0].split(" ")[-1], "cls": "", "label": parts[0].rsplit(" ", 1)[0] + (" · 기준" if x == "b" else ""), "raw": " · ".join(parts[1:])}
def cell_h1(x, rows=None, name=None):
    if x == "tool":
        return EMPTY("해당 없음")
    put = [r for r in (ALLR if rows is None else rows) if (is_task(r, "json") or is_task(r, "language")) and r.get("metric") is not None]
    by = lambda i, ed: mean([r["metric"] for r in put if r.get("interface") == i and re.search(ed, str(r.get("editor", "")))])
    if x == "a":
        return EMPTY("기준 (a)") if by("a", ".") is None else {"main": "기준", "cls": "", "label": "인터페이스 효과의 출발점", "raw": f"(a) 평균 보상 {by('a', '.'):.2f}"}
    big, small = by(x, r"120b"), by(x, r"20b(?!.*120b)")
    gx = None
    for ed in (r"120b", r"20b"):
        if by(x, ed) is not None and by("a", ed) is not None:
            gx, ged = by(x, ed) - by("a", ed), ed
            break
    if gx is None or big is None or small is None:
        return EMPTY()
    sz = big - small
    return {"main": sgn(gx), "cls": "up" if gx > sz else "down", "label": f"인터페이스 효과 ({x}−a)", "raw": f"편집자 크기 효과 (120b−20b) {sgn(sz)}",
            "ref": f"같은 편집자 {ged.replace('(?!.*120b)', '')}"}
COLS = [("json", "넣기 성공 · JSON", lambda x, rows=None, nm=None: cell_put(x, "json", rows, nm)),
        ("language", "넣기 성공 · 기본 언어", lambda x, rows=None, nm=None: cell_put(x, "language", rows, nm)),
        ("loc", "메커니즘 일치 (루프 제거)", cell_mech), ("expl", "설명 정확도 (H3)", cell_expl), ("cost", "비용", cell_cost), ("h1", "편집자 크기 대비 (H1)", cell_h1)]
# reference lines (never ranked): IWIBench table 3, the LLM-free edits and LoRA, from the records that carry them
def refline(fam):
    out = []
    for v, (n, rec) in sorted(cands.items(), key=lambda kv: vkey(kv[0])):
        s = (rec or {}).get("summary") or {}
        f = s.get(fam) if isinstance(s, dict) else None
        if not isinstance(f, dict) or "selected_training_free" not in f:
            continue
        tgt = next((r.get("target") for r in rec.get("rows", []) if r.get("family") == fam), "")
        t3 = next((r.get("existing_best_editor") for r in rec.get("rows", []) if r.get("family") == fam and r.get("existing_best_editor") is not None), None)
        if t3 is not None and not any(o.startswith("표 3") for o in out):
            out.append(f"표 3 편집자 최고 {t3:.2f}")
        out.append(f"편집자 없는 계산 {f['selected_training_free'].get('mean_reward', 0):.2f} ({v}, {tgt})")
        lo = [x.get("mean_reward") for m, x in (f.get("methods") or {}).items() if m.startswith("lora") and x.get("mean_reward") is not None]
        if lo:
            out.append(f"LoRA 최고 {max(lo):.2f} ({v})")
    return "참고선 · " + " · ".join(out) if out else ""
t3json = next((r.get("existing_best_editor") for r in ALLR if r.get("family") == "structured_response_default" and r.get("existing_best_editor") is not None), None)
header_notes = ["", refline("structured_response_default"), refline("default_response_language"), f"참고선 · MIT 편집 자신 = 1.00 · 위치 {KNOWN_LOC}", "", "", ""]
state_txt = lambda v: (STAGE.get(cands[v][0]["status"], ("", ""))[0] if v in cands else "노트 없음")
LB = []
for x, name, sub, srcs in [(i, nm, sb, SOURCES[i]) for i, nm, sb in IFACE] + ([(SIDE[0], SIDE[1], SIDE[2], SIDE[3])] if iface_rows(SIDE[0]) else []):
    cells = [fn(x, None, name.split(" ")[0]) for k, fn in [(c[0], c[2]) for c in COLS]]
    ds = [c.get("delta") for c in cells[:2] if not c.get("empty") and c.get("delta") is not None]
    put_measured = any(not c.get("empty") for c in cells[:2])
    srcs2 = sorted(set(srcs) | {r["_v"] for r in iface_rows(x)}, key=vkey)
    states = [cands[v][0]["status"] for v in srcs2 if v in cands]
    stage = ("측정 끝", "ok") if put_measured and "running" not in states else ("중간 측정", "ana") if any(not c.get("empty") for c in cells) else \
            ("실행 중", "run") if "running" in states else ("준비 중", "idea") if "building" in states else ("미측정", "gray")
    summ = " · ".join(f"{v} {state_txt(v)}" + (f" ({cands[v][1]['pending']})" if v in cands and (cands[v][1] or {}).get("pending") else "") for v in srcs2)
    LB.append({"key": x, "name": name, "sub": sub, "side": x == SIDE[0], "stage": list(stage), "summary": f"{sub} · {summ}",
               "open": next((v for v in reversed(srcs2) if v in cands), ""), "cells": cells,
               "score": (mean(ds) if ds else (0.0 if x == "b" and put_measured else None)), "above": sum(1 for d in ds if d > 0)})
main = [r for r in LB if not r["side"]]
ranked = sorted([r for r in main if r["score"] is not None], key=lambda r: (-r["score"], -r["above"]))
rest = [r for r in main if r["score"] is None]
for i, r in enumerate(ranked):
    r["rank"] = f"{i + 1}위"
for r in rest + [r for r in LB if r["side"]]:
    r["rank"] = "참고" if r["side"] else ""
LBrows = ranked + rest + [r for r in LB if r["side"]]
now_kst = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + 9 * 3600 - (-time.timezone if time.daylight == 0 else -time.altzone)))
top = {"intro": f"순위는 같은 편집자·같은 예산에서 IWIBench 기본 도구(b) 대비 넣기 성공으로 정한다. 참고선: IWIBench 표 3 편집자 최고 "
                f"{'—' if t3json is None else f'{t3json:.2f}'}(JSON), MIT 편집 위치 {KNOWN_LOC.split(' ')[0]}.",
       "asof": idx.get("updated", ""), "headers": ["인터페이스"] + [c[1] for c in COLS], "header_notes": header_notes,
       "rows": [{k: r[k] for k in ("key", "name", "sub", "side", "stage", "summary", "open", "cells", "rank")} for r in LBrows], "archive": [], "references": {}}
# ---------------- per-candidate metrics (한눈에: 실측 and 성능 지표) ----------------
def ref_cell(rec):
    if not rec:
        return EMPTY("기록 없음")
    s = rec.get("summary")
    if isinstance(s, dict) and any(isinstance(f, dict) and "selected_training_free" in f for f in s.values()):
        nm = {"structured_response_default": "JSON", "answer_length_control": "답 길이", "factual_update": "사실 고치기"}
        parts = [f"{nm[k]} {s[k]['selected_training_free'].get('mean_reward', 0):.2f}" for k in nm if isinstance(s.get(k), dict) and "selected_training_free" in s[k]]
        lo = [(k, max([x.get("mean_reward") or 0 for m, x in (s[k].get("methods") or {}).items() if m.startswith("lora")] or [0])) for k in nm if isinstance(s.get(k), dict)]
        return {"main": "", "cls": "", "label": "편집자 없는 계산 · " + " · ".join(parts), "raw": "", "more": ["LoRA 최고 · " + " · ".join(f"{nm[k]} {v:.2f}" for k, v in lo)] if lo else []}
    h = rec.get("headline", "")
    return {"main": "", "cls": "", "label": h[:140] + ("…" if len(h) > 140 else ""), "raw": ""} if h else EMPTY("기록 없음")
perf, board = {}, {}
for v, (n, rec) in cands.items():
    rows = [r for r in ALLR if r["_v"] == v]
    ifs = [x for x in ("a", "b", "c", "d") if iface_rows(x, rows)] + (["tool"] if v in SIDE[3] and iface_rows("tool", rows) else [])
    cells = []
    for k, title, fn in COLS:
        best = EMPTY()
        for x in ifs:
            c = fn(x, rows, x)
            if not c.get("empty"):
                c = dict(c, label=f"({x}) " + c.get("label", ""))
                if best.get("empty"):
                    best = c
                else:
                    best.setdefault("more", []).append(f"({x}) {c['main']} · {c.get('raw', '')}")
        cells.append(best)
    perf[v] = {"cells": cells, "ref": ref_cell(rec) if all(c.get("empty") for c in cells) else EMPTY("인터페이스 결과에 있음")}
    board[v] = {k: {"value": c["main"], "label": c.get("label", ""), "detail": " · ".join(x for x in (v, c.get("label", ""), c.get("raw", ""), c.get("ref", "")) if x), "cls": c.get("cls", "")}
                for (k, _, _), c in zip(COLS, cells) if not c.get("empty")}
# ---------------- hosts, GPUs, MLML ----------------
upd = idx.get("updated", "")
age = idx.get("server_age_s", 999)
gpus = ";".join(f"{g['index']}, {g['used']} MiB, {g['total']} MiB, {g['util']} %" for g in idx.get("gpus", []))
pg = idx.get("penguin") or {}
pmem = pg.get("mem") or {}
pat = pg.get("at") or 0
hm = lambda ts: time.strftime("%H:%M", time.gmtime(ts + 9 * 3600)) if ts else "?"
mtxt = read(f"{D}/mlml.txt")
mjobs = [l.split("\t") for l in mtxt.splitlines() if l.strip() and not l.startswith("#")]
mrun = [m for m in mjobs if len(m) > 1 and m[1] == "running"]
mat = int(read(f"{D}/mlml_at").strip() or 0)
log = [l for l in read(f"{D}/notes/research_log.csv").splitlines()[1:] if re.match(r"^\d{4}-\d\d-\d\d \d\d:\d\d,", l)]
last = log[-1].split(",", 2) if log else None
sit = read(f"{D}/notes/결과와 인사이트.md") or read(f"{D}/notes/HOME.md")
out = {"stage_schema": 2, "updated": f"{upd} KST" if upd else "", "page_stamp": idx.get("page_stamp", ""), "page_build": idx.get("page_build", ""),
       "gpus": gpus, "gpus_penguin": (f"{pg.get('util', '–')} %;Mem: {pmem.get('total_g', 0)} {pmem.get('used_g', 0)}" if pmem else ""),
       "penguin_hw": ({"hottest_zone_c": pg.get("temp"), "age_s": max(0, int(time.time()) - pat)} if pg.get("temp") is not None else {}),
       "hosts": {"cs103": {"ok_at": hm(int(time.time()) - age), "unreachable": age > 180},
                 "penguin": {"ok_at": hm(pat), "unreachable": bool(pat) and time.time() - pat > 300}},
       "mlml": {"limit": 2, "total": sum(1 for _ in mrun) if mtxt else None,
                "servers": {"bengio": {"reachable": bool(mtxt) and time.time() - mat < 300, "ok_at": hm(mat), "gpus": len(mrun) if mtxt else None,
                                       "jobs": [{"id": "", "name": m[0], "state": "RUNNING", "gpus": 1, "elapsed": ""} for m in mrun]}}},
       "runs": D_runs, "notes": notes, "baseline": {}, "limits_md": "", "cost_notes": [], "top_comparison": top, "situation_md": sit,
       "critic_md": {}, "monitor_last": ({"time": last[0], "src": f"연구 기록 · {last[1]}"} if last else {}), "model_cost": [], "bench": {},
       "std_results": [], "board_metrics": board, "perf": perf, "perf_cols": [c[1] for c in COLS], "audit": idx.get("audit", [])}
json.dump(out, open(f"{W}/status.json.tmp", "w"), ensure_ascii=False)
os.replace(f"{W}/status.json.tmp", f"{W}/status.json")
ADAPT
  sleep 20
done
