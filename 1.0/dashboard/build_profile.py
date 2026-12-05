#!/usr/bin/env python3
"""Build the Flexible WSP dashboard page, minjunjee.com/dashboard/flexible_wsp (user 2026-12-03).

Look follows minjunjee.com/dashboard/cMeMo: a "한눈에" tab with the version flow (바꾼 것 / 바꾼 이유 / 결과), then one tab
per experiment (보고 싶은 것, 예시, 같은 조건 / 다르게 둔 것, 결과 막대, 표로 보기, 판정), a FLOPs tab and a running-runs tab.

Inputs (nothing typed in by hand):
  1.0/dashboard/profile_data/versions.json          flow across versions (from records)
  1.0/dashboard/profile_data/experiments/*.json     one experiment each (from records and run files)
  1.0/dashboard/profile_data/flops.json             FLOPs back-computed from run records (1.0/tools/flops_backfill.py)
  --snap SNAP.json (profile_snapshot.py), --gpus GPUS.txt (scripts/cs103k.sh gpus)

    python3 1.0/dashboard/build_profile.py --out OUT.html [--snap S.json ...] [--gpus G.txt]
"""
import argparse
import datetime as dt
import html
import json
import re
from pathlib import Path

KST = dt.timezone(dt.timedelta(hours=9))
REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "1.0" / "dashboard" / "profile_data"
CARDS = REPO / "1.0" / "ops" / "m13" / "fc_cards.txt"
JOBS = REPO / "1.0" / "ops" / "m13" / "v9_cs103.jobs"
FLAGS = REPO / "1.0" / "ops" / "m13" / "flags"
SCRUB = [(re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "[주소 생략]"),
         (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[메일 생략]")]
TAGS = {"ours": "(ours)", "paper": "(paper)", "mixed": "(mixed)", "ref": "(참고)", "base": "(기준선)"}


def rname(r):
    """row name without a leading (ours)/(paper)/(mixed)/(ref) tag; the tag is drawn from row['tag']"""
    return re.sub(r"^\s*\((ours|paper|mixed|ref|참고)\)\s*", "", str(r.get("name", "")))


def esc(s):
    s = "" if s is None else str(s)
    for rx, rep in SCRUB:
        s = rx.sub(rep, s)
    return html.escape(s)


def sci(x):
    if x is None:
        return None
    if x == 0:
        return "0"
    e = int(f"{x:e}".split("e")[1])
    m = x / 10 ** e
    return f"{m:.2f}×10<sup>{e}</sup>"


def num(v):
    """first number in a cell value, for bars"""
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"[−-]?\d+(?:\.\d+)?", str(v or "").replace("−", "-"))
    return float(m.group(0).replace("−", "-")) if m else None


def load_json(p, default):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception as e:
        return default if not Path(p).exists() else {"_error": f"{p.name}: {e}"}


# ------------------------------------------------------------------ FLOPs join
def flops_for(row, F):
    """(html, number) for the FLOPs cell of a row, from flops.json via the row's flops_ref"""
    ref = row.get("flops_ref") or {}
    runs = ref.get("runs") or row.get("runs") or []
    arm = ref.get("arm")
    name = (str(arm or "") + " " + str(row.get("name", ""))).lower()
    if not runs:
        return None, None
    merges = F.get("merges", {})
    mruns = [r for r in runs if r in merges]
    if mruns:
        vals, parts = [], []
        for r in mruns:
            for b in merges[r]["bundles"]:
                mp = b["merge_parts"]
                if "prompt" in name or "프롬프트" in name:
                    if b.get("prompt_extra_per_query"):
                        vals.append(("q", b["prompt_extra_per_query"]))
                    continue
                if b.get("edits_total") is None or b.get("edits_missing"):
                    continue
                if any(k in name for k in ("ties", "task arith", " ta", "ta0", "lora_ta", "단순")):
                    m = mp["ties_ta"]
                elif "solo" in name or "단독" in name:
                    vals.append(("e", b["edits_total"] / max(1, b["N"])))
                    continue
                else:
                    m = mp["answers"] + mp["capture"] + mp["gram"] + mp["solve"]
                vals.append(("t", b["edits_total"] + m))
                parts.append((b["edits_total"], m))
        if not vals:
            return None, None
        kind = vals[0][0]
        xs = [v for k, v in vals if k == kind]
        mean = sum(xs) / len(xs)
        if kind == "q":
            return f"{sci(mean)}<div class='sub'>질문 하나마다 더 드는 추론(긴 프롬프트), 만드는 비용 없음</div>", mean
        if kind == "e":
            return f"{sci(mean)}<div class='sub'>편집 하나(합치기 없음)</div>", mean
        e = sum(p[0] for p in parts) / len(parts)
        m = sum(p[1] for p in parts) / len(parts)
        rng = f", 묶음 {len(xs)}개 평균" if len(xs) > 1 else ""
        return f"{sci(mean)}<div class='sub'>편집 {sci(e)} + 합치기 {sci(m)}{rng}</div>", mean
    A = F.get("by_run_arm_split", {})
    runs = expand_runs(runs, A)
    arms = [x.strip() for x in re.split(r"\s*/\s*|\s*,\s*|\s+또는\s+", str(arm))] if arm else []
    arms = [x for x in arms if re.fullmatch(r"[A-Za-z0-9_.]+", x)]
    # a row that stands for one case: only that case's sessions (CounterFact id like P39 in the row name)
    tok = re.search(r"\bP\d+\b", str(row.get("name", "")))
    if tok and str(row.get("n", "")).startswith("세션") and arms:
        S = F.get("by_session", {})
        ss = [v for k, v in S.items() if k.split("/")[0] in runs and v[0] in arms and v[1] == "test"
              and f"counterfact_{tok.group(0)}__" in k]
        if ss:
            mk = sum(v[2] for v in ss) / len(ss)
            ev = sum(v[3] for v in ss) / len(ss)
            return f"{sci(mk)}<div class='sub'>이 사례({tok.group(0)})의 세션 {len(ss)}개 · 평가 별도 {sci(ev)}</div>", mk
    if len(arms) > 1:
        parts, first = [], None
        for a_ in arms:
            hs = [A[f"{r}|{a_}|test"] for r in runs if f"{r}|{a_}|test" in A]
            if hs:
                n_ = sum(h["n"] for h in hs)
                v_ = sum(h["make_total"] for h in hs) / n_
                first = v_ if first is None else first
                parts.append(f"{esc(a_)} {sci(v_)}")
        if parts:
            return "<div class='sub'>팔마다 편집 하나:</div>" + "<br>".join(parts), first
        return None, None
    arm = arms[0] if arms else None
    hits = []
    for r in runs:
        for split in ("test", "dev"):
            if arm and f"{r}|{arm}|{split}" in A:
                hits.append(A[f"{r}|{arm}|{split}"])
                break
            if arm and r.startswith("1.0_"):            # 1.0 arms are "<arm>:<editor>"
                ks = [k for k in A if k.startswith(f"{r}|{arm}:") and k.endswith("|" + split)]
                if len(ks) == 1:
                    hits.append(A[ks[0]])
                    break
            if not arm:
                ks = [k for k in A if k.startswith(r + "|") and k.endswith("|" + split)]
                if len(ks) == 1:
                    hits.append(A[ks[0]])
                    break
    hits = [h for h in hits if h.get("per_edit") is not None]
    alias = ""
    if not hits:
        # train-free re-install / rescoring runs (1.1_CFG_*, 1.1_CFH_*) reuse the edits of the original run: same FLOPs
        for r in runs:
            m = re.match(r"^1\.1_CF[GH]_(V9E_cf\d+)$", r)
            if m and arm and f"1.1_{m.group(1)}|{arm}|test" in A:
                hits.append(A[f"1.1_{m.group(1)}|{arm}|test"])
                alias = "원래 편집 실행(1.1_V9E_cf*)의 값, 재설치는 학습 없음 · "
    if not hits:
        if "프롬프트" in name or "prompt" in name:
            return "0<div class='sub'>만드는 계산 없음. 대신 질문마다 규칙이 붙은 긴 프롬프트를 읽는다</div>", 0.0
        return None, None
    n = sum(h["n"] for h in hits)
    make = sum(h["make_total"] for h in hits) / n
    ev = sum(h["eval_total"] for h in hits) / n
    if make == 0:
        return f"0<div class='sub'>만드는 계산 없음. 평가 세션당 {sci(ev)}</div>", 0.0
    return f"{sci(make)}<div class='sub'>{alias}편집 하나, 세션 {n}개 평균 · 평가 별도 {sci(ev)}</div>", make


def expand_runs(runs, A):
    """'1.1_MAPcf_a~e (cs103)' -> 1.1_MAPcf_a..e; 'X_cf1~cf6' -> X_cf1..X_cf6; '1.0_B_tool_*' -> glob over known runs"""
    known = sorted({k.split("|")[0] for k in A})
    out = []
    for r in runs:
        r = re.sub(r"\s*\(.*?\)", "", str(r)).strip()
        for part in re.split(r"\s+또는\s+|,\s*", r):
            part = part.strip()
            m = re.match(r"^(.*?)([a-z]|cf)(\d*)~(?:[a-z]|cf)?(\w)$", part)
            m1 = re.match(r"^(.*_)([a-z])~([a-z])$", part)
            m2 = re.match(r"^(.*?)(\d+)~(?:\D*)(\d+)$", part)
            if m1:
                out += [m1.group(1) + chr(c) for c in range(ord(m1.group(2)), ord(m1.group(3)) + 1)]
            elif m2:
                out += [f"{m2.group(1)}{i}" for i in range(int(m2.group(2)), int(m2.group(3)) + 1)]
            elif "*" in part:
                rx = re.compile("^" + re.escape(part).replace("\\*", ".*") + "$")
                out += [k for k in known if rx.match(k)]
            elif part:
                out.append(part)
    return out


# ------------------------------------------------------------------ pieces
def cell_html(c):
    if c is None:
        return '<span class="na">아직 없음</span>'
    if not isinstance(c, dict):
        c = {"v": c}
    v = c.get("v")
    if v is None or v == "":
        out = '<span class="na">아직 없음</span>'
    else:
        out = f"<b>{esc(v)}</b>"
    if c.get("ci"):
        out += f"<div class='sub'>{esc(c['ci'])}</div>"
    if c.get("note"):
        out += f"<div class='sub'>{esc(c['note'])}</div>"
    if c.get("src"):
        out += f"<div class='src'>{esc(c['src'])}</div>"
    return out


def status_pill(s):
    s = s or "아직 없음"
    cls = {"끝": "good", "도는 중": "run", "진행 중": "run", "보류": "warn", "접음": "bad", "돌리지 않음": "muted"}.get(s, "")
    return f'<span class="st {cls}">{esc(s)}</span>'


def row_status(row, snap):
    st = row.get("status")
    runs = row.get("runs") or []
    if st in ("도는 중", "진행 중") and runs:
        states = [snap.get(r) for r in runs]
        if states and all(x in ("ok",) for x in states):
            return "끝 (값 옮기는 중)"
    return st


def render_table(t, F, snap):
    cols = t.get("columns") or []
    has_flops = any(c.get("key") == "flops" for c in cols)
    any_ref = any(r.get("flops_ref") for g in t.get("groups") or [] for r in g.get("rows") or [])
    if not has_flops and any_ref:
        cols = [{"key": "flops", "label": "FLOPs", "sub": "편집을 만들 때까지"}] + cols
    h = []
    if t.get("title"):
        h.append(f"<h3>{esc(t['title'])}</h3>")
    if t.get("caption"):
        h.append(f"<p class='cap'>{esc(t['caption'])}</p>")
    h.append('<div class="tw"><table class="big"><thead><tr><th>방법</th><th>GPU</th>')
    for c in cols:
        h.append(f"<th>{esc(c.get('label'))}<div class='sub'>{esc(c.get('sub', ''))}</div></th>")
    h.append("<th>규모</th><th>상태</th></tr></thead><tbody>")
    ncol = len(cols) + 4
    for g in t.get("groups") or []:
        basis = "basis" in (g.get("label") or "")
        h.append(f"<tr class='grp{' basis' if basis else ''}'><td colspan='{ncol}'>{esc(g.get('label'))}</td></tr>")
        for row in g.get("rows") or []:
            tag = TAGS.get(row.get("tag"), "")
            bd = row.get("basis_diff")
            name = (f"<span class='tag {esc(row.get('tag'))}'>{tag}</span> " if tag else "") + f"<b>{esc(rname(row))}</b>"
            if row.get("desc"):
                name += f"<div class='sub'>{esc(row['desc'])}</div>"
            if bd:
                name += f"<div class='bd'>basis 다름: {esc(bd)}</div>"
            if row.get("runs"):
                name += f"<div class='src'>{esc(', '.join(row['runs']))}</div>"
            h.append(f"<tr class='{'brow' if bd else ''}'><td class='name'>{name}</td><td class='nw'>{esc(row.get('gpu') or '?')}</td>")
            cells = row.get("cells") or {}
            for c in cols:
                k = c.get("key")
                if k == "flops":
                    fh, _ = flops_for(row, F)
                    given = cells.get("flops")
                    if fh is None and isinstance(given, dict) and given.get("v") not in (None, ""):
                        fh = cell_html(given)
                    if fh is None and re.search(r"\s[−-]\s", str(row.get("name", ""))) and not (row.get("flops_ref") or {}).get("runs"):
                        fh = "<span class='muted'>—</span><div class='sub'>차이 행</div>"
                    if fh is None:
                        ref = row.get("flops_ref") or {}
                        fh = "<span class='na'>아직 없음</span>" + (f"<div class='src'>{esc(ref.get('note') or '')}</div>" if ref.get("note") else "")
                    h.append(f"<td class='num'>{fh}</td>")
                else:
                    h.append(f"<td class='num'>{cell_html(cells.get(k))}</td>")
            h.append(f"<td class='sub2'>{esc(row.get('n') or '')}</td><td>{status_pill(row_status(row, snap))}</td></tr>")
    h.append("</tbody></table></div>")
    return "".join(h)


def render_chart(ch, tables, F):
    try:
        t = tables[ch.get("table", 0)]
    except Exception:
        return ""
    key = ch.get("column")
    rows = [r for g in t.get("groups") or [] for r in (g.get("rows") or [])
            if not r.get("basis_diff")]
    vals = []
    for r in rows:
        c = (r.get("cells") or {}).get(key)
        v = num(c.get("v") if isinstance(c, dict) else c)
        if v is not None:
            vals.append((r, v, c))
    if not vals:
        return ""
    lo = min(0.0, min(v for _, v, _ in vals))
    hi = max(v for _, v, _ in vals) or 1.0
    span = (hi - lo) or 1.0
    out = [f"<h3>{esc(ch.get('title'))}</h3>",
           f"<p class='cap'>{'높을수록' if ch.get('higher_better', True) else '낮을수록'} 좋다. 이름 아래 작은 글씨는 FLOPs와 GPU다. basis가 다른 행은 그림에서 뺐다(표에는 있다).</p>",
           "<div class='bars'>"]
    for r, v, c in vals:
        fh, _ = flops_for(r, F)
        fl = re.sub(r"<div class='sub'>.*", "", fh or "FLOPs 아직 없음")
        w = (v - lo) / span * 100
        cls = {"ours": "s1", "paper": "s2", "mixed": "s3"}.get(r.get("tag"), "s0")
        out.append(f"<div class='bar-row'><div class='bl'><span class='tag {esc(r.get('tag'))}'>{TAGS.get(r.get('tag'), '')}</span> {esc(rname(r))}"
                   f"<div class='sub'>FLOPs {fl} · {esc(r.get('gpu') or '?')}</div></div>"
                   f"<div class='bt'><i class='{cls}' style='width:{max(w, 0.5):.1f}%'></i><span>{esc(c.get('v') if isinstance(c, dict) else c)}</span></div></div>")
    out.append("</div>")
    return "".join(out)


def render_experiment(e, F, snap):
    if "_error" in e:
        return f"<p class='bad'>읽지 못함: {esc(e['_error'])}</p>"
    h = [f"<h2>{esc(e.get('title'))}</h2>"]
    if e.get("question"):
        h.append(f"<p><b>보고 싶은 것.</b> {esc(e['question'])}</p>")
    if e.get("example"):
        h.append(f"<div class='ex'><b>예시.</b> {esc(e['example'])}</div>")
    if e.get("same") or e.get("varied"):
        h.append("<div class='cond'>")
        if e.get("same"):
            h.append("<div><b>같게 둔 것</b><ul>" + "".join(f"<li>{esc(x)}</li>" for x in e["same"]) + "</ul></div>")
        if e.get("varied"):
            h.append("<div><b>다르게 둔 것</b><ul>" + "".join(f"<li>{esc(x)}</li>" for x in e["varied"]) + "</ul></div>")
        h.append("</div>")
    if e.get("metric_notes"):
        h.append(f"<p class='cap'><b>지표.</b> {esc(e['metric_notes'])}</p>")
    if e.get("basis_warnings"):
        h.append("<div class='warnbox'><b>basis가 섞인 곳</b><ul>" + "".join(f"<li>{esc(x)}</li>" for x in e["basis_warnings"]) + "</ul></div>")
    tables = e.get("tables") or []
    for ch in e.get("charts") or []:
        h.append(render_chart(ch, tables, F))
    if tables:
        h.append("<h2>표로 보기</h2>")
    for t in tables:
        h.append(render_table(t, F, snap))
    v = e.get("verdict")
    if v:
        h.append("<h2>판정 (결과를 보기 전에 정한 기준)</h2><div class='card'>")
        if v.get("registered"):
            h.append(f"<p><b>등록.</b> {esc(v['registered'])}</p>")
        if v.get("rule"):
            h.append(f"<p><b>규칙.</b> {esc(v['rule'])}</p>")
        h.append(f"<p><b>결과.</b> {status_pill(v.get('result'))} {esc(v.get('detail') or '')}</p>")
        if v.get("src"):
            h.append(f"<p class='src'>{esc(v['src'])}</p>")
        h.append("</div>")
    if e.get("pending"):
        h.append("<h3>채울 칸 (실행이 끝나면 채운다)</h3><ul class='small'>" + "".join(
            f"<li><code>{esc(p.get('run'))}</code> → {esc(p.get('fills'))} <span class='muted'>({esc(snap.get(p.get('run'), '상태 모름'))})</span></li>"
            for p in e["pending"]) + "</ul>")
    if e.get("src"):
        h.append("<p class='src'>출처: " + esc(" · ".join(e["src"] if isinstance(e["src"], list) else [e["src"]])) + "</p>")
    return "".join(h)


# ------------------------------------------------------------------ 지금 상태 (맨 위 칸)
STATUS_BUCKETS = [
    ("1.1_GSCALE_", "GSCALE 쌓기", "붕괴 곡선 7→20→50, 팔 여덟"),
    ("1.1_SC_", "GSCALE 학습", "쌓기에 필요한 싼 게이트·LoRA 세션"),
    ("1.1_XINTERF_", "XINTERF 교차 간섭", "규칙끼리 서로 켜지는 정도"),
    ("1.1_OOD_", "OOD 분포 밖", "편집이 분포 밖 글을 바꾸는 정도"),
    ("1.1_POSMASK_", "POSMASK 자리 가림", "규칙이 쓰는 자리 인과 실험"),
]


def _iso(s):
    try:
        return dt.datetime.fromisoformat(s)
    except Exception:
        return None


def _dur(sec):
    sec = int(max(0, sec))
    h, m = sec // 3600, (sec % 3600) // 60
    return (f"{h}시간 {m}분" if h else f"{m}분")


def read_jobs_flags():
    """작업 목록 파일과 열린 문을 읽는다(penguin repo, 런처가 보는 그대로). (lines, open_gates)"""
    lines = []
    open_gates = set()
    try:
        for g in FLAGS.iterdir():
            if g.is_file():
                open_gates.add(g.name)
    except Exception:
        pass
    if JOBS.exists():
        for ln in JOBS.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = [x.strip() for x in ln.split("|")]
            if len(parts) < 2:
                continue
            name, gate = parts[0], parts[1]
            if "@resume" in name:
                name = name.split("@")[0]
            lines.append((name, gate))
    return lines, open_gates


def render_status(rows, gpus, cards, now):
    jobs, open_gates = read_jobs_flags()
    placed = {r["run_id"] for r in rows} | set(cards.keys())   # status.json이 있거나 fc_cards에 놓인 적이 있으면 '시작됨'
    running = [r for r in rows if r.get("state") == "running"]
    finished = [r for r in rows if r.get("state") in ("ok", "failed", "killed") and not r.get("smoke")]

    def bucket(name):
        for pre, lbl, _ in STATUS_BUCKETS:
            if name.startswith(pre):
                return pre
        return None   # 이름난 다섯 묶음만 대기·추정에 센다

    # 끝난 실행의 줄당 벽시계 중앙값(묶음별)
    import statistics
    wall = {}
    for r in finished:
        a, b = _iso(r.get("started_at")), _iso(r.get("updated_at"))
        bk = bucket(r["run_id"])
        if bk and a and b and b > a:
            wall.setdefault(bk, []).append((b - a).total_seconds())
    med = {k: statistics.median(v) for k, v in wall.items() if v}

    # 대기(문 열림, 아직 시작 안 함)
    waiting = {}
    for name, gate in jobs:
        if name in placed:
            continue
        if gate != "-" and gate not in open_gates:
            continue
        bk = bucket(name)
        if bk:
            waiting.setdefault(bk, []).append(name)

    h = ["<div class='card' style='margin:4px 0 18px'>",
         f"<h2 style='margin-top:6px'>지금 상태 <span class='sub'>{esc(now.strftime('%m-%d %H:%M KST'))} 기준 · 숫자는 기록·실행 파일에서</span></h2>"]

    # (a) 도는 실행
    cs = sorted([r for r in running if r.get("host") == "cs103"], key=lambda r: cards.get(r["run_id"], "9"))
    pg = [r for r in running if r.get("host") == "penguin"]
    h.append(f"<h3>도는 중 ({len(running)})</h3>")
    if running:
        h.append("<div class='tw'><table class='big'><thead><tr><th>실행</th><th>GPU</th><th>시작 (KST)</th><th>지금까지</th><th>진행</th></tr></thead><tbody>")
        for r in cs + pg:
            st = _iso(r.get("started_at"))
            gpu = ("GPU " + cards.get(r["run_id"], "?")) if r.get("host") == "cs103" else ("penguin GB10" if r.get("host") == "penguin" else "?")
            el = _dur((now - st.astimezone(KST)).total_seconds()) if st else "?"
            k, n = r.get("k"), r.get("n")
            prog = f"{k}/{n}" if isinstance(k, int) and isinstance(n, int) else "—"
            h.append(f"<tr><td class='mono'>{esc(r['run_id'])}</td><td class='nw'>{esc(gpu)}</td>"
                     f"<td class='nw'>{st.astimezone(KST).strftime('%m-%d %H:%M') if st else '?'}</td><td class='nw'>{esc(el)}</td><td class='num'>{prog}</td></tr>")
        h.append("</tbody></table></div>")
    else:
        h.append("<p class='muted'>이 프로젝트가 cs103·penguin에서 도는 실행이 지금 없다.</p>")

    # (b) 카드별 메모리 (cs103 GPU 1~6)
    if gpus:
        h.append("<h3>cs103 카드 (GPU 1~6)</h3><div class='tw'><table class='big'><thead><tr><th>카드</th><th>메모리</th><th>사용률</th><th>이 프로젝트의 실행</th></tr></thead><tbody>")
        for i, u, tot, ut in gpus:
            if i < 1 or i > 6:
                continue
            mine = ", ".join(r["run_id"] for r in cs if cards.get(r["run_id"]) == str(i)) or "—"
            empty = u / 1024 < 2
            lbl = "<b style='color:var(--good)'>빈 카드</b>" if empty else f"{u / 1024:.0f} / {tot / 1024:.0f} GiB"
            h.append(f"<tr><td class='nw'>GPU {i}</td><td class='nw'>{lbl}</td><td>{ut}%</td><td class='mono small'>{esc(mine)}</td></tr>")
        h.append("</tbody></table></div><p class='cap'>GPU 7번은 다른 연구가 쓰는 동안 이 프로젝트가 올리지 않는다(조회도 하지 않음).</p>")

    # (c)(d) 대기와 대략 남은 시간
    h.append("<h3>대기 중 (문 열렸고 아직 시작 안 함)</h3>")
    total_wait = sum(len(v) for v in waiting.values())
    if total_wait:
        h.append("<div class='tw'><table class='big'><thead><tr><th>묶음</th><th>대기 줄</th><th>줄당 벽시계 (중앙값)</th><th>대략 남은 시간</th></tr></thead><tbody>")
        for pre, lbl, desc in STATUS_BUCKETS:
            ws = waiting.get(pre)
            if not ws:
                continue
            m = med.get(pre)
            if m:
                per = _dur(m)
                rem = f"대략 {_dur(m * len(ws))} <span class='sub'>(한 카드 기준; 여러 카드면 그만큼 나눔)</span>"
            else:
                per = "<span class='na'>추정 어려움</span>"
                rem = "<span class='na'>추정 어려움 (끝난 같은 종류 실행 없음)</span>"
            h.append(f"<tr><td><b>{esc(lbl)}</b><div class='sub'>{esc(desc)}</div></td><td class='num'>{len(ws)}</td><td class='nw'>{per}</td><td>{rem}</td></tr>")
        h.append("</tbody></table></div><p class='cap'>'대략 남은 시간'은 대기 줄 수 × 끝난 같은 종류 실행의 줄당 벽시계 중앙값(status.json started_at·finished_at)이다. 여러 카드에서 동시에 돌면 그만큼 짧아진다.</p>")
    else:
        h.append("<p class='muted'>문이 열린 채 시작을 기다리는 줄이 없다.</p>")
    h.append("</div>")
    return "".join(h)


def render_overview(V, exps, snap_rows):
    intro = V.get("intro") or {}
    h = ["<h2>이 연구가 하는 일</h2>"]
    for k in ("what", "goal"):
        if intro.get(k):
            h.append(f"<p>{esc(intro[k])}</p>")
    if intro.get("example"):
        h.append(f"<div class='ex'><b>예시.</b> {esc(intro['example'])}</div>")
    h.append("<h2>버전</h2><p class='cap'>시간 순서. 판마다 바꾼 것, 바꾼 이유, 결과. 실험 이름을 누르면 그 탭으로 간다.</p>")
    h.append('<div class="tw"><table class="big"><thead><tr><th>버전</th><th>기간</th><th>바꾼 것</th><th>바꾼 이유</th><th>결과</th><th>상태</th><th>실험</th></tr></thead><tbody>')
    ids = {e.get("id") for e in exps}
    for v in V.get("versions") or []:
        lv = v.get("level")
        links = " ".join(f"<a href='#x-{esc(x)}' class='xl' data-x='{esc(x)}'>{esc(x)}</a>" if x in ids else f"<span class='muted small'>{esc(x)}</span>"
                         for x in (v.get("experiments") or []))
        h.append(f"<tr class='lv-{esc(lv)}'><td class='name'><b>{esc(v.get('id'))}</b><div class='sub'>{esc(v.get('title'))}</div></td>"
                 f"<td class='sub2'>{esc(v.get('period'))}</td><td>{esc(v.get('changed'))}</td><td>{esc(v.get('why'))}</td>"
                 f"<td>{esc(v.get('result'))}</td><td>{status_pill(v.get('status'))}</td><td>{links}</td></tr>")
    h.append("</tbody></table></div>")
    if V.get("legend"):
        h.append(f"<p class='cap'>{esc(V['legend'])}</p>")
    run = [r for r in snap_rows if r.get("state") == "running"]
    h.append(f"<p class='cap'>지금 도는 실행 {len(run)}개. '도는 실행' 탭에 있다.</p>")
    return "".join(h)


def render_flops(F):
    h = ["<h2>FLOPs를 센 방법</h2>"]
    d = F.get("definition") or ""
    h.append("<ul>" + "".join(f"<li>{esc(x.strip(' *'))}</li>" for x in re.split(r"\n\s*\*", "\n" + d) if x.strip()) + "</ul>")
    if F.get("gaps"):
        h.append("<h3>빠진 것</h3><ul>" + "".join(f"<li>{esc(x)}</li>" for x in F["gaps"]) + "</ul>")
    A = F.get("by_run_arm_split", {})
    agg = {}
    for k, v in A.items():
        run, arm, split = k.split("|")
        if split != "test" or not v.get("n"):
            continue
        a = agg.setdefault((arm, v["gpu"]), {"n": 0, "make": 0, "ev": 0, "runs": []})
        a["n"] += v["n"]
        a["make"] += v["make_total"]
        a["ev"] += v["eval_total"]
        a["runs"].append(run)
    h.append("<h3>방법(팔)별 편집 하나의 FLOPs, 시험 세션 평균</h3><p class='cap'>과제와 사례가 팔마다 달라 이 표의 값끼리 바로 견주지 않는다. 견주는 값은 실험 탭의 표에 있다.</p>")
    h.append('<div class="tw"><table class="big"><thead><tr><th>팔</th><th>GPU</th><th>편집 하나 FLOPs</th><th>평가 FLOPs/세션</th><th>세션 수</th><th>실행</th></tr></thead><tbody>')
    for (arm, gpu), a in sorted(agg.items(), key=lambda x: x[1]["make"] / x[1]["n"]):
        h.append(f"<tr><td class='mono'>{esc(arm)}</td><td>{esc(gpu)}</td><td class='num'>{sci(a['make'] / a['n'])}</td>"
                 f"<td class='num'>{sci(a['ev'] / a['n'])}</td><td class='num'>{a['n']}</td><td class='src'>{esc(', '.join(sorted(set(a['runs'])))[:300])}</td></tr>")
    h.append("</tbody></table></div>")
    M = F.get("merges", {})
    if M:
        h.append("<h3>합치기 실행</h3>")
        h.append('<div class="tw"><table class="big"><thead><tr><th>실행</th><th>규칙 수</th><th>층</th><th>구성 편집</th><th>RegMean 단계(답 생성 + 입력 모으기 + Gram + 풀이)</th><th>TIES/TA</th><th>합계(RegMean)</th><th>프롬프트: 질문당 추가</th></tr></thead><tbody>')
        for r, m in sorted(M.items()):
            for b in m["bundles"]:
                mp = b["merge_parts"]
                reg = mp["answers"] + mp["capture"] + mp["gram"] + mp["solve"]
                h.append(f"<tr><td class='mono'>{esc(r)}</td><td class='num'>{b['N']}</td><td>{esc(b['layers'])}</td>"
                         f"<td class='num'>{sci(b['edits_total']) if b.get('edits_total') is not None else '?'}</td>"
                         f"<td class='num'>{sci(reg)}<div class='sub'>입력 모으기 {sci(mp['capture'])}, 시퀀스 토큰 {b['seq_tokens']:,}</div></td>"
                         f"<td class='num'>{sci(mp['ties_ta'])}</td><td class='num'>{sci(b['total_with_edits']) if b.get('total_with_edits') else '?'}</td>"
                         f"<td class='num'>{sci(b['prompt_extra_per_query']) if b.get('prompt_extra_per_query') else '—'}</td></tr>")
        h.append("</tbody></table></div>")
    return "".join(h)


def card_map():
    m = {}
    if CARDS.exists():
        for ln in CARDS.read_text().splitlines():
            f = ln.split()
            if len(f) >= 2:
                m[f[0]] = f[1]
    return m


def render_runs(rows, gpus, cards):
    def t(s):
        try:
            return dt.datetime.fromisoformat(s).astimezone(KST).strftime("%m-%d %H:%M")
        except Exception:
            return "?"

    def table(rs):
        if not rs:
            return "<p class='muted'>없음</p>"
        o = ['<div class="tw"><table class="big"><thead><tr><th>실행</th><th>서버</th><th>GPU</th><th>상태</th><th>진행</th><th>지금 하는 일</th><th>시작</th><th>갱신</th></tr></thead><tbody>']
        for r in rs:
            k, n = r.get("k"), r.get("n")
            prog = f"{k}/{n}" if isinstance(k, int) and isinstance(n, int) else "—"
            gpu = ("GPU " + cards.get(r["run_id"], "?")) if r.get("host") == "cs103" else ("GB10" if r.get("host") == "penguin" else "?")
            o.append(f"<tr><td class='mono'>{esc(r['run_id'])}</td><td>{esc(r.get('host'))}</td><td class='nw'>{esc(gpu)}</td>"
                     f"<td>{status_pill({'running': '도는 중', 'ok': '끝', 'failed': '실패', 'killed': '멈춤'}.get(r.get('state'), r.get('state')))}</td>"
                     f"<td class='num'>{prog}</td><td class='mono small'>{esc(str(r.get('stage') or '')[:90])}</td><td>{t(r.get('started_at'))}</td><td>{t(r.get('updated_at'))}</td></tr>")
        o.append("</tbody></table></div>")
        return "".join(o)
    running = sorted([r for r in rows if r.get("state") == "running"], key=lambda r: (r.get("host", ""), r["run_id"]))
    recent = sorted([r for r in rows if r.get("state") in ("ok", "failed", "killed") and not r.get("smoke")
                     and r.get("age_s", 1e9) < 6 * 3600], key=lambda r: r.get("updated_at") or "", reverse=True)
    h = ["<h2>cs103 GPU 1~7번</h2>"]
    if gpus:
        h.append('<div class="tw"><table class="big"><thead><tr><th>카드</th><th>메모리</th><th>사용률</th><th>이 프로젝트의 실행</th></tr></thead><tbody>')
        for i, u, tot, ut in gpus:
            mine = ", ".join(r["run_id"] for r in running if r.get("host") == "cs103" and cards.get(r["run_id"]) == str(i)) or "—"
            h.append(f"<tr><td class='nw'>GPU {i}</td><td class='nw'>{u / 1024:.0f} / {tot / 1024:.0f} GiB</td><td>{ut}%</td><td class='mono small'>{esc(mine)}</td></tr>")
        h.append("</tbody></table></div><p class='cap'>GPU 6·7번은 다른 연구가 쓰는 동안 이 프로젝트가 올리지 않는다.</p>")
    h.append(f"<h2>도는 중 ({len(running)})</h2>" + table(running))
    h.append("<h2>최근 6시간에 끝난 본 실행</h2>" + table(recent))
    return "".join(h)


def parse_gpus(p):
    g = []
    if p and Path(p).exists():
        for ln in Path(p).read_text().splitlines():
            m = re.match(r"^\s*(\d+),\s*(\d+) MiB,\s*(\d+) MiB,\s*(\d+) %", ln)
            if m:
                g.append(tuple(int(x) for x in m.groups()))
    return g


def build(args):
    now = dt.datetime.now(KST)
    rows = []
    for p in args.snap or []:
        try:
            rows += json.loads(Path(p).read_text() or "[]")
        except Exception:
            pass
    snap = {r["run_id"]: r.get("state") for r in rows}
    V = load_json(DATA / "versions.json", {})
    F = load_json(DATA / "flops.json", {})
    exps = [load_json(p, {}) for p in sorted((DATA / "experiments").glob("*.json"))]
    vorder = {v.get("id"): i for i, v in enumerate(V.get("versions") or [])}
    exps.sort(key=lambda e: (vorder.get(e.get("version"), 999), e.get("order", 500), e.get("id", "")))
    GROUPS = [("g-mech", "메커니즘 해부", ("mech_",)), ("g-old", "0.x · 1.0", ("v0x", "v10")), ("g-fact", "사실 편집", ("fact_",)), ("g-merge", "합치기", ("merge_",)),
              ("g-range", "행동 범위 · 일반 능력", ("range_", "geneval_")), ("g-cost", "비용 축", ("cost_",))]
    status_html = render_status(rows, parse_gpus(args.gpus), card_map(), now)
    tabs = [("overview", "한눈에", status_html + render_overview(V, exps, rows), None)]
    for e in exps:
        if e.get("id"):
            grp = next((g for g, _, pre in GROUPS if any(e["id"] == x or e["id"].startswith(x) for x in pre)), "g-etc")
            tabs.append((f"x-{e['id']}", e.get("tab") or e.get("title") or e["id"], render_experiment(e, F, snap), grp))
    tabs.append(("flops", "FLOPs 셈", render_flops(F), None))
    tabs.append(("runs", "도는 실행", render_runs(rows, parse_gpus(args.gpus), card_map()), None))
    top = [("overview", "한눈에")] + [(g, lbl) for g, lbl, _ in GROUPS if any(t[3] == g for t in tabs)]
    if any(t[3] == "g-etc" for t in tabs):
        top.append(("g-etc", "그 밖"))
    top += [("flops", "FLOPs 셈"), ("runs", "도는 실행")]
    nav = "".join(f'<button class="top" data-g="{esc(g)}">{esc(lbl)}</button>' for g, lbl in top)
    nav += "</nav><nav class='tabs2'>" + "".join(
        f'<button data-t="{esc(k)}" data-g="{esc(g)}">{esc(lbl)}</button>' for k, lbl, _, g in tabs if g)
    tabs = [(k, lbl, body) for k, lbl, body, _ in tabs]
    panes = "".join(f'<section id="t-{esc(k)}" class="pane">{body}</section>' for k, _, body in tabs)
    page = (TEMPLATE.replace("%NAV%", nav).replace("%PANES%", panes)
            .replace("%NOW%", now.strftime("%Y-%m-%d %H:%M KST")))
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"wrote {args.out}: {len(page.encode()) // 1024} KiB, {len(exps)} experiments, {len(V.get('versions') or [])} versions")


TEMPLATE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex,nofollow">
<title>Flexible WSP 대시보드</title><style>
:root { --bg:#f5f6f8; --panel:#fff; --ink:#0f1115; --ink2:#454b55; --muted:#868c96; --line:#e6e8ec; --soft:#f2f3f6;
  --accent:#3b5bdb; --accent-bg:#edf1fd; --good:#12a26f; --good-bg:#e6f6ef; --bad:#d9483b; --bad-bg:#fcebe9; --warn:#c98208; --warn-bg:#fcf3e1;
  --s1:#3b5bdb; --s2:#e8590c; --s3:#0b9aa8; --s0:#868c96; color-scheme: light; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#0f1115; --panel:#171a20; --ink:#eef0f3; --ink2:#c3c8d0; --muted:#8b919b; --line:#2a2f37; --soft:#1f232a;
  --accent:#7c97ff; --accent-bg:#1e2742; --good:#3fcf95; --good-bg:#153126; --bad:#ff7a6e; --bad-bg:#3a1d1a; --warn:#f0b44c; --warn-bg:#3a2d14;
  --s1:#6a85f0; --s2:#e06a1c; --s3:#1aa3b8; --s0:#6b7280; color-scheme: dark; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.65 "Noto Sans KR", -apple-system, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif; word-break:keep-all; overflow-wrap:anywhere; }
.wrap { max-width:1280px; margin:0 auto; padding:28px 16px 64px; }
header h1 { font-size:24px; margin:0; letter-spacing:-.02em; } header p { margin:4px 0 14px; color:var(--muted); font-size:13px; }
.tabs { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:14px; position:sticky; top:0; background:var(--bg); padding-block:8px; z-index:5; }
.tabs button { font:inherit; font-size:13.5px; font-weight:700; color:var(--ink2); background:var(--panel); border:1px solid var(--line); border-radius:999px; padding:5px 13px; cursor:pointer; }
.tabs button.on { background:var(--accent); border-color:var(--accent); color:#fff; }
.tabs2 { display:flex; flex-wrap:wrap; gap:5px; margin:-8px 0 16px; } .tabs2 button { display:none; font:inherit; font-size:12.5px; color:var(--ink2); background:var(--soft); border:1px solid var(--line); border-radius:8px; padding:3px 10px; cursor:pointer; text-align:left; }
.tabs2 button.vis { display:inline-block; } .tabs2 button.on { background:var(--accent-bg); color:var(--accent); border-color:var(--accent); font-weight:700; }
th { min-width:5.5em; }
.tools { font-size:12.5px; color:var(--muted); margin:-8px 0 12px; } .tools label { cursor:pointer; }
.pane { display:none; } .pane.on { display:block; }
h2 { font-size:18px; margin:28px 0 10px; } h3 { font-size:15.5px; margin:22px 0 8px; }
.muted { color:var(--muted); } .small { font-size:12.5px; } .mono { font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12.5px; word-break:break-all; }
code { font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:.88em; background:var(--soft); padding:1px 5px; border-radius:4px; }
.cap { color:var(--ink2); font-size:13px; } .sub { color:var(--muted); font-size:11.5px; font-weight:400; line-height:1.45; } .sub2 { color:var(--ink2); font-size:12px; }
.src { display:none; color:var(--muted); font-size:11px; font-family:ui-monospace, Menlo, monospace; word-break:break-all; } body.show-src .src { display:block; }
.na { color:var(--muted); font-style:italic; font-size:12.5px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:6px 18px; }
.ex { background:var(--accent-bg); border-radius:10px; padding:10px 14px; font-size:14px; margin:10px 0; }
.cond { display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:10px; } .cond > div { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:8px 14px; font-size:13.5px; } .cond ul { margin:4px 0; padding-left:18px; }
.warnbox { background:var(--warn-bg); border-left:4px solid var(--warn); border-radius:8px; padding:8px 14px; margin:12px 0; font-size:13.5px; } .warnbox ul { margin:4px 0; padding-left:18px; }
.tw { overflow-x:auto; margin:8px 0; } table { border-collapse:collapse; width:100%; background:var(--panel); font-size:13px; }
th, td { border-bottom:1px solid var(--line); padding:6px 9px; text-align:left; vertical-align:top; } th { background:var(--soft); color:var(--ink2); font-size:12.5px; }
table.big td.name { min-width:200px; } td.num { white-space:nowrap; } td.nw, .nw { white-space:nowrap; }
tr.grp td { background:var(--soft); font-weight:700; font-size:12.5px; color:var(--ink2); } tr.grp.basis td { background:var(--warn-bg); color:var(--warn); }
tr.brow td:first-child { border-left:3px solid var(--warn); } .bd { color:var(--warn); font-size:11.5px; font-weight:600; }
.tag { font-size:11px; font-weight:700; border-radius:999px; padding:0 6px; background:var(--soft); color:var(--ink2); } .tag.ours { background:var(--accent-bg); color:var(--accent); } .tag.paper { background:var(--warn-bg); color:var(--s2); } .tag.mixed { background:var(--good-bg); color:var(--s3); }
.st { font-size:11.5px; font-weight:700; padding:1px 8px; border-radius:999px; background:var(--soft); white-space:nowrap; }
.st.run { background:var(--accent-bg); color:var(--accent); } .st.good { background:var(--good-bg); color:var(--good); } .st.bad { background:var(--bad-bg); color:var(--bad); } .st.warn { background:var(--warn-bg); color:var(--warn); }
.bars { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:10px 14px; }
.bar-row { display:grid; grid-template-columns:minmax(150px, 300px) 1fr; gap:10px; align-items:center; padding:5px 0; border-bottom:1px solid var(--line); } .bar-row:last-child { border-bottom:0; }
.bl { font-size:13px; font-weight:600; } .bt { position:relative; height:22px; background:var(--soft); border-radius:4px; }
.bt i { display:block; height:100%; border-radius:4px; } .bt i.s1 { background:var(--s1); } .bt i.s2 { background:var(--s2); } .bt i.s3 { background:var(--s3); } .bt i.s0 { background:var(--s0); }
.bt span { position:absolute; left:8px; top:1px; font-size:12.5px; font-weight:700; color:var(--ink); text-shadow:0 0 3px var(--panel); }
a.xl { color:var(--accent); font-size:12.5px; margin-right:6px; text-decoration:none; } a.xl:hover { text-decoration:underline; }
tr.lv-project td { background:var(--accent-bg); }
footer { margin-top:40px; color:var(--muted); font-size:12.5px; }
@media (max-width:600px) { .bar-row { grid-template-columns:1fr; } }
</style></head><body><div class="wrap">
<header><h1>Flexible WSP</h1>
<p>가중치를 직접 고쳐 언어 모델에 규칙을 넣는 연구 · %NOW% 갱신 · 숫자는 모두 기록(records/)과 실행 파일에서 옮겼다</p></header>
<nav class="tabs">%NAV%</nav>
<div class="tools"><label><input type="checkbox" id="srcbox"> 칸마다 출처 보기</label></div>
%PANES%
<footer>비용은 FLOPs다(FLOPs 탭에 센 방법). basis가 다른 값은 노란 줄로 따로 두었다.</footer>
</div><script>
const tops=[...document.querySelectorAll('.tabs button.top')], subs=[...document.querySelectorAll('.tabs2 button')];
function show(k){
 if(!document.getElementById('t-'+k)){k='overview';}
 const sb=subs.find(b=>b.dataset.t===k); const g=sb?sb.dataset.g:k;
 tops.forEach(b=>b.classList.toggle('on',b.dataset.g===g));
 subs.forEach(b=>{b.classList.toggle('vis',b.dataset.g===g);b.classList.toggle('on',b.dataset.t===k);});
 document.querySelectorAll('.pane').forEach(p=>p.classList.toggle('on',p.id==='t-'+k));}
function go(k){show(k);history.replaceState(null,'','#'+k);window.scrollTo(0,0);}
tops.forEach(b=>b.onclick=()=>{const g=b.dataset.g;const f=subs.find(x=>x.dataset.g===g);go(f?f.dataset.t:g);});
subs.forEach(b=>b.onclick=()=>go(b.dataset.t));
document.querySelectorAll('a.xl').forEach(a=>a.onclick=(e)=>{e.preventDefault();go('x-'+a.dataset.x);});
show((location.hash||'#overview').slice(1));
const sb=document.getElementById('srcbox');sb.onchange=()=>document.body.classList.toggle('show-src',sb.checked);
</script></body></html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap", action="append")
    ap.add_argument("--gpus")
    build(ap.parse_args())
