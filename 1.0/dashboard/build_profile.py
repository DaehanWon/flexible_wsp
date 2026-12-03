#!/usr/bin/env python3
"""Build the public Flexible WSP dashboard page, minjunjee.com/dashboard/flexible_wsp (user 2026-12-03).

Every number on the page comes from the records (records/*.md, the plan file) or from run status.json
snapshots taken by publish_profile.sh. Nothing is typed in by hand. One self-contained HTML file, no login.

    python3 1.0/dashboard/build_profile.py --out OUT.html [--snap SNAP.json ...] [--gpus GPUS.txt]

SNAP.json: output of profile_snapshot.py (one list of run status rows per host).
GPUS.txt:  output of `scripts/cs103k.sh gpus` (GPU1-7 lines "idx, used MiB, total MiB, util %").
"""
import argparse
import datetime as dt
import html
import json
import re
import subprocess
from pathlib import Path

import markdown

KST = dt.timezone(dt.timedelta(hours=9))
REPO = Path(__file__).resolve().parents[2]
REC = REPO / "records"
PLAN = REC / "results" / "2026-12-01_2222_1.1_방법론_사전_계획.md"
EXPLIST = REC / "results" / "2026-12-03_1.1_실험_목록.md"
CARDS = REPO / "1.0" / "ops" / "m13" / "fc_cards.txt"
DEADLINE = dt.datetime(2026, 12, 5, 23, 59, tzinfo=KST)

# public page: drop addresses and mail addresses that may sit in a record
SCRUB = [(re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "[주소 생략]"),
         (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[메일 생략]")]


def scrub(s):
    for rx, rep in SCRUB:
        s = rx.sub(rep, s)
    return s


def md(text):
    # records indent nested lists by 2 spaces; python-markdown wants 4
    # and a list or table right under a text line needs a blank line before it
    lines, prev_kind = [], "blank"
    for ln in text.splitlines():
        m = re.match(r"^( +)([-*+]|\d+\.) ", ln)
        if m:
            ln = " " * (2 * len(m.group(1))) + ln[len(m.group(1)):]
        top_list = re.match(r"^([-*+]|\d+\.) ", ln)
        kind = ("blank" if not ln.strip() else "list" if (m or top_list) else "table" if ln.startswith("|")
                else "fence" if ln.startswith("```") else "text")
        if kind in ("list", "table") and prev_kind == "text" and not m:
            lines.append("")
        lines.append(ln)
        prev_kind = kind
    out = markdown.markdown(scrub("\n".join(lines)), extensions=["tables", "fenced_code", "sane_lists"])
    return out.replace("<table>", '<div class="tw"><table>').replace("</table>", "</table></div>")


def git_time(path):
    try:
        s = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%cI", "--", str(path)],
                           capture_output=True, text=True, timeout=30).stdout.strip()
        return dt.datetime.fromisoformat(s).astimezone(KST) if s else None
    except Exception:
        return None


def kst(t):
    return t.strftime("%m-%d %H:%M") if t else "?"


def sections(path, level="## "):
    """Split a markdown file into (heading, body) on lines that start with `level`."""
    out, head, body = [], None, []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith(level):
            if head is not None:
                out.append((head, "\n".join(body)))
            head, body = ln[len(level):].strip(), []
        elif head is not None:
            body.append(ln)
    if head is not None:
        out.append((head, "\n".join(body)))
    return out


def kind_of(head):
    if "점검" in head and not re.search(r"결과|판정", head):
        return "check"
    if "사전 등록" in head:
        return "prereg"
    if re.search(r"결과|판정|분석", head):
        return "result"
    return "other"


def details(head, body, open_=False, tag=""):
    t = f'<span class="tag">{html.escape(tag)}</span>' if tag else ""
    return (f'<details class="item"{" open" if open_ else ""}><summary>{t}{html.escape(scrub(head))}</summary>'
            f'<div class="md">{md(body)}</div></details>')


def load_snaps(paths):
    rows = []
    for p in paths or []:
        try:
            rows += json.loads(Path(p).read_text() or "[]")
        except Exception:
            pass
    return rows


def card_map():
    m = {}
    if CARDS.exists():
        for ln in CARDS.read_text().splitlines():
            f = ln.split()
            if len(f) >= 2:
                m[f[0]] = f[1]
    return m


def parse_gpus(p):
    g = []
    if p and Path(p).exists():
        for ln in Path(p).read_text().splitlines():
            m = re.match(r"^\s*(\d+),\s*(\d+) MiB,\s*(\d+) MiB,\s*(\d+) %", ln)
            if m:
                g.append(tuple(int(x) for x in m.groups()))
    return g


def run_table(rows, cards):
    if not rows:
        return '<p class="muted">없음</p>'
    h = ['<div class="tw"><table><thead><tr><th>실행</th><th>서버</th><th>GPU</th><th>상태</th>'
         '<th>진행</th><th>지금 하는 일</th><th>시작</th><th>마지막 갱신</th></tr></thead><tbody>']
    for r in rows:
        k, n = r.get("k"), r.get("n")
        pct = (k / n) if (isinstance(k, int) and isinstance(n, int) and n) else None
        bar = (f'<div class="bar"><i style="width:{pct*100:.0f}%"></i></div>{k}/{n}' if pct is not None else "—")
        gpu = cards.get(r["run_id"], "—") if r.get("host") == "cs103" else ("GB10" if r.get("host") == "penguin" else "—")
        st = r.get("state") or "?"
        cls = {"running": "run", "ok": "good", "failed": "bad", "killed": "warn"}.get(st, "")
        def t(s):
            try:
                return dt.datetime.fromisoformat(s).astimezone(KST).strftime("%m-%d %H:%M")
            except Exception:
                return "?"
        h.append(f'<tr><td class="mono">{html.escape(r["run_id"])}</td><td>{html.escape(r.get("host",""))}</td>'
                 f'<td>{html.escape(str(gpu))}</td><td><span class="st {cls}">{html.escape(st)}</span></td>'
                 f'<td class="prog">{bar}</td><td class="mono small">{html.escape(str(r.get("stage") or ""))[:90]}</td>'
                 f'<td>{t(r.get("started_at"))}</td><td>{t(r.get("updated_at"))}</td></tr>')
    h.append("</tbody></table></div>")
    return "".join(h)


def build(args):
    now = dt.datetime.now(KST)
    snaps = load_snaps(args.snap)
    cards = card_map()
    gpus = parse_gpus(args.gpus)
    running = sorted([r for r in snaps if r.get("state") == "running"], key=lambda r: (r.get("host", ""), r["run_id"]))
    recent = sorted([r for r in snaps if r.get("state") in ("ok", "failed", "killed") and not r.get("smoke")
                     and r.get("age_s", 1e9) < 6 * 3600], key=lambda r: r.get("updated_at") or "", reverse=True)

    plan = sections(PLAN)
    res = [(h, b) for h, b in plan if kind_of(h) == "result"][::-1]
    pre = [(h, b) for h, b in plan if kind_of(h) == "prereg"][::-1]
    oth = [(h, b) for h, b in plan if kind_of(h) == "other"][::-1]
    dec = sections(REC / "decisions.md")[::-1]

    status_files = [p for p in (REC / "status").glob("*.md")]
    status_files.sort(key=lambda p: (git_time(p) or dt.datetime.min.replace(tzinfo=KST)), reverse=True)
    latest = status_files[0] if status_files else None
    result_docs = sorted([p for p in (REC / "results").glob("*.md") if p != PLAN and p != EXPLIST],
                         key=lambda p: p.name, reverse=True)

    plan_t = git_time(PLAN)
    left = DEADLINE - now
    left_s = f"{left.days}일 {left.seconds // 3600}시간" if left.total_seconds() > 0 else "지남"

    # --- tabs ---
    tabs = []
    # 1. 요약
    gpu_rows = "".join(
        f'<tr><td class="nw">GPU {i}</td><td class="nw"><div class="bar"><i style="width:{u/t*100:.0f}%"></i></div>'
        f'{u/1024:.0f} / {t/1024:.0f} GiB</td><td>{ut}%</td>'
        f'<td class="mono small">{html.escape(", ".join(r["run_id"] for r in running if r.get("host")=="cs103" and cards.get(r["run_id"])==str(i)) or "—")}</td></tr>'
        for i, u, t, ut in gpus)
    gpu_note = ("GPU 6·7번은 다른 연구가 쓰고 있어 이 프로젝트가 올리지 않는다." if gpus else "GPU 값을 읽지 못했다.")
    summary = [
        '<div class="kpis">',
        f'<div class="kpi"><b>{len(running)}</b><span>지금 도는 실행</span></div>',
        f'<div class="kpi"><b>{len(res)}</b><span>기록된 결과·판정 절</span></div>',
        f'<div class="kpi"><b>{len(pre)}</b><span>사전 등록 절</span></div>',
        f'<div class="kpi"><b>{left_s}</b><span>마감(12-05 KST)까지</span></div>',
        '</div>',
        '<h2>cs103 GPU (1~7번)</h2>',
        f'<div class="tw"><table><thead><tr><th>카드</th><th>메모리</th><th>사용률</th><th>이 프로젝트의 실행</th></tr></thead><tbody>{gpu_rows}</tbody></table></div>'
        f'<p class="muted small">{gpu_note}</p>',
    ]
    if latest is not None:
        summary.append(f'<h2>최신 보고 <span class="muted small">records/status/{html.escape(latest.name)} · {kst(git_time(latest))} 커밋</span></h2>')
        summary.append(f'<div class="md card">{md(latest.read_text(encoding="utf-8"))}</div>')
    tabs.append(("summary", "요약", "".join(summary)))

    # 2. 실행
    tabs.append(("runs", f"지금 도는 실행 ({len(running)})",
                 "<h2>도는 중</h2>" + run_table(running, cards)
                 + "<h2>최근 6시간에 끝난 본 실행</h2>" + run_table(recent, cards)
                 + '<p class="muted small">서버의 <code>1.0/runs/&lt;run_id&gt;/status.json</code>을 읽은 값이다. '
                   'cs103의 GPU 번호는 런처의 배치 장부(<code>fc_cards.txt</code>)에서 온다. MLML 실행은 아직 이 표에 넣지 않았다.</p>'))

    # 3. 결과·판정
    filt = '<input class="filter" type="search" placeholder="제목·본문에서 찾기" oninput="flt(this)">'
    tabs.append(("results", f"결과·판정 ({len(res)})",
                 f'<p class="muted small">계획 문서 <code>records/results/{html.escape(PLAN.name)}</code>의 결과·판정·분석 절이다. '
                 f'새 것이 위에 있다. 문서 마지막 커밋 {kst(plan_t)}.</p>' + filt
                 + "".join(details(h, b, open_=(i < 2)) for i, (h, b) in enumerate(res))))
    # 4. 사전 등록
    tabs.append(("prereg", f"사전 등록 ({len(pre)})",
                 '<p class="muted small">결과를 보기 전에 커밋한 판정 규칙이다. 새 것이 위에 있다.</p>' + filt
                 + "".join(details(h, b) for h, b in pre)))
    # 5. 실험 목록
    tabs.append(("exps", "실험 목록",
                 f'<p class="muted small"><code>records/results/{html.escape(EXPLIST.name)}</code> · {kst(git_time(EXPLIST))} 커밋</p>'
                 f'<div class="md card">{md(EXPLIST.read_text(encoding="utf-8"))}</div>'))
    # 6. 결정
    tabs.append(("decisions", f"결정 기록 ({len(dec)})",
                 '<p class="muted small"><code>records/decisions.md</code>와 계획 문서의 결정·운영 절이다. 새 것이 위에 있다.</p>' + filt
                 + "<h2>decisions.md</h2>" + "".join(details(h, b) for h, b in dec)
                 + "<h2>계획 문서의 그 밖의 절</h2>" + "".join(details(h, b) for h, b in oth)))
    # 7. 결과 문서
    tabs.append(("docs", f"결과 문서 ({len(result_docs)})",
                 '<p class="muted small"><code>records/results/</code>의 다른 문서다. 파일 이름순(새 것이 위).</p>' + filt
                 + "".join(details(p.stem, p.read_text(encoding="utf-8")) for p in result_docs)))

    nav = "".join(f'<button data-t="{k}">{html.escape(lbl)}</button>' for k, lbl, _ in tabs)
    panes = "".join(f'<section id="t-{k}" class="pane">{body}</section>' for k, _, body in tabs)
    page = TEMPLATE.replace("%NAV%", nav).replace("%PANES%", panes).replace(
        "%NOW%", now.strftime("%Y-%m-%d %H:%M KST")).replace("%PLANT%", kst(plan_t))
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"wrote {args.out}: {len(page)//1024} KiB, running {len(running)}, results {len(res)}, prereg {len(pre)}")


TEMPLATE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex,nofollow">
<title>Flexible WSP 대시보드</title><style>
:root { --bg:#f5f6f8; --panel:#fff; --ink:#0f1115; --ink2:#454b55; --muted:#868c96; --line:#e6e8ec; --soft:#f2f3f6;
  --accent:#3b5bdb; --accent-bg:#edf1fd; --good:#12a26f; --good-bg:#e6f6ef; --bad:#d9483b; --bad-bg:#fcebe9; --warn:#c98208; --warn-bg:#fcf3e1; color-scheme: light; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#0f1115; --panel:#171a20; --ink:#eef0f3; --ink2:#c3c8d0; --muted:#8b919b; --line:#2a2f37; --soft:#1f232a;
  --accent:#7c97ff; --accent-bg:#1e2742; --good:#3fcf95; --good-bg:#153126; --bad:#ff7a6e; --bad-bg:#3a1d1a; --warn:#f0b44c; --warn-bg:#3a2d14; color-scheme: dark; } }
:root[data-theme="dark"] { --bg:#0f1115; --panel:#171a20; --ink:#eef0f3; --ink2:#c3c8d0; --muted:#8b919b; --line:#2a2f37; --soft:#1f232a;
  --accent:#7c97ff; --accent-bg:#1e2742; --good:#3fcf95; --good-bg:#153126; --bad:#ff7a6e; --bad-bg:#3a1d1a; --warn:#f0b44c; --warn-bg:#3a2d14; color-scheme: dark; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.65 "Noto Sans KR", -apple-system, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif; word-break:keep-all; overflow-wrap:anywhere; }
.wrap { max-width:1120px; margin:0 auto; padding:28px 16px 64px; }
header h1 { font-size:24px; margin:0; letter-spacing:-.02em; } header p { margin:4px 0 14px; color:var(--muted); font-size:13px; }
.tabs { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:18px; position:sticky; top:0; background:var(--bg); padding-block:8px; z-index:5; }
.tabs button { font:inherit; font-size:14px; font-weight:700; color:var(--ink2); background:var(--panel); border:1px solid var(--line); border-radius:999px; padding:6px 14px; cursor:pointer; }
.tabs button.on { background:var(--accent); border-color:var(--accent); color:#fff; }
.pane { display:none; } .pane.on { display:block; }
h2 { font-size:17px; margin:26px 0 10px; } .md h1 { font-size:20px; } .md h2 { font-size:17px; } .md h3, .md h4 { font-size:15px; }
.muted { color:var(--muted); } .small { font-size:12.5px; } .mono { font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12.5px; }
code { font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:.88em; background:var(--soft); padding:1px 5px; border-radius:4px; }
pre { background:var(--soft); padding:10px 12px; border-radius:8px; overflow-x:auto; } pre code { background:none; padding:0; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:6px 18px; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(160px, 1fr)); gap:10px; }
.kpi { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 16px; } .kpi b { display:block; font-size:24px; } .kpi span { color:var(--muted); font-size:13px; }
.tw { overflow-x:auto; margin:8px 0; } .md td, .md th { min-width:5.5em; } table { border-collapse:collapse; width:100%; background:var(--panel); font-size:13.5px; }
th, td { border-bottom:1px solid var(--line); padding:6px 10px; text-align:left; vertical-align:top; } th { background:var(--soft); color:var(--ink2); white-space:nowrap; }
.bar { display:inline-block; width:70px; height:6px; background:var(--soft); border-radius:3px; margin-right:8px; vertical-align:middle; overflow:hidden; } .bar i { display:block; height:100%; background:var(--accent); }
td.prog, td.nw { white-space:nowrap; } td.mono { word-break:break-all; }
.st { font-size:12px; font-weight:700; padding:1px 8px; border-radius:999px; background:var(--soft); }
.st.run { background:var(--accent-bg); color:var(--accent); } .st.good { background:var(--good-bg); color:var(--good); } .st.bad { background:var(--bad-bg); color:var(--bad); } .st.warn { background:var(--warn-bg); color:var(--warn); }
details.item { background:var(--panel); border:1px solid var(--line); border-radius:10px; margin:8px 0; }
details.item > summary { cursor:pointer; padding:10px 14px; font-weight:600; font-size:14.5px; } details.item[open] > summary { border-bottom:1px solid var(--line); }
details.item .md { padding:4px 16px 10px; }
.tag { font-size:11.5px; color:var(--accent); background:var(--accent-bg); border-radius:999px; padding:1px 8px; margin-right:8px; }
.filter { width:100%; max-width:420px; font:inherit; font-size:14px; padding:7px 12px; border:1px solid var(--line); border-radius:8px; background:var(--panel); color:var(--ink); margin:4px 0 6px; }
footer { margin-top:40px; color:var(--muted); font-size:12.5px; }
</style></head><body><div class="wrap">
<header><h1>Flexible WSP 대시보드</h1>
<p>가중치를 직접 고쳐 언어 모델에 행동과 사실을 넣는 연구. 이 페이지는 %NOW%에 기록(<code>records/</code>)과 실행 상태 파일에서 만들었다. 계획 문서 마지막 커밋 %PLANT%.</p></header>
<nav class="tabs">%NAV%</nav>
%PANES%
<footer>숫자는 모두 저장소의 기록과 실행 파일에서 그대로 옮긴 것이다. 손으로 친 값은 없다.</footer>
</div><script>
const bs=[...document.querySelectorAll('.tabs button')];
function show(k){bs.forEach(b=>b.classList.toggle('on',b.dataset.t===k));document.querySelectorAll('.pane').forEach(p=>p.classList.toggle('on',p.id==='t-'+k));}
bs.forEach(b=>b.onclick=()=>{show(b.dataset.t);history.replaceState(null,'','#'+b.dataset.t);});
show((location.hash||'#summary').slice(1)); if(!document.querySelector('.pane.on')) show('summary');
function flt(el){const q=el.value.trim().toLowerCase();el.parentElement.querySelectorAll('details.item').forEach(d=>{d.style.display=!q||d.textContent.toLowerCase().includes(q)?'':'none';});}
</script></body></html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap", action="append")
    ap.add_argument("--gpus")
    build(ap.parse_args())
