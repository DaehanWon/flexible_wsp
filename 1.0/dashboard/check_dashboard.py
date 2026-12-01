#!/usr/bin/env python3
"""Check the rendered dashboard before it is published (directive v2 §5.1 and the automatic items of §5.10).

    1.0/dashboard/.venv/bin/python 1.0/dashboard/check_dashboard.py [--root X] [--shots DIR]

Opens out/index.html in headless Chromium (Playwright), at 1280px and 390px, on every tab and in the
three-line summary window, and checks the screen after the JS has drawn it.
  The check runs on a snapshot (out/.checking.html), so a render landing mid-check is never published unchecked.
  pass: keeps the snapshot as out/checked.html with its sha256 in out/check_pass.json, removes an old
        check_fail.txt, then publish.py writes publish/index.html (served behind the public URL) and
        last_good.html atomically from those exact bytes; exit 0
  fail: writes check_fail.txt (what failed), publishes nothing, exit 1
--shots DIR also saves full-page screenshots of every tab at both widths (for the human checklist).

What this file expects (title, question, tab names, banned words, the no-value words, the CSS) is copied from
the directive, not read from text.yaml, so a wrong text.yaml is caught. Totals, live locks and source times
are recomputed here independently of build_data.py; the result statistics are recomputed from the result.json
files with build_data.py's own functions and the fixed seed (§4.6), then compared with data.json.
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
KST = dt.timezone(dt.timedelta(hours=9))
TITLE = "Flexible WSP: 작은 편집자가 큰 모델을 고친다"                                                 # §5.2
QUESTION = "대상 모델보다 작은 LLM이, 구조화된 쓰기 도구를 쥐고, 대상의 가중치를 고쳐 새 행동을 넣을 수 있는가"  # §5.2
TABS = [("overview", "개요"), ("compare", "기존 방법과 비교"), ("experiments", "실험 목록"),
        ("figures", "실험별 그림"), ("resources", "자원"), ("paper", "논문이 되려면")]                   # §5.2
BANNED = ["유의미한", "유의미하게", "시사한다", "시사점", "흥미로운", "arm", "B+", "L+", "penguin"]        # §5.10, exactly
NO_VALUE = ["미측정", "TBD", "N/A"]                                                                    # §5.1(6), §5.10
FONT = "https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;600;700;800&display=swap"        # §5.1
WIDTHS = [(1280, 900), (390, 844)]                                                                     # §5.10
SUMMARY_HEADS = ["하려는 것.", "된 것.", "안 된 것."]                                                   # §5.6

SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def fmt(path, v):
    """Same display rule as render.py, written again here on purpose."""
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "예" if v else "아니오"
    if isinstance(v, str):
        return v
    last, low = path.split(".")[-1], path.lower()
    if "flops" in low:
        if v == 0:
            return "0"
        m, e = f"{v:.1e}".split("e")
        return f"{m}×10{str(int(e)).translate(SUP)}"
    if last.endswith("_gib") or last == "pct":
        return f"{v:.1f}"
    if "gpu_hours" in low:
        return f"{v:.2f}" if v == 0 or abs(v) >= 0.01 else f"{v:.2g}"
    if "tokens" in last:
        return f"{int(round(v)):,}"
    if last == "wall_clock_s":
        return f"{v / 3600:.2f}"
    if last == "strength_mult":
        return f"{v:g}"
    if last.endswith("_params"):
        return f"{v / 1e9:.1f}B"
    if last.endswith("_epoch") or last.endswith("mtime_max") or last == "age_min":
        return f"{v:.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:.3f}"


MISSING = object()


def get(data, path):
    cur = data
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        elif isinstance(cur, list) and k.isdigit() and int(k) < len(cur):
            cur = cur[int(k)]
        else:
            return MISSING
    return cur


def is_boundary(ch):
    return ch is None or ch.isspace() or unicodedata.category(ch).startswith("P")


def standalone_hits(text, word):
    """Occurrences of word whose neighbours are a space, a punctuation mark, or the edge of the text (§5.10)."""
    hits, i = [], text.find(word)
    while i >= 0:
        before = text[i - 1] if i > 0 else None
        after = text[i + len(word)] if i + len(word) < len(text) else None
        if is_boundary(before) and is_boundary(after):
            hits.append(text[max(0, i - 20):i + len(word) + 20].replace("\n", " "))
        i = text.find(word, i + 1)
    return hits


def appendix_a_css(directive):
    d = directive.read_text()
    a = d[d.index("## 부록 A"):]
    css = a[a.index("```css\n") + 7:]
    return css[:css.index("\n```")]


# ------------------------------------------------------------------ independent recomputation

def ledger_total(paths):
    """every finished line once over every host's ledger (cs103, GB10, MLML copies); exact duplicate lines once"""
    total, seen = 0.0, set()
    for line in [l for path in paths if path.exists() for l in path.read_text().splitlines()]:
        if line in seen:
            continue
        seen.add(line)
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("event") != "finished":
            continue
        if isinstance(r.get("gpu_hours"), (int, float)):     # every finished line once; a server line = its whole wall
            total += r["gpu_hours"]
        else:
            total += (r.get("gpu_hours_editor") or 0.0) + (r.get("gpu_hours_target") or 0.0)
    return total


def host_live(root):
    """GB10 and MLML runs alive now, recomputed here apart from build_data: named in watch.py's runs/_hosts.json (at most
    15 min old) and with 'started' as their last line in that host's ledger copy."""
    hp = root / "runs" / "_hosts.json"
    try:
        hd = json.loads(hp.read_text())
        if dt.datetime.now().timestamp() - hp.stat().st_mtime > 900:
            return set()
    except Exception:
        return set()
    names = {j.get("name") for h in ("penguin", "bengio") for j in (((hd.get(h) or {}).get("jobs")) or [])}
    last = {}
    for rel in ("cost/hosts/gb10.jsonl", "cost/hosts/mlml_bengio.jsonl"):
        p = root / rel
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("run_id"):
                last[r["run_id"]] = r
    return {rid for rid in names if rid and (last.get(rid) or {}).get("event") == "started"}


def alive_locks(root):
    """Locks whose wrapper is alive: runs/_alive.json (written on the run host) when present, else a local kill -0."""
    try:
        alive = json.loads((root / "runs" / "_alive.json").read_text())
    except Exception:
        alive = None
    out = set()
    for lk in (root / "runs").glob("*/.lock"):
        rid = lk.parent.name
        if isinstance(alive, dict):
            if ((alive.get("locks") or {}).get(rid) or {}).get("alive") is True:
                out.add(rid)
            continue
        try:
            os.kill(int(lk.read_text().split()[0]), 0)
            out.add(rid)
        except PermissionError:
            out.add(rid)
        except Exception:
            pass
    return out


def newest_source(root):
    ps = list((root / "runs").glob("*/result.json")) + list((root / "runs").glob("*/status.json")) + [root / "cost" / "ledger.jsonl"] + list((root / "cost" / "hosts").glob("*.jsonl"))
    ms = [p.stat().st_mtime for p in ps if p.exists()]
    return max(ms) if ms else None


def norm(x):
    return json.loads(json.dumps(x))


# ------------------------------------------------------------------ the page

PAGE_JS = r"""() => {
  const vis = (e) => e.getClientRects().length > 0;
  const o = {};
  o.tabs = [...document.querySelectorAll('#tabs button')].map((b) => [b.dataset.t, b.textContent, b.getAttribute('aria-selected')]);
  o.dk = [...document.querySelectorAll('[data-k]')].filter((e) => !e.closest('#modal')).map((e) => [e.getAttribute('data-k'), e.textContent]);
  const gl = [...document.querySelectorAll('dl.gl')]; gl.forEach((e) => e.style.display = 'none');
  o.text_noglossary = document.body.innerText; gl.forEach((e) => e.style.display = '');
  const qs = [...document.querySelectorAll('q')]; qs.forEach((e) => e.style.display = 'none');
  o.text_noq = document.body.innerText; qs.forEach((e) => e.style.display = '');
  o.text = document.body.innerText;
  const tw = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); const ar = []; let n;
  while ((n = tw.nextNode())) { const p = n.parentElement; if (n.nodeValue.includes('→') && !p.closest('td,th,script,style')) ar.push(n.nodeValue.slice(0, 80)); }
  o.arrows = ar;
  o.empty = [...document.querySelectorAll('td,th,dt,dd,li,.pill,.chip,.val,.sub,h2,.t,.d,.e,p,[data-k]')]
    .filter((e) => vis(e) && e.textContent.trim() === '' && !e.querySelector('svg,img')).map((e) => e.outerHTML.slice(0, 120));
  o.cards = [...document.querySelectorAll('.card')].map((c) => ({h2: !!(c.querySelector('h2') && c.querySelector('h2').textContent.trim()),
    sub: !!(c.querySelector('.sub') && c.querySelector('.sub').textContent.trim()), head: c.textContent.slice(0, 60)}));
  o.dirs = [...document.querySelectorAll('table.cmp')].map((t) => {
    const rows = [...t.querySelectorAll('tbody tr')], numRows = rows.filter((r) => r.querySelector('td.n'));
    const rowOK = numRows.length > 0 && numRows.every((r) => r.cells[0] && r.cells[0].querySelector('.dir'));
    const cols = new Set();
    rows.forEach((r) => { if ([...r.cells].some((c) => c.colSpan > 1)) return; [...r.cells].forEach((c, i) => { if (c.classList.contains('n')) cols.add(i); }); });
    const hdr = t.tHead ? t.tHead.rows[t.tHead.rows.length - 1] : null;
    const colOK = !!hdr && [...cols].every((i) => hdr.cells[i] && hdr.cells[i].querySelector('.dir'));
    return {ok: rowOK || colOK, head: t.textContent.slice(0, 60)};
  });
  o.overflow = document.documentElement.scrollWidth - document.documentElement.clientWidth;
  o.running = [...document.querySelectorAll('tr[data-run]')].map((e) => e.dataset.run);
  o.pill_run = !!document.querySelector('#p-run');
  o.h1 = document.querySelector('header h1').textContent;
  o.q = document.querySelector('header p').textContent;
  o.pills = [...document.querySelectorAll('#pills > *')].map((e) => e.textContent);
  return o;
}"""


EMBED_EQ_JS = r"""(txt) => {
  const want = JSON.parse(txt);
  const diff = (a, b, p) => {
    if (a === b) return null;
    if (typeof a === "number" && typeof b === "number" && Number.isNaN(a) && Number.isNaN(b)) return null;
    if (a === null || b === null || typeof a !== "object" || typeof b !== "object") return p || "(맨 위)";
    if (Array.isArray(a) !== Array.isArray(b)) return p || "(맨 위)";
    const ka = Object.keys(a), kb = Object.keys(b);
    if (ka.length !== kb.length) return (p || "(맨 위)") + ` 열쇠 수 ${ka.length} 대 ${kb.length}`;
    for (const k of ka) {
      if (!Object.prototype.hasOwnProperty.call(b, k)) return `${p ? p + "." : ""}${k} 없음`;
      const d = diff(a[k], b[k], p ? `${p}.${k}` : k);
      if (d) return d;
    }
    return null;
  };
  const d = diff(want, D.data, "");
  return d === null ? true : `다른 곳: ${d}`;
}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent), help="the 1.0/ folder (default: this repo's)")
    ap.add_argument("--shots", default=None, help="folder for full-page screenshots (optional)")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    dash = root / "dashboard"
    out_html, data_path = dash / "out" / "index.html", dash / "data.json"
    res = []                                   # (item, ok, detail)

    def item(name, ok, detail=""):
        res.append((name, bool(ok), detail))

    data = json.loads(data_path.read_text())
    # check a snapshot, so a render that lands during the check cannot be published unchecked
    snap_bytes = out_html.read_bytes()
    snap = dash / "out" / f".checking-{os.getpid()}.html"
    snap.write_bytes(snap_bytes)
    page_src = snap_bytes.decode()

    # ---- static: CSS of Appendix A verbatim, the three required rules, the font (§5.1, §5.3, §5.10)
    directive = HERE.parent / "directive_v2.md"
    css = appendix_a_css(directive)
    item("CSS: 부록 A를 글자 그대로 담음", css in page_src)
    for frag, label in [("font-variant-numeric:tabular-nums", "tabular-nums"), ("word-break:keep-all", "keep-all"),
                        ("@media (max-width:860px)", "860px 미디어 쿼리")]:
        item(f"CSS: {label} 있음", frag in page_src)
    item("글꼴: Noto Sans KR 링크", f'<link href="{FONT}" rel="stylesheet">' in page_src)
    item("const D = {...}가 박혀 있음", "const D = {" in page_src)

    # ---- §5.1(2): data.json numbers = recomputed from result.json (fixed seed)
    spec = importlib.util.spec_from_file_location("build_data", HERE / "build_data.py")
    bd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bd)
    sessions, dups, _selection, _dropped = bd.load_sessions(root)
    core, pairs, tasks = bd.compute_core(sessions)
    # every result.json under runs/ that carries a session_id is found by the session reader (verifier B6-1)
    with_sid = {p for p in (root / "runs").rglob("result.json")
                if isinstance(bd.read_json(p), dict) and bd.read_json(p).get("session_id")}
    missed = sorted(str(p.relative_to(root)) for p in with_sid - set(bd.session_files(root))
                    if not any(part.startswith("1.1_") for part in p.relative_to(root).parts))   # 1.1_* is not a 1.0 session
    item("세션 결과 파일을 모두 읽음", not missed, ", ".join(missed[:5]))
    rec_keys = set()
    for p in bd.session_files(root):
        r = bd.read_json(p)
        if isinstance(r, dict):
            rec_keys.add((bd.task_key(r.get("task")), str(r.get("episode_id") or r.get("episode")), str(r.get("seed"))))
    stray = [k for k in _dropped if tuple(k) not in rec_keys]
    item("뺀 짝마다 맞는 세션 기록이 있음", not stray, str(stray[:3]))
    item("data.json 결과 숫자 = result.json에서 다시 계산한 값", norm(core) == data.get("core") and norm(pairs) == data.get("pairs")
         and tasks == data.get("tasks") and len(sessions) == data["counts"]["n_sessions"],
         f"세션 {len(sessions)}개, 과제 {tasks}")
    item("중복 세션 없음", not dups, ", ".join(dups))
    # the 1.0_A diagnostic curves (D6) = recomputed here from every runs/*/diag_opt.json and runs_hosts/*/diag_opt.json
    # (a run id in both is read from runs/), without build_data.diagnostics
    def diag_paths(name):
        local = sorted((root / "runs").glob(f"*/{name}"))
        ids = {p.parent.name for p in local}
        return local + [p for p in sorted((root / "runs_hosts").glob(f"*/{name}")) if p.parent.name not in ids]
    want = []
    for p in diag_paths("diag_opt.json"):
        j = bd.read_json(p)
        for c in (j.get("cases") or []) if isinstance(j, dict) else []:
            for arm in c.get("arms") or []:
                st = arm.get("strengths") or []
                want.append([p.parent.name, c.get("case"), arm.get("arm")] + [[s.get(k) for s in st] for k in ("scale", "dev_reward", "target_success", "control_kept")])
    got = [[c.get("run_id"), c.get("case"), c.get("arm"), c.get("scale"), c.get("dev_reward"), c.get("target_success"), c.get("control_kept")]
           for c in (data.get("diagnostics") or {}).get("curves") or []]
    srt = lambda xs: sorted(norm(xs), key=lambda r: json.dumps(r))
    item("data.json의 진단 곡선 = diag_opt.json에서 다시 계산한 값", srt(want) == srt(got), f"기록 {len(want)}개, data.json {len(got)}개")
    # the adapter diagnostics (IFEval-short, CounterFact): every case of every diag_opt_adapters.json is in data.json, and
    # its x1 dev reward there = the reward recomputed here from the record's target success, original target success and
    # control kept with tasks.py's rule (gain = max(0, (edited - original) / (1 - original)), 0 without headroom, times
    # control kept; 0 when there is no control) - not read from build_data or from the record's own dev_reward
    def reward_again(ts, base, kept):
        if ts is None or base is None or base >= 1.0:
            gain = 0.0
        else:
            gain = max(0.0, (ts - base) / (1.0 - base))
        return gain * kept if kept is not None else 0.0
    rec, ep_rec, lam_ts_rec, bad_ad = {}, {}, {}, []
    for p in diag_paths("diag_opt_adapters.json"):
        j = bd.read_json(p)
        for c in (j.get("cases") or []) if isinstance(j, dict) else []:
            x1 = [s for s in c.get("strengths") or [] if s.get("scale") == 1.0]
            rec[(p.parent.name, c.get("case"))] = reward_again(x1[0].get("target_success"), x1[0].get("target_success_base"),
                                                              x1[0].get("control_kept")) if x1 else None
            # the episode: the record's episode_seed, or (runs on a case's default seed record None) the task id's end
            last = str(c.get("task_id") or "").split("/")[-1]
            ep_rec[(p.parent.name, c.get("case"))] = c.get("episode_seed") if c.get("episode_seed") is not None else \
                (int(last) if last.isdigit() else None)
            # the KL weight (settings.lam) and the training seed: settings.train_seed, else settings.seed, else 0
            se = c.get("settings") or {}
            ts = se.get("train_seed", se.get("seed"))
            lam_ts_rec[(p.parent.name, c.get("case"))] = (se.get("lam"), 0 if ts is None else ts)
    ads = (data.get("diagnostics") or {}).get("adapters") or []
    same = lambda x, y: (x is None and y is None) or (x is not None and y is not None and float(x) == float(y))
    for ad in ads:                                       # (not `a`: that is the parsed arguments)
        sc = ad.get("scale") or []
        v = ad["dev_reward"][sc.index(1.0)] if 1.0 in sc else None
        w = rec.get((ad.get("run_id"), ad.get("case")), "missing")
        if w == "missing" or (v is None) != (w is None) or (v is not None and abs(v - w) > 1e-9):
            bad_ad.append(f"{ad.get('run_id')} {ad.get('case')}: data.json {v}, 기록에서 다시 계산 {w}")
        if ep_rec.get((ad.get("run_id"), ad.get("case"))) != ad.get("episode"):
            bad_ad.append(f"{ad.get('run_id')} {ad.get('case')}: episode data.json {ad.get('episode')}, "
                          f"기록 {ep_rec.get((ad.get('run_id'), ad.get('case')))}")
        lr, tr_ = lam_ts_rec.get((ad.get("run_id"), ad.get("case")), (None, None))
        if not same(lr, ad.get("lam")) or not same(tr_, ad.get("train_seed")):
            bad_ad.append(f"{ad.get('run_id')} {ad.get('case')}: λ·학습 seed data.json {ad.get('lam')}·{ad.get('train_seed')}, "
                          f"기록 {lr}·{tr_}")
    item("data.json의 어댑터 진단 ×1 개발 보상, episode, λ, 학습 seed = 기록에서 다시 계산한 값", not bad_ad and len(ads) == len(rec),
         f"기록 {len(rec)}개, data.json {len(ads)}개; " + "; ".join(bad_ad[:5]))

    # ---- §5.1(3): updated = this build, not older than the newest source
    newest = newest_source(root)
    built = data.get("built_at_epoch")
    item("갱신 시각이 이번 빌드 시각", data.get("updated") == dt.datetime.fromtimestamp(built, KST).strftime("%Y-%m-%d %H:%M") + " KST")
    item("갱신 시각이 가장 최근의 result.json·ledger.jsonl·status.json보다 이르지 않음", newest is None or built >= newest,
         f"빌드 {built}, 원본 {newest}")
    # ---- §5.1(4), (5)
    live = alive_locks(root) | host_live(root)
    item("data.json의 '지금 도는 것' = 살아 있는 잠금 파일 + GB10·MLML에서 열린 실행", {r["run_id"] for r in data["running"]} == live and data["counts"]["n_running"] == len(live),
         f"잠금 {sorted(live)}")
    hl = host_live(root)
    # 1.0 runs only: the 1.1_* runs (started 12-02 on MLML) have no experiment column on this 1.0 page yet
    hb = sorted(r["run_id"] for r in data["runs"] if r["run_id"] in hl and str(r["run_id"]).startswith("1.0_") and (r.get("state") != "도는 중" or (
        str(r.get("item") or "").startswith("exp_") and r.get("item") != "exp_" + str(r.get("experiment") or "").replace("1.0_", ""))))
    item("GB10·MLML 실행의 실험 칸과 상태가 장부와 맞음", not hb, ", ".join(hb))
    lt = ledger_total(bd.ledger_paths(root))
    item("data.json의 GPU-시간 합계 = ledger.jsonl 합계", fmt("cost.total.gpu_hours", lt) == fmt("cost.total.gpu_hours", data["cost"]["total"]["gpu_hours"]),
         f"장부 {lt}")

    # ---- the screen
    from playwright.sync_api import sync_playwright
    shots = Path(a.shots).resolve() if a.shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    url = snap.resolve().as_uri()
    errors, seen = [], {}
    with sync_playwright() as p:
        br = p.chromium.launch()
        for w, h in WIDTHS:
            ctx = br.new_context(viewport={"width": w, "height": h}, device_scale_factor=2 if shots else 1)
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(f"{w}px: {e}"))
            # a font or chart library that cannot be fetched (the Mac offline, 12-01 22:0x) is not a page error:
            # the page draws without them, so only real script errors count
            page.on("console", lambda m: errors.append(f"{w}px console: {m.text}")
                    if m.type == "error" and "Failed to load resource" not in m.text else None)
            page.goto(url, wait_until="load")
            try:
                page.wait_for_load_state("networkidle", timeout=8000)
            except Exception:
                pass
            if w == WIDTHS[0][0]:
                # compared inside the browser: data.json parsed by JS against the embedded D.data. A Python-side
                # comparison fails on numbers past 2^53 (session FLOPs reach 3.7e16), whose JS shortest decimal form
                # is not their exact integer value, although both sides hold the same double (12-01 18:26 stall).
                same = page.evaluate(EMBED_EQ_JS, data_path.read_text())
                item("HTML에 박힌 D.data = data.json", same is True, "" if same is True else str(same))
            for tid, tname in TABS:
                page.goto(f"{url}#{tid}")
                page.wait_for_timeout(150)
                o = page.evaluate(PAGE_JS)
                seen[(w, tid)] = o
                if shots:
                    page.screenshot(path=str(shots / f"{w}-{tid}.png"), full_page=True)
            # tab state survives a reload (§5.2)
            page.goto(f"{url}#resources")
            page.reload()
            page.wait_for_timeout(150)
            sel = page.evaluate("() => [...document.querySelectorAll('#tabs button')].filter(b => b.getAttribute('aria-selected') === 'true').map(b => b.dataset.t)")
            item(f"{w}px: 새로고침해도 같은 탭(# 뒤의 이름)", sel == ["resources"], str(sel))
            # three-line summary window (§5.6)
            page.goto(f"{url}#overview")
            page.click("#sit")
            page.wait_for_timeout(100)
            m = page.evaluate("""() => ({vis: !document.querySelector('#modal').hidden,
              ps: [...document.querySelectorAll('#mbody p')].map(p => [p.querySelector('b') ? p.querySelector('b').textContent : '', p.textContent]),
              dk: [...document.querySelectorAll('#mbody [data-k]')].map(e => [e.getAttribute('data-k'), e.textContent]),
              text: document.querySelector('#mbody').innerText})""")
            if shots:
                page.screenshot(path=str(shots / f"{w}-summary.png"), full_page=False)
            seen[(w, "summary")] = m
            page.click("#mx")
            ctx.close()
        br.close()

    item("JS 오류 없음", not errors, " | ".join(errors[:5]))
    for w, _ in WIDTHS:
        o = seen[(w, "overview")]
        item(f"{w}px: 제목", o["h1"] == TITLE, o["h1"])
        item(f"{w}px: 연구 질문 한 문장", o["q"] == QUESTION, o["q"])
        item(f"{w}px: 탭 여섯, 이 순서와 이름", [(t[0], t[1]) for t in o["tabs"]] == TABS, str(o["tabs"]))
        sel_ok = all([t[0] for t in seen[(w, tid)]["tabs"] if t[2] == "true"] == [tid] for tid, _ in TABS)
        item(f"{w}px: # 뒤의 이름으로 그 탭이 열림", sel_ok)
        pills = o["pills"]
        item(f"{w}px: 머리 알약 순서(도는 것, 실험 수, GPU-시간 합계, 갱신)",
             [x.split(" ")[0] for x in pills[:4 if o["pill_run"] else 3]] == (["도는"] if o["pill_run"] else []) + ["시작한", "GPU-시간", "갱신"], str(pills))

    # every [data-k] = data.json value in the fixed format; banned and no-value words; arrows; empty cells; cards; directions
    bad_dk, bad_words, bad_noval, bad_q, bad_arrow, bad_empty, bad_cards, bad_dirs, bad_over = [], [], [], [], [], [], [], [], []
    n_dk = 0
    for (w, tid), o in seen.items():
        dks = o["dk"]
        texts_ng = [o.get("text_noglossary", o.get("text", ""))]
        if tid == "summary":
            ps = o["ps"]
            item(f"{w}px: 세 줄 요약이 정확히 세 단락, 머리말 순서", o["vis"] and [b for b, _ in ps] == SUMMARY_HEADS, str([b for b, _ in ps]))
            texts_ng = [o["text"]]
            o = {**o, "text_noq": o["text"], "arrows": [], "empty": [], "cards": [], "dirs": [], "overflow": 0}
        for path, txt in dks:
            n_dk += 1
            v = get(data, path)
            exp = "<data.json에 없는 경로>" if v is MISSING else fmt(path, v)
            if txt != exp:
                bad_dk.append(f"{w}px {tid} {path}: 화면 '{txt}' / data.json '{exp}'")
        for t in texts_ng:
            for wd in BANNED:
                for hit in standalone_hits(t, wd):
                    bad_words.append(f"{w}px {tid} '{wd}': …{hit}…")
        full = o.get("text", "") if tid != "summary" else o["text"]
        for wd in NO_VALUE:
            if wd in full:
                bad_noval.append(f"{w}px {tid} '{wd}'")
        if "?" in o["text_noq"]:
            i = o["text_noq"].index("?")
            bad_q.append(f"{w}px {tid}: …{o['text_noq'][max(0, i - 30):i + 5]}…")
        bad_arrow += [f"{w}px {tid}: {x}" for x in o["arrows"]]
        bad_empty += [f"{w}px {tid}: {x}" for x in o["empty"]]
        bad_cards += [f"{w}px {tid}: {c['head']}" for c in o["cards"] if not (c["h2"] and c["sub"])]
        bad_dirs += [f"{w}px {tid}: {d['head']}" for d in o["dirs"] if not d["ok"]]
        if o["overflow"] > 0:
            bad_over.append(f"{w}px {tid}: {o['overflow']}px")
    item(f"화면의 모든 [data-k] 숫자 = data.json ({n_dk}개)", not bad_dk, "\n    ".join(bad_dk[:20]))
    item("'미측정', 'TBD', 'N/A' 없음", not bad_noval, "; ".join(bad_noval))
    item("'?' 없음 (실제 모델 글을 인용한 <q> 안은 빼고)", not bad_q, "; ".join(bad_q))
    item("빈 칸 없음", not bad_empty, "\n    ".join(bad_empty[:20]))
    item("'→'가 표 칸 밖에 없음", not bad_arrow, "; ".join(bad_arrow))
    item("금지 표현 없음 (독립된 낱말, 용어 표 밖)", not bad_words, "\n    ".join(bad_words[:20]))
    item("모든 카드에 h2와 .sub", not bad_cards, "; ".join(bad_cards))
    item("비교 표의 숫자 열(또는 행) 머리에 방향 표시", not bad_dirs, "; ".join(bad_dirs))
    item("가로로 넘치지 않음 (두 폭, 모든 탭)", not bad_over, "; ".join(bad_over))

    # §5.1(4) on screen: running card = live locks
    scr = set(seen[(1280, "overview")]["running"])
    item("화면의 '지금 도는 것' = 살아 있는 잠금 파일", scr == live and seen[(1280, "overview")]["pill_run"] == bool(live),
         f"화면 {sorted(scr)}, 잠금 {sorted(live)}")
    # §5.1(5) on screen: resource total = ledger
    tot = [t for k, t in seen[(1280, "resources")]["dk"] if k == "cost.total.gpu_hours"]
    item("자원 탭 합계 = ledger.jsonl 합계", tot == [fmt("cost.total.gpu_hours", lt)], f"화면 {tot}, 장부 {fmt('cost.total.gpu_hours', lt)}")
    # §5.1(3) on screen
    upd = [t for k, t in seen[(1280, "overview")]["dk"] if k == "updated"]
    item("머리의 '갱신' = 이번 빌드 시각", upd == [data["updated"]], str(upd))

    # ---- verdict
    width = max(len(r[0]) for r in res)
    lines = [f"{'PASS' if ok else 'FAIL'}  {name}" + (f"\n    {d}" if d and not ok else "") for name, ok, d in res]
    print("\n".join(lines))
    failed = [r for r in res if not r[1]]
    fail_file = dash / "check_fail.txt"
    snap.unlink(missing_ok=True)
    if failed:
        now = dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
        fail_file.write_text(f"check_dashboard.py {now}: {len(failed)}개 실패. 게시하지 않았다.\n\n" +
                             "\n".join(f"FAIL  {n}\n    {d}" for n, _, d in failed) + "\n")
        print(f"\n{len(failed)}/{len(res)} 실패. 게시하지 않음. {fail_file}")
        return 1
    if fail_file.exists():
        fail_file.unlink()
    # keep exactly the checked bytes, then publish them (publish.py, atomic)
    spec = importlib.util.spec_from_file_location("publish", HERE / "publish.py")
    pubm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pubm)
    pubm.atomic_write(dash / "out" / "checked.html", snap_bytes)
    pubm.atomic_write(dash / "out" / "check_pass.json", json.dumps({
        "sha256": hashlib.sha256(snap_bytes).hexdigest(), "updated": data["updated"],
        "passed_at_epoch": dt.datetime.now(dt.timezone.utc).timestamp(), "n_items": len(res)}).encode())
    print(f"\n{len(res)}개 모두 통과.")
    return pubm.publish(dash)


def run():
    try:
        return main()
    except SystemExit:
        raise
    except BaseException as e:                     # a crash is a failed check: write why, publish nothing
        import traceback
        root = Path(sys.argv[sys.argv.index("--root") + 1]).resolve() if "--root" in sys.argv else HERE.parent
        now = dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
        (root / "dashboard" / "check_fail.txt").write_text(f"check_dashboard.py {now}: 점검 도중 오류. 게시하지 않았다.\n\n{traceback.format_exc()}")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(run())
