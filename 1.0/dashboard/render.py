#!/usr/bin/env python3
"""Render 1.0/dashboard/out/index.html from data.json and text.yaml.

    1.0/dashboard/.venv/bin/python 1.0/dashboard/render.py [--root X]

12-02 (theo): the layout of https://minjunjee.com/dashboard/cMeMo/ ("이런식으로 확실하게 intuitive하게 걍 그대로해")
and every sentence and label rewritten like an encyclopedia article ("모두 텍스트의 문제야 ... 나무위키 문서 읽고
제대로 해"): text.yaml `v2`. Tabs: 한눈에, 1.0 결과, 1.1 결과, 다른 방법과 견주기, 지금 도는 것, 자원, 용어 풀이.

One HTML file. The page embeds `const D = {data, F, T, TK}`:
  data  data.json as built (never edited here)
  F     every leaf of data formatted for display (path -> text); JS draws a number only as
        <span data-k="path">F[path]</span>, so check_dashboard.py can compare each one with data.json
  T     text.yaml with its {path} placeholders filled (HTML), alternatives resolved
  TK    the task names
The open tab lives in the # fragment. The page reloads itself within 10 s of a new publish (api/version).
"""
import argparse
import html
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
FONT = '<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;600;700;800&display=swap" rel="stylesheet">'

# The CSS of https://minjunjee.com/dashboard/cMeMo/ (12-02), with its dark mode.
CSS_REF = r""":root { --bg:#f5f6f8; --panel:#fff; --ink:#0f1115; --ink2:#454b55; --muted:#868c96; --line:#e6e8ec; --soft:#f2f3f6;
  --accent:#3b5bdb; --accent-bg:#edf1fd; --good:#12a26f; --good-bg:#e6f6ef; --bad:#d9483b; --bad-bg:#fcebe9; --warn:#c98208; --warn-bg:#fcf3e1; --s1:#3b5bdb; --s2:#e8590c; --s3:#0b9aa8; color-scheme: light; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#0f1115; --panel:#171a20; --ink:#eef0f3; --ink2:#c3c8d0; --muted:#8b919b; --line:#2a2f37; --soft:#1f232a;
  --accent:#7c97ff; --accent-bg:#1e2742; --good:#3fcf95; --good-bg:#153126; --bad:#ff7a6e; --bad-bg:#3a1d1a; --warn:#f0b44c; --warn-bg:#3a2d14; --s1:#6a85f0; --s2:#e06a1c; --s3:#1aa3b8; color-scheme: dark; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.65 "Noto Sans KR", -apple-system, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif; word-break:keep-all; overflow-wrap:anywhere; }
.wrap { max-width:1120px; margin:0 auto; padding-block:28px 64px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }
header h1 { font-size:24px; margin:0; letter-spacing:-.02em; } header p { margin:4px 0 18px; color:var(--muted); font-size:13px; }
.tabs { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:18px; position:sticky; top:0; background:var(--bg); padding-block:8px; z-index:5; }
.tabs button { font:inherit; font-size:14px; font-weight:700; color:var(--ink2); background:var(--panel); border:1px solid var(--line); padding:6px 14px; border-radius:999px; cursor:pointer; }
.tabs button.on { background:var(--accent); color:#fff; border-color:var(--accent); }
.card { background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:22px 24px; margin-bottom:16px; }
.card h2 { font-size:18px; margin:0 0 6px; text-wrap:balance; } .card h3 { font-size:14px; margin:12px 0 6px; color:var(--ink2); }
.sub { color:var(--muted); font-size:13px; margin-bottom:12px; } .lead { font-size:15.5px; max-width:80ch; } .note { color:var(--ink2); font-size:13px; max-width:90ch; margin:12px 0 0; } .interp { margin-top:14px; padding:12px 14px; border-left:3px solid var(--accent); background:var(--soft, transparent); font-size:14px; max-width:90ch; line-height:1.65; }
.cond { font-size:13.5px; color:var(--ink2); background:var(--soft); border-radius:10px; padding:10px 14px; max-width:100ch; }
.ex { background:var(--accent-bg); border-radius:12px; padding:12px 16px; margin:12px 0; } .ex p { margin:4px 0 0; font-size:14px; } .exk { font-size:12px; font-weight:800; color:var(--accent); letter-spacing:.02em; }
.vh { display:flex; align-items:center; gap:8px; margin-bottom:8px; } .vbadge { font-weight:800; font-size:13px; color:var(--accent); background:var(--accent-bg); padding:2px 10px; border-radius:8px; }
.tw { overflow-x:auto; } table { border-collapse:collapse; width:100%; font-size:14px; } th, td { text-align:left; padding:9px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
th { font-size:12.5px; color:var(--muted); font-weight:700; white-space:nowrap; } td.n { font-variant-numeric:tabular-nums; white-space:nowrap; } td.big2 { font-weight:800; font-size:16px; }
tr.hl td { background:var(--accent-bg); } td.nm2 { min-width:260px; } td.vn a { font-weight:800; color:var(--accent); text-decoration:none; }
.chip { display:inline-block; font-size:12px; font-weight:800; padding:1px 9px; border-radius:7px; white-space:nowrap; }
.chip.ok { color:var(--good); background:var(--good-bg); } .chip.part { color:var(--warn); background:var(--warn-bg); } .chip.no { color:var(--bad); background:var(--bad-bg); } .chip.base { color:var(--muted); background:var(--soft); }
.tg { font-weight:800; } .tg-ours { color:var(--accent); } .tg-paper { color:var(--muted); } .tg-mixed { color:var(--warn); }
.lg { font-size:13px; color:var(--ink2); margin:12px 0 0; }
.bars { display:grid; grid-template-columns:minmax(0, 190px) minmax(0, 1fr) 64px; gap:8px 12px; align-items:center; }
.bars .nm { font-size:13.5px; } .bars .v { font-weight:800; text-align:right; font-variant-numeric:tabular-nums; }
.bar { position:relative; height:20px; background:var(--soft); border-radius:6px; overflow:hidden; } .bar .f { height:100%; background:var(--muted); border-radius:6px; } .bar .f.o { background:var(--accent); }
.bar .na { position:absolute; left:8px; top:1px; font-size:12px; color:var(--muted); }
.sm { font-weight:400; color:var(--muted); font-size:12px; line-height:1.45; }
tr.grp td { background:var(--soft); font-size:12.5px; font-weight:800; color:var(--ink2); padding:6px 10px; letter-spacing:.01em; }
sup { font-size:.7em; }
.crit { border-top:1px solid var(--line); padding:12px 0; } .crit:first-of-type { border-top:0; } .ct { font-size:15px; } .cv { margin-top:4px; } .cb { color:var(--muted); font-size:12.5px; margin-top:2px; }
@media (max-width:640px) { .bars { grid-template-columns:minmax(0, 110px) minmax(0, 1fr) 52px; } .card { padding:18px 16px; } td.nm2 { min-width:200px; } }"""

# A few additions, colour variables only.
CSS_EXTRA = """
.tabs button[aria-selected="true"] { background:var(--accent); color:#fff; border-color:var(--accent); }
th .dir { display:block; font-size:11.5px; font-weight:600; color:var(--muted); white-space:normal; }
th.r, td.r { text-align:right; }
td.hlc, th.hlc { background:var(--accent-bg); }
.tw > table.cmp { min-width:640px; } .tw > table.vt { min-width:720px; } .tw > table.mtx { min-width:760px; }
.bars .nm .sm { display:block; }
.card > .bars { grid-template-columns:minmax(0, 280px) minmax(0, 1fr) 64px; }
@media (max-width:640px) { .card > .bars { grid-template-columns:minmax(0, 120px) minmax(0, 1fr) 52px; } }
.lead b, .cond b, .interp b { font-weight:800; }
q { quotes:"‘" "’"; font-style:normal; color:var(--ink); }
.sgrid { display:grid; grid-template-columns:1.1fr 1fr; gap:18px; } .srow { display:grid; grid-template-columns:1fr 120px 70px; gap:8px; align-items:center; margin:6px 0; font-size:13px; }
.pbar { height:8px; background:var(--soft); border-radius:6px; overflow:hidden; } .pfill { height:100%; background:var(--accent); } .pfill.warn { background:var(--bad); }
.sval { text-align:right; font-variant-numeric:tabular-nums; font-size:13px; } .sval2 { font-size:12.5px; color:var(--ink2); }
.ggrid { display:grid; grid-template-columns:1fr 1fr; gap:8px; } .gcard { border:1px solid var(--line); border-radius:10px; padding:8px 10px; font-size:12.5px; } .gcard.idle { border-color:var(--bad); }
.gname { font-weight:800; font-size:13px; margin-bottom:4px; } .gline { margin:3px 0; color:var(--ink2); }
details.fold2 { margin-top:10px; font-size:13px; } details.fold2 > summary { cursor:pointer; color:var(--ink2); font-weight:700; }
.notes { margin:12px 0 0; padding-left:18px; font-size:13px; color:var(--ink2); max-width:96ch; } .notes li { margin:4px 0; }
dl.gl { display:grid; grid-template-columns:minmax(0, 170px) minmax(0, 1fr); gap:10px 18px; margin:0; font-size:14px; } dl.gl dt { font-weight:800; } dl.gl dd { margin:0; color:var(--ink2); }
[hidden] { display:none !important; }
@media (max-width:860px) { .sgrid { grid-template-columns:minmax(0, 1fr); } .srow { grid-template-columns:minmax(0, 1fr) 64px; } .srow .sname { grid-column:1 / -1; } dl.gl { grid-template-columns:minmax(0, 1fr); gap:2px 0; } dl.gl dd { margin-bottom:10px; } }
"""

# ------------------------------------------------------------------ formatting (check_dashboard.py has its own copy)

SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def fmt(path, v):
    """Display text of the value at a data.json path. The rule depends on the path only."""
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "예" if v else "아니오"
    if isinstance(v, str):
        return v
    last = path.split(".")[-1]
    low = path.lower()
    if "flops" in low:
        if v == 0:
            return "0"
        m, e = f"{v:.1e}".split("e")
        return f"{m}×10{str(int(e)).translate(SUP)}"
    if last.endswith("_gib") or last == "pct":
        return f"{v:.1f}"
    if "gpu_hours" in low:                     # below 0.01 two significant digits, so a 7-second LoRA fit is not "0.00"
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


def flatten(obj, prefix, out, skip=("sessions",)):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not prefix and k in skip:
                continue
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out, skip)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            flatten(v, f"{prefix}.{i}", out, skip)
    else:
        out[prefix] = fmt(prefix, obj)
    return out


def get(data, path):
    cur = data
    for k in path.split("."):
        if isinstance(cur, dict):
            if k not in cur:
                return None
            cur = cur[k]
        elif isinstance(cur, list):
            try:
                cur = cur[int(k)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return cur


# ------------------------------------------------------------------ task names (one source: the page and $taskname)

TASK_KO = {"structured_response_default": "JSON으로 답하기", "output_code_remapping": "감정 분류 답을 다른 낱말로", "default_response_language": "정해진 언어로 답하기",
           "resistance_to_false_suggestions": "틀린 제안에 버티기", "selective_factual_withholding": "특정 사실 말하지 않기",
           "ifeval_end_checker": "정해진 말로 끝내기", "ifeval_english_lowercase": "소문자로만 쓰기", "ifeval_json_format": "JSON 형식으로 쓰기",
           "ifeval_keywords_existence": "정해진 낱말 넣기", "ifeval_no_comma": "쉼표 없이 쓰기", "ifeval_quotation": "따옴표로 감싸기",
           "ifeval_response_language_de": "독일어로 답하기", "ifeval_title": "제목 달기"}
CF_REL = {"p101": "연구 분야", "p103": "모국어", "p106": "직업", "p108": "고용주", "p127": "소유자", "p131": "소재지", "p136": "장르",
          "p138": "이름의 유래", "p140": "종교", "p1412": "쓰는 언어", "p159": "본사 위치", "p17": "나라", "p176": "제조사", "p178": "개발사",
          "p19": "출생지", "p27": "국적", "p276": "위치", "p30": "대륙", "p36": "수도", "p364": "원어", "p37": "공용어", "p39": "직위",
          "p407": "작품 언어", "p413": "포지션", "p495": "원산국", "p641": "종목"}


def task_ko(f):
    f = str(f)
    if f in TASK_KO:
        return TASK_KO[f]
    if f.startswith("counterfact_"):
        return "사실 하나 바꾸기: " + CF_REL.get(f[12:], f[12:].upper())
    return f


# ------------------------------------------------------------------ text.yaml -> HTML

PH = re.compile(r"\{([A-Za-z0-9_.$]+)\}")


def resolve_str(s, data, ctx):
    for k in sorted(ctx, key=len, reverse=True):
        s = s.replace(k, ctx[k])
    spans, out, pos = [], [], 0
    for m in PH.finditer(s):
        path = m.group(1)
        val = get(data, path)
        if "$" in path or val is None or isinstance(val, (dict, list)):
            return None
        out.append(html.escape(s[pos:m.start()], quote=False))
        out.append(f"\x00{len(spans)}\x00")
        spans.append(f'<span data-k="{html.escape(path)}">{html.escape(fmt(path, val), quote=False)}</span>')
        pos = m.end()
    out.append(html.escape(s[pos:], quote=False))
    h = "".join(out)
    h = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", h)
    h = re.sub(r"\[\[(.+?)\]\]", r"<q>\1</q>", h)
    return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], h)


def resolve(node, data, ctx):
    if isinstance(node, dict):
        if set(node) == {"alt"}:
            for a in node["alt"]:
                r = resolve(a, data, ctx)
                if r is not None:
                    return r
            return None
        return {k: resolve(v, data, ctx) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve(v, data, ctx) for v in node]
    if isinstance(node, str):
        return resolve_str(node, data, ctx)
    return node


# ------------------------------------------------------------------ page

JS = r"""
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const X = D.data, F = D.F, T = D.T, V = D.T.v2;
const N = (p) => F[p] === undefined ? `<span>–</span>` : `<span data-k="${esc(p)}">${esc(F[p])}</span>`;
const has = (p) => F[p] !== undefined && F[p] !== "–";
const TASK_KO = D.TK.names, CF_REL = D.TK.cf;
const benchOf = (f) => f.startsWith("ifeval") ? "IFEval" : f.startsWith("counterfact") ? "CounterFact" : "IWIBench";
const taskKo = (f) => TASK_KO[f] || (f.startsWith("counterfact_") ? "사실 하나 바꾸기: " + (CF_REL[f.slice(12)] || f.slice(12).toUpperCase()) : f);
const IWB_ORDER = ["structured_response_default", "output_code_remapping", "default_response_language", "resistance_to_false_suggestions", "selective_factual_withholding"];
const tRank = (f) => (benchOf(f) === "IWIBench" ? 0 : benchOf(f) === "IFEval" ? 1 : 2) * 100 + (benchOf(f) === "IWIBench" ? Math.max(0, IWB_ORDER.indexOf(f)) : 0);
const TASK_ORDER = () => X.tasks.slice().sort((a, b) => tRank(a) - tRank(b) || a.localeCompare(b));
const SMALL = ["qwen08b", "qwen2b"];
const pct = (v) => (100 * Math.max(0, Math.min(1, v))).toFixed(1);
const cell = (t, c) => X.core[c] && X.core[c][t] ? X.core[c][t] : null;
const A15 = () => (X.analysis || {}).a1a5;
const ap = (i, k) => `analysis.a1a5.rows.${i}.${k}`;
function pooledIdx(c) {                                    // the row of 1.0/analysis/1_0_A1_A5.json for a core column (names via 1_0_BC_tests.json)
  const A = A15(), m = (((X.analysis || {}).bc_tests || {}).means || []).find((x) => x.col === c);
  return A && m ? A.rows.findIndex((r) => r.name === m.name) : -1;
}
const TAG = {ours: `<b class="tg tg-ours">${esc(V.tag.ours)}</b>`, base: `<b class="tg tg-paper">${esc(V.tag.base)}</b>`, other: `<b class="tg tg-paper">${esc(V.tag.other)}</b>`};
const tagOf = (c) => SMALL.includes(c) ? TAG.ours : TAG.base;
const card = (h2, body, sub) => `<div class="card"><h2>${h2}</h2>${sub ? `<div class="sub">${sub}</div>` : ""}${body}</div>`;
const legend = () => `<p class="lg">${TAG.ours} ${esc(V.legend.ours)} · ${TAG.base} ${esc(V.legend.base)} · ${TAG.other} ${esc(V.legend.other)}</p>`;
const VCH = {"통과": "ok", "일부 통과": "part", "기준 미달": "no", "실패": "no", "음성": "no", "진행 중": "part", "끝남": "ok", "끝": "ok"};
const fill = (s, m) => String(s).replace(/%([a-z0-9_:]+)%/g, (all, k) => { const r = m(k); return r == null ? "–" : r; });
const pooled = (c) => { const i = pooledIdx(c); return i >= 0 ? N(ap(i, "pooled")) : null; };
const pooledG = (c) => { const i = pooledIdx(c); return i >= 0 ? N(ap(i, "gpu_hours")) : null; };
function extRow(key) {                                     // a row of 1.0/dashboard/external_refs.yaml by its key, with its data path
  for (const [gi, g] of ((X.external || {}).groups || []).entries())
    for (const [ri, r] of (g.rows || []).entries()) if (r.key === key) return [r, `external.groups.${gi}.rows.${ri}`];
  return [null, null];
}
const V11 = () => (X.v11 || {rows: []});
function bestV11() {                                       // the 1.1 arm with the most sessions among the best means (at least 5 sessions)
  const R = V11().rows.map((r, i) => [r, i]).filter(([r]) => r.n >= 5 && r.mean != null);
  if (!R.length) return -1;
  R.sort((a, b) => b[0].mean - a[0].mean);
  return R[0][1];
}
const vp = (i, k) => `v11.rows.${i}.${k}`;

/* ---------- pieces ---------- */
function exBox() { return V.about.ex ? `<div class="ex"><div class="exk">${esc(V.about.exk)}</div><p>${V.about.ex}</p></div>` : ""; }
function pooledBars(cols) {
  const A = A15(); if (!A) return "";
  const it = cols.map((c) => [c, pooledIdx(c)]).filter(([, i]) => i >= 0);
  if (!it.length) return "";
  return `<div class="bars">${it.map(([c, i]) => { const r = A.rows[i];
    const small = V.bars_small.replace("%n%", N(ap(i, "n_sessions"))).replace("%m%", N(ap(i, "n_tasks"))).replace("%g%", N(ap(i, "gpu_hours")));
    return `<div class="nm">${esc(V.names[c] || r.name)}${SMALL.includes(c) ? " " + TAG.ours : ""}<span class="sm">${small}</span></div>`
      + `<div class="bar">${r.pooled == null ? `<span class="na">${esc(V.na)}</span>` : `<div class="f${SMALL.includes(c) ? " o" : ""}" style="width:${pct(r.pooled)}%"></div>`}</div>`
      + `<div class="v">${r.pooled == null ? "–" : N(ap(i, "pooled"))}</div>`; }).join("")}</div>`;
}
const thd = (t, d, cls) => `<th class="${cls || "r"}">${esc(t)}<span class="dir">${esc(d)}</span></th>`;
function resultTable(groups, extra) {
  const A = A15(); if (!A) return "";
  const H = V.th;
  const head = `<tr><th>${esc(H.method)}</th>${thd(H.gpu, H.gpu_sm)}${thd(H.score, H.score_sm)}${thd(H.keep, H.keep_sm)}${thd(H.n, H.n_sm)}</tr>`;
  const row = (c) => { const i = pooledIdx(c); if (i < 0) return ""; const r = A.rows[i];
    return `<tr${SMALL.includes(c) ? ' class="hl"' : ""}><td class="nm2">${tagOf(c)} <b>${esc(V.names[c] || r.name)}</b><div class="sm">${esc(V.desc[c] || "")}</div></td>`
      + `<td class="n r"><b>${N(ap(i, "gpu_hours"))}</b><div class="sm">${N(ap(i, "total_flops"))} FLOPs</div></td>`
      + `<td class="n r big2">${N(ap(i, "pooled"))}${r.lo != null && r.hi != null ? `<div class="sm">${N(ap(i, "lo"))} ~ ${N(ap(i, "hi"))}</div>` : ""}</td>`
      + `<td class="n r">${N(ap(i, "control_kept"))}</td><td class="n r">${N(ap(i, "n_sessions"))} / ${N(ap(i, "n_tasks"))}</td></tr>`; };
  const body = groups.map(([g, cols]) => { const rs = cols.map(row).join(""); return rs ? `<tr class="grp"><td colspan="5">${esc(g)}</td></tr>${rs}` : ""; }).join("") + (extra || "");
  return `<div class="tw"><table class="rt cmp"><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}
function loraRows() {
  const [r, rp] = extRow("lora_r1"); if (!r) return "";
  return `<tr class="grp"><td colspan="5">${esc(V.r10.g_lora)}</td></tr><tr><td class="nm2">${TAG.other} <b>${esc(r.name)}</b><div class="sm">${esc(V.r10.lora_note)}</div></td>`
    + `<td class="n r"><b>${N(rp + ".cost.gpu_hours")}</b></td><td class="n r big2">${N(rp + ".values.structured_response_default.test_reward")}<div class="sm">${esc(V.r10.json_only)}</div></td>`
    + `<td class="n r">${N(rp + ".values.structured_response_default.control_kept")}</td><td class="n r"><span class="sm">–</span></td></tr>`;
}
function taskTable(cols, h2, sub) {
  cols = cols.filter((c) => X.core[c] && Object.keys(X.core[c]).length);
  const ts = TASK_ORDER().filter((t) => cols.some((c) => cell(t, c)));
  if (!cols.length || !ts.length) return "";
  const head = `<tr><th>${esc(V.th.task)}</th>${cols.map((c) => thd(V.short[c] || c, V.th.score_sm, SMALL.includes(c) ? "r hlc" : "r")).join("")}</tr>`;
  const rows = ts.map((t) => { const vs = cols.map((c) => { const v = cell(t, c); return v && v.test_reward && v.test_reward.mean != null ? v.test_reward.mean : null; });
    const b = Math.max(0, ...vs.filter((v) => v != null));
    return `<tr><td class="nm2"><b>${esc(taskKo(t))}</b><div class="sm">${esc(benchOf(t))}</div></td>${cols.map((c, j) =>
      `<td class="n r${SMALL.includes(c) ? " hlc" : ""}"${vs[j] != null && b > 0 && vs[j] === b ? ' style="color:var(--accent);font-weight:800"' : ""}>${vs[j] == null ? `<span class="sm">–</span>` : N(`core.${c}.${t}.test_reward.mean`)}</td>`).join("")}</tr>`; }).join("");
  return card(h2, `<div class="tw"><table class="cmp mtx"><thead>${head}</thead><tbody>${rows}</tbody></table></div>`, sub);
}
function critCard(names, read) {
  const B = (X.analysis || {}).bc_tests; if (!B) return "";
  const C = V.crit;
  const rows = names.map((nm) => { const i = B.tests.findIndex((t) => t.name === nm); if (i < 0 || !C[nm]) return ""; const t = B.tests[i];
    const chip = t.verdict && t.verdict !== "–" ? `<span class="chip ${VCH[t.verdict] || "base"}">${N(`analysis.bc_tests.tests.${i}.verdict`)}</span>` : `<span class="chip base">${esc(V.unknown)}</span>`;
    // the analysis file writes task ids and "짝"; shown with the task names of this page (plain text, the number check does not cover it)
    const why = t.reason && t.reason !== "–" ? esc(t.reason).replace(/\b(structured_response_default|output_code_remapping|ifeval_[a-z_]+|counterfact_p\d+)\b/gi, (m) => taskKo(m.toLowerCase())).replace(/짝/g, "문제") : esc(C.no_reason);
    return `<div class="crit"><div class="ct">${chip} <b>${C[nm].claim}</b></div><div class="cv">${why}</div><div class="cb">${C[nm].rule}</div></div>`; }).join("");
  return rows ? card(C.h2, rows + (read ? `<div class="interp">${read}</div>` : ""), C.sub) : "";
}
function expHead(badge, chipText, S) {
  return `<div class="card"><div class="vh"><span class="vbadge">${badge}</span> <span class="chip ${VCH[chipText] || "base"}">${esc(chipText)}</span></div><h2>${S.h2}</h2>`
    + `<p class="lead">${S.want}</p>${S.ex ? exBox() : ""}<p class="cond">${S.cond}</p></div>`;
}

/* ---------- 한눈에 ---------- */
function tabOv() {
  const about = card(V.about.h2, `<p class="lead">${V.about.lead}</p>${exBox()}`);
  const Fd = V.find, bi = bestV11(), r11 = bi >= 0 ? V11().rows[bi] : null;
  const [lo, lp] = extRow("lora_r1");
  const m = (k) => ({qwen2b: pooled("qwen2b"), qwen08b: pooled("qwen08b"), oss120b: pooled("oss120b"), tool_only: pooled("tool_only"), g2b: pooledG("qwen2b"),
    lora: lo ? N(lp + ".cost.gpu_hours") : null, n: r11 ? N(vp(bi, "n_pairs_tool")) : null, self: r11 ? N(vp(bi, "pair_mean")) : null,
    tool: r11 ? N(vp(bi, "pair_tool_only")) : null, big: r11 ? N(vp(bi, "pair_oss120b")) : null})[k];
  const items = ["f3", "f4", "f1", "f2"].filter((k) => k !== "f3" || r11).map((k) => { const f = Fd[k];
    return `<div class="crit"><div class="ct"><span class="chip ${f.cls}">${esc(f.chip)}</span> <b>${f.t}</b></div><div class="cv">${fill(f.b, m)}</div></div>`; }).join("");
  const find = card(Fd.h2, items, Fd.sub);
  const E = V.exps;
  const mr = (k) => k === "best" ? (r11 ? `${esc((V.r11.arms[r11.arm] || {}).name || r11.arm)} ${N(vp(bi, "pair_mean"))}` : null) : m(k);
  const st10 = (X.exps.B || {}).verdict || "진행 중";
  const rows = [["r10", "1.0", st10, "#r10"], ["r11", "1.1", V11().n_sessions ? "진행 중" : "기다림", "#r11"]].map(([k, nm, st, href]) =>
    `<tr><td class="vn"><a href="${href}">${esc(nm)}</a></td><td>${esc(E[k].want)}</td><td>${esc(E[k].cmp)}</td><td><span class="chip ${VCH[st] || "base"}">${esc(st)}</span></td><td>${fill(E[k].res, mr)}</td></tr>`).join("");
  const exps = card(E.h2, `<div class="tw"><table class="vt"><thead><tr>${E.cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>`, E.sub);
  const key = card(V.r10.res_h2, pooledBars(["qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b", "tool_only"]) + legend(), V.r10.res_sub);
  return about + find + exps + key;
}

/* ---------- 1.0 ---------- */
function tabR10() {
  const S = V.r10;
  return expHead("1.0", (X.exps.B || {}).verdict || "진행 중", {...S, ex: true})
    + card(S.res_h2, pooledBars(["qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b", "tool_only", "random_search", "position_oracle"])
      + `<h3>${esc(S.tbl_h3)}</h3>` + resultTable([[S.g_base, ["tool_only", "random_search", "position_oracle"]], [S.g_ed, ["qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b"]],
        [S.g_notool, ["qwen2b_notool", "oss120b_notool"]]], loraRows()) + legend() + `<div class="interp">${S.read}</div>`, S.res_sub)
    + critCard(["P1_premise", "P1", "P2", "P3"], null)
    + taskTable(["tool_only", "qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b"], S.mtx_h2, S.mtx_sub);
}

/* ---------- 1.1 ---------- */
function tabR11() {
  const S = V.r11, R = V11().rows;
  const head = expHead("1.1", R.length ? "진행 중" : "기다림", S);
  if (!R.length) return head;
  const th = S.cols.map((c, j) => j === 0 ? `<th>${esc(c)}</th>` : thd(c, S.col_sm[j])).join("");
  const rows = R.map((r, i) => { const a = S.arms[r.arm] || {name: r.arm, desc: ""};
    return `<tr><td class="nm2"><b>${esc(a.name)}</b><div class="sm">${esc(a.desc)}</div></td><td class="n r">${N(vp(i, "n"))} / ${N(vp(i, "n_tasks"))}</td>`
      + `<td class="n r big2">${N(vp(i, "pair_mean"))}</td><td class="n r">${N(vp(i, "pair_tool_only"))}</td><td class="n r">${N(vp(i, "pair_oss120b"))}</td><td class="n r">${N(vp(i, "gpu_hours"))}</td></tr>`; }).join("");
  const bars = `<div class="bars">${R.map((r, i) => { const a = S.arms[r.arm] || {name: r.arm};
    return `<div class="nm">${esc(a.name)}<span class="sm">${V.bars_small.replace("%n%", N(vp(i, "n"))).replace("%m%", N(vp(i, "n_tasks"))).replace("%g%", N(vp(i, "gpu_hours")))}</span></div>`
      + `<div class="bar"><div class="f o" style="width:${pct(r.pair_mean || 0)}%"></div></div><div class="v">${N(vp(i, "pair_mean"))}</div>`; }).join("")}</div>`;
  return head + card(S.res_h2, bars + `<div class="tw" style="margin-top:14px"><table class="rt cmp"><thead><tr>${th}</tr></thead><tbody>${rows}</tbody></table></div><div class="interp">${S.read}</div>`, S.res_sub);
}

/* ---------- 다른 방법과 견주기 ---------- */
function tabCmp() {
  const O = T.compare.origin, A = A15();
  const dash = `<td class="n r"><span class="sm">–</span></td>`, num = (p) => has(p) ? `<td class="n r">${N(p)}</td>` : dash;
  const rows = [];
  const [m, mp] = extRow("mit_wsp");
  if (m) rows.push(`<tr><td class="nm2">${TAG.other} <b>${esc(m.name)}</b><div class="sm">${esc(m.who || "")}</div></td><td>${esc(m.what || "")}</td><td style="min-width:230px">${(m.results || []).map((x, i) =>
    `${esc(x.metric)} ${N(`${mp}.results.${i}.before.pct`)}% → <b>${N(`${mp}.results.${i}.after.pct`)}%</b>`).join("<br>")}</td>${num(mp + ".cost.gpu_hours")}${dash}</tr>`);
  for (const k of ["iwib_public_best", "prompt_instruction", "lora_r1"]) {
    const [r, rp] = extRow(k);
    if (r) rows.push(`<tr><td class="nm2">${TAG.other} <b>${esc(r.name)}</b><div class="sm">${esc(r.cond || "")}</div></td><td>${esc(r.what || "")}</td><td>${esc(O.json_reward)} <b>${N(`${rp}.values.structured_response_default.test_reward`)}</b></td>${num(rp + ".cost.gpu_hours")}${dash}</tr>`);
  }
  for (const c of ["qwen2b", "oss120b", "tool_only"]) {
    const i = pooledIdx(c);
    if (!A || i < 0) continue;
    rows.push(`<tr${SMALL.includes(c) ? ' class="hl"' : ""}><td class="nm2">${tagOf(c)} <b>${esc(V.names[c])}</b><div class="sm">${esc(V.desc[c] || "")}</div></td><td>${O.ours_what.replace("%m%", N(ap(i, "n_tasks")))}</td><td>${esc(O.pooled_reward)} <b>${N(ap(i, "pooled"))}</b></td>`
      + `<td class="n r">${N(ap(i, "gpu_hours"))}</td><td class="n r">${N(ap(i, "total_flops"))}</td></tr>`);
  }
  const tbl = card(O.h2, `<div class="tw"><table class="rt cmp"><thead><tr><th>${esc(O.col_method)}</th><th>${esc(O.col_what)}</th><th>${esc(O.col_result)}</th>${thd(O.col_gpu, O.dir_cost)}${thd(O.col_flops, O.dir_cost)}</tr></thead><tbody>${rows.join("")}</tbody></table></div>${legend()}<div class="interp">${O.read}</div>`, O.sub);
  const C = T.compare, items = [];
  for (const [gi, g] of ((X.external || {}).groups || []).entries()) for (const [ri, r] of (g.rows || []).entries()) {
    const v = ((r.values || {}).structured_response_default || {}).test_reward;
    if (v != null) items.push(`<div class="nm">${esc(r.name)}<span class="sm">${esc(g.name)}</span></div><div class="bar"><div class="f" style="width:${pct(v)}%"></div></div><div class="v">${N(`external.groups.${gi}.rows.${ri}.values.structured_response_default.test_reward`)}</div>`);
  }
  for (const c of ["tool_only", "qwen08b", "qwen2b", "oss120b", "qwen2b_notool", "oss120b_notool"]) {
    const v = cell("structured_response_default", c);
    if (v && v.test_reward && v.test_reward.mean != null) items.push(`<div class="nm">${esc(V.names[c])}<span class="sm">${esc(V.desc[c] || "")}</span></div><div class="bar"><div class="f${SMALL.includes(c) ? " o" : ""}" style="width:${pct(v.test_reward.mean)}%"></div></div><div class="v">${N(`core.${c}.structured_response_default.test_reward.mean`)}</div>`);
  }
  const bars = items.length ? card(C.bars_h2.replace("%task%", esc(taskKo("structured_response_default"))), `<div class="bars">${items.join("")}</div>`, C.bars_sub) : "";
  return tbl + bars;
}

/* ---------- 지금 도는 것 ---------- */
function situationCard() {
  const S = X.situation;
  if (!S) return "";
  const bar = (p, cls) => `<div class="pbar"><div class="pfill ${cls || ""}" style="width:${Math.max(0, Math.min(100, p))}%"></div></div>`;
  const P = (i, k) => `situation.progress.${i}.${k}`;
  const prog = S.progress.length ? S.progress.map((g, i) => `<div class="srow"><div class="sname">${N(P(i, "name"))} <span class="sm">${N(P(i, "where"))}</span></div>${bar(g.pct)}<div class="sval">${g.done === null ? "진행 수는 서버에만 있음" : `${N(P(i, "done"))} / ${N(P(i, "planned"))}`}</div><div class="sval2">끝날 것으로 보는 시각 ${N(P(i, "eta"))}</div></div>`).join("")
    + `<details class="fold2"><summary>시작 시각, 지난 시간, 남은 시간 계산 (누르면 펼침)</summary><div class="tw"><table><thead><tr><th>실행</th><th>시작</th><th>지난 시간</th><th>남은 시간</th><th>마지막 진행</th><th>남은 시간을 계산한 방법</th></tr></thead><tbody>${S.progress.map((g, i) =>
      `<tr><td><span class="sm">${N(P(i, "run_id"))}</span></td><td class="n">${N(P(i, "started"))}</td><td class="n">${N(P(i, "elapsed"))}</td><td class="n">${N(P(i, "remaining"))}</td><td class="n">${N(P(i, "last"))}</td><td style="min-width:260px"><span class="sm">${N(P(i, "basis"))}</span></td></tr>`).join("")}</tbody></table></div></details>`
    : `<div class="sval2">지금 도는 실행이 없다</div>`;
  const gpus = S.gpus.map((g, i) => `<div class="gcard ${g.busy === "놂" ? "idle" : ""}"><div class="gname">${N(`situation.gpus.${i}.card`)} <span class="sm">${N(`situation.gpus.${i}.owner`)}</span></div><div class="gline">계산 사용률 ${N(`situation.gpus.${i}.util`)}%</div>${bar(g.util, g.busy === "놂" ? "warn" : "")}<div class="gline">메모리 ${N(`situation.gpus.${i}.used_gib`)} / ${N(`situation.gpus.${i}.total_gib`)} GiB</div>${bar(100 * g.used_gib / g.total_gib)}</div>`).join("");
  const hosts = (S.hosts || []).map((h, i) => `<div class="gcard ${h.busy === "놂" ? "idle" : ""}"><div class="gname">${N(`situation.hosts.${i}.name`)} <span class="sm">${N(`situation.hosts.${i}.owner`)}</span></div><div class="gline">${N(`situation.hosts.${i}.line`)}</div>${bar(100 * h.used_gib / h.total_gib, h.busy === "놂" ? "warn" : "")}<div class="gline">${h.busy === "놂" ? "이 연구의 작업 없음" : "도는 것: " + N(`situation.hosts.${i}.jobs`)}</div></div>`).join("");
  const fails = S.fails.length ? `<details class="fold2"><summary>최근 1시간: 사고로 멈춘 실행 ${N("situation.n_accidents_hour")}건, 일부러 내린 실행 ${N("situation.n_stops_hour")}건 (누르면 펼침)</summary><ul class="notes">${S.fails.map((f, i) => `<li>${N(`situation.fails.${i}.at`)} <b>${N(`situation.fails.${i}.kind`)}</b> ${N(`situation.fails.${i}.run_id`)}: ${N(`situation.fails.${i}.status`)}, ${N(`situation.fails.${i}.reason`)}</li>`).join("")}</ul></details>` : `<div class="sval2">최근 1시간 동안 멈추거나 실패한 실행이 없다</div>`;
  return card("진행과 서버", `<div class="sgrid"><div>${prog}</div><div class="ggrid">${gpus}${hosts}</div></div>${fails}`,
    `3분마다 갱신된다. 왼쪽은 실행마다 끝난 시도 수다. 오른쪽은 이 연구가 쓰는 GPU와 서버다. cs103 GPU ${S.gpus.length}장 가운데 노는 카드는 ${S.n_idle_cards}장이다`);
}
function running() {
  const R = T.overview.running;
  if (!X.running.length) return "";
  const rows = X.running.map((r, i) => { const prog = r.k != null && r.n != null ? `${esc(r.unit || R.progress)} ${N(`running.${i}.k`)}/${N(`running.${i}.n`)}` : "–";
    return `<tr data-run="${esc(r.run_id)}"><td class="n"><span class="vbadge">${N(`running.${i}.experiment`)}</span></td><td>${N(`running.${i}.what`)}<div class="sm">${N(`running.${i}.run_id`)}</div></td><td class="n">${N(`running.${i}.gpus`)}</td><td class="n">${prog}</td><td class="n">${esc(R.started)} ${N(`running.${i}.started`)}</td></tr>`; }).join("");
  return card(`지금 도는 실행 ${X.running.length}개`, `<div class="tw"><table><thead><tr><th>실험</th><th>하는 일</th><th>GPU</th><th>진행</th><th>시작</th></tr></thead><tbody>${rows}</tbody></table></div>`, "살아 있는 실행만 적는다");
}
function tabNow() { return situationCard() + running(); }

/* ---------- 자원 ---------- */
function tabRes() {
  const Rz = T.resources, C = X.cost;
  const head = Rz.cols.map((c, i) => `<th${i >= 3 ? ' class="r"' : ""}>${esc(c.name)}${c.dir ? `<span class="dir">${esc(c.dir)}</span>` : ""}</th>`).join("");
  const runs = (p) => `${N(p + ".n_ok")} / ${N(p + ".n_failed")} / ${N(p + ".n_killed")} / ${N(p + ".n_smoke")}`;
  const num = (p) => `<td class="n r">${N(p)}</td>`;
  const body = C.rows.length ? C.rows.map((r, i) => { const p = `cost.rows.${i}`; return `<tr><td><span class="vbadge">${N(p + ".experiment")}</span></td><td>${N(p + ".variant")}</td><td><span class="sm">${N(p + ".gpu_type")}</span></td>${num(p + ".gpu_hours")}${num(p + ".target_tokens")}${num(p + ".editor_tokens")}${num(p + ".editor_flops")}${num(p + ".wall_clock_s")}<td class="n r">${runs(p)}</td></tr>`; }).join("")
    : `<tr><td colspan="9">${esc(Rz.none)}</td></tr>`;
  const tot = `<tr style="font-weight:800"><td colspan="3">${esc(Rz.total)}</td>${num("cost.total.gpu_hours")}${num("cost.total.target_tokens")}${num("cost.total.editor_tokens")}${num("cost.total.editor_flops")}${num("cost.total.wall_clock_s")}<td class="n r">${runs("cost.total")}</td></tr>`;
  const dash = `<td class="n r"><span class="sm">–</span></td>`;
  const pre = X.pre10.present ? `<tr><td colspan="2">${esc(Rz.pre10)}</td><td><span class="sm">${N("pre10.gpu_types")}</span></td>${num("pre10.gpu_hours")}${dash}${dash}${dash}${dash}<td class="n r">${runs("pre10")}</td></tr>` : "";
  const notes = (Rz.notes || []).filter(Boolean);
  return card(Rz.h2, `<div class="tw"><table class="cmp" id="res"><thead><tr>${head}</tr></thead><tbody>${body}${tot}${pre}</tbody></table></div>${notes.length ? `<ul class="notes">${notes.map((x) => `<li>${x}</li>`).join("")}</ul>` : ""}`, Rz.sub);
}

/* ---------- 용어 풀이 ---------- */
function tabWords() { const W = V.words; return card(W.h2, `<dl class="gl">${W.items.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`, W.sub); }

/* ---------- tabs ---------- */
const TABS = [["ov", tabOv], ["r10", tabR10], ["r11", tabR11], ["cmp", tabCmp], ["now", tabNow], ["res", tabRes], ["words", tabWords]];
function show(id) {
  const t = TABS.find((x) => x[0] === id) || TABS[0];
  $("#tabs").innerHTML = TABS.map((x) => `<button type="button" role="tab" data-t="${x[0]}" aria-selected="${x[0] === t[0]}" class="${x[0] === t[0] ? "on" : ""}">${esc(V.tabs[x[0]])}</button>`).join("");
  $("#panes").innerHTML = t[1]();
}
$("#tabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-t]"); if (!b) return; show(b.dataset.t); try { history.replaceState(null, "", "#" + b.dataset.t); } catch (_) {} });
window.addEventListener("hashchange", () => show(location.hash.slice(1)));
const H = T.header, w = X.watch.state;
$("#hp").innerHTML = V.head + (X.counts.n_running > 0 ? ` · <span id="p-run">도는 실행 ${N("counts.n_running")}개</span>` : "")
  + (w === "ok" ? ` · 자동 갱신 마지막 확인 ${N("watch.last")}` : ` · <span class="chip no" id="p-watch">${w === "stale" ? H.watch_stale : H.watch_missing}</span>`);
show(location.hash.slice(1));
"""

PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{title}</title>
{font}
<style>{css}</style>
<style>{extra}</style>
</head><body>
<div class="wrap">
  <header><div><h1>{title}</h1><p id="hp"></p></div></header>
  {asks}
  <nav class="tabs" id="tabs" role="tablist" aria-label="{title}"></nav>
  <div id="panes"></div>
</div>
<script>
const D = {D};
{js}
</script>
</body></html>
"""


ASKS_JS = r"""
(function(){
  const box = document.getElementById("asks");
  const live = location.protocol === "http:" || location.protocol === "https:";   // the file:// check run has no server
  function draw(d) {
    const items = (d && d.open) || [];
    box.innerHTML = "";
    if (!items.length) { box.hidden = true; return; }
    box.hidden = false;
    const h = document.createElement("div"); h.style.cssText = "font-weight:800;font-size:16px"; h.textContent = "답이 필요한 요청 " + items.length + "개";
    box.appendChild(h);
    const ul = document.createElement("ul");
    for (const i of items) { const li = document.createElement("li"); li.textContent = (i.title ? i.title + ". " : "") + i.ask; ul.appendChild(li); }
    box.appendChild(ul);
  }
  function load() { if (!live) return; fetch("api/requests", {cache: "no-store"}).then((r) => r.ok ? r.json() : null).then((d) => { if (d) draw(d); }).catch(() => {}); }
  draw(window.ASKS0);
  load();
  setInterval(load, 30000);
  // reload by itself when a new build is published; keep the scroll position
  let ver = null;
  try { const y = sessionStorage.getItem("wsp_scroll"); if (y) { sessionStorage.removeItem("wsp_scroll"); setTimeout(() => window.scrollTo(0, +y), 50); } } catch (_) {}
  function check() {
    if (!live) return;
    fetch("api/version", {cache: "no-store"}).then((r) => r.ok ? r.json() : null).then((j) => {
      if (!j || !j.v) return;
      if (ver === null) { ver = j.v; return; }
      if (j.v !== ver) { try { sessionStorage.setItem("wsp_scroll", String(window.scrollY)); } catch (_) {} location.reload(); }
    }).catch(() => {});
  }
  check();
  setInterval(check, 10000);
})();
"""


def asks_box(root):
    """Open requests (1.0/ops/requests.yaml), shown as a box at the top only when there are any; the live list is read
    from the local server (1.0/ops/dash_server.py, /api/requests) on load and every 30 s."""
    p = root / "ops" / "requests.yaml"
    try:
        items = (yaml.safe_load(p.read_text()) or {}).get("open") or []
    except FileNotFoundError:
        items = []
    items = [i for i in items if isinstance(i, dict) and i.get("ask")]
    init = json.dumps({"open": items}, ensure_ascii=False).replace("</", "<\\/")
    return ('<section id="asks" hidden style="background:var(--bad-bg);border:1px solid var(--bad);border-radius:12px;'
            'padding:14px 18px;margin:0 0 18px;color:var(--ink)"></section>'
            f'<script>window.ASKS0 = {init};</script><script>{ASKS_JS}</script>')


def render(root):
    dash = root / "dashboard"
    data = json.loads((dash / "data.json").read_text())
    text = yaml.safe_load((HERE / "text.yaml").read_text())
    F = flatten(data, "", {}, skip=("sessions", "diagnostics"))
    T = resolve(text, data, {})
    D = {"data": data, "F": F, "T": T, "TK": {"names": TASK_KO, "cf": CF_REL}}
    blob = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    h = text["header"]
    page = PAGE.format(title=html.escape(h["title"]), font=FONT, css=CSS_REF, extra=CSS_EXTRA, D=blob, js=JS, asks=asks_box(root))
    out = dash / "out" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".html.tmp")
    tmp.write_text(page)
    tmp.replace(out)
    print(f"out/index.html: {len(page):,} bytes, {len(F)} values")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent), help="the 1.0/ folder (default: this repo's)")
    render(Path(ap.parse_args().root).resolve())


if __name__ == "__main__":
    sys.exit(main())
