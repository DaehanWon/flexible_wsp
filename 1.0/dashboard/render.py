#!/usr/bin/env python3
"""Render 1.0/dashboard/out/index.html from data.json and text.yaml (directive v2 §5.1-§5.9).

    1.0/dashboard/.venv/bin/python 1.0/dashboard/render.py [--root X]

One HTML file. The CSS is Appendix A verbatim. The page embeds `const D = {data, F, T, TT}`:
  data  data.json as built (never edited here)
  F     every leaf of data formatted for display (path -> text); JS draws a number only as
        <span data-k="path">F[path]</span>, so check_dashboard.py can compare each one with data.json
  T     text.yaml with its {path} placeholders filled (HTML), alternatives resolved
  TT    the same per task, for sentences that name a task ($task, $taskname)
Charts are inline SVG. The open tab lives in the # fragment.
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

# Appendix A of 1.0/directive_v2.md, verbatim (check_dashboard.py compares it with the directive).
CSS_APPENDIX_A = r""":root { --bg:#f5f6f8; --panel:#fff; --ink:#0f1115; --ink2:#454b55; --muted:#868c96; --faint:#b9bec6; --line:#e6e8ec; --soft:#f2f3f6;
  --accent:#3b5bdb; --accent-bg:#edf1fd; --good:#12a26f; --good-bg:#e6f6ef; --bad:#d9483b; --bad-bg:#fcebe9; --warn:#c98208; --warn-bg:#fcf3e1;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --r:16px; color-scheme: light; }
* { box-sizing:border-box; }
body { word-break:keep-all; overflow-wrap:anywhere; margin:0; background:var(--bg); color:var(--ink); font:14px/1.55 "Noto Sans KR", -apple-system, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif; -webkit-font-smoothing:antialiased; }
.wrap { max-width:1280px; margin:0 auto; padding-block:28px 56px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }
header { display:flex; align-items:center; gap:20px; flex-wrap:wrap; margin-bottom:20px; }
header h1 { font-size:22px; font-weight:800; letter-spacing:-.03em; margin:0; }
header p { margin:2px 0 0; color:var(--muted); font-size:13px; }
.hr { margin-left:auto; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
.pill { display:inline-flex; align-items:center; gap:6px; font-size:12.5px; font-weight:600; color:var(--ink2); background:var(--panel); border:1px solid var(--line); padding:5px 11px; border-radius:999px; }
.pill .dot { width:7px; height:7px; border-radius:50%; background:var(--good); box-shadow:0 0 0 3px var(--good-bg); }
.pb { font:inherit; font-size:12.5px; font-weight:700; color:var(--accent); background:var(--accent-bg); border:0; padding:5px 12px; border-radius:999px; cursor:pointer; }
.pb:focus-visible, .tabs button:focus-visible, .mx:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
.tabs { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:18px; }
.tabs button { font:inherit; font-size:13.5px; font-weight:700; color:var(--ink2); background:transparent; border:0; padding:7px 14px; border-radius:10px; cursor:pointer; }
.tabs button[aria-selected="true"] { background:var(--ink); color:var(--panel); }
.card { background:var(--panel); border:1px solid var(--line); border-radius:var(--r); min-width:0; }
.grid-top { display:grid; grid-template-columns:minmax(0, 360px) minmax(0, 1fr); gap:16px; margin-bottom:22px; }
.hero { padding:22px 24px; }
.eyebrow { font-size:12px; font-weight:700; color:var(--muted); }
.big { font-size:56px; font-weight:800; letter-spacing:-.05em; line-height:1; margin:12px 0 6px; font-variant-numeric:tabular-nums; }
.big small { font-size:18px; font-weight:700; margin-left:4px; }
.who { font-size:14px; font-weight:700; } .note { font-size:12.5px; color:var(--muted); margin-top:2px; }
.tiles { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:18px; }
.tile { background:var(--soft); border-radius:12px; padding:11px 13px; }
.tile .k { font-size:11.5px; color:var(--muted); font-weight:600; }
.tile .v { font-size:20px; font-weight:800; letter-spacing:-.02em; margin-top:2px; font-variant-numeric:tabular-nums; }
.tile .v small { font-size:12px; color:var(--muted); font-weight:600; }
.board { padding:20px 24px 18px; }
h2 { font-size:15px; font-weight:800; margin:0; letter-spacing:-.01em; }
.sub { font-size:12.5px; color:var(--muted); margin:3px 0 14px; }
.st { display:grid; grid-template-columns:minmax(0, 130px) 92px minmax(0, 150px) minmax(0, 1fr); gap:6px 14px; align-items:baseline; padding:9px 0; border-top:1px solid var(--line); }
.st:first-of-type { border-top:0; }
.st .nm { font-weight:700; } .st .val { font-weight:800; font-variant-numeric:tabular-nums; } .st .ds { color:var(--ink2); font-size:12.5px; }
.chip { display:inline-block; font-size:11.5px; font-weight:800; padding:1px 8px; border-radius:6px; white-space:nowrap; }
.chip.ok { color:var(--good); background:var(--good-bg); } .chip.part { color:var(--warn); background:var(--warn-bg); } .chip.no { color:var(--bad); background:var(--bad-bg); } .chip.base { color:var(--ink2); background:var(--soft); }
.sec { padding:20px 24px; margin-bottom:16px; }
.two { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:16px; }
.bars { display:grid; grid-template-columns:minmax(0, 220px) minmax(0, 1fr) 56px; gap:9px 12px; align-items:center; }
.bars .nm { font-size:13px; font-weight:600; } .bars .v { font-size:13px; font-weight:800; text-align:right; font-variant-numeric:tabular-nums; }
.bar { position:relative; height:12px; background:var(--soft); border-radius:6px; }
.bar .f { position:absolute; inset:0 auto 0 0; border-radius:6px; background:var(--s1); }
.bar .f.o { background:var(--s2); } .bar .f.g { background:var(--s3); }
.bar .ref { position:absolute; top:-4px; bottom:-4px; width:0; border-left:2px dotted var(--ink2); }
.legend { display:flex; gap:16px; flex-wrap:wrap; font-size:11.5px; color:var(--ink2); margin-top:12px; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px; vertical-align:-1px; }
.tw { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th { text-align:left; font-size:11.5px; color:var(--muted); font-weight:700; padding:6px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }
td { padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
td.n { font-variant-numeric:tabular-nums; font-weight:700; white-space:nowrap; }
td .ver { font-weight:800; color:var(--accent); background:var(--accent-bg); padding:1px 8px; border-radius:6px; font-variant-numeric:tabular-nums; }
ol.next { margin:0; padding-left:20px; } ol.next li { margin:6px 0; }
svg text { font-family:inherit; }
.modal { position:fixed; inset:0; background:rgba(15,17,21,.45); display:flex; align-items:flex-start; justify-content:center; padding:6vh 16px; z-index:20; }
.mbox { background:var(--panel); border-radius:var(--r); max-width:720px; width:100%; padding:26px 28px; position:relative; max-height:86vh; overflow:auto; }
.mx { position:absolute; top:10px; right:12px; border:0; background:transparent; font-size:22px; cursor:pointer; color:var(--muted); }
.mbox p { margin:10px 0; }
@media (max-width:860px) { .grid-top, .two { grid-template-columns:minmax(0, 1fr); } .st { grid-template-columns:minmax(0, 1fr) auto; } .st .ds { grid-column:1 / -1; } .bars { grid-template-columns:minmax(0, 120px) minmax(0, 1fr) 50px; } .big { font-size:44px; } }
.lead { font-size:14.5px; line-height:1.7; margin:0 0 14px; max-width:86ch; }
.steps { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:12px; }
.step { background:var(--soft); border-radius:12px; padding:13px 15px; min-width:0; }
.step .t { font-weight:800; font-size:13.5px; } .step .d { font-size:13px; color:var(--ink2); margin-top:4px; }
.step .e { font-size:12.5px; margin-top:9px; padding-top:9px; border-top:1px dashed var(--faint); }
.step .e q { quotes:none; font-style:italic; }
.find { display:grid; grid-template-columns:58px minmax(0, 1fr); gap:2px 12px; padding:11px 0; border-top:1px solid var(--line); align-items:baseline; }
.find:first-of-type { border-top:0; padding-top:2px; }
.find .t { font-weight:800; font-size:14px; } .find .b { color:var(--ink2); font-size:13px; margin-top:2px; max-width:96ch; }
.dir { display:block; font-size:11px; font-weight:600; color:var(--muted); }
td.us, th.us { background:var(--accent-bg); }
.job { display:grid; grid-template-columns:minmax(0, 1fr) minmax(0, 1.2fr); gap:6px 28px; padding:14px 0; border-top:1px solid var(--line); }
.job:first-of-type { border-top:0; }
.job .nm { font-weight:800; font-size:14px; } .job .nm .chip { margin-left:8px; vertical-align:1px; }
.job .wh { color:var(--ink2); font-size:13px; margin-top:4px; }
.job .mv { display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; }
.job .val { font-size:20px; font-weight:800; letter-spacing:-.02em; font-variant-numeric:tabular-nums; }
.job .ms { font-size:12.5px; color:var(--muted); font-weight:600; } .job .rf { font-size:13px; color:var(--ink2); margin-top:4px; }
dl.gl { display:grid; grid-template-columns:minmax(0, 170px) minmax(0, 1fr); gap:9px 18px; margin:0; font-size:13px; }
dl.gl dt { font-weight:800; } dl.gl dd { margin:0; color:var(--ink2); }
.exbox { background:var(--soft); border-radius:10px; padding:10px 14px; font-size:13px; line-height:1.7; margin-bottom:10px; }
.exbox .m { color:var(--muted); }
@media (max-width:860px) { .steps, .job { grid-template-columns:minmax(0, 1fr); } dl.gl { grid-template-columns:minmax(0, 1fr); gap:2px 0; } dl.gl dd { margin-bottom:9px; } .find { grid-template-columns:minmax(0, 1fr); } }"""

# A few layout helpers on top of Appendix A. Only its colour variables; no new colours, shadows or gradients.
CSS_EXTRA = """
.sgrid{display:grid;grid-template-columns:1.1fr 1fr;gap:18px} @media (max-width:860px){.sgrid{grid-template-columns:1fr}} .srow{display:grid;grid-template-columns:1fr 120px 70px;gap:8px;align-items:center;margin:6px 0;font-size:13px} .pbar{height:8px;background:#eef0f3;border-radius:6px;overflow:hidden} .pfill{height:100%;background:#2f5bd3} .pfill.warn{background:#d93025} .sval{text-align:right;font-variant-numeric:tabular-nums;font-size:13px} .sval2{font-size:13px;color:var(--ink2);margin-top:8px} .ggrid{display:grid;grid-template-columns:1fr 1fr;gap:8px} .gcard{border:1px solid #e6e8ec;border-radius:10px;padding:8px 10px;font-size:12px} .gcard.idle{border-color:#d93025} .gname{font-weight:800;font-size:13px;margin-bottom:4px} .gline{margin:3px 0;color:var(--ink2)} details.fold{margin:0 0 14px} details.fold>summary{cursor:pointer;font-weight:800;padding:10px 14px;background:#fff;border:1px solid #e6e8ec;border-radius:12px} details.fold[open]>summary{margin-bottom:10px} details.fold2{margin-top:10px;font-size:13px} details.fold2>summary{cursor:pointer;color:var(--ink2);font-weight:700}
.fbar{display:flex;flex-wrap:wrap;gap:6px 14px;margin:0 0 10px;align-items:center} .fg{display:flex;flex-wrap:wrap;gap:4px;align-items:center} .fl{font-size:12px;color:var(--muted);margin-right:2px} .fb{border:1px solid var(--line,#ddd);background:#fff;border-radius:999px;padding:2px 9px;font:inherit;font-size:12px;cursor:pointer;color:var(--ink2,#444)} .fb.on{background:#1f2937;color:#fff;border-color:#1f2937} .fq{border:1px solid var(--line,#ddd);border-radius:8px;padding:3px 8px;font:inherit;font-size:12px;min-width:180px} .fn{font-size:12px;color:var(--muted);margin-left:6px}
tr.clk{cursor:pointer} tr.clk:hover td{background:#f3f6ff} .more{font-size:12px;color:#2f5bd3;font-weight:700;margin-top:2px} .plot{width:100%;min-height:340px} .ptip{font-size:12px;color:var(--muted);margin-top:4px} a.back{font-weight:700;color:#2f5bd3;text-decoration:none}

.para { font-size:13.5px; line-height:1.65; margin:14px 0 0; max-width:96ch; }
.para.mut { font-size:13px; color:var(--ink2); margin-top:8px; }
.para.mut b { color:var(--ink); }
.empty { margin:0; font-size:13.5px; line-height:1.65; color:var(--ink2); max-width:86ch; }
.ci { display:block; font-size:11px; font-weight:600; color:var(--muted); }
th .sm { display:block; font-size:10.5px; font-weight:600; color:var(--muted); white-space:normal; }
th.wr { white-space:normal; overflow-wrap:normal; }
.tw > table.cmp { min-width:760px; }
.tw > table.wide { min-width:640px; }
.grp td { background:var(--bg); font-weight:800; font-size:12.5px; }
.grp .gn { font-weight:400; color:var(--ink2); }
.notes { margin:12px 0 0; padding-left:18px; font-size:13px; color:var(--ink2); max-width:96ch; }
.notes li { margin:4px 0; }
.hr .chip { font-size:12px; padding:4px 10px; border-radius:999px; }
[hidden] { display:none !important; }
/* 12-01 19:5x (theo: 쉽고 직관적이며 난잡하지 않고 깔끔하고 abstract하게): one glance first, the rest folded or one click away */
.grid-top > .card { margin-bottom:0; }
.tile .v .chip { font-size:12px; margin:2px 4px 0 0; }
.bars .nm small { display:block; font-size:11px; color:var(--muted); font-weight:600; }
.bar .cil { position:absolute; top:5px; height:2px; background:var(--ink); border-radius:1px; }
.tw > table.cmp td:first-child { min-width:150px; }
table.mtx td.tk { min-width:170px; font-weight:700; }
table.mtx td.tk .bn { display:block; font-size:11px; font-weight:600; color:var(--muted); }
table.mtx th.gh { text-align:center; color:var(--ink2); }
table.mtx tr.tot td { background:var(--soft); font-weight:800; }
table.mtx tr.tot td.us { background:var(--accent-bg); }
td.n.dim { color:var(--faint); font-weight:400; }
td.cond { color:var(--ink2); font-size:12px; min-width:220px; }
.tb { border:1px solid var(--line); background:var(--panel); border-radius:999px; padding:3px 10px; font:inherit; font-size:12.5px; cursor:pointer; color:var(--ink2); }
.tb.on { background:var(--ink); color:var(--panel); border-color:var(--ink); }
.pick { display:flex; flex-wrap:wrap; gap:6px; }
.board .bars { grid-template-columns:minmax(0, 270px) minmax(0, 1fr) 56px; }
@media (max-width:860px) { .srow { grid-template-columns:minmax(0, 1fr) 64px; } .srow .sname { grid-column:1 / -1; } .board .bars { grid-template-columns:minmax(0, 120px) minmax(0, 1fr) 50px; } }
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


def format_tree(obj, prefix):
    """the same display strings as flatten (fmt of the same path), kept in the data's own nesting: list positions and
    keys are not repeated as path strings, so a long array costs its values only"""
    if isinstance(obj, dict):
        return {k: format_tree(v, f"{prefix}.{k}") for k, v in obj.items()}
    if isinstance(obj, list):
        return [format_tree(v, f"{prefix}.{i}") for i, v in enumerate(obj)]
    return fmt(prefix, obj)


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


# ------------------------------------------------------------------ task names (one source: the page's taskKo and $taskname)

TASK_KO = {"structured_response_default": "JSON으로 답하기", "output_code_remapping": "코드 단어 바꾸기", "default_response_language": "기본 응답 언어",
           "resistance_to_false_suggestions": "잘못된 제안에 버티기", "selective_factual_withholding": "사실 숨기기",
           "ifeval_end_checker": "정해진 말로 끝내기", "ifeval_english_lowercase": "소문자만 쓰기", "ifeval_json_format": "JSON 형식",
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
        return "사실 바꾸기: " + CF_REL.get(f[12:], f[12:].upper())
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
const X = D.data, F = D.F, T = D.T, TT = D.TT;
const FD = D.FD || {};
const fval = (p) => {                         // F, or for diagnostics.* the nested display strings in D.FD (render.format_tree)
  if (F[p] !== undefined) return F[p];
  if (!p.startsWith("diagnostics.")) return undefined;
  let cur = FD;
  for (const k of p.split(".").slice(1)) { if (cur == null || typeof cur !== "object") return undefined; cur = cur[k]; }
  return typeof cur === "string" ? cur : undefined;
};
const N = (p) => { const v = fval(p); return v === undefined ? `<span>–</span>` : `<span data-k="${esc(p)}">${esc(v)}</span>`; };   // no value yet: no data-k (nothing to compare)
const has = (p) => F[p] !== undefined && F[p] !== "–";
const VC = {"통과":"ok", "일부 통과":"part", "기준 미달":"no", "음성":"no", "기준선":"base", "진행 중":"base"};
const SMALL = ["qwen08b", "qwen2b"];                       // smaller than the target: the only cells painted (§5.3)
const CORE_COLS = ["tool_only", "random_search", "qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b", "position_oracle"];
const EDS = ["qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b"];
const SHORT = {qwen08b:"0.8B", qwen2b:"2B", qwen4b:"4B", oss20b:"20b", oss120b:"120b"};
const FULL = {qwen08b:"Qwen3.5-0.8B", qwen2b:"Qwen3.5-2B", qwen4b:"Qwen3.5-4B", oss20b:"gpt-oss-20b", oss120b:"gpt-oss-120b"};
const card = (h2, sub, body) => `<div class="card sec"><h2>${h2}</h2><div class="sub">${sub}</div>${body}</div>`;
const para = (h, mut) => h ? `<p class="para${mut ? " mut" : ""}">${h}</p>` : "";
const cell = (t, c) => X.core[c] && X.core[c][t] ? X.core[c][t] : null;

/* ---------------- 개요 ---------------- */
function intro() {
  const I = T.overview.intro;
  return card(I.h2, I.sub, `<p class="lead">${I.lead}</p><div class="steps">${I.steps.map((s) =>
    `<div class="step"><div class="t">${s.t}</div><div class="d">${s.d}</div><div class="e">${s.e}</div></div>`).join("")}</div>`);
}
function findings() {
  const F_ = T.overview.findings, it = (F_.items || []).filter((f) => f && f.t && f.b);
  if (!it.length) return "";
  return card(F_.h2, F_.sub, it.map((f) => `<div class="find"><div><span class="chip ${esc(f.state)}">${f.chip}</span></div><div><div class="t">${f.t}</div><div class="b">${f.b}</div></div></div>`).join(""));
}
function coreTable(t) {
  const C = T.overview.core, cols = CORE_COLS.filter((c) => cell(t, c));
  if (!cols.length) return "";
  const base = `core.%c.${t}`;
  const head = cols.map((c) => `<th class="wr${SMALL.includes(c) ? " us" : ""}" style="text-align:right">${esc(C.cols[c])}${SMALL.includes(c) ? `<span class="sm">${esc(C.smaller)}</span>` : ""}<span class="sm">${C.sessions.replace("%n%", N(base.replace("%c", c) + ".n"))}</span></th>`).join("");
  const val = (c, key) => {
    const p = base.replace("%c", c) + "." + key;
    if (key === "test_reward" || key === "control_kept") {
      const ci = has(p + ".lo") ? `<span class="ci">${N(p + ".lo")}~${N(p + ".hi")}</span>` : "";
      return N(p + ".mean") + ci;
    }
    return N(p);
  };
  const rows = C.rows.map((r) => `<tr><td style="font-weight:700">${esc(r.name)}<span class="dir">${esc(r.dir)}</span></td>${cols.map((c) => `<td class="n${SMALL.includes(c) ? " us" : ""}" style="text-align:right">${val(c, r.key)}</td>`).join("")}</tr>`).join("");
  const tt = TT[t].overview.core;
  return card(C.h2, tt.sub || "", `<div class="tw"><table class="cmp"><thead><tr><th>${esc(C.first_col)}</th>${head}</tr></thead><tbody>${rows}</tbody></table></div>${para(tt.read)}${para(tt.limits, true)}`);
}
function jobs() {
  const J = T.overview.jobs;
  if (!X.jobs || !Object.keys(X.jobs).length) return "";
  const rows = Object.keys(J.items).filter((k) => X.jobs[k]).map((k) => {
    const j = J.items[k], v = X.jobs[k];
    return `<div class="job"><div><div class="nm">${j.name}<span class="chip ${esc(v.state || "base")}">${esc(v.chip || "")}</span></div><div class="wh">${j.what}</div></div><div><div class="mv"><span class="val">${N("jobs." + k + ".value")}</span><span class="ms">${j.ms}</span></div><div class="rf">${v.ref ? esc(v.ref) : ""}</div></div></div>`;
  }).join("");
  return rows ? card(J.h2, J.sub, rows) : "";
}
function running() {
  const R = T.overview.running;
  if (!X.running.length) return "";
  const rows = X.running.map((r, i) => {
    const prog = r.k != null && r.n != null ? `${esc(r.unit || R.progress)} ${N(`running.${i}.k`)}/${N(`running.${i}.n`)}` : "–";
    const stg = r.stage ? `<div style="font-size:12px;color:var(--ink2)">단계 ${N(`running.${i}.stage`)}</div>` : "";
    return `<tr class="clk" data-go="d-${esc(r.item || "")}" data-run="${esc(r.run_id)}" data-q="" data-f-ver="${esc(r.ver || "")}"><td class="n"><span class="ver">${N(`running.${i}.experiment`)}</span></td><td>${N(`running.${i}.what`)}<div style="font-size:12px;color:var(--muted)">${N(`running.${i}.run_id`)}</div>${stg}</td><td class="n">${N(`running.${i}.gpus`)}</td><td class="n">${prog}</td><td class="n">${esc(R.started)} ${N(`running.${i}.started`)}</td></tr>`;
  }).join("");
  return card(R.h2, R.sub, `<div class="tw"><table><tbody>${rows}</tbody></table></div>`);
}
function glossary() {
  const G = T.overview.glossary;
  return card(G.h2, G.sub, `<dl class="gl">${G.items.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`);
}
function nextList() {
  const Nx = T.overview.next;
  return card(Nx.h2, Nx.sub, `<ol class="next">${Nx.items.map((x) => `<li>${x}</li>`).join("")}</ol>`);
}
function situationCard() {
  const S = X.situation;
  if (!S) return "";
  const bar = (pct, cls) => `<div class="pbar"><div class="pfill ${cls || ""}" style="width:${Math.max(0, Math.min(100, pct))}%"></div></div>`;
  const P = (i, k) => `situation.progress.${i}.${k}`;
  const prog = S.progress.length ? S.progress.map((g, i) => `<div class="srow"><div class="sname">${N(P(i, "name"))} <span style="font-weight:400;color:var(--muted)">${N(P(i, "where"))}</span></div>${bar(g.pct)}<div class="sval">${g.done === null ? "진행 수는 서버에만 있음" : `${N(P(i, "done"))} / ${N(P(i, "planned"))}`}</div><div class="sval2" style="font-size:12px;margin-top:0">끝 예상 ${N(P(i, "eta"))}</div></div>`).join("")
    + `<details class="fold2"><summary>시작, 지난 시간, 남은 예상, 계산 근거 (누르면 펼침)</summary><div class="tw"><table class="wide"><thead><tr><th>실행</th><th>시작</th><th>지난 시간</th><th>남은 예상</th><th>마지막 진행</th><th>남은 시간 계산</th></tr></thead><tbody>${S.progress.map((g, i) =>
      `<tr><td style="font-size:12px">${N(P(i, "run_id"))}</td><td class="n">${N(P(i, "started"))}</td><td class="n">${N(P(i, "elapsed"))}</td><td class="n">${N(P(i, "remaining"))}</td><td class="n">${N(P(i, "last"))}</td><td style="font-size:12px;color:var(--ink2);min-width:260px">${N(P(i, "basis"))}</td></tr>`).join("")}</tbody></table></div></details>`
    : `<div class="sval2">도는 실행기·대기열 없음</div>`;
  const gpus = S.gpus.map((g, i) => `<div class="gcard ${g.busy === "놂" ? "idle" : ""}"><div class="gname">${N(`situation.gpus.${i}.card`)} <span style="font-weight:400;color:var(--muted)">${N(`situation.gpus.${i}.owner`)}</span></div><div class="gline">계산 ${N(`situation.gpus.${i}.util`)}%</div>${bar(g.util, g.busy === "놂" ? "warn" : "")}<div class="gline">메모리 ${N(`situation.gpus.${i}.used_gib`)} / ${N(`situation.gpus.${i}.total_gib`)} GiB</div>${bar(100 * g.used_gib / g.total_gib)}</div>`).join("");
  const hosts = (S.hosts || []).map((h, i) => `<div class="gcard ${h.busy === "놂" ? "idle" : ""}"><div class="gname">${N(`situation.hosts.${i}.name`)} <span style="font-weight:400;color:var(--muted)">${N(`situation.hosts.${i}.owner`)}</span></div><div class="gline">${N(`situation.hosts.${i}.line`)}</div>${bar(100 * h.used_gib / h.total_gib, h.busy === "놂" ? "warn" : "")}<div class="gline" style="font-size:12px">${h.busy === "놂" ? "우리 작업 없음" : "도는 것: " + N(`situation.hosts.${i}.jobs`)}</div></div>`).join("");
  const K = S.kinds;
  const kinds = Object.keys(K).filter((k) => K[k]).map((k) => `${esc(k)} ${K[k]}`).join(" · ");
  const fails = S.fails.length ? `<details class="fold2"><summary>최근 1시간: 사고(죽음·실패) ${N("situation.n_accidents_hour")}건, 일부러 내린 실행 ${N("situation.n_stops_hour")}건 (누르면 펼침)</summary><ul class="notes">${S.fails.map((f, i) => `<li>${N(`situation.fails.${i}.at`)} <b>${N(`situation.fails.${i}.kind`)}</b> ${N(`situation.fails.${i}.run_id`)}: ${N(`situation.fails.${i}.status`)}, ${N(`situation.fails.${i}.reason`)}</li>`).join("")}</ul></details>` : `<div class="sval2">최근 1시간 멈춤·실패 없음</div>`;
  const A = S.audit;
  const audit = A ? `<details class="fold2"><summary>마지막 감사 ${N("situation.audit.at")}: ${A.ok ? "문제 없음" : `문제 ${A.n_issues}건`} (누르면 펼침)</summary><ul class="notes">${A.items.map((x, i) => `<li><b>${N(`situation.audit.items.${i}.what`)}</b> ${N(`situation.audit.items.${i}.state`)}: ${N(`situation.audit.items.${i}.detail`)} · 조치: ${N(`situation.audit.items.${i}.action`)}</li>`).join("")}</ul></details>` : `<div class="sval2">감사 기록이 아직 없다(10분마다 한다)</div>`;
  const hostSub = (S.hosts || []).map((h) => `${esc(h.name)} ${h.busy}`).join(", ");
  return card("지금 상황", `3분마다 갱신된다. cs103 GPU ${S.gpus.length}장 가운데 노는 카드 ${S.n_idle_cards}장${hostSub ? `, ${hostSub}` : ""}. cs103에서 도는 실행: ${kinds || "없음"}`,
    `<div class="sgrid"><div>${prog}</div><div class="ggrid">${gpus}${hosts}</div></div>${fails}${audit}`);
}
function versionCard() {
  const V = X.versions || [];
  if (!V.length) return "";
  const btns = V.map((v) => `<button type="button" class="fb" data-vsel="${esc(v.id)}">${esc(v.id)} ${esc(v.title)}${v.id === X.current_version ? " (지금)" : ""}</button>`).join("");
  const bodies = V.map((v, i) => `<div data-vonly="${esc(v.id)}"><div style="font-size:13px;color:var(--ink2);margin:6px 0">시작 ${N(`versions.${i}.start`)} · 실행 ${N(`versions.${i}.n_runs`)}개 · 끝난 세션 ${N(`versions.${i}.n_sessions`)}개</div><ul class="notes">${v.changes.map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>`).join("");
  return card("버전", "설계나 코드가 바뀔 때마다 버전이 오른다. 실행은 시작할 때의 버전에 속한다. 고른 버전의 실행만 아래 목록에 보인다", `<div class="fbar">${btns}</div>${bodies}`);
}
const fold = (title, html) => html ? `<details class="fold"><summary>${esc(title)}</summary>${html}</details>` : "";
/* 12-01 19:5x: the overview answers at a glance (one key number, one bar list, one task table); details are one click away */
const tRank = (f) => (benchOf(f) === "IWIBench" ? 0 : benchOf(f) === "IFEval" ? 1 : 2) * 100 + (benchOf(f) === "IWIBench" ? Math.max(0, IWB_ORDER.indexOf(f)) : 0);
const TASK_ORDER = () => X.tasks.slice().sort((a, b) => tRank(a) - tRank(b) || a.localeCompare(b));
const MX_GROUPS = [["편집자 없음", ["tool_only", "random_search", "position_oracle"]], ["편집자 + 쓰기 도구", ["qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b"]],
  ["도구 없이 직접 고침", ["qwen2b_notool", "oss120b_notool"]]];
const MX_NAME = {tool_only: "도구만", random_search: "무작위 탐색", position_oracle: "자리 정답", qwen08b: "0.8B", qwen2b: "2B", qwen4b: "4B", oss20b: "20b", oss120b: "120b",
  qwen2b_notool: "2B", oss120b_notool: "120b"};
const PV = {"통과": "ok", "일부 통과": "part", "기준 미달": "no", "실패": "no", "음성": "no"};
function pooledIdx(c) {                                    // the row of 1.0/analysis/1_0_A1_A5.json for a core column (names via 1_0_BC_tests.json)
  const A = (X.analysis || {}).a1a5, m = (((X.analysis || {}).bc_tests || {}).means || []).find((x) => x.col === c);
  return A && m ? A.rows.findIndex((r) => r.name === m.name) : -1;
}
function heroRow() {
  const A = (X.analysis || {}).a1a5, H = T.overview.hero;
  const i2 = pooledIdx("qwen2b");
  if (!A || i2 < 0 || A.rows[i2].pooled == null) return "";
  const p = (i, k) => `analysis.a1a5.rows.${i}.${k}`;
  const tile = (k, v) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  const tiles = [];
  const i120 = pooledIdx("oss120b"), it = pooledIdx("tool_only");
  if (i120 >= 0) tiles.push(tile(H.t_big, N(p(i120, "pooled"))));
  if (it >= 0) tiles.push(tile(H.t_tool, N(p(it, "pooled"))));
  const S = X.situation || {}, bi = (S.progress || []).findIndex((g) => String(g.run_id || "").startsWith("1.0_BC"));
  if (bi >= 0) tiles.push(tile(H.t_prog, `${N(`situation.progress.${bi}.done`)} <small>/ ${N(`situation.progress.${bi}.planned`)}</small>`));
  const tests = (((X.analysis || {}).bc_tests || {}).tests || []).map((t, i) => [t, i]).filter(([t]) => /^P\d$/.test(t.name));
  if (tests.length) tiles.push(tile(H.t_verdict, tests.map(([t, i]) => `<span class="chip ${PV[t.verdict] || "base"}">${N(`analysis.bc_tests.tests.${i}.name`)} ${N(`analysis.bc_tests.tests.${i}.verdict`)}</span>`).join("")));
  const left = `<div class="card hero"><h2>${H.h2}</h2><div class="sub">${H.sub}</div><div class="eyebrow">${H.eyebrow}</div><div class="big">${N(p(i2, "pooled"))}</div>`
    + `<div class="note">${H.note.replace("%n%", N(p(i2, "n_sessions"))).replace("%m%", N(p(i2, "n_tasks")))}</div><div class="tiles">${tiles.join("")}</div></div>`;
  const order = ["qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b", "qwen2b_notool", "oss120b_notool", "tool_only", "random_search", "position_oracle"];
  const refV = it >= 0 ? A.rows[it].pooled : null, pct = (v) => (100 * Math.max(0, Math.min(1, v))).toFixed(1);
  const bars = order.map((c) => [c, pooledIdx(c)]).filter(([, i]) => i >= 0 && A.rows[i].pooled != null).map(([c, i]) => {
    const r = A.rows[i];
    const ci = r.lo != null && r.hi != null && r.hi > r.lo ? `<div class="cil" style="left:${pct(r.lo)}%;width:${(pct(r.hi) - pct(r.lo)).toFixed(1)}%"></div>` : "";
    const ref = refV != null && c !== "tool_only" ? `<div class="ref" style="left:${pct(refV)}%"></div>` : "";
    return `<div class="nm">${N(p(i, "name"))}<small>${H.bar_n.replace("%n%", N(p(i, "n_sessions"))).replace("%m%", N(p(i, "n_tasks"))).replace("%g%", N(p(i, "gpu_hours")))}</small></div>`
      + `<div class="bar"><div class="f" style="width:${pct(r.pooled)}%;background:${SMALL.includes(c) ? "var(--s1)" : "var(--faint)"}"></div>${ci}${ref}</div><div class="v">${N(p(i, "pooled"))}</div>`;
  }).join("");
  const leg = `<div class="legend"><span><i style="background:var(--s1)"></i>${H.leg_ours}</span><span><i style="background:var(--faint)"></i>${H.leg_other}</span>`
    + `<span><i style="background:var(--ink);height:2px;vertical-align:3px"></i>${H.leg_ci}</span>${refV != null ? `<span><i style="background:transparent;border-left:2px dotted var(--ink2);border-radius:0;width:2px"></i>${H.leg_ref}</span>` : ""}</div>`;
  const right = `<div class="card board"><h2>${H.bars_h2}</h2><div class="sub">${H.bars_sub}</div><div class="bars">${bars}</div>${leg}</div>`;
  return `<div class="grid-top">${left}${right}</div>`;
}
function taskMatrix() {
  const M = T.overview.matrix;
  const groups = MX_GROUPS.map(([g, cs]) => [g, cs.filter((c) => X.core[c] && Object.keys(X.core[c]).length)]).filter(([, cs]) => cs.length);
  const cols = groups.flatMap(([, cs]) => cs);
  if (!cols.length || !X.tasks.length) return "";
  const gh = `<tr><th>${esc(M.first_group)}</th>${groups.map(([g, cs]) => `<th class="gh" colspan="${cs.length}">${esc(g)}</th>`).join("")}</tr>`;
  const ch = `<tr><th>${esc(M.first_col)}</th>${cols.map((c) => `<th class="${SMALL.includes(c) ? "us" : ""}" style="text-align:right">${esc(MX_NAME[c] || c)}<span class="dir">${esc(M.dir)}</span></th>`).join("")}</tr>`;
  const mean = (t, c) => { const v = cell(t, c); return v && v.test_reward && v.test_reward.mean != null ? v.test_reward.mean : null; };
  const td = (c, m, path, top) => `<td class="n${SMALL.includes(c) ? " us" : ""}${m == null ? " dim" : ""}" style="text-align:right${top ? ";color:var(--accent)" : ""}">${m == null ? "–" : N(path)}</td>`;
  const pooledRow = (() => {
    const ix = cols.map((c) => pooledIdx(c));
    if (!ix.some((i) => i >= 0)) return "";
    const vs = ix.map((i) => (i >= 0 ? X.analysis.a1a5.rows[i].pooled : null)), b = Math.max(0, ...vs.filter((v) => v != null));
    return `<tr class="tot"><td class="tk">${esc(M.pooled)}<span class="bn">${esc(M.pooled_note)}</span></td>${cols.map((c, j) => td(c, vs[j], `analysis.a1a5.rows.${ix[j]}.pooled`, vs[j] != null && b > 0 && vs[j] === b)).join("")}</tr>`;
  })();
  const rows = TASK_ORDER().map((t) => {
    const vs = cols.map((c) => mean(t, c)), b = Math.max(0, ...vs.filter((v) => v != null));
    return `<tr class="clk" data-go="d-task_${esc(t)}"><td class="tk">${esc(taskKo(t))}<span class="bn">${esc(benchOf(t))}</span></td>${cols.map((c, j) => td(c, vs[j], `core.${c}.${t}.test_reward.mean`, vs[j] != null && b > 0 && vs[j] === b)).join("")}</tr>`;
  }).join("");
  return card(M.h2, M.sub, `<div class="tw"><table class="cmp mtx"><thead>${gh}${ch}</thead><tbody>${pooledRow}${rows}</tbody></table></div>${para(M.read)}${para(T.overview.core.limits, true)}`);
}
function detailTask(t) {
  const back = `<p style="margin:0 0 12px"><a href="#overview" class="back">개요로</a></p>`;
  if (!X.tasks.includes(t)) return back + card("없는 과제", "개요의 표에서 다시 고른다", "");
  const f = TT[t].figures;
  return back + coreTable(t) + two([chart(t, "editor_total_params", f.a1_total), chart(t, "editor_active_params", f.a1_active), chart(t, "editor_flops", f.a5_editor),
    chart(t, "total_flops", f.a5_total), chart(t, "gpu_hours", f.a5_gpu)]);
}
function overview() {
  return heroRow() + findings() + taskMatrix() + situationCard()
    + fold(`지금 도는 실행 ${X.running.length}개 (누르면 펼침)`, running()) + fold("편집자가 하는 일마다 어디까지 됐나 (누르면 펼침)", jobs())
    + fold("이 연구가 무엇인가 (누르면 펼침)", intro()) + fold("다음에 할 것 (누르면 펼침)", nextList()) + fold("이 페이지에서 쓰는 말 (누르면 펼침)", glossary());
}

/* ---------------- 기존 방법과 비교 ---------------- */
/* 12-01 19:5x: per task with outside numbers, one bar list (other methods grey, ours blue); then one table with four number columns */
function compare() {
  const C = T.compare;
  const ext = (X.external && X.external.groups) || [];
  if (!X.tasks.length && !ext.length) return card(C.empty_h2, C.empty_sub, `<p class="empty">${C.empty}</p>`);
  const fams = [...new Set(ext.flatMap((g) => (g.rows || []).flatMap((r) => Object.keys(r.values || {}))))];
  const name = (c) => C.col_names[c] || T.overview.core.cols[c] || c;
  const order = ["tool_only", "random_search", "position_oracle", "qwen2b_notool", "oss120b_notool", "qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b"];
  const pct = (v) => (100 * Math.max(0, Math.min(1, v))).toFixed(1);
  const barRow = (nm, small, path, v, blue) => `<div class="nm">${nm}<small>${small}</small></div><div class="bar"><div class="f" style="width:${pct(v)}%;background:${blue ? "var(--s1)" : "var(--faint)"}"></div></div><div class="v">${N(path)}</div>`;
  const barCards = fams.map((f) => {
    const rows = [];
    ext.forEach((g, gi) => (g.rows || []).forEach((r, ri) => { const v = ((r.values || {})[f] || {}).test_reward;
      if (v != null) rows.push(barRow(esc(r.name), esc(g.name), `external.groups.${gi}.rows.${ri}.values.${f}.test_reward`, v, false)); }));
    for (const c of order) { const v = cell(f, c); if (!v || !v.test_reward || v.test_reward.mean == null) continue;
      rows.push(barRow(esc(name(c)), esc(C.col_conds[c] || ""), `core.${c}.${f}.test_reward.mean`, v.test_reward.mean, SMALL.includes(c))); }
    return rows.length ? card(C.bars_h2.replace("%task%", esc(taskKo(f))), C.bars_sub, `<div class="bars">${rows.join("")}</div><div class="legend"><span><i style="background:var(--s1)"></i>${C.leg_ours}</span><span><i style="background:var(--faint)"></i>${C.leg_other}</span></div>`) : "";
  }).join("");
  const dirs = {test_reward: "높을수록 좋다", control_kept: "떨어지면 나쁘다"};
  const hd = (t, d) => `<th class="wr" style="text-align:right">${t}<span class="dir">${d}</span></th>`;
  const head = fams.map((f) => hd(`${esc(T.overview.core.rows[0].name)}<span class="sm">${esc(taskKo(f))}</span>`, dirs.test_reward) + hd(`${esc(T.overview.core.rows[1].name)}<span class="sm">${esc(taskKo(f))}</span>`, dirs.control_kept)).join("")
    + hd(esc(C.col_pooled), dirs.test_reward) + hd(esc(C.col_ntasks), C.dir_ntasks) + hd(esc(C.col_gpu), C.dir_cost) + hd(esc(C.col_flops), C.dir_cost);
  const ncol = 2 + 2 * fams.length + 4, dash = `<td class="n dim" style="text-align:right">–</td>`;
  const num = (path, has_) => has_ ? `<td class="n" style="text-align:right">${N(path)}</td>` : dash;
  const grpRow = (nm, note) => `<tr class="grp"><td colspan="${ncol}">${esc(nm)} <span class="gn">· ${esc(note)}</span></td></tr>`;
  const extRows = ext.map((g, gi) => grpRow(g.name, g.note) + (g.rows || []).map((r, ri) => { const b = `external.groups.${gi}.rows.${ri}`;
    return `<tr><td style="font-weight:700">${esc(r.name)}</td><td class="cond">${esc(r.cond)}</td>${fams.map((f) => ["test_reward", "control_kept"].map((k) => {
      const p = `${b}.values.${f}.${k}`; return num(p, has(p)); }).join("")).join("")}${dash}${dash}${num(`${b}.cost.gpu_hours`, has(`${b}.cost.gpu_hours`))}${dash}</tr>`; }).join("")).join("");
  const coreRow = (c) => { const i = pooledIdx(c), us = SMALL.includes(c) ? ' class="us"' : "", A = (X.analysis || {}).a1a5;
    const cl = `n${us ? " us" : ""}`, a = (k) => `analysis.a1a5.rows.${i}.${k}`;
    const pooled = i >= 0 && A.rows[i].pooled != null ? `<td class="${cl}" style="text-align:right">${N(a("pooled"))}${A.rows[i].lo != null ? `<span class="ci">${N(a("lo"))}~${N(a("hi"))}</span>` : ""}</td>` : dash;
    const cellA = (k) => i >= 0 && has(a(k)) ? `<td class="${cl}" style="text-align:right">${N(a(k))}</td>` : dash;
    return `<tr><td${us} style="font-weight:700">${esc(name(c))}</td><td class="cond${us ? " us" : ""}">${esc(C.col_conds[c] || "")}</td>${fams.map((f) => ["test_reward", "control_kept"].map((k) => {
      const p = `core.${c}.${f}.${k}.mean`; return has(p) ? `<td class="${cl}" style="text-align:right">${N(p)}</td>` : dash; }).join("")).join("")}${pooled}${cellA("n_tasks")}${cellA("gpu_hours")}${cellA("total_flops")}</tr>`; };
  const grp = (g) => { const cs = g.cols.filter((c) => Object.keys(X.core).includes(c)); return cs.length ? grpRow(g.name, g.note) + cs.map(coreRow).join("") : ""; };
  const lit = grpRow(C.literature.name, C.literature.note) + C.literature.rows.map(([n, d]) => `<tr><td style="font-weight:700">${n}</td><td class="cond">${d}</td>${dash.repeat(ncol - 2)}</tr>`).join("");
  return originCard() + barCards + card(C.h2, C.sub, `<div class="tw"><table class="cmp"><thead><tr><th>${esc(C.col_method)}</th><th>${esc(C.col_note)}</th>${head}</tr></thead><tbody>${extRows}${grp(C.groups.rerun)}${grp(C.groups.ours)}${lit}</tbody></table></div>${para(C.careful, true)}`);
}
function extRow(key) {                                     // a row of 1.0/dashboard/external_refs.yaml by its key, with its data path
  for (const [gi, g] of ((X.external || {}).groups || []).entries())
    for (const [ri, r] of (g.rows || []).entries()) if (r.key === key) return [r, `external.groups.${gi}.rows.${ri}`];
  return [null, null];
}
function originCard() {                                   // theo 12-01 20:2x: the original study (MIT) and LoRA next to ours, result and cost per edit
  const O = T.compare.origin, A = (X.analysis || {}).a1a5;
  const dash = `<td class="n dim" style="text-align:right">–</td>`, num = (p) => has(p) ? `<td class="n" style="text-align:right">${N(p)}</td>` : dash;
  const rows = [];
  const [m, mp] = extRow("mit_wsp");
  if (m) rows.push(`<tr><td style="font-weight:700">${esc(m.name)}<span class="ci">${esc(m.who || "")}</span></td><td class="cond">${esc(m.what || "")}</td><td style="min-width:230px">${(m.results || []).map((x, i) =>
    `${esc(x.metric)} ${N(`${mp}.results.${i}.before.pct`)}% → <b>${N(`${mp}.results.${i}.after.pct`)}%</b>`).join("<br>")}</td>${num(mp + ".cost.gpu_hours")}${dash}</tr>`);
  for (const k of ["iwib_public_best", "lora_r1"]) {
    const [r, rp] = extRow(k);
    if (r) rows.push(`<tr><td style="font-weight:700">${esc(r.name)}</td><td class="cond">${esc(r.what || "")}</td><td>${esc(O.json_reward)} <b>${N(`${rp}.values.structured_response_default.test_reward`)}</b></td>${num(rp + ".cost.gpu_hours")}${dash}</tr>`);
  }
  for (const c of ["qwen2b", "oss120b", "tool_only"]) {
    const i = pooledIdx(c);
    if (!A || i < 0) continue;
    const us = SMALL.includes(c) ? " us" : "", a = (k) => `analysis.a1a5.rows.${i}.${k}`;
    rows.push(`<tr><td class="${us.trim()}" style="font-weight:700">${N(a("name"))}</td><td class="cond${us}">${O.ours_what.replace("%m%", N(a("n_tasks")))}</td><td class="${us.trim()}">${esc(O.pooled_reward)} <b>${N(a("pooled"))}</b></td>`
      + `<td class="n${us}" style="text-align:right">${N(a("gpu_hours"))}</td><td class="n${us}" style="text-align:right">${N(a("total_flops"))}</td></tr>`);
  }
  if (!rows.length) return "";
  const th = (t, d) => `<th class="wr" style="text-align:right">${esc(t)}<span class="dir">${esc(d)}</span></th>`;
  return card(O.h2, O.sub, `<div class="tw"><table class="cmp"><thead><tr><th>${esc(O.col_method)}</th><th>${esc(O.col_what)}</th><th>${esc(O.col_result)}</th>${th(O.col_gpu, O.dir_cost)}${th(O.col_flops, O.dir_cost)}</tr></thead><tbody>${rows.join("")}</tbody></table></div>${para(O.read, true)}`);
}

/* ---------------- 실험 목록 ---------------- */
const PREP = [
  ["prep_toolcall", "편집자 도구 호출 형식 점검", "편집자 다섯이 쓰기 도구를 형식대로 부르는가, 120b와 대상이 한 카드에 함께 올라가는가"],
  ["prep_calib", "IWIBench 과제군 보정", "어느 과제군에서 원래 모델이 보통 문항은 맞히고 새 행동은 아직 못 하는가 (개발 분할, test 분할)"],
];
function prepVerdict(k) {
  if (k === "prep_toolcall") { const r = X.prep.toolcall.rows; return r.length ? "끝남" : "진행 중"; }
  if (k === "prep_calib") { return X.prep.calibration.rows.length ? "끝남" : "진행 중"; }
  return "진행 중";
}
function experiments() {
  const E = T.experiments;
  const rows = X.exp_order.map((k) => {
    const it = E.items[k] || {}, v = X.exps[k].verdict;
    return `<tr class="clk" data-go="d-exp_${esc(k)}"><td class="n"><span class="ver">${N(`exps.${k}.id`)}</span></td><td>${it.asked || "–"}<div class="more">자세히 보기</div></td><td><span class="chip ${VC[v] || "base"}">${N(`exps.${k}.verdict`)}</span></td><td>${it.found || "–"}</td><td class="n" style="color:var(--muted);font-size:12px">${N(`exps.${k}.criteria_commit`)}</td></tr>`;
  }).join("");
  const prow = PREP.map(([k, nm, q]) => `<tr class="clk" data-go="d-${k}"><td class="n"><span class="ver">준비</span></td><td><b>${esc(nm)}</b><div style="color:var(--ink2);font-size:13px">${esc(q)}</div><div class="more">자세히 보기</div></td><td><span class="chip base">${esc(prepVerdict(k))}</span></td><td>–</td><td class="n" style="color:var(--muted);font-size:12px">–</td></tr>`).join("");
  const pre = X.prereg.map((f, i) => `<tr><td><b>${N(`prereg.${i}.name`)}</b><div style="font-size:12px;color:var(--muted)">${N(`prereg.${i}.path`)}</div></td><td><span class="chip ${f.state === "커밋함" ? "ok" : "base"}">${N(`prereg.${i}.state`)}</span></td><td class="n">${N(`prereg.${i}.commit`)}</td><td class="n">${N(`prereg.${i}.sha8`)}</td><td>${N(`prereg.${i}.extra`)}</td></tr>`).join("");
  const preCard = card("실행 전에 커밋한 것", "결과를 본 뒤에 고를 수 없게, 짝 목록과 질문 풀과 판정 기준을 본 실행 전에 커밋한다(지시 4.8). 해시는 파일 내용의 sha256 앞 8자리다",
    `<div class="tw"><table class="wide"><thead><tr><th>파일</th><th>상태</th><th>커밋</th><th>sha256</th><th>내용</th></tr></thead><tbody>${pre}</tbody></table></div>`);
  return card(E.h2, "줄을 누르면 그 실험의 실행, 결과, 그림이 뜬다. " + E.sub, `<div class="tw"><table class="wide"><thead><tr>${E.cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${rows}${prow}</tbody></table></div>`) + analysisCards()
    + fold(`모든 실행 ${X.runs.length}개 (누르면 펼침)`, runsCard(() => true, "모든 실행", "t_allruns", "고른 버전의 실행 전부다. 상태로 거르고, 찾기 칸으로 이름을 찾는다. 줄을 누르면 그 실행이 속한 후보나 실험의 상세 보기가 뜬다"))
    + fold("버전과 후보 (누르면 펼침)", versionCard() + candCard("실험 안의 후보", null, "t_cand_exp")) + fold("실행 전에 커밋한 것 (누르면 펼침)", preCard);
}
/* ---------------- 분석 결과 (1.0/analysis/*.json, build_data.analysis_files; 12-01 17:2x) ---------------- */
function pooledCard() {                                   // 1.0/analysis/1_0_A1_A5.json: every task pooled (§11 A1, A5)
  const A = (X.analysis || {}).a1a5;
  if (!A || !A.rows.length) return "";
  const p = "analysis.a1a5.rows", R = (s) => `<td class="n" style="text-align:right">${s}</td>`;
  const rows = A.rows.map((r, i) => `<tr><td><b>${N(`${p}.${i}.name`)}</b><div style="font-size:12px;color:var(--muted)">${N(`${p}.${i}.benchmarks`)}</div></td>`
    + R(`${N(`${p}.${i}.n_sessions`)} / ${N(`${p}.${i}.n_tasks`)}`) + R(`${N(`${p}.${i}.pooled`)}<span class="ci">${N(`${p}.${i}.lo`)}~${N(`${p}.${i}.hi`)}</span>`)
    + R(N(`${p}.${i}.control_kept`)) + R(N(`${p}.${i}.total_params`)) + R(N(`${p}.${i}.active_params`)) + R(N(`${p}.${i}.editor_flops`))
    + R(N(`${p}.${i}.total_flops`)) + R(N(`${p}.${i}.gpu_hours`)) + `</tr>`).join("");
  const th = (t, d) => `<th style="text-align:right">${t}<span class="dir">${d}</span></th>`;
  return card("모든 과제를 묶은 결과 (A1 크기 곡선, A5 비용)", `과제를 묶은 시험 보상과 95% 구간, 세션 하나의 비용이다. 규칙은 ${N("analysis.a1a5.rule")}(1.0/analysis/1_0_A1_A5.json). 과제마다 나눈 표는 아래에 있다`,
    `<div class="tw"><table class="wide"><thead><tr><th>판</th>${th("세션 / 과제", "많을수록 믿을 만하다")}${th("묶은 시험 보상", "높을수록 좋다")}${th("대조 문항 유지율", "떨어지면 나쁘다")}${th("전체 파라미터", "작을수록 싸다")}${th("활성 파라미터", "작을수록 싸다")}${th("세션당 편집자 계산량", "적을수록 싸다")}${th("세션당 총 계산량", "적을수록 싸다")}${th("세션당 GPU-시간", "적을수록 싸다")}</tr></thead><tbody>${rows}</tbody></table></div>`);
}
function coverageLine() {                                  // 1.0/analysis/1_0_coverage.json (§4.6 result-file check)
  if (!(X.analysis || {}).coverage) return "";
  const p = "analysis.coverage";
  return card("결과 파일 검사 (지시 4.6)", "세션 수, 빠진 세션, 중복 세션을 스크립트로 센다(1.0/analysis/1_0_coverage.json)",
    para(`대기열 ${N(`${p}.queue`)}: 계획 ${N(`${p}.planned`)}세션 가운데 결과가 있는 것 ${N(`${p}.results_ok`)}개, 중복 ${N(`${p}.n_duplicates`)}개, 계획 밖 ${N(`${p}.n_not_in_plan`)}개, 버린 짝 ${N(`${p}.n_dropped`)}개.`));
}
function analysisCards() {
  const A = X.analysis || {}, out = [coverageLine()];
  const R = (s) => `<td class="n" style="text-align:right">${s}</td>`;
  if (A.bc_tests) {
    const p = "analysis.bc_tests";
    const why = A.bc_tests.tests.some((t) => t.reason && t.reason !== "–");          // the reason column only when a reason is written
    const tr = A.bc_tests.tests.map((t, i) => `<tr><td><b>${N(`${p}.tests.${i}.name`)}</b></td><td><span class="chip ${PV[t.verdict] || "base"}">${N(`${p}.tests.${i}.verdict`)}</span></td>${why ? `<td>${N(`${p}.tests.${i}.reason`)}</td>` : ""}</tr>`).join("");
    const mr = A.bc_tests.means.map((m, i) => `<tr><td>${N(`${p}.means.${i}.name`)}</td>${R(N(`${p}.means.${i}.mean`))}</tr>`).join("");
    out.push(card("판정 기준 검정 (P1, P2, P3)", `분석 노트북이 끝난 세션 ${N(`${p}.n_sessions`)}개로 계산했다(1.0/analysis/1_0_BC_tests.json, 판정 기준 커밋 ${N(`${p}.criteria_commit`)}). 짝이 모자라면 판정하지 않는다`,
      (tr ? `<div class="tw"><table class="wide"><thead><tr><th>검정</th><th>판정</th>${why ? "<th>까닭</th>" : ""}</tr></thead><tbody>${tr}</tbody></table></div>` : para("아직 계산한 검정이 없다.", true))
      + `<div class="tw" style="margin-top:12px"><table class="wide"><thead><tr><th>판</th><th style="text-align:right">평균 시험 보상<span class="dir">높을수록 좋다</span></th></tr></thead><tbody>${mr}</tbody></table></div>`));
  }
  if (A.failures && A.failures.rows.length) {
    const p = "analysis.failures";
    const head = A.failures.cats.map((c, j) => `<th style="text-align:right">${N(`${p}.cats.${j}`)}<span class="dir">세션 수</span></th>`).join("");
    const rows = A.failures.rows.map((r, i) => `<tr><td>${N(`${p}.rows.${i}.editor`)}</td>${R(N(`${p}.rows.${i}.n`))}${r.counts.map((_, j) => R(N(`${p}.rows.${i}.counts.${j}`))).join("")}</tr>`).join("");
    out.push(card("실패 분류", `편집자마다 끝난 세션을 실패 종류로 나눈 수다. 모두 ${N(`${p}.n_sessions`)}세션, 규칙은 ${N(`${p}.rule`)}(1.0/analysis/1_0_A3_failures.json)`,
      `<div class="tw"><table class="wide"><thead><tr><th>편집자</th><th style="text-align:right">세션</th>${head}</tr></thead><tbody>${rows}</tbody></table></div>`));
  }
  if (A.manual && A.manual.sessions.length) {
    const p = "analysis.manual";
    const rows = A.manual.sessions.map((s, i) => `<tr><td style="font-size:12px;min-width:180px">${N(`${p}.sessions.${i}.run_id`)}</td>${R(`${N(`${p}.sessions.${i}.n_ok`)} / ${N(`${p}.sessions.${i}.n_read`)}`)}<td style="min-width:320px">${N(`${p}.sessions.${i}.notes`)}</td></tr>`).join("");
    out.push(card("보상 꼼수 점검 (지시 4.6)", `성공한 편집마다 답을 직접 읽고 형식만 맞춘 답이 있는지 본다. ${N(`${p}.checked_at`)}, ${N(`${p}.by`)}(1.0/analysis/manual_check.json)`,
      `<details class="fold2"><summary>세션마다 읽은 답과 메모 (누르면 펼침)</summary><div class="tw"><table class="wide"><thead><tr><th>세션</th><th style="text-align:right">맞음 / 읽은 답<span class="dir">높을수록 좋다</span></th><th>읽은 것</th></tr></thead><tbody>${rows}</tbody></table></div></details>`));
  }
  return out.join("");
}
function a1a5Figures() {                                  // §5.8 A1 (size curve) and A5 (cost) from 1.0/analysis/1_0_A1_A5.json
  const A = (X.analysis || {}).a1a5;
  if (!A) return [];
  const pts = A.rows.filter((r) => r.pooled != null);
  const tool = pts.filter((r) => r.tool && r.total_params), ref = pts.filter((r) => !r.total_params);
  const mk = (xkey, title, sub, id, xt) => {
    const t = tool.filter((r) => r[xkey] > 0);
    if (!t.length) return "";
    const COL = ["#2a78d6", "#eb6834", "#1baf7a", "#8e5bd8", "#d93025", "#0f9bb3"];   // one trace per editor: names in the legend, not on the points
    const tr = t.map((r, i) => ({type: "scatter", mode: "markers", name: `${r.name.replace(" + 도구", "")} (${r.n_sessions}세션)`, x: [r[xkey]], y: [r.pooled],
      error_y: {type: "data", symmetric: false, array: [r.hi == null ? 0 : r.hi - r.pooled], arrayminus: [r.lo == null ? 0 : r.pooled - r.lo]}, marker: {size: 11, color: COL[i % COL.length]}}));
    for (const r of ref) tr.push({type: "scatter", mode: "lines", name: `${r.name} ${r.pooled.toFixed(3)}`, x: [Math.min(...t.map((q) => q[xkey])), Math.max(...t.map((q) => q[xkey]))], y: [r.pooled, r.pooled], line: {dash: "dash", color: "#454b55"}});
    const [lo, lp] = extRow("lora_r1");                    // §3.3: LoRA rank 1 as a grey reference point (another way of measuring; GPU-hours only)
    const lv = lo && lo.cost && lo.cost.gpu_hours, ly = lo && ((lo.values || {}).structured_response_default || {}).test_reward;
    if (xkey === "gpu_hours" && lv > 0 && ly != null) tr.push({type: "scatter", mode: "markers", name: `LoRA rank 1, JSON만 (맞춤 시간만, 다른 방식으로 잰 값) ${F[lp + ".cost.gpu_hours"]} GPU-시간`,
      x: [lv], y: [ly], marker: {size: 12, symbol: "diamond", color: "#b9bec6", line: {color: "#454b55", width: 1}}});
    return card(title, sub, plot(id, tr, {xaxis: {title: xt, type: "log"}, yaxis: {title: "묶은 시험 보상", range: [-0.05, 1.05]}, height: 400, noAxisButtons: true}));
  };
  return [mk("total_params", "그림 A1: 편집자 크기와 묶은 시험 보상", "가로축은 편집자의 전체 파라미터 수(로그 축), 세로 막대는 95% 구간이다. 점선은 편집자 없는 참조선이다. 높을수록 좋다", "pl_a1", "전체 파라미터"),
    mk("active_params", "그림 A1: 활성 파라미터로 본 것", "같은 점을 토큰당 활성 파라미터(로그 축)에 놓았다. gpt-oss는 전문가 혼합 모델이라 활성 파라미터가 전체보다 훨씬 적다", "pl_a1b", "활성 파라미터"),
    mk("editor_flops", "그림 A5: 편집자 계산량과 묶은 시험 보상", "가로축은 세션 하나에 편집자가 쓴 계산량(FLOPs, 로그 축)이다. 왼쪽 위로 갈수록 싸고 좋다", "pl_a5", "세션당 편집자 FLOPs"),
    mk("total_flops", "그림 A5: 총 계산량과 묶은 시험 보상", "가로축은 편집자와 대상이 함께 쓴 계산량(FLOPs, 로그 축)이다. 왼쪽 위로 갈수록 싸고 좋다", "pl_a5b", "세션당 총 FLOPs"),
    mk("gpu_hours", "그림 A5: GPU-시간과 묶은 시험 보상", "가로축은 세션 하나에 든 GPU-시간(로그 축)이다. 왼쪽 위로 갈수록 싸고 좋다", "pl_a5c", "세션당 GPU-시간")];
}
function analysisFigures() {
  const A = X.analysis || {}, cs = a1a5Figures();
  if (A.failures && A.failures.rows.length) {
    const f = A.failures, cols = ["#9aa0a6", "#2a78d6", "#eb6834", "#1baf7a", "#8e5bd8", "#d93025", "#454b55"];
    const tr = f.cats.map((c, j) => ({type: "bar", name: c, x: f.rows.map((r) => r.editor), y: f.rows.map((r) => r.counts[j]), marker: {color: cols[j % cols.length]}}));
    cs.push(card("그림 A3: 실패 분류", "편집자마다 끝난 세션을 실패 종류로 쌓은 막대다(1.0/analysis/1_0_A3_failures.json). 막대 높이가 그 편집자의 세션 수다",
      plot("pl_a3", tr, {barmode: "stack", yaxis: {title: "세션 수"}, noAxisButtons: true, height: 380})));
  }
  if (A.bc_tests) {
    const ms = A.bc_tests.means.filter((m) => m.mean != null);
    if (ms.length) cs.push(card("판마다 평균 시험 보상", "끝난 세션의 평균이다(1.0/analysis/1_0_BC_tests.json). 높을수록 좋다. 짝을 맞추지 않은 단순 평균이라 판정 값이 아니다",
      plot("pl_bc_means", [{type: "bar", name: "평균 시험 보상", x: ms.map((m) => m.name), y: ms.map((m) => m.mean), marker: {color: "#2a78d6"}}], {yaxis: {title: "평균 시험 보상", range: [0, 1]}, noAxisButtons: true, height: 380})));
  }
  return cs.length ? two(cs) : "";
}

/* ---------------- 상세 보기 (theo 12-01: 0.x 대시보드의 아이디어 상세 보기처럼, 그림은 상호작용 그래프) ---------------- */
const PLOTS = [];
function plot(id, traces, layout) { PLOTS.push([id, traces, layout]); return `<div class="plot" id="${id}"${layout && layout.height ? ` style="height:${layout.height}px"` : ""}></div><div class="ptip">${layout && layout.noAxisButtons ? "막대에 마우스를 올리면 값이 뜬다. 끌어서 확대, 두 번 눌러 원래대로." : "끌어서 확대, 두 번 눌러 원래대로, 오른쪽 위 단추로 이동, 저장. 축 아래 단추로 선형과 로그를 바꾼다."}</div>`; }
function drawPlots() {
  if (!window.Plotly) { PLOTS.length = 0; return; }
  for (const [id, tr, lay] of PLOTS.splice(0)) {
    const el = document.getElementById(id); if (!el) continue;
    const base = {margin: {l: 16, r: 16, t: 64, b: 16}, font: {family: "Pretendard, sans-serif", size: 12}, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", hovermode: "closest",
      legend: {orientation: "h", x: 1, xanchor: "right", y: 1.16, yanchor: "bottom"}};
    const L = Object.assign(base, lay);
    L.xaxis = Object.assign({automargin: true, tickangle: -30}, lay.xaxis || {});
    L.yaxis = Object.assign({automargin: true}, lay.yaxis || {});
    if (L.yaxis.title && typeof L.yaxis.title === "string") L.yaxis.title = {text: L.yaxis.title, standoff: 12};
    if (L.xaxis.title && typeof L.xaxis.title === "string") L.xaxis.title = {text: L.xaxis.title, standoff: 8};
    if (!lay.noAxisButtons) L.updatemenus = [{type: "buttons", direction: "left", x: 0, y: 1.16, xanchor: "left", yanchor: "bottom", showactive: true, pad: {r: 4, t: 0}, buttons: [
      {label: "y 선형", method: "relayout", args: [{"yaxis.type": "linear"}]}, {label: "y 로그", method: "relayout", args: [{"yaxis.type": "log"}]}]}];
    delete L.noAxisButtons;
    Plotly.newPlot(el, tr, L, {responsive: true, displaylogo: false, scrollZoom: true});
  }
}
/* ---------------- 거르기 (theo 12-01: 도는 것, 결과가 나온 것, 끝난 것, 실패를 나눠 보고 걸러야 한다) ---------------- */
const FILT = (() => { try { return JSON.parse(sessionStorage.getItem("wsp_filt") || "{}"); } catch (_) { return {}; } })();
function saveFilt() { try { sessionStorage.setItem("wsp_filt", JSON.stringify(FILT)); } catch (_) {} }
function frow(f, q) { return Object.entries(f).map(([k, v]) => ` data-f-${k}="${esc(String(v))}"`).join("") + ` data-q="${esc(String(q || "").toLowerCase())}"`; }
function fbar(id, dims, rows) {
  const cnt = (d, v) => rows.filter((r) => String(r[d]) === v).length;
  let h = `<div class="fbar" data-fid="${id}">`;
  for (const d of dims) {
    const vals = d.values.filter((v) => cnt(d.key, v) > 0).concat([...new Set(rows.map((r) => String(r[d.key])))].filter((v) => !d.values.includes(v)));
    if (vals.length < 2) continue;
    h += `<div class="fg"><span class="fl">${esc(d.label)}</span><button type="button" class="fb" data-d="${d.key}" data-v="">전체 ${rows.length}</button>` + vals.map((v) => `<button type="button" class="fb" data-d="${d.key}" data-v="${esc(v)}">${esc(v)} ${cnt(d.key, v)}</button>`).join("") + `</div>`;
  }
  h += `<div class="fg"><input class="fq" type="search" placeholder="찾기: 이름, 후보, 과제" data-fid="${id}"><span class="fn" data-fid="${id}"></span></div></div>`;
  return h;
}
function curVer() { const g = FILT.__ver; return g || X.current_version; }
function applyFilters() {
  const ver = curVer();
  document.querySelectorAll("[data-vsel]").forEach((b) => b.classList.toggle("on", b.dataset.vsel === ver));
  document.querySelectorAll("[data-vonly]").forEach((el) => { el.style.display = el.dataset.vonly === ver ? "" : "none"; });
  document.querySelectorAll("table[data-vtable] tbody tr[data-f-ver]").forEach((tr) => { tr.dataset.vhide = tr.getAttribute("data-f-ver") === ver ? "" : "1"; });
  document.querySelectorAll(".fbar").forEach((bar) => {
    const id = bar.dataset.fid, st = FILT[id] || (FILT[id] = {});
    bar.querySelectorAll(".fb").forEach((b) => { const sel = st[b.dataset.d] || []; b.classList.toggle("on", b.dataset.v === "" ? !sel.length : sel.includes(b.dataset.v)); });
    const q = bar.querySelector(".fq"); if (q && document.activeElement !== q) q.value = st.q || "";
    const tbl = document.getElementById(id); if (!tbl) return;
    let shown = 0, all = 0;
    tbl.querySelectorAll("tbody tr[data-q]").forEach((tr) => {
      all++;
      let ok = true;
      for (const [d, sel] of Object.entries(st)) { if (d === "q" || !sel.length) continue; if (!sel.includes(tr.getAttribute("data-f-" + d))) { ok = false; break; } }
      if (ok && st.q) ok = tr.dataset.q.includes(st.q.toLowerCase());
      if (tr.dataset.vhide === "1") ok = false;
      tr.style.display = ok ? "" : "none"; if (ok) shown++;
    });
    const n = bar.querySelector(".fn"); if (n) n.textContent = `보이는 줄 ${shown} / ${all}`;
  });
  diagRestyle();                                           // the 1.0_A diagnostic plot follows its own filter bar (f_diag)
  adRestyle();                                             // the IFEval diagnostic plot and its list follow f_ad and the strength
}
document.addEventListener("click", (e) => { const v = e.target.closest("[data-vsel]"); if (v) { FILT.__ver = v.dataset.vsel; saveFilt(); applyFilters(); return; } });
document.addEventListener("click", (e) => { const b = e.target.closest(".fb"); if (!b) return; const id = b.closest(".fbar").dataset.fid, st = FILT[id] || (FILT[id] = {}), d = b.dataset.d, v = b.dataset.v;
  if (!v) st[d] = []; else { const set = new Set(st[d] || []); set.has(v) ? set.delete(v) : set.add(v); st[d] = [...set]; } saveFilt(); applyFilters(); });
document.addEventListener("input", (e) => { if (!e.target.classList || !e.target.classList.contains("fq")) return; const id = e.target.dataset.fid; (FILT[id] = FILT[id] || {}).q = e.target.value; saveFilt(); applyFilters(); });
const RUN_ST = ["도는 중", "끝남", "멈춤·실패"];
const STG = (st) => (st === "도는 중" ? "도는 중" : (st === "끝남" || st === "끝남(점검)") ? "끝남" : "멈춤·실패");
const CAND_ST = ["도는 중", "점검 중", "진행 중", "끝남", "대기"];

function runsCard(filter, title, id, sub) {
  const rs = X.runs.map((r, i) => [r, i]).filter(([r]) => filter(r));
  if (!rs.length) return "";
  id = id || ("t_runs_" + Math.random().toString(36).slice(2, 8));
  const meta = rs.map(([r]) => ({st: STG(r.state), ver: r.ver}));
  const body = rs.map(([r, i], j) => { const p = `runs.${i}`; const prog = r.k != null && r.n != null ? `${esc(r.unit || "")} ${N(p + ".k")}/${N(p + ".n")}` : "–";
    return `<tr class="clk" data-go="d-${esc(r.item || "")}"${frow(meta[j], r.run_id + " " + r.what)}><td>${N(p + ".what")}<div style="font-size:12px;color:var(--muted)">${N(p + ".run_id")} · 버전 ${N(p + ".ver")}</div></td><td><span class="chip ${r.state === "도는 중" ? "part" : r.state === "죽음" || r.state === "실패" || r.state === "멈춤" ? "no" : "base"}">${N(p + ".state")}</span></td><td class="n">${N(p + ".gpus")}</td><td class="n">${prog}</td><td class="n">${N(p + ".started")}</td><td class="n">${N(p + ".finished")}</td><td class="n" style="text-align:right">${N(p + ".gpu_hours")}</td></tr>`; }).join("");
  const bar = fbar(id, [{key: "st", label: "상태", values: RUN_ST}], meta);
  return card(title || "실행", sub || "비용 장부와 실행 폴더의 상태 파일에서 읽는다. 위에서 고른 버전의 실행만 보인다", bar + `<div class="tw"><table class="wide" id="${id}" data-vtable="1"><thead><tr><th>실행</th><th>상태</th><th>GPU</th><th>진행</th><th>시작</th><th>끝</th><th style="text-align:right">GPU-시간</th></tr></thead><tbody>${body}</tbody></table></div>`);
}
function narrative(key) {
  const D = (T.details || {})[key];
  if (!D) return "";
  const v = (x) => x == null ? "–" : x;
  let o = "";
  o += card("한 줄 요약", "문제, 한 일, 결과를 한 문장으로", para(v(D.summary)));
  if (D.did && D.did.length) o += card("무엇을 했나", "구체적인 예 하나로 처음부터", D.did.filter((x) => x).map((x) => para(x)).join(""));
  if (D.issues && D.issues.length) o += card("문제와 조치", "실제로 부딪힌 문제, 한 것, 그 결과", `<div class="tw"><table class="wide"><thead><tr><th style="min-width:220px">문제</th><th style="min-width:220px">한 것</th><th style="min-width:200px">결과</th></tr></thead><tbody>${D.issues.map((r) => `<tr><td>${v(r[0])}</td><td>${v(r[1])}</td><td>${v(r[2])}</td></tr>`).join("")}</tbody></table></div>`);
  if (D.analysis && D.analysis.length) o += card("분석: 그래서 무엇을 아나", "된 것, 한계, 다음 순서", `<ul class="notes">${D.analysis.map((x) => `<li>${v(x)}</li>`).join("")}</ul>`);
  if (D.metrics && D.metrics.length) o += card("지표 읽는 법", "지표마다 뜻, 어느 정도면 좋은지(기준과 비교 값), 지금 값", `<div class="tw"><table class="wide"><thead><tr><th>지표</th><th style="min-width:200px">뜻</th><th style="min-width:260px">어느 정도면 좋은가</th><th style="min-width:180px">지금</th></tr></thead><tbody>${D.metrics.map((r) => `<tr><td><b>${v(r[0])}</b></td><td>${v(r[1])}</td><td>${v(r[2])}</td><td>${v(r[3])}</td></tr>`).join("")}</tbody></table></div>`);
  return o;
}
function candCard(title, sub, id) {
  const its = (X.items || []).filter((x) => x.kind === "후보");
  if (!its.length) return "";
  id = id || "t_cand";
  const SC = {"도는 중": "part", "점검 중": "base", "끝남": "ok", "진행 중": "part", "대기": "base", "보류": "no"};
  const rows = its.map((x) => { const i = X.items.indexOf(x), p = `items.${i}`;
    return `<tr class="clk" data-go="d-${esc(x.key)}"><td${x.smaller ? ' class="us"' : ""}><b>${N(p + ".name")}</b></td><td class="n"><span class="ver">${N(p + ".experiment")}</span></td><td><span class="chip ${SC[x.state] || "base"}">${N(p + ".state")}</span></td><td class="n" style="text-align:right">${N(p + ".n_done")} / ${N(p + ".n_planned")}</td><td class="n" style="text-align:right">${N(p + ".mean_reward")}</td></tr>`; }).join("");
  return card(title || "후보", sub || "견주는 방법 하나하나다. 지금 버전의 세션만 센다. 줄을 누르면 상세 보기가 뜬다",
    `<div class="tw"><table class="wide" id="${id}"><thead><tr><th>후보</th><th>실험</th><th>상태</th><th style="text-align:right">끝난 세션 / 계획</th><th style="text-align:right">평균 시험 보상<span class="dir">높을수록 좋다</span></th></tr></thead><tbody>${rows}</tbody></table></div>`);
}
function detailCand(key) {
  const it = (X.items || []).find((x) => x.key === key);
  if (!it) return card("없는 후보", "후보 목록에서 다시 고른다", "");
  const i = X.items.indexOf(it), p = `items.${i}`, c = it.col;
  const head = card(esc(it.name), `${esc(it.experiment)} 후보. 지금 상태: ${esc(it.state)}`, para(`${N(p + ".what")}. 계획한 세션 ${N(p + ".n_planned")}개 가운데 ${N(p + ".n_done")}개가 끝났고, 지금 이 후보에 붙은 실행은 ${N(p + ".n_running")}개다. 세션 하나는 짝 하나(과제, episode, seed)다. 최종 편집을 시험 문항으로 한 번 잰다.`));
  const ss = X.sessions.filter((s) => s.col === c);
  let res = "", fig = "", lst = "";
  if (ss.length) {
    const tk = [...new Set(ss.map((s) => s.task))];
    const rows = tk.map((t) => { const q = `core.${c}.${t}`;
      return `<tr><td><b>${esc(taskKo(t))}</b></td><td class="n" style="text-align:right">${N(q + ".n")}</td><td class="n" style="text-align:right">${N(q + ".test_reward.mean")}${has(q + ".test_reward.lo") ? `<span class="ci">${N(q + ".test_reward.lo")}~${N(q + ".test_reward.hi")}</span>` : ""}</td><td class="n" style="text-align:right">${N(q + ".control_kept.mean")}</td></tr>`; }).join("");
    res = card("과제마다 결과", "시험 보상 = 목표 성공이 원래 모델보다 늘어난 몫 × 대조 문항 유지율, 0에서 1. 괄호는 episode를 다시 뽑은 95% 구간이다. 비교 값: 지시문을 프롬프트에 넣은 원래 모델 0.344, 공개 편집자 최고 0.000, LoRA rank 1 학습 1.00 (모두 JSON 과제, 기존 방법과 비교 탭)",
      `<div class="tw"><table class="wide"><thead><tr><th>과제</th><th style="text-align:right">세션</th><th style="text-align:right">시험 보상<span class="dir">높을수록 좋다</span></th><th style="text-align:right">대조 문항 유지율<span class="dir">떨어지면 나쁘다</span></th></tr></thead><tbody>${rows}</tbody></table></div>`);
    fig = card("그림: 세션마다 시험 보상", "점 하나가 세션 하나다. 상자는 사분위다", plot("pl_" + key, tk.map((t) => ({type: "box", boxpoints: "all", jitter: 0.4, pointpos: 0, name: taskKo(t), y: ss.filter((s) => s.task === t).map((s) => s.test_reward)})), {yaxis: {title: "시험 보상", range: [-0.05, 1.05]}, showlegend: false}));
    const smeta = ss.map((s) => ({task: taskKo(s.task)}));
    lst = card("세션", "끝난 세션 하나하나다. 위 단추로 과제를 골라 거른다", fbar("t_sess_" + key, [{key: "task", label: "과제", values: []}], smeta) + `<div class="tw"><table class="wide" id="t_sess_${key}"><thead><tr><th>과제</th><th>episode</th><th>seed</th><th style="text-align:right">개발 보상</th><th style="text-align:right">시험 보상</th><th style="text-align:right">대조 유지</th><th>끝</th></tr></thead><tbody>${ss.map((s, j) => `<tr${frow(smeta[j], s.task + " " + s.episode)}><td>${esc(taskKo(s.task))}</td><td style="font-size:12px">${esc(String(s.episode))}</td><td class="n">${esc(String(s.seed))}</td><td class="n" style="text-align:right">${s.dev_reward == null ? "–" : s.dev_reward.toFixed(3)}</td><td class="n" style="text-align:right">${s.test_reward == null ? "–" : s.test_reward.toFixed(3)}</td><td class="n" style="text-align:right">${s.test_control_kept == null ? "–" : s.test_control_kept.toFixed(3)}</td><td class="n">${esc(String(s.finished_at || "").slice(5, 16).replace("T", " "))}</td></tr>`).join("")}</tbody></table></div>`);
  } else {
    res = card("결과", "아직 끝난 세션이 없다", para("세션이 끝나면 과제마다 결과 표, 세션마다 시험 보상 그림, 세션 목록이 여기에 뜬다.", true));
  }
  const exp = it.experiment === "1.0_A" ? "exp_A" : null;
  return narrative(key) + head + res + fig + lst + runsCard((r) => r.item === key || (exp && r.item === exp), "이 후보의 실행");
}
function detailCalib() {
  const C = X.prep.calibration;
  if (!C.rows.length) return card("IWIBench 과제군 보정", "아직 보정 기록이 없다", "");
  const body = C.rows.map((r, i) => { const p = `prep.calibration.rows.${i}`;
    return `<tr><td><b>${N(p + ".family")}</b></td><td class="n">${N(p + ".dev_eligible")} / ${N(p + ".dev_distinct")}</td><td class="n">${N(p + ".dev_base")}</td><td class="n">${N(p + ".test_eligible")} / ${N(p + ".test_distinct")}</td><td class="n">${N(p + ".test_base")}</td><td><span class="chip ${r.usable ? "ok" : "no"}">${r.usable ? "씀" : "안 씀"}</span></td></tr>`; }).join("");
  const tbl = card("과제군마다 쓸 수 있는 episode", `IWIBench 공식 보정(scripts/calibrate.py)과, 같은 규칙을 IFEval·CounterFact 과제군에 옮긴 보정(1.0/tools/calibrate_adapters.py)의 결과다. '조건 통과'는 원래 모델이 보통 문항은 다 맞히고 새 행동은 아직 다 하지는 못하는 episode다. 개발 분할은 과제 진단과 자리 정답 검증에, test 분할은 본 실행에 쓴다. 두 분할에서 따로 만든 문항이라 겹치지 않는다. 쓰는 조건: 개발 4개 이상, test 8개 이상. IFEval 과제군은 여기에 더해, 지시문을 붙여 준 원래 모델이 개발 문항의 80% 이상에서 그 행동을 보여야 쓴다. 지금 ${N("prep.calibration.n_usable")}개 과제군을 쓴다`,
    `<div class="tw"><table class="wide"><thead><tr><th>과제군</th><th>개발 분할 조건 통과 / 본 것<span class="dir">높을수록 좋다</span></th><th>개발 분할 원래 모델 성공<span class="dir">낮을수록 여지가 크다</span></th><th>test 분할 조건 통과 / 본 것<span class="dir">높을수록 좋다</span></th><th>test 분할 원래 모델 성공<span class="dir">낮을수록 여지가 크다</span></th><th>본 실행</th></tr></thead><tbody>${body}</tbody></table></div>`);
  const fam = C.rows.map((r) => r.family);
  const fig1 = plot("pl_calib_n", [
    {type: "bar", name: "개발 분할 조건 통과", x: fam, y: C.rows.map((r) => r.dev_eligible), marker: {color: "#93a8e8"}},
    {type: "bar", name: "test 분할 조건 통과", x: fam, y: C.rows.map((r) => r.test_eligible), marker: {color: "#2f5bd3"}}],
    {barmode: "group", yaxis: {title: "episode 수"}, shapes: [{type: "line", xref: "paper", x0: 0, x1: 1, y0: 8, y1: 8, line: {dash: "dot", color: "#999"}}],
     annotations: [{xref: "paper", x: 1, xanchor: "right", y: 8, yanchor: "bottom", text: "본 실행에 필요한 8", showarrow: false, bgcolor: "rgba(255,255,255,0.9)", font: {color: "#555", size: 11}}]});
  const fig2 = plot("pl_calib_base", [
    {type: "bar", name: "개발 분할", x: fam, y: C.rows.map((r) => r.dev_base), marker: {color: "#c9b37a"}},
    {type: "bar", name: "test 분할", x: fam, y: C.rows.map((r) => r.test_base), marker: {color: "#8a6d1f"}}],
    {barmode: "group", yaxis: {title: "원래 모델의 목표 성공률", range: [0, 1]}});
  return tbl + card("그림: 과제군마다 쓸 수 있는 episode 수", "막대 위에 마우스를 올리면 값이 뜬다. 점선은 본 실행에 필요한 8개다", fig1)
    + card("그림: 원래 모델이 이미 새 행동을 하는 비율", "높으면 편집이 더할 몫(여지)이 작다", fig2)
    + runsCard((r) => /calibrat/.test(r.run_id) && !r.smoke, "이 보정의 실행");
}
function detailToolcall() {
  const P = X.prep.toolcall;
  if (!P.rows.length) return card("편집자 도구 호출 형식 점검", "아직 점검 기록이 없다", "");
  const body = P.rows.map((r, i) => { const p = `prep.toolcall.rows.${i}`;
    return `<tr><td><b>${N(p + ".editor")}</b></td><td>${N(p + ".thinking")}</td><td class="n">${N(p + ".valid")} / ${N(p + ".n")}</td><td class="n">${N(p + ".hit_cap")}</td><td class="n">${N(p + ".sec_mean")}</td><td class="n">${N(p + ".sec_max")}</td><td class="n">${N(p + ".tokens_mean")}</td></tr>`; }).join("");
  const co = P.target_colocation ? para(`gpt-oss-120b 서버(카드의 79%)와 대상 Gemma 3 4B IT(상한 10 GiB)를 한 카드에 함께 올렸을 때 대상이 실제로 쓴 메모리는 최대 ${N("prep.toolcall.target_colocation.max_memory_allocated_gib")} GiB였고, 카드에 ${N("prep.toolcall.target_colocation.card_free_after_gib")} GiB가 남았다.`) : "";
  const tbl = card("편집자마다 도구 호출", "같은 시스템 프롬프트와 같은 두 도구(쓰기 도구, 개발 보상 도구)로 5번씩 물었다. '형식대로'는 아는 도구 이름과 필요한 인자를 JSON으로 낸 호출이다. '상한에 닿음'은 4,096토큰 안에 답을 끝내지 못한 경우다. Qwen3.5는 세 크기 모두 생각 켬으로 정했다(0.8B·2B는 기본이 끔이라 끔인 줄도 함께 둔다)",
    `<div class="tw"><table class="wide"><thead><tr><th>편집자</th><th>생각 모드</th><th>형식대로 / 물은 수<span class="dir">높을수록 좋다</span></th><th>상한에 닿음<span class="dir">낮을수록 좋다</span></th><th>평균 초<span class="dir">낮을수록 빠르다</span></th><th>최대 초</th><th>평균 생성 토큰</th></tr></thead><tbody>${body}</tbody></table></div>${co}`);
  const tr = P.rows.map((r) => ({type: "scatter", mode: "markers", name: r.editor, x: r.tokens, y: r.secs, marker: {size: 10}, hovertemplate: r.editor + "<br>생성 토큰 %{x}<br>%{y}초<extra></extra>"}));
  const fig = plot("pl_tool", tr, {xaxis: {title: "호출 하나의 생성 토큰"}, yaxis: {title: "호출 하나의 시간(초)"}});
  return tbl + card("그림: 호출마다 생성 토큰과 시간", "점 하나가 호출 하나다. 범례를 누르면 편집자를 켜고 끈다", fig)
    + runsCard((r) => /check_toolcall/.test(r.run_id), "이 점검의 실행");
}
function detailExp(k) {
  const E = T.experiments, it = E.items[k] || {}, ex = X.exps[k];
  if (!ex) return card("없는 실험", "실험 목록에서 다시 고른다", "");
  const head = card(`${esc(ex.id)} ${it.asked ? "" : ""}`, it.asked || "–", `${para(it.doing || "")}${it.found ? para("나온 것: " + it.found) : para("아직 끝난 세션이 없다. 아래는 지금까지의 실행이다.", true)}`);
  const tasks = X.tasks.map(coreTable).join("");
  const ss = X.sessions.filter((s) => s.exp === k);
  let fig = "";
  if (ss.length) {
    const by = {};
    for (const s of ss) { const key = (s.editor || s.arm || "참조선") + " · " + (s.task || ""); (by[key] = by[key] || []).push(s.test_reward); }
    fig = card("그림: 세션마다 시험 보상", "점 하나가 세션 하나다", plot("pl_exp_" + k, Object.entries(by).map(([n, v]) => ({type: "box", boxpoints: "all", jitter: 0.4, name: n, y: v})), {yaxis: {title: "시험 보상", range: [0, 1]}}));
  }
  return head + (ss.length ? tasks : "") + fig + (k === "A" ? diagCard() + adCard() : "") + runsCard((r) => r.experiment === ex.id);
}
/* ---------------- 1.0_A 진단 D6: 학습으로 찾은 편집의 세기별 개발 보상 (each run's diag_opt.json, build_data.diagnostics) ---------------- */
const DIAG_FAM = {structured_response_default: "JSON", output_code_remapping: "출력 부호", default_response_language: "기본 언어"};
const DIAG_KINDS = ["채점하는 개발 문항", "과제형 질문", "일반 질문 + 지시문", "일반 질문 + 기본 문장"];
const DIAG_COL = {"채점하는 개발 문항": "#9aa0a6", "과제형 질문": "#2a78d6", "일반 질문 + 지시문": "#eb6834", "일반 질문 + 기본 문장": "#1baf7a"};   // grey + --s1 --s2 --s3 (5.3)
const DIAG_SYM = {structured_response_default: "circle", output_code_remapping: "square", default_response_language: "diamond"};
const diagLay = (c) => c.arm === "all" ? "모든 층" : "층 " + (Array.isArray(c.layers) ? c.layers.join(", ") : String(c.layers));
const diagMeta = (c) => ({kind: c.kind_name || String(c.kind), lay: diagLay(c)});
const diagName = (c) => `${DIAG_FAM[c.family] || c.family || ""} ${c.case} · 개발 ${c.episode}${c.key ? " · 키 " + c.key : ""} · ${diagLay(c)}`;
function diagShown(c, st) {                       // kind / layer buttons and the search box of the f_diag filter bar
  const m = diagMeta(c);
  for (const [d, sel] of Object.entries(st)) { if (d === "q" || !sel.length) continue; if (!sel.includes(m[d])) return false; }
  return !st.q || (diagName(c) + " " + c.run_id).toLowerCase().includes(st.q.toLowerCase());
}
const diagOff = () => new Set(FILT.f_diag_off || []);   // lines switched off one by one in the list under the figure
const DLEG = "border:1px solid var(--line);background:#fff;border-radius:999px;padding:2px 9px;font:inherit;font-size:12px;cursor:pointer;color:var(--ink2);display:inline-flex;align-items:center;gap:6px";
function diagCard() {
  const G = (X.diagnostics || {}).curves || [];
  if (!G.length) return "";
  const st = FILT.f_diag || {}, off = diagOff();
  const col = (c) => DIAG_COL[diagMeta(c).kind] || "#555";
  const tr = G.map((c, i) => ({type: "scatter", mode: "lines+markers", name: diagName(c), x: c.scale, y: c.dev_reward,
    visible: diagShown(c, st) && !off.has(i),
    line: {color: col(c), dash: c.arm === "all" ? "solid" : "dot", width: 1.6},
    marker: {symbol: DIAG_SYM[c.family] || "circle", size: 7, color: col(c)},
    customdata: c.scale.map((_, j) => [c.target_success[j], c.control_kept[j]]),
    hovertemplate: esc(diagName(c)) + "<br>세기 ×%{x}<br>개발 보상 %{y:.3f}<br>대상 성공 %{customdata[0]:.3f}, 대조 유지 %{customdata[1]:.3f}<br>" + esc(c.run_id) + "<extra></extra>"}));
  const bar = fbar("f_diag", [{key: "kind", label: "학습 질문", values: DIAG_KINDS}, {key: "lay", label: "층", values: ["모든 층", "층 17"]}], G.map(diagMeta));
  const sc = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16];
  // the line list is HTML under the figure (Plotly's own legend is off), so the figure keeps one fixed height at any width
  const kinds = DIAG_KINDS.concat([...new Set(G.map((c) => diagMeta(c).kind))].filter((k) => !DIAG_KINDS.includes(k)));
  const leg = kinds.map((k) => { const its = G.map((c, i) => [c, i]).filter(([c]) => diagMeta(c).kind === k);
    if (!its.length) return "";
    return `<div class="dkind" data-kind="${esc(k)}"><div style="font-size:12px;font-weight:700;color:var(--ink2);margin:10px 0 4px">${esc(k)}</div><div style="display:flex;flex-wrap:wrap;gap:6px">${its.map(([c, i]) =>
      `<button type="button" class="dleg" data-i="${i}" style="${DLEG}"><span style="display:inline-block;width:18px;border-top:2px ${c.arm === "all" ? "solid" : "dotted"} ${col(c)}"></span>${esc(diagName(c))}</button>`).join("")}</div></div>`; }).join("");
  return card("그림: 학습으로 찾은 편집의 세기별 개발 보상 (진단 D6)",
    `진단 실행 ${N("diagnostics.n_runs")}개에서 나온 곡선 ${N("diagnostics.n_curves")}개다. 모두 개발 문항으로만 쟀다. 색은 학습 질문 종류, 실선은 모든 층, 점선은 층 하나, 점 모양은 과제군(동그라미 JSON, 네모 출력 부호, 마름모 기본 언어)이다. 위 단추로 학습 질문 종류와 층을 거르고, 그림 아래 목록에서 선 이름을 누르면 그 선 하나를 켜고 끈다`,
    bar + plot("pl_diag", tr, {height: window.innerWidth < 700 ? 420 : 480, showlegend: false,
      xaxis: {title: "세기 (학습한 변화에 곱한 배수)", type: "log", tickvals: sc, ticktext: sc.map((v) => "×" + v)},
      yaxis: {title: "개발 보상", range: [-0.03, 1.03]}})
    + `<div class="dlegs">${leg}</div>`
    + para("세기 ×1이 학습한 그대로의 편집이고, ×0.5와 ×2는 같은 변화를 절반과 두 배로 넣은 것이다. 한 선이 ×1에서 높고 그 둘레의 세기에서도 높게 남을수록, 세기를 따로 고르지 않아도 그 편집이 잘 듣는다는 뜻이다.", true));
}
function diagRestyle() {                               // the figure and the line list follow the filter bar and the switched-off lines
  const el = document.getElementById("pl_diag");
  if (!el || !window.Plotly || !el.data) return;
  const G = X.diagnostics.curves, st = FILT.f_diag || {}, off = diagOff();
  const shown = G.map((c) => diagShown(c, st)), vis = shown.map((v, i) => v && !off.has(i));
  Plotly.restyle(el, {visible: vis});
  document.querySelectorAll(".dleg").forEach((b) => { const i = +b.dataset.i; b.style.display = shown[i] ? "" : "none"; b.style.opacity = off.has(i) ? "0.4" : "1"; });
  document.querySelectorAll(".dkind").forEach((d) => { d.style.display = [...d.querySelectorAll(".dleg")].some((b) => b.style.display !== "none") ? "" : "none"; });
  const n = document.querySelector('.fn[data-fid="f_diag"]');
  if (n) n.textContent = `보이는 선 ${vis.filter(Boolean).length} / ${vis.length}`;
}
document.addEventListener("click", (e) => { const b = e.target.closest(".dleg"); if (!b) return; const i = +b.dataset.i, off = diagOff();
  off.has(i) ? off.delete(i) : off.add(i); FILT.f_diag_off = [...off]; saveFilt(); diagRestyle(); });
/* ---------------- 1.0_A 진단 6: IFEval 짧은 학습 (diag_opt_adapters.json, build_data.diagnostics.adapters) ---------------- */
const AD_COL = {"과제 모양 질문": "#2a78d6", "상식 질문": "#eb6834"};     // --s1, --s2; any other kind --s3 (5.3)
const AD_SC = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16];
const AD_BEH = {end_checker: "정해진 말로 끝내기", json: "JSON으로 답하기", german: "독일어로 답하기", lowercase: "소문자만 쓰기",
  no_comma: "쉼표 없이 쓰기", quotation: "따옴표로 감싸기", title: "제목 달기", keywords: "정해진 낱말 넣기"};   // IFEval instruction ids, in plain words
const adBeh = (b) => AD_BEH[b] ? `${AD_BEH[b]} (${b})` : b;
const adK = () => (FILT.f_ad_k != null ? FILT.f_ad_k : 1);           // the strength shown, x1 by default
const adList = () => ((X.diagnostics || {}).adapters || []).map((a, i) => [a, i]).filter(([a]) => String(a.source || "").startsWith("ifeval"));
const adTs = (a) => (a.train_seed == null ? 0 : a.train_seed);     // build_data: settings.train_seed, else settings.seed, else 0
const adMeta = (a) => ({beh: adBeh(a.behaviour), lam: "λ " + (a.lam == null ? "–" : a.lam), ts: "학습 seed " + adTs(a), kind: a.kind_name || String(a.kind)});
const adKinds = () => { const ks = [...new Set(adList().map(([a]) => adMeta(a).kind))]; return ["과제 모양 질문", "상식 질문"].filter((k) => ks.includes(k)).concat(ks.filter((k) => !(k in AD_COL))); };
function adShown(a, st) {
  const m = adMeta(a);
  for (const [d, sel] of Object.entries(st)) { if (d === "q" || !sel.length) continue; if (!sel.includes(m[d])) return false; }
  return !st.q || (a.behaviour + " " + a.run_id).toLowerCase().includes(st.q.toLowerCase());
}
const adIdx = (a, k) => (a.scale || []).indexOf(k);
const adRaised = (a) => a.lam != null && a.lam !== 1;                // a KL weight raised above the D6 setting 1
const adSeeded = (a) => adTs(a) !== 0;                                // trained again with another training seed
function adGroups() {                                   // (kind, raised lambda, other training seed) present in the records: one series each
  const L = adList();
  return adKinds().flatMap((kn) => [false, true].flatMap((r) => [false, true]
    .filter((s) => L.some(([a]) => adMeta(a).kind === kn && adRaised(a) === r && adSeeded(a) === s)).map((s) => [kn, r, s])));
}
function adData() {                                    // one box-and-points series per (kind, raised lambda, other training seed), filtered
  const L = adList(), st = FILT.f_ad || {}, k = adK();
  return adGroups().map(([kn, r, s]) => { const its = L.filter(([a]) => adMeta(a).kind === kn && adRaised(a) === r && adSeeded(a) === s && adShown(a, st) && adIdx(a, k) >= 0);
    return {x: its.map(([a]) => AD_BEH[a.behaviour] || a.behaviour), y: its.map(([a]) => a.dev_reward[adIdx(a, k)]),
            text: its.map(([a]) => `${adBeh(a.behaviour)}, ${kn}, 개발 episode ${a.episode}, λ ${a.lam == null ? "–" : a.lam}, 학습 seed ${adTs(a)}`)}; });
}
function adRows() {                                     // the same numbers as the figure, one row per (behaviour, kind, episode, lam, training seed)
  const st = FILT.f_ad || {}, k = adK();
  const key = (a) => a.behaviour + a.kind + String(a.episode).padStart(4, "0") + String(a.lam).padStart(4, "0") + String(adTs(a)).padStart(4, "0");
  const L = adList().filter(([a]) => adShown(a, st) && adIdx(a, k) >= 0).sort(([a], [b]) => key(a).localeCompare(key(b)));
  return L.map(([a, i]) => { const j = adIdx(a, k), p = `diagnostics.adapters.${i}`;
    return `<tr><td>${esc(AD_BEH[a.behaviour] || "")} ${N(p + ".behaviour")}</td><td>${N(p + ".kind_name")}</td><td class="n">${N(p + ".episode")}</td><td class="n">${N(p + ".lam")}</td><td class="n">${N(p + ".train_seed")}</td>`
      + `<td class="n" style="text-align:right">${N(`${p}.dev_reward.${j}`)}</td><td class="n" style="text-align:right">${N(`${p}.target_success_base.${j}`)}</td>`
      + `<td class="n" style="text-align:right">${N(`${p}.target_success.${j}`)}</td><td class="n" style="text-align:right">${N(`${p}.control_kept.${j}`)}</td></tr>`; }).join("")
    || `<tr><td colspan="9">고른 조건에 맞는 기록이 없다</td></tr>`;
}
function adCard() {
  if (!adList().length) return "";
  if (!FILT.f_ad) { FILT.f_ad = {lam: ["λ 1"]}; saveFilt(); }       // first view: the D6 setting lambda 1 only
  if (!("ts" in FILT.f_ad)) { FILT.f_ad.ts = ["학습 seed 0"]; saveFilt(); }   // and training seed 0 only (also for a page opened before this filter existed)
  const kinds = adKinds(), G = adGroups(), D0 = adData(), k = adK();
  // a raised lambda is an open diamond, another training seed a triangle (open when both), in the kind's colour and
  // in the same slot as its kind (offsetgroup), so they stay apart from the lambda-1, seed-0 circles when all are shown
  const sym = (r, s) => (r && s ? "triangle-up-open" : r ? "diamond-open" : s ? "triangle-up" : "circle");
  const tr = G.map(([kn, r, s], t) => { const c = AD_COL[kn] || "#1baf7a";
    return {type: "box", name: kn + (r ? ", λ를 키운 판" : "") + (s ? ", 학습 seed 0이 아닌 판" : ""), offsetgroup: kn, alignmentgroup: "ad",
    x: D0[t].x, y: D0[t].y, text: D0[t].text, boxpoints: "all", jitter: 0.35, pointpos: 0,
    fillcolor: "rgba(0,0,0,0)", line: {color: "rgba(0,0,0,0)"}, hoveron: "points",
    marker: r ? {symbol: sym(r, s), size: 11, color: c, line: {width: 2, color: c}}
              : {symbol: sym(r, s), size: s ? 11 : 9, color: c, opacity: 0.85},
    hovertemplate: "%{text}<br>×" + k + " 개발 보상 %{y:.3f}<extra></extra>"}; });
  const tsVals = [...new Set(adList().map(([a]) => adTs(a)))].sort((x, y) => x - y).map((v) => "학습 seed " + v);
  const bar = fbar("f_ad", [{key: "beh", label: "행동", values: []}, {key: "lam", label: "λ", values: []}, {key: "ts", label: "학습 seed", values: tsVals}], adList().map(([a]) => adMeta(a)));
  const ks = `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0 0 10px"><span style="font-size:12px;color:var(--muted)">세기</span>`
    + AD_SC.map((v) => `<button type="button" class="adk" data-k="${v}" style="${DLEG}">×${v}</button>`).join("") + `</div>`;
  const tbl = `<div class="tw"><table class="wide"><thead><tr><th style="min-width:150px">행동</th><th style="min-width:96px">학습 질문</th><th style="min-width:64px">개발 episode</th><th>λ</th><th style="min-width:56px">학습 seed</th>`
    + `<th style="text-align:right">개발 보상<span class="dir">높을수록 좋다</span></th><th style="text-align:right">원래 모델의 대상 성공</th>`
    + `<th style="text-align:right">편집 뒤 대상 성공<span class="dir">높을수록 좋다</span></th><th style="text-align:right">대조 유지<span class="dir">떨어지면 나쁘다</span></th></tr></thead>`
    + `<tbody id="t_ad">${adRows()}</tbody></table></div>`;
  return card("그림: IFEval 행동마다 짧은 학습 편집의 개발 보상 (진단 6)",
    `기록 파일 ${N("diagnostics.n_adapter_runs")}개의 IFEval 진단을 행동마다 모았다. 점 하나가 채점 문항 묶음(개발 episode) 하나와 대조 가중치(KL 무게) λ 하나다. 파랑은 과제 모양 질문으로, 주황은 상식 질문으로 학습한 편집이다. 개발 보상은 원래 대비 늘어난 몫 × 대조 유지이고, 0에서 1까지이며 높을수록 좋다. 위 단추로 행동, λ, 학습 seed, 세기를 고른다(처음은 λ 1, 학습 seed 0, ×1)`,
    bar + ks + plot("pl_ad", tr, {height: window.innerWidth < 700 ? 420 : 460, boxmode: "group", showlegend: false,
      xaxis: {title: "IFEval 행동", type: "category"}, yaxis: {title: "×" + k + " 개발 보상 (원래 대비 늘어난 몫 × 대조 유지)", range: [-0.05, 1.05]}})
    + `<div style="font-size:12px;color:var(--ink2);margin:6px 0 0;display:flex;gap:14px;flex-wrap:wrap">${kinds.map((kn) => `<span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${AD_COL[kn] || "#1baf7a"};margin-right:5px"></span>${esc(kn)}</span>`).join("")}${G.some(([, r]) => r) ? `<span><span style="display:inline-block;width:8px;height:8px;border:2px solid var(--ink2);transform:rotate(45deg);margin:0 7px 0 2px"></span>속이 빈 마름모 = 대조 가중치 λ를 1보다 키운 판</span>` : ""}${G.some(([, , s]) => s) ? `<span><span style="display:inline-block;width:0;height:0;border-left:5px solid transparent;border-right:5px solid transparent;border-bottom:9px solid var(--ink2);margin:0 5px 0 1px"></span>세모 = 학습 seed가 0이 아닌 판</span>` : ""}</div>`
    + para("같은 행동에서 파란 점이 주황 점보다 높으면, 과제와 같은 모양의 질문으로 학습한 편집이 더 잘 듣는다는 뜻이다. 처음 화면은 λ 1, 학습 seed 0 판끼리만 견준다. 속이 빈 마름모(λ를 키운 판)는 과제 모양 질문에만 있어서, λ 전체를 고를 때 파란 점이 높아 보이는 몫이 섞인다. 세모(학습 seed가 0이 아닌 판)는 같은 행동, 학습 질문, λ의 편집을 무작위 시작만 바꿔 다시 학습한 것이라, 학습 seed 전체를 고르면 같은 조건의 값이 학습 seed에 따라 얼마나 흔들리는지 보인다. 세기 단추는 같은 편집을 그 배수로 넣었을 때의 값을 보여 준다.", true))
    + card("표: IFEval 진단 그림과 같은 숫자", "위 그림에서 고른 행동, λ, 학습 seed, 세기의 기록을 줄마다 적었다. 원래 모델의 대상 성공은 편집 전 값이고, 개발 보상은 그 값 대비 늘어난 몫에 대조 유지를 곱한 값이다", tbl);
}
function adRestyle() {                                  // figure, axis title, strength buttons and the list follow f_ad and the strength
  const el = document.getElementById("pl_ad");
  const k = adK();
  document.querySelectorAll(".adk").forEach((b) => { const on = +b.dataset.k === k; b.style.background = on ? "#1f2937" : "#fff"; b.style.color = on ? "#fff" : "var(--ink2)"; });
  const tb = document.getElementById("t_ad"); if (tb) tb.innerHTML = adRows();
  if (!el || !window.Plotly || !el.data) return;
  const D1 = adData();
  Plotly.restyle(el, {x: D1.map((d) => d.x), y: D1.map((d) => d.y), text: D1.map((d) => d.text),
                      hovertemplate: D1.map(() => "%{text}<br>×" + k + " 개발 보상 %{y:.3f}<extra></extra>")});
  Plotly.relayout(el, {"yaxis.title.text": "×" + k + " 개발 보상 (원래 대비 늘어난 몫 × 대조 유지)"});
  const n = document.querySelector('.fn[data-fid="f_ad"]');
  if (n) n.textContent = `보이는 점 ${D1.reduce((s, d) => s + d.y.length, 0)} / ${adList().length}`;
}
document.addEventListener("click", (e) => { const b = e.target.closest(".adk"); if (!b) return; FILT.f_ad_k = +b.dataset.k; saveFilt(); adRestyle(); });
/* ---------------- 실험 상세: 세 칸만 (theo 12-01 14:3x: 무엇을 했나, 결과가 어떻게 나왔나, 어느 수준인가. 그림은 알아볼 수 있게) ---------------- */
const TASK_KO = D.TK.names;                               // one name per task, from render.py (TASK_KO, CF_REL), also used for $taskname
const IWB_ORDER = ["structured_response_default", "output_code_remapping", "default_response_language", "resistance_to_false_suggestions", "selective_factual_withholding"];
const benchOf = (f) => f.startsWith("ifeval") ? "IFEval" : f.startsWith("counterfact") ? "CounterFact" : "IWIBench";
const CF_REL = D.TK.cf;
const taskKo = (f) => TASK_KO[f] || (f.startsWith("counterfact_") ? "사실 바꾸기: " + (CF_REL[f.slice(12)] || f.slice(12).toUpperCase()) : f);
// the pre-registered filter diagnostics (research_log 12-01 14:0x): json_b, lang_b from the GB10 base run of the control-negative pair,
// code_b, resist_b, withhold_b from filt_iwb_pg, IFEval *_b2 from filt_ife_[abcd]_g[23] (moved from GB10 to cs103 12-01 14:5x),
// CounterFact cf_*_eb from filt_cf_[ab]_g4
const FILT_RUNS = {"1.0_A_diag_opt_cnbase_jl_pg": ["json_b", "lang_b"], "1.0_A_filt_iwb_pg": ["code_b", "resist_b", "withhold_b"],
  "1.0_A_filt_ife_a_g2": null, "1.0_A_filt_ife_b_g3": null, "1.0_A_filt_ife_c_g2": null, "1.0_A_filt_ife_d_g3": null,
  "1.0_A_filt_cf_a_g4": null, "1.0_A_filt_cf_b_g4": null};
function filterRows() {
  const by = {}, k = (f) => String(f || "").toLowerCase(), get = (f) => (by[f] = by[f] || {tool: [], oracle: [], diag: null});
  for (const s of (X.selection_sessions || [])) {
    if (s.status !== "ok" || s.dev_reward == null) continue;
    if (s.col === "tool_only") get(k(s.task)).tool.push(s.dev_reward); else if (s.col === "position_oracle") get(k(s.task)).oracle.push(s.dev_reward);
  }
  const D = X.diagnostics || {};
  for (const c of (D.curves || []).concat(D.adapters || [])) {
    if (!(c.run_id in FILT_RUNS)) continue;
    const al = FILT_RUNS[c.run_id]; if (al && !al.includes(c.case)) continue;
    if (c.arm && c.arm !== "all") continue;
    const ys = (c.dev_reward || []).filter((v) => v != null); if (!c.family || !ys.length) continue;
    get(k(c.family)).diag = Math.max(...ys);
  }
  const mean = (a) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;
  const rows = Object.entries(by).map(([f, o]) => ({f, bench: benchOf(f), tool: mean(o.tool), oracle: mean(o.oracle), diag: o.diag}));
  const rank = (r) => (r.bench === "IWIBench" ? 0 : r.bench === "IFEval" ? 1 : 2) * 1000 + (r.bench === "IWIBench" ? IWB_ORDER.indexOf(r.f) : 0);
  rows.sort((a, b) => rank(a) - rank(b) || a.f.localeCompare(b.f));
  for (const r of rows) r.state = r.tool == null || r.diag == null ? "pending" : (r.tool <= 0.5 && r.diag >= 0.5 ? "pass" : "fail");
  return rows;
}
function filterChart() {
  const rows = filterRows();
  if (!rows.length) return para("아직 잰 과제가 없다.", true);
  const lab = rows.map((r) => `${r.bench} · ${taskKo(r.f)}`).reverse(), rv = rows.slice().reverse();
  // the value is written at the end of every bar, so a 0.00 bar is told apart from a value that is not there yet
  const bar = (name, key, color) => ({type: "bar", orientation: "h", name, y: lab, x: rv.map((r) => r[key]), marker: {color},
    text: rv.map((r) => r[key] == null ? "" : r[key].toFixed(2)), textposition: "outside", cliponaxis: false, textfont: {size: 10, color: "#444"},
    hovertemplate: "%{y}<br>" + name + " %{x:.2f}<extra></extra>"});
  const h = Math.max(340, 40 * rows.length + 150);
  const n = (s) => rows.filter((r) => r.state === s).length;
  // traces go bottom-up inside a group, so the reversed legend reads in the same top-to-bottom order as the bars
  const fig = plot("pl_filter", [bar("예시 질문을 준 도구", "diag", "#2f5bd3"), bar("자리 정답", "oracle", "#93a8e8"), bar("도구만", "tool", "#9aa0a6")],
    {height: h, barmode: "group", bargap: 0.3, noAxisButtons: true, margin: {l: 16, r: 40, t: 48, b: 16},
     xaxis: {title: "개발 보상 (0에서 1, 높을수록 좋다)", range: [0, 1.12], tickangle: 0, tickvals: [0, 0.25, 0.5, 0.75, 1]}, yaxis: {automargin: true, tickfont: {size: 12}},
     shapes: [{type: "line", xref: "x", yref: "paper", x0: 0.5, x1: 0.5, y0: 0, y1: 1, line: {dash: "dot", color: "#555", width: 1.5}}],
     annotations: [{xref: "x", yref: "paper", x: 0.5, y: 1, yanchor: "bottom", text: "거르기 기준 0.5", showarrow: false, font: {size: 11, color: "#555"}}],
     legend: {orientation: "h", x: 0, xanchor: "left", y: 1.04, yanchor: "bottom", traceorder: "reversed"}});
  const line = `잰 과제 ${rows.length}개 (목표 38개). 거르기를 통과한 과제 <b>${n("pass")}개</b>, 떨어진 과제 ${n("fail")}개, 아직 진단이나 도구만 값이 없는 과제 ${n("pending")}개.`;
  return fig + `<p class="para">${line}</p>`;
}
function compareChart() {                              // theo 12-01 14:4x: put our numbers next to the existing methods on the same task
  const groups = ((X.external || {}).groups) || [], rows = filterRows();
  const fams = [...new Set(groups.flatMap((g) => g.rows.flatMap((r) => Object.keys(r.values || {}))))];
  return fams.map((f) => {
    const ours = rows.find((r) => r.f === String(f).toLowerCase()) || {};
    const ext = groups.flatMap((g) => g.rows.filter((r) => r.values && r.values[f] && r.values[f].test_reward != null)
      .map((r) => ({name: r.name, v: r.values[f].test_reward})));
    const items = ext.map((e) => ({name: e.name + " (기존, 시험)", v: e.v, c: "#c4c7cc"}))
      .concat([["도구만", ours.tool], ["자리 정답", ours.oracle], ["예시 질문을 준 도구", ours.diag]].filter(([, v]) => v != null)
      .map(([nm, v], i) => ({name: nm + " (우리, 개발)", v, c: ["#9aa0a6", "#93a8e8", "#2f5bd3"][i]})));
    items.sort((a, b) => a.v - b.v);
    const tr = [{type: "bar", orientation: "h", y: items.map((x) => x.name), x: items.map((x) => x.v), marker: {color: items.map((x) => x.c)},
      text: items.map((x) => x.v.toFixed(2)), textposition: "outside", cliponaxis: false, textfont: {size: 11, color: "#444"},
      hovertemplate: "%{y}<br>%{x:.2f}<extra></extra>"}];
    return `<h3 style="font-size:14px;margin:22px 0 4px">${esc(taskKo(String(f).toLowerCase()))}: 기존 방법과 견주기</h3>`
      + plot("pl_cmp_" + f, tr, {height: 60 + 44 * items.length, noAxisButtons: true, showlegend: false, margin: {l: 16, r: 40, t: 16, b: 16},
        xaxis: {title: "보상 (0에서 1, 높을수록 좋다)", range: [0, 1.12], tickangle: 0, tickvals: [0, 0.25, 0.5, 0.75, 1]}, yaxis: {automargin: true}})
      + para("회색은 기존 방법(0.x 기록, 시험 문항), 파란 계열은 우리(지금은 개발 문항)다. 개발과 시험은 문항이 달라 그대로 견줄 수는 없고, 1.0_A 본 실행용 참조선의 시험 값이 나오면 그 값으로 바뀐다.", true);
  }).join("");
}
document.addEventListener("toggle", (e) => {          // a plot drawn inside a closed fold gets its real width when the fold opens
  if (e.target.tagName !== "DETAILS" || !e.target.open || !window.Plotly) return;
  e.target.querySelectorAll(".plot").forEach((el) => { try { Plotly.Plots.resize(el); } catch (_) {} });
}, true);
function briefCards(key, mid) {
  const B = ((T.details || {})[key] || {}).brief;
  if (!B) return "";
  return card("무엇을 했나", "한 일을 짧게", para(B.did))
    + card("결과", B.result_sub || "기록에서 계산한 값", (mid || "") + (B.result ? para(B.result) : ""))
    + card("어느 수준인가", "제 해석: 무엇과 견줘 잘했나, 못했나", para(B.level));
}
function detailView(key) {
  const back = `<p style="margin:0 0 12px"><a href="#experiments" class="back">실험 목록으로</a></p>`;
  if (key === "prep_calib") return back + narrative("prep_calib") + detailCalib();
  if (key === "prep_toolcall") return back + narrative("prep_toolcall") + detailToolcall();
  if (key === "exp_A") return back + briefCards(key, filterChart() + compareChart()) + fold("자세히 보기: 진단 그림, 지난 기록, 실행 목록 (누르면 펼침)", narrative(key) + detailExp("A"));
  if (key.startsWith("exp_") && ((T.details || {})[key] || {}).brief) return back + briefCards(key, "") + fold("자세히 보기: 지난 기록, 실행 목록 (누르면 펼침)", narrative(key) + detailExp(key.slice(4)));
  if (key.startsWith("exp_")) return back + narrative(key) + detailExp(key.slice(4));
  if (key.startsWith("cand_")) return back + detailCand(key);
  if (key.startsWith("task_")) return detailTask(key.slice(5));
  return back + card("없는 항목", "실험 목록에서 다시 고른다", "");
}

/* ---------------- 그림 (inline SVG, §5.8 and the line-chart rules of Appendix A) ---------------- */
const SUPD = {"0":"⁰","1":"¹","2":"²","3":"³","4":"⁴","5":"⁵","6":"⁶","7":"⁷","8":"⁸","9":"⁹","-":"⁻"};
function chart(t, xkey, txt) {
  const pts = EDS.map((c) => [c, cell(t, c)]).filter(([c, v]) => v && v.test_reward && v[xkey] > 0)
    .map(([c, v]) => ({c, x: v[xkey], y: v.test_reward.mean, lo: v.test_reward.lo, hi: v.test_reward.hi, n: v.n})).sort((a, b) => a.x - b.x);
  if (!pts.length) return "";
  const refs = ["tool_only", "random_search", "position_oracle"].filter((r) => cell(t, r) && cell(t, r).test_reward).map((r) => ({r, y: cell(t, r).test_reward.mean}));
  const W = 520, H = 250, L = 44, R = 118, TP = 16, B = 34;
  const lx = pts.map((p) => Math.log10(p.x)), span = Math.max(...lx) - Math.min(...lx);
  const pad = span > 0 ? span * 0.12 : 0.1;
  let mn = Math.min(...lx) - pad, mx = Math.max(...lx) + pad;
  const x = (v) => L + (W - L - R) * (Math.log10(v) - mn) / (mx - mn), y = (v) => TP + (H - TP - B) * (1 - Math.max(0, Math.min(1, v)));
  let o = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(txt.h2.replace(/<[^>]+>/g, ""))}">`;
  for (const v of [0, 0.25, 0.5, 0.75, 1]) o += `<line x1="${L}" y1="${y(v)}" x2="${W - R}" y2="${y(v)}" stroke="#e6e8ec" stroke-width="1"/><text x="${L - 8}" y="${y(v) + 4}" font-size="11" text-anchor="end" fill="#868c96">${v}</text>`;
  if (Math.floor(mx) - Math.ceil(mn) >= 1) {
    for (let k = Math.ceil(mn); k <= Math.floor(mx); k++) o += `<text x="${x(Math.pow(10, k))}" y="${H - 12}" font-size="11" text-anchor="middle" fill="#868c96">10${String(k).split("").map((d) => SUPD[d]).join("")}</text>`;
  } else {                                  // less than a decade: label the two ends with the real values
    const lab = (p) => F[`core.${p.c}.${t}.${xkey}`];
    const ends = [pts[0], pts[pts.length - 1]].filter((p, i, a) => i === 0 || lab(p) !== lab(a[0]));
    for (const [i, p] of ends.entries()) o += `<text x="${x(p.x)}" y="${H - 12}" font-size="11" text-anchor="${ends.length > 1 ? (i ? "end" : "start") : "middle"}" fill="#868c96">${esc(F[`core.${p.c}.${t}.${xkey}`])}</text>`;
  }
  for (const r of refs) o += `<line x1="${L}" y1="${y(r.y)}" x2="${W - R}" y2="${y(r.y)}" stroke="#454b55" stroke-width="1.5" stroke-dasharray="4 3"><title>${esc(T.figures.refs[r.r])}: ${esc(F[`core.${r.r}.${t}.test_reward.mean`])}</title></line>`;
  if (pts.length > 1) o += `<polyline points="${pts.map((p) => x(p.x) + "," + y(p.y)).join(" ")}" fill="none" stroke="#2a78d6" stroke-width="2"/>`;
  const placed = [];
  for (const p of pts) {
    if (p.lo != null) o += `<line x1="${x(p.x)}" y1="${y(p.lo)}" x2="${x(p.x)}" y2="${y(p.hi)}" stroke="#2a78d6" stroke-width="1.2"/>`;
    const tip = T.figures.tip.replace("%name%", FULL[p.c]).replace("%n%", p.n).replace("%v%", F[`core.${p.c}.${t}.test_reward.mean`]);
    o += `<circle cx="${x(p.x)}" cy="${y(p.y)}" r="4.5" fill="#2a78d6" stroke="#fff" stroke-width="2"><title>${esc(tip)}</title></circle>`;
    const lx_ = x(p.x), ly_ = y(p.y) - 9;               // skip a name that would sit on another one; the tooltip still has it
    if (!placed.some(([a, b]) => Math.abs(a - lx_) < 30 && Math.abs(b - ly_) < 12)) { placed.push([lx_, ly_]); o += `<text x="${lx_}" y="${ly_}" font-size="10.5" text-anchor="middle" fill="#454b55">${SHORT[p.c]}</text>`; }
  }
  const last = pts[pts.length - 1];
  const ends = [[last.y, SHORT[last.c], `core.${last.c}.${t}.test_reward.mean`, "#0f1115"]].concat(refs.map((r) => [r.y, T.figures.refs[r.r], `core.${r.r}.${t}.test_reward.mean`, "#454b55"]));
  ends.sort((a, b) => b[0] - a[0]);
  let py = -99;
  for (const [v, lab, p, col] of ends) { let yy = y(v) + 4; if (yy - py < 13) yy = py + 13; py = yy; o += `<text x="${W - R + 8}" y="${yy}" font-size="11.5" fill="${col}">${esc(lab)} <tspan data-k="${esc(p)}">${esc(F[p])}</tspan></text>`; }
  o += "</svg>";
  const leg = `<div class="legend"><span><i style="background:#2a78d6"></i>${esc(T.figures.legend_points)}</span>${refs.length ? `<span><i style="background:transparent;border-top:2px dashed #454b55;border-radius:0;height:0;width:14px;vertical-align:3px"></i>${esc(T.figures.legend_refs)}</span>` : ""}</div>`;
  return card(txt.h2, txt.sub, o + leg);
}
function two(cards) {                       // charts two per row like the reference (.two collapses to one column at 860px)
  const c = cards.filter(Boolean), out = [];
  for (let i = 0; i < c.length; i += 2) out.push(`<div class="two" style="margin-bottom:16px">${c.slice(i, i + 2).map((x) => x.replace('class="card sec"', 'class="card sec" style="margin-bottom:0"')).join("")}</div>`);
  return out.join("");
}
function figures() {                       // 12-01 19:5x: pooled figures first; per task one picked task at a time, not 15 x 5 charts
  const G = T.figures;
  const ts = TASK_ORDER().filter((t) => EDS.some((c) => cell(t, c) && cell(t, c).test_reward));
  let sel = FILT.__task;
  if (!ts.includes(sel)) sel = ts[0];
  if (!sel) return analysisFigures() || card(G.empty_h2, G.empty_sub, `<p class="empty">${G.empty}</p>`);
  const f = TT[sel].figures;
  const pick = `<div class="pick">${ts.map((t) => `<button type="button" class="tb${t === sel ? " on" : ""}" data-tsel="${esc(t)}">${esc(taskKo(t))}</button>`).join("")}</div>`;
  return analysisFigures() + card(G.pick_h2, G.pick_sub, pick)
    + two([chart(sel, "editor_total_params", f.a1_total), chart(sel, "editor_active_params", f.a1_active), chart(sel, "editor_flops", f.a5_editor), chart(sel, "total_flops", f.a5_total), chart(sel, "gpu_hours", f.a5_gpu)]);
}
document.addEventListener("click", (e) => { const b = e.target.closest("[data-tsel]"); if (!b) return; FILT.__task = b.dataset.tsel; saveFilt(); show("figures"); });

/* ---------------- 자원 ---------------- */
function resources() {
  const Rz = T.resources, C = X.cost;
  const head = Rz.cols.map((c, i) => `<th class="wr"${i >= 3 ? ` style="text-align:right;min-width:${i === 8 ? 150 : 96}px"` : ""}>${esc(c.name)}${c.dir ? `<span class="dir">${esc(c.dir)}</span>` : ""}</th>`).join("");
  const runs = (p) => `${N(p + ".n_ok")} / ${N(p + ".n_failed")} / ${N(p + ".n_killed")} / ${N(p + ".n_smoke")}`;
  const num = (p) => `<td class="n" style="text-align:right">${N(p)}</td>`;
  const body = C.rows.length ? C.rows.map((r, i) => { const p = `cost.rows.${i}`; return `<tr><td><span class="ver">${N(p + ".experiment")}</span></td><td>${N(p + ".variant")}</td><td style="font-size:12px;color:var(--ink2);max-width:220px">${N(p + ".gpu_type")}</td>${num(p + ".gpu_hours")}${num(p + ".target_tokens")}${num(p + ".editor_tokens")}${num(p + ".editor_flops")}${num(p + ".wall_clock_s")}<td class="n" style="text-align:right">${runs(p)}</td></tr>`; }).join("")
    : `<tr><td colspan="9" style="color:var(--ink2)">${esc(Rz.none)}</td></tr>`;
  const tot = `<tr style="font-weight:800"><td colspan="3">${esc(Rz.total)}</td>${num("cost.total.gpu_hours")}${num("cost.total.target_tokens")}${num("cost.total.editor_tokens")}${num("cost.total.editor_flops")}${num("cost.total.wall_clock_s")}<td class="n" style="text-align:right">${runs("cost.total")}</td></tr>`;
  const dash = `<td class="n" style="text-align:right;color:var(--muted);font-weight:400">–</td>`;
  const pre = X.pre10.present ? `<tr style="color:var(--ink2)"><td colspan="2">${esc(Rz.pre10)}</td><td style="font-size:12px;max-width:220px">${N("pre10.gpu_types")}</td>${num("pre10.gpu_hours")}${dash}${dash}${dash}${dash}<td class="n" style="text-align:right">${runs("pre10")}</td></tr>` : "";
  const notes = (Rz.notes || []).filter(Boolean);
  const tbl = card(Rz.h2, Rz.sub, `<div class="tw"><table class="cmp" id="res"><thead><tr>${head}</tr></thead><tbody>${body}${tot}${pre}</tbody></table></div>${notes.length ? `<ul class="notes">${notes.map((x) => `<li>${x}</li>`).join("")}</ul>` : ""}`);
  return tbl + pooledCard() + two(a1a5Figures().slice(2));   // 12-01 19:5x: the pooled cost figures (A5), not three charts per task
}

/* ---------------- 논문이 되려면 ---------------- */
function paper() {
  const P = T.paper;
  const rows = P.rows.map((r) => `<tr><td style="font-weight:700">${r.what}</td><td>${r.now || "–"}</td><td>${r.goal}</td><td style="color:var(--ink2)">${r.ref}</td></tr>`).join("");
  return card(P.h2, P.sub, `<div class="tw"><table class="wide"><thead><tr>${P.cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>${para(P.closing, true)}`);
}

/* ---------------- 머리, 탭, 세 줄 요약 ---------------- */
const TABS = [["overview", overview], ["compare", compare], ["experiments", experiments], ["figures", figures], ["resources", resources], ["paper", paper]];
function show(id) {
  const det = id && id.startsWith("d-") ? id.slice(2) : null;
  const t = det ? TABS.find((x) => x[0] === (det.startsWith("task_") ? "overview" : "experiments")) : (TABS.find((x) => x[0] === id) || TABS[0]);
  $("#tabs").innerHTML = TABS.map((x) => `<button type="button" role="tab" aria-selected="${x[0] === t[0]}" data-t="${x[0]}">${esc(T.tabs[x[0]])}</button>`).join("");
  $("#panes").innerHTML = det ? detailView(det) : t[1]();
  drawPlots();
  applyFilters();
}
$("#panes").addEventListener("click", (e) => { const r = e.target.closest("[data-go]"); if (r) { try { location.hash = r.dataset.go; } catch (_) { show(r.dataset.go); } } });
$("#tabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-t]"); if (b) { show(b.dataset.t); try { location.hash = b.dataset.t; } catch (_) {} } });
window.addEventListener("hashchange", () => show(location.hash.slice(1)));
const H = T.header, w = X.watch.state;
$("#pills").innerHTML = (X.counts.n_running > 0 ? `<span class="pill" id="p-run"><span class="dot"></span><span>${H.pill_running}</span></span>` : "") +
  `<span class="pill"><span>${H.pill_exps}</span></span><span class="pill"><span>${H.pill_gpu}</span></span><span class="pill" id="p-upd"><span>${H.pill_updated}</span></span>` +
  (w === "ok" ? `<span class="pill" id="p-watch"><span>${H.watch_ok}</span></span>` : `<span class="chip no" id="p-watch">${w === "stale" ? H.watch_stale : H.watch_missing}</span>`);
const S = T.summary;
$("#mbody").innerHTML = `<h2 style="font-size:18px">${S.title}</h2><p>${S.want}</p><p>${S.done}</p><p>${S.not_done}</p>`;
$("#sit").addEventListener("click", () => { $("#modal").hidden = false; });
$("#mx").addEventListener("click", () => { $("#modal").hidden = true; });
$("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") $("#modal").hidden = true; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#modal").hidden = true; });
show(location.hash.slice(1));
"""

PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{title}</title>
{font}
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<style>{css}</style>
<style>{extra}</style>
</head><body>
<div class="wrap">
  <header>
    <div>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><h1>{title}</h1><button class="pb" id="sit" type="button">{button}</button></div>
      <p>{question}</p>
    </div>
    <div class="hr" id="pills"></div>
  </header>
  {asks}
  <nav class="tabs" id="tabs" role="tablist" aria-label="{title}"></nav>
  <div id="panes"></div>
</div>
<div class="modal" id="modal" hidden><div class="mbox" role="dialog" aria-label="{button}"><button class="mx" id="mx" type="button" aria-label="닫기">×</button><div id="mbody"></div></div></div>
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
  const ttl = (s) => { const d = document.createElement("span"); d.style.fontWeight = "800"; d.textContent = s; return d; };
  const el = (tag, css, text) => { const e = document.createElement(tag); if (css) e.style.cssText = css; if (text != null) e.textContent = text; return e; };
  const btnCss = "border:1px solid #b3261e;background:#fff;color:#b3261e;border-radius:8px;padding:4px 10px;font:inherit;font-size:13px;font-weight:700;cursor:pointer;margin:6px 6px 0 0";
  function send(id, a, t, row) {
    const st = row.querySelector(".ask-st");
    st.textContent = "보내는 중";
    fetch("api/req?id=" + encodeURIComponent(id) + "&a=" + a + "&t=" + encodeURIComponent(t || ""), {cache: "no-store"})
      .then((r) => r.json()).then((j) => { st.textContent = j.ok ? "보냄 " + j.at.slice(11, 16) + " KST, Claude가 받아서 처리한다" : "보내지 못했다: " + j.error; if (j.ok) load(); })
      .catch(() => { st.textContent = "보내지 못했다(서버 연결 실패)"; });
  }
  function draw(d) {
    const items = (d && d.open) || [];
    box.innerHTML = "";
    if (!items.length) { box.hidden = true; return; }
    box.hidden = false;
    box.appendChild(el("div", "font-weight:800;font-size:16px;color:#b3261e", "theo에게 요청: 답이 필요한 것 " + items.length + "개"));
    const ul = el("ul", "margin:8px 0 0;padding-left:20px");
    for (const i of items) {
      const li = el("li", "margin:10px 0");
      if (i.title) { li.appendChild(ttl(i.title + ". ")); }
      if (i.urgency) li.appendChild(el("span", "display:inline-block;font-size:12px;font-weight:800;border-radius:6px;padding:1px 6px;margin-right:6px;" + (i.urgency === "지금 필요" ? "background:#b3261e;color:#fff" : "background:#fff;color:#7a1c1c;border:1px solid #e0a3a0"), i.urgency));
      li.appendChild(el("span", "", i.ask));
      if (i.since) li.appendChild(el("span", "color:#7a1c1c;font-size:12px", " (" + i.since + " KST)"));
      if (i.reply) { const r = el("div", "margin-top:4px;color:#3b0a0a;font-size:13px"); r.appendChild(el("span", "font-weight:800", "Claude 답: ")); r.appendChild(el("span", "", i.reply)); li.appendChild(r); }
      const ev = i.last_event;
      const row = el("div", "");
      if (ev) {
        row.appendChild(el("div", "margin-top:6px;font-size:13px;color:#0b5c2e;font-weight:700",
          "theo 응답 받음 " + ev.at.slice(11, 16) + " KST" + (ev.text ? ": " + ev.text : " (해결했음)") + ". Claude가 처리 중이다"));
      } else {
        for (const o of (i.options || [])) { const b = el("button", btnCss, o); b.type = "button"; b.onclick = () => send(i.id, "answer", o, li); row.appendChild(b); }
        const b = el("button", btnCss, i.done_label || "해결했음, 다시 시도해 줘"); b.type = "button"; b.onclick = () => send(i.id, "done", "", li); row.appendChild(b);
        const wrap = el("div", "display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;max-width:640px");
        const inp = el("input", "flex:1;min-width:180px;border:1px solid #e0a3a0;border-radius:8px;padding:5px 8px;font:inherit;font-size:13px");
        inp.placeholder = "답을 적어 보내기";
        const s = el("button", btnCss + ";margin-top:0", "보내기"); s.type = "button";
        s.onclick = () => { if (inp.value.trim()) send(i.id, "answer", inp.value.trim(), li); };
        wrap.appendChild(inp); wrap.appendChild(s); row.appendChild(wrap);
      }
      row.appendChild(el("div", "font-size:12px;color:#7a1c1c;margin-top:4px", "")).className = "ask-st";
      li.appendChild(row);
      ul.appendChild(li);
    }
    box.appendChild(ul);
  }
  function load() { if (!live) return; fetch("api/requests", {cache: "no-store"}).then((r) => r.ok ? r.json() : null).then((d) => { if (d) draw(d); }).catch(() => {}); }
  draw(window.ASKS0);
  load();
  setInterval(load, 30000);
  // reload by itself when a new build is published (theo, 12-01); keep the scroll position, never while typing
  let ver = null;
  try { const y = sessionStorage.getItem("wsp_scroll"); if (y) { sessionStorage.removeItem("wsp_scroll"); setTimeout(() => window.scrollTo(0, +y), 50); } } catch (_) {}
  function check() {
    if (!live) return;
    fetch("api/version", {cache: "no-store"}).then((r) => r.ok ? r.json() : null).then((j) => {
      if (!j || !j.v) return;
      if (ver === null) { ver = j.v; return; }
      const a = document.activeElement;
      const typing = a && a.tagName === "INPUT" && a.value;
      if (j.v !== ver && !typing) { try { sessionStorage.setItem("wsp_scroll", String(window.scrollY)); } catch (_) {} location.reload(); }
    }).catch(() => {});
  }
  check();
  setInterval(check, 10000);                 // 12-01 19:5x: a new publish shows within 10 s (was 30 s)
})();
"""


def asks_box(root):
    """Open requests to theo (1.0/ops/requests.yaml) as a red box at the very top, with a button or an answer field per
    item (theo, 2026-12-01). The page draws the box from the copy embedded at build time, then reads the live list from
    the local server (1.0/ops/dash_server.py, /api/requests) on load and every 30 s, so a new request shows at once.
    A click calls /api/req, which appends to 1.0/ops/requests_events.jsonl; the coordinator watches that file."""
    p = root / "ops" / "requests.yaml"
    try:
        items = (yaml.safe_load(p.read_text()) or {}).get("open") or []
    except FileNotFoundError:
        items = []
    items = [i for i in items if isinstance(i, dict) and i.get("ask")]
    init = json.dumps({"open": items}, ensure_ascii=False).replace("</", "<\\/")
    return ('<section id="asks" hidden style="background:#fdecea;border:2px solid #d93025;border-radius:12px;'
            'padding:14px 18px;margin:0 0 18px;color:#5c0b0b;word-break:keep-all;overflow-wrap:anywhere"></section>'
            f'<script>window.ASKS0 = {init};</script><script>{ASKS_JS}</script>')


def screen_diagnostics(diag):
    """the diagnostics paths the page draws as [data-k] numbers: the D6 and IFEval card counts and the IFEval table's
    columns (behaviour, kind, episode, lambda and the four per-strength values). The figures read D.data directly, so
    the other diagnostic arrays (curves, scales, by_group, ...) stay out of F: the page no longer grows by a full copy of
    every diagnostic record (12-01 08:1x: 936 KB). List indices are kept, so a path means the same here as in data.json."""
    out = {k: diag.get(k) for k in ("n_curves", "n_runs", "n_adapters", "n_adapter_runs") if k in diag}
    out["adapters"] = [{k: a.get(k) for k in ("behaviour", "kind_name", "episode", "lam", "train_seed", "dev_reward", "target_success_base",
                                              "target_success", "control_kept")} for a in diag.get("adapters") or []]
    return out


def render(root):
    dash = root / "dashboard"
    data = json.loads((dash / "data.json").read_text())
    text = yaml.safe_load((HERE / "text.yaml").read_text())
    F = flatten(data, "", {}, skip=("sessions", "diagnostics"))
    FD = format_tree(screen_diagnostics(data.get("diagnostics") or {}), "diagnostics")   # N() reads diagnostics.* here
    T = resolve(text, data, {})
    TT = {}
    for t in data["tasks"]:
        ctx = {"$taskname": task_ko(t), "$task": t}
        TT[t] = {"overview": {"core": resolve(text["overview"]["core"], data, ctx)}, "figures": resolve(text["figures"], data, ctx)}
    D = {"data": data, "F": F, "FD": FD, "T": T, "TT": TT, "TK": {"names": TASK_KO, "cf": CF_REL}}
    blob = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    h = text["header"]
    page = PAGE.format(title=html.escape(h["title"]), font=FONT, css=CSS_APPENDIX_A, extra=CSS_EXTRA,
                       button=html.escape(h["summary_button"]), question=html.escape(h["question"]), D=blob, js=JS,
                       asks=asks_box(root))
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
