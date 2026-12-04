"""Slides 10 to 18: what the gate learned, rule against rule, stacking N rules, and what comes next."""
import json, os
from parts import *
from slides_a import S, SLIDES, sci, card, model  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
G = json.load(open(os.path.join(HERE, "data_gscale.json")))
CUR = G["curve"]
MO = G.get("merge_overhead", {})


def gv(arm, bundle, key):
    r = (CUR.get(arm) or {}).get(bundle)
    return None if not r else r.get(key)


# ---------------------------------------------------------------- 10 question 2
DOMS = [("Wikipedia", 0.034), ("code", 0.104), ("math", 0.078), ("chat", 0.085)]


def _q2fig():
    o = ""
    for i, (d, _) in enumerate(DOMS):
        y = 40 + i * 120
        o += f'<rect x="10" y="{y}" width="230" height="80" rx="14" class="card-b"/>' + T(125, y + 51, d, 30, "md", anchor="middle")
        o += f'<path d="M250,{y+40} H300" class="s-m f-none" stroke-width="3"/>'
        o += f'<circle cx="332" cy="{y+40}" r="30" class="valve"/>'
        if i == 0:
            o += f'<path d="M312,{y+40} H352" class="s-ink f-none" stroke-width="5" stroke-linecap="round"/>'
            o += T(378, y + 50, "trained shut", 26, "m")
        else:
            o += T(332, y + 51, "?", 32, "md", anchor="middle")
    return f'<svg class="qfig" width="560" height="540" viewBox="0 0 560 540" aria-hidden="true">{o}</svg>'


S("q2", "Question 2", '''
<div class="q"><p class="qn">Question 2</p>
<p class="qt">A guard dog is trained to stay quiet when the family comes home. It never barks at the family. Has it learned who is a stranger?</p>
<p class="q2 rise" data-step="1">How would you find out, without waiting for a burglar?</p></div>''' + _q2fig(), steps=1, h1=False, css='''
.sl-q2 .qt{font-size:62px}
.sl-q2 .valve{fill:var(--paper);stroke:var(--acc);stroke-width:3}
.sl-q2 .card-b{fill:var(--paper);stroke:var(--ink2);stroke-width:2}
''')


# ---------------------------------------------------------------- 11 what the gate learned
def _detector():
    o = ""
    base_y, hmax = 360, 270
    xs = [80, 480, 880, 1280]
    o += f'<path d="M20,{base_y} H1640" class="s-ink f-none" stroke-width="2"/>'
    o += T(0, 34, "Mean gate value, cheap gate", 28, "md")
    for i, ((d, g), x) in enumerate(zip(DOMS, xs)):
        h = hmax * g / 0.11
        cls = "bar k" if i == 0 else "bar"
        o += f'<rect x="{x}" y="{base_y-h:.0f}" width="220" height="{h:.0f}" rx="5" class="{cls} gbar" style="--d:{i*0.12:.2f}s"/>'
        o += T(x + 110, base_y - h - 18, f"{g:.3f}", 34, "md", anchor="middle")
        o += T(x + 110, base_y + 46, d, 32, "", anchor="middle")
    o += T(80 + 110, base_y + 86, "trained to close here", 24, "m", anchor="middle")
    # step 2: where the damage lands
    o += '<g data-step="2">'
    o += T(0, 520, "Perplexity change", 28, "md")
    for (d, p), x in zip([("Wikipedia", "+0.3%"), ("code", "+0.1%"), ("math", "−0.1%"), ("chat", "−8.3%")], xs):
        o += T(x + 110, 580, p, 40, "md", anchor="middle")
    o += T(1280 + 110, 632, "format tokens −57.8%", 30, "a md", anchor="middle")
    o += T(1280 + 110, 672, "content tokens −5.3%", 30, "g", anchor="middle")
    o += '</g>'
    return svg(o, 700, "Gate values by domain: low only on Wikipedia; damage concentrates on chat format tokens")


S("detector", "What the gate learned", _detector(), steps=2,
  fn="Cheap gate, 19 edits, first seed, RTX PRO 6000 (1.1_OOD_v9gatec). Format tokens: the chat template around each turn. "
     "The full gate shows the same shape: 0.025, 0.094, 0.068, 0.075.", css='''
.sl-detector .gbar{transform-box:fill-box;transform-origin:50% 100%;transform:scaleY(0);transition:transform .7s cubic-bezier(.3,.8,.2,1);transition-delay:var(--d)}
.sl-detector.ge1 .gbar{transform:scaleY(1)}
.sl-detector .body svg>text,.sl-detector .body svg>g>text{}
.sl-detector[data-now="0"] svg text{opacity:0}
.sl-detector[data-now="0"] svg text:first-of-type{opacity:1}
''')
# step 1 shows the bars; step 0 shows only the axis title
SLIDES[-1]["steps"] = 2


# ---------------------------------------------------------------- 12 rule against rule
def _matrix():
    n, c = 6, 70
    o = '<g transform="translate(0 44)">'
    vals = [[1.0 if i == j else (0.18 + 0.12 * ((i * 7 + j * 3) % 5) / 4) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            v = vals[i][j]
            o += f'<rect x="{j*c}" y="{i*c}" width="{c-6}" height="{c-6}" rx="6" class="mx" style="opacity:{0.15+0.85*v:.2f}"/>'
    o += '</g>'
    o += T(0, 40 + n * c + 40, "row: one edit alone", 24, "m") + T(0, 40 + n * c + 74, "column: questions of one rule", 24, "m")
    o += T(0, -14, "Effect of each edit", 26, "md") + T(0, 18, "on each rule’s questions", 26, "md")
    return f'<svg class="mxf" width="440" height="600" viewBox="0 -40 440 600" aria-hidden="true">{o}</svg>'


def _tbl_x():
    rows = [("LoRA rank 8, same data", "<b>0.235</b>", "<b>0.229</b>"),
            ("rank-1 + general-text KL", "0.329", "0.318"),
            ("rank-1 + gate", "0.339", "0.332"),
            ("rank-1 + cheap gate", "0.374", "0.361"),
            ("rank-1 edit", "0.393", "0.379")]
    h = '<tr><th>Off-diagonal ÷ diagonal</th><th>RTX PRO 6000</th><th>RTX A6000</th></tr>'
    b = "".join(f'<tr{" class=last" if i == len(rows)-1 else ""}><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td></tr>' for i, r in enumerate(rows))
    return f'<table class="bt tx">{h}{b}</table>'


S("xint", "Cross-interference between rules", _matrix() + f'<div class="xr">{_tbl_x()}</div>' + '''
<p class="xl" data-step="2">Feeding other rules’ chat prompts to the gate as negatives does not fix it:
the gate separates target from non-target chat by 0.027 on average, below 0.1 on all 10 tasks.</p>''', steps=2,
  fn="Matrix drawn as an illustration. Values: KL(original, edit i) on rule j’s test prompts, mean over answer tokens. Two seeds on two GPUs, kept in separate columns; the order of the five methods is the same in both.",
  css='''
.mxf{position:absolute;left:0;top:10px}
.mx{fill:var(--ink2)}
.xr{position:absolute;left:560px;top:0;width:1140px}
.tx td:first-child{width:520px}
.sl-xint[data-now="1"] .tx tr:nth-child(2) td,.sl-xint[data-now="2"] .tx tr:nth-child(2) td{background:var(--acc-soft)}
.xl{position:absolute;left:560px;top:560px;width:1140px;font-size:30px;line-height:1.4;margin:0;color:var(--ink2)}
''')
SLIDES[-1]["steps"] = 2


# ---------------------------------------------------------------- 13 two ways to combine edits
def _mrange():
    vals = [v.get("merge_flops") for arm in ("lora2rm", "v9regmean") for b, v in (MO.get(arm) or {}).items()
            if b.endswith(("N20", "N50")) and v.get("merge_flops")]
    lo, hi = min(vals), max(vals)
    e = len(str(int(lo))) - 1
    return f"{lo/10**e:.0f} to {hi/10**e:.0f} × 10<sup>{e}</sup>"


def _chips():
    o = ""
    labs = ["1", "2", "3", "…", "N"]
    for i, l in enumerate(labs):
        x = 0 + i * 150
        if l == "…":
            o += T(x + 60, 58, "…", 40, "m", anchor="middle")
            continue
        o += f'<rect x="{x}" y="14" width="120" height="70" rx="12" class="card-b"/>'
        o += T(x + 60, 60, "ΔW" + sub("", l), 32, "md", anchor="middle")
    return f'<svg width="760" height="100" viewBox="0 0 760 100" aria-hidden="true">{o}</svg>'


S("combine", "Two ways to combine edits", f'''
<div class="cmb-top">{_chips()}<p>N edits, each trained alone on its own rule</p></div>
<div class="cmb">
 <div class="col" data-step="1"><p class="h">Sum</p>
  <p class="f">W + ΔW<sub>1</sub> + ΔW<sub>2</sub> + … + ΔW<sub>N</sub></p>
  <p class="d">Nothing to compute. A gated edit keeps its own gate.</p>
  <p class="c">merge cost: <b>0</b> FLOPs</p></div>
 <div class="col" data-step="2"><p class="h">RegMean</p>
  <p class="f">W* = (Σ G<sub>i</sub>)<sup>−1</sup> Σ G<sub>i</sub> W<sub>i</sub></p>
  <p class="d">One weight that acts like edit i on edit i’s own inputs. G<sub>i</sub> is the Gram matrix of those inputs.</p>
  <p class="c">merge cost: <b>{_mrange()}</b> FLOPs for 20 to 50 rules</p></div>
</div>''', steps=2,
  fn="RegMean: Jin et al., ICLR 2023. Merge FLOPs as recorded for the Gram matrices, the solve and the right-hand side (1.1_GSCALE_* runs).",
  css='''
.cmb-top{position:absolute;left:0;top:10px;display:flex;align-items:center;gap:40px}
.cmb-top p{font-size:30px;color:var(--ink2);margin:0}
.cmb-top .card-b{fill:var(--paper);stroke:var(--ink2);stroke-width:2}
.cmb{position:absolute;left:0;top:200px;width:1700px;display:flex;gap:120px}
.cmb .col{width:790px;border-top:2.5px solid var(--ink);padding-top:30px}
.cmb .h{font-size:44px;font-weight:600;margin:0 0 34px}
.cmb .f{font-size:46px;margin:0 0 40px;white-space:nowrap}
.cmb .d{font-size:32px;line-height:1.4;color:var(--ink2);margin:0 0 40px;min-height:135px}
.cmb .c{font-size:34px;margin:0}
.cmb .c b{font-weight:600}
''')


# ---------------------------------------------------------------- 14 stacking N rules: curve
ARMS = [("v9", "rank-1, summed", "m"), ("lora2", "LoRA, summed", "g"),
        ("lora2rm", "RegMean, LoRA or rank-1", "ink"), ("v9gatec", "cheap gate, summed", "acc")]
CHAIN = {"I": ["I_N7", "I_N20", "I_N50"], "II": ["II_N6", "II_N20", "II_N50"]}


def _curve():
    o = ""
    pw, ph, top = 700, 470, 120
    for ci, (ch, bns) in enumerate(CHAIN.items()):
        x0 = 120 + ci * (pw + 180)
        o += T(x0, top - 36, f"Chain {ch}", 30, "md")
        o += f'<path d="M{x0},{top} V{top+ph} H{x0+pw}" class="s-ink f-none" stroke-width="2"/>'
        for v in (0, 0.5, 1.0):
            y = top + ph - ph * v
            o += f'<path d="M{x0},{y:.0f} H{x0+pw}" class="s-line f-none" stroke-width="1"/>' if v else ""
            o += T(x0 - 16, y + 9, f"{v:.1f}", 24, "m", anchor="end")
        xs = [x0 + 60, x0 + 60 + (pw - 120) * 13 / 43, x0 + pw - 60]
        for k, (b, x) in enumerate(zip(bns, xs)):
            o += T(x, top + ph + 42, b.split("_N")[1], 26, "g", anchor="middle")
        o += T(x0 + pw / 2, top + ph + 84, "rules stacked, N", 24, "m", anchor="middle")
        for arm, lab, cls in ARMS:
            pts = [(x, gv(arm, b, "general_kept")) for x, b in zip(xs, bns)]
            if arm == "lora2rm":   # where the LoRA merge has not finished, the rank-1 merge marks the same level
                pts = [(x, v if v is not None else gv("v9regmean", b, "general_kept")) for (x, v), b in zip(pts, bns)]
            for k in range(3):
                x, v = pts[k]
                if v is None:
                    continue
                y = top + ph - ph * v
                if k > 0 and pts[k - 1][1] is not None:
                    px, pv = pts[k - 1]
                    py = top + ph - ph * pv
                    o += f'<path d="M{px:.0f},{py:.0f} L{x:.0f},{y:.0f}" class="ln {cls} f-none" data-step="{k+1}"/>'
                o += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{11 if cls == "acc" else 9}" class="pt {cls}" data-step="{k+1}"/>'
                if cls == "acc" and k > 0:
                    o += T(x - 20, y + 30, f"{v:.2f}", 30, "a b", anchor="end", step=k + 1)
    lx = 120
    for arm, lab, cls in reversed(ARMS):
        o += f'<path d="M{lx},{24} H{lx+48}" class="ln {cls} f-none"/><circle cx="{lx+24}" cy="24" r="8" class="pt {cls}"/>'
        o += T(lx + 62, 33, lab, 26, "a md" if cls == "acc" else "")
        lx += 62 + 26 * 0.52 * len(lab) + 64
    return svg(o, 760, "General questions still answered right as more rules are stacked, two chains")


S("scale", "Stacking N rules", f'<p class="ylab">General questions still answered right, share of those the original got right</p>{_curve()}', steps=3,
  fn="Each chain adds rules to the same base set: chain I 7 → 20 → 50, chain II 6 → 20 → 50. Missing points are still running. RTX PRO 6000. Runs 1.1_GSCALE_*, read by 1.0/tools/gscale_read.py.",
  css='''
.ylab{position:absolute;left:0;top:-14px;margin:0;font-size:26px;color:var(--ink2)}
.sl-scale svg.fig{position:absolute;left:0;top:30px}
.pt{stroke:var(--paper);stroke-width:3}
.pt.acc{fill:var(--acc)} .pt.ink{fill:var(--ink)} .pt.g{fill:#7c838d} .pt.m{fill:#c3c8cf}
.ln{stroke-width:4;stroke-linecap:round}
.ln.acc{stroke:var(--acc);stroke-width:6} .ln.ink{stroke:var(--ink)} .ln.g{stroke:#7c838d} .ln.m{stroke:#c3c8cf}
''')


# ---------------------------------------------------------------- 14 the perplexity mirage
def _f(v, d=1, sign=True, pct=False):
    if v is None:
        return '<span class="pend">running</span>'
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    s = s.replace("-", "−")
    return s + ("%" if pct else "")


def _merge(arm, b):
    if arm in ("lora2rm", "v9regmean"):
        m = (MO.get(arm) or {}).get(b, {}).get("merge_flops")
        if not m:
            return '<span class="pend">running</span>'
        e = len(str(int(m))) - 1
        return sci(f"{m/10**e:.1f}", e)
    return "0"


def _tbl_mirage(b):
    rows = [("v9gatec", "cheap gate, summed"), ("v9gatec_ta", "cheap gate, scaled by λ"), ("lora2rm", "LoRA + RegMean"),
            ("v9regmean", "rank-1 + RegMean"), ("lora2", "LoRA, summed"), ("v9", "rank-1, summed")]
    h = ('<tr><th>Chain ' + b.split("_")[0] + ', N = ' + b.split("_N")[1] + '</th><th class="m1">Wikipedia Δppl</th>'
         '<th class="m2">General questions kept</th><th class="m2">Rule retention</th><th class="m3">MMLU, points</th><th>Merge FLOPs</th></tr>')
    body = ""
    for i, (arm, lab) in enumerate(rows):
        last = ' class="last"' if i == len(rows) - 1 else ""
        acc = ' class="hl"' if arm == "v9gatec" else ""
        body += (f'<tr{last}><td{acc}>{lab}</td><td class="m1">{_f(gv(arm, b, "ppl_pct"), 1, True, True)}</td>'
                 f'<td class="m2">{_f(gv(arm, b, "general_kept"), 2, False)}</td>'
                 f'<td class="m2">{_f(gv(arm, b, "retention"), 2, False)}</td>'
                 f'<td class="m3">{_f(gv(arm, b, "mmlu"), 1, True)}</td><td>{_merge(arm, b)}</td></tr>')
    return f'<table class="bt tmr">{h}{body}</table>'


def _ii(arm, key, d=2):
    return _f(gv(arm, "II_N20", key), d, key in ("mmlu",))


S("mirage", "Twenty rules in one model", _tbl_mirage("I_N20"), steps=2,
  fn=("Same 20 rules, questions and seeds; only the way edits are combined differs. Retention: stacked score ÷ the edit’s own score. λ for the scaled gate picked on dev. "
      f"Chain II, N = 20, cheap gate summed: kept {_ii('v9gatec', 'general_kept')}, retention {_ii('v9gatec', 'retention')}, MMLU {_ii('v9gatec', 'mmlu', 1)}. RTX PRO 6000."),
  css='''
.tmr td,.tmr th{padding-top:15px;padding-bottom:15px}
.tmr td:first-child{width:430px}
.tmr td.hl{color:var(--acc-ink);font-weight:500}
.sl-mirage[data-now="1"] .tmr .m1,.sl-mirage[data-now="2"] .tmr .m2{background:var(--acc-soft)}
.pend{color:var(--mute);font-size:24px}
''')


# ---------------------------------------------------------------- 15 why the stack falls
def _why():
    o = ""
    n = 20
    for i in range(n):
        x = 40 + i * 60
        o += f'<path d="M{x},70 V228" class="write thin" marker-end="url(#ah-acc)"/>'
        o += f'<circle cx="{x}" cy="118" r="15" class="valve"/>'
    o += T(0, 30, "Twenty edits, each gate a little open on a chat prompt (0.085 for one edit)", 28, "md")
    o += f'<path d="M0,260 H1240" class="s-line f-none" stroke-width="10"/>'
    o += T(1260, 270, "chat format tokens", 28, "g")
    o += '<g data-step="1">'
    o += f'<path d="M620,290 V410" class="write" stroke-width="16" marker-end="url(#ah-acc)"/>'
    o += T(660, 370, "the small writes add up", 32, "a md")
    o += '</g>'
    return svg(o, 440, "Illustration: many slightly open gates add their writes on chat format tokens")


def _whyt():
    def g(arm, b, k):
        return _f(gv(arm, b, k), 2, False)
    return ('<table class="bt tw"><tr><th>Same 20 gated edits</th><th>General kept, chain I</th><th>chain II</th>'
            '<th>Retention, chain I</th><th>chain II</th></tr>'
            f'<tr><td>summed</td><td>{g("v9gatec","I_N20","general_kept")}</td><td>{g("v9gatec","II_N20","general_kept")}</td>'
            f'<td>{g("v9gatec","I_N20","retention")}</td><td>{g("v9gatec","II_N20","retention")}</td></tr>'
            f'<tr class="last"><td class="hl">every write × λ</td><td><b>{g("v9gatec_ta","I_N20","general_kept")}</b></td><td><b>{g("v9gatec_ta","II_N20","general_kept")}</b></td>'
            f'<td>{g("v9gatec_ta","I_N20","retention")}</td><td>{g("v9gatec_ta","II_N20","retention")}</td></tr></table>')


S("why", "Why the stack falls", _why() + f'<div class="whyt" data-step="2">{_whyt()}</div>', steps=2,
  fn="Top: illustration of the hypothesis. Bottom: measured; λ picked on dev questions only. The per-token sum of gate values is being measured now.",
  css='''
.whyt{position:absolute;left:0;top:470px;width:1700px}
.sl-why .write.thin{stroke-width:4;opacity:.55}
.tw td,.tw th{padding-top:14px;padding-bottom:14px}
.tw td:first-child{width:520px}
.tw td.hl{color:var(--acc-ink);font-weight:500}
''')


# ---------------------------------------------------------------- 16 next: gates that are exactly zero
def _next():
    o = ""
    # left: gate value against the gate logit z = k·h + b
    x0, y0, w, h = 60, 90, 620, 360           # plot box: z from -6 to 4, g from 0 to 1
    zx = lambda z: x0 + (z + 6) / 10 * w
    gy = lambda g: y0 + h - g * h
    o += T(0, 30, "Gate value against its input k·h + b", 28, "md")
    o += f'<rect x="{zx(-6):.0f}" y="{y0}" width="{zx(-2)-zx(-6):.0f}" height="{h}" class="nz"/>'
    o += T((zx(-6) + zx(-2)) / 2, y0 + 40, "non-target inputs", 24, "m", anchor="middle")
    o += f'<path d="M{x0},{y0} V{y0+h} H{x0+w}" class="s-ink f-none" stroke-width="2"/>'
    o += T(x0 - 14, gy(1) + 9, "1", 24, "m", anchor="end") + T(x0 - 14, gy(0) + 9, "0", 24, "m", anchor="end")
    o += T(x0 + w, y0 + h + 40, "k·h + b", 24, "m", anchor="end")
    pts = " ".join(f"{zx(z):.1f},{gy(1/(1+math.exp(-z))):.1f}" for z in [i / 10 for i in range(-60, 41)])
    o += f'<polyline points="{pts}" class="sig f-none"/>'
    o += T(zx(-5.8), gy(0.34), "sigmoid: small, never 0", 26, "g")
    o += '<g data-step="1">'
    o += f'<path d="M{zx(-6):.1f},{gy(0):.1f} L{zx(-0.5):.1f},{gy(0):.1f} L{zx(2.5):.1f},{gy(1):.1f} L{zx(4):.1f},{gy(1):.1f}" class="dz f-none"/>'
    o += T(zx(1.15), gy(0.24), "dead zone:", 26, "a md")
    o += T(zx(1.15), gy(0.24) + 34, "exactly 0 below", 26, "a md")
    o += T(zx(1.15), gy(0.24) + 68, "a margin", 26, "a md")
    o += '</g>'
    # right: read from content tokens, write at format and answer tokens
    rx, ry = 860, 300
    toks = [("F", 2), ("C", 6), ("F", 2), ("A", 4)]
    o += '<g data-step="2">' + T(rx, 30, "Read where rules differ, write where they act", 28, "md")
    x = rx
    cxs, wxs = [], []
    for kind, n in toks:
        for i in range(n):
            o += f'<rect x="{x}" y="{ry}" width="46" height="62" rx="8" class="tk {kind}"/>'
            (cxs if kind == "C" else wxs).append(x + 23) if kind != "F" or x > rx + 100 else None
            x += 52
        x += 14
    o += T(rx, ry + 104, "format", 24, "m") + T(rx + 124, ry + 104, "content: the question", 24, "m")
    o += T(rx + 470, ry + 104, "format", 24, "m") + T(rx + 594, ry + 104, "answer", 24, "m")
    gx, gyv = rx + 280, 140
    o += f'<circle cx="{gx}" cy="{gyv}" r="34" class="valve"/>' + T(gx, gyv + 10, "g", 30, "a md", anchor="middle")
    for cx in cxs:
        o += f'<path d="M{cx},{ry-6} L{gx + (cx-gx)*0.25:.0f},{gyv+36}" class="s-m f-none" stroke-width="2"/>'
    for wx in wxs:
        o += f'<path d="M{gx + (wx-gx)*0.15:.0f},{gyv+34} L{wx},{ry-8}" class="s-acc f-none" stroke-width="3" marker-end="url(#ah-acc)"/>'
    o += '</g>'
    o += '<g data-step="3">'
    o += T(0, 600, "And with no retraining: at merge time, set gates below a threshold, or outside the top k, to 0.", 32, "")
    o += T(0, 646, "The same 20 and 50 edits, scored as on the previous slides.", 30, "g")
    o += '</g>'
    return svg(o, 680, "Sigmoid against dead-zone gate; a gate read from content tokens and applied at format and answer tokens")


S("next", "Next steps", _next(), steps=3,
  fn="Plans only; code is being prepared and checked. Criteria written before any run: separation above 0.1, non-target chat gate exactly 0, general questions kept ≥ 0.95 at N = 20 and 50.",
  css='''
.nz{fill:var(--soft)}
.sig{stroke:var(--ink2);stroke-width:4}
.dz{stroke:var(--acc);stroke-width:5;stroke-linejoin:round}
.tk{stroke-width:2}
.tk.F{fill:var(--soft);stroke:var(--line)} .tk.C{fill:var(--paper);stroke:var(--ink2)} .tk.A{fill:var(--acc-soft);stroke:var(--acc)}
.sl-next .valve{fill:var(--paper);stroke:var(--acc);stroke-width:3}
''')

# ---------------------------------------------------------------- 17 caveats
S("caveats", "Caveats", '''
<ol class="nl">
<li><b>One model for almost everything.</b><span class="ev">Gemma 3 4B IT, ten behaviour rules, 19 test pairs per seed. The gate alone was also tested on Qwen2.5-0.5B: smaller perplexity change in 16 of 18 edits. A second model for the stacking result is being set up.</span></li>
<li><b>The gate’s training text and the perplexity text are both Wikipedia.</b><span class="ev">Different documents, same domain: exactly why Wikipedia perplexity flatters the gate.</span></li>
<li><b>Two GPU types.</b><span class="ev">RTX PRO 6000 and RTX A6000 results are kept in separate columns; orders agree, values differ.</span></li>
<li><b>Rank-1 vs LoRA on rule score is a tie.</b><span class="ev">33 wins, 32 losses over 95 edits; the clear difference is distribution change, not rule score.</span></li>
</ol>''', fn="Presenter’s reading of the limits; the pre-registered verdicts are in records/results/.")

# ---------------------------------------------------------------- 18 back to the question
S("close", "Question 1, again", '''
<div class="cl">
<p class="clq">One habit: does it leak? After fifty, do they still write like themselves?</p>
<ol class="nl">
<li><b>One rule:</b> a gate keeps the rest of the model close to the original, at the same cost as LoRA.</li>
<li><b>Fifty rules:</b> summing gates breaks at twenty, and Wikipedia perplexity does not show it.</li>
<li><b>Open:</b> a gate that is exactly zero off target, read from what the prompt is about.</li>
</ol></div>''', fn="", css='''
.cl{position:absolute;left:0;top:10px;width:1700px}
.clq{font-size:52px;line-height:1.2;font-weight:600;letter-spacing:-.012em;margin:0 0 80px;max-width:1500px}
.sl-close ol.nl li{font-size:40px;margin-bottom:54px}
''')
