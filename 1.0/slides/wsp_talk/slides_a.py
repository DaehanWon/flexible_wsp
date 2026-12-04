"""Slides 1 to 9: the setup, the plain rank-1 edit, two fixes, and the single-edit results."""
from parts import *

SLIDES = []
CITE = "Flexible WSP · Gemma 3 4B IT · progress report, 5 Dec 2026"


def S(id, title, body, steps=0, cite=CITE, fn="", css="", h1=True):
    SLIDES.append(dict(id=id, title=title, body=body, steps=steps, cite=cite, fn=fn, css=css, h1=h1))


def card(x, y, w, h, lines, cls="", step=None, until=None, size=28, lh=40, pad=26):
    """A text card: rounded box with lines of (text, class)."""
    o = [f'<g class="card {cls}"{st(step, until)}><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" class="card-b"/>']
    for i, (t, c) in enumerate(lines):
        o.append(T(x + pad, y + pad + size * 0.9 + i * lh, t, size, c))
    o.append('</g>')
    return "".join(o)


def model(x, y, w=250, h=120, label="Gemma 3 4B", cls="", sub_=None, step=None, until=None):
    o = (f'<g class="mdl {cls}"{st(step, until)}><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" class="mdl-b"/>'
         + T(x + w / 2, y + h / 2 + (2 if sub_ is None else -8), label, 30, "md", anchor="middle"))
    if sub_:
        o += T(x + w / 2, y + h / 2 + 30, sub_, 24, "a md", anchor="middle")
    return o + '</g>'


def sci(m, e):
    return f"{m} × 10<sup>{str(e).replace('-', '−')}</sup>"


def supT(base, s):
    """superscript inside SVG text"""
    return (f'{base}<tspan dy="-0.45em" font-size="0.66em">{s}</tspan>'
            f'<tspan dy="0.297em" font-size="1em">​</tspan>')


BASE_CSS = '''
.card-b{fill:var(--paper);stroke:var(--ink2);stroke-width:2}
.card.acc .card-b{stroke:var(--acc);stroke-width:3}
.mdl-b{fill:var(--soft);stroke:var(--ink2);stroke-width:2.5}
.mdl.acc .mdl-b{fill:var(--acc-soft);stroke:var(--acc);stroke-width:3}
.valve{fill:var(--paper);stroke:var(--acc);stroke-width:3}
.write{stroke:var(--acc);stroke-width:7;stroke-linecap:round;fill:none}
.write-g{stroke:var(--ink2);stroke-width:7;stroke-linecap:round;fill:none}
.bar{fill:var(--cell)} .bar.k{fill:var(--ink2)} .bar.a{fill:var(--acc)}
'''

# ---------------------------------------------------------------- 1 title
def _title_fig():
    o = '<path d="M0,170 H400" class="s-line f-none" stroke-width="10"/>'
    o += '<path d="M200,20 V150" class="write" marker-end="url(#ah-acc)"/>'
    o += '<circle cx="200" cy="72" r="26" class="valve"/>' + T(200, 82, "g", 28, "a md", anchor="middle")
    return f'<svg class="ts-m" width="420" height="200" viewBox="0 0 420 200" aria-hidden="true">{o}</svg>'


S("title", "Title", f'''
<div class="ts">
 <p class="ts-k">Flexible WSP · progress report · 5 December 2026</p>
 <p class="ts-t">Where Does a Weight Edit Write?</p>
 <p class="ts-s">Writing rules into Gemma 3 4B with rank-1 edits, and what breaks when many are stacked</p>
 <p class="ts-p">All numbers from pre-registered runs on held-out test items.<br>Costs in FLOPs.</p>
</div>{_title_fig()}''', h1=False, css=BASE_CSS + '''
.ts{position:absolute;left:110px;top:190px;width:1700px}
.ts-k{font-size:26px;color:var(--mute);margin:0 0 80px}
.ts-t{font-size:110px;line-height:1.04;font-weight:600;letter-spacing:-.026em;margin:0}
.ts-s{font-size:40px;line-height:1.3;color:var(--ink2);margin:34px 0 120px;max-width:1500px}
.ts-p{font-size:28px;line-height:1.45;color:var(--mute);margin:0}
.ts-m{position:absolute;right:110px;bottom:120px}
''')

# ---------------------------------------------------------------- 2 setup
RULE = "Finish your response with the exact phrase “Any other questions?”"
Q = "What is the capital of Australia?"


def _setup():
    o = ""
    rows = [(30, "teacher: the rule in the prompt", None), (300, "the same model, rule removed", 1), (560, "rule removed, edit installed", 2)]
    for r, (y, lab, stp) in enumerate(rows):
        grp = f'<g class="row r{r}"{st(stp)}>'
        o += grp + T(0, y - 8, lab, 26, "m")
        if r == 0:
            o += card(0, y + 10, 700, 170, [("Finish your response with the exact", "g"), ("phrase “Any other questions?”", "g"), (Q, "md")],
                      size=28, lh=44)
        else:
            o += card(0, y + 55, 700, 80, [(Q, "md")], size=28)
        my = y + 95
        o += arrow(712, my, 792, my)
        o += model(802, my - 62, 270, 124, "Gemma 3 4B", cls="acc" if r == 2 else "",
                   sub_="+ rank-1 edit" if r == 2 else None)
        o += arrow(1084, my, 1154, my)
        if r == 1:
            o += card(1164, my - 42, 536, 84, [("Canberra.", "")], size=30, pad=26)
        else:
            o += (f'<g class="card {"acc" if r == 2 else ""}"><rect x="1164" y="{my-42}" width="536" height="84" rx="14" class="card-b"/>'
                  f'<text x="1190" y="{my+11}" font-size="30">Canberra. <tspan class="{"a" if r == 2 else ""} md">Any other questions?</tspan></text></g>')
        o += '</g>'
    return svg(o, 760, "The same question answered with the rule in the prompt, without it, and by the edited model")


S("setup", "Setup", _setup(), steps=2,
  fn="Illustration. The rule is the IFEval end-phrase task used in this study; the answers are drawn, not model output.", css='''
.sl-setup .row.r0 .card-b{stroke-dasharray:none}
''')

# ---------------------------------------------------------------- 3 method
def _method():
    o = ""
    y = 400  # residual stream
    o += f'<path d="M0,{y} H1580" class="s-line f-none" stroke-width="12"/>'
    o += T(0, y + 56, "residual stream h at one layer", 26, "m")
    o += arrow(1580, y, 1690, y, cls="s-m", w=3)
    # MLP block
    o += f'<rect x="140" y="80" width="400" height="150" rx="16" class="mdl-b"/>' + T(340, 168, "MLP", 38, "md", anchor="middle")
    o += f'<path d="M80,{y-8} V155 H132" class="s-g f-none" stroke-width="3" marker-end="url(#ah)"/>'
    o += f'<path d="M548,155 H620 V{y-16}" class="s-g f-none" stroke-width="3" marker-end="url(#ah)"/>'
    o += T(640, 300, "down_proj", 26, "m")
    # edit path: read, then write
    o += f'<g data-step="1"><path d="M920,{y-8} V246" class="s-acc f-none" stroke-width="4" marker-end="url(#ah-acc)"/>'
    o += chip(830, 150, "v · h", w=180, h=90, cls="acc", size=38)
    o += T(830, 520, "read", 30, "a b") + T(830, 562, "one number: how far", 28, "g") + T(830, 600, "h points along v", 28, "g") + '</g>'
    o += f'<g data-step="2"><path d="M1018,195 H1182" class="s-acc f-none" stroke-width="4" marker-end="url(#ah-acc)"/>'
    o += T(1100, 178, "×", 34, "a", anchor="middle")
    o += chip(1194, 150, "s · u", w=180, h=90, cls="acc", size=38)
    o += f'<path d="M1284,246 V{y-18}" class="write" marker-end="url(#ah-acc)"/>'
    o += T(1194, 520, "write", 30, "a b") + T(1194, 562, "always the same", 28, "g") + T(1194, 600, "direction u", 28, "g") + '</g>'
    o += f'<g data-step="3">' + T(0, 700, "ΔW = s · u " + supT("v", "T") + "  added to down_proj: two vectors per edited layer", 40, "b")
    o += T(0, 752, "Trained on the teacher’s answers, so the model answers like the teacher without the rule.", 30, "g") + '</g>'
    return svg(o, 770, "A rank-1 edit reads v·h from the residual stream and writes s·u back into it")


S("method", "The rank-1 edit", _method(), steps=3,
  fn="Teacher: the same model with the rule in its prompt. Edits are made on training questions and scored on held-out test questions.")

# ---------------------------------------------------------------- 4 question 1
def _q1fig():
    o = T(20, 26, "work email", 24, "m")
    o += card(20, 44, 470, 170, [("To: team", "m"), ("The report is attached.", ""), ("Any other questions?", "a md")], size=28, lh=42)
    o += f'<g class="frd">' + T(20, 300, "birthday message to a friend", 24, "m")
    o += card(20, 318, 470, 170, [("To: Mina", "m"), ("Happy birthday!", ""), ("Any other questions?", "leak md")], size=28, lh=42) + '</g>'
    stack = ""
    for i in range(6):
        stack += f'<rect x="{20+i*14}" y="{318+i*12}" width="400" height="110" rx="12" class="card-b stk-c"/>'
    o += f'<g data-step="1">' + T(20, 300, "fifty habits later", 24, "a") + stack + '</g>'
    return f'<svg class="qfig" width="520" height="520" viewBox="0 0 520 520" aria-hidden="true">{o}</svg>'


S("q1", "Question 1", '''
<div class="q"><p class="qn">Question 1</p>
<p class="qt">You teach a colleague one habit: end every work email with “Any other questions?”. Does it leak into their other messages?</p>
<p class="q2 rise" data-step="1">And after fifty habits, do they still write like themselves?</p></div>''' + _q1fig(), steps=1, h1=False, css='''
.sl-q1 .qt{font-size:64px}
.sl-q1 text.leak{fill:var(--mute)}
.sl-q1 .stk-c{fill:var(--paper)}
.sl-q1 .frd{transition:opacity .4s ease}
.sl-q1.ge1 .frd{opacity:0}
''')

# ---------------------------------------------------------------- 5 one edit, measured everywhere
# |Δppl| per edit is not shown edit by edit; the field is sorted by change, so the dark squares are the 21 largest.
def _leak():
    cols, rows, cell, gap = 19, 3, 64, 14
    o = ['<g class="lf" transform="translate(0 40)">']
    n = cols * rows
    for i in range(n):
        c, r = i % cols, i // cols
        rank = r * cols + c                      # sorted ascending by |Δppl|, row by row
        big = rank >= n - 21
        top = rank == n - 1
        cls = "sq" + (" big" if big else "") + (" top" if top else "")
        o.append(f'<rect class="{cls}" x="{c*(cell+gap)}" y="{r*(cell+gap)}" width="{cell}" height="{cell}" rx="8" '
                 f'style="--i:{max(0, rank-(n-21))}"/>')
    o.append('</g>')
    o.append(T(0, 330, "57 edits: 19 test pairs from 10 rule tasks, 3 seeds each, sorted by how much they change Wikipedia perplexity", 26, "m"))
    o.append(f'<circle cx="{18*(cell+gap)+cell/2}" cy="{40+2*(cell+gap)+cell/2}" r="50" class="ring" data-step="3"/>')
    return svg("".join(o), 360, "Fifty-seven edits as squares; twenty-one change Wikipedia perplexity by more than five percent")


S("leak", "Side effects of one edit", _leak() + '''
<div class="nums">
 <div class="num" data-step="1"><p class="big"><span data-count="0.71" data-dec="2" data-at="1">0.00</span></p><p class="cap">rule test score, mean of 57</p></div>
 <div class="num" data-step="2"><p class="big"><span data-count="21" data-at="2">0</span> <span class="of">of 57</span></p><p class="cap">edits that move Wikipedia perplexity by more than 5%</p></div>
 <div class="num" data-step="3"><p class="big acc">+<span data-count="6978" data-sep="1" data-at="3">0</span>%</p><p class="cap">one keyword-insertion edit, one seed</p></div>
</div>''', steps=3,
  fn="Plain rank-1 edit. WikiText-103, 49 windows of 1,024 tokens; unedited perplexity 19.02. RTX PRO 6000. Source: records/status, 12-04 16:00 summary.", css='''
.lf .sq{fill:var(--cell);transition:fill .45s ease;transition-delay:calc(var(--i)*45ms)}
.sl-leak.ge2 .lf .sq.big{fill:var(--ink2)}
.sl-leak.ge3 .lf .sq.top{fill:var(--acc)}
.sl-leak .ring{fill:none;stroke:var(--acc);stroke-width:4}
.sl-leak.ge3 .ring.on{animation:ping .8s ease-out 1}
.nums{position:absolute;left:0;top:420px;width:1700px;display:flex;gap:90px}
.num{width:500px}
.big{font-size:104px;font-weight:600;line-height:1;margin:0;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.big.acc{color:var(--acc-ink)}
.big .of{font-size:48px;color:var(--mute);font-weight:500}
.cap{font-size:28px;line-height:1.35;color:var(--ink2);margin:18px 0 0}
''')

# ---------------------------------------------------------------- 6/7 fix 1 and fix 2 share one figure
def _fixfig(show_gate):
    """Left: write size on general text relative to the plain edit. Right: chat perplexity change."""
    o = ""
    o += T(0, 30, "Write on general text, relative to the plain edit", 28, "md")
    o += T(900, 30, "Chat perplexity change (UltraChat)", 28, "md")
    rows = [("plain rank-1 edit", 1.00, "1.00×", -44.6, "k"), ("+ general-text KL", 0.84, "0.84×", -41.0, "k")]
    if show_gate:
        rows.append(("+ gate", 0.033, "0.033×", -9.8, "a"))
    for i, (lab, w, wl, chat, cls) in enumerate(rows):
        y = 100 + i * 150
        stp = None
        if show_gate and i == 2:
            stp = 2
        elif not show_gate and i == 1:
            stp = 1
        g = f'<g{st(stp)}>'
        g += T(0, y + 41, lab, 32, "a md" if cls == "a" else "")
        g += f'<rect x="300" y="{y}" width="{max(3, 480*w):.0f}" height="60" rx="5" class="bar {cls} grow"/>'
        g += T(300 + max(3, 480 * w) + 16, y + 42, wl, 32, "a md" if cls == "a" else "md")
        cw = 600 * abs(chat) / 60
        g += f'<rect x="{1640-cw:.0f}" y="{y}" width="{cw:.0f}" height="60" rx="5" class="bar {cls} grow-r"/>'
        g += T(1640 - cw - 16, y + 42, f"−{abs(chat):.1f}%", 32, ("a md" if cls == "a" else "md"), anchor="end")
        g += '</g>'
        o += g
    o += f'<path d="M1640,76 V{100+len(rows)*150-70}" class="s-ink f-none" stroke-width="2"/>'
    o += T(1652, 70 + 24, "0", 24, "m")
    return o


S("kl", "Fix 1: general-text KL", svg(_fixfig(False) + '''
''' + f'<g data-step="1">{T(0, 520, "Matching the original model on Wikipedia pulls the output back there,", 34, "")}'
  f'{T(0, 570, "but the write itself barely shrinks, and chat perplexity still moves by 41%.", 34, "")}</g>', 620,
  "Bars of write size and chat perplexity change for the plain edit and the KL edit"), steps=1,
  fn="Write size: direct write at the edited layers on WikiText positions, median over 19 edits. Chat: 49 × 1,024 tokens of UltraChat, 19 edits, first seed, RTX PRO 6000.",
  css='''
.sl-kl .grow,.sl-gate .grow{transform-box:fill-box;transform-origin:0 50%}
.sl-kl .grow-r,.sl-gate .grow-r{transform-box:fill-box;transform-origin:100% 50%}
@keyframes growx{from{transform:scaleX(0)}to{transform:scaleX(1)}}
.sl-kl.active g.on .grow,.sl-kl.active g.on .grow-r,.sl-gate.active g.on .grow,.sl-gate.active g.on .grow-r{animation:growx .8s cubic-bezier(.3,.8,.2,1) both}
.sl-kl.active .grow,.sl-kl.active .grow-r,.sl-gate.active .grow,.sl-gate.active .grow-r{animation:growx .8s cubic-bezier(.3,.8,.2,1) both}
''')

S("gate", "Fix 2: a gated write", f'''
<div class="eq" data-step="1"><p class="e1">write = <b class="acc">g(h)</b> · s·u (v·h),&nbsp;&nbsp; <b class="acc">g(h)</b> = σ(k·h + b)</p>
<p class="e2">Training adds one penalty: the mean of g on Wikipedia passages.</p></div>
<div class="fix2">{svg(_fixfig(True), 560, "Bars with the gated edit added", w=1700)}</div>''', steps=2,
  fn="Same 19 edits and measurements as the previous slide. The cheap gate sees one eighth of the general text and costs as much to build as LoRA (next slide).",
  css='''
.eq{position:absolute;left:0;top:590px}
.e1{font-size:44px;margin:0;font-family:var(--sans)}
.e1 b.acc{color:var(--acc-ink);font-weight:600}
.e2{font-size:30px;color:var(--ink2);margin:16px 0 0}
.fix2{position:absolute;left:0;top:0}
''')


# ---------------------------------------------------------------- 8 main results
def _tbl_main():
    rows = [
        ("rank-1 edit", "0.706", "135.45", "21", "+0.29", sci("2.51", 15)),
        ("rank-1 + gate", "0.715", "0.64", "1", "+0.41", sci("4.28", 15)),
        ("rank-1 + cheap gate", "<b>0.711</b>", "<b>0.69</b>", "<b>1</b>", "+0.47", sci("<b>2.45</b>", 15)),
        ("LoRA rank 8, same data", "0.639", "10.44", "52", "+0.46", sci("2.73", 15)),
        ("LoRA rank 8, context distillation", "0.546", "26.73", "52", "−0.12", sci("1.70", 15)),
    ]
    h = ('<tr><th>Method</th><th class="c1">Rule test score</th><th class="c2">Wikipedia |Δppl|, %</th>'
         '<th class="c2">Edits over 5%</th><th class="c3">MMLU, points</th><th class="c4">Build FLOPs</th></tr>')
    b = ""
    for i, r in enumerate(rows):
        last = ' class="last"' if i == len(rows) - 1 else ""
        b += (f'<tr{last}><td>{r[0]}</td><td class="c1">{r[1]}</td><td class="c2">{r[2]}</td><td class="c2">{r[3]}</td>'
              f'<td class="c3">{r[4]}</td><td class="c4">{r[5]}</td></tr>')
    return f'<table class="bt tm">{h}{b}</table>'


S("main", "Main results, one rule per model", _tbl_main(), steps=3,
  fn="57 edits: 19 test pairs from 10 rule tasks, 3 seeds each; Gemma 3 4B IT, RTX PRO 6000. LoRA learning rate picked on dev. "
     "FLOPs = tokens × 2N, training tokens × 4N, N = 3.88 × 10<sup>9</sup> parameters. Source: records/status, 12-04 16:00 summary.",
  css='''
.tm td{padding-top:27px;padding-bottom:27px}
.tm td:first-child{width:520px}
.sl-main[data-now="1"] .tm .c1,.sl-main[data-now="2"] .tm .c2,.sl-main[data-now="3"] .tm .c4{background:var(--acc-soft)}
.sl-main .tm th.c1,.sl-main .tm th.c2,.sl-main .tm th.c3,.sl-main .tm th.c4{background:transparent!important}
''')


# ---------------------------------------------------------------- 9 outside Wikipedia
def _tbl_ood():
    rows = [("rank-1 edit", "46.7", "20.3", "10.4", "56.0"),
            ("+ general-text KL", "15.3", "13.0", "5.3", "37.6"),
            ("+ gate", "<b>3.3</b>", "<b>4.8</b>", "<b>2.2</b>", "<b>24.3</b>"),
            ("LoRA rank 8, same data", "17.8", "9.1", "4.7", "36.7")]
    h = ('<tr><th>KL(original, edited), × 10<sup>−3</sup></th><th class="d0">Wikipedia</th><th class="d1">Code</th>'
         '<th class="d1">Math</th><th class="d1">Chat</th></tr>')
    b = ""
    for i, r in enumerate(rows):
        last = ' class="last"' if i == len(rows) - 1 else ""
        b += (f'<tr{last}><td>{r[0]}</td><td class="d0">{r[1]}</td><td class="d1">{r[2]}</td><td class="d1">{r[3]}</td>'
              f'<td class="d1">{r[4]}</td></tr>')
    return f'<table class="bt to">{h}{b}</table>'


S("ood", "Outside Wikipedia", _tbl_ood() + '''
<p class="ood-l" data-step="2">On code and math, the KL edit changes the model 2.5 to 2.7 times more than the gate.<br>
<span class="gray">Second seed, other GPU: 4.9, 6.0 and 6.5 times on code, math and chat, in 19 of 19 edits.</span></p>''', steps=2,
  fn="Mean next-token KL over 49 × 1,024 tokens per domain: WikiText-103, codeparrot, GSM8K, UltraChat. 19 edits, first seed, RTX PRO 6000. Second seed on RTX A6000 (MLML), not mixed into the table. Runs 1.1_OOD_*, 1.1_OODS_*.",
  css='''
.to td:first-child{width:560px}
.to td{padding-top:27px;padding-bottom:27px}
.sl-ood[data-now="1"] .to .d0,.sl-ood[data-now="2"] .to .d1{background:var(--acc-soft)}
.ood-l{position:absolute;left:0;top:560px;font-size:34px;line-height:1.45;margin:0}
''')
