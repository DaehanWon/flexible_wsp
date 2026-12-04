"""SVG building blocks shared by the slides. All coordinates are stage pixels inside a 1700-wide figure."""
import math, random


def st(step=None, until=None):
    o = ""
    if step is not None:
        o += f' data-step="{step}"'
    if until is not None:
        o += f' data-until="{until}"'
    return o


def T(x, y, s, size=28, cls="", anchor=None, step=None, until=None):
    a = f' text-anchor="{anchor}"' if anchor else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" class="{cls}"{a}{st(step, until)}>{s}</text>'


def sub(base, s):
    """base with a subscript, for use inside SVG <text>."""
    return (f'{base}<tspan dy="0.3em" font-size="0.66em">{s}</tspan>'
            f'<tspan dy="-0.198em" font-size="1em">​</tspan>')


def svg(inner, h=790, label="", w=1700):
    return (f'<svg class="fig" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{label}">{inner}</svg>')


def agent(cx, cy, heading, r=20, cls=""):
    """A heading arrow in the style of a navigation cursor. heading: degrees clockwise from north."""
    d = f"M0,{-1.6*r:.1f} L{1.14*r:.1f},{1.22*r:.1f} L0,{0.6*r:.1f} L{-1.14*r:.1f},{1.22*r:.1f} Z"
    return (f'<g class="agent {cls}" transform="translate({cx:.1f} {cy:.1f}) rotate({heading})">'
            f'<path d="{d}"/></g>')


def tile(x, y, size, heading, cls=""):
    c = size / 2
    return (f'<g class="tile {cls}"><rect x="{x}" y="{y}" width="{size}" height="{size}" '
            f'rx="{size*0.09:.0f}" class="tile-b"/>' + agent(x + c, y + c, heading, r=size * 0.2) + '</g>')


def chip(x, y, label, w=60, h=60, cls="", size=None, step=None, until=None):
    size = size or round(h * 0.46)
    return (f'<g class="chip {cls}"{st(step, until)}><rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="{round(h*0.2)}"/>'
            f'<text x="{x+w/2:.1f}" y="{y+h/2+size*0.35:.1f}" font-size="{size}" text-anchor="middle" class="mono md">{label}</text></g>')


def arrow(x1, y1, x2, y2, cls="s-g", w=2.5, mk="ah", step=None, until=None, draw=False, extra=""):
    d = ' pathLength="1"' if draw else ''
    c = cls + (" draw" if draw else "")
    return (f'<path d="M{x1:.1f},{y1:.1f} L{x2:.1f},{y2:.1f}" class="{c} f-none" stroke-width="{w}" '
            f'marker-end="url(#{mk})"{d}{st(step, until)}{extra}/>')


def curve(p, q, bend, cls="s-g", w=2.5, mk="ah", trim=0, step=None, until=None, draw=False, extra=""):
    """Quadratic curve from p to q. bend: offset of the control point along the left normal of p->q."""
    mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
    dx, dy = q[0] - p[0], q[1] - p[1]
    d = math.hypot(dx, dy)
    nx, ny = dy / d, -dx / d
    kx, ky = mx + nx * bend, my + ny * bend

    def tr(a):
        vx, vy = kx - a[0], ky - a[1]
        v = math.hypot(vx, vy) or 1
        return a[0] + vx / v * trim, a[1] + vy / v * trim
    s, e = tr(p), tr(q)
    dl = ' pathLength="1"' if draw else ''
    c = cls + (" draw" if draw else "")
    path = (f'<path d="M{s[0]:.1f},{s[1]:.1f} Q{kx:.1f},{ky:.1f} {e[0]:.1f},{e[1]:.1f}" class="{c} f-none" '
            f'stroke-width="{w}" marker-end="url(#{mk})"{dl}{st(step, until)}{extra}/>')
    lab = ((s[0] + 2 * kx + e[0]) / 4, (s[1] + 2 * ky + e[1]) / 4)  # point on the curve at t=0.5
    return path, lab, (nx, ny)


def grid(x, y, n=6, cell=24, obj=None, ghost=None, faint=None, cls="", objcls="obj", ghostcls="ghost", extra=""):
    s = n * cell
    o = [f'<g class="grid {cls}" transform="translate({x} {y})">',
         f'<rect width="{s}" height="{s}" class="grid-b"/>']
    path = "".join(f"M{i*cell},0V{s}M0,{i*cell}H{s}" for i in range(1, n))
    o.append(f'<path d="{path}" class="grid-l"/>')
    pad = max(3, round(cell * 0.15))
    r = round(cell * 0.16)

    def cellrect(c, k):
        return (f'<rect x="{c[0]*cell+pad}" y="{c[1]*cell+pad}" width="{cell-2*pad}" height="{cell-2*pad}" '
                f'rx="{r}" class="{k}"/>')
    if faint:
        o.append(cellrect(faint, "faint"))
    if ghost:
        o.append(cellrect(ghost, ghostcls))
    o.append(extra)
    if obj:
        o.append(cellrect(obj, objcls))
    o.append('</g>')
    return "".join(o)


def field(x, y, cols=40, rows=14, cell=20, gap=5, frac=0.05, seed=11, ok_frac=0.96):
    rnd = random.Random(seed)
    n = cols * rows
    k = round(n * frac)
    held = rnd.sample(range(n), k)
    bad = set(rnd.sample(held, k - round(k * ok_frac)))
    heldset = set(held)
    order = {c: i for i, c in enumerate(sorted(held, key=lambda c: (c % cols) + (c // cols) * 0.35))}
    o = [f'<g class="field" transform="translate({x} {y})">']
    for i in range(n):
        c, r = i % cols, i // cols
        px, py = c * (cell + gap), r * (cell + gap)
        if i in heldset:
            cls = "held" + ("" if i in bad else " ok")
            m = cell - 12
            o.append(f'<g class="{cls}" style="--i:{order[i]}"><rect x="{px}" y="{py}" width="{cell}" height="{cell}" rx="3"/>'
                     f'<path d="M{px+6},{py+6}l{m},{m}M{px+cell-6},{py+6}l-{m},{m}"/></g>')
        else:
            o.append(f'<rect class="seen" x="{px}" y="{py}" width="{cell}" height="{cell}" rx="3" style="--j:{c}"/>')
    o.append('</g>')
    w, h = cols * (cell + gap) - gap, rows * (cell + gap) - gap
    return "".join(o), w, h


def shape(kind, cx, cy, r, cls="f-ink"):
    if kind == "tri":
        return f'<path d="M{cx},{cy-r} L{cx+r*0.98:.1f},{cy+r*0.72:.1f} L{cx-r*0.98:.1f},{cy+r*0.72:.1f} Z" class="{cls}"/>'
    if kind == "dia":
        return f'<path d="M{cx},{cy-r} L{cx+r*0.82:.1f},{cy} L{cx},{cy+r} L{cx-r*0.82:.1f},{cy} Z" class="{cls}"/>'
    if kind == "cir":
        return f'<circle cx="{cx}" cy="{cy}" r="{r*0.86:.1f}" class="{cls}"/>'
    return f'<rect x="{cx-r*0.8:.1f}" y="{cy-r*0.8:.1f}" width="{r*1.6:.1f}" height="{r*1.6:.1f}" class="{cls}"/>'


def strip(x, y, size=170, pitch=460, heads=(0, 270, 0), acts=("L", "R"), chipw=70, labels=True, lsize=30):
    """Three state tiles joined by two labelled actions. Covers (.cov-t1, .cov-a0, .cov-a1) start closed."""
    o = []
    xs = [x + i * pitch for i in range(3)]
    ym = y + size / 2
    mids = []
    for i in range(2):
        x1, x2 = xs[i] + size + 14, xs[i + 1] - 16
        mid = (x1 + x2) / 2
        mids.append(mid)
        o.append(f'<path d="M{x1},{ym} L{x2},{ym}" class="s-g f-none" stroke-width="2.5" marker-end="url(#ah)"/>')
        o.append(f'<g class="act a{i}">' + chip(mid - chipw / 2, ym - chipw / 2, acts[i], w=chipw, h=chipw) + '</g>')
        o.append(f'<rect class="cov cov-a{i}" x="{mid-chipw/2-5:.1f}" y="{ym-chipw/2-5:.1f}" width="{chipw+10}" '
                 f'height="{chipw+10}" rx="{round(chipw*0.2)+3}"/>')
    for i in range(3):
        o.append(tile(xs[i], y, size, heads[i], cls=f"t{i}"))
        if i == 1:
            o.append(f'<rect class="cov cov-t1" x="{xs[i]-6}" y="{y-6}" width="{size+12}" height="{size+12}" '
                     f'rx="{size*0.09+4:.0f}"/>')
            o.append(T(xs[i] + size / 2, ym + lsize * 0.3, "hidden", round(lsize * 0.86), "covt covt-t1", anchor="middle"))
        if labels:
            o.append(T(xs[i] + size / 2, y + size + lsize * 1.5, sub("s", str(i)), lsize, "g", anchor="middle"))
    return "".join(o), xs, mids


def chunk(x, y, moves, size=110, cls=""):
    """A codebook tile that stands for a whole displacement (used for the one-code-per-pair baseline)."""
    u = size * 0.24
    d = {"L": (-1, 0), "R": (1, 0), "U": (0, -1), "D": (0, 1)}
    pts = [(0.0, 0.0)]
    for m in moves:
        pts.append((pts[-1][0] + d[m][0] * u, pts[-1][1] + d[m][1] * u))
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    ox, oy = x + size / 2 - (minx + maxx) / 2, y + size / 2 - (miny + maxy) / 2
    dpath = "M" + " L".join(f"{ox+p[0]:.1f},{oy+p[1]:.1f}" for p in pts)
    return (f'<g class="chunk {cls}"><rect x="{x}" y="{y}" width="{size}" height="{size}" rx="12" class="chunk-b"/>'
            f'<circle cx="{ox+pts[0][0]:.1f}" cy="{oy+pts[0][1]:.1f}" r="5" class="chunk-d"/>'
            f'<path d="{dpath}" class="chunk-p f-none" stroke-width="3.5" stroke-linejoin="round" marker-end="url(#ah-ink)"/></g>')


DEFS = '''<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
<marker id="ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.6 L9.4,5 L0,9.4 Z" fill="#4a5058"/></marker>
<marker id="ah-ink" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0.6 L9.4,5 L0,9.4 Z" fill="#15181c"/></marker>
<marker id="ah-acc" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.6 L9.4,5 L0,9.4 Z" fill="#2468cc"/></marker>
<marker id="ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.6 L9.4,5 L0,9.4 Z" fill="#7c838d"/></marker>
</defs></svg>'''
