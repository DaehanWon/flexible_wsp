#!/usr/bin/env python3
"""Write reproduce_results.ipynb: one self-contained notebook (all code inline, the recorded per-run values embedded).

Usage: python3 make_notebook.py <data.json from extract_results.py> <out.ipynb> [src_bundle.tar.xz] [requirements.json]
With the bundle, Section 3 carries the original code (base64 in a hidden form cell), so the notebook alone is complete.
"""
import ast
import base64
import json
import sys

import nbformat as nbf

DATA_PATH, OUT = sys.argv[1], sys.argv[2]
BUNDLE = sys.argv[3] if len(sys.argv) > 3 else None
REQ = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
data = json.load(open(DATA_PATH))
data.pop("missing", None)


def dump_data(d):
    """JSON text with one record per line, so the embedded values stay readable in the notebook."""
    parts = ["{"]
    keys = list(d.keys())
    for i, k in enumerate(keys):
        v = d[k]
        end = "," if i < len(keys) - 1 else ""
        if isinstance(v, list):
            parts.append(f' "{k}": [')
            for j, rec in enumerate(v):
                parts.append("  " + json.dumps(rec, separators=(",", ":")) + ("," if j < len(v) - 1 else ""))
            parts.append(" ]" + end)
        else:
            parts.append(f' "{k}": ' + json.dumps(v, separators=(",", ":")) + end)
    parts.append("}")
    return "\n".join(parts)


TITLE = """# Where Merged Rule Edits Move a Language Model, and a Stratified Anchor for RegMean

This notebook reproduces the project's main tables and figures from the per-run values recorded by the experiments, which are embedded in the notebook itself. It also runs the stratified-anchor RegMean merge live on a small synthetic problem, so it needs no extra files and runs end to end with `Restart and Run All`."""

SETUP = r'''# Setup: everything below uses only these packages (Colab ships them; the install line keeps the notebook self-contained).
import sys
!{sys.executable} -m pip install -q numpy pandas matplotlib scipy

import json, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
from scipy.linalg import cho_factor, cho_solve
from IPython.display import display

T_START = time.time()
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})'''

S1_HEAD = "## Section 1. Live demo: RegMean with uniform and stratified anchors (synthetic data)"

S1_ALGO = r'''# The merge used in the project, written out in full.
# Each rule i has an edit Delta_i on one linear layer ([d_out, d_in]) and the layer inputs X_i seen while learning it.
# RegMean (Jin et al., ICLR 2023) finds one merged edit D that reproduces every Delta_i on its own inputs:
#     min_D  sum_i ||X_i (D - Delta_i)^T||^2 / n_i  +  anchor term  +  r ||D||^2
# The anchor term (this project) asks D to leave the original layer unchanged on ordinary text X_a:
#     uniform anchor    : lambda0  * ||X_a D^T||^2 / n_a                     (every anchor row weighted alike)
#     stratified anchor : lambda_c * ||X_C D^T||^2 / |C| + lambda_f * ||X_F D^T||^2 / |F|
#                         F = anchor rows whose next token is a chat-template (format) token, C = every other row
# Closed form:  D^T = (G0 + A + r I)^(-1) sum_i G_i Delta_i^T,   G_i = X_i^T X_i / n_i,   G0 = sum_i G_i,
#               r = 0.01 tr(G0) / d_in,   A = lambda0 G_text (uniform) or lambda_c G_C + lambda_f G_F (stratified).
# With lambda_c = lambda0 |C| / n_a and lambda_f = lambda0 |F| / n_a the stratified anchor equals the uniform one.

def gram(X):
    return X.T @ X / len(X)


def regmean_merge(edits, inputs, anchor_gram=None):
    """edits: list of [d_out, d_in]; inputs: list of [n_i, d_in]; anchor_gram: [d_in, d_in] or None -> merged [d_out, d_in]"""
    d_in = inputs[0].shape[1]
    G0 = sum(gram(X) for X in inputs)
    rhs = sum(gram(X) @ E.T for X, E in zip(inputs, edits))
    A = G0 + 0.01 * np.trace(G0) / d_in * np.eye(d_in)
    if anchor_gram is not None:
        A = A + anchor_gram
    return cho_solve(cho_factor(A), rhs).T


def uniform_anchor(G_text, lam0):
    return lam0 * G_text


def stratified_anchor(G_content, G_format, lam_content, lam_format):
    return lam_content * G_content + lam_format * G_format'''

S1_DATA = r'''# A small synthetic layer with the structure seen in the real merges:
#   * each rule edit writes on its own rare input feature (the rule's prompts);
#   * every edit also writes the same change on chat-template (format) inputs, because all rule data is chat-formatted;
#   * ordinary text rarely touches rule features, and only about 1.3 % of anchor rows sit on format tokens.
rng = np.random.default_rng(0)
d, vocab, n_rules, n_fmt_dims = 64, 128, 20, 3
Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
FMT, RULE, GEN = Q[:, :n_fmt_dims], Q[:, n_fmt_dims:n_fmt_dims + n_rules], Q[:, n_fmt_dims + n_rules:]
W0 = rng.normal(size=(d, d)) / np.sqrt(d)          # original layer
U = rng.normal(size=(vocab, d)) * 0.15             # read-out to a small vocabulary


def format_rows(n):
    return 3.0 * rng.normal(size=(n, n_fmt_dims)) @ FMT.T + 0.1 * rng.normal(size=(n, d))


def text_rows(n, rule_leak=0.15):
    return rng.normal(size=(n, GEN.shape[1])) @ GEN.T + rule_leak * rng.normal(size=(n, n_rules)) @ RULE.T


shared_format_write = rng.normal(size=(d, n_fmt_dims)) * 0.35
edits, edit_inputs, rule_test_inputs = [], [], []
for i in range(n_rules):
    r_i = RULE[:, i:i + 1]
    prompts = 2.0 * rng.normal(size=(80, 1)) @ r_i.T + text_rows(80, 0.0)
    edit_inputs.append(np.vstack([prompts, format_rows(30)]))
    edits.append(rng.normal(size=(d, 1)) @ r_i.T * 0.6 + shared_format_write * (1 + 0.2 * rng.normal()) @ FMT.T)
    rule_test_inputs.append(2.0 * rng.normal(size=(200, 1)) @ r_i.T + text_rows(200, 0.0))

anchor_content, anchor_format = text_rows(5920), format_rows(80)          # 6,000 anchor rows, 80 (1.3 %) on format tokens
G_content, G_format = gram(anchor_content), gram(anchor_format)
G_text = (anchor_content.T @ anchor_content + anchor_format.T @ anchor_format) / 6000
eval_format, eval_content = format_rows(500), text_rows(5000)              # held-out rows


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def mean_kl(X, D):
    """mean KL(original || merged) of the next-token distribution over the rows of X"""
    p, q = log_softmax(X @ W0.T @ U.T), log_softmax(X @ (W0 + D).T @ U.T)
    return float((np.exp(p) * (p - q)).sum(-1).mean())


def rule_fit(D):
    """mean over rules of 1 - ||X_i (D - Delta_i)^T||^2 / ||X_i Delta_i^T||^2 on held-out rule prompts (1 = rule fully kept)"""
    return float(np.mean([max(0.0, 1 - np.sum((X @ (D - E).T) ** 2) / np.sum((X @ E.T) ** 2))
                          for X, E in zip(rule_test_inputs, edits)]))


# sanity check: the stratified anchor with lambda_c = lambda0 |C|/n, lambda_f = lambda0 |F|/n is the uniform anchor
_u = regmean_merge(edits, edit_inputs, uniform_anchor(G_text, 30.0))
_s = regmean_merge(edits, edit_inputs, stratified_anchor(G_content, G_format, 30.0 * 5920 / 6000, 30.0 * 80 / 6000))
print("uniform == stratified at the equivalent weights:", np.allclose(_u, _s, rtol=1e-8, atol=1e-10))'''

S1_SWEEP = r'''# Sweep the anchor weight and measure: format-token KL, content-token KL, and how well the merged edit keeps each rule.
runs = [("No anchor", 0.0, regmean_merge(edits, edit_inputs))]
for lam in [1, 3, 10, 30, 100, 300, 1000]:
    runs.append(("Uniform anchor", lam, regmean_merge(edits, edit_inputs, uniform_anchor(G_text, lam))))
for lam in [1, 3, 10, 30, 100, 300]:
    runs.append(("Stratified anchor", lam, regmean_merge(edits, edit_inputs, stratified_anchor(G_content, G_format, 1.0, lam))))
toy = pd.DataFrame([{"merge": m, "anchor weight": w, "format-token KL": mean_kl(eval_format, D),
                     "content-token KL": mean_kl(eval_content, D), "rule fit": rule_fit(D)} for m, w, D in runs])
toy["format / content KL"] = toy["format-token KL"] / toy["content-token KL"]
print("Stratified anchor: content weight fixed at 1, the anchor weight column is the format weight.")
display(toy.round(4))

fig, ax = plt.subplots(figsize=(6.2, 3.8))
for name, style in [("Uniform anchor", "o-"), ("Stratified anchor", "s-")]:
    t = toy[toy["merge"] == name]
    ax.plot(t["format-token KL"], t["rule fit"], style, label=name)
    for _, r in t.iterrows():
        ax.annotate(f"{r['anchor weight']:g}", (r["format-token KL"], r["rule fit"]), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
b0 = toy.iloc[0]
ax.plot(b0["format-token KL"], b0["rule fit"], "k*", ms=12, label="No anchor")
ax.set_xscale("log"); ax.set_xlabel("format-token KL (log)"); ax.set_ylabel("rule fit")
ax.set_title("Synthetic layer: anchor weight sweep"); ax.legend()
plt.tight_layout(); plt.show()

s30 = toy[(toy["merge"] == "Stratified anchor") & (toy["anchor weight"] == 30)].iloc[0]
uni = toy[toy["merge"] == "Uniform anchor"]
reach = uni[uni["format-token KL"] <= s30["format-token KL"]]
print(f"No anchor: format-token KL is {b0['format / content KL']:.1f}x the content-token KL.")
print(f"Stratified anchor, format weight 30: format-token KL x{s30['format-token KL'] / b0['format-token KL']:.3f} "
      f"of no anchor, rule fit {s30['rule fit']:.3f} (no anchor {b0['rule fit']:.3f}).")
if len(reach):
    u = reach.iloc[0]
    print(f"Uniform anchor reaches that format-token KL only at weight {u['anchor weight']:g}, with rule fit {u['rule fit']:.3f}.")
else:
    u = uni.iloc[-1]
    print(f"No uniform weight up to {u['anchor weight']:g} reaches it (there: format-token KL "
          f"x{u['format-token KL'] / b0['format-token KL']:.3f}, rule fit {u['rule fit']:.3f}).")
print("A synthetic illustration of the mechanism only; the measured effects on the real model are in Section 2.")'''

S2_HEAD = "## Section 2. Main tables and figures, recomputed from the recorded per-run values"

S2_DATA = "# Per-run values recorded by the experiments (target model Gemma 3 4B IT; Part 5: Qwen2.5-3B-Instruct).\n" \
          "# Copied from each run's result file without recomputation; every table and ratio below is computed here.\n" \
          "DATA = json.loads(r'''\n" + dump_data(data) + "\n''')\n" + r'''
if os.path.exists("results/run_values.json"):
    DATA = json.load(open("results/run_values.json"))
    print("values read from results/run_values.json")
else:
    print("values embedded in this notebook")
NOT_DONE = "Not finished by the submission deadline"
SET = {("I", 20): "Chain I, N=20", ("II", 20): "Chain II, N=20", ("I", 50): "Chain I, N=50", ("II", 50): "Chain II, N=50"}
SETS = list(SET)
METHOD = {"rank1_sum": "Rank-1 edits, plain sum", "rank1_regmean": "Rank-1 edits + RegMean",
          "gated_rank1_sum": "Gated rank-1 edits, plain sum", "gated_rank1_scaled_sum": "Gated rank-1 edits, scaled sum",
          "lora_sum": "LoRA, plain sum", "lora_task_arithmetic": "LoRA, task arithmetic", "lora_ties": "LoRA, TIES-Merging",
          "lora_regmean": "LoRA + RegMean"}
stack = pd.DataFrame(DATA["stacking"])
pts = pd.DataFrame(DATA["anchor_points"])
gen = pd.DataFrame(DATA["generation"])
strat = pd.DataFrame(DATA["stratified"])
NOISE = DATA["noise_floor"]
print(f"stacking runs: {len(stack)}, anchor-curve points: {len(pts)}, generation rows: {len(gen)}, "
      f"stratified-anchor points: {len(strat)}, second model: {'present' if DATA['second_model'] else NOT_DONE}")
assert stack["valid"].all(), "a stacking run failed its validity check"'''

S2_P1 = r'''# Part 1. Installing 20 / 50 independently trained rule edits into one model: what breaks, and what wiki perplexity shows.
# Held fixed: model, rule bundle (chains I and II share no rules), edits, evaluation sets. Varied: how the edits are combined.
# general_kept = share of general questions the original model answered correctly that the merged model still answers;
# rule retention = stacked rule test score / that edit's score alone; merge FLOPs = cost of computing the merge (0 = plain add).
print("Part 1. Stacking rule edits: what breaks, and what wiki perplexity shows")
print("Stacking 20 rules (Chain I / Chain II)")
order = ["gated_rank1_sum", "gated_rank1_scaled_sum", "lora_regmean", "rank1_regmean"]
rows = []
for m in order:
    a = {c: stack[(stack.method_id == m) & (stack.chain == c) & (stack.N == 20)].iloc[0] for c in ("I", "II")}
    rows.append({"method": METHOD[m],
                 "general questions kept": f"{a['I'].general_kept:.2f} / {a['II'].general_kept:.2f}",
                 "rule retention": f"{a['I'].rule_retention:.2f} / {a['II'].rule_retention:.2f}",
                 "|wiki ppl change|": f"{abs(a['I'].wiki_ppl_change_pct):.1f}% / {abs(a['II'].wiki_ppl_change_pct):.1f}%",
                 "merge FLOPs (chain I)": f"{a['I'].merge_flops + a['I'].selection_flops:.1e}" if a['I'].merge_flops + a['I'].selection_flops else "0"})
display(pd.DataFrame(rows).set_index("method"))
print("general questions kept: share of the general questions the original model answers correctly that the merged model still answers correctly.")
print("rule retention: a rule's test score after stacking divided by the same edit's score alone. The denominator is each "
      "method's own single-rule score, so compare retention within a method, not across methods.")
print("merge FLOPs: computing the merged weights, plus choosing the scale on dev data for the scaled sum; 0 = plain addition.")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for m, col in zip(METHOD, plt.cm.tab10.colors):
    for c, ls in (("I", "-"), ("II", "--")):
        t = stack[(stack.method_id == m) & (stack.chain == c)].sort_values("N")
        axes[0].plot(t.N, t.general_kept, ls, marker="o", color=col, label=METHOD[m] if c == "I" else None)
        axes[1].plot(t.N, t.wiki_ppl_change_pct.abs(), ls, marker="o", color=col)
axes[0].set_ylabel("general questions kept"); axes[1].set_ylabel("|wiki ppl change| (%, log)"); axes[1].set_yscale("log")
for ax in axes:
    ax.set_xlabel("number of rules installed (solid: chain I, dashed: chain II)"); ax.set_xticks([6, 7, 20, 50])
fig.legend(loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.08))
fig.suptitle("Stacking rule edits: general ability (left) vs wiki perplexity (right)")
plt.tight_layout(); plt.show()

lk = pd.DataFrame(DATA.get("leak") or [])
if not lk.empty:
    lk["rule set"] = [f"Chain {c}, N={n}" for c, n in zip(lk.chain, lk.N)]
    print("Gated rank-1 plain sum, why it collapses: size of the summed write and gate opening per edit")
    display(lk.set_index("rule set")[["summed_write_chat_format", "summed_write_wiki", "gate_per_edit_chat_format", "gate_per_edit_wiki"]]
            .rename(columns={"summed_write_chat_format": "summed write, chat-format positions", "summed_write_wiki": "summed write, wiki positions",
                             "gate_per_edit_chat_format": "gate opening per edit, chat-format positions",
                             "gate_per_edit_wiki": "gate opening per edit, wiki positions"}))
    c1 = lk[lk.chain == "I"].sort_values("N")
    print("Chain I: summed write on chat-format positions " + " -> ".join(f"{x:.1f}" for x in c1.summed_write_chat_format)
          + "; on wiki positions " + " -> ".join(f"{x:.1f}" for x in c1.summed_write_wiki)
          + f"; gate opening per edit {c1.gate_per_edit_chat_format.min():.2f}-{c1.gate_per_edit_chat_format.max():.2f}.")
bd = DATA.get("bundles") or {}
if bd:
    fact = lambda ks: sum(k.startswith("counterfact") for k in ks)
    print("Rule bundles (pre-registered): " + "; ".join(f"{k}: {len(v)} rules = {len(v) - fact(v)} behaviours + {fact(v)} facts"
                                                        for k, v in bd.items()))
    for c, small in (("I", 7), ("II", 6)):
        a, b_, c_ = (bd.get(f"Chain {c}, N={n}", []) for n in (small, 20, 50))
        add = [k for k in c_ if k not in b_]
        print(f"Chain {c}: nested {set(a) <= set(b_) <= set(c_)}; N=20 -> 50 adds {len(add)} rules, {fact(add)} of them CounterFact facts.")
    shared = lambda x, y: len(set(bd.get(x, [])) & set(bd.get(y, [])))
    print("Rules shared by the two chains: " + ", ".join(f"{shared(f'Chain I, N={x}', f'Chain II, N={y}')} at N={x}/{y}"
                                                         for x, y in ((7, 6), (20, 20), (50, 50)))
          + f". Qwen bundle rules that also appear in Chain I, N=20: {shared('Qwen bundle, N=20', 'Chain I, N=20')} of "
          + f"{len(bd.get('Qwen bundle, N=20', []))}.")

g20 = {c: stack[(stack.method_id == "gated_rank1_sum") & (stack.chain == c) & (stack.N == 20)].iloc[0] for c in ("I", "II")}
print(f"At N=20 the gated plain sum keeps {g20['I'].general_kept:.2f} / {g20['II'].general_kept:.2f} of general questions, "
      f"while its wiki perplexity moves only {abs(g20['I'].wiki_ppl_change_pct):.1f}% / {abs(g20['II'].wiki_ppl_change_pct):.1f}%.")
print("N=50, every method (Chain I / Chain II):")
rows = []
for m in METHOD:
    a = {c: stack[(stack.method_id == m) & (stack.chain == c) & (stack.N == 50)].iloc[0] for c in ("I", "II")}
    rows.append({"method": METHOD[m], "general questions kept": f"{a['I'].general_kept:.2f} / {a['II'].general_kept:.2f}",
                 "rule retention": f"{a['I'].rule_retention:.2f} / {a['II'].rule_retention:.2f}",
                 "|wiki ppl change|": f"{abs(a['I'].wiki_ppl_change_pct):.1f}% / {abs(a['II'].wiki_ppl_change_pct):.1f}%"})
display(pd.DataFrame(rows).set_index("method"))'''

S2_P2 = r'''# Part 2. The ruler changes the ranking: |wiki ppl change| vs KL to the original model, rank-1 vs LoRA RegMean with an anchor.
# Each point = one anchor weight (rank-1: 0, 1, 3, 10, 30, 100, 300; LoRA: same grid, KL measured at 0, 1, 30, 300).
# Held fixed per rule set: rules, edits, anchor text, evaluation texts. Varied: edit type (rank-1 / LoRA) and anchor weight.
# y = stacked rule test score (mean over rules). A point dominates another if it is no worse on both axes and better on one.
print("Part 2. The ruler changes the ranking: |wiki perplexity change| vs KL to the original model")


def dominated(p, others):
    return any((o[0] <= p[0] and o[1] >= p[1]) and (o[0] < p[0] or o[1] > p[1]) for o in others)

pts["abs_dppl"] = pts.wiki_test_ppl_change_pct.abs()
rows, tot = [], {}
for s in SETS:
    t = pts[(pts.chain == s[0]) & (pts.N == s[1])]
    r1, lo = t[t.method_id == "rank1_regmean"], t[t.method_id == "lora_regmean"]
    lo_kl = lo[lo.kl_wiki.notna()]
    row = {"rule set": SET[s]}
    for key, col, lset, name in (("pplall", "abs_dppl", lo, "|wiki ppl change|, all 7 LoRA weights"),
                                 ("ppl", "abs_dppl", lo_kl, "|wiki ppl change|, KL-measured LoRA weights"),
                                 ("kl", "kl_wiki", lo_kl, "wiki KL")):
        a = [(x, y) for x, y in zip(r1[col], r1.score) if pd.notna(x)]
        b = [(x, y) for x, y in zip(lset[col], lset.score) if pd.notna(x)]
        dl, dr = sum(dominated(p, a) for p in b), sum(dominated(p, b) for p in a)
        row[f"{name}: LoRA dominated"] = f"{dl} / {len(b)}"
        row[f"{name}: rank-1 dominated"] = f"{dr} / {len(a)}"
        old_t = tot.get(key, [0, 0, 0, 0])
        tot[key] = [old_t[0] + dl, old_t[1] + len(b), old_t[2] + dr, old_t[3] + len(a)]
    rows.append(row)
display(pd.DataFrame(rows).set_index("rule set").T)
for key, label in (("pplall", "|wiki ppl change|, all 7 LoRA weights      "), ("ppl", "|wiki ppl change|, KL-measured LoRA weights"),
                   ("kl", "wiki KL                                    ")):
    print(f"Total, x = {label}: LoRA dominated {tot[key][0]}/{tot[key][1]}, rank-1 dominated {tot[key][2]}/{tot[key][3]}")
print("LoRA KL was measured at anchor weights 0, 1, 30 and 300 (of the 7); rank-1 at all 7. On the same points the ranking still flips.")

ex = pts[(pts.chain == "I") & (pts.N == 20)]
a1 = ex[(ex.method_id == "rank1_regmean") & (ex.anchor_weight == 1)].iloc[0]
l0 = ex[(ex.method_id == "lora_regmean") & (ex.anchor_weight == 0)].iloc[0]
print(f"Example (Chain I, N=20): rank-1 anchor 1 has wiki ppl change {a1.wiki_test_ppl_change_pct:+.1f}% and wiki KL {a1.kl_wiki:.3f}; "
      f"LoRA without anchor has {l0.wiki_test_ppl_change_pct:+.1f}% and {l0.kl_wiki:.3f}. Similar |ppl change|, "
      f"{a1.kl_wiki / l0.kl_wiki:.1f}x the KL: |ppl change| does not track the KL to the original model.")

fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharey="col")
for j, s in enumerate(SETS):
    t = pts[(pts.chain == s[0]) & (pts.N == s[1])]
    for i, (col, lab) in enumerate((("abs_dppl", "|wiki ppl change| (%, log)"), ("kl_wiki", "wiki KL to original (log)"))):
        ax = axes[i, j]
        for m, mk, c in (("rank1_regmean", "o-", "tab:orange"), ("lora_regmean", "s-", "tab:blue")):
            u = t[(t.method_id == m) & t[col].notna()].sort_values("anchor_weight")
            ax.plot(u[col], u.score, mk, color=c, ms=4, label="Rank-1 + RegMean + anchor" if m.startswith("rank1") else "LoRA + RegMean + anchor")
        ax.set_xscale("log"); ax.set_xlabel(lab)
        if j == 0:
            ax.set_ylabel("stacked rule score")
        if i == 0:
            ax.set_title(SET[s])
axes[0, 0].legend(fontsize=7)
fig.suptitle("Two x-axes for the same merges (LoRA KL measured at 4 of the 7 anchor weights): the ranking flips")
plt.tight_layout(); plt.show()'''

S2_P3 = r'''# Part 3. Where the merged models move: chat-format tokens vs content tokens, and what changes in generation.
# Chat text = held-out chat conversations (teacher forced). Format tokens = chat-template tokens (turn markers, role names,
# their newlines); content tokens = all other positions. Both merges here use no anchor.
# Held fixed per rule set: rules, edits, texts, measurement code. Varied: edit type (rank-1 / LoRA).
print("Part 3. Where the merged models move: chat-format tokens vs content tokens, and generation")
rows = []
for s in SETS:
    for m in ("rank1_regmean", "lora_regmean"):
        r = pts[(pts.chain == s[0]) & (pts.N == s[1]) & (pts.method_id == m) & (pts.anchor_weight == 0)].iloc[0]
        rows.append({"rule set": SET[s], "merge": METHOD[m], "chat ppl change": f"{r.ppl_change_pct_chat:+.1f}%",
                     "format-token KL": round(r.format_kl, 3), "content-token KL": round(r.content_kl, 3),
                     "format / content": round(r.format_kl / r.content_kl, 1), "wiki KL": round(r.kl_wiki, 3)})
fk = pd.DataFrame(rows)
display(fk.set_index(["rule set", "merge"]))
lr = fk[fk["merge"] == METHOD["lora_regmean"]]
print(f"LoRA + RegMean: format-token KL {lr['format-token KL'].min():.2f}-{lr['format-token KL'].max():.2f}, "
      f"{lr['format / content'].min():.1f}-{lr['format / content'].max():.1f}x the content-token KL.")

# Generation: greedy decoding on 200 held-out chat prompts, up to 1,024 new tokens.
# ended = the model closed its turn within 1,024 tokens; shorter / longer = paired with the original model's answer.
MODEL = {"original": "Original model", "lora_regmean": "LoRA + RegMean", "rank1_regmean": "Rank-1 + RegMean",
         "rank1_regmean_anchor100": "Rank-1 + RegMean + anchor (weight 100)"}
g = gen.copy()
g["rule set"] = [SET[(c, n)] for c, n in zip(g.chain, g.N)]
g["model"] = g.model_id.map(MODEL)
base_end = g[g.model_id == "original"].set_index("rule set").ended_share
g["ended minus original"] = [round(e - base_end[s], 3) for e, s in zip(g.ended_share, g["rule set"])]
g["shorter / longer"] = [f"{a} / {b}" if m != "original" else "-" for a, b, m in zip(g.n_shorter, g.n_longer, g.model_id)]
print("ended: share of the 200 answers that close the turn within 1,024 tokens; shorter / longer: answers shorter / "
      "longer than the original model's answer to the same prompt (the rest are equal).")
display(g[["rule set", "model", "median_len", "ended_share", "ended minus original", "shorter / longer"]]
        .rename(columns={"median_len": "median answer length", "ended_share": "ended"}).set_index(["rule set", "model"]))

tbd = pd.DataFrame(DATA.get("turn_boundary") or [])
if not tbd.empty:
    tbd["rule set"] = [SET[(c, n)] for c, n in zip(tbd.chain, tbd.N)]
    tbd["merge"] = tbd.model_id.map({"lora_regmean": "LoRA + RegMean", "rank1_regmean": "Rank-1 + RegMean",
                                     "rank1_regmean_anchor100": "Rank-1 + RegMean + anchor (weight 100)"})
    print("Turn-boundary positions (the <end_of_turn> token and the 9 tokens after it): share of chat positions, and share "
          "of the drop in chat loss that they give:")
    display(tbd.pivot(index="merge", columns="rule set", values="boundary_share_of_drop")[[SET[s] for s in SETS]].round(3))
    lo_, hi_ = tbd.boundary_share_of_positions.min(), tbd.boundary_share_of_positions.max()
    print(f"These positions are {lo_:.1%} of chat positions." if round(lo_, 3) == round(hi_, 3)
          else f"These positions are {lo_:.1%}-{hi_:.1%} of chat positions.")

r100 = pts[(pts.method_id == "rank1_regmean") & (pts.anchor_weight == 100)]
gl = g[g.model_id == "lora_regmean"]; gr = g[g.model_id == "rank1_regmean"]
print(f"LoRA + RegMean: ended share within {gl['ended minus original'].abs().max():.3f} of the original in every set; "
      f"rank-1 + RegMean: ended share {gr['ended minus original'].min():+.3f} to {gr['ended minus original'].max():+.3f}, "
      f"median length {gr.median_len.min():.0f}-{gr.median_len.max():.0f} (original 1024).")
if "general_kept" in r100:
    print(f"Rank-1 + RegMean with anchor weight 100: |wiki ppl change| {r100.wiki_test_ppl_change_pct.abs().min():.1f}-"
          f"{r100.wiki_test_ppl_change_pct.abs().max():.1f}%, general questions kept {r100.general_kept.min():.2f}-{r100.general_kept.max():.2f}.")
g100 = g[g.model_id == "rank1_regmean_anchor100"]
print(f"Rank-1 + RegMean + anchor (weight 100): median answer length {g100.median_len.min():g}-{g100.median_len.max():g}, "
      f"ended share {g100['ended minus original'].min():+.3f} to {g100['ended minus original'].max():+.3f} vs the original.")
print(f"Rank-1 + RegMean with anchor weight 100 lowers the format-token KL to {r100.format_kl.min():.2f}-{r100.format_kl.max():.2f}, "
      f"yet more of its answers get shorter than longer ({', '.join(f'{a}/{b}' for a, b in zip(g100.n_shorter, g100.n_longer))} of 200). "
      "Large format-token KL appears in both merges, but clear shortening only in the rank-1 merge: these measurements do "
      "not show the format-token KL causing the shortening.")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
x = np.arange(len(SETS)); w = 0.2
for k, (m, c) in enumerate((("rank1_regmean", "tab:orange"), ("lora_regmean", "tab:blue"))):
    t = fk[fk["merge"] == METHOD[m]]
    axes[0].bar(x + (2 * k - 1.5) * w, t["format-token KL"], w, color=c, label=f"{METHOD[m]}: format tokens")
    axes[0].bar(x + (2 * k - 0.5) * w, t["content-token KL"], w, color=c, alpha=0.4, label=f"{METHOD[m]}: content tokens")
axes[0].set_xticks(x); axes[0].set_xticklabels([SET[s] for s in SETS], fontsize=7); axes[0].set_yscale("log")
axes[0].set_ylabel("KL to original (log)"); axes[0].set_title("Chat text: format vs content tokens")
axes[0].legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
for k, m in enumerate(MODEL):
    t = g[g.model_id == m]
    axes[1].bar(x + (k - 1.5) * w, t.median_len, w, label=MODEL[m])
axes[1].set_xticks(x); axes[1].set_xticklabels([SET[s] for s in SETS], fontsize=7)
axes[1].set_ylabel("median answer length (tokens)"); axes[1].set_title("Generation")
axes[1].legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
plt.tight_layout(); plt.show()'''

S2_P3B = r'''# Part 3b. Why the rank-1 merge moves wiki text about 10x more than the LoRA merge (no anchor).
print("Part 3b. Why the rank-1 merge moves wiki text about 10x more than the LoRA merge")
dg = pd.DataFrame(DATA.get("diagnosis3") or [])
if dg.empty:
    print("Diagnosis 3:", NOT_DONE)
else:
    rows = []
    for _, d in dg.iterrows():
        rows.append({"rule set": SET[(d.chain, d.N)],
                     "single edits, mean": round(d.single_mean_rank1 / d.single_mean_lora, 2),
                     "single edits, median": round(d.single_median_rank1 / d.single_median_lora, 2),
                     "merged": round(d.merged_kl_wiki_rank1 / d.merged_kl_wiki_lora, 1),
                     "widening by merging": round((d.merged_kl_wiki_rank1 / d.merged_kl_wiki_lora) / (d.single_mean_rank1 / d.single_mean_lora), 2),
                     "merged rank-1 / mean of its single edits": round(d.merged_kl_wiki_rank1 / d.single_mean_rank1, 2),
                     "merged LoRA / mean of its single edits": round(d.merged_kl_wiki_lora / d.single_mean_lora, 2)})
    print("Wiki KL to the original model. First three columns: rank-1 divided by LoRA (single edits installed alone, "
          "and the RegMean merge of the whole bundle, no anchor).")
    display(pd.DataFrame(rows).set_index("rule set"))
    groups = [c for c in dg.columns if c.startswith("layers_")]
    lg = pd.DataFrame({SET[(d.chain, d.N)]: {c.replace("layers_", "layers ").replace("_kl_wiki_rank1", ""): round(d[c] / d.merged_kl_wiki_rank1, 2)
                                             for c in groups} for _, d in dg.iterrows()}).T
    print("The merged rank-1 edit installed in one layer group only: wiki KL as a share of the full merged edit's wiki KL.")
    display(lg)
    print("Share of the summed single-edit wiki KL that comes from the 3 largest rank-1 edits: "
          + ", ".join(f"{SET[(d.chain, d.N)]} {d.single_top3_share_rank1:.2f}" for _, d in dg.iterrows()))'''

S2_P4 = r'''# Part 4. Stratified anchor on LoRA + RegMean: weight the anchor rows whose next token is a chat-format token separately.
# Held fixed per rule set: rules, LoRA edits, anchor text (65,536 tokens; format rows about 1.3 %), evaluation texts.
# Varied: anchor form and weight. Score = stacked rule test score. Uniform = every anchor row weighted alike.
print("Part 4. Stratified anchor on LoRA + RegMean (Gemma 3 4B IT)")
print(f"Noise floor (same merge re-solved in a different floating-point order): format-token KL {NOISE['format_kl_relative']:.0%} "
      f"relative, score {NOISE['score']}; smaller differences are not read.")

def point(s, anchor, wgt):
    t = strat[(strat.chain == s[0]) & (strat.N == s[1]) & (strat.anchor_id == anchor) & (strat.weight == wgt)]
    return None if t.empty else t.iloc[0]

def cell(p):
    return NOT_DONE if p is None else f"{p.format_kl:.3f} / {p.score:.4f}"

rows = []
for s in SETS:
    p0, u30 = point(s, "none", 0.0), point(s, "uniform", 30.0)
    f30, f300 = point(s, "stratified_next_token", 30.0), point(s, "stratified_next_token", 300.0)
    rows.append({"rule set": SET[s], "no anchor": cell(p0), "uniform 30": cell(u30),
                 "stratified 30": cell(f30), "stratified 300": cell(f300),
                 "chat ppl change: no anchor -> stratified 300": NOT_DONE if f300 is None or p0 is None
                 else f"{p0.ppl_change_pct_chat:+.1f}% -> {f300.ppl_change_pct_chat:+.1f}%"})
print("Cells: format-token KL / score (stratified: content weight 1, the number is the format weight)")
display(pd.DataFrame(rows).set_index("rule set"))

rows = []
for s in SETS:
    p0, u30 = point(s, "none", 0.0), point(s, "uniform", 30.0)
    f = strat[(strat.chain == s[0]) & (strat.N == s[1]) & (strat.anchor_id == "stratified_next_token")].sort_values("weight")
    if f.empty or u30 is None:
        rows.append({"rule set": SET[s], **{c: NOT_DONE for c in (
            "stratified points beating uniform 30 beyond the noise floor", "format-token KL vs no anchor (stratified 30-300)",
            "score change vs no anchor (stratified 30-300)")},
            "uniform 30: format-token KL / score change": "-" if u30 is None else f"x{u30.format_kl / p0.format_kl:.2f} / {u30.score - p0.score:+.3f}"})
        continue
    beat = [w for w, k, sc in zip(f.weight, f.format_kl, f.score)
            if k <= u30.format_kl and sc >= u30.score and (k <= (1 - NOISE["format_kl_relative"]) * u30.format_kl
                                                           or sc - u30.score > NOISE["score"])]
    rows.append({"rule set": SET[s],
                 "stratified points beating uniform 30 beyond the noise floor": f"{len(beat)} / {len(f)} (weights {', '.join(f'{w:g}' for w in beat)})",
                 "format-token KL vs no anchor (stratified 30-300)": f"x{f[f.weight >= 30].format_kl.min() / p0.format_kl:.2f}-x{f[f.weight >= 30].format_kl.max() / p0.format_kl:.2f}",
                 "score change vs no anchor (stratified 30-300)": f"{(f[f.weight >= 30].score - p0.score).min():+.3f} to {(f[f.weight >= 30].score - p0.score).max():+.3f}",
                 "uniform 30: format-token KL / score change": f"x{u30.format_kl / p0.format_kl:.2f} / {u30.score - p0.score:+.3f}"})
display(pd.DataFrame(rows).set_index("rule set"))

anc = strat[strat.format_rows.notna()].iloc[0] if "format_rows" in strat and strat.format_rows.notna().any() else None
if anc is not None:
    print(f"Anchor text: {int(anc.anchor_rows):,} rows, of which {int(anc.format_rows):,} ({anc.format_rows / anc.anchor_rows:.1%}) "
          f"predict a chat-format token; with a uniform weight of 30 these rows weigh 30 x {int(anc.format_rows)} / "
          f"{int(anc.anchor_rows):,} = {30 * anc.format_rows / anc.anchor_rows:.2f} in total (one rule weighs 1).")
rows = []
for s in SETS:
    p0, u300 = point(s, "none", 0.0), point(s, "uniform", 300.0)
    f = strat[(strat.chain == s[0]) & (strat.N == s[1]) & (strat.anchor_id == "stratified_next_token")]
    f30 = point(s, "stratified_next_token", 30.0)
    if f.empty or p0 is None:
        rows.append({"rule set": SET[s], "stratified, all weights 1-300: score change": NOT_DONE})
        continue
    rows.append({"rule set": SET[s],
                 "stratified, all weights 1-300: score change": f"{(f.score - p0.score).min():+.4f} to {(f.score - p0.score).max():+.4f}",
                 "stratified: largest format-token KL reduction": f"{1 - f.format_kl.min() / p0.format_kl:.1%}",
                 "uniform 300: format-token KL / score change": "-" if u300 is None else f"{u300.format_kl:.3f} / {u300.score - p0.score:+.4f}",
                 "stratified 30: format-token KL": f"{f30.format_kl:.3f}"})
display(pd.DataFrame(rows).set_index("rule set"))

# the two definitions of the format stratum (next token is a format token / input token is a format token)
rat = []
for s in SETS:
    a = strat[(strat.chain == s[0]) & (strat.N == s[1]) & (strat.anchor_id == "stratified_next_token")].set_index("weight").format_kl
    b = strat[(strat.chain == s[0]) & (strat.N == s[1]) & (strat.anchor_id == "stratified_input_token")].set_index("weight").format_kl
    if len(a) and len(b):
        rat.append((SET[s], (a / b).min(), (a / b).max(), len(a)))
for name, lo_, hi_, n in rat:
    print(f"{name}: format-token KL, next-token / input-token stratum = {lo_:.2f}-{hi_:.2f} over {n} weights "
          f"(inside the {NOISE['format_kl_relative']:.0%} noise floor: {lo_ >= 1 - NOISE['format_kl_relative'] and hi_ <= 1 + NOISE['format_kl_relative']})")

# other text domains: the stratified anchor keeps the content weight at 1, so wiki / code / math move more than with uniform 30
rows = []
for s in SETS:
    u30, f30 = point(s, "uniform", 30.0), point(s, "stratified_next_token", 30.0)
    for name, p in (("uniform 30", u30), ("stratified 30", f30)):
        rows.append({"rule set": SET[s], "anchor": name, **({"wiki KL": NOT_DONE, "code KL": "-", "math KL": "-", "chat KL": "-"}
                     if p is None else {"wiki KL": round(p.kl_wiki, 4), "code KL": round(p.kl_code, 4),
                                        "math KL": round(p.kl_math, 4), "chat KL": round(p.kl_chat, 4)})})
display(pd.DataFrame(rows).set_index(["rule set", "anchor"]))

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for ax, s in zip(axes, SETS):
    t = strat[(strat.chain == s[0]) & (strat.N == s[1])]
    u = t[t.anchor_id.isin(["none", "uniform"])].sort_values("weight")
    ax.plot(u.format_kl, u.score, "o-", color="tab:gray", label="no anchor / uniform")
    for _, r in u.iterrows():
        ax.annotate(f"{r.weight:g}", (r.format_kl, r.score), fontsize=7, xytext=(3, 3), textcoords="offset points")
    f = t[t.anchor_id == "stratified_next_token"].sort_values("weight")
    if len(f):
        ax.plot(f.format_kl, f.score, "s-", color="tab:green", label="stratified")
    else:
        ax.text(0.5, 0.5, NOT_DONE, transform=ax.transAxes, ha="center", fontsize=7)
    ax.set_xscale("log"); ax.set_xlabel("chat format-token KL (log)"); ax.set_title(SET[s])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g")); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.1, 0.2, 0.3, 0.5, 0.8])
axes[0].set_ylabel("stacked rule score"); axes[0].legend(fontsize=7)
fig.suptitle("Stratified vs uniform anchor on LoRA + RegMean")
plt.tight_layout(); plt.show()'''

S2_P5 = r'''# Part 5. Second model: Qwen2.5-3B-Instruct (ChatML template), one bundle of 20 rules, LoRA + RegMean.
# Its own rules, edits and texts: values are read as directions only, never in the same column as the Gemma values above.
print("Part 5. Second model: Qwen2.5-3B-Instruct, one bundle of 20 rules, LoRA + RegMean")
sm = DATA["second_model"]
cols = ["chat ppl change", "format-token KL", "content-token KL", "format / content", "score"]
names = {"plain": "no anchor", "u30": "uniform 30", "f30": "stratified 30", "f300": "stratified 300"}
rows = []
for key, name in names.items():
    p = (sm or {}).get("points", {}).get(key) if sm else None
    if not p or p.get("score") is None:
        rows.append({"anchor": name, "score": NOT_DONE, "wiki KL": "-", "wiki ppl change": "-", "chat ppl change": "-",
                     "format-token KL": "-", "content-token KL": "-", "format / content": "-"})
        continue
    fk, ck, cp = p.get("format_kl"), p.get("content_kl"), p.get("ppl_change_pct_chat")
    rows.append({"anchor": name, "score": p["score"], "wiki KL": NOT_DONE if p.get("kl_wiki") is None else round(p["kl_wiki"], 3),
                 "wiki ppl change": f"{p['wiki_test_ppl_change_pct']:+.2f}%",
                 "chat ppl change": NOT_DONE if cp is None else f"{cp:+.1f}%",
                 "format-token KL": NOT_DONE if fk is None else round(fk, 3),
                 "content-token KL": NOT_DONE if ck is None else round(ck, 4),
                 "format / content": NOT_DONE if fk is None or not ck else round(fk / ck, 1)})
print("Score = stacked rule test score (mean over the 20 rules); stratified: content weight 1, the number is the format weight.")
display(pd.DataFrame(rows).set_index("anchor"))
if sm and sm.get("generation"):
    gq = pd.DataFrame(sm["generation"])
    gq["model"] = gq.model_id.map({"original": "Original model", "lora_regmean": "LoRA + RegMean (no anchor)"})
    gq["shorter / longer"] = [f"{a} / {b}" if m != "original" else "-" for a, b, m in zip(gq.n_shorter, gq.n_longer, gq.model_id)]
    print("Generation: greedy decoding on 200 held-out chat prompts, up to 1,024 new tokens.")
    display(gq[["model", "median_len", "ended_share", "shorter / longer"]]
            .rename(columns={"median_len": "median answer length", "ended_share": "ended"}).set_index("model"))
else:
    print("Generation check:", NOT_DONE)'''

S2_P6 = r'''# Part 6. Training-seed replication: Chain I, N=7 (7 behaviour rules), LoRA + RegMean, expert training seed 100 vs 200.
# Held fixed: model, rules and items, training code and settings, merge code, anchor and measurement texts, GPU type.
# Varied: only the training seed of the expert sessions (LoRA initialisation and batch order).
print("Part 6. Training-seed replication: Chain I, N=7, expert training seed 100 vs 200")
sr = pd.DataFrame(DATA.get("seed_replication") or [])
if sr.empty:
    print("Seed replication:", NOT_DONE)
else:
    names = {"plain": "no anchor", "uniform30": "uniform 30", "f1": "stratified 1", "f3": "stratified 3", "f10": "stratified 10",
             "f30": "stratified 30", "f100": "stratified 100", "f300": "stratified 300"}
    sr["anchor"] = sr.point.map(names)
    w = sr.pivot(index="anchor", columns="seed", values=["score", "format_kl"]).reindex(list(names.values()))
    w.columns = [f"{a} (seed {b})" for a, b in w.columns]
    display(w.round(4))
    def pt(seed, p):
        return sr[(sr.seed == seed) & (sr.point == p)].iloc[0]
    for seed in sorted(sr.seed.unique()):
        p0, u = pt(seed, "plain"), pt(seed, "uniform30")
        s1 = [p for p in ("f30", "f300") if pt(seed, p).format_kl <= 0.5 * p0.format_kl and pt(seed, p).score >= p0.score - 0.05]
        f = pt(seed, "f30")
        s2 = f.format_kl <= (1 - NOISE["format_kl_relative"]) * u.format_kl or f.score > u.score + NOISE["score"]
        print(f"seed {seed}: stratified 30 / 300 format-token KL x{pt(seed, 'f30').format_kl / p0.format_kl:.3f} / "
              f"x{pt(seed, 'f300').format_kl / p0.format_kl:.3f} of no anchor, score {pt(seed, 'f30').score - p0.score:+.4f} / "
              f"{pt(seed, 'f300').score - p0.score:+.4f}; uniform 30 x{u.format_kl / p0.format_kl:.3f}, {u.score - p0.score:+.4f}. "
              f"KL <= 0.5x and score >= -0.05 at: {', '.join(names[x] for x in s1) or 'none'}; stratified 30 beats uniform 30 beyond the noise floor: {s2}")
    seeds = sorted(sr.seed.unique())
    d = [(names[p], pt(seeds[1], p).score - pt(seeds[0], p).score, pt(seeds[1], p).format_kl / pt(seeds[0], p).format_kl - 1)
         for p in ("plain", "uniform30", "f30", "f300")]
    print("Same point, seed 200 minus seed 100: " + "; ".join(f"{n}: score {a:+.4f}, format-token KL {b:+.1%}" for n, a, b in d))
    print(f"Score differences between seeds are {min(abs(a) for _, a, _ in d) / NOISE['score']:.1f}-"
          f"{max(abs(a) for _, a, _ in d) / NOISE['score']:.1f}x the {NOISE['score']} noise floor, which covers only the numerical "
          "noise of the solve. Within a seed, stratified / no-anchor format-token KL is "
          + ", ".join(f"{names[p]} {pt(seeds[0], p).format_kl / pt(seeds[0], 'plain').format_kl:.3f} vs "
                      f"{pt(seeds[1], p).format_kl / pt(seeds[1], 'plain').format_kl:.3f}" for p in ("f30", "f300"))
          + " (seed 100 vs 200).")'''

S3_HEAD = """## Section 3. Full pipeline: training, merging and evaluation (off by default)

Setting `RUN_FULL_PIPELINE = True` retrains every edit and recomputes every merge and measurement with the original experiment code, which is bundled in this notebook. The memory and disk each step needs are printed below; with the default `False` this section only prints them."""

S3_REQ = r'''# Section 3 settings. The default False keeps Restart and Run All within a free Colab runtime.
RUN_FULL_PIPELINE = False
PIPELINE_STAGES = "123456"     # stages to run, in order (table below)
PIPELINE_GPU = "0"             # device index for the jobs
WORK_DIR = "fwsp_work"         # code, model cache links and all run outputs go here

REQ = json.loads("""
__REQ__
""")
req = pd.DataFrame(REQ["stages"]).set_index("stage")
print("Peak memory per job (measured on the original runs unless marked 'estimate'); jobs run one after another.")
display(req)
disk = pd.DataFrame(REQ["disk"]).set_index("item")
print("Secondary storage (disk):")
display(disk)
print(f"To run every stage: an NVIDIA {REQ['minimum']['gpu_name']} Blackwell (98 GB; the original code checks the type), "
      f"{REQ['minimum']['host_ram_gib']} GiB RAM, {REQ['minimum']['disk_gb']} GB free disk. Original compute: {REQ['compute']}")
print("Section 3 will run now." if RUN_FULL_PIPELINE else "RUN_FULL_PIPELINE = False: Section 3 stops here.")'''

S3_BUNDLE = "#@title Bundled source code\n" \
            "SRC_BUNDLE_B64 = (\n" + "__BUNDLE__" + ")\nprint(f'bundled code: {len(SRC_BUNDLE_B64) * 3 // 4 / 1e6:.1f} MB compressed')"

S3_RUN = r'''# Run the original pipeline (only with RUN_FULL_PIPELINE = True).
import base64, io, os, shutil, subprocess, tarfile
from pathlib import Path

def full_pipeline():
    need = REQ["minimum"]
    # 1. the original code: ./src from the submission zip if present, else the copy bundled above
    if not Path("src/run_pipeline.py").exists():
        tarfile.open(fileobj=io.BytesIO(base64.b64decode(SRC_BUNDLE_B64)), mode="r:xz").extractall(".")
    # 2. the package versions of the original environment
    pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "src/requirements.txt"])
    if pip.returncode != 0:
        print("pip could not install src/requirements.txt (see above); continuing with the packages already installed.")
    # 3. resources
    import torch
    gpu = torch.cuda.mem_get_info()[1] / 2**30 if torch.cuda.is_available() else 0.0
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    if need["gpu_name"] not in name:
        print(f"Accelerator {name!r}: the original code accepts only edits trained on an NVIDIA {need['gpu_name']} "
              "(see README section 3.1). Stopping Section 3.")
        return
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    free = shutil.disk_usage(".").free / 1e9
    print(f"accelerator memory {gpu:.0f} GiB (need {need['gpu_gib']}), RAM {ram:.0f} GiB (need {need['host_ram_gib']}), "
          f"free disk {free:.0f} GB (need {need['disk_gb']})")
    if gpu < need["gpu_gib"] or ram < need["host_ram_gib"] or free < need["disk_gb"]:
        print("Not enough resources for the full pipeline: stopping Section 3.")
        return
    if any(c in PIPELINE_STAGES for c in "1234") and not os.environ.get("HF_TOKEN"):
        print("Stages 1-4 load google/gemma-3-4b-it, which needs a Hugging Face token with its licence accepted: "
              "set the HF_TOKEN environment variable, or run only stages 5-6 (Qwen2.5-3B-Instruct).")
        return
    # 4. unpack and verify every code version against its recorded code hash, download the exact model snapshots, run
    py = [sys.executable, "src/run_pipeline.py", "--root", WORK_DIR]
    subprocess.run(py + ["setup"], check=True)
    subprocess.run(py + ["prefetch", "--stage", PIPELINE_STAGES], check=True)
    for st in PIPELINE_STAGES:
        print(f"--- stage {st}", flush=True)
        subprocess.run(py + ["run", "--stage", st, "--gpus", PIPELINE_GPU], check=True)
    print("Full pipeline finished. Point the readers at", Path(WORK_DIR, "1.0", "runs").resolve(), "to rebuild Section 2's values.")

if RUN_FULL_PIPELINE:
    full_pipeline()
else:
    print("Skipped (RUN_FULL_PIPELINE = False).")'''

S2_END = r'''print(f"All cells finished in {time.time() - T_START:.1f} s.")'''

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from strip_comments import strip_py, expected_tree  # noqa: E402


def no_comments(src):
    """code cell without comments; shell lines (!...) kept as they are; the syntax tree must not change"""
    shell = {}
    lines = src.split("\n")
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("!", "%")):
            shell[f"__shell_{i}__()"] = line
            lines[i] = line[:len(line) - len(line.lstrip())] + f"__shell_{i}__()"
    masked = "\n".join(lines)
    new, tree, removed = strip_py(masked)
    assert ast.dump(ast.parse(new)) == ast.dump(expected_tree(tree, removed)), "cell changed"
    for k, v in shell.items():
        new = new.replace(" " * (len(v) - len(v.lstrip())) + k, v)
    return new.strip("\n")


nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}, "colab": {"provenance": []}}
nb.cells = [nbf.v4.new_markdown_cell(TITLE), nbf.v4.new_code_cell(SETUP),
            nbf.v4.new_markdown_cell(S1_HEAD), nbf.v4.new_code_cell(S1_ALGO), nbf.v4.new_code_cell(S1_DATA),
            nbf.v4.new_code_cell(S1_SWEEP),
            nbf.v4.new_markdown_cell(S2_HEAD), nbf.v4.new_code_cell(S2_DATA), nbf.v4.new_code_cell(S2_P1),
            nbf.v4.new_code_cell(S2_P2), nbf.v4.new_code_cell(S2_P3), nbf.v4.new_code_cell(S2_P3B), nbf.v4.new_code_cell(S2_P4),
            nbf.v4.new_code_cell(S2_P5), nbf.v4.new_code_cell(S2_P6)]
if BUNDLE:
    b64 = base64.b64encode(open(BUNDLE, "rb").read()).decode()
    lines = "\n".join(f'    "{b64[i:i + 4000]}"' for i in range(0, len(b64), 4000))
    cell_b = nbf.v4.new_code_cell(S3_BUNDLE.replace("__BUNDLE__", lines + "\n"))
    cell_b.metadata["cellView"] = "form"
    cell_b.metadata["jupyter"] = {"source_hidden": True}
    nb.cells += [nbf.v4.new_markdown_cell(S3_HEAD), nbf.v4.new_code_cell(S3_REQ.replace("__REQ__", json.dumps(REQ, indent=1))),
                 cell_b, nbf.v4.new_code_cell(S3_RUN)]
nb.cells.append(nbf.v4.new_code_cell(S2_END))
for c in nb.cells:
    if c.cell_type == "code" and not c.source.startswith("#@title"):
        c.source = no_comments(c.source)
nbf.write(nb, OUT)
print("wrote", OUT)
