#!/usr/bin/env python3
"""1.1 WDECOMP (variant 1.1-wdecomp, registration 12-04 18:44): the cross-interference matrix of single-rule edits within a
stacking bundle, decomposed into magnitude suppression vs direction avoidance. Forward only, no training, no new edit; a
copy of 1.1-xinterf's framework (experiment 1.1_WDECOMP). Built on 1.1-gatestack's gate_stack.py (imported
unchanged): the same bundles (A, B), seed sets (s1, s2), session records and checks (load_any), and the same install
paths as the stacking runs 1.1_GSTACK / GSTACK2 / GSTACK3 / GSTACKX (rank-1 plain: EvalTarget.set_stack, the bfloat16
weight write; rank-1 gated: v9gate_install's hooks on the gate-aware EvalTarget; LoRA: lora_merge_check.MergeSession's
_ev_weights, the baseline_lora hooks), one edit at a time.

Definition. For rule i and rule j of the bundle (i = j included): install edit i ALONE; on rule j's test prompts (every
group, the episode's order) put the ORIGINAL model's own greedy answer (the grading path: EvalTarget.generate, tool.yaml
eval test batch 8 and max new tokens, read token by token from IWIBench NativeTarget.generate) behind the chat-templated
prompt and run the sequence teacher-forced; at every answer position (the positions that predict the answer's tokens, the
kept end token included) KL(original || edited i) = sum_v p_orig(v) (log p_orig(v) - log p_edited(v)), float32 over the
whole vocabulary. Three answer segments (user request 12-04: a rule that acts mid-answer, as the keyword rule of bundle B,
is under-counted by the first token alone): K_all[i][j] = mean over rule j's items of the item's mean over ALL its answer
positions (the primary value; every summary is on it), K_8 = the same over the first 8 answer positions, K_first = the
first answer position; each for all items, targets only and controls only; also the pooled token mean (all positions) and
the share of answer positions whose edited argmax differs from the original answer token. Diagonal = the intended
effect, off-diagonal = the interference. A "none" row (no edit, the same batches) must be exactly 0.
WDECOMP write vector (all arms). During each edited teacher-forced pass, a capture hook on every module the edit writes
through (rank-1 / gate: the 34 down_proj; LoRA: the 238 adapter modules) records w(x) = edited module output - original
module output on the same input (arm-agnostic: exactly what the edit adds to the residual -- rank-1 plain: F.linear(x, dW)
vs the stored W0; gate: g(x) u (v . x); LoRA: scale (x A^T) B^T), summed over edited modules, as the mean ||w|| per
position set (format / content / answer_all, the POSMASK / ood_eval definition). summary.wdecomp, per edit i: target =
the diagonal cell, non-target = the mean of the row's off-diagonal cells; on the generated (answer) positions R_mag =
mean||w(non-target)|| / mean||w(target)|| (magnitude suppression), per-norm influence = K_all / mean||w|| (target and
non-target), influence_ratio = non-target / target (< 1 = direction avoidance, the off-target write lands in a lower-output
direction), and the identity offdiag K / diag K = R_mag x influence_ratio confirmed numerically.
Gated arms also: G[i][j] = the mean of edit i's gate sigmoid(k . x + b) (x = the down_proj input of the edited model, the
x the gate hooks read) over the layers and the positions of rule j's sequences, separately at the format positions (the
common token prefix and suffix of rule j's chat-templated prompts, mech_tool.roles_of's roles: C1 of mechv9g; the boundary,
the last prompt token, is suffix role 0), the other prompt positions (content) and the answer positions in the KL's three
segments (answer_first, answer_8, answer_all: the positions that PREDICT the answer tokens, so answer_first is the
boundary). Rank-1 arms also the direct-write norm at the same position sets
(mech_tool2's d = the write of the edit, here in the factored form || sum_e scale_e g_e (v_e . x) u_e || before the bf16
rounding of the plain weight write; g = 1 for plain edits), mean over positions, summed over layers.
Summary per run (K_all first; K_8, K_first, the gate means beside): diagonal mean, off-diagonal mean and their ratio, the
off-diagonal maximum (cell), per source rule i (row) the off-diagonal median / mean / max and the whole off-diagonal median
vs mean (an even leak vs one or two broad rules: the per-rule p of an N x p stacking model), the row of the keyword rule
(ifeval_keywords_existence; bundle B: 7:101), per column the off-diagonal mean beside that rule's stacking retention read
from the matching GSTACK run (whose session list is checked against the sessions read here).
Checks: none row exactly 0; diagonal > 0; restore after the run (down_proj weights equal, no gate / LoRA hook, the first
batch's original log-probabilities equal bit for bit); gated arms: the first rule's edit with k = 0, b = +50 (gate 1
everywhere) vs the same u, v, scale installed as a plain weight write, KL on one batch (equal up to the bf16 rounding of the
weight write; within 1 % expected).
FLOPs: 2 x parameters x target tokens (progress counter: the original answers' generation and every teacher-forced pass)
+ gate / write statistics (upper bound) positions x entries x (4 d_in + 2 d_out).

  run.py --run-id 1.1_XINTERF_<arm>_<bundle>_<seed set> --job 1.0/tools/xinterf.py --experiment 1.1_XINTERF --kind check
         -- --arm <arm> --bundle A|B --seed-set s1|s2
  xinterf.py --plan --arm <arm> --bundle A,B --seed-set s1   (no model: sessions, GSTACK link, items; dry run)
  xinterf.py --selftest                                         (CPU toy)
  xinterf.py --path-check --arm all --bundle A,B --seed-set-list s1,s2   (CPU, no model: main's own rule selection ->
         data -> batches -> masks for every arm x bundle x seed set, smoke and full; stand-in answers)
  --smoke: the bundle's output_code_remapping and ifeval_no_comma rules (both bundles, both seed sets), first 8 items each.
  --plain-install weight|hook (12-04 orchestrator; default weight = as before): hook puts the PLAIN rank-1 edits (v9, v9lmkl)
         on through the gated arms' path, each entry with the gate k = 0, b = +50 (sigmoid = 1.0 in float32;
         v9gate_install's forward hook out + scale (v . x) u in float32), so every arm's write reaches the residual the same
         way (the bf16 weight write drops the parts of s u v^T below W0's rounding step). Gated and LoRA arms are unchanged.
         With hook, every diagonal cell is also measured through the weight path (cells[j][j]["weight_path"]) and
         checks["plain_hook_vs_weight_diag"] sums the difference; result.json install_path records the choice.
Memory: model ~9.8 GiB + one batch (4 sequences <= ~600 tokens) of bf16 logits (~1.3 GiB) + float32 answer log-probs,
original and edited (2 x <= 1.1 GiB); expected peak <= ~16 GiB; --gpu-cap-gib 30.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import gate_stack as GS                                                        # noqa: E402  (1.1-gatestack, unchanged)
import v9gate_install as G                                                     # noqa: E402

TOOL, VERSION = "wdecomp", "wdecomp-1"
ARMS_OK = ("v9", "v9lmkl", "v9gate", "v9gatec", "v9gatex", "lora2")
GSTACK_RUN = {("v9", "s1"): "1.1_GSTACK_v9_{b}", ("v9", "s2"): "1.1_GSTACK2_v9_{b}",
              ("v9lmkl", "s1"): "1.1_GSTACK_v9lmkl_{b}", ("v9lmkl", "s2"): "1.1_GSTACK2_v9lmkl_{b}",
              ("v9gate", "s1"): "1.1_GSTACK_v9gate_{b}", ("v9gate", "s2"): "1.1_GSTACK2_v9gate_{b}",
              ("v9gatec", "s1"): "1.1_GSTACK3_v9gatec_{b}", ("v9gatec", "s2"): "1.1_GSTACK3s2_v9gatec_{b}",
              ("lora2", "s1"): "1.1_GSTACK3_lora2_{b}", ("lora2", "s2"): "1.1_GSTACK3s2_lora2_{b}",
              ("v9gatex", "s1"): "1.1_GSTACKX_v9gatex_{b}"}
POS_SETS = ("format", "content", "answer_first", "answer_8", "answer_all")
SEG8 = 8
KEYWORD_TASK = "ifeval_keywords_existence"
MEASURES = ("kl_all", "kl_8", "kl_first", "kl_token_mean", "flip_rate")
PRIMARY = "kl_all"
PLAIN_HOOK_B = 50.0                              # --plain-install hook: the gate bias of the plain entries (sigmoid = 1.0)
LM_PARAMS_TOTAL = 3880263168                     # 1.0/ops/model_params.json lm_params_total (the FLOPs basis of the split)


def as_hooked(rec):
    """--plain-install hook: the same plain rank-1 record with every entry given k = 0, b = +50, so the gate-aware
    EvalTarget.set_stack (v9gate_install) installs it as a forward hook (gate 1.0 exactly in float32) instead of the
    bfloat16 weight write; the same transform as the gated arms' b50 check"""
    if any("k" in e for ed, _ in rec["stack"] for e in ed):
        raise ValueError("as_hooked: the record is already gated")
    return dict(rec, stack=[([dict(e, k=torch.zeros_like(torch.as_tensor(e["v"]).float()), b=torch.tensor(PLAIN_HOOK_B))
                              for e in ed], sc) for ed, sc in rec["stack"]])


def log(msg):
    print(f"[xinterf {C.now_kst()}] {msg}", flush=True)


def rnd(x, n=6):
    return None if x is None else round(float(x), n)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def roles_of(ids):
    """mech_tool.roles_of (copied): (P, S) = the longest common token prefix / suffix of the prompts, S >= 1 (the boundary),
    P + S <= the shortest prompt"""
    n_min = min(len(x) for x in ids)
    P = 0
    while P < n_min and all(x[P] == ids[0][P] for x in ids):
        P += 1
    S = 0
    while S < n_min and all(x[-1 - S] == ids[0][-1 - S] for x in ids):
        S += 1
    S = max(S, 1)
    P = max(0, min(P, n_min - S))
    return P, S


def masks_for(plens, alens, T, P, S, device):
    """[B, T] bool masks for right-padded sequences prompt + answer: format = [0, P) and [plen - S, plen); content = the
    rest of the prompt; answer_all = the positions predicting the answer tokens [plen - 1, plen - 1 + alen), answer_8 its
    first min(8, alen), answer_first = plen - 1 (the boundary)"""
    B = len(plens)
    pos = torch.arange(T, device=device)[None].expand(B, T)
    pl = torch.tensor(plens, device=device)[:, None]
    al = torch.tensor(alens, device=device)[:, None]
    prompt = pos < pl
    fmt = prompt & ((pos < P) | (pos >= pl - S))
    a0 = pl - 1
    return {"format": fmt, "content": prompt & ~fmt, "answer_first": pos == a0,
            "answer_8": (pos >= a0) & (pos < a0 + torch.clamp(al, max=SEG8)), "answer_all": (pos >= a0) & (pos < a0 + al)}


def answer_kl(lo, le, tgt):
    """per position KL(original || edited) [n], first-position KL, argmax flips [n] for log-prob rows lo, le [n, V]
    (float32) and the answer tokens tgt [n]"""
    kl = (lo.exp() * (lo - le)).sum(-1)
    flip = (le.argmax(-1) != tgt)
    return kl, flip


class Stats:
    """forward hooks on every down_proj (registered before any gate hook; they only read the input): with `entries` set
    ({layer: [(scale, u, v, k | None, b | None)]}, float32 on the device) and `masks` set, they add per layer the gate
    (gated entries; mean over a layer's entries) and the factored direct-write norm || sum_e scale g (v . x) u || over the
    positions of each position set"""

    def __init__(self, down):
        self.L = len(down)
        self.entries = self.masks = None
        self.reset()
        for l, m in enumerate(down):
            m.register_forward_hook(self._hook(l))

    def reset(self):
        self.g = {s: [0.0] * self.L for s in POS_SETS}
        self.w = {s: [0.0] * self.L for s in POS_SETS}
        self.n = {s: 0 for s in POS_SETS}
        self.gated = False

    def add_counts(self):
        for s in POS_SETS:
            self.n[s] += int(self.masks[s].sum())

    def _hook(self, l):
        def fn(mod, args, out):
            if self.entries is None or self.masks is None:
                return None
            ents = self.entries.get(l)
            if not ents:
                return None
            x = args[0].float()
            acc, gs = None, []
            for scale, u, v, k, b in ents:
                g = torch.sigmoid(x @ k + b) if k is not None else None
                w = (x @ v)[..., None] * u * scale
                if g is not None:
                    w = g[..., None] * w
                    gs.append(g)
                acc = w if acc is None else acc + w
            wn = acc.norm(dim=-1)
            gm = torch.stack(gs).mean(0) if gs else None
            for s in POS_SETS:
                m = self.masks[s]
                self.w[s][l] += float((wn * m).sum())
                if gm is not None:
                    self.g[s][l] += float((gm * m).sum())
            self.gated = self.gated or bool(gs)
            return None
        return fn

    def summary(self):
        out = {}
        for s in POS_SETS:
            n = self.n[s]
            out[s] = {"positions": n,
                      "write_norm_layer_sum": rnd(sum(self.w[s]) / n) if n else None,
                      "gate_mean": rnd(sum(self.g[s]) / (n * self.L)) if (n and self.gated) else None,
                      "gate_per_layer": [rnd(x / n, 5) for x in self.g[s]] if (n and self.gated) else None}
        return out


class WriteCapture:
    """arm-agnostic residual write capture. mods = [(module, w0_or_None)]: the modules the edit writes through (rank-1 /
    gate: the down_proj; LoRA: every adapter module). One forward hook per module, attached AFTER the edit's own hooks
    (re-attach after each install), reads the module's FINAL output and subtracts the ORIGINAL module output on the same
    input: w(x) = out - F.linear(x, w0 or the live weight, bias). For a plain weight write the weight changed, so w0 is
    the stored original (ev.W0); for a gate / LoRA hook the weight is unchanged, so w0 is None and the live weight is the
    original. This is exactly what the edit adds to the residual, for every arm. Accumulates sum over modules and positions
    of ||w(x)|| per position set, and counts recomputed module-token pairs (auxiliary FLOPs)."""

    def __init__(self, mods):
        self.mods = mods
        self.handles = []
        self.masks = None
        self.reset()

    def reset(self):
        self.w = {s: 0.0 for s in POS_SETS}
        self.n = {s: 0 for s in POS_SETS}
        self.module_tokens = 0

    def add_counts(self):
        for s in POS_SETS:
            self.n[s] += int(self.masks[s].sum())

    def attach(self):
        self.detach()
        self.handles = [m.register_forward_hook(self._hook(w0)) for m, w0 in self.mods]

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, w0):
        def fn(mod, args, out):
            if self.masks is None:
                return None
            x = args[0]
            base = F.linear(x, w0 if w0 is not None else mod.weight, mod.bias)
            wn = (out - base).float().norm(dim=-1)                    # [B, T]
            self.module_tokens += int(wn.shape[0] * wn.shape[1])
            for sset in POS_SETS:
                self.w[sset] += float((wn * self.masks[sset]).sum())
            return None
        return fn


def rank1_entries(s, dev, override=None):
    """{layer: [(scale, u, v, k, b)]} of a rank-1 record's stack (float32 on dev); override(e) may change an edit copy"""
    out = {}
    for edits, scale in s["stack"]:
        for e in edits:
            e = dict(e)
            if override is not None:
                override(e)
            t = (lambda a: torch.as_tensor(a).float().to(dev))
            out.setdefault(int(e["layer"]), []).append(
                (float(scale), t(e["u"]), t(e["v"]), t(e["k"]) if "k" in e else None, t(e["b"]) if "b" in e else None))
    return out


class wrap_decode:
    """tokenizer.decode wrapped on the instance for a with-block: every call's ids are recorded; removed after (the class
    method is back)"""

    def __init__(self, tok):
        self.tok, self.seen = tok, []

    def __enter__(self):
        if "decode" in vars(self.tok):
            raise RuntimeError("tokenizer.decode is already wrapped")
        orig = self.tok.decode

        def dec(ids, *a, **kw):
            self.seen.append([int(t) for t in ids])
            return orig(ids, *a, **kw)
        self.tok.decode = dec
        return self.seen

    def __exit__(self, *exc):
        del self.tok.decode
        if "decode" in vars(self.tok):
            raise RuntimeError("tokenizer.decode could not be restored")
        return False


def capture_answers(ev, prompts, max_new, batch):
    """the grading path's original answers (EvalTarget.generate: NativeTarget.generate in batches of `batch`, prompt order
    kept) and their token ids: NativeTarget.generate decodes each completion (cut after the first end token, kept) with
    tokenizer.decode; that call is wrapped to record the ids, nothing else changes"""
    tok = ev.nt.tokenizer
    with wrap_decode(tok) as seen:
        texts = ev.generate(prompts, max_new, batch)
    orig = tok.decode
    if len(seen) != len(prompts) or any(orig(i, skip_special_tokens=True) != t for i, t in zip(seen, texts)):
        raise RuntimeError("the captured answer ids do not decode to the generated texts")
    return texts, seen


def gstack_link(arm, bundle, seed_set, recs, rules):
    """the matching stacking run: same sessions (edits.npz sha256 per rule) and its per-rule solo / stacked test and
    retention (read only)"""
    name = GSTACK_RUN.get((arm, seed_set))
    if not name:
        return {"run": None, "note": f"no GSTACK run is mapped for {arm} / {seed_set}"}
    run = name.format(b=bundle)
    r = C.read_json(C.V / "runs" / run / "result.json")
    if not isinstance(r, dict):
        return {"run": run, "found": False}
    sess = {x.get("rule"): x for x in (r.get("sessions") or {}).get(arm) or []}
    same = {k: (sess.get(k) or {}).get("edits_npz_sha256") == recs[k]["edits_npz_sha256"] for k in rules}
    ar = (r.get("by_arm") or {}).get(arm) or {}
    per = {k: {"solo_test": ((ar.get("solo") or {}).get(k) or {}).get("test_reward"),
               "stacked_test": ((ar.get("stacked") or {}).get(k) or {}).get("test_reward"),
               "retention_test": ((ar.get("stacked") or {}).get(k) or {}).get("retention_test")} for k in rules}
    return {"run": run, "found": True, "same_sessions": all(same.values()) and sorted(sess) == sorted(rules),
            "same_by_rule": same, "gstack_rules": sorted(sess), "per_rule": per,
            "gstack_dropped": (r.get("bundle") or {}).get("dropped")}


def dist(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    med = xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])
    return {"n": n, "median": rnd(med, 8), "mean": rnd(sum(xs) / n, 8), "max": rnd(xs[-1], 8), "min": rnd(xs[0], 8)}


def matrix_summary(val, rules):
    """val(i, j) -> number or None: diagonal / off-diagonal summary, per source rule i (row) and per target rule j
    (column) the off-diagonal distribution, the whole off-diagonal median vs mean"""
    diag = [val(k, k) for k in rules]
    off = [(i, j, val(i, j)) for i in rules for j in rules if i != j]
    offv = [v for _, _, v in off if v is not None]
    dm, om = mean(diag), mean(offv)
    mx = max(((v, i, j) for i, j, v in off if v is not None), default=None)
    d_all = dist(offv)
    return {"diag_mean": rnd(dm, 8), "offdiag_mean": rnd(om, 8),
            "offdiag_over_diag": rnd(om / dm) if (om is not None and dm) else None,
            "offdiag_max": ({"value": rnd(mx[0], 8), "edit": mx[1], "prompts_of": mx[2]} if mx else None),
            "offdiag_distribution": d_all,
            "offdiag_median_over_mean": rnd(d_all["median"] / d_all["mean"]) if (d_all and d_all["mean"]) else None,
            "by_source_rule": {i: dist([val(i, j) for j in rules if j != i]) for i in rules},
            "by_target_rule": {j: dist([val(i, j) for i in rules if i != j]) for j in rules},
            "diag": {k: rnd(val(k, k), 8) for k in rules}}


def wdecomp_summary(cells, rules, gen="answer_all"):
    """the magnitude-suppression vs direction-avoidance decomposition of cross-interference, per edit i: target = the
    diagonal cell[i][i] (edit i on its own rule's prompts), non-target = the mean over j != i of cell[i][j]. On the
    generated (answer) positions: R_mag = mean ||w(non-target)|| / mean ||w(target)|| (how much the edit shrinks its write
    magnitude off-target); per-norm influence = K_all / mean ||w|| (target and non-target); influence ratio = non-target /
    target (< 1 = the off-target write lands in a lower-output direction). Decomposition identity: offdiag K / diag K =
    R_mag x influence_ratio (confirmed numerically). Also the format / content write-norm ratios."""
    def avg(i, pick):
        xs = [pick(cells.get(i, {}).get(j) or {}) for j in rules if j != i]
        xs = [x for x in xs if x is not None]
        return (sum(xs) / len(xs)) if xs else None
    wn = lambda c, ps: (c.get("write_norm") or {}).get(ps)
    klof = lambda c: (c.get("kl_all") or {}).get("all")
    per = {}
    for i in rules:
        di = cells.get(i, {}).get(i) or {}
        wt, knt = wn(di, gen), klof(di)
        wnt = avg(i, lambda c: wn(c, gen)); kntt = avg(i, lambda c: klof(c))
        rmag = (wnt / wt) if (wt and wnt is not None) else None
        infl_t = (knt / wt) if (wt and knt is not None) else None
        infl_nt = (kntt / wnt) if (wnt and kntt is not None) else None
        iratio = (infl_nt / infl_t) if (infl_t and infl_nt is not None) else None
        prod = (rmag * iratio) if (rmag is not None and iratio is not None) else None
        actual = (kntt / knt) if (knt and kntt is not None) else None
        per[i] = {"w_gen_target": rnd(wt, 6), "w_gen_nontarget": rnd(wnt, 6), "R_mag": rnd(rmag, 6),
                  "kl_target": rnd(knt, 8), "kl_nontarget": rnd(kntt, 8),
                  "influence_target": rnd(infl_t, 6), "influence_nontarget": rnd(infl_nt, 6),
                  "influence_ratio": rnd(iratio, 6), "product_Rmag_x_influence_ratio": rnd(prod, 6),
                  "actual_offdiag_over_diag_kl": rnd(actual, 6),
                  "decomp_abs_error": rnd(abs(prod - actual), 8) if (prod is not None and actual is not None) else None,
                  "w_fmt_ratio_nt_over_t": rnd((avg(i, lambda c: wn(c, "format")) or 0) / wn(di, "format"), 6) if wn(di, "format") else None,
                  "w_content_ratio_nt_over_t": rnd((avg(i, lambda c: wn(c, "content")) or 0) / wn(di, "content"), 6) if wn(di, "content") else None}
    def m(key):
        xs = [per[i][key] for i in rules if per[i].get(key) is not None]
        return rnd(sum(xs) / len(xs), 6) if xs else None
    return {"generated_positions": gen, "per_edit": per,
            "arm_mean": {k: m(k) for k in ("R_mag", "influence_ratio", "product_Rmag_x_influence_ratio",
                                           "actual_offdiag_over_diag_kl", "decomp_abs_error")},
            "rule": "w(x) = edited module output - original module output (arm-agnostic: the residual the edit adds), summed "
                    "over edited modules, mean over the generated (answer) positions; target = diagonal, non-target = mean of "
                    "the row's off-diagonal cells; see the field doc"}


def summarize(cells, rules, link, task_of):
    """K_all first (kl_all / all), then the other measures and groups, and the gate / write means per position set; the
    keyword rule's row; columns vs the stacking retention"""
    out = {"primary": f"{PRIMARY}/all"}
    for meas in MEASURES:
        for grp in ("all", "targets", "controls"):
            out[f"{meas}/{grp}"] = matrix_summary(
                lambda i, j, meas=meas, grp=grp: ((cells.get(i, {}).get(j) or {}).get(meas) or {}).get(grp), rules)
    for ps in POS_SETS:
        if any(((cells.get(i, {}).get(j) or {}).get("write_norm") or {}).get(ps) is not None for i in rules for j in rules):
            out[f"write_norm/{ps}"] = matrix_summary(
                lambda i, j, ps=ps: ((cells.get(i, {}).get(j) or {}).get("write_norm") or {}).get(ps), rules)
    out["wdecomp"] = wdecomp_summary(cells, rules)
    kw = [k for k in rules if task_of[k] == KEYWORD_TASK]
    out["keyword_row"] = {k: {j: {m: (cells[k][j].get(m) or {}).get("all") for m in MEASURES}
                              | {"write_norm": cells[k][j].get("write_norm")} for j in rules} for k in kw}
    if link.get("found"):
        col = {j: (out[f"{PRIMARY}/all"]["by_target_rule"].get(j) or {}).get("mean") for j in rules}
        out["columns_vs_retention"] = {j: {"offdiag_K_all_into_j": col.get(j),
                                           "retention_test": link["per_rule"][j]["retention_test"],
                                           "stacked_test": link["per_rule"][j]["stacked_test"],
                                           "solo_test": link["per_rule"][j]["solo_test"]} for j in rules}
        pts = [(col[j], link["per_rule"][j]["retention_test"]) for j in rules
               if col.get(j) is not None and link["per_rule"][j]["retention_test"] is not None]
        if len(pts) >= 3:
            from scipy.stats import spearmanr
            rho, p = spearmanr([a for a, _ in pts], [b for _, b in pts])
            out["columns_vs_retention_spearman"] = {"n": len(pts), "rho": rnd(rho), "p_two_sided": rnd(p),
                                                    "note": "descriptive only (one bundle, few rules)"}
    return out


# ---------------------------------------------------------------- --selftest (CPU toy)

def selftest():
    res = {}
    g = torch.Generator().manual_seed(5)
    # KL: equal rows -> exactly 0; different -> > 0
    lo = torch.log_softmax(torch.randn(6, 11, generator=g), -1)
    le = torch.log_softmax(torch.randn(6, 11, generator=g), -1)
    tgt = lo.argmax(-1)
    k0, f0 = answer_kl(lo, lo.clone(), tgt)
    k1, _ = answer_kl(lo, le, tgt)
    res["kl_same_is_zero"] = bool((k0 == 0).all()) and not bool(f0.any())
    res["kl_diff_positive"] = bool((k1 > 0).all())
    # masks
    m = masks_for([6, 5], [3, 1], 9, 2, 2, "cpu")
    m2 = masks_for([4], [11], 16, 1, 1, "cpu")
    res["masks"] = bool(m["format"][0].tolist() == [1, 1, 0, 0, 1, 1, 0, 0, 0] and
                        m["content"][0].tolist() == [0, 0, 1, 1, 0, 0, 0, 0, 0] and
                        m["answer_all"][0].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 0] and
                        m["answer_first"][0].tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 0] and
                        m["answer_8"][0].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 0] and
                        m["answer_all"][1].tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0] and
                        m["format"][1].tolist() == [1, 1, 0, 1, 1, 0, 0, 0, 0] and
                        int(m2["answer_8"].sum()) == 8 and int(m2["answer_all"].sum()) == 11)
    # WriteCapture on the gate_stack toy EvalTarget: the unified w(x) = edited - original, every arm
    ev = GS._toy_ev()
    st = Stats(ev.down)                                           # the factored writer, for cross-checking
    rg = GS._toy_rule(True)
    d_in = int(ev.down[0].weight.shape[1])
    x = torch.randn(2, 9, d_in, generator=g).to(torch.bfloat16)
    msk = masks_for([6, 5], [3, 1], 9, 2, 2, "cpu")
    res["positions"] = [int(msk[sset].sum()) for sset in POS_SETS] == [8, 3, 2, 4, 4]

    def cap_w(mods, install_rule, masks):
        c = WriteCapture(mods)
        ev.set_stack(GS.pairs(GS.entries(install_rule)) if install_rule else [])
        c.reset(); c.masks = masks; c.attach(); c.add_counts()
        with torch.no_grad():
            for mm in ev.down:
                mm(x)
        c.detach(); c.masks = None
        ev.set_stack([])
        return {sset: (c.w[sset] / c.n[sset] if c.n[sset] else 0.0) for sset in POS_SETS}

    def factored_w(ent, masks):                                  # Stats' direct ||sum scale g (v.x) u|| per position
        st.reset(); st.entries = ent; st.masks = masks; st.add_counts()
        with torch.no_grad():
            for mm in ev.down:
                mm(x)
        st.entries = None
        return {sset: (sum(st.w[sset]) / st.n[sset] if st.n[sset] else 0.0) for sset in POS_SETS}
    # NB: factored_w reads the module INPUT (before the edit), so run it on the un-installed model
    close = lambda a, b, t=5e-3: all(abs(a[sset] - b[sset]) <= t * max(abs(b[sset]), 1.0) + 1e-3 for sset in POS_SETS)
    # gated edit installed by hooks: captured delta == the factored gated term
    cap_gate = cap_w([(m, None) for m in ev.down], rg, msk)
    fac_gate = factored_w(rank1_entries(rg, "cpu"), msk)
    res["capture_equals_factored_gate"] = close(cap_gate, fac_gate)
    # plain weight write: captured delta (vs stored W0) == the factored plain write
    rp = GS._toy_rule(False)
    cap_plain = cap_w(list(zip(ev.down, ev.W0)), rp, msk)
    fac_plain = factored_w(rank1_entries(rp, "cpu"), msk)
    res["capture_equals_factored_plain"] = close(cap_plain, fac_plain)
    res["nonzero_writes"] = cap_gate["answer_all"] > 0 and cap_plain["answer_all"] > 0

    def k0b50(e):
        e["k"], e["b"] = torch.zeros_like(torch.as_tensor(e["k"])), torch.tensor(50.0)
    # a gate k=0,b=+50 edit (gate==1) captured by hooks == the same u,v,scale as a plain weight write
    rg50 = GS._toy_rule(True)
    for ed, _ in rg50["stack"]:
        for e in ed:
            k0b50(e)
    cap_b50 = cap_w([(m, None) for m in ev.down], rg50, msk)
    rp_same = {"session_id": rg50["session_id"], "ks": rg50["ks"],
               "stack": [([{k: e[k] for k in ("layer", "u", "v")} for e in rg50["stack"][0][0]], rg50["stack"][0][1])]}
    cap_b50_plain = cap_w(list(zip(ev.down, ev.W0)), rp_same, msk)
    res["k0b50_delta_equals_plain"] = close(cap_b50, cap_b50_plain, t=2e-2)
    # install / restore on the toy target through gate_stack's paths
    ev.set_stack(GS.pairs(GS.entries(rg)))
    res["gated_install_hooks"] = sorted(ev._gate_layers) == [0, 1, 2] and all(torch.equal(a.weight, b) for a, b in zip(ev.down, ev.W0))
    ev.set_stack([])
    res["restore"] = not ev._gate_layers and not ev._gate_handles and all(torch.equal(a.weight, b) for a, b in zip(ev.down, ev.W0))
    rp = GS._toy_rule(False)
    ev.set_stack(GS.pairs(GS.entries(rp)))
    res["plain_install_writes"] = not ev._gate_layers and not all(torch.equal(a.weight, b) for a, b in zip(ev.down, ev.W0))
    ev.set_stack([])
    res["plain_restore"] = all(torch.equal(a.weight, b) for a, b in zip(ev.down, ev.W0))
    xin = torch.randn(2, 9, int(ev.down[0].weight.shape[1]), generator=g).to(torch.bfloat16)
    with torch.no_grad():
        ev.set_stack(GS.pairs(GS.entries(rp)))
        y_w = [mm(xin).float() for mm in ev.down]
        rh = as_hooked(rp)
        ev.set_stack(GS.pairs(GS.entries(rh)))
        hooked = sorted(ev._gate_layers)
        y_h = [mm(xin).float() for mm in ev.down]
        ev.set_stack([])
        y_0 = [mm(xin).float() for mm in ev.down]
    res["plain_hook_install"] = (hooked == sorted({e["layer"] for ed, _ in rp["stack"] for e in ed}) and
                                 all(float((a - b).abs().max()) <= 0.05 * float((a - c).abs().max()) + 1e-2
                                     for a, b, c in zip(y_h, y_w, y_0)))
    res["plain_hook_restore"] = (not ev._gate_layers and not ev._gate_handles and
                                 all(torch.equal(a.weight, b) for a, b in zip(ev.down, ev.W0)))
    try:
        as_hooked(rg)
        res["as_hooked_refuses_gated"] = False
    except ValueError:
        res["as_hooked_refuses_gated"] = True
    res["roles"] = roles_of([[2, 5, 9, 1, 7, 8], [2, 5, 3, 3, 7, 8], [2, 5, 4, 7, 8]]) == (2, 2)
    try:                                                # the decode wrap on the real tokenizer (when the cache has it)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(C.target_snapshot())
        ids = tok("Hello world, this is a test.", add_special_tokens=False).input_ids + [tok.eos_token_id]
        want = tok.decode(ids, skip_special_tokens=True)
        with wrap_decode(tok) as seen:
            got = tok.decode(ids, skip_special_tokens=True)
        res["decode_wrap"] = (got == want and seen == [ids] and "decode" not in vars(tok)
                              and tok.decode(ids, skip_special_tokens=True) == want)
    except OSError as ex:
        res["decode_wrap_skipped"] = f"{type(ex).__name__}: {ex}"[:200]
    res["all_ok"] = all(v for v in res.values() if isinstance(v, bool))
    print(json.dumps(res, indent=1))
    return 0 if res["all_ok"] else 1


# ---------------------------------------------------------------- rule selection, data, batches (main and --path-check)

SMOKE_TASKS = ("output_code_remapping", "ifeval_no_comma")   # gate_stack's smoke rules, by task: in every bundle and seed set


def select_rules(bundle, seed_set, smoke):
    """the bundle's rules in the seed set's naming; --smoke: its output_code_remapping and ifeval_no_comma rules (12-04 fix:
    gate_stack's smoke keys are bundle A's, so bundle B's smoke list was empty)"""
    rs = GS.bundle_keys(bundle, seed_set)
    if smoke:
        rs = [k for k in rs if k.split(":")[0] in SMOKE_TASKS]
    if not rs:
        raise SystemExit(f"refused: no rule selected for bundle {bundle} / {seed_set} (smoke {smoke})")
    return rs


def build_data(rules, recs, tcfg, smoke, smoke_items, prompt_ids, answers):
    """per rule j: the task rebuilt from the record (task_id checked), its test items (every group, the episode's order;
    --smoke: the first smoke_items), prompt ids, the original answers' ids (answers(prompts, max_new, batch) -> ids), roles"""
    import tasks as T
    import run_1_1_auto as A
    data = {}
    for k in rules:
        s0 = recs[k]
        task = T.make_task({"source": A.source_of(s0["task"]), "family": s0["task"], "split": s0["split"],
                            "episode_seed": int(s0["episode"])}, tcfg["items"])
        if task.task_id != s0["episode_id"]:
            raise SystemExit(f"refused: rebuilt task_id {task.task_id} != recorded {s0['episode_id']}")
        items = task.items("test")
        grp = {it["id"]: g for g in task.groups for it in task.test[g]}
        if smoke:
            items = items[:smoke_items]
        if not items:
            raise SystemExit(f"refused: {k} has no test item")
        max_new = getattr(task, "max_new_tokens", None) or tcfg["eval"]["max_new_tokens"]
        aids = answers([it["prompt"] for it in items], max_new, tcfg["eval"]["test_batch"])
        pids = [list(prompt_ids(it["prompt"])) for it in items]
        P, S_ = roles_of(pids)
        data[k] = {"task": task, "items": items, "pids": pids, "aids": aids, "P": P, "S": S_, "max_new": max_new,
                   "group": ["targets" if grp[it["id"]] == task.target_group else "controls" for it in items]}
    return data


def batches_of(dj, batch):
    """the teacher-forced batches of one rule: items sorted by prompt + answer length, `batch` at a time, items without
    an answer token left out; never empty lists"""
    order = sorted(range(len(dj["items"])), key=lambda n: len(dj["pids"][n]) + len(dj["aids"][n]))
    out = []
    for bn in range(0, len(order), batch):
        idx = [n for n in order[bn:bn + batch] if len(dj["aids"][n]) > 0]
        if idx:
            out.append(idx)
    return out


def path_check(arms, bundles, seed_sets, batch, smoke_items):
    """CPU, no model: main's own path for every arm x bundle x seed set, smoke and full -- select_rules, load_all, the
    GSTACK link, build_data (the real tokenizer's prompt ids; stand-in answers of 3 tokens), batches_of, the masks of
    every batch, the probe batch and the gated check's batch -- and every list must be non-empty"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.target_snapshot())
    nt_like = types.SimpleNamespace(tokenizer=tok)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    rows, bad = [], []
    fake = (lambda prompts, max_new, b: [[tok.eos_token_id] * 3 for _ in prompts])
    for arm in arms:
        for sset in seed_sets:
            for b in bundles:
                if (arm, sset) not in GSTACK_RUN:
                    continue
                for smoke in (True, False):
                    tag = f"{arm}/{b}/{sset}/{'smoke' if smoke else 'full'}"
                    try:
                        rules = select_rules(b, sset, smoke)
                        recs_all, problems = GS.load_all([arm], [b], lambda b_, r=rules: r, sset)
                        if problems:
                            raise RuntimeError("; ".join(problems)[:500])
                        recs = recs_all[b][arm]
                        link = gstack_link(arm, b, sset, recs, rules)
                        data = build_data(rules, recs, tcfg, smoke, smoke_items,
                                          lambda p: C._prompt_ids_v5(nt_like, p), fake)
                        nb = 0
                        for j in rules:
                            bl = batches_of(data[j], batch)
                            if not bl:
                                raise RuntimeError(f"{j}: no batch")
                            for idx in bl:
                                brows = [(data[j]["pids"][n], data[j]["aids"][n]) for n in idx]
                                T_ = max(len(p_) + len(a_) for p_, a_ in brows)
                                msk = masks_for([len(p_) for p_, _ in brows], [len(a_) for _, a_ in brows], T_,
                                                data[j]["P"], data[j]["S"], "cpu")
                                if int(msk["answer_all"].sum()) != sum(len(a_) for _, a_ in brows):
                                    raise RuntimeError(f"{j}: answer mask count")
                            nb += len(bl)
                        probe = batches_of(data[rules[0]], batch)[0]
                        row = {"case": tag, "rules": len(rules), "items": sum(len(data[k]["items"]) for k in rules),
                               "batches": nb, "probe_batch": len(probe), "roles": {k: [data[k]["P"], data[k]["S"]] for k in rules},
                               "gstack": link.get("run"), "same_sessions": link.get("same_sessions") if not smoke else "n/a (smoke)"}
                        if not smoke and link.get("found") and not link.get("same_sessions"):
                            raise RuntimeError(f"sessions differ from {link['run']}")
                        rows.append(row)
                    except (Exception, SystemExit) as ex:                # noqa: BLE001
                        bad.append(f"{tag}: {type(ex).__name__}: {ex}")
    out = {"tool": TOOL, "mode": "path-check", "cases": len(rows) + len(bad), "ok": len(rows), "bad": bad, "rows": rows}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if not bad else 1


def install_path_of(arm, plain_install):
    """how the arm's edits reach the residual stream in this run"""
    kind = GS.kind_of(arm)
    gated = bool(GS.ARMS[arm]["gated"])
    plain_as_hook = plain_install == "hook" and kind != "lora" and not gated
    path = ("LoRA hooks (lora_merge_check.MergeSession._ev_weights)" if kind == "lora" else
            "gate hooks (v9gate_install), the stored k, b" if gated else
            "gate hooks (v9gate_install) with k = 0, b = +50 (gate 1.0)" if plain_as_hook else
            "bf16 weight write (EvalTarget.set_stack)")
    return {"plain_install": plain_install, "plain_as_hook": plain_as_hook, "path": path,
            "note": None if plain_install == "weight" or plain_as_hook else
            "--plain-install hook does not apply to this arm (already hook-installed); unchanged"}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir")
    ap.add_argument("--config")                                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--path-check", action="store_true", help="CPU: main's rule selection -> data -> batches, every case")
    ap.add_argument("--arm", default="v9")
    ap.add_argument("--bundle", default="A", help="A or B (--plan: comma list)")
    ap.add_argument("--seed-set", default="s1", choices=sorted(GS.SEED_SETS))
    ap.add_argument("--seed-set-list", default="s1,s2", help="--path-check only")
    ap.add_argument("--batch", type=int, default=4, help="teacher-forced sequences per forward")
    ap.add_argument("--smoke-items", type=int, default=8)
    ap.add_argument("--gpu-cap-gib", type=float, default=30.0)
    ap.add_argument("--plain-install", default="weight", choices=("weight", "hook"),
                    help="plain rank-1 edits: bf16 weight write (default) or the gate hook with k = 0, b = +50")
    args = ap.parse_args([x for x in sys.argv[1:] if x != "--"])
    if args.selftest:
        return selftest()
    if args.path_check:
        return path_check([a for a in args.arm.split(",") if a] if args.arm != "all" else list(ARMS_OK),
                          [b for b in args.bundle.split(",") if b], [x for x in args.seed_set_list.split(",") if x],
                          args.batch, args.smoke_items)
    if args.arm not in ARMS_OK:
        sys.exit(f"refused: --arm {args.arm!r} (one of {ARMS_OK})")
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    bs = [b.strip() for b in args.bundle.split(",") if b.strip()]
    if not bs or any(b not in GS.BUNDLES for b in bs):
        sys.exit(f"refused: --bundle {args.bundle!r} (A, B)")
    def rules_of(b):
        return select_rules(b, args.seed_set, smoke)
    import tasks as T
    import run_1_1_auto as A
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    recs_all, problems = GS.load_all([args.arm], bs, rules_of, args.seed_set)
    if args.plan:
        out = {"tool": TOOL, "mode": "plan", "arm": args.arm, "seed_set": args.seed_set, "smoke": smoke, "problems": problems,
               "install_path": install_path_of(args.arm, args.plain_install), "bundles": {}}
        for b in bs:
            rules = rules_of(b)
            recs = recs_all[b][args.arm]
            bo = {"rules": rules, "sessions": {k: GS.rec_row(recs[k]) for k in rules if k in recs}, "items": {}}
            if all(k in recs for k in rules):
                bo["gstack"] = {k: v for k, v in gstack_link(args.arm, b, args.seed_set, recs, rules).items() if k != "per_rule"}
                if bo["gstack"].get("found") is False or bo["gstack"].get("same_sessions") is False:
                    problems.append(f"{b}: GSTACK link {bo['gstack']}")
            for k in rules:
                if k not in recs:
                    continue
                s0 = recs[k]
                task = T.make_task({"source": A.source_of(s0["task"]), "family": s0["task"], "split": s0["split"],
                                    "episode_seed": int(s0["episode"])}, tcfg["items"])
                if task.task_id != s0["episode_id"]:
                    problems.append(f"{b}/{k}: task_id {task.task_id} != {s0['episode_id']}")
                n = {g: len(task.test[g]) for g in task.groups}
                bo["items"][k] = {"by_group": n, "target_group": task.target_group,
                                  "max_new": getattr(task, "max_new_tokens", None) or tcfg["eval"]["max_new_tokens"]}
            nr = len(rules)
            ni = sum(sum(v["by_group"].values()) for v in bo["items"].values())
            bo["passes"] = {"teacher_forced_sequences": ni * (nr + 2), "generated_answers": ni,
                            "installs": sum(-(-sum(v["by_group"].values()) // args.batch) for v in bo["items"].values()) * (nr + 1)}
            out["bundles"][b] = bo
        out["memory_plan_gib"] = {"model_bf16": 9.8, "batch_logits_bf16": "<= 1.3 (4 x 600 x 262144)",
                                  "answer_logprobs_f32": "<= 2 x 1.1", "expected_peak": "<= 16", "cap": args.gpu_cap_gib,
                                  "launcher_size": 24}
        out["problems"] = problems
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0 if not problems else 1
    if problems:
        sys.exit("refused: " + "; ".join(problems)[:3000])
    if len(bs) != 1:
        sys.exit("refused: one bundle per run")
    bundle = bs[0]
    if not args.run_dir:
        sys.exit("refused: --run-dir is required")
    import stack_check as S
    import write_tool as W
    import regmean_check as R
    out_dir = S.project_path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "result.json").exists() and not (args.resume or os.environ.get("RUN_RESUME") == "1"):
        sys.exit(f"refused: {out_dir}/result.json exists")
    rules = rules_of(bundle)
    recs = recs_all[bundle][args.arm]
    lora = GS.kind_of(args.arm) == "lora"
    gated = bool(GS.ARMS[args.arm]["gated"])
    link = gstack_link(args.arm, bundle, args.seed_set, recs, rules)
    if not smoke and link.get("found") and not link.get("same_sessions"):
        sys.exit(f"refused: the sessions differ from {link['run']}'s: {link['same_by_rule']}")
    ipath = install_path_of(args.arm, args.plain_install)
    hook_plain = ipath["plain_as_hook"]
    recs_w = None
    aux_tokens = 0                                                    # forward tokens of the weight-path diagonal (hook)
    if hook_plain:                                                    # --plain-install hook: k = 0, b = +50 hooks
        recs_w = recs                                                 # the weight-path records (diagonal, auxiliary)
        recs = {k: as_hooked(v) for k, v in recs.items()}
    BL = LM = None
    if lora:
        import baseline_lora as BL
        import lora_merge_check as LM

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out_dir / "progress.json")
    C.apply_gpu_cap(log)
    prog.update(stage="load", n=1 + 2 * len(rules), k=0, errors=0, last_progress_at=C.now_kst())
    models = S.EvalModels(prog, W)
    ev = models.ev
    G.make_gate_aware(ev, ev.down, "ev")
    nt, dev = ev.nt, ev.nt.device
    n_params = int(sum(p.numel() for p in nt.model.parameters()))
    d_in, d_out = int(ev.down[0].weight.shape[1]), int(ev.down[0].weight.shape[0])
    if args.gpu_cap_gib and torch.cuda.is_available():
        frac = min(0.5, args.gpu_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    inst = types.SimpleNamespace(m=models)
    if lora:
        for k in rules:
            recs[k]["weights"] = {kk: (x.to(dev), y.to(dev)) for kk, (x, y) in recs[k]["weights"].items()}

    def install(k, rec=None):
        rec = rec or recs[k]
        if lora:
            LM.MergeSession._ev_weights(inst, LM.solo_entry(rec))      # the LoRA arm's grading install (hooks)
        else:
            ev.set_stack(GS.pairs(GS.entries(rec)))                   # Session._ev_weights: plain writes / gate hooks

    def restore():
        if lora:
            LM.MergeSession._ev_weights(inst, [])
        else:
            ev.set_stack([])

    def restored():
        ok = all(torch.equal(m.weight, w0) for m, w0 in zip(ev.down, ev.W0)) and not getattr(ev, "_gate_layers", set()) \
            and not getattr(ev, "_gate_handles", [])
        if lora:
            ok = ok and not BL._HOOKS["ev"] and LM.DENSE.restored()
        return ok
    pad = nt.generation_config.pad_token_id
    pad = int(pad if pad is not None else nt.tokenizer.eos_token_id)

    @torch.inference_mode()
    def tf_logprobs(batch_rows):
        """teacher-forced forward of [(prompt ids, answer ids)] (right padded, attention mask): per row the float32
        log-probabilities at the positions predicting the answer tokens [alen, V]"""
        T_ = max(len(p) + len(a) for p, a in batch_rows)
        ids = torch.full((len(batch_rows), T_), pad, dtype=torch.long, device=dev)
        am = torch.zeros_like(ids)
        for b, (p, a) in enumerate(batch_rows):
            ids[b, :len(p) + len(a)] = torch.tensor(p + a, device=dev)
            am[b, :len(p) + len(a)] = 1
        lg = nt.model(input_ids=ids, attention_mask=am, use_cache=False).logits
        models._count(int(am.sum()), 0)
        out = []
        for b, (p, a) in enumerate(batch_rows):
            out.append(torch.log_softmax(lg[b, len(p) - 1:len(p) + len(a) - 1].float(), -1))
        del lg
        return out, T_

    # ---- tasks, prompts, the original answers (grading path), roles
    cells, timing, checks, warnings = {}, {}, {}, []
    t0 = time.time()
    restore()
    data = build_data(rules, recs, tcfg, smoke, args.smoke_items, nt._prompt_ids,
                      lambda prompts, max_new, b: capture_answers(ev, prompts, max_new, b)[1])
    prog.update(stage="answers", k=1, last_progress_at=C.now_kst())
    timing["answers"] = round(time.time() - t0, 1)
    rows_i = ["none"] + rules
    if lora:
        cap_mods = [(m, None) for _, _, m in BL.lora_modules(ev.layers)]       # adapter hooks: weight unchanged
    elif gated or hook_plain:
        cap_mods = [(m, None) for m in ev.down]                                # gate hooks: weight unchanged
    else:
        cap_mods = list(zip(ev.down, ev.W0))                                   # plain weight write: the stored original
    cap = WriteCapture(cap_mods)
    n_cap_modules = len(cap_mods)
    wcap_module_tokens = 0
    probe_hash = None

    # ---- per rule j (prompts) and batch: the original log-probs once, then every edit i alone
    for jn, j in enumerate(rules):
        dj = data[j]
        acc = {i: {"kl": [], "k8": [], "first": [], "tok": [], "flip": [], "grp": []} for i in rows_i}
        accw = {"kl": [], "k8": [], "first": [], "tok": [], "flip": [], "grp": []}    # hook: diagonal, weight path
        for i in rows_i:
            cells.setdefault(i, {})
        wacc = {i: {"w": {sset: 0.0 for sset in POS_SETS}, "n": {sset: 0 for sset in POS_SETS}, "module_tokens": 0}
                for i in rules}
        t1 = time.time()
        for bn, idx in enumerate(batches_of(dj, args.batch)):
            brows = [(dj["pids"][n], dj["aids"][n]) for n in idx]
            restore()
            lo, T_ = tf_logprobs(brows)
            if jn == 0 and bn == 0:
                probe_hash = hashlib.sha256(lo[0].cpu().numpy().tobytes()).hexdigest()
            msk = masks_for([len(p) for p, _ in brows], [len(a) for _, a in brows], T_, dj["P"], dj["S"], dev)
            tg = [torch.tensor(a, device=dev) for _, a in brows]
            for i in rows_i:
                if i == "none":
                    restore()
                else:
                    install(i)
                    cap.reset()
                    cap.masks = msk
                    cap.attach()
                    cap.add_counts()
                le, _ = tf_logprobs(brows)
                if i != "none":
                    cap.detach()
                    cap.masks = None
                    sa = wacc[i]
                    for sset in POS_SETS:
                        sa["w"][sset] += cap.w[sset]
                        sa["n"][sset] += cap.n[sset]
                    sa["module_tokens"] += cap.module_tokens
                for b, n in enumerate(idx):
                    kl, flip = answer_kl(lo[b], le[b], tg[b])
                    a_ = acc[i]
                    a_["kl"].append(float(kl.mean()))
                    a_["k8"].append(float(kl[:SEG8].mean()))
                    a_["first"].append(float(kl[0]))
                    a_["tok"].append((float(kl.sum()), int(kl.numel())))
                    a_["flip"].append((int(flip.sum()), int(flip.numel())))
                    a_["grp"].append(dj["group"][n])
                del le
            if hook_plain:                                            # the same diagonal cell through the weight path
                restore()
                ev.set_stack(GS.pairs(GS.entries(recs_w[j])))
                lw, _ = tf_logprobs(brows)
                aux_tokens += sum(len(p_) + len(a_) for p_, a_ in brows)   # = the attention mask's sum tf_logprobs counted
                for b, n in enumerate(idx):
                    kl, flip = answer_kl(lo[b], lw[b], tg[b])
                    accw["kl"].append(float(kl.mean()))
                    accw["k8"].append(float(kl[:SEG8].mean()))
                    accw["first"].append(float(kl[0]))
                    accw["tok"].append((float(kl.sum()), int(kl.numel())))
                    accw["flip"].append((int(flip.sum()), int(flip.numel())))
                    accw["grp"].append(dj["group"][n])
                del lw
            restore()
            del lo
        # cells of column j
        def cell_of(a_):
            cell = {"n_items": len(a_["kl"])}
            for meas in MEASURES:
                cell[meas] = {}
                for grp in ("all", "targets", "controls"):
                    sel = [n for n, g in enumerate(a_["grp"]) if grp == "all" or g == grp]
                    if not sel:
                        cell[meas][grp] = None
                    elif meas == "kl_all":
                        cell[meas][grp] = rnd(mean([a_["kl"][n] for n in sel]), 8)
                    elif meas == "kl_8":
                        cell[meas][grp] = rnd(mean([a_["k8"][n] for n in sel]), 8)
                    elif meas == "kl_first":
                        cell[meas][grp] = rnd(mean([a_["first"][n] for n in sel]), 8)
                    elif meas == "kl_token_mean":
                        cell[meas][grp] = rnd(sum(a_["tok"][n][0] for n in sel) / max(1, sum(a_["tok"][n][1] for n in sel)), 8)
                    else:
                        cell[meas][grp] = rnd(sum(a_["flip"][n][0] for n in sel) / max(1, sum(a_["flip"][n][1] for n in sel)), 6)
            cell["n_answer_tokens"] = sum(t[1] for t in a_["tok"])
            return cell
        for i in rows_i:
            a_ = acc[i]
            cell = cell_of(a_)
            if i != "none":
                sa = wacc[i]
                cell["positions"] = {sset: sa["n"][sset] for sset in POS_SETS}
                cell["write_norm"] = {sset: rnd(sa["w"][sset] / sa["n"][sset]) if sa["n"][sset] else None for sset in POS_SETS}
            if hook_plain and i == j:                                 # auxiliary basis: the weight path's diagonal cell
                cell["weight_path"] = cell_of(accw)
            cells[i][j] = cell
        wcap_module_tokens += sum(wacc[i]["module_tokens"] for i in rules)
        timing[f"column {j}"] = round(time.time() - t1, 1)
        log(f"column {j}: none {cells['none'][j]['kl_all']['all']}, diag {cells[j][j]['kl_all']['all']}, "
            f"off {[cells[i][j]['kl_all']['all'] for i in rules if i != j]}")
        prog.update(stage=f"column {j}", k=2 + jn, last_progress_at=C.now_kst())
        C.write_json(out_dir / "wdecomp_partial.json", {"cells": cells, "rules": rules, "partial": True})

    # ---- checks
    restore()
    checks["restored"] = restored()
    lo, _ = tf_logprobs([(data[rules[0]]["pids"][n], data[rules[0]]["aids"][n]) for n in batches_of(data[rules[0]], args.batch)[0]])
    checks["probe_equal_after"] = hashlib.sha256(lo[0].cpu().numpy().tobytes()).hexdigest() == probe_hash
    del lo
    nv = [((cells["none"][j].get(m) or {}).get("all")) for j in rules for m in ("kl_all", "kl_8", "kl_first")]
    checks["none_row_zero"] = all(v == 0.0 for v in nv)
    checks["none_row_max"] = max((abs(v) for v in nv if v is not None), default=None)
    checks["diag_positive"] = {k: (cells[k][k]["kl_all"]["all"] or 0) > 0 for k in rules}
    if gated:                                                         # k = 0, b = +50 vs the plain weight write
        j0, i0 = rules[0], rules[0]
        dj = data[j0]
        brows = [(dj["pids"][n], dj["aids"][n]) for n in batches_of(dj, args.batch)[0]]
        restore()
        lo, _ = tf_logprobs(brows)
        r50 = dict(recs[i0], stack=[([dict(e, k=torch.zeros_like(torch.as_tensor(e["k"])), b=torch.tensor(50.0)) for e in ed], sc)
                                    for ed, sc in recs[i0]["stack"]])
        rpl = dict(recs[i0], stack=[([{x: e[x] for x in ("layer", "u", "v")} for e in ed], sc) for ed, sc in recs[i0]["stack"]])
        vals = {}
        for name, rec in (("k0b50", r50), ("plain", rpl)):
            install(i0, rec)
            le, _ = tf_logprobs(brows)
            vals[name] = mean([float(answer_kl(lo[b], le[b], torch.tensor(a, device=dev))[0].mean())
                               for b, (_, a) in enumerate(brows)])
            del le
        restore()
        del lo
        rel = abs(vals["k0b50"] - vals["plain"]) / max(abs(vals["plain"]), 1e-30)
        checks["gate_b50_vs_plain"] = {"edit": i0, "prompts_of": j0, "kl_k0b50": rnd(vals["k0b50"], 8),
                                       "kl_plain": rnd(vals["plain"], 8), "rel_diff": rnd(rel, 6), "within_1pct": rel <= 0.01,
                                       "rule": "k = 0, b = +50: the gate is 1 everywhere, so the hooked write equals the plain "
                                               "write up to the bf16 rounding of W0 + scale u v^T"}
        checks["restored_after_b50"] = restored()
    if hook_plain:                                                    # information: the two plain install paths
        dd = []
        for k in rules:
            h, w_ = cells[k][k]["kl_all"]["all"], cells[k][k]["weight_path"]["kl_all"]["all"]
            dd.append({"rule": k, "kl_all_hook": h, "kl_all_weight": w_,
                       "rel_diff": rnd(abs(h - w_) / max(abs(w_), 1e-30), 6) if h is not None and w_ is not None else None})
        checks["plain_hook_vs_weight_diag"] = {
            "per_rule": dd, "rel_diff_mean": rnd(mean([x["rel_diff"] for x in dd])),
            "rel_diff_max": max((x["rel_diff"] for x in dd if x["rel_diff"] is not None), default=None),
            "rule": "diagonal K_all through the k = 0, b = +50 hook (primary here) and through the bf16 weight write "
                    "(auxiliary basis); recorded, not a pass / fail check"}
    for name, ok in (("restored", checks["restored"]), ("probe_equal_after", checks["probe_equal_after"]),
                     ("none_row_zero", checks["none_row_zero"])):
        if not ok:
            warnings.append(f"check {name} failed")
    if not all(checks["diag_positive"].values()):
        warnings.append(f"diagonal not positive: {checks['diag_positive']}")
    if gated and not checks["gate_b50_vs_plain"]["within_1pct"]:
        warnings.append(f"gate b50 vs plain {checks['gate_b50_vs_plain']}")

    task_of = {k: recs[k]["task"] for k in rules}
    summ = summarize({i: cells[i] for i in rules}, rules, link, task_of)
    st = prog.state
    tin, tout = int(st.get("target_tokens_in") or 0), int(st.get("target_tokens_out") or 0)
    fl = {"target_params": n_params, "target_tokens_in": tin, "target_tokens_out": tout,
          "target_forward": 2 * n_params * (tin + tout),
          "write_capture_upper_bound": int(wcap_module_tokens * 2 * d_in * d_out),
          "write_capture_module_tokens": int(wcap_module_tokens), "write_capture_modules": n_cap_modules,
          "formula": "target_forward = 2 x parameters (the whole loaded model: an upper bound) x target tokens (the original "
                     "answers' generation and every teacher-forced pass); write_capture_upper_bound = captured (module, token) "
                     "pairs x 2 d_in d_out (the base re-linear per edited module for w(x) = edited - original; down_proj dims, "
                     "an upper bound for the smaller LoRA modules)"}
    fl["total"] = fl["target_forward"] + fl["write_capture_upper_bound"]
    n_lm = int((C.read_json(C.V / "ops" / "model_params.json", {}) or {}).get(C.TARGET_ID, {}).get("lm_params_total")
               or LM_PARAMS_TOTAL)
    fl["split_lm_params_basis"] = {                                   # 12-04 review: the auxiliary forwards kept apart
        "lm_params_total": n_lm,
        "main": {"tokens": tin + tout - aux_tokens, "flops": 2.0 * n_lm * (tin + tout - aux_tokens),
                 "what": "original answers' generation and every teacher-forced pass of the matrix and its checks"},
        "auxiliary": {"tokens": aux_tokens, "flops": 2.0 * n_lm * aux_tokens,
                      "what": "--plain-install hook: the diagonal cells measured again through the bf16 weight write "
                              "(0 in weight mode)"},
        "total": {"tokens": tin + tout, "flops": 2.0 * n_lm * (tin + tout)},
        "note": "target_forward / total above use the loaded model's parameter count (vision tower included, an upper "
                "bound) and include the auxiliary forwards"}
    rec = {"tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "device": torch.cuda.get_device_name(0),
           "script_sha256": C.sha256_file(Path(__file__).resolve()), "smoke": smoke,
           "args": {k: getattr(args, k) for k in vars(args)}, "arm": args.arm, "arm_cfg": GS.ARMS[args.arm],
           "install_path": ipath,
           "notes": (["--plain-install hook: summary columns_vs_retention sets this run's K (hook path) beside the stacking "
                      "retention of the GSTACK run, which installed the plain edits by the bf16 weight write: a different "
                      "basis (read the weight-path diagonal in cells[j][j].weight_path for the same-basis value)"]
                     if hook_plain else []),
           "bundle": {"name": bundle, "seed_set": args.seed_set, "rules": rules, "full_bundle": GS.bundle_keys(bundle, args.seed_set)},
           "sessions": {k: GS.rec_row(recs[k]) for k in rules}, "gstack": link,
           "items": {k: {"n": len(data[k]["items"]), "targets": data[k]["group"].count("targets"), "P": data[k]["P"],
                         "S": data[k]["S"], "max_new": data[k]["max_new"],
                         "answer_tokens": sum(len(a) for a in data[k]["aids"])} for k in rules},
           "matrix": {"rows": rows_i, "cols": rules, "cells": cells,
                      "rule": "cells[edit i][prompts of rule j]; kl_all (K_all, primary) = mean over j's items of the "
                              "item's mean KL(original || edited i) over all its answer positions; kl_8 / kl_first / "
                              "kl_token_mean / flip_rate as in XINTERF; write_norm[pos] = mean over those positions of the "
                              "sum over edited modules of ||w(x)|| where w(x) = edited module output - original module "
                              "output (arm-agnostic), at format (common prefix + suffix of j's prompts; boundary = suffix "
                              "role 0), content (other prompt positions), answer_first / answer_8 / answer_all (the answer "
                              "prediction rows, as the KL); summary.wdecomp decomposes the row's cross-interference"},
           "summary": summ, "checks": checks, "warnings": warnings, "flops": fl, "timing_s": timing,
           "max_memory_allocated_gib": R.mem_now(), "gpu_hours": round((time.time() - t_start) / 3600, 4),
           "answers_sha256": {k: hashlib.sha256(json.dumps(data[k]["aids"]).encode()).hexdigest() for k in rules}}
    C.write_json(out_dir / "result.json", rec)
    (out_dir / "wdecomp_partial.json").unlink(missing_ok=True)
    prog.update(stage="done", k=1 + 2 * len(rules), errors=len(warnings), last_progress_at=C.now_kst())
    s0 = summ["kl_all/all"]
    log(f"done: diag {s0['diag_mean']}, offdiag {s0['offdiag_mean']}, ratio {s0['offdiag_over_diag']}, max {s0['offdiag_max']}; "
        f"checks {json.dumps({k: v for k, v in checks.items() if k != 'diag_positive'}, default=str)[:600]}; warnings {warnings}")
    return 1 if warnings else 0


if __name__ == "__main__":
    sys.exit(main())
