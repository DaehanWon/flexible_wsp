"""1.1 baselines: training-free rank-1 edits from steering statistics, inside the run_1_1_auto harness (arms
steer_edit_ref, steer_diffmean_ref; written 12-02, branch daehanwon/1.1-steer, on the frozen v9 code e8ef3e7).
Pre-registration: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, last section ("학습 없는 rank-1 편집 기준선").

Why: Steer2Edit (Sun et al. 2026, arXiv 2602.09870; cited from the pre-registration, its equations were not re-read here:
the formulas below are the pre-registered spec) turns a steering vector into closed-form rank-1 MLP edits with no
training. It is the published method closest to ours (one trained rank-1 update per down_proj) and cheaper. Both arms
use v9's data, install through the session's normal path (Session.pending + Session.install at k = 0) and are graded
by run_session exactly as every other arm (dev_final, grade_test incl. the control next-token KL, result.json,
edits.npz, the cost record).

Data (v9 exactly): teach, use, ctrl, info = run_1_1_auto.v7_prepare(s, W, rule, None, v8=True, v9=True); then, in the
order of v9's write_edit, Session._check_instruction_opt(teach), Session._check_examples(use) (generated examples; the
pool u questions when there are fewer than opt.examples.min or the check refuses them, as v9 falls back, with the same
teacher instruction teach), Session._check_controls(ctrl, examples), Session._opt_data(teach, examples) -> rows
(plain prompt ids p = lm.prompt_ids(q), teacher answer a; a self-stopped answer keeps its end token) and
Session._opt_controls(ctrl) -> the control sequences with the ORIGINAL model's log-probabilities at the kl_rows
positions (the very KL reference train_rank1 uses). A row is used when write_tool.opt_mask_start finds the position
(POSITION "답의 1번째 토큰": j = 0 for every answer with a content token), as the trained arm's CE mask.
Split: the first 3/4 of the rows give the statistics, the last 1/4 (at least 8; at most half) the dev-free ranking.

Statistics (original weights, no grad, one sequence's hidden states at a time, per-layer float32 sums on the GPU): for
every statistics row, the SAME teacher answer a forced after two prompts: with the rule (lm.prompt_ids(q, teach) + a,
the teacher's own "question + ' ' + instruction" prompt) and without it (p + a). Positions: the tokens predicting the
answer from the mask start, seq[-(len(a) - j + 1):-1] (aligned from the end, so the two passes see the same answer
tokens). Per layer l:
  mu_l       mean down_proj input (key) over the no-rule positions                                  [d_mlp]
  y+_l, y-_l mean post_feedforward_layernorm output (with / without the rule)                       [d_model]
  m_l        mean down_proj output (no rule), and mnorm_l = the mean of its per-position norms      [d_model], scalar
  r_l        mean block-output residual difference (with - without) = mean h+ - mean h-             [d_model]

steer_edit_ref (Steer2Edit-like, MLP columns only): v_l = y+_l - y-_l; G = 1 + post_norm.weight with LM.to_pre_norm's
0.05 floor; per neuron j (w_j = column j of the ORIGINAL down_proj weight, d_model): g_j = sign(mu_j) cos(v_l, G * w_j);
c_j = sign(mu_j) max(|g_j| - rho alpha, 0) / (rho (1 - alpha)); one rank-1 edit per layer u = normalise(v_hat_l / G),
v = c (layers whose c is all zero are skipped). Grid (rho, alpha) in {0.1, 0.3, 0.5, 0.7, 0.9}^2 = 25 candidates, each a
list of per-layer edits at scale 1. Installed as W <- W + u c^T (wsp_core.LM.add_rank1), so the down_proj output moves
along u by c . k: every surviving neuron adds along the same output direction (the rank-1 restriction).

steer_diffmean_ref (difference-of-means steering written into one down_proj): for l in {4, 8, 12, 16, 20, 24}:
dm = LM.to_pre_norm(l, r_l, y-_l, mnorm_l, 1.0) - m_l (the harness's map of a residual change through Gemma's
post-feedforward norm, used as baseline_memit.build_edit uses it), u = 2^k dm, v = mu_l / |mu_l|^2 (so v . mu_l = 1: at
the mean key the down_proj output moves by 2^k dm); k over tool.yaml strength_ks: 6 x 8 = 48 candidates.

Ranking without dev (both arms): each candidate is put on the build model (LM.set_stack([(edits, 1.0)]), the harness's
bf16 rounding) and scored by score = mean teacher-answer NLL on the held-out rows (per row: mean NLL of a[j:] after the
plain prompt; then the mean over rows) + opt.lam x mean KL(original || edited) over the KL rows (the controls; the pool
negatives only when v9 has no controls), computed as train_rank1 computes its KL (W.kl_rows positions, the bf16
reference of _opt_controls / _opt_data). A candidate whose greedy answer (32 new tokens) on either of the first 2
held-out questions degenerates into one repeated token (>= 8 content tokens, one token id >= 80% of them) is discarded.
The stack is restored afterwards. The 8 best by score (fewer when fewer remain) go to Session.dev_eval, each as its own
edit id at scale 1.0, k = 0 (the trained arm also sees 8 dev evaluations), and are appended to dev_rewards_seen;
run_1_0_A.pick chooses (highest dev reward; ties: higher side-effect value, then the better pre-rank); the chosen one is
registered in Session.pending with the keys the MEMIT arm uses and installed with Session.install(eid, 0) (its dev
evaluation is then a cache hit).
"""
import time
from collections import Counter

import torch

import write_tool as W

ARMS = {"steer_edit_ref": "steer_edit", "steer_diffmean_ref": "diffmean"}
CALL_NAME = {"steer_edit": "steer_edit", "diffmean": "diffmean_edit"}     # the one tool call (charged like write_edit)
HP = {
    "grid_rho": [0.1, 0.3, 0.5, 0.7, 0.9],
    "grid_alpha": [0.1, 0.3, 0.5, 0.7, 0.9],
    "s2e_scales": [0.25, 1.0, 4.0],   # review 23:5x finding 1: a global strength per candidate (v9 picks among 2^k on dev too)
    "dm_layers": [4, 8, 12, 16, 20, 24],
    "hold_fraction": 0.25,            # the last quarter of the rows is held out for the ranking ...
    "hold_min": 8,                    # ... at least 8 of them, and at most half of the rows (split_sizes)
    "n_dev": 8,                       # candidates sent to Session.dev_eval (= the trained arm's 8 strengths)
    "deg_questions": 2,               # held-out questions whose greedy answer is checked for one repeated token
    "deg_new_tokens": 32,             # = tool.yaml opt.neg_answer_tokens
    "deg_min_tokens": 8,
    "deg_share": 0.8,
    "g_floor": 0.05,                  # LM.to_pre_norm's floor on |1 + post_norm.weight|
}
DEVIATIONS = [
    "steer_edit candidates carry a global scale in {0.25, 1, 4} (75 candidates; review 23:5x: v9 chooses its strength among 2^k on dev, the paper re-tunes its grid per model); DiffMean's dm subtracts the same post-norm map at r = 0 so no rule-independent term remains",
    "no attention-head edits: only MLP down_proj columns are edited (the harness installs rank-1 down_proj updates only; "
    "Steer2Edit also edits attention heads)",
    "post-norm correction G: Gemma adds the MLP through post_feedforward_layernorm, y = (1 + w) * m / rms(m), so a "
    "neuron's direction in the residual stream is G * w_j (G = 1 + w, with LM.to_pre_norm's 0.05 floor); alignment is "
    "cos(v, G * w_j) and the edit's output direction is u = normalise(v_hat / G), so that after the norm it points along v",
    "dev-free pre-ranking: every candidate is scored by held-out teacher-answer NLL + opt.lam x control KL (no dev items); "
    "only the 8 best are evaluated on dev, the number of dev evaluations the trained arm makes (8 strengths)",
    "positive / negative sets: the same teacher answer forced with vs without the rule (the v9 teacher instruction) in the "
    "prompt, at the answer positions; not separately written contrastive prompts",
    "Steer2Edit's per-neuron coefficients realised as ONE rank-1 edit per layer: Delta W = u c^T, every surviving neuron "
    "adds along the same output direction u; c_j = sign(mu_j) max(|g_j| - rho alpha, 0) / (rho (1 - alpha)) with "
    "g_j = sign(mu_j) cos(v, G * w_j) (the pre-registered spec, not re-derived from the paper)",
    "KL rows of the ranking = the v9 controls (Session._opt_controls); the pool negatives are then not generated "
    "(Session._opt_cache['opt_neg'] pre-set empty, as the LoRA cd arm does), and are the KL rows only when v9 has no "
    "controls; v9's training draws its KL negatives from both",
    "held-out split: the last max(8, n // 4) rows, but at most n // 2 (a small row set keeps half for the statistics)",
    "weights in the harness are bfloat16 values: every candidate is applied with LM.set_stack's rounding; the realised / "
    "intended down_proj output change at the mean key is recorded per candidate (bf16_realized_over_intended)",
]
DEV_ARM = {
    "steer_edit": [],
    "diffmean": ["diffmean: the residual difference r_l is mapped to a down_proj output change through Gemma's post-"
                 "feedforward norm with LM.to_pre_norm (strength 1, mean post-norm output and mean down_proj output norm "
                 "of the no-rule positions), as baseline_memit deviation a; v = mu / |mu|^2 (one layer per candidate, "
                 "strength 2^k folded into u)"],
}


# ---------------------------------------------------------------- pure helpers (no model)

def split_sizes(n, frac=0.25, hold_min=8):
    """(n statistics rows, n held-out rows): the last max(hold_min, n * frac) rows are held out, at most n // 2"""
    hold = max(int(hold_min), int(n * frac))
    if hold > n // 2:
        hold = n // 2
    return n - hold, hold


def elastic_coef(g_abs, sgn, rho, alpha):
    """c_j = sign(mu_j) max(|g_j| - rho alpha, 0) / (rho (1 - alpha)) (elementwise; torch tensors)"""
    return sgn * torch.clamp(g_abs - rho * alpha, min=0.0) / (rho * (1.0 - alpha))


def degenerate(tokens, end_ids, min_tokens=8, share=0.8):
    """one repeated token: at least min_tokens content tokens (end tokens removed) and one token id >= share of them"""
    c = [t for t in tokens if t not in end_ids]
    if len(c) < min_tokens:
        return False
    return max(Counter(c).values()) >= share * len(c)


def _h(out):
    return out[0] if isinstance(out, tuple) else out


def post_gain(lm, l, floor=0.05):
    """G = 1 + post_feedforward_layernorm.weight with LM.to_pre_norm's floor (|G| < floor -> floor with G's sign, + for 0)"""
    g = 1.0 + lm.post_norm[l].weight.detach().float()
    return torch.where(g.abs() < floor, floor * torch.where(g < 0, -torch.ones_like(g), torch.ones_like(g)), g)


# ---------------------------------------------------------------- data (v9's path)

def _data(s, teach, use, ctrl, position, log):
    """-> dict(rows [{q, p, a, j}], kl_neg, kl_ref, kl_source, source, examples, controls, errors, timing, ...).
    v9's data path: write_edit's checks, then _opt_data, then _opt_controls; the pool u questions when the generated
    examples are unusable (fewer than opt.examples.min, or refused by the checks)."""
    lm, ec = s.m.lm, s.cfg["opt"]["examples"]
    pos = [W.parse_position(position)]
    tries = ([("generated", use)] if (use is not None and len(use) >= ec["min"]) else []) + [("pool", None)]
    errs, tt = {}, {}
    for name, ex in tries:
        try:
            s._check_instruction_opt(teach)
            exs = None if ex is None else s._check_examples(ex)
            ctl = s._check_controls(ctrl, exs) if W.controls_given(ctrl) else None
            if ctl is not None and "opt_neg" not in s._opt_cache:
                s._opt_cache["opt_neg"] = ([], [])          # the KL rows are the controls: no pool negatives generated
                s._opt_cache["opt_neg_stopped"] = []
            t = time.time()
            posq, (neg, ref) = s._opt_data(teach, exs)
            tt["teacher_s"] = round(time.time() - t, 2)
            if ctl is not None:
                t = time.time()
                neg_c, ref_c, st_c, ans_c = s._opt_controls(ctl)
                tt["controls_s"] = round(time.time() - t, 2)
                kl_neg, kl_ref, kl_src = list(neg_c), list(ref_c), "controls"
                ctl_rec = {"n": len(ctl), "sha256": W.controls_sha256(ctl), "end_tokens": W.end_share(lm, list(zip(ans_c, st_c)))}
            else:
                kl_neg, kl_ref, kl_src, ctl_rec = list(neg), list(ref), "pool negatives (no controls)", None
            if not kl_neg:
                raise W.ToolError("no KL rows (neither controls nor pool negatives)")
            qs = list(exs) if exs else list(s.q_u)
            if len(qs) != len(posq):
                raise RuntimeError(f"{len(qs)} questions but {len(posq)} teacher answers")
            rows = []
            for q, (p, a) in zip(qs, posq):
                j = W.opt_mask_start(lm, a, pos)
                if j is not None:
                    rows.append({"q": q, "p": list(p), "a": list(a), "j": int(j)})
            if len(rows) < s.cfg["build"]["min_members"]:
                raise W.ToolError(f"the position matched {len(rows)} teacher answers (at least "
                                  f"{s.cfg['build']['min_members']} are needed)")
            return {"rows": rows, "kl_neg": kl_neg, "kl_ref": kl_ref, "kl_source": kl_src, "source": name,
                    "examples": exs, "controls": ctl, "controls_record": ctl_rec, "errors": errs, "timing": tt,
                    "n_teacher_answers": len(posq), "teacher_answers_head": [lm.decode(a)[:120] for _, a in posq[:4]]}
        except (W.ToolError, W.TestItemRefused) as e:     # recorded; the pool questions still run (v9's fallback)
            errs[name] = f"{type(e).__name__}: {e}"[:400]
            log(f"steer data ({name}) refused: {errs[name]}")
    raise RuntimeError(f"no steering data: {errs}")


# ---------------------------------------------------------------- statistics

def steer_stats(lm, items, count):
    """items: [(sequence with the rule, sequence without it, n answer positions)]. Per-layer means over the answer
    positions seq[-(n + 1):-1] (one forward at a time, float32 sums on the GPU). Returns dict of [L, .] tensors and n."""
    L, dm, dk, dev = lm.L, lm.d_model, lm.d_mlp, lm.device
    z = lambda *shape: torch.zeros(*shape, device=dev, dtype=torch.float32)
    acc = {"k": z(L, dk), "m": z(L, dm), "mn": z(L), "y_minus": z(L, dm), "h_minus": z(L, dm),
           "y_plus": z(L, dm), "h_plus": z(L, dm)}
    st = {"pos": None, "phase": None}
    hooks = []
    for l in range(L):
        def mh(mod, inp, out, l=l):
            if st["phase"] == "minus":
                k = inp[0][0].index_select(0, st["pos"]).float()
                m = out[0].index_select(0, st["pos"]).float()
                acc["k"][l] += k.sum(0)
                acc["m"][l] += m.sum(0)
                acc["mn"][l] += m.norm(dim=-1).sum()

        def yh(mod, inp, out, l=l):
            if st["phase"] is not None:
                acc["y_" + st["phase"]][l] += out[0].index_select(0, st["pos"]).float().sum(0)

        def hh(mod, inp, out, l=l):
            if st["phase"] is not None:
                acc["h_" + st["phase"]][l] += _h(out)[0].index_select(0, st["pos"]).float().sum(0)
        hooks += [lm.mlp_out[l].register_forward_hook(mh), lm.post_norm[l].register_forward_hook(yh),
                  lm.layers[l].register_forward_hook(hh)]
    n = 0
    try:
        with torch.no_grad():
            for sp, sm, npos in items:
                for phase, seq in (("plus", sp), ("minus", sm)):
                    T = len(seq)
                    st["phase"], st["pos"] = phase, torch.arange(T - npos - 1, T - 1, device=dev)
                    lm.body(input_ids=torch.tensor([seq], device=dev), use_cache=False)
                    count(T)
                n += npos
    finally:
        st["phase"] = None
        for h in hooks:
            h.remove()
    if n == 0:
        raise RuntimeError("no answer positions for the statistics")
    out = {"mu": acc["k"] / n, "m": acc["m"] / n, "mnorm": acc["mn"] / n, "y_plus": acc["y_plus"] / n,
           "y_minus": acc["y_minus"] / n, "r": (acc["h_plus"] - acc["h_minus"]) / n, "n_positions": n}
    return out


def stats_record(st):
    nr = lambda x: [round(float(t), 4) for t in x.norm(dim=-1)]
    return {"n_positions": st["n_positions"], "mu_norm": nr(st["mu"]), "m_mean_norm": nr(st["m"]),
            "m_norm_mean": [round(float(t), 4) for t in st["mnorm"]], "y_plus_norm": nr(st["y_plus"]),
            "y_minus_norm": nr(st["y_minus"]), "v_norm_y_plus_minus_y_minus": nr(st["y_plus"] - st["y_minus"]),
            "r_norm": nr(st["r"])}


# ---------------------------------------------------------------- candidates

def build_steer_edit(lm, st):
    """25 candidates {setting, edits, surviving_neurons}; per-layer record (|v_l|, |g| quantiles)"""
    per, rec = [], []
    for l in range(lm.L):
        v = st["y_plus"][l] - st["y_minus"][l]
        G = post_gain(lm, l, HP["g_floor"])
        Wl = lm.W0[l].to(v.device).float()                               # original weights [d_model, d_mlp]
        Wg = Wl * G[:, None]
        vn = v.norm()
        cos = (v @ Wg) / (vn * Wg.norm(dim=0)).clamp_min(1e-30)
        sg = torch.sign(st["mu"][l])
        g = sg * cos
        uu = (v / vn.clamp_min(1e-30)) / G
        uu = uu / uu.norm().clamp_min(1e-30)
        ga = g.abs()
        q = torch.quantile(ga, torch.tensor([0.5, 0.9, 0.99, 1.0], device=ga.device))
        rec.append({"layer": l, "v_norm": round(float(vn), 4), "abs_g_q50_q90_q99_max": [round(float(x), 5) for x in q],
                    "positive_g_share": round(float((g > 0).float().mean()), 4)})
        per.append((uu.cpu(), ga.cpu(), sg.cpu()))
        del Wl, Wg, cos, g
    torch.cuda.empty_cache()
    cands = []
    for rho in HP["grid_rho"]:
        for alpha in HP["grid_alpha"]:
            edits, surv = [], []
            for l, (uu, ga, sg) in enumerate(per):
                c = elastic_coef(ga, sg, rho, alpha)
                nz = int((c != 0).sum())
                surv.append(nz)
                if nz:
                    edits.append({"layer": l, "u": uu, "v": c})
            for sc in HP["s2e_scales"]:                                  # review finding 1 (and 4: 0.25 = "barely edit")
                cands.append({"setting": {"rho": rho, "alpha": alpha, "scale": sc},
                              "edits": [dict(e, u=e["u"] * sc) for e in edits], "surviving_neurons": surv})
    return cands, rec


def build_diffmean(lm, st, ks):
    """6 layers x len(ks) candidates {setting, edits}; per-layer record"""
    cands, rec = [], []
    for l in HP["dm_layers"]:
        if l >= lm.L:
            continue
        mu, r, yb, mb, mn = st["mu"][l], st["r"][l], st["y_minus"][l], st["m"][l], st["mnorm"][l]
        # review 23:5x finding 2: subtract the same map at r = 0, so that the rule-independent term from |m| mean vs |mean m|
        # (which would push every position toward the mean direction) cancels
        dm = (lm.to_pre_norm(l, r, yb, mn, 1.0).to(mb.device)
              - lm.to_pre_norm(l, r * 0.0, yb, mn, 1.0).to(mb.device))
        v = mu / mu.pow(2).sum().clamp_min(1e-30)
        rec.append({"layer": l, "r_norm": round(float(r.norm()), 4), "dm_norm": round(float(dm.norm()), 4),
                    "m_mean_norm": round(float(mb.norm()), 4), "m_norm_mean": round(float(mn), 4),
                    "mu_norm": round(float(mu.norm()), 4), "v_dot_mu": round(float(v @ mu), 6)})
        u0, v0 = dm.detach().float().cpu(), v.detach().float().cpu()
        for k in ks:
            cands.append({"setting": {"layer": l, "k": int(k), "strength": 2.0 ** k},
                          "edits": [{"layer": l, "u": (2.0 ** k) * u0, "v": v0}]})
    return cands, rec


# ---------------------------------------------------------------- dev-free ranking

def realized(lm, edits, mu):
    """bf16 check on the build model's current weights: |dW mu| / |u (v . mu)| and their cosine, over the edited layers"""
    got2 = want2 = dot = 0.0
    for e in edits:
        l = e["layer"]
        Wt = lm.mlp_out[l].weight.detach()
        k = mu[l].to(Wt.device)
        dW = Wt.float() - lm.W0[l].to(Wt.device).float()                # bf16 values: the difference is exact in fp32
        got = dW @ k
        del dW
        want = e["u"].to(Wt.device).float() * float(e["v"].to(Wt.device).float() @ k)
        got2 += float(got.pow(2).sum())
        want2 += float(want.pow(2).sum())
        dot += float(got @ want)
    if want2 <= 0:
        return {"ratio": None, "cos": None, "intended_norm": 0.0}
    return {"ratio": round((got2 ** 0.5) / (want2 ** 0.5), 4),
            "cos": round(dot / max((got2 * want2) ** 0.5, 1e-30), 4), "intended_norm": round(want2 ** 0.5, 4)}


def score_now(s, hold, kl_neg, kl_ref, count):
    """the current build-model weights: mean held-out teacher-answer NLL, mean KL(original || current) on the KL rows,
    score = nll + lam kl, and the greedy-answer degeneracy check on the first HP['deg_questions'] held-out rows"""
    lm = s.m.lm
    dev, keep_end, lam = lm.device, s._opt_keep_end(), float(s.cfg["opt"]["lam"])
    nlls, kls = [], []
    with torch.no_grad():
        for r in hold:
            p, a, j = r["p"], r["a"], r["j"]
            seq = p + a
            hs = lm.body(input_ids=torch.tensor([seq], device=dev), use_cache=False).last_hidden_state[0]
            lp = torch.log_softmax(lm.head(hs[len(p) + j - 1:len(seq) - 1]).float(), -1)
            tgt = torch.tensor(a[j:], device=dev)
            nlls.append(float(-lp[torch.arange(len(tgt), device=dev), tgt].mean()))
            count(len(seq))
            del hs, lp
        for seq, ref in zip(kl_neg, kl_ref):
            sl = W.kl_rows(len(seq), keep_end)                          # the same rows as the reference (_opt_controls)
            hs = lm.body(input_ids=torch.tensor([seq], device=dev), use_cache=False).last_hidden_state[0, sl]
            lpe = torch.log_softmax(lm.head(hs).float(), -1)
            lpo = ref.to(dev).float()
            if lpo.shape != lpe.shape:
                raise RuntimeError(f"KL reference rows {tuple(lpo.shape)} != edited rows {tuple(lpe.shape)}")
            kls.append(float((lpo.exp() * (lpo - lpe)).sum(-1).mean()))
            count(len(seq))
            del hs, lpe, lpo
    deg_rows = hold[:HP["deg_questions"]]
    outs = lm.generate([r["p"] for r in deg_rows], HP["deg_new_tokens"]) if deg_rows else []   # counts its own tokens
    deg = [degenerate(o, lm.end_ids, HP["deg_min_tokens"], HP["deg_share"]) for o in outs]
    nll = sum(nlls) / len(nlls)
    kl = sum(kls) / len(kls)
    sc = nll + lam * kl
    finite = all(x == x and abs(x) != float("inf") for x in (nll, kl))
    return {"nll": round(nll, 5), "kl": round(kl, 6), "score": round(sc, 5) if finite else None, "finite": finite,
            "degenerate": deg, "greedy_heads": [lm.decode(o)[:80] for o in outs]}


def rank(s, cands, hold, kl_neg, kl_ref, mu, count, log):
    """scores every candidate in place (restores the session's stack on the build model afterwards); returns the
    candidates eligible for dev in score order and whether the degeneracy filter had to be dropped"""
    lm = s.m.lm
    try:
        for i, c in enumerate(cands):
            if not c["edits"]:
                c.update(status="empty", score=None)
                continue
            lm.set_stack([(c["edits"], 1.0)])
            c.update(score_now(s, hold, kl_neg, kl_ref, count))
            c["bf16_realized_over_intended"] = realized(lm, c["edits"], mu)
            c["status"] = ("not finite" if not c["finite"] else "degenerate" if any(c["degenerate"]) else "ok")
            if i % 8 == 0:
                log(f"steer rank {i + 1}/{len(cands)}: {c['setting']} score {c['score']} ({c['status']})")
    finally:
        lm.set_stack(s._stack_pairs(s.stack))
    ok = sorted([c for c in cands if c["status"] == "ok"], key=lambda c: c["score"])
    if ok:
        return ok, False
    rest = [c for c in cands if c["status"] in ("degenerate", "not finite")]    # every candidate degenerate: rank them all
    rest.sort(key=lambda c: (c["score"] is None, c["score"] if c["score"] is not None else 0.0))
    return rest, True


# ---------------------------------------------------------------- one session

def run_arm(s, arm, rule, detail, log, RA, position, prepare_v9):
    """statistics, candidates, dev-free ranking, the 8 best on dev, RA.pick, install at k = 0; the caller grades"""
    mode = ARMS[arm]
    if s.stack:
        raise RuntimeError("steer arms start from the original weights (empty stack)")
    lm = s.m.lm
    if not lm.has_post_norm:
        raise RuntimeError("the steer arms are written for Gemma's post-feedforward norm")
    t0 = time.time()
    detail["deviations"] = list(DEVIATIONS) + DEV_ARM[mode]
    teach, use, ctrl, i7 = prepare_v9()
    detail.update(i7)
    t_prep = round(time.time() - t0, 2)
    holder = {}
    args = {"arm": arm, "instruction": teach, "positions": [position], "examples": list(use or []),
            "controls": list(ctrl or []), "hp": dict(HP)}
    if mode == "diffmean":
        args["strength_ks"] = list(s.cfg["strength_ks"])

    def fn():
        count = lambda tin, tout=0: s.m._count(tin, tout)
        tt = {"start": time.time()}
        d = _data(s, teach, use, ctrl, position, log)
        tt["data"] = time.time()
        rows = d["rows"]
        n_stat, n_hold = split_sizes(len(rows), HP["hold_fraction"], HP["hold_min"])
        stat_rows, hold = rows[:n_stat], rows[n_stat:]
        lm.set_stack([])                                             # the original weights (the stack is empty)
        items = [(lm.prompt_ids(r["q"], teach) + r["a"], r["p"] + r["a"], len(r["a"]) - r["j"]) for r in stat_rows]
        st = steer_stats(lm, items, count)
        srec = stats_record(st)
        tt["statistics"] = time.time()
        if mode == "steer_edit":
            cands, lrec = build_steer_edit(lm, st)
        else:
            cands, lrec = build_diffmean(lm, st, list(s.cfg["strength_ks"]))
        mu = st["mu"]
        del st
        tt["build"] = time.time()
        lm.set_stack(s._stack_pairs(s.stack))
        ref0 = score_now(s, hold, d["kl_neg"], d["kl_ref"], count)       # the original model (KL = bf16 floor)
        elig, filter_dropped = rank(s, cands, hold, d["kl_neg"], d["kl_ref"], mu, count, log)
        tt["ranking"] = time.time()
        if not elig:
            raise RuntimeError(f"no {mode} candidate to evaluate (every candidate is empty)")
        top = elig[:HP["n_dev"]]
        dcs, evs = [], []
        for i, c in enumerate(top):
            eid = f"e{s.next_edit}"
            s.next_edit += 1
            c["edit_id"] = eid
            te = time.time()
            _, r = s.dev_eval(s.stack + [{"edit_id": eid, "edits": c["edits"], "scale": 1.0, "k": 0}])
            evs.append(round(time.time() - te, 2))
            dcs.append({"k": i, "prerank": i, "edit_id": eid, "setting": c["setting"], "score": c["score"],
                        "dev_reward": round(r["reward"], 4),
                        "side_effect_same_answer": None if r["side_effect_same_answer"] is None else round(r["side_effect_same_answer"], 4),
                        "dev_target_success": round(r["target_success"], 4) if r["target_success"] is not None else None,
                        "dev_control_kept": None if r["control_kept"] is None else round(r["control_kept"], 4)})
            s.dev_rewards_seen.append({"edit_id": eid, "k": 0, "dev_reward": r["reward"], "stack_depth": len(s.stack) + 1,
                                       "prerank": i, "setting": c["setting"]})
        tt["dev"] = time.time()
        best = RA.pick(dcs)
        chosen = top[best["k"]]
        holder.update(d=d, cands=cands, lrec=lrec, srec=srec, ref0=ref0, dcs=dcs, evs=evs, best=best, chosen=chosen,
                      n_stat=n_stat, n_hold=n_hold, filter_dropped=filter_dropped, tt=tt)
        summ = {"edit_id": chosen["edit_id"], "setting": chosen["setting"], "best_dev_reward": best["dev_reward"],
                "dev_rewards": [c["dev_reward"] for c in dcs], "side_effect": [c["side_effect_same_answer"] for c in dcs],
                "settings_sent_to_dev": [c["setting"] for c in dcs], "positives": d["source"], "n_rows": len(rows),
                "n_statistics": n_stat, "n_held_out": n_hold, "kl_rows": d["kl_source"], "n_kl_rows": len(d["kl_neg"]),
                "n_candidates": len(cands), "n_eligible": len(elig)}
        rec = {"end_tokens_controls": (d["controls_record"] or {}).get("end_tokens"), "data_errors": d["errors"],
               "teacher_answers_head": d["teacher_answers_head"]}
        if d["examples"] and s.teacher_cfg:
            rec["teacher_cfg"] = {k: (v if k != "shots" else f"{len(v)} characters") for k, v in s.teacher_cfg.items()}
        return {"summary": summ, "record": rec}

    s._call(CALL_NAME[mode], args, fn)
    h = holder
    d, chosen, best, tt = h["d"], h["chosen"], h["best"], h["tt"]
    eid = chosen["edit_id"]
    edits = chosen["edits"]
    u_norm = float(torch.stack([e["u"] for e in edits]).norm())
    lam = float(s.cfg["opt"]["lam"])
    s.pending[eid] = {"edits": edits, "instruction": teach, "positions": [position], "base_stack": s._sig(s.stack),
                      "u_norm_base": u_norm, "members_u": h["n_stat"], "members_v": len(d["kl_neg"]),
                      "fit": {"computation": mode, "setting": chosen["setting"], "prerank": best["k"],
                              "score": chosen["score"], "nll": chosen["nll"], "kl": chosen["kl"], "lam": lam,
                              "positives": "examples" if d["examples"] else "pool u questions",
                              "n_examples": len(d["examples"]) if d["examples"] else 0,
                              "layers": [e["layer"] for e in edits], "kl_rows": d["kl_source"]}}
    t_inst = time.time()
    s.install(eid, 0)                                                    # scale 2^0; its dev evaluation is cached
    t_end = time.time()
    keys = list(tt)
    timing = {k: round(tt[k] - tt[keys[j - 1]], 2) for j, k in enumerate(keys) if j > 0}
    mem = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
    memr = round(torch.cuda.max_memory_reserved() / 2**30, 3) if torch.cuda.is_available() else None
    cand_rec = []
    for i, c in enumerate(h["cands"]):
        r = {"index": i, "setting": c["setting"], "status": c["status"], "n_layers": len(c["edits"]),
             "score": c.get("score"), "nll": c.get("nll"), "kl": c.get("kl"), "degenerate": c.get("degenerate"),
             "greedy_heads": c.get("greedy_heads"), "bf16_realized_over_intended": c.get("bf16_realized_over_intended"),
             "u_norm": round(float(torch.stack([e["u"] for e in c["edits"]]).norm()), 4) if c["edits"] else None,
             "v_norm": round(float(torch.stack([e["v"].norm() for e in c["edits"]]).norm()), 4) if c["edits"] else None,
             "sent_to_dev": c.get("edit_id")}
        if "surviving_neurons" in c:
            r["surviving_neurons_per_layer"] = c["surviving_neurons"]
            r["surviving_neurons_total"] = int(sum(c["surviving_neurons"]))
        cand_rec.append(r)
    detail.update({
        "chosen": d["source"],
        "steer": {"arm_mode": mode, "hp": dict(HP), "lam": lam, "teacher_instruction": teach,
                  "positives": d["source"], "n_teacher_answers": d["n_teacher_answers"], "n_rows": len(d["rows"]),
                  "n_statistics": h["n_stat"], "n_held_out": h["n_hold"],
                  "held_out_rule": "the last max(8, n // 4) rows (at most n // 2); the first rows give the statistics",
                  "kl_rows": d["kl_source"], "n_kl_rows": len(d["kl_neg"]), "controls": d["controls_record"],
                  "data_errors": d["errors"], "statistics": h["srec"], "layers": h["lrec"],
                  "original_model_score": h["ref0"], "candidates": cand_rec,
                  "degeneracy_filter_dropped": h["filter_dropped"],
                  "sent_to_dev": h["dcs"],
                  "chosen": {"edit_id": eid, "setting": chosen["setting"], "prerank": best["k"],
                             "dev_reward": best["dev_reward"], "score": chosen["score"], "nll": chosen["nll"],
                             "kl": chosen["kl"], "layers": [e["layer"] for e in edits], "u_norm": u_norm,
                             "bf16_realized_over_intended": chosen.get("bf16_realized_over_intended")},
                  "pick_rule": "run_1_0_A.pick over the candidates sent to dev: highest dev reward; ties: higher side-effect "
                               "value, then smaller k, where k = the pre-rank (every candidate is evaluated and installed "
                               "at strength k = 0, scale 1)",
                  "score_definition": "mean over held-out rows of the mean NLL of a[j:] after the plain prompt + opt.lam x "
                                      "mean over KL rows of KL(original || edited) at W.kl_rows (train_rank1's KL)",
                  "max_memory_allocated_gib": mem, "max_memory_reserved_gib": memr},
        "installed": {"edit_id": eid, "k": 0, "scale": 1.0, "dev_after_install": s.dev_eval(s.stack)[1].get("reward")},
        "cost_parts": {
            "prepare_s": t_prep,
            "prepare_what": "v7_prepare (teacher instruction and teacher choice, question generation, contrast filters), "
                            "outside the tool call as in v9",
            "data_s": timing.get("data"), "teacher_s": d["timing"].get("teacher_s"),
            "controls_s": d["timing"].get("controls_s", 0.0),
            "statistics_s": timing.get("statistics"), "build_s": timing.get("build"),
            "ranking_s": timing.get("ranking"), "dev_evaluation_s": timing.get("dev"),
            "dev_evals_s": h["evs"], "install_s": round(t_end - t_inst, 2),
            "gpu_hours_statistics": round((timing.get("statistics") or 0.0) / 3600, 6),
            "gpu_hours_ranking": round(((timing.get("build") or 0.0) + (timing.get("ranking") or 0.0)) / 3600, 6),
            "gpu_hours_dev_evaluation": round((timing.get("dev") or 0.0) / 3600, 6),
            "gpu_hours_arm": round((t_end - t0) / 3600, 6),
            "note": "cost.gpu_hours_target (run_session) is the whole session's wall clock: it also holds the original "
                    "model's dev answers (Session init) and the test grading; the tool call's target tokens (teacher "
                    "answers, controls, statistics, ranking, dev evaluations) are in tool_calls[]"},
    })
    log(f"{mode}: {d['source']} rows {len(d['rows'])} ({h['n_stat']} statistics / {h['n_hold']} held out), "
        f"chosen {chosen['setting']} (pre-rank {best['k']}, dev {best['dev_reward']}), mem {mem} GiB")
