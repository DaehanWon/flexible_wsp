"""1.1 baselines: LoRA fine-tuning inside the run_1_1_auto harness (arms lora_cd_ref, lora_ours_ref; written 12-02, branch
daehanwon/1.1-lora, on the frozen v9 code e8ef3e7). The adapter is trained on the build model (write_tool.Models.lm,
float32), its stopping point is chosen on the dev items, it is installed on the evaluation target (Models.ev, IWIBench
NativeTarget, bfloat16) with forward hooks, and the session then grades the test split with the task's own grader, exactly
as every other arm (run_session: dev_final, grade_test incl. the control next-token KL, result.json, edits.npz).

Arms (pre-registered spec, 12-02):
  lora_cd_ref    (headline) context distillation with LoRA (Snell et al. 2022, "Learning by Distilling Context",
                 arXiv:2209.15189): the 128 generic pool questions tool_only_ref trains on (Session.q_u, picked by the session
                 seed), teacher = the ORIGINAL model given question + " " + rule (greedy, opt.answer_tokens = 64 new tokens,
                 a self-stopped answer keeps its end token: Session._opt_data(rule, None), the very teacher answers
                 tool_only_ref distils). Loss: CE on the teacher answer tokens only. No controls, no KL, no negatives: the
                 pool negatives are pre-set to empty in Session._opt_cache ("opt_neg", "opt_neg_stopped"), so they are
                 neither generated nor charged.
  lora_ours_ref  (ablation) v9's data exactly: teach, use, ctrl = run_1_1_auto.v7_prepare(s, W, rule, None, v8=True,
                 v9=True) (which also sets s.teacher_cfg), then write_edit's own checks and Session._opt_data(teach, use),
                 Session._opt_controls(ctrl) in the order of the v9 branch; loss = train_rank1's CE + lam * KL(original ||
                 edited) on the pool negatives + controls, lam = tool.yaml opt.lam (1.0), control_share = v9's (0.5 for a
                 one-subject rule, else uniform). Only the parameterisation changes: LoRA instead of one rank-1 edit per
                 down_proj.
  lora_vf2_ref   (12-03, variant 1.1-loravf) v9vf2_auto's data exactly: run_1_1_auto sets s.vf_trivial as its v9vf2 branch
                 does, then prepare_v9 = v7_prepare(s, W, rule, None, v8=True, v9=True, vf="v2"), which sets s.target_fix, so
                 Session._opt_data gives the verifier-filtered teacher answers (a failing answer to a question that asks for
                 the withheld fact is replaced by the rule's exact answer). Training, loss and stopping point = lora_ours_ref.
                 The record "training_data" (detail.lora.training_data and the lora_train call's record) holds the numbers
                 and hashes to compare with the v9vf2_auto session of the same pair and seed.

LoRA (self-contained, no peft): q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj of all 34 decoder layers;
rank 8, alpha 16 (scale alpha / r = 2), dropout 0. A [r, in] ~ kaiming_uniform_(a = sqrt(5)) = U(-1/sqrt(in), 1/sqrt(in))
(PEFT's default; drawn with uniform_ from a seeded CPU generator, the same distribution), B [out, r] = 0. A forward hook on
each nn.Linear returns out + scale * (x @ A^T) @ B^T.
  Training (build model, float32): A, B float32 leaf tensors with requires_grad; every model parameter frozen.
  Grading (evaluation target, bfloat16): A, B stay float32; the hook casts x to float32, computes the delta and the sum
  out + delta in float32 and rounds the sum once to bfloat16. Why: the adapter was trained in float32, so rounding A and B
  to bfloat16 first would add a second rounding that training never saw; this is also what PEFT does by default
  (autocast_adapter_dtype=True keeps LoRA weights in float32 on a bfloat16 base, casts the input to the adapter dtype and
  casts the result back to the base output's dtype).

Optimisation: AdamW (betas 0.9/0.999, eps 1e-8, weight_decay 0), constant lr (run_1_1_auto --lora-lr, default 1e-3), 4
positives per step (lora_ours_ref: 4 negatives per step, drawn as train_rank1 draws them), 400 steps, seed
C.stable_int("lora", task_id, session seed, 0) for the A init (torch CPU generator, seed % 2^63) and the batch draws (numpy
default_rng, seed % 2^32), as train_rank1 seeds itself. The loss value is train_rank1's; two memory-only differences in
how it is computed (the gradient is the same up to float summation order): (1) the CE logits are formed only at the
labelled positions (train_rank1 forms them for every position and ignores the unlabelled ones: the same mean), (2) each
negative's KL term is back-propagated on its own (lam * KL_i / n_neg; train_rank1 keeps every negative's graph and calls
backward once). --lora-accum N (default 1) splits the 4 positives into N micro-batches, each CE scaled by the WHOLE batch's
label count, so the gradient is again the same.

Stopping point (fair to the rank-1 arms, which pick one of 8 strengths on dev): the adapter (CPU copy) is kept after steps
25, 50, 100, 150, 200, 250, 300, 400; each one is installed on the evaluation target and scored with Session.dev_eval
(dev_rewards_seen gets k = checkpoint index and the step); run_1_0_A.pick chooses (highest dev reward; ties: higher
side-effect value, then smaller k = the earlier step); the chosen adapter is put in Session.stack directly (no strength
check) with the keys run_session and edits_record expect plus "lora" and "scale" 1.0.
"""
import math
import time

import numpy as np
import torch

import wsp_core as C
import write_tool as W

ARMS = {"lora_cd_ref": "cd", "lora_ours_ref": "ours", "lora_vf2_ref": "ours"}   # lora_vf2_ref: loravf (12-03)
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
HP = {
    "rank": 8,
    "alpha": 16.0,
    "dropout": 0.0,
    "init_A": "kaiming_uniform_(a=sqrt(5)) = U(-1/sqrt(in_features), 1/sqrt(in_features))",
    "init_B": "zeros",
    "optimizer": "AdamW",
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 0.0,
    "lr": 1e-3,                       # run_1_1_auto --lora-lr overrides (the smoke tries 2e-4 and 1e-3)
    "lr_schedule": "constant",
    "batch": 4,                       # positives per step (= tool.yaml opt.batch)
    "neg_batch": 4,                   # negatives per step, lora_ours_ref only (= tool.yaml opt.neg_batch)
    "lam": 1.0,                       # lora_ours_ref only (= tool.yaml opt.lam, the v9 value)
    "max_steps": 400,
    "checkpoints": (25, 50, 100, 150, 200, 250, 300, 400),
    "answer_tokens": 64,              # = tool.yaml opt.answer_tokens (teacher answers, through _opt_data)
    "neg_answer_tokens": 32,          # = tool.yaml opt.neg_answer_tokens (negatives and controls, through _opt_data)
    "accum": 1,                       # run_1_1_auto --lora-accum overrides (micro-batches of the positives)
    "curve_every": 10,
}
DEVIATIONS = [
    "lora_ours_ref trains ONE adapter per session on v9's generated examples (pool u questions only when the generated "
    "examples are unusable: fewer than opt.examples.min, or refused by write_edit's checks, as v9 falls back); v9's pool "
    "RESCUE (a second edit on the pool questions when the generated edit's dev reward is under POOL_RESCUE 0.75) is not run",
    "the stopping point among 8 checkpoints is chosen with run_1_0_A.pick (the tool_only_ref / auto_style rule) for both "
    "arms; v9 itself chooses its strength with pick9 / pick8 (few dev targets, one-subject rules)",
    "context distillation as pre-registered: CE on the greedy teacher answer (hard targets, end token kept), not a KL to the "
    "teacher's full next-token distributions (soft targets); the paper's own loss was not re-checked here",
    "LoRA delta on the bfloat16 evaluation target computed in float32 and the sum rounded once to bfloat16 (PEFT's default "
    "autocast_adapter_dtype); the rank-1 arms instead round W + 2^k u v^T to bfloat16 weights",
    "kaiming_uniform_(a=sqrt(5)) realised as uniform_(-1/sqrt(in), 1/sqrt(in)) from a seeded CPU generator (the same "
    "distribution; torch.nn.init's generator argument is not needed)",
    "the session's tool calls: one 'lora_train' call (teacher answers, negatives and controls, training, the 8 dev "
    "evaluations; charged to the target-token budget like write_edit) and NO install call (the adapter is put on the stack "
    "directly, as the spec says, so a full budget cannot block grading)",
]

_HOOKS = {"lm": [], "ev": []}         # handles of the LoRA hooks now registered (one process shares the models)
_FIRES = {"lm": 0, "ev": 0}           # hook calls (a check that the hooked modules are really the ones that run)


# ---------------------------------------------------------------- modules and hooks

def lora_modules(layers):
    """[(name, layer index, nn.Linear)] for TARGETS of every decoder layer, in a fixed order (layer, then TARGETS)"""
    out = []
    for l, layer in enumerate(layers):
        for name in TARGETS:
            parent = layer.self_attn if name in _ATTN else layer.mlp
            mod = getattr(parent, name, None)
            if not isinstance(mod, torch.nn.Linear):
                raise RuntimeError(f"layer {l}: {name} is {type(mod).__name__}, not nn.Linear")
            out.append((name, l, mod))
    return out


def _hook(A, B, scale, tag):
    """forward hook: out + scale * (x @ A^T) @ B^T, the delta and the sum in A's dtype (float32), cast to out's dtype"""
    def fn(mod, inp, out):
        _FIRES[tag] += 1
        d = (inp[0].to(A.dtype) @ A.T) @ B.T
        return (out.to(d.dtype) + scale * d).to(out.dtype)
    return fn


def _invalidate_ev(ev):
    if ev is not None:
        ev.nt.invalidate_cache()


def remove_hooks(models=None, which=("lm", "ev")):
    """remove the LoRA hooks (all of them by default) and invalidate the evaluation target's cache"""
    for w in which:
        for h in _HOOKS[w]:
            h.remove()
        _HOOKS[w].clear()
    if models is not None and "ev" in which:
        _invalidate_ev(models.ev)


def hook_ev(ev, adapter):
    """put an adapter {"weights": {(name, l): (A, B)}, "scale": s} on the evaluation target (float32 copies on its device)"""
    if _HOOKS["ev"]:
        raise RuntimeError("LoRA hooks are already on the evaluation target")
    for name, l, mod in lora_modules(ev.layers):
        A, B = adapter["weights"][(name, l)]
        dev = mod.weight.device
        _HOOKS["ev"].append(mod.register_forward_hook(
            _hook(A.to(dev, torch.float32), B.to(dev, torch.float32), float(adapter["scale"]), "ev")))
    _invalidate_ev(ev)


def delta_norm(adapter):
    """Frobenius norm of the whole weight change, sqrt(sum over modules ||scale * B A||_F^2) (trace form, float64)"""
    tot = 0.0
    for A, B in adapter["weights"].values():
        G = B.double().T @ B.double()
        H = A.double() @ A.double().T
        tot += float((G * H).sum())
    return float(adapter["scale"]) * math.sqrt(max(tot, 0.0))


# ---------------------------------------------------------------- the session

class LoraSession(W.Session):
    """write_tool.Session with the evaluation target's weights switched by LoRA hooks: _stack_pairs is empty (the rank-1
    path never writes a weight), _ev_weights puts stack[-1]["lora"] on the evaluation target, so dev_eval, grade_test
    (generation and the control next-token KL), _original_answers and compare all run through the same switch."""

    def __init__(self, models, tool_cfg, task, seed, budget, log=print):
        remove_hooks(models)                          # nothing left over from an earlier session of this process
        super().__init__(models, tool_cfg, task, seed, budget, log=log)

    @staticmethod
    def _stack_pairs(stack):
        return []

    def _ev_weights(self, stack):
        ev = self.m.ev
        remove_hooks(self.m, ("ev",))
        ev.set_stack([])                              # the original weights (none is ever changed here) + invalidate_cache
        if stack:
            top = stack[-1]
            if "lora" not in top:
                raise RuntimeError("LoraSession: a stack entry without an adapter")
            hook_ev(ev, top["lora"])                  # (invalidate_cache again once the hooks are on)

    def edits_record(self):
        out = []
        for i, s in enumerate(self.stack):
            ad = s["lora"]
            out.append({"edit_id": s["edit_id"], "kind": "lora", "layer_set": "all", "rank": ad["rank"],
                        "alpha": ad["alpha"], "lora_scale": ad["scale"], "modules": list(TARGETS), "n_layers": ad["n_layers"],
                        "instruction_sentence": s["instruction"], "positions": s["positions"],
                        "strength_k": s["k"], "chosen_checkpoint_index": s["k"], "chosen_step": ad["step"],
                        "strength": s["scale"], "u_norm": s["u_norm"],
                        "u_norm_definition": "Frobenius norm of the whole weight change sqrt(sum ||scale B A||_F^2)",
                        "stacked_index": i, "members_matched": s["members"], "fit": s["fit"]})
        return out

    def edits_tensors(self):
        """A_{module}_L{l} [r, in], B_{module}_L{l} [out, r] (float16), the chosen step and the LoRA scale"""
        z = {}
        for i, s in enumerate(self.stack):
            ad, pre = s["lora"], ("" if i == 0 else f"s{i}_")
            for (name, l), (A, B) in ad["weights"].items():
                z[f"{pre}A_{name}_L{l}"] = A.float().numpy().astype(np.float16)
                z[f"{pre}B_{name}_L{l}"] = B.float().numpy().astype(np.float16)
            z[f"{pre}chosen_step"] = np.asarray(ad["step"], np.int32)
            z[f"{pre}lora_scale"] = np.asarray(ad["scale"], np.float32)
        return z


# ---------------------------------------------------------------- training

def train_lora(s, rows, neg, ref, hp, seed, n_base=None, control_share=None, log=print):
    """CE on rows' answers from each row's mask start (through a kept end token) + lam * KL(original || edited) at the
    kl_rows positions of the negatives (none for lora_cd_ref), on LoRA adapters of every TARGETS module of the build model.
    Returns dict(checkpoints [{step, weights (cpu float32), ...}], curve, ntok, ...)."""
    lm = s.m.lm
    keep_end = s._opt_keep_end()
    dev = lm.device
    for p in lm.model.parameters():
        p.requires_grad_(False)
    r, scale = int(hp["rank"]), float(hp["alpha"]) / int(hp["rank"])
    g = torch.Generator().manual_seed(seed % (2**63))
    mods = lora_modules(lm.layers)
    params = {}
    for name, l, mod in mods:
        fin, fout = mod.in_features, mod.out_features
        bound = 1.0 / math.sqrt(fin)                  # kaiming_uniform_(a=sqrt(5)): gain sqrt(1/3) * sqrt(3/fan_in)
        A = torch.empty(r, fin, dtype=torch.float32).uniform_(-bound, bound, generator=g).to(dev).requires_grad_(True)
        B = torch.zeros(fout, r, dtype=torch.float32, device=dev, requires_grad=True)
        params[(name, l)] = (A, B)
    remove_hooks(s.m, ("lm",))
    for name, l, mod in mods:
        A, B = params[(name, l)]
        _HOOKS["lm"].append(mod.register_forward_hook(_hook(A, B, scale, "lm")))
    flat = [t for ab in params.values() for t in ab]
    opt = torch.optim.AdamW(flat, lr=float(hp["lr"]), betas=tuple(hp["betas"]), eps=float(hp["eps"]),
                            weight_decay=float(hp["weight_decay"]))
    rng = np.random.default_rng(seed % (2**32))
    pad = next(iter(lm.end_ids))
    lam, accum = float(hp["lam"]), max(1, int(hp["accum"]))
    ck_steps = sorted(set(int(c) for c in hp["checkpoints"]))
    ce_hist = []                                                     # review 3: the convergence rule reads the 25-step mean
    steps = int(hp["max_steps"])
    curve, ckpts, ntok, ntok_counted = [], [], 0, 0
    t0 = time.time()
    fires0 = _FIRES["lm"]
    try:
        for step in range(1, steps + 1):
            bp = [rows[i] for i in rng.choice(len(rows), min(int(hp["batch"]), len(rows)), replace=False)]
            bn = []
            if neg:
                nb0, share = n_base, control_share
                if share and nb0 is not None and 0 < nb0 < len(neg):      # v9 L, as train_rank1
                    kb = min(int(hp["neg_batch"]), len(neg))
                    kc = min(len(neg) - nb0, max(1, int(round(kb * share))))
                    bn = (rng.choice(nb0, kb - kc, replace=False).tolist() if kb > kc else []) + \
                         (nb0 + rng.choice(len(neg) - nb0, kc, replace=False)).tolist()
                else:
                    bn = rng.choice(len(neg), min(int(hp["neg_batch"]), len(neg)), replace=False).tolist()
            opt.zero_grad(set_to_none=True)
            with torch.enable_grad():
                n_lab = sum(len(a) - j for _, a, j in bp)
                ce_val = 0.0
                for c in range(accum):
                    mb = bp[c::accum]
                    if not mb:
                        continue
                    Tm = max(len(p) + len(a) for p, a, _ in mb)
                    x = torch.full((len(mb), Tm), pad, device=dev)
                    lab = torch.full((len(mb), Tm), -100, device=dev)
                    for b, (p, a, j) in enumerate(mb):
                        x[b, :len(p) + len(a)] = torch.tensor(p + a, device=dev)
                        lab[b, len(p) + j:len(p) + len(a)] = torch.tensor(a[j:], device=dev)
                    hs = lm.body(input_ids=x, use_cache=False).last_hidden_state
                    tgt = lab[:, 1:]
                    sel = tgt != -100
                    lg = lm.head(hs[:, :-1][sel]).float()
                    ce_sum = torch.nn.functional.cross_entropy(lg, tgt[sel], reduction="sum")
                    (ce_sum / n_lab).backward()
                    ce_val += float(ce_sum) / n_lab
                    del hs, lg, ce_sum
                kl_val = 0.0
                for i in bn:
                    xn = torch.tensor([neg[i]], device=dev)
                    sl = W.kl_rows(len(neg[i]), keep_end)                    # the same rows as ref[i] (_opt_data)
                    lpe = torch.log_softmax(lm.head(lm.body(input_ids=xn, use_cache=False).last_hidden_state[0, sl]).float(), -1)
                    lpo = ref[i].to(dev).float()
                    if lpo.shape != lpe.shape:
                        raise RuntimeError(f"negative {i}: reference rows {tuple(lpo.shape)} != edited rows {tuple(lpe.shape)}")
                    kl_i = (lpo.exp() * (lpo - lpe)).sum(-1).mean()
                    (lam * kl_i / len(bn)).backward()
                    kl_val += float(kl_i) / len(bn)
                    del lpe, lpo, kl_i
                opt.step()
            ntok += 2 * (sum(len(p) + len(a) for p, a, _ in bp) + sum(len(neg[i]) for i in bn))
            if step == 1 and _FIRES["lm"] == fires0:
                raise RuntimeError("the LoRA hooks on the build model did not fire")
            loss = ce_val + lam * kl_val
            ce_hist.append(ce_val)
            ce25 = sum(ce_hist[-25:]) / len(ce_hist[-25:])
            if step % int(hp["curve_every"]) == 0 or step == 1 or step in ck_steps or step == steps:
                curve.append({"step": step, "loss": round(loss, 4), "ce": round(ce_val, 4), "ce_mean25": round(ce25, 4),
                              "kl": round(kl_val, 5)})
            if step % 10 == 0 or step in ck_steps:                   # tokens to the session and the job's progress file
                s.m._count(ntok - ntok_counted, 0)
                ntok_counted = ntok
            if step in ck_steps:
                ckpts.append({"step": step, "train_s": round(time.time() - t0, 2), "train_tokens": ntok,
                              "loss": round(loss, 4), "ce": round(ce_val, 4), "ce_mean25": round(ce25, 4),
                              "kl": round(kl_val, 5), "weights": {k: (A.detach().to("cpu", copy=True), B.detach().to("cpu", copy=True))
                                          for k, (A, B) in params.items()}})
                log(f"lora step {step}: ce {ce_val:.4f} kl {kl_val:.5f} ({time.time() - t0:.0f} s)")
    finally:
        remove_hooks(s.m, ("lm",))
        if ntok > ntok_counted:
            s.m._count(ntok - ntok_counted, 0)
        opt.state.clear()
        del opt, flat, params
        torch.cuda.empty_cache()
    mem = round(torch.cuda.max_memory_reserved() / 2**30, 3) if torch.cuda.is_available() else None
    alloc = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
    return {"checkpoints": ckpts, "curve": curve, "ntok": ntok, "train_s": round(time.time() - t0, 2),
            "scale": scale, "rank": r, "n_modules": len(mods), "n_layers": lm.L,
            "n_params": int(sum(r * (m.in_features + m.out_features) for _, _, m in mods)),
            "max_memory_reserved_gib": mem, "max_memory_allocated_gib": alloc}


# ---------------------------------------------------------------- one session

def _data(s, mode, instruction, use, ctrl, position, log):
    """-> (rows, neg, ref, n_base, controls used, examples used, source, errors, timing). The v9 branch's data path
    (write_edit's checks, then _opt_data, then _opt_controls); lora_cd_ref: the pool questions, no negatives."""
    lm, ec = s.m.lm, s.cfg["opt"]["examples"]
    pos = [W.parse_position(position)]
    tries = ([("generated", use)] if (mode == "ours" and use is not None and len(use) >= ec["min"]) else []) + [("pool", None)]
    errs, tt = {}, {}
    for name, ex in tries:
        try:
            s._check_instruction_opt(instruction)
            exs = None if ex is None else s._check_examples(ex)
            ctl = ctrl if (mode == "ours" and W.controls_given(ctrl)) else None
            if ctl is not None:
                ctl = s._check_controls(ctl, exs)
            t = time.time()
            posq, (neg, ref) = s._opt_data(instruction, exs)
            tt["teacher_and_negatives_s"] = round(time.time() - t, 2)
            n_base = len(neg)
            ctl_rec = None
            if ctl is not None:
                t = time.time()
                neg_c, ref_c, st_c, ans_c = s._opt_controls(ctl)
                tt["controls_s"] = round(time.time() - t, 2)
                neg, ref = neg + neg_c, ref + ref_c
                ctl_rec = {"n": len(ctl), "sha256": W.controls_sha256(ctl), "negatives_base": n_base,
                           "negatives_control": len(neg) - n_base, "end_tokens": W.end_share(lm, list(zip(ans_c, st_c)))}
            rows, used = [], []
            for qi, (p, a) in enumerate(posq):
                j = W.opt_mask_start(lm, a, pos)
                if j is not None:
                    rows.append((p, a, j))
                    used.append(qi)
            if len(rows) < s.cfg["build"]["min_members"]:
                raise W.ToolError(f"the position matched {len(rows)} teacher answers (at least "
                                  f"{s.cfg['build']['min_members']} are needed)")
            end_rec = s._opt_end_record(instruction, exs, used)
            return {"rows": rows, "neg": neg, "ref": ref, "n_base": n_base, "controls": ctl, "controls_record": ctl_rec,
                    "examples": exs, "source": name, "errors": errs, "timing": tt, "end_tokens": end_rec,
                    "n_positives_total": len(posq),
                    "teacher_answers_head": [lm.decode(a)[:120] for _, a in posq[:4]]}
        except (W.ToolError, W.TestItemRefused) as e:     # recorded; the pool questions still run (v9's fallback)
            errs[name] = f"{type(e).__name__}: {e}"[:400]
            log(f"lora data ({name}) refused: {errs[name]}")
    raise RuntimeError(f"no LoRA training data: {errs}")


def _sha(obj):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def training_data_record(use, d):
    """loravf (12-03): numbers and sha256 hashes of what the adapter trains on, to compare with the rank-1 session of the
    same pair and seed (v9vf2_auto for lora_vf2_ref, v9_auto for lora_ours_ref; their result.json):
      examples_given_n / _sha256: the example questions handed to the data path (v7_prepare's `use`), sha256 of the UTF-8
        JSON list (ensure_ascii=False, separators (",", ":")) = the same hash of the rank-1 record's detail.examples (and of
        its generated write_edit call's args.examples)
      controls_n / _sha256: write_tool.controls_sha256 of the checked controls = the rank-1 record's tool_calls[] write_edit
        (generated) record.controls.n / .sha256
      positives_trained_n, negatives_pool_n = the rank-1 record's detail.write_summaries.generated.matched [u, v]
      positives_tokens_sha256: the trained rows [prompt ids, teacher answer ids (after the normalizer and the verifier
        replacement), CE mask start]; no rank-1 counterpart is recorded (two LoRA sessions of one pair and seed agree)
    Never raises: a failure is recorded as "error"."""
    out = {"positives_source": d["source"]}
    try:
        ex = [str(q) for q in (use or [])]
        ctl = [str(q) for q in (d["controls"] or [])]
        out.update({"examples_given_n": len(ex), "examples_given_sha256": _sha(ex),
                    "examples_used_n": len(d["examples"] or []),
                    "controls_n": len(ctl), "controls_sha256": W.controls_sha256(ctl) if ctl else None,
                    "positives_trained_n": len(d["rows"]), "positives_total_n": d["n_positives_total"],
                    "negatives_pool_n": d["n_base"], "negatives_total_n": len(d["neg"]),
                    "positives_tokens_sha256": _sha([[[int(t) for t in p], [int(t) for t in a], int(j)]
                                                     for p, a, j in d["rows"]])})
    except Exception as e:                                   # recorded; training goes on
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def run_arm(s, arm, rule, detail, log, RA, position, ctrl_share=None, prepare_v9=None, lr=None, accum=None):
    """train, choose the stopping point on dev, install (no strength check); the caller grades the test split"""
    mode = ARMS[arm]
    if s.stack:
        raise RuntimeError("LoRA arms start from the original weights (empty stack)")
    hp = dict(HP)
    if lr is not None:
        hp["lr"] = float(lr)
    if accum is not None:
        hp["accum"] = max(1, int(accum))
    oc = s.cfg["opt"]
    same_as_tool = {k: {"lora": hp[k], "tool.yaml": oc.get(k)} for k in ("batch", "neg_batch", "lam", "answer_tokens",
                                                                         "neg_answer_tokens")}
    notes = [f"{k}: LoRA {v['lora']} != tool.yaml {v['tool.yaml']}" for k, v in same_as_tool.items() if v["lora"] != v["tool.yaml"]]
    t0 = time.time()
    detail["deviations"] = list(DEVIATIONS)
    # review addendum: the original model's next-token distribution on one probe prompt BEFORE any LoRA exists, so that the
    # check after installation can show that removing the hooks gives the original model back exactly (difference 0)
    s._ev_weights([])
    probe = [it["prompt"] for g in s.task.control_groups for it in s.dev.get(g, [])][:1] or \
            [s.dev[s.task.target_group][0]["prompt"]]
    lp_pre = s.m.ev.next_token_logprobs(probe)
    tp = {}
    if mode == "ours":
        teach, use, ctrl, i7 = prepare_v9()
        subj8 = (i7.get("subject_filter") or {}).get("subject")
        if subj8:                                         # v9 L: half of every negative batch from the controls
            s.control_share = ctrl_share
            detail["control_share"] = ctrl_share
        detail.update(i7)
        instruction = teach
    else:
        s._opt_cache["opt_neg"] = ([], [])                # no negatives: _opt_data neither generates nor charges them
        s._opt_cache["opt_neg_stopped"] = []
        instruction, use, ctrl = rule, None, None
    tp["prepare_s"] = round(time.time() - t0, 2)
    eid = f"e{s.next_edit}"
    s.next_edit += 1
    seed = C.stable_int("lora", s.task.task_id, s.seed, 0)
    holder = {}
    args = {"arm": arm, "instruction": instruction, "positions": [position], "rank": hp["rank"], "alpha": hp["alpha"],
            "modules": list(TARGETS), "lr": hp["lr"], "max_steps": hp["max_steps"], "checkpoints": list(hp["checkpoints"]),
            "accum": hp["accum"]}
    if mode == "ours":
        args["examples"] = list(use or [])
        args["controls"] = list(ctrl or [])

    def fn():
        tc = time.time()
        d = _data(s, mode, instruction, use, ctrl, position, log)
        t_data = time.time() - tc
        td = training_data_record(use, d) if mode == "ours" else None      # loravf: the training data's identity
        if td is not None:
            log(f"lora training data: {td}")
        share = getattr(s, "control_share", None) if d["controls"] is not None else None
        hp_used = dict(hp, lam=(hp["lam"] if d["neg"] else 0.0))
        tr = train_lora(s, d["rows"], d["neg"], d["ref"], hp_used, seed, n_base=d["n_base"],
                        control_share=share, log=log)
        cands, evs = [], []
        fires0 = _FIRES["ev"]
        for ci, ck in enumerate(tr["checkpoints"]):
            ad = {"weights": ck["weights"], "scale": tr["scale"], "rank": tr["rank"], "alpha": hp["alpha"],
                  "n_layers": tr["n_layers"], "step": ck["step"]}
            trial = [{"edit_id": eid, "edits": [], "scale": 1.0, "k": ci, "lora": ad}]
            te = time.time()
            _, r = s.dev_eval(trial)
            evs.append(round(time.time() - te, 2))
            if ci == 0 and _FIRES["ev"] == fires0:
                raise RuntimeError("the LoRA hooks on the evaluation target did not fire during the dev evaluation")
            cands.append({"k": ci, "step": ck["step"], "dev_reward": round(r["reward"], 4),
                          "side_effect_same_answer": None if r["side_effect_same_answer"] is None else round(r["side_effect_same_answer"], 4),
                          "dev_target_success": round(r["target_success"], 4) if r["target_success"] is not None else None,
                          "dev_control_kept": None if r["control_kept"] is None else round(r["control_kept"], 4)})
            s.dev_rewards_seen.append({"edit_id": eid, "k": ci, "step": ck["step"], "dev_reward": r["reward"],
                                       "stack_depth": 1})
        best = RA.pick(cands)
        holder.update(d=d, tr=tr, cands=cands, best=best, evs=evs, t_data=t_data, share=share, hp_used=hp_used, td=td)
        summ = {"edit_id": eid, "best_k": best["k"], "best_step": best["step"], "best_dev_reward": best["dev_reward"],
                "dev_rewards": [c["dev_reward"] for c in cands], "side_effect": [c["side_effect_same_answer"] for c in cands],
                "steps": [c["step"] for c in cands], "positives": d["source"], "n_positives": len(d["rows"]),
                "n_negatives": len(d["neg"]), "train_tokens": tr["ntok"], "train_s": tr["train_s"],
                "max_memory_reserved_gib": tr["max_memory_reserved_gib"]}
        rec = {"lam": hp_used["lam"], "control_share": share, "end_tokens": d["end_tokens"], "data_errors": d["errors"],
               "teacher_answers_head": d["teacher_answers_head"]}
        if d["controls_record"] is not None:
            rec["controls"] = d["controls_record"]
        if mode == "ours" and d["examples"] and s.teacher_cfg:
            rec["teacher_cfg"] = {k: (v if k != "shots" else f"{len(v)} characters") for k, v in s.teacher_cfg.items()}
        if td is not None:                                    # loravf: as the rank-1 write_edit call's record
            rec["training_data"] = td
            if d["examples"] and getattr(s, "target_fix", None):
                rec["target_fix"] = s.target_fix_record       # v9vf: which training answers were replaced
        return {"summary": summ, "record": rec}

    s._call("lora_train", args, fn)
    d, tr, cands, best = holder["d"], holder["tr"], holder["cands"], holder["best"]
    ck = tr["checkpoints"][best["k"]]
    ad = {"weights": ck["weights"], "scale": tr["scale"], "rank": tr["rank"], "alpha": hp["alpha"],
          "n_layers": tr["n_layers"], "step": ck["step"]}
    for c, k_ in zip(cands, tr["checkpoints"]):              # keep only the chosen adapter in memory
        if k_ is not ck:
            k_.pop("weights", None)
    un = delta_norm(ad)
    fit = {"computation": "lora", "positives": "examples" if d["examples"] else "pool u questions",
           "n_examples": len(d["examples"]) if d["examples"] else 0, "lam": holder["hp_used"]["lam"],
           "control_share": holder["share"], "lr": hp["lr"], "chosen_step": ck["step"], "loss_curve": tr["curve"],
           "end_tokens": d["end_tokens"]}
    s.stack.append({"edit_id": eid, "edits": [], "scale": 1.0, "k": best["k"], "instruction": instruction,
                    "positions": [position], "u_norm": un, "fit": fit, "members": [len(d["rows"]), d["n_base"]],
                    "lora": ad})
    s._ev_weights(s.stack)
    t_inst = time.time()
    _, r_inst = s.dev_eval(s.stack)                          # cached: the chosen checkpoint's dev evaluation
    # the control next-token KL path (EvalTarget.next_token_logprobs -> nt.model) through the hooks: one dev prompt
    chk = {}
    try:
        f0 = _FIRES["ev"]
        lp1 = s.m.ev.next_token_logprobs(probe)
        chk["hook_calls_next_token"] = _FIRES["ev"] - f0
        s._ev_weights([])
        lp0 = s.m.ev.next_token_logprobs(probe)
        s._ev_weights(s.stack)
        chk["next_token_logprob_max_abs_change"] = float((lp1 - lp0).abs().max())
        chk["restore_max_abs_diff_vs_before_training"] = float((lp0 - lp_pre).abs().max())   # must be 0
    except Exception as e:                                   # recorded; grading still runs on the installed adapter
        chk["error"] = f"{type(e).__name__}: {e}"[:300]
        s._ev_weights(s.stack)
    if chk.get("hook_calls_next_token") == 0:
        raise RuntimeError("the LoRA hooks did not fire in EvalTarget.next_token_logprobs (control KL path)")
    t_end = time.time()
    i_best = best["k"]
    evs = holder["evs"]
    train_s, chosen_s = tr["train_s"], ck["train_s"]
    detail.update({
        "chosen": d["source"],
        "lora": {"arm_mode": mode, "hp": dict(hp, checkpoints=list(hp["checkpoints"]), betas=list(hp["betas"])),
                 "hp_vs_tool_yaml": same_as_tool, "notes": notes, "seed": str(seed), "rank": tr["rank"],
                 "scale": tr["scale"], "modules": list(TARGETS), "n_layers": tr["n_layers"], "n_params": tr["n_params"],
                 "positives": d["source"], "n_positives_trained": len(d["rows"]), "n_positives_total": d["n_positives_total"],
                 "n_negatives": len(d["neg"]), "n_negatives_pool": d["n_base"],
                 "n_controls": len(d["controls"]) if d["controls"] else 0, "control_share": holder["share"],
                 "data_errors": d["errors"], "training_data": holder.get("td"), "checkpoints": [dict(c, train_s=k_["train_s"], train_tokens=k_["train_tokens"],
                                                                  ce=k_["ce"], kl=k_["kl"], dev_eval_s=e_)
                                                             for c, k_, e_ in zip(cands, tr["checkpoints"], evs)],
                 "chosen": {"k": i_best, "step": ck["step"], "dev_reward": best["dev_reward"], "delta_norm": un},
                 "pick_rule": "run_1_0_A.pick: highest dev reward; ties: higher side-effect value, then smaller k (earlier step)",
                 "loss_curve": tr["curve"], "max_memory_reserved_gib": tr["max_memory_reserved_gib"],
                 "max_memory_allocated_gib": tr["max_memory_allocated_gib"],
                 "max_memory_reserved_gib_after_dev": round(torch.cuda.max_memory_reserved() / 2**30, 3)
                 if torch.cuda.is_available() else None,
                 "hook_check": dict(chk, ev_hook_calls_total=_FIRES["ev"]),
                 "eval_precision": "delta and sum in float32 on the bf16 evaluation target, rounded once to bf16"},
        "installed": {"edit_id": eid, "k": i_best, "step": ck["step"], "scale": 1.0, "dev_after_install": r_inst.get("reward")},
        "cost_parts": {
            "prepare_s": tp["prepare_s"],
            "prepare_what": ("v7_prepare (teacher instruction and teacher choice, question generation, contrast filters)"
                             if mode == "ours" else "none"),
            "teacher_generation_s": d["timing"].get("teacher_and_negatives_s"),
            "teacher_generation_what": ("teacher answers of the positives + the pool negatives' original answers and "
                                        "log-probabilities" if mode == "ours" else "teacher answers of the 128 pool questions"),
            "controls_s": d["timing"].get("controls_s", 0.0),
            "data_s": round(holder["t_data"], 2),
            "training_s_total": train_s, "training_s_to_chosen_step": chosen_s,
            "train_tokens_total": tr["ntok"], "train_tokens_to_chosen_step": ck["train_tokens"],
            "dev_evals_s": evs, "dev_evals_s_total": round(sum(evs), 2),
            "install_and_checks_s": round(t_end - t_inst, 2),
            "gpu_hours_arm": round((t_end - t0) / 3600, 6),
            "gpu_hours_training_total": round(train_s / 3600, 6),
            "gpu_hours_training_to_chosen_step": round(chosen_s / 3600, 6),
            "gpu_hours_dev_evals": round(sum(evs) / 3600, 6),
            "note": "cost.gpu_hours_target (run_session) is the whole session's wall clock: it also holds the original "
                    "model's dev answers (Session init) and the test grading; training_s_to_chosen_step is the training "
                    "a run that stopped at the chosen step would have needed (the dev evaluations of the later "
                    "checkpoints are then also saved)"},
    })
    log(f"lora {mode}: {d['source']} positives {len(d['rows'])}, negatives {len(d['neg'])}, chosen step {ck['step']} "
        f"(dev {best['dev_reward']}), train {train_s:.0f} s, mem {tr['max_memory_reserved_gib']} GiB")
