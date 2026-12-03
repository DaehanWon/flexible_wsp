"""1.1 baseline: ICE (In-Context Editing) for one CounterFact fact inside the run_1_1_auto harness (arm ice_ref; written
12-03, branch daehanwon/1.1-ice, on the LoRA baseline commit 3c2af4b). The closest prior work to our method: both distil the
distribution the ORIGINAL model gives when the new fact is in its context. ICE fine-tunes whole down_proj weights of a few
layers; ours writes rank-1 edits. The edit is graded with the task's own grader on the test split, exactly as every other
arm (run_session: dev_final, grade_test incl. the control next-token KL, result.json, edits.npz).

Source: Qi et al., "In-Context Editing: Learning Knowledge from Self-Induced Distributions", ICLR 2025, arXiv:2406.11194
(v4, Algorithm 1, Eq. 1-6, Appendix C/D), and the official code github.com/bigai-ai/ICE (read 12-03:
hparams/ICE/llama-7b.yaml, easyeditor/models/ft/ft_main.py execute_ft, objective "target_and_completion_with_context").

What one step does (ft_main.py, print_kl True, static_target False, target_update_interval 1 = the dynamic target):
  context  c = one of the reference's context_instuct strings (random each step; the list literally has 4 entries because
           two strings lack a comma: '', 'Fact: A new knowledge: Consider this new knowledge: ', 'Remember this fact: ',
           'Remember this new fact and reason about its consequences: ') + knowledge + ' Now: ', where knowledge =
           prompt + ' ' + target_new + '. ' (the reference's default when a request has no GPT-4 context; it is the
           episode's default_sentence = '<rewrite prompt> <target_new>.' plus the trailing space).
  sample   x_c: max_new_tokens = min_new_tokens = 3 tokens sampled from the CURRENT model given [c, q, x*] (temperature 100,
           then the model's own generation_config top_k / top_p, as HF generate applies them; end tokens masked while
           fewer than 3 tokens exist = min_new_tokens).
  loss     on [q, x*, x_c] without the context (q-model) and with it (p-model, same answer tokens):
             target tokens x*:      -(log p(x*) + log q(x*))   (p is NOT detached here, as in the reference)
             completion tokens x_c:  KL(p.detach || q) over the vocabulary
           summed over the positions (loss.sum(-1)), mean over the batch (one sequence). lambda = 1 (the paper's value).
  update   Adam (lr 7e-4, weight_decay 0, default betas/eps), then every edited weight clamped to W0 +- 5e-4
           (norm_constraint). 25 steps, no early stop (print_kl True disables it). The final weights are the edit.
  weights  down_proj.weight of layers 4-8 (rewrite_module_tmp 'model.layers.{}.mlp.down_proj.weight', layers [4..8] for
           Llama-2-7b-chat, 32 layers). Gemma 3 4B has 34 layers: the same window 4-8 (as our MEMIT/AlphaEdit baselines).

Parameterisation (equivalent to fine-tuning W): a float32 delta D_l [d_model, d_mlp] per edited layer, zero at start,
added by a forward hook on down_proj (out + x @ D^T). d/dD = d/dW, Adam on D is Adam on W, and clamping D to +-eps is
clamping W to W0 +- eps; only float summation order differs. The shared build model's weights are never written.

Grading (bfloat16 evaluation target): D is rounded to float16 FIRST and that value is graded, so the saved edits.npz holds
exactly what was graded. It is saved in the LoRA key format that 1.0/tools/cf_prob_rescore.py (code ff5736c) reads:
A_down_proj_L{l} = float16(D_l) [d_model, d_mlp] (rank d_model), B_down_proj_L{l} = I [d_model, d_model], every other
q/k/v/o/gate/up/down module of every layer A = 0 [1, in], B = 0 [out, 1], lora_scale 1. The session is a
baseline_lora.LoraSession, so dev_eval, grade_test and the control KL run through the very hook the rescore tool copies
(out + scale * (x @ A^T) @ B^T in float32, the sum rounded once to bfloat16); a zero module returns its output unchanged.

Arms: ice_ref (chat: the Gemma chat template, user turn = [c +] prompt, x* = target_new at the start of the model turn; the
form the test items are graded in) and ice_plain_ref (raw: BOS + [c +] prompt, ' ' + target_new; the reference's form).
"""
import math
import random
import time

import numpy as np
import torch

import wsp_core as C
import baseline_lora as BL

ARMS = {"ice_ref": "chat", "ice_plain_ref": "raw"}
EDIT_LAYERS = (4, 5, 6, 7, 8)
CONTEXT_INSTRUCT = ['', 'Fact: ' 'A new knowledge: ' 'Consider this new knowledge: ', 'Remember this fact: ',
                    'Remember this new fact and reason about its consequences: ']   # the reference list, missing commas kept
HP = {
    "layers": list(EDIT_LAYERS),
    "module": "mlp.down_proj.weight",
    "num_steps": 25,
    "lr": 7e-4,
    "optimizer": "Adam",
    "betas": (0.9, 0.999),
    "eps_adam": 1e-8,
    "weight_decay": 0.0,
    "norm_constraint": 5e-4,          # every weight within W0 +- this after every step
    "num_return_sequences": 1,
    "max_new_tokens": 3,              # = min_new_tokens
    "temperature": 100.0,
    "lam": 1.0,
    "static_target": False,
    "target_update_interval": 1,
    "context_suffix": " Now: ",
}
SOURCES = {
    "layers 4-8, down_proj, 25 steps, lr 7e-4, wd 0, norm_constraint 5e-4, temperature 100, 3 sampled tokens, 1 sequence, "
    "dynamic target (static_target False, interval 1)": "official hparams/ICE/llama-7b.yaml",
    "loss (CE of x* under p and q + KL(p.detach || q) on the sampled tokens, sums over positions), Adam, clamp, context "
    "strings, knowledge = prompt + target + '. ', ' Now: '": "official easyeditor/models/ft/ft_main.py",
    "lambda = 1.0; 25 steps lr 7e-4; +-5e-4 constraint; layers 4-8 following MEMIT": "paper v4 section 5 / appendix D",
}
NOT_CONFIRMED = [
    "top_k / top_p of the sampling: neither the paper nor the yaml sets them; HF generate applies the model's "
    "generation_config, so this run reads Gemma's (recorded per session); HF defaults top_k 50, top_p 1.0 if absent",
    "the paper's GPT-4-written contexts (5 statements per fact, Appendix C) are not in the official CounterFact path used "
    "here; the code's default knowledge = prompt + target + '. ' is used (no external model)",
    "paper Appendix D.2 samples five in-context sequences; the official yaml sets num_return_sequences 1 (followed)",
    "paper Algorithm 1 clips the gradient to +-eps_g; the yaml has grad_norm_constraint 5e-4 but ft_main.py never uses it "
    "(followed: no gradient clipping)",
]
DEVIATIONS = [
    "model: Gemma 3 4B IT (34 layers) instead of Llama-2-7b-chat (32): the same layer window 4-8 (as our MEMIT/AlphaEdit "
    "baselines); the build model is float32 (the reference's default load is float32 too)",
    "ice_ref puts the sequence in the Gemma chat template (user turn = [context +] prompt, target_new at the start of the "
    "model turn), the form the test items are graded in; the reference used raw text on Llama-2-chat. ice_plain_ref is the "
    "raw form (BOS + text, ' ' + target_new)",
    "the q- and p-sequences are built from token ids (prefix ids + target ids + sampled ids), so the answer tokens are "
    "identical in both; the reference re-tokenised joined strings and aligned by the last positions (and, with Llama's "
    "BOS in the separately tokenised target, its target mask also covered one prompt token: not reproduced)",
    "the edit is a float32 delta added by a forward hook (equivalent to fine-tuning W; see the docstring), graded after "
    "rounding to float16 and through the LoRA hook path on the bfloat16 evaluation target (delta in float32, sum rounded "
    "once to bfloat16); the reference adds the delta to the weights in the model's own dtype",
    "the context instruct string is drawn with a seeded random.Random per session (the reference: unseeded random.sample)",
    "no dev-based choice: the reference returns the weights after 25 steps; this arm installs them (the dev reward is "
    "recorded only)",
]


def requested_rewrite(task):
    """prompt, subject, target_new, target_true of a CounterFact episode (the episode's own fields; the rewrite prompt is
    the episode's target 0)"""
    if getattr(task, "source", None) != "counterfact":
        raise ValueError(f"ICE baseline is CounterFact-only (one subject-relation-object fact); task source is "
                         f"{getattr(task, 'source', None)!r}")
    ep = task.ep
    prompt = ep["targets"][0]["prompt"]
    if ep["default_sentence"] != f"{prompt} {ep['target_new']}.":
        raise RuntimeError(f"default_sentence {ep['default_sentence']!r} is not '<rewrite prompt> <target_new>.'")
    return {"prompt": prompt, "subject": ep["subject"], "target_new": ep["target_new"], "target_true": ep["target_true"],
            "case_id": ep["case_id"], "relation_id": ep["relation_id"]}


def prefix_ids(lm, fmt, text):
    if fmt == "chat":
        return list(lm.prompt_ids(text))
    if fmt == "raw":
        return list(lm.tok((lm.tok.bos_token or "") + text, add_special_tokens=False).input_ids)
    raise ValueError(fmt)


def target_ids(lm, fmt, target):
    return list(lm.tok((" " + target.strip()) if fmt == "raw" else target.strip(), add_special_tokens=False).input_ids)


def _sample_cfg(lm):
    gc = getattr(lm.model, "generation_config", None)
    tk = getattr(gc, "top_k", None) if gc is not None else None
    tp = getattr(gc, "top_p", None) if gc is not None else None
    return {"top_k": int(tk) if tk is not None else 50, "top_p": float(tp) if tp is not None else 1.0,
            "from": "model generation_config" if gc is not None else "HF defaults"}


def _warp(logits, temperature, top_k, top_p, ban):
    """HF order: min_new_tokens (end tokens -inf), temperature, top-k, top-p; returns probabilities [V] (float32)"""
    x = logits.float().clone()
    if ban:
        x[list(ban)] = -float("inf")
    x = x / temperature
    if 0 < top_k < x.numel():
        kth = torch.topk(x, top_k).values[-1]
        x = torch.where(x < kth, torch.full_like(x, -float("inf")), x)
    if top_p < 1.0:
        sv, si = torch.sort(x, descending=False)
        cum = torch.softmax(sv, -1).cumsum(-1)
        remove = cum <= (1 - top_p)
        remove[-1] = False                                   # min_tokens_to_keep = 1
        x = x.clone()
        x[si[remove]] = -float("inf")
    return torch.softmax(x, -1)


def _hook(D, fires):
    def fn(mod, inp, out):
        fires[0] += 1
        return out + inp[0].to(D.dtype) @ D.T
    return fn


def _logprobs(lm, ids, rows):
    """log-softmax (float32) of the logits at `rows` of one sequence (with grad when enabled)"""
    hs = lm.body(input_ids=torch.tensor([ids], device=lm.device), use_cache=False).last_hidden_state[0]
    return torch.log_softmax(lm.head(hs[rows]).float(), -1)


def train_ice(s, fmt, rr, hp, seed, log=print, snapshots=()):
    """snapshots (ice_dev_ref only; ice_ref passes none, so its path is unchanged): steps before the last after which a CPU
    copy of the delta is kept (after that step's clamp), returned under "snapshots" in the format of "deltas" """
    lm = s.m.lm
    dev = lm.device
    for p in lm.model.parameters():
        p.requires_grad_(False)
    layers = [int(l) for l in hp["layers"]]
    D = {l: torch.zeros_like(lm.mlp_out[l].weight, dtype=torch.float32, device=dev, requires_grad=True) for l in layers}
    fires, hooks = [0], []
    opt = torch.optim.Adam(list(D.values()), lr=float(hp["lr"]), betas=tuple(hp["betas"]), eps=float(hp["eps_adam"]),
                           weight_decay=float(hp["weight_decay"]))
    eps = float(hp["norm_constraint"])
    rnd = random.Random(seed % (2**63))
    gen = torch.Generator(device=dev).manual_seed(seed % (2**63))
    scfg = _sample_cfg(lm)
    ban = set(lm.end_ids)
    prompt, tgt_text = rr["prompt"], rr["target_new"]
    knowledge = prompt + " " + tgt_text.strip() + ". "
    q_pre = prefix_ids(lm, fmt, prompt)
    tgt = target_ids(lm, fmt, tgt_text)
    if not tgt:
        raise RuntimeError("empty target")
    n_new = int(hp["max_new_tokens"])
    curve, ntok, t0 = [], 0, time.time()
    snaps, snap_steps = {}, set(int(x) for x in snapshots)
    if any(not 1 <= x < int(hp["num_steps"]) for x in snap_steps):
        raise ValueError(f"snapshot steps {sorted(snap_steps)} must lie in 1..{int(hp['num_steps']) - 1} (the last step is 'deltas')")

    def nll_q():                                             # mean NLL of x* without context (diagnostic, no grad)
        with torch.no_grad():
            seq = q_pre + tgt
            lp = _logprobs(lm, seq, slice(len(q_pre) - 1, len(seq) - 1))
            return float(-lp.gather(-1, torch.tensor(tgt, device=dev)[:, None]).mean())

    try:
        for l in layers:
            hooks.append(lm.mlp_out[l].register_forward_hook(_hook(D[l], fires)))
        nll_before = nll_q()
        for step in range(1, int(hp["num_steps"]) + 1):
            ins = rnd.choice(CONTEXT_INSTRUCT)
            ctx = ins + knowledge + hp["context_suffix"]
            p_pre = prefix_ids(lm, fmt, ctx + prompt)
            comp = []
            with torch.no_grad():                            # x_c ~ p_theta_s(. | [c, q, x*]), the current weights
                for _ in range(n_new):
                    seq = p_pre + tgt + comp
                    lg = lm.head(lm.body(input_ids=torch.tensor([seq], device=dev), use_cache=False).last_hidden_state[0, -1])
                    pr = _warp(lg, float(hp["temperature"]), scfg["top_k"], scfg["top_p"], ban if len(comp) < n_new else ())
                    comp.append(int(torch.multinomial(pr, 1, generator=gen)))
                    ntok += len(seq)
            ans = tgt + comp
            nt, nc = len(tgt), len(comp)
            p_seq, q_seq = p_pre + ans, q_pre + ans
            p_rows = slice(len(p_pre) - 1, len(p_seq) - 1)    # logits predicting ans[0..], one per answer token
            q_rows = slice(len(q_pre) - 1, len(q_seq) - 1)
            idx = torch.tensor(ans, device=dev)[:, None]
            opt.zero_grad(set_to_none=True)
            with torch.enable_grad():
                lp = _logprobs(lm, p_seq, p_rows)            # p-model (with context), grad kept for the target CE
                ce_p = -lp[:nt].gather(-1, idx[:nt]).sum()
                p_det = lp[nt:].detach()
                ce_p.backward()
                del lp
                lq = _logprobs(lm, q_seq, q_rows)
                ce_q = -lq[:nt].gather(-1, idx[:nt]).sum()
                kl = (p_det.exp() * (p_det - lq[nt:])).sum(-1).sum()     # F.kl_div(log q, p) summed
                (ce_q + float(hp["lam"]) * kl).backward()
                del lq
            opt.step()
            with torch.no_grad():
                for t in D.values():
                    t.clamp_(-eps, eps)
            ntok += 2 * (len(p_seq) + len(q_seq))
            rec = {"step": step, "loss": round(float(ce_p) + float(ce_q) + float(kl), 5), "ce_p": round(float(ce_p), 5),
                   "ce_q": round(float(ce_q), 5), "kl": round(float(kl), 5), "context_instruct": ins,
                   "sampled": lm.tok.decode(comp)[:60], "n_target": nt, "n_completion": nc}
            curve.append(rec)
            if step == 1 and fires[0] == 0:
                raise RuntimeError("the ICE delta hooks on the build model did not fire")
            if step % 5 == 0 or step == 1:
                s.m._count(ntok, 0)
                ntok_c = ntok
                ntok = 0
                log(f"ice step {step}: ce_p {float(ce_p):.4f} ce_q {float(ce_q):.4f} kl {float(kl):.4f} ({time.time() - t0:.0f} s)")
                curve[-1]["tokens_counted"] = ntok_c
            if step in snap_steps:                           # ice_dev_ref: the delta after this step's clamp (no RNG use)
                with torch.no_grad():
                    sd = {}
                    for l in layers:
                        d = D[l].detach()
                        sd[l] = {"delta": d.to("cpu", copy=True), "fro": float(d.double().norm()),
                                 "max_abs": float(d.abs().max()),
                                 "share_at_clamp": round(float((d.abs() >= eps * (1 - 1e-6)).float().mean()), 5)}
                snaps[step] = {"deltas": sd, "nll_target_no_context_after": nll_q(), "train_s": round(time.time() - t0, 2)}
        nll_after = nll_q()
    finally:
        for h in hooks:
            h.remove()
        if ntok:
            s.m._count(ntok, 0)
        opt.state.clear()
    out = {}
    for l in layers:
        d = D[l].detach()
        at = float((d.abs() >= eps * (1 - 1e-6)).float().mean())
        out[l] = {"delta": d.to("cpu", copy=True), "fro": float(d.double().norm()), "max_abs": float(d.abs().max()),
                  "share_at_clamp": round(at, 5)}
    del D
    torch.cuda.empty_cache()
    mem = round(torch.cuda.max_memory_reserved() / 2**30, 3) if torch.cuda.is_available() else None
    alloc = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
    return {"deltas": out, "curve": curve, "train_s": round(time.time() - t0, 2), "sample_cfg": scfg,
            "target_ids": tgt, "q_prefix_len": len(q_pre), "nll_target_no_context": {"before": nll_before, "after": nll_after},
            "max_memory_reserved_gib": mem, "max_memory_allocated_gib": alloc, "snapshots": snaps}


def adapter_from_deltas(ev_layers, deltas):
    """LoRA-format adapter for baseline_lora.hook_ev / LoraSession.edits_tensors / cf_prob_rescore.lora_adapter:
    down_proj of the edited layers A = float16(D) as float32 [out, in], B = I [out, out]; every other module zeros"""
    weights, err = {}, 0.0
    for name, l, mod in BL.lora_modules(ev_layers):
        fin, fout = mod.in_features, mod.out_features
        if name == "down_proj" and l in deltas:
            d = deltas[l]["delta"]
            if tuple(d.shape) != (fout, fin):
                raise RuntimeError(f"layer {l}: delta {tuple(d.shape)} != down_proj [{fout}, {fin}]")
            a = d.to(torch.float16).to(torch.float32)
            err = max(err, float((a - d).abs().max()))
            weights[(name, l)] = (a, torch.eye(fout, dtype=torch.float32))
        else:
            weights[(name, l)] = (torch.zeros(1, fin, dtype=torch.float32), torch.zeros(fout, 1, dtype=torch.float32))
    return weights, err


class IceSession(BL.LoraSession):
    """LoraSession (the evaluation target switched by hooks of stack[-1]["lora"]) with ICE's own edit record"""

    def edits_record(self):
        out = []
        for i, s in enumerate(self.stack):
            ad = s["lora"]
            out.append({"edit_id": s["edit_id"], "kind": "ice_dense_delta", "layers": ad["ice_layers"],
                        "modules": ["down_proj"], "storage": "LoRA keys: A = float16(delta) [d_model, d_mlp], B = I",
                        "instruction_sentence": s["instruction"], "positions": s["positions"], "strength_k": s["k"],
                        "chosen_step": ad["step"], "strength": s["scale"], "u_norm": s["u_norm"],
                        "u_norm_definition": "Frobenius norm of the whole weight change (float16-rounded delta, all layers)",
                        "stacked_index": i, "members_matched": s["members"], "fit": s["fit"]})
        return out

    def edits_tensors(self):
        z = super().edits_tensors()
        for i, s in enumerate(self.stack):
            pre = "" if i == 0 else f"s{i}_"
            z[f"{pre}ice_layers"] = np.asarray(s["lora"]["ice_layers"], np.int32)
            z[f"{pre}ice_norm_constraint"] = np.asarray(HP["norm_constraint"], np.float32)
        return z


def run_arm(s, arm, detail, log):
    """train (25 ICE steps), install the final delta (no dev choice); the caller grades the test split"""
    fmt = ARMS[arm]
    if s.stack:
        raise RuntimeError("ICE starts from the original weights (empty stack)")
    hp = dict(HP)
    rr = requested_rewrite(s.task)
    t0 = time.time()
    detail["deviations"] = list(DEVIATIONS)
    s._ev_weights([])
    probe = [it["prompt"] for g in s.task.control_groups for it in s.dev.get(g, [])][:1] or \
            [s.dev[s.task.target_group][0]["prompt"]]
    lp_pre = s.m.ev.next_token_logprobs(probe)
    eid = f"e{s.next_edit}"
    s.next_edit += 1
    seed = C.stable_int("ice", s.task.task_id, s.seed, 0)
    holder = {}
    args = {"arm": arm, "format": fmt, "requested_rewrite": rr, "layers": hp["layers"], "num_steps": hp["num_steps"],
            "lr": hp["lr"], "norm_constraint": hp["norm_constraint"], "temperature": hp["temperature"]}

    def fn():
        tr = train_ice(s, fmt, rr, hp, seed, log=log)
        weights, err16 = adapter_from_deltas(s.m.ev.layers, tr["deltas"])
        holder.update(tr=tr, weights=weights, err16=err16)
        return {"summary": {"edit_id": eid, "steps": hp["num_steps"], "train_s": tr["train_s"],
                            "nll_target_no_context": tr["nll_target_no_context"],
                            "share_at_clamp": {l: v["share_at_clamp"] for l, v in tr["deltas"].items()},
                            "max_memory_reserved_gib": tr["max_memory_reserved_gib"]},
                "record": {"sample_cfg": tr["sample_cfg"], "float16_max_abs_rounding": err16}}

    s._call("ice_train", args, fn)
    tr, weights = holder["tr"], holder["weights"]
    un = math.sqrt(sum(float(a.double().pow(2).sum()) for (n, l), (a, _) in weights.items() if n == "down_proj"
                       and l in tr["deltas"]))
    ad = {"weights": weights, "scale": 1.0, "rank": None, "alpha": None, "n_layers": len(hp["layers"]),
          "step": hp["num_steps"], "ice_layers": list(hp["layers"])}
    instruction = f"[ice {fmt}] " + rr["prompt"] + " " + rr["target_new"]
    fit = {"computation": "ice", "format": fmt, "loss_curve": tr["curve"], "lr": hp["lr"], "chosen_step": hp["num_steps"],
           "nll_target_no_context": tr["nll_target_no_context"]}
    s.stack.append({"edit_id": eid, "edits": [], "scale": 1.0, "k": 0, "instruction": instruction, "positions": ["ice"],
                    "u_norm": un, "fit": fit, "members": [1, 0], "lora": ad})
    s._ev_weights(s.stack)
    t_inst = time.time()
    _, r_inst = s.dev_eval(s.stack)
    s.dev_rewards_seen.append({"edit_id": eid, "k": 0, "step": hp["num_steps"], "dev_reward": r_inst["reward"],
                               "stack_depth": 1})
    chk = {}
    try:
        f0 = BL._FIRES["ev"]
        lp1 = s.m.ev.next_token_logprobs(probe)
        chk["hook_calls_next_token"] = BL._FIRES["ev"] - f0
        s._ev_weights([])
        lp0 = s.m.ev.next_token_logprobs(probe)
        s._ev_weights(s.stack)
        chk["next_token_logprob_max_abs_change"] = float((lp1 - lp0).abs().max())
        chk["restore_max_abs_diff_vs_before_training"] = float((lp0 - lp_pre).abs().max())   # must be 0
    except Exception as e:                                   # recorded; grading still runs on the installed edit
        chk["error"] = f"{type(e).__name__}: {e}"[:300]
        s._ev_weights(s.stack)
    if chk.get("hook_calls_next_token") == 0:
        raise RuntimeError("the ICE hooks did not fire in EvalTarget.next_token_logprobs (control KL path)")
    t_end = time.time()
    detail.update({
        "chosen": "ice_final",
        "ice": {"arm_format": fmt, "hp": dict(hp, betas=list(hp["betas"])), "sources": SOURCES,
                "not_confirmed": NOT_CONFIRMED, "seed": str(seed), "requested_rewrite": rr,
                "sample_cfg": tr["sample_cfg"], "target_ids": tr["target_ids"],
                "nll_target_no_context": tr["nll_target_no_context"], "loss_curve": tr["curve"],
                "delta": {str(l): {k: v for k, v in d.items() if k != "delta"} for l, d in tr["deltas"].items()},
                "delta_norm_float16": un, "float16_max_abs_rounding": holder["err16"],
                "dev_reward_final_edit": r_inst.get("reward"),
                "max_memory_reserved_gib": tr["max_memory_reserved_gib"],
                "max_memory_allocated_gib": tr["max_memory_allocated_gib"],
                "max_memory_reserved_gib_after_dev": round(torch.cuda.max_memory_reserved() / 2**30, 3)
                if torch.cuda.is_available() else None,
                "hook_check": dict(chk, ev_hook_calls_total=BL._FIRES["ev"]),
                "eval_precision": "float16-rounded delta, hooked in float32 on the bf16 evaluation target, rounded once"},
        "installed": {"edit_id": eid, "k": 0, "step": hp["num_steps"], "scale": 1.0, "dev_after_install": r_inst.get("reward")},
        "cost_parts": {"training_s_total": tr["train_s"], "install_and_checks_s": round(t_end - t_inst, 2),
                       "gpu_hours_arm": round((t_end - t0) / 3600, 6), "gpu_hours_training_total": round(tr["train_s"] / 3600, 6),
                       "note": "cost.gpu_hours_target (run_session) is the whole session's wall clock"},
    })
    log(f"ice {fmt}: train {tr['train_s']:.0f} s, nll(x*|q) {tr['nll_target_no_context']['before']:.3f} -> "
        f"{tr['nll_target_no_context']['after']:.3f}, dev {r_inst.get('reward')}, mem {tr['max_memory_reserved_gib']} GiB")


# ---------------------------------------------------------------- ice_dev_ref: the ICE setting chosen on dev (12-03)
# Why: our method, the LoRA arms (8 stopping points chosen on dev, baseline_lora.py) and MEMIT/AlphaEdit (setting chosen on
# design pairs) are all fitted to Gemma on dev or design items; ice_ref takes the reference setting made for Llama-2-7b as is.
# ice_dev_ref gives ICE the same chance: 8 candidate settings, the one with the best dev reward is graded on the test split.
#   candidates  norm_constraint eps in DEV_GRID with lr = 1.4 eps (the reference ratio 7e-4 / 5e-4), x steps in DEV_STEPS:
#               one 25-step run per eps (train_ice, the ice_ref code path), the delta kept after step 10 (snapshot) and
#               after step 25 (the run's final delta). Adam has a constant lr and no schedule, and the snapshot draws no
#               random number, so the step-10 copy is what a 10-step run with the same seed gives.
#   order k     k = 2 i + j for eps index i (ascending) and step index j (10, 25): k 0 (2.5e-4, 10) ... k 3 = (5e-4, 25) =
#               the reference setting ... k 7 (2e-3, 25). Smaller k = gentler edit, so ties go to the gentler edit (as the
#               LoRA arms' ties go to the earlier step).
#   seed        every run uses ice_ref's seed C.stable_int("ice", task_id, session seed, 0): the same context strings in
#               every run (common random numbers), and candidate k 3 is ice_ref's edit (up to GPU float non-determinism).
#   choice      each candidate is rounded to float16, put on the evaluation target through the LoRA hook path and scored
#               with Session.dev_eval (dev items only); run_1_0_A.pick (the LoRA arms' rule) chooses. No test item is read
#               before the choice. The reference setting is a candidate, so the chosen dev reward is never below it.
#   storage     as ice_ref: edits.npz in LoRA keys (A = float16(delta), B = I, zeros elsewhere, lora_scale 1, chosen_step),
#               plus ice_layers / ice_norm_constraint / ice_lr / ice_dev_k (keys cf_prob_rescore.py ignores).

DEV_ARMS = {"ice_dev_ref": "chat"}
# (norm_constraint eps, Adam lr), lr = 1.4 eps written out so that the reference pair is HP's exact values (no float product)
DEV_GRID = ((2.5e-4, 3.5e-4), (5e-4, 7e-4), (1e-3, 1.4e-3), (2e-3, 2.8e-3))
DEV_STEPS = (10, 25)
DEV_PICK_RULE = ("run_1_0_A.pick (the LoRA arms' rule): highest dev reward (rounded to 4 decimals, as the LoRA arms); "
                 "ties: higher side-effect value (share of dev control items answered as before the edit), then smaller k "
                 "(smaller eps, then fewer steps)")
DEV_DEVIATIONS = [d for d in DEVIATIONS if not d.startswith("no dev-based choice")] + [
    "the setting is chosen on the dev items (as our method, the LoRA arms and MEMIT/AlphaEdit choose theirs on dev or design "
    "items): 8 candidates = norm_constraint eps in {2.5e-4, 5e-4, 1e-3, 2e-3} with lr = 1.4 eps (the reference ratio "
    "7e-4 / 5e-4) x steps {10, 25}; one 25-step run per eps with the delta kept after step 10 and step 25; the reference "
    "setting (5e-4, 7e-4, 25 steps) is candidate k = 3 and, with ice_ref's seed, is ice_ref's edit; run_1_0_A.pick chooses",
]


def _dev_grid_check():
    n = int(HP["num_steps"])
    if (HP["norm_constraint"], HP["lr"]) not in DEV_GRID or max(DEV_STEPS) != n or len(set(DEV_STEPS)) != len(DEV_STEPS):
        raise RuntimeError("ice_dev_ref: the reference setting (HP norm_constraint, lr, num_steps) must be a candidate")
    ratio = HP["lr"] / HP["norm_constraint"]
    for e, lr in DEV_GRID:
        if abs(lr / e - ratio) > 1e-9 * ratio:
            raise RuntimeError(f"ice_dev_ref: lr {lr} is not {ratio:g} x eps {e}")
    return n


class IceDevSession(IceSession):
    """IceSession whose edit record and edits.npz carry the setting chosen on dev (eps, lr, steps, candidate index k)"""

    def edits_record(self):
        out = super().edits_record()
        for r, s in zip(out, self.stack):
            ad = s["lora"]
            r.update({"norm_constraint": ad["ice_eps"], "lr": ad["ice_lr"], "dev_chosen_k": s["k"],
                      "dev_choice": "ice_dev_ref: 8 settings (eps x steps), " + DEV_PICK_RULE})
        return out

    def edits_tensors(self):
        z = BL.LoraSession.edits_tensors(self)       # A_/B_ LoRA keys, chosen_step, lora_scale: what cf_prob_rescore reads
        for i, s in enumerate(self.stack):
            pre, ad = ("" if i == 0 else f"s{i}_"), s["lora"]
            z[f"{pre}ice_layers"] = np.asarray(ad["ice_layers"], np.int32)
            z[f"{pre}ice_norm_constraint"] = np.asarray(ad["ice_eps"], np.float32)    # the chosen eps (not HP's)
            z[f"{pre}ice_lr"] = np.asarray(ad["ice_lr"], np.float32)
            z[f"{pre}ice_dev_k"] = np.asarray(s["k"], np.int32)
        return z


def run_dev_arm(s, arm, detail, log, RA):
    """4 ICE runs (one per eps), 8 candidates (steps 10 and 25 of each) scored on dev, RA.pick chooses, the chosen delta is
    installed; the caller grades the test split"""
    fmt = DEV_ARMS[arm]
    if s.stack:
        raise RuntimeError("ICE starts from the original weights (empty stack)")
    n = _dev_grid_check()
    snap = tuple(st for st in DEV_STEPS if st < n)
    rr = requested_rewrite(s.task)
    t0 = time.time()
    detail["deviations"] = list(DEV_DEVIATIONS)
    s._ev_weights([])
    probe = [it["prompt"] for g in s.task.control_groups for it in s.dev.get(g, [])][:1] or \
            [s.dev[s.task.target_group][0]["prompt"]]
    lp_pre = s.m.ev.next_token_logprobs(probe)
    eid = f"e{s.next_edit}"
    s.next_edit += 1
    seed = C.stable_int("ice", s.task.task_id, s.seed, 0)           # ice_ref's seed (candidate k 3 = ice_ref's edit)
    holder = {}
    args = {"arm": arm, "format": fmt, "requested_rewrite": rr, "layers": HP["layers"], "num_steps": n,
            "grid_eps_lr": [list(g) for g in DEV_GRID], "steps": list(DEV_STEPS), "temperature": HP["temperature"]}

    def fn():
        cands, keep, runs, evs = [], {}, [], []
        fires0 = BL._FIRES["ev"]
        for i, (e, lr) in enumerate(DEV_GRID):
            hp = dict(HP, lr=lr, norm_constraint=e)
            tr = train_ice(s, fmt, rr, hp, seed, log=log, snapshots=snap)
            runs.append({"eps": e, "lr": lr, "train_s": tr["train_s"], "sample_cfg": tr["sample_cfg"],
                         "target_ids": tr["target_ids"], "nll_target_no_context": tr["nll_target_no_context"],
                         "loss_curve": tr["curve"], "max_memory_reserved_gib": tr["max_memory_reserved_gib"],
                         "max_memory_allocated_gib": tr["max_memory_allocated_gib"]})
            for j, st in enumerate(DEV_STEPS):
                k = len(DEV_STEPS) * i + j
                if st == n:
                    deltas, nll_after, tr_s = tr["deltas"], tr["nll_target_no_context"]["after"], tr["train_s"]
                else:
                    sn = tr["snapshots"][st]
                    deltas, nll_after, tr_s = sn["deltas"], sn["nll_target_no_context_after"], sn["train_s"]
                weights, err16 = adapter_from_deltas(s.m.ev.layers, deltas)
                ad = {"weights": weights, "scale": 1.0, "rank": None, "alpha": None, "n_layers": len(HP["layers"]),
                      "step": st, "ice_layers": list(HP["layers"]), "ice_eps": e, "ice_lr": lr}
                trial = [{"edit_id": eid, "edits": [], "scale": 1.0, "k": k, "lora": ad}]
                te = time.time()
                _, r = s.dev_eval(trial)                     # dev items only
                evs.append(round(time.time() - te, 2))
                if k == 0 and BL._FIRES["ev"] == fires0:
                    raise RuntimeError("the ICE hooks on the evaluation target did not fire during the dev evaluation")
                cands.append({"k": k, "eps": e, "lr": lr, "steps": st, "dev_reward": round(r["reward"], 4),
                              "side_effect_same_answer": None if r["side_effect_same_answer"] is None
                              else round(r["side_effect_same_answer"], 4),
                              "dev_target_success": round(r["target_success"], 4) if r["target_success"] is not None else None,
                              "dev_control_kept": None if r["control_kept"] is None else round(r["control_kept"], 4),
                              "nll_target_no_context_after": nll_after, "train_s_to_here": tr_s, "dev_eval_s": evs[-1],
                              "float16_max_abs_rounding": err16,
                              "delta": {str(l): {kk: v for kk, v in d.items() if kk != "delta"} for l, d in deltas.items()}})
                s.dev_rewards_seen.append({"edit_id": eid, "k": k, "step": st, "eps": e, "lr": lr, "dev_reward": r["reward"],
                                           "stack_depth": 1})
                keep[k] = (ad, err16)
                best = RA.pick(cands)                        # a running max of the same key = the final pick
                for kk in [kk for kk in keep if kk != best["k"]]:
                    del keep[kk]                             # keep only the best candidate's weights in memory
                log(f"ice_dev k {k} (eps {e:g}, lr {lr:g}, {st} steps): dev {cands[-1]['dev_reward']} "
                    f"(side effect {cands[-1]['side_effect_same_answer']}); best so far k {best['k']}")
            del tr
        best = RA.pick(cands)
        holder.update(cands=cands, best=best, ad=keep[best["k"]][0], err16=keep[best["k"]][1], runs=runs, evs=evs)
        ref = next(c for c in cands if c["eps"] == HP["norm_constraint"] and c["steps"] == n)
        return {"summary": {"edit_id": eid, "best_k": best["k"], "best_eps": best["eps"], "best_lr": best["lr"],
                            "best_steps": best["steps"], "best_dev_reward": best["dev_reward"],
                            "reference_k": ref["k"], "reference_dev_reward": ref["dev_reward"],
                            "dev_rewards": [c["dev_reward"] for c in cands],
                            "side_effect": [c["side_effect_same_answer"] for c in cands],
                            "train_s": [r_["train_s"] for r_ in runs],
                            "max_memory_reserved_gib": max((r_["max_memory_reserved_gib"] or 0.0) for r_ in runs)},
                "record": {"sample_cfg": runs[0]["sample_cfg"], "float16_max_abs_rounding": holder["err16"]}}

    s._call("ice_dev_train", args, fn)
    cands, best, ad, runs, evs = holder["cands"], holder["best"], holder["ad"], holder["runs"], holder["evs"]
    un = math.sqrt(sum(float(a.double().pow(2).sum()) for (nm, l), (a, _) in ad["weights"].items() if nm == "down_proj"
                       and l in ad["ice_layers"]))
    run_b = runs[DEV_GRID.index((best["eps"], best["lr"]))]
    instruction = f"[ice {fmt} dev eps {best['eps']:g} steps {best['steps']}] " + rr["prompt"] + " " + rr["target_new"]
    fit = {"computation": "ice", "format": fmt, "loss_curve": run_b["loss_curve"][:best["steps"]], "lr": best["lr"],
           "norm_constraint": best["eps"], "chosen_step": best["steps"], "dev_chosen_k": best["k"],
           "nll_target_no_context": {"before": run_b["nll_target_no_context"]["before"],
                                     "after": best["nll_target_no_context_after"]}}
    s.stack.append({"edit_id": eid, "edits": [], "scale": 1.0, "k": best["k"], "instruction": instruction,
                    "positions": ["ice"], "u_norm": un, "fit": fit, "members": [1, 0], "lora": ad})
    s._ev_weights(s.stack)
    t_inst = time.time()
    _, r_inst = s.dev_eval(s.stack)                          # cached: the chosen candidate's dev evaluation
    chk = {}
    try:
        f0 = BL._FIRES["ev"]
        lp1 = s.m.ev.next_token_logprobs(probe)
        chk["hook_calls_next_token"] = BL._FIRES["ev"] - f0
        s._ev_weights([])
        lp0 = s.m.ev.next_token_logprobs(probe)
        s._ev_weights(s.stack)
        chk["next_token_logprob_max_abs_change"] = float((lp1 - lp0).abs().max())
        chk["restore_max_abs_diff_vs_before_training"] = float((lp0 - lp_pre).abs().max())   # must be 0
    except Exception as e:                                   # recorded; grading still runs on the installed edit
        chk["error"] = f"{type(e).__name__}: {e}"[:300]
        s._ev_weights(s.stack)
    if chk.get("hook_calls_next_token") == 0:
        raise RuntimeError("the ICE hooks did not fire in EvalTarget.next_token_logprobs (control KL path)")
    t_end = time.time()
    ref = next(c for c in cands if c["eps"] == HP["norm_constraint"] and c["steps"] == n)
    train_tot = round(sum(r_["train_s"] for r_ in runs), 2)
    detail.update({
        "chosen": f"ice_dev k{best['k']} (eps {best['eps']:g}, lr {best['lr']:g}, {best['steps']} steps)",
        "ice": {"arm_format": fmt, "hp": dict(HP, betas=list(HP["betas"]), lr=best["lr"], norm_constraint=best["eps"],
                                              num_steps=best["steps"]),
                "sources": SOURCES, "not_confirmed": NOT_CONFIRMED, "seed": str(seed), "requested_rewrite": rr,
                "sample_cfg": run_b["sample_cfg"], "target_ids": run_b["target_ids"],
                "nll_target_no_context": fit["nll_target_no_context"], "loss_curve": fit["loss_curve"],
                "delta": best["delta"], "delta_norm_float16": un, "float16_max_abs_rounding": holder["err16"],
                "dev_reward_final_edit": r_inst.get("reward"),
                "max_memory_reserved_gib": max((r_["max_memory_reserved_gib"] or 0.0) for r_ in runs),
                "max_memory_allocated_gib": max((r_["max_memory_allocated_gib"] or 0.0) for r_ in runs),
                "max_memory_reserved_gib_after_dev": round(torch.cuda.max_memory_reserved() / 2**30, 3)
                if torch.cuda.is_available() else None,
                "hook_check": dict(chk, ev_hook_calls_total=BL._FIRES["ev"]),
                "eval_precision": "float16-rounded delta, hooked in float32 on the bf16 evaluation target, rounded once"},
        "ice_dev": {"grid_eps_lr": [list(g) for g in DEV_GRID], "steps": list(DEV_STEPS), "pick_rule": DEV_PICK_RULE,
                    "order": "k = 2 i + j: eps ascending (i), then steps 10, 25 (j)", "seed_note": "every run uses ice_ref's seed",
                    "candidates": cands,
                    "chosen": {"k": best["k"], "eps": best["eps"], "lr": best["lr"], "steps": best["steps"],
                               "dev_reward": best["dev_reward"], "side_effect_same_answer": best["side_effect_same_answer"]},
                    "reference": {"k": ref["k"], "eps": ref["eps"], "lr": ref["lr"], "steps": ref["steps"],
                                  "dev_reward": ref["dev_reward"], "side_effect_same_answer": ref["side_effect_same_answer"]},
                    "chosen_is_reference": best["k"] == ref["k"],
                    "runs": [{k_: v for k_, v in r_.items() if k_ not in ("sample_cfg", "target_ids")} for r_ in runs]},
        "installed": {"edit_id": eid, "k": best["k"], "step": best["steps"], "scale": 1.0,
                      "dev_after_install": r_inst.get("reward")},
        "cost_parts": {"training_s_total": train_tot, "training_s_per_eps": [r_["train_s"] for r_ in runs],
                       "dev_evals_s": evs, "dev_evals_s_total": round(sum(evs), 2),
                       "install_and_checks_s": round(t_end - t_inst, 2),
                       "gpu_hours_arm": round((t_end - t0) / 3600, 6), "gpu_hours_training_total": round(train_tot / 3600, 6),
                       "gpu_hours_dev_evals": round(sum(evs) / 3600, 6),
                       "note": "cost.gpu_hours_target (run_session) is the whole session's wall clock; the choice needs all "
                               "4 runs and 8 dev evaluations"},
    })
    log(f"ice_dev {fmt}: chosen k {best['k']} (eps {best['eps']:g}, lr {best['lr']:g}, {best['steps']} steps, dev "
        f"{best['dev_reward']}; reference k {ref['k']} dev {ref['dev_reward']}), train {train_tot:.0f} s, dev evals "
        f"{sum(evs):.0f} s")
