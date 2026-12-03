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


def train_ice(s, fmt, rr, hp, seed, log=print):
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
            "max_memory_reserved_gib": mem, "max_memory_allocated_gib": alloc}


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
