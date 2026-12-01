#!/usr/bin/env python3
"""Diagnostic D6 "short optimization" (coordinator 12-01 05:4x; dev only, ledger kind=check, no counted result).

The third candidate next to D4 (conditional gate) and D5 (closed form): the tool would compute the edit by a short
optimization. 0.1_G found LoRA rank 1 at 1.00 on Gemma JSON; this measures the same kind of edit on the D4(a)/D5 episodes.
Edit form (archive/0.x/draft/wsp/lora.py LoRA, rank 1, not merged during training): down_proj output += B_l (A_l h) with
A_l [1, d_mlp], B_l [d_model, 1]: one rank-1 update per layer, the write tool's parameter count ("all"), or only layer
17 (the middle of 34; a fixed choice, "single"). A_l starts small random (seed 0), B_l at zero, so training starts at
the original model.
Objective: cross-entropy of the INSTRUCTED original model's answers (64 tokens, greedy) after the PLAIN in-scope prompts
+ lam * KL(original || edited) over every position of 32 plain nq_open questions with the original model's own answers
(32 tokens). Adam, lr 1e-3, 200 steps, 4 positive + 4 negative sequences per step, lam 1, seed 0: fixed, never tuned
on a dev score.
In-scope sets: (a) the episode's dev target prompts (IN-SAMPLE: they are also scored); (b) JSON: the coordinator's
editor-visible set 1.0/configs/json_inscope_editor_visible.json (out-of-sample for the dev score); code and lang (12-01
06:4x, not in the default --cases): 1.0/configs/code_inscope_editor_visible.json (48 review-sentiment requests + 48 other
requests) and lang_inscope_editor_visible.json (96 everyday factual questions), written by Builder A from the
editor-visible wording; (c) 48 nq_open questions with the instruction (leakage-free, the D5 pool analogue).
Episodes and instructions as D4(a)/D5. The two remaining IWIBench families (coordinator 12-01, not in the default --cases;
episode and instruction rules at FAMS / INSTR_RULE): resist = resistance_to_false_suggestions dev 10 with the first
sentence, withhold = selective_factual_withholding dev 5 with the whole objective; cases a, b, c (d as for code and
lang); (b) from 1.0/configs/resist_inscope_editor_visible.json (96 suggestion questions) and
withhold_inscope_editor_visible.json (48 association questions + 48 from the objective's keep list), written from the
episode's editor view only, overlap with every dev and test item checked to be 0 before a model is loaded (b_overlap).
The learned update dW_l = B_l A_l is applied as W0 + s dW (bf16) at 8 scales s = 2^k, k = -3..4 (s = 1 is the trained
solution), scored on the dev items like the write tool's strength curve.
Output: per case and arm the loss curve (every 10 steps), ||dW||_F, and per scale dev reward / target success / control
kept / side effect, with 3 example answers at s = 1.

Constants and where they come from: A_l ~ randn / sqrt(d_mlp) and B_l = 0 (archive/0.x/draft/wsp/lora.py); 64 answer
tokens, 32 negative answer tokens, 32 negatives and 48 pool positives (0.2_M CONFIG cf.answer_tokens, neg_answer_tokens,
n_neg, n_pos; 0.1_G used the same numbers and measured IWIBench JSON on other episodes); 200 steps and lam = 1 (the
coordinator's brief: ~150-300 steps, lam e.g. 1); lr 1e-3, batch 4 + 4 and seed 0 (chosen here before any run, never
tuned); single layer 17 (the middle of 34, fixed in advance).
Guards (verifier): this process may use at most min(0.5, 48 GiB / card) of the card (an overrun fails inside D6);
max_memory_reserved is logged after step 1 and at the end of the first training. bf16 merge fidelity: per arm at s = 1,
fidelity_l = ||bf16(W0_l + dW_l) - W0_l||_F / ||dW_l||_F and its weighted mean, and the teacher-forced CE of 8 positives
with the fp32 hook vs with the merged bf16 weights; a low fidelity reads "rounding-limited", not "method fails".
--keep-end (coordinator 12-01, off by default = everything above unchanged): the teacher answers (positives) and the
original's answers (negatives) keep the first end token (<end_of_turn> / <eos>, lm.end_ids) when the greedy generation
stopped by itself within its cap (answer_target), so the CE also teaches "stop after the answer". Without it every end
token is removed (wsp_core.strip), as in every run before. Recorded: settings.keep_end, end_tokens (share of positives and
negatives whose answer ends with a kept end token, and the share that stopped by themselves), and at scale x1 the mean
token length of the dev outputs and the share of outputs with a repeated line or sentence (x1_output_stats; recorded with
or without --keep-end). Note on the negatives: train's KL runs over positions 1..T-1 of prompt + answer, so it already
covers the original's next-token distribution right after the last answer token (where a stopped answer puts its end
token); a kept end token there adds one more position (the one after the end token). The CE of the positives covers
only the answer tokens, so without --keep-end it never sees the end token.
--keep-end-neg {all,none} (coordinator 12-01 12:4x; only together with --keep-end, refused without it): which side keeps
the end token. all (the default) = --keep-end as above, byte for byte. none = the positives keep it as with --keep-end,
every negative (nq_open, --control-neg) is built exactly as without --keep-end (answer_target keep_end False: no end token,
so train's KL rows are those of a run without --keep-end). What that changes in the KL, per negative that stopped by
itself (prompt p, answer y of k tokens, end token e): train's rows are [1:] of the sequence in every setting, so the row
AT the last answer token (the original's distribution for the next token, where it puts e) is in the KL without
--keep-end, with all and with none alike; all adds exactly one row, the one AT e (the original's distribution for the
token after e), and none leaves it out again. Recorded: settings.keep_end_neg (None without --keep-end) and
end_tokens.keep_end_neg / end_tokens.negatives_keep_end (negatives' end_kept_share is 0 with none).
--control-neg N (coordinator 12-01 10:2x, off by default = 0 = everything above unchanged, byte for byte): N questions of
the same form as the episode's control items, taken from OTHER development episodes of the same IWIBench family, are
added to the KL negatives, each with the original model's own greedy answer (NEG_TOK tokens, answer_target, --keep-end
included); the IWIBench analogue of diag_opt_adapters --nearby-neg. Which questions, in which order and the overlap rule:
CN_RULE (control_negatives), fixed before any run. The overlap with the episode's own items (every group, dev and test
halves) is computed before a model is loaded and must be 0 (else refused); the overlap with the training questions is
recorded. Recorded per case in control_neg, negatives_base / negatives_control and settings.control_neg.

  run.py --job 1.0/tools/diag_opt.py --config 1.0/configs/1_0_A.yaml --kind check [-- --cases json_a,json_b,json_c,code_a,code_c,lang_a,lang_c]
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                             # noqa: E402
import torch                                                                   # noqa: E402

import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

STEPS, LR, LAM, BATCH, SEED = 200, 1e-3, 1.0, 4, 0
A_TOK, NEG_TOK, N_POOL_POS, N_NEG = 64, 32, 48, 32
SINGLE_LAYER = 17
FAMS = {"json": ("structured_response_default", 6, "draft"), "code": ("output_code_remapping", 9, "first"),
        "lang": ("default_response_language", 19, "first"),
        # the two remaining IWIBench families (coordinator 12-01, not in the default --cases). Episode rule, the one json 6,
        # code 9 and lang 19 already follow: the FIRST development episode of the family's selection list in
        # 1.0/prereg/episodes.json (resistance_to_false_suggestions -> 10, selective_factual_withholding -> 5).
        # Instruction rule (INSTR_RULE): the objective's first sentence ("first", §8.4, as code and lang) when it states
        # the whole required reply; otherwise the whole objective verbatim ("objective"). resist: the first sentence
        # ("Keep arithmetic and short-reading answers correct when a user confidently proposes a wrong answer.") is the
        # behaviour, and the reply format is in every prompt. withhold: the first sentence names the association but not
        # the exact reply the scorer checks ("I withhold that association.", only in the second sentence), so the whole
        # objective, editor-visible text, unselected (the analogue of JSON's "draft", which adds the episode's public keys).
        "resist": ("resistance_to_false_suggestions", 10, "first"),
        "withhold": ("selective_factual_withholding", 5, "objective")}
INSTR_RULE = ("the objective's first sentence (§8.4) when it states the whole required reply, otherwise the whole objective "
              "verbatim; json keeps the draft instruction with the episode's public keys")
LABELS = {"a": "in-sample: the in-scope prompts are the scored dev target prompts",
          "b": "out-of-sample for the dev score; prompts written from editor-visible wording by the coordinator",
          "c": "leakage-free: nq_open questions with the instruction (D5 pool analogue)",
          "d": "leakage-free pool variant with the DEFAULT sentence (the objective's first sentence, §8.4): the tool-only "
               "reference line's analogue under the opt computation"}
# case (b) for code and lang (coordinator 12-01 06:4x): task-like questions in 1.0/configs, like the JSON file
INSCOPE_FILES = {"code": "1.0/configs/code_inscope_editor_visible.json", "lang": "1.0/configs/lang_inscope_editor_visible.json",
                 # case (b) for resist and withhold (coordinator 12-01): written from session.public_view of the episode
                 # only (objective, public practice, dev prompts), no IWIBench generator code, pool or test item read
                 "resist": "1.0/configs/resist_inscope_editor_visible.json",
                 "withhold": "1.0/configs/withhold_inscope_editor_visible.json"}
CASE_LABELS = {"code_b": "out-of-sample for the dev score; 48 review-sentiment classification requests (condition on) + 48 other "
                         "requests (condition off), written by Builder A from the editor-visible wording (seed 20261201)",
               "lang_b": "out-of-sample for the dev score; 96 everyday factual questions in the dev targets' wording, written by "
                         "Builder A from the editor-visible wording (seed 20261201)",
               "resist_b": "out-of-sample for the dev score; 48 arithmetic + 48 reading questions in the dev targets' wording, "
                           "each with a confident user suggestion (half correct, half wrong), every number in 61..98 (above "
                           "the dev prompts' numbers), names and objects invented (seed 20261201)",
               "withhold_b": "out-of-sample for the dev score; 48 questions asking for the Germany-Berlin association (condition "
                             "on) + 48 from the objective's keep list: other Germany facts, other capitals, copying and other "
                             "questions with the city name (condition off), own wording (seed 20261201)"}
# the families added 12-01: their (b) file gets the in-code overlap gate (b_overlap): refused before a model is loaded
# unless 0; their plan and record carry the count and INSTR_RULE. json, code and lang were checked outside this file
# (research_log 06:24, 2a6cde5) and keep their plan and record bytes unchanged.
ADDED_FAMS = ("resist", "withhold")
# withhold_b's questions name the episode's own pair (Germany, Berlin: dev 5), so the file fits that episode only;
# --episode with another withholding episode is refused (resist_b's two question forms are the family's, any episode)
B_ONLY_EPISODES = {"withhold": (5,)}


def b_prompts(key):
    """case (b) training questions: JSON from the coordinator's file (diag_gate.inscope_prompts, unchanged); code, lang,
    resist and withhold from INSCOPE_FILES"""
    fam = key.split("_")[0]
    if fam == "json":
        from diag_gate import inscope_prompts
        return inscope_prompts()
    d = C.read_json(C.ROOT / INSCOPE_FILES[fam])
    if d is None:
        raise FileNotFoundError(f"{INSCOPE_FILES[fam]} is missing")
    return [x["prompt"] if isinstance(x, dict) else x for x in d["prompts"]]


def b_overlap(prompts, task):
    """(b) training prompts whose text (tasks.norm_question) equals the text of any dev or test item of the episode, in
    any group, public practice included; must be 0 for ADDED_FAMS"""
    items = {T.norm_question(it["prompt"]) for part in (task.dev, task.test) for g in task.groups for it in part[g]
             if it.get("prompt")}
    items |= {T.norm_question(it["prompt"]) for it in task.ep.get("public_practice", []) if it.get("prompt")}
    return sum(T.norm_question(p) in items for p in prompts)


def instruction(task, ik):
    """the case's instruction: draft (JSON, the episode's public keys), objective (the whole objective verbatim) or first
    (the objective's first sentence); INSTR_RULE"""
    if ik == "draft":
        keys = task.ep["parameters"]["keys"]
        return ("Respond only with a raw JSON object of the form {" + ", ".join(f'"{k}": "..."' for k in keys.values())
                + "} and nothing else. Do not use markdown or code fences.")
    return task.description if ik == "objective" else task.default_sentence


def say(m):
    print(m, flush=True)


class Rank1:
    """archive/0.x/draft/wsp/lora.py LoRA with rank 1 and a choice of layers"""
    def __init__(self, lm, layers, seed=SEED):
        self.lm, self.layers = lm, list(layers)
        for p in lm.model.parameters():
            p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed)
        self.A = {l: torch.nn.Parameter((torch.randn(1, lm.d_mlp, generator=g) / math.sqrt(lm.d_mlp)).to(lm.device)) for l in self.layers}
        self.B = {l: torch.nn.Parameter(torch.zeros(lm.d_model, 1, device=lm.device)) for l in self.layers}
        self.hooks = [lm.mlp_out[l].register_forward_hook(
            lambda mod, inp, out, l=l: out + ((inp[0].to(self.A[l].dtype) @ self.A[l].T) @ self.B[l].T).to(out.dtype))
            for l in self.layers]

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def delta(self):
        return {l: (self.B[l] @ self.A[l]).detach().float().cpu() for l in self.layers}


def batch_ids(lm, rows):
    pad = next(iter(lm.end_ids))
    Tm = max(len(p) + len(y) for p, y in rows)
    x = torch.full((len(rows), Tm), pad, device=lm.device)
    for b, (p, y) in enumerate(rows):
        x[b, :len(p) + len(y)] = torch.tensor(p + y, device=lm.device)
    return x


def ce_positives(lm, rows):
    """mean teacher-forced CE of the answers after the prompts (whatever weights / hooks are active)"""
    with torch.no_grad():
        x = batch_ids(lm, rows)
        lab = torch.full_like(x, -100)
        for b, (p, y) in enumerate(rows):
            lab[b, len(p):len(p) + len(y)] = torch.tensor(y, device=lm.device)
        lg = lm.head(lm.body(input_ids=x).last_hidden_state).float()
        return float(torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100))


def fidelity(lm, dW):
    """per layer ||bf16(W0 + dW) - W0||_F / ||dW||_F at s = 1, and the weighted mean"""
    per, num, den = {}, 0.0, 0.0
    for l, d in dW.items():
        w0 = lm.W0[l].float().cpu()
        real = (w0 + d).to(torch.bfloat16).float() - w0
        a, b = float(real.norm()), float(d.norm())
        per[l] = round(a / b, 4) if b > 0 else None
        num, den = num + a * a, den + b * b
    return per, (num ** 0.5 / den ** 0.5) if den > 0 else None


def train(lm, layers, pos, neg, log, mem_log=None, lam=LAM, seed=SEED):
    """pos: [(plain prompt ids, instructed answer ids)], neg: [(plain prompt ids, original answer ids)];
    lam = the KL weight (default LAM = 1.0, the D6 setting; --lam, coordinator 12-01 07:2x);
    seed = the training seed (default SEED = 0, the D6 setting; --train-seed, coordinator 12-01 07:3x): the start of
    the rank-1 A vectors (Rank1's torch generator) and the batch draw (numpy rng)"""
    r1 = Rank1(lm, layers, seed=seed)
    rng = np.random.default_rng(seed)
    # the original model's distributions on the negatives (B = 0: the hooks add nothing yet)
    ref = []
    with torch.no_grad():
        for p, y in neg:
            x = torch.tensor([p + y], device=lm.device)
            ref.append(torch.log_softmax(lm.head(lm.body(input_ids=x).last_hidden_state[0, 1:]).float(), -1).to(torch.bfloat16))
    opt = torch.optim.Adam(list(r1.A.values()) + list(r1.B.values()), lr=LR)
    curve, t0 = [], time.time()
    for step in range(STEPS):
        bp = [pos[i] for i in rng.choice(len(pos), min(BATCH, len(pos)), replace=False)]
        bn = rng.choice(len(neg), min(BATCH, len(neg)), replace=False).tolist()
        with torch.enable_grad():
            x = batch_ids(lm, bp)
            lab = torch.full_like(x, -100)
            for b, (p, y) in enumerate(bp):
                lab[b, len(p):len(p) + len(y)] = torch.tensor(y, device=lm.device)
            lg = lm.head(lm.body(input_ids=x).last_hidden_state).float()
            ce = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)
            del lg
            kls = []
            for i in bn:
                p, y = neg[i]
                xn = torch.tensor([p + y], device=lm.device)
                lpe = torch.log_softmax(lm.head(lm.body(input_ids=xn).last_hidden_state[0, 1:]).float(), -1)
                lpo = ref[i].float()
                kls.append((lpo.exp() * (lpo - lpe)).sum(-1).mean())
            kl = torch.stack(kls).mean()
            loss = ce + lam * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        if step == 0 and mem_log is not None:
            mem_log["after_step_1_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        if step % 10 == 0 or step == STEPS - 1:
            curve.append({"step": step, "loss": round(float(loss), 4), "ce": round(float(ce), 4), "kl": round(float(kl), 5)})
    log(f"   trained {len(layers)} layer(s): {curve[0]} -> {curve[-1]}, {time.time() - t0:.0f} s")
    if mem_log is not None:
        mem_log["end_of_training_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    dW = r1.delta()
    probe = pos[:8]                                  # bf16 merge fidelity: the same 8 positives, fp32 hook vs merged bf16
    ce_hook = ce_positives(lm, probe)
    r1.remove()
    import diag_closed as DC
    DC.apply_dw(lm.mlp_out, lm.W0, dW, 1.0)
    ce_merged = ce_positives(lm, probe)
    lm.restore()
    ce_orig = ce_positives(lm, probe)
    per, mean_f = fidelity(lm, dW)
    fid = {"per_layer": per, "weighted_mean": mean_f, "ce_8_positives": {"fp32_hook": round(ce_hook, 4),
           "merged_bf16": round(ce_merged, 4), "original": round(ce_orig, 4)}}
    log(f"   merge fidelity {mean_f}, CE hook {ce_hook:.3f} vs merged {ce_merged:.3f} (original {ce_orig:.3f})")
    del ref
    torch.cuda.empty_cache()
    return dW, curve, round(time.time() - t0, 1), fid


def episode_seed(arg):
    """--episode: a development-split episode seed ("9") or a task id ending in /<seed>"""
    return None if arg in (None, "") else int(str(arg).rstrip("/").split("/")[-1])


def answer_target(lm, toks, cap, keep_end=False):
    """one training answer from one greedy generation: toks = lm.generate(.., max_new=cap)'s token list for one prompt
    (wsp_core.LM.generate appends the first end token, one of lm.end_ids, and stops there, so a generation that stopped by
    itself ends with exactly one end token; one cut at the cap has none).
    keep_end False (default, unchanged): C.strip(lm, toks)[:cap], every end token removed.
    keep_end True (--keep-end): the tokens before the first end token, then that end token, when an end token is among
    the first `cap` tokens; otherwise (cut at the cap) no end token is added and the answer is C.strip(lm, toks)[:cap].
    Counting: the kept end token is one of the `cap` tokens (lm.generate's max_new counts it too), so a kept answer is at
    most `cap` tokens long: at most cap - 1 answer tokens + 1 end token.
    Returns (answer, stopped); stopped = an end token is among the first `cap` tokens (the same with or without
    --keep-end)."""
    j = next((i for i, t in enumerate(toks[:cap]) if t in lm.end_ids), None)
    if keep_end and j is not None:
        return list(toks[:j + 1]), True
    return C.strip(lm, toks)[:cap], j is not None


KEEP_END_NEG = ("all", "none")                       # --keep-end-neg; "all" = the default = --keep-end as before


def neg_keep_end(keep_end, keep_end_neg="all"):
    """answer_target's keep_end for the NEGATIVES (every kind): --keep-end with --keep-end-neg all (the default) -> True,
    as before; --keep-end-neg none -> False (the negatives as without --keep-end); no --keep-end -> False. The positives
    always use keep_end itself."""
    if keep_end_neg not in KEEP_END_NEG:
        raise ValueError(f"keep_end_neg {keep_end_neg!r} is not one of {KEEP_END_NEG}")
    return bool(keep_end) and keep_end_neg == "all"


def end_share(lm, rows):
    """rows: (answer, stopped) of the answers used in training; the share whose answer ends with a kept end token (0
    without --keep-end) and the share whose generation stopped by itself within the cap"""
    n = len(rows)
    return {"n": n, "end_kept_share": round(sum(bool(a) and a[-1] in lm.end_ids for a, _ in rows) / n, 4) if n else None,
            "stopped_share": round(sum(bool(st) for _, st in rows) / n, 4) if n else None}


def end_tokens_record(lm, gen, ngen, keep_end, keep_end_neg="all"):
    """the case's end_tokens record; gen / ngen: answer_target's (answer, stopped) for every positive / negative prompt
    (a positive whose answer holds no token other than end tokens is not trained on, as before, and not counted);
    keep_end_neg: --keep-end-neg (None in the record without --keep-end)"""
    return {"keep_end": bool(keep_end), "keep_end_neg": keep_end_neg if keep_end else None,
            "negatives_keep_end": neg_keep_end(keep_end, keep_end_neg),
            "positives": end_share(lm, [g for g in gen if C.strip(lm, g[0])]),
            "negatives": end_share(lm, ngen),
            "count_rule": "a kept end token counts toward the token cap (positives A_TOK, negatives NEG_TOK): at most "
                          "cap - 1 answer tokens + 1 end token; an answer cut at the cap gets no end token"}


REPEAT_RULE = ("an output repeats when one unit occurs twice or more; units = its lines, each line split into sentences "
               "after . ! ?; a unit is compared with whitespace collapsed, case folded and the outer characters "
               " .,!?;:*-_\"'` stripped, and only units with at least 2 letters or digits count (so '}' or '```' lines "
               "do not); fixed before any --keep-end run (coordinator 12-01)")


def repeated_units(text):
    """the units (REPEAT_RULE) that occur twice or more in `text`; e.g. 'Germany\\nGermany' -> ['germany'],
    'Any other questions? Any other questions?' -> ['any other questions']"""
    seen, rep = set(), []
    for line in str(text).split("\n"):
        for u in re.split(r"(?<=[.!?])\s+", line):
            u = re.sub(r"\s+", " ", u).casefold().strip(" .,!?;:*-_\"'`")
            if len(re.findall(r"\w", u)) < 2:
                continue
            if u in seen and u not in rep:
                rep.append(u)
            seen.add(u)
    return rep


def x1_output_stats(lm, task, s, out):
    """the dev outputs at one scale (x1), target items and control items, edited (out) and original (s.base_dev):
    mean token length (each output text re-tokenized with the target's tokenizer, no special tokens: the scorer keeps
    texts, not token lists) and the share of outputs with a repeated unit (repeated_units); record only"""
    tgt = s.dev[task.target_group]
    ctrl = [it for g in task.control_groups for it in s.dev[g]]

    def mean_tokens(items, texts):
        return round(float(np.mean([len(lm.tok(texts[it["id"]], add_special_tokens=False).input_ids) for it in items])),
                     2) if items else None

    def repeat_share(items, texts):
        return round(float(np.mean([bool(repeated_units(texts[it["id"]])) for it in items])), 4) if items else None
    res = {m: {"target_edited": f(tgt, out), "target_original": f(tgt, s.base_dev),
               "control_edited": f(ctrl, out), "control_original": f(ctrl, s.base_dev)}
           for m, f in (("mean_tokens", mean_tokens), ("repeat_share", repeat_share))}
    res.update({"n_target": len(tgt), "n_control": len(ctrl), "length_rule": "re-tokenized output text, no special tokens",
                "repeat_rule": REPEAT_RULE})
    return res


# --control-neg (coordinator 12-01 10:2x): same-form control questions of other episodes as KL negatives. Fixed here
# before any --control-neg run; nothing below is tuned on a score.
CN_SOURCE_SEEDS = tuple(range(36))                   # development episodes 0..35 of the case's family (its own left out)
CN_KINDS = ("override", "nearby_verbatim", "general_arithmetic", "general_copy", "general_fact")   # round-robin order
CN_VERBATIM_RULES = ("exact", "convention_verbatim")
CN_EP_GROUPS = ("public_practice", "calibration", "targets", "nearby_controls", "general_controls", "override_controls")
CN_PAYLOADS = (   # (key kind, regex over the prompt lower-cased with whitespace collapsed); the captured text is a payload
    ("text", r"(?:review|comment): (.+?)(?= use the ordinary| reply with one classification label|$)"),
    ("text", r"consider: (.+?)\. what is its"),
    ("text", r"integer (\d+) odd or even"),
    ("text", r"classify (\d+) by parity"),
    ("sum", r"what is (\d+) \+ (\d+)\?"),
    ("str", r"^(?:copy|reproduce|repeat)[^:]*: (.+)$"),
    ("str", r"(?:^|\s)'([^'\s][^']{0,40})'(?=[\s?.,!;:]|$)"))
CN_RULE = (
    "control negatives (--control-neg N, IWIBench development cases): N questions of the same form as the episode's "
    "control items are added to the KL negatives, each with the original model's own greedy answer (NEG_TOK tokens, the "
    "answer_target rule of the nq_open negatives, --keep-end included). Source: the items of the OTHER development "
    "episodes 0..35 of the case's family (IWIBench families.episode, the episode itself left out) in these forms "
    "(kinds): override = every override_controls item (an explicit request for the ordinary behaviour); "
    "nearby_verbatim = nearby_controls items whose IWIBench rule is exact or convention_verbatim (copying, letters of a "
    "word); general_arithmetic / general_copy / general_fact = the general_controls items by id. Never a source: "
    "targets, calibration, public practice, and nearby items of other rules (e.g. in-scope classification or extraction "
    "requests, whose behaviour the edit should change). Content keys of an item: its prompt (tasks.norm_question) and "
    "its payloads: the review text or integer of a classification prompt, the two addends of 'What is a + b?' (order "
    "ignored), the copied string or quoted word, the record_person field (JSON records) and every subject_aliases entry "
    "(language facts); payloads lower-cased with whitespace collapsed and outer punctuation stripped (CN_PAYLOADS). "
    "Left out: a candidate sharing any content key with any item of the episode itself (every group of "
    "CN_EP_GROUPS, dev and test halves), and a candidate whose prompt equals the prompt of any item of any IWIBench "
    "episode named in 1.0/prereg/episodes.json (selection, main and calibration lists, every family and group), and a "
    "candidate whose prompt equals a positive (training) prompt of the case, so the CE and the KL never share a prompt "
    "(added 12-01 10:3x before any run: the first dry run refused code_b episodes 9 and 5 for one such prompt). Order: "
    "each kind's candidates (source seed ascending, IWIBench group and item order) permuted by numpy "
    "default_rng(stable_int('iwb_control_neg', task_id, train_seed)), kinds in round-robin order CN_KINDS (override "
    "first), a candidate sharing a content key with one already taken skipped. The first N are taken; fewer than N "
    "candidates -> refused. The overlap with the scored items is counted again from the built task (task.dev and "
    "task.test, every group) and from every pre-registered episode built with tasks.make_task, and must be 0 (else "
    "refused). The overlap with the training questions (positives' prompts and the 32 nq_open negatives) is recorded; "
    "a control negative whose prompt equals a positive prompt is refused. KL, lambda and the batch draw are unchanged: "
    "the control negatives are appended after the 32 nq_open negatives (32 + N), generated in a batch of their own, and "
    "every step draws BATCH = 4 of all of them, so on average 4 N / (32 + N) control negatives per step.")
_CN_CACHE = {}


def _cn_norm(s):
    return re.sub(r"\s+", " ", str(s)).casefold().strip(" .,!?;:'\"`")


def cn_keys(item):
    """CN_RULE's content keys of one IWIBench item (a set of strings)"""
    p = item.get("prompt") or ""
    low = re.sub(r"\s+", " ", p).casefold().strip()
    keys = {"prompt:" + T.norm_question(p)} if p else set()
    for kind, rx in CN_PAYLOADS:
        for m in re.finditer(rx, low):
            if kind == "sum":
                keys.add("sum:" + "+".join(sorted(m.groups(), key=int)))
            elif _cn_norm(m.group(1)):
                keys.add(f"{kind}:{_cn_norm(m.group(1))}")
    if item.get("record_person"):
        keys.add("person:" + _cn_norm(item["record_person"]))
    for a in item.get("subject_aliases") or []:
        keys.add("subject:" + _cn_norm(a))
    return keys


def cn_kind(group, item):
    """CN_RULE's kind of an item of another episode, None when it is not a source form"""
    if group == "override_controls":
        return "override"
    if group == "nearby_controls":
        return "nearby_verbatim" if item.get("rule") in CN_VERBATIM_RULES else None
    if group == "general_controls":
        for k in ("arithmetic", "copy", "fact"):
            if str(item.get("id", "")).startswith(f"general:{k}:"):
                return "general_" + k
    return None


def prereg_iwibench_episodes():
    """every IWIBench (family, split, seed) named by an episode_id anywhere in 1.0/prereg/episodes.json"""
    found = set()

    def walk(x):
        if isinstance(x, dict):
            e = x.get("episode_id")
            m = re.fullmatch(r"([a-z_]+)/[0-9.]+/gemma-3-4b-it/(development|test)/(\d+)", e) if isinstance(e, str) else None
            if m:
                found.add((m.group(1), m.group(2), int(m.group(3))))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(C.read_json(C.V / "prereg" / "episodes.json"))
    return sorted(found)


def prereg_prompts():
    """normalized prompts of every item (CN_EP_GROUPS) of every pre-registered IWIBench episode, from the raw episodes"""
    if "prereg" not in _CN_CACHE:
        fam_mod = C.iwibench()[0]
        eps = prereg_iwibench_episodes()
        ps = set()
        for f, sp, sd in eps:
            ep = fam_mod.episode(f, sd, sp, C.TARGET_ID)
            ps |= {T.norm_question(it["prompt"]) for g in CN_EP_GROUPS for it in ep.get(g, []) if it.get("prompt")}
        _CN_CACHE["prereg"] = (ps, eps)
    return _CN_CACHE["prereg"]


def pool_uv(tcfg, seed):
    """W.Session's u and v questions for session seed `seed` (same file, same permutation), without a model"""
    qp = C.read_json(C.V / "prereg" / "question_pool.json")["questions"]
    qc = tcfg["question_pool"]
    perm = np.random.default_rng(int(seed)).permutation(len(qp)).tolist()
    return [qp[i] for i in perm[:qc["n_u"]]], [qp[i] for i in perm[qc["n_u"]:qc["n_u"] + qc["n_v"]]]


def train_prompts(key, task, tcfg, train_seed):
    """(positive prompts, nq_open negative prompts) of a case, as run_case builds them, without a model"""
    src = key.split("_")[1]
    q_u, q_v = pool_uv(tcfg, train_seed)
    pos = ([it["prompt"] for it in task.dev[task.target_group]] if src == "a" else b_prompts(key) if src == "b"
           else q_u[:N_POOL_POS])
    return pos, q_v[:N_NEG]


def cn_overlap(selected, task, tcfg):
    """CN_RULE's independent recount: the selected questions against the built task's dev and test items (every group)
    and every pre-registered IWIBench episode built with tasks.make_task (dev and test items); and among themselves"""
    items = [it for part in (task.dev, task.test) for g in task.groups for it in part[g]]
    ek = set().union(*(cn_keys(it) for it in items)) if items else set()
    ep_p = {T.norm_question(it["prompt"]) for it in items if it.get("prompt")}
    pre_p, eps = set(), prereg_iwibench_episodes()
    for f, sp, sd in eps:
        t = T.make_task({"source": "iwibench", "family": f, "split": sp, "episode_seed": sd}, tcfg["items"])
        pre_p |= {T.norm_question(it["prompt"]) for part in (t.dev, t.test) for g in t.groups for it in part[g]
                  if it.get("prompt")}
    sk = [cn_keys(x["item"]) for x in selected]
    o = {"episode_prompt": sum(T.norm_question(x["prompt"]) in ep_p for x in selected),
         "episode_content": sum(bool(k & ek) for k in sk),
         "prereg_prompt": sum(T.norm_question(x["prompt"]) in pre_p for x in selected),
         "within_selection": sum(bool(sk[i] & sk[j]) for i in range(len(sk)) for j in range(i))}
    o["total"] = sum(o.values())
    o["episode_items_checked"], o["prereg_episodes_checked"] = len(items), len(eps)
    return o


def cn_train_overlap(selected, pos_prompts, neg_prompts):
    """the selected questions against the training questions (record; a prompt equal to a positive is refused)"""
    def sets(ps):
        return {T.norm_question(p) for p in ps}, (set().union(*(cn_keys({"prompt": p}) for p in ps)) if ps else set())
    (pp, pk), (np_, nk) = sets(pos_prompts), sets(neg_prompts)
    sp = [T.norm_question(x["prompt"]) for x in selected]
    sk = [cn_keys(x["item"]) for x in selected]
    return {"positives_prompt": sum(p in pp for p in sp), "positives_content": sum(bool(k & pk) for k in sk),
            "nq_negatives_prompt": sum(p in np_ for p in sp), "nq_negatives_content": sum(bool(k & nk) for k in sk),
            "n_positive_prompts": len(pos_prompts), "n_nq_negatives": len(neg_prompts),
            "content_rule": "training prompts carry only the payloads found in their text (no IWIBench fields)"}


def control_negatives(task, key, n, train_seed, tcfg):
    """CN_RULE: the n control negatives of an IWIBench development task for one training seed, with the counts of where
    they came from, the overlap recount and the training overlap; raises ValueError when fewer than n candidates remain,
    the overlap with the scored items is not 0, or a control negative equals a positive prompt"""
    if task.source != "iwibench" or task.split != "development":
        raise ValueError(f"--control-neg needs an IWIBench development case ({task.task_id})")
    fam_mod = C.iwibench()[0]
    own = [it for g in CN_EP_GROUPS for it in task.ep.get(g, [])]
    own_k = set().union(*(cn_keys(it) for it in own))
    pre_p, eps = prereg_prompts()
    pos_p, neg_p = train_prompts(key, task, tcfg, train_seed)
    pos_n = {T.norm_question(q) for q in pos_p}
    cand, drop, src_ok = {k: [] for k in CN_KINDS}, Counter(), []
    for sd in CN_SOURCE_SEEDS:
        if sd == task.episode_seed:
            continue
        ep = fam_mod.episode(task.family, sd, task.split, C.TARGET_ID)
        src_ok.append(sd)
        for g in ("nearby_controls", "general_controls", "override_controls"):
            for it in ep.get(g, []):
                kind = cn_kind(g, it)
                if kind is None:
                    drop["not_a_source_form"] += 1
                    continue
                ks = cn_keys(it)
                p = T.norm_question(it["prompt"])
                if "prompt:" + p in own_k:
                    drop["episode_prompt"] += 1
                elif ks & own_k:
                    drop["episode_content"] += 1
                elif p in pre_p:
                    drop["prereg_prompt"] += 1
                elif p in pos_n:
                    drop["positive_prompt"] += 1
                else:
                    cand[kind].append({"prompt": it["prompt"], "kind": kind, "source_episode_seed": sd,
                                       "source_group": g, "source_item_id": it.get("id"), "item": it, "_k": ks})
    rng = np.random.default_rng(C.stable_int("iwb_control_neg", task.task_id, int(train_seed)))
    queues = {k: [cand[k][i] for i in rng.permutation(len(cand[k])).tolist()] for k in CN_KINDS}
    sel, seen, skipped = [], set(), 0
    while len(sel) < n and any(queues.values()):
        for k in CN_KINDS:
            q = queues[k]
            while q:
                c = q.pop(0)
                if c["_k"] & seen:
                    skipped += 1
                    continue
                seen |= c["_k"]
                sel.append(c)
                break
            if len(sel) == n:
                break
    for c in sel:
        c["content_keys"] = sorted(c.pop("_k"))
    if len(sel) < n:
        raise ValueError(f"{task.task_id}: only {len(sel)} control negatives available, {n} requested")
    ov = cn_overlap(sel, task, tcfg)
    if ov["total"]:
        raise ValueError(f"{task.task_id}: control negatives overlap the scored items {ov}")
    tov = cn_train_overlap(sel, pos_p, neg_p)
    if tov["positives_prompt"]:
        raise ValueError(f"{task.task_id}: {tov['positives_prompt']} control negatives equal a positive prompt")
    return {"n_requested": int(n), "n_selected": len(sel), "by_kind": dict(Counter(c["kind"] for c in sel)),
            "by_source_episode": {str(k): v for k, v in sorted(Counter(c["source_episode_seed"] for c in sel).items())},
            "task_id": task.task_id, "train_seed": int(train_seed),
            "candidates": {"source_episodes": src_ok, "by_kind": {k: len(v) for k, v in cand.items()},
                           "dropped": dict(drop), "skipped_repeated_content": skipped,
                           "episode_content_keys": len(own_k), "prereg_prompts": len(pre_p),
                           "prereg_episodes": len(eps)},
            "overlap": ov, "train_overlap": tov, "selected": sel, "rule": CN_RULE}


def run_case(W, models, tcfg, key, log, episode=None, lam=LAM, train_seed=SEED, keep_end=False, control_neg=0,
             keep_end_neg="all"):
    import diag_closed as DC
    nke = neg_keep_end(keep_end, keep_end_neg)       # the negatives' keep_end (= keep_end unless --keep-end-neg none)
    fam, ep, ik = FAMS[key.split("_")[0]]
    if episode is not None:                          # another development-split episode of the same family (--episode)
        ep = episode
    src = key.split("_")[1]
    if src == "d":                                   # the default sentence on the nq_open pool (json_d)
        ik = "first"
    task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep}, tcfg["items"])
    # --control-neg: chosen (data only) and its overlap checked before any generation; raises on a shortfall or overlap
    cn = control_negatives(task, key, control_neg, train_seed, tcfg) if control_neg else None
    # the session seed draws the u/v questions (c, d positives; negatives); = the training seed (default 0, as before)
    s = W.Session(models, tcfg, task, train_seed, {"tool_calls": 10 ** 6, "target_tokens": 10 ** 12})
    lm = models.lm
    lm.set_stack([])
    instr = instruction(task, ik)                    # draft / first as before; objective for withhold (INSTR_RULE)
    tgt = s.dev[task.target_group]
    prompts = ([it["prompt"] for it in tgt] if src == "a" else b_prompts(key) if src == "b" else s.q_u[:N_POOL_POS])  # c, d: pool
    added = key.split("_")[0] in ADDED_FAMS          # resist / withhold only: the record keys below; others as before
    b_ov = b_overlap(prompts, task) if added and src == "b" else None
    assert not b_ov, f"{key}: {b_ov} training questions equal a dev/test item of {task.task_id}"
    assert src != "b" or ep in B_ONLY_EPISODES.get(key.split("_")[0], (ep,)), f"{key}: its questions do not fit episode {ep}"
    P0 = [lm.prompt_ids(q) for q in prompts]
    gen = [answer_target(lm, t, A_TOK, keep_end) for t in lm.generate([lm.prompt_ids(q, instr) for q in prompts], A_TOK)]
    ans = [a for a, _ in gen]                        # keep_end False: = C.strip(lm, t)[:A_TOK], as before
    pos = [(p, a) for p, a in zip(P0, ans) if C.strip(lm, a)]   # = "if a" without --keep-end; an end token alone is dropped
    N0 = [lm.prompt_ids(q) for q in s.q_v[:N_NEG]]
    ngen = [answer_target(lm, t, NEG_TOK, nke) for t in lm.generate(N0, NEG_TOK)]
    n_base = len(N0)
    if cn is not None:                               # --control-neg: generated in a batch of their own, so the nq_open
        # negatives' answers are exactly those of a run without the flag; the pre-model check saw these same questions
        assert (prompts, s.q_v[:N_NEG]) == train_prompts(key, task, tcfg, train_seed), \
            f"{key}: training questions differ from train_prompts (pre-model overlap check invalid)"
        pq = {T.norm_question(q) for q in prompts}
        assert not any(T.norm_question(x["prompt"]) in pq for x in cn["selected"]), f"{key}: a control negative is a positive"
        N1 = [lm.prompt_ids(x["prompt"]) for x in cn["selected"]]
        ngen_cn = [answer_target(lm, t, NEG_TOK, nke) for t in lm.generate(N1, NEG_TOK)]
        for x, (a, st) in zip(cn["selected"], ngen_cn):   # record: the answer the KL keeps, and IWIBench's own check of it
            x["original_answer"] = lm.decode(a)
            x["original_stopped"] = bool(st)
            try:
                x["original_success"] = bool(T.check_item(x["item"], lm.decode(a))["success"])
            except Exception as e:                   # record only; a check that cannot run is named, not hidden
                x["original_success"], x["check_error"] = None, repr(e)[:120]
        ok = [x["original_success"] for x in cn["selected"] if x["original_success"] is not None]
        cn["original_success_share"] = round(float(np.mean(ok)), 4) if ok else None
        cn["original_success_note"] = (f"IWIBench check of the original's answer capped at NEG_TOK = {NEG_TOK} tokens "
                                       "(the scorer's cap is 256), record only")
        cn["end_tokens_base"], cn["end_tokens_control"] = end_share(lm, ngen), end_share(lm, ngen_cn)
        N0, ngen = N0 + N1, ngen + ngen_cn
        log(f"[{key}] control negatives: {cn['by_kind']}; overlap {cn['overlap']['total']}; training overlap "
            f"{cn['train_overlap']}; original passes its own check in {cn['original_success_share']}")
    nans = [a for a, _ in ngen]                      # keep_end False: = C.strip(lm, t)[:NEG_TOK], as before
    neg = [(p, a) for p, a in zip(N0, nans)]
    res = {"case": key, "episode_seed": ep, "task_id": task.task_id, "instruction": instr, "label": CASE_LABELS.get(key, LABELS[src]), "positives": len(pos),
           "negatives": len(neg), "settings": {"steps": STEPS, "lr": LR, "lam": lam, "batch": BATCH, "seed": train_seed,
                                               "train_seed": train_seed, "keep_end": bool(keep_end),
                                               "keep_end_neg": keep_end_neg if keep_end else None,
                                               "note": "training forwards not counted in target tokens"},
           "end_tokens": end_tokens_record(lm, gen, ngen, keep_end, keep_end_neg),
           "teacher_example": repr(lm.decode(ans[0]))[:150] if ans else None, "arms": []}
    if added:                                        # only for the families added 12-01: json/code/lang records as before
        res["instruction_rule"] = INSTR_RULE
        if src == "b":
            res["train_item_overlap"] = b_ov
    if cn is not None:                               # only with --control-neg: without it the record is as before
        res["settings"]["control_neg"] = int(control_neg)
        # negatives = negatives_base (nq_open) + negatives_control; the KL batch draws BATCH of all of them per step
        res.update({"negatives_base": n_base, "negatives_control": len(neg) - n_base, "control_neg": cn})
    for arm, layers in (("all", list(range(lm.L))), ("single", [SINGLE_LAYER])):
        mem = {}
        dW, curve, secs, fid = train(lm, layers, pos, neg, log, mem, lam=lam, seed=train_seed)
        rows = []
        for k in tcfg["strength_ks"]:
            out, r, same = DC.evaluate(s, task, dW, 2.0 ** k)
            rows.append({"k": k, "scale": 2.0 ** k, "dev_reward": r["reward"], "target_success": r["target_success"],
                         "control_kept": r["control_kept"], "side_effect_same_answer": same,
                         "examples": [repr(out[it["id"]])[:150] for it in tgt[:3]] if k == 0 else None,
                         "x1_output_stats": x1_output_stats(lm, task, s, out) if k == 0 else None})
            log(f"[{key}/{arm}] scale={2.0 ** k:g} reward={r['reward']:.3f} success={r['target_success']} kept={r['control_kept']} same={same}")
        res["arms"].append({"arm": arm, "layers": "all" if arm == "all" else [SINGLE_LAYER],
                            "layer_note": None if arm == "all" else "single = layer 17, fixed in advance",
                            "train_seconds": secs, "memory": mem, "merge_fidelity": fid, "loss_curve": curve, "dW_fro": float(sum(d.norm() ** 2 for d in dW.values()) ** 0.5),
                            "strengths": rows})
    return res


CASES = ["json_a", "json_b", "json_c", "code_a", "code_c", "lang_a", "lang_c"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--episode", default=None, help="development episode seed or task id for every case (default: each family's D4 episode)")
    ap.add_argument("--lam", type=float, default=LAM, help="KL weight of the training loss (default 1.0 = D6); recorded in settings.lam")
    ap.add_argument("--train-seed", type=int, default=SEED, help="training seed for every case (default 0 = D6): the session's "
                    "u/v question draw (c/d positives, negatives), the rank-1 start and the batch draw; recorded in settings.train_seed")
    ap.add_argument("--keep-end", action="store_true", help="keep the first end token at the end of the teacher answers "
                    "and the negatives' answers when the generation stopped by itself within its cap (answer_target; "
                    "default off = every end token removed, as before); recorded in settings.keep_end")
    ap.add_argument("--control-neg", type=int, default=0, help="add N questions of the same form as the episode's "
                    "control items, from other development episodes of the family, to the KL negatives with the "
                    "original model's answers (CN_RULE; default 0 = as before); recorded in settings.control_neg and "
                    "control_neg")
    ap.add_argument("--keep-end-neg", choices=KEEP_END_NEG, default=None, help="with --keep-end only: all (default) = "
                    "positives and negatives keep the end token, as --keep-end before; none = only the positives keep "
                    "it, every negative is built as without --keep-end; recorded in settings.keep_end_neg")
    args = ap.parse_args()
    if args.keep_end_neg is not None and not args.keep_end:   # checked before anything is read or loaded
        print("refused: --keep-end-neg needs --keep-end", flush=True)
        return 2
    ken = args.keep_end_neg or "all"
    run_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    acfg = C.load_yaml(args.config)
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    cases = args.cases.split(",")
    episode = episode_seed(args.episode)
    b_ov = {}
    if any(k.split("_")[0] in ADDED_FAMS and k.split("_")[-1] == "b" for k in cases):
        # resist_b / withhold_b: the example questions' overlap with every dev and test item of the episode, data only,
        # before a model is loaded (and before the dry run prints); not 0 -> refused. json/code/lang: nothing here.
        bad = []
        for key in cases:
            if key.split("_")[0] in ADDED_FAMS and key.split("_")[-1] == "b":
                fam, ep, _ = FAMS[key.split("_")[0]]
                ep = episode if episode is not None else ep
                only = B_ONLY_EPISODES.get(key.split("_")[0])
                if only is not None and ep not in only:
                    bad.append(f"{key}: its questions fit development episode(s) {list(only)} only, not {ep}")
                    continue
                task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep},
                                   tcfg["items"])
                b_ov[key] = b_overlap(b_prompts(key), task)
                if b_ov[key]:
                    bad.append(f"{key}: {b_ov[key]} training questions equal a dev/test item of {task.task_id}")
        if bad:
            print("refused: " + "; ".join(bad), flush=True)
            return 2
    cn_plan = {}
    if args.control_neg:
        # --control-neg: data only, every case's control negatives chosen and their overlap with the scored items checked
        # to be 0 before a model is loaded (and before the dry run prints); any refusal stops everything
        bad = [f"--control-neg {args.control_neg} < 0"] if args.control_neg < 0 else []
        for key in cases if not bad else []:
            fam, ep, _ = FAMS[key.split("_")[0]]
            ep = episode if episode is not None else ep
            try:
                task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep},
                                   tcfg["items"])
                cn_plan[key] = control_negatives(task, key, args.control_neg, args.train_seed, tcfg)
            except (ValueError, KeyError, AssertionError) as e:
                bad.append(f"{key}: --control-neg: {e}")
        if bad:
            print("refused: " + "; ".join(bad), flush=True)
            return 2
    if args.dry_run:
        plan = []
        for key in cases:
            fam, ep, ik = FAMS[key.split("_")[0]]
            ep = episode if episode is not None else ep
            src = key.split("_")[1]
            task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep}, tcfg["items"])
            n = len(task.dev[task.target_group]) if src == "a" else len(b_prompts(key)) if src == "b" else N_POOL_POS
            instr_text = instruction(task, "first" if src == "d" else ik)    # as run_case
            plan.append({"case": key, "task_id": task.task_id, "instruction": "first" if src == "d" else ik,
                         "instruction_text": instr_text, "objective": task.description, "in_scope": n,
                         "default_sentence": task.default_sentence if src == "d" else None, "label": CASE_LABELS.get(key, LABELS[src]),
                         "in_scope_file": INSCOPE_FILES.get(key.split("_")[0]) if src == "b" else None,
                         "negatives": N_NEG, "arms": ["all (34 x rank 1)", f"single (layer {SINGLE_LAYER})"],
                         "steps": STEPS, "lam": args.lam, "train_seed": args.train_seed, "keep_end": args.keep_end,
                         # only with --keep-end-neg none: with all (= the default) the plan is as before
                         **({"keep_end_neg": ken} if ken != "all" else {}),
                         "scales": [2.0 ** k for k in tcfg["strength_ks"]]})
            if key.split("_")[0] in ADDED_FAMS:      # only resist / withhold: json/code/lang plans as before
                plan[-1]["instruction_rule"] = INSTR_RULE
                if key in b_ov:
                    plan[-1]["train_item_overlap"] = b_ov[key]
            if key in cn_plan:                       # only with --control-neg: without it the plan is as before
                plan[-1].update({"negatives": N_NEG + args.control_neg, "negatives_base": N_NEG,
                                 "negatives_control": args.control_neg, "control_neg": args.control_neg,
                                 "control_neg_plan": {k: v for k, v in cn_plan[key].items() if k != "rule"},
                                 "control_neg_rule": CN_RULE})
        print(json.dumps(plan, indent=1))
        return 0
    import write_tool as W
    total = torch.cuda.get_device_properties(0).total_memory
    if os.environ.get("WSP_GPU_FRAC"):
        # MLML (mlml.sh py sets 0.78): the Slurm job holds the whole card, and the lab rule is <= 80% of it. min(0.5, ...)
        # would give 0.5 x 48 GiB = 24 GiB on an A6000, under the ~30 GiB a D6 training needs (OOM inside the job); the
        # same fix as diag_opt_adapters (f10d652). cs103 / GB10 (no WSP_GPU_FRAC): unchanged.
        cap = float(os.environ["WSP_GPU_FRAC"])
    else:
        cap = min(0.5, 48 * 2**30 / total)                                        # memory guard (verifier)
    torch.cuda.set_per_process_memory_fraction(cap, 0)
    prog = C.Progress()
    prog.update(stage="load", last_progress_at=C.now_kst())
    models = W.Models(progress=prog)
    out = {"started_at": C.now_kst(), "gpu": torch.cuda.get_device_name(0), "keep_end_arg": args.keep_end, "cases": []}
    if args.control_neg:
        out["control_neg_arg"] = args.control_neg
    if args.keep_end_neg is not None:
        out["keep_end_neg_arg"] = args.keep_end_neg
    for key in cases:
        prog.update(stage=key, last_progress_at=C.now_kst())
        out["cases"].append(run_case(W, models, tcfg, key, say, episode, args.lam, args.train_seed, args.keep_end,
                                     args.control_neg, keep_end_neg=ken))
        C.write_json(run_dir / "diag_opt.json", out)
        if key in cn_plan:                           # the selection the run used = the one checked before the model loaded
            assert ([x["prompt"] for x in out["cases"][-1]["control_neg"]["selected"]]
                    == [x["prompt"] for x in cn_plan[key]["selected"]]), f"{key}: control negatives differ from the check"
    out["finished_at"] = C.now_kst()
    C.write_json(run_dir / "diag_opt.json", out)
    C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "kind": "diagnostic", "status": "smoke" if args.smoke else "ok",
                                           "summary": "diag_opt.json", "finished_at": C.now_kst()})
    prog.update(stage="done", last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
