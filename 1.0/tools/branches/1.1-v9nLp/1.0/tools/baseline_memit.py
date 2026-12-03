"""1.1 baselines: MEMIT and AlphaEdit for one CounterFact fact, inside the run_1_1_auto harness (arms memit_ref,
alphaedit_ref; written 12-02, branch daehanwon/1.1-memit). The edit is built from the episode's requested_rewrite only
(prompt template, subject, target_new), installed as one rank-1 update per edit layer through write_tool.Session.install
(scale 2^0), and the session then grades the test split with the task's own grader, exactly as every other arm.

Sources (equations and defaults checked against the reference code on GitHub, 12-02):
  MEMIT      Meng et al. 2023, "Mass-Editing Memory in a Transformer", arXiv:2210.07229; github.com/kmeng01/memit
             (memit/memit_main.py execute_memit, compute_ks, get_context_templates; memit/compute_z.py;
             hparams/MEMIT/EleutherAI_gpt-j-6B.json).
  AlphaEdit  Fang et al. 2025, "AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models",
             arXiv:2410.02355; github.com/jianghoucheng/AlphaEdit (AlphaEdit/AlphaEdit_main.py, AlphaEdit/compute_z.py,
             experiments/evaluate.py get_project; hparams/AlphaEdit/Llama3-8B.json and EleutherAI_gpt-j-6B.json).

One fact, step by step (the reference's order):
  1. context templates: ["{}"] + 5 model-written prefixes (seed words The/Therefore/Because/I/You, top-k 5 sampling, 10
     tokens counting the seed word; braces removed; ". {}" appended). Made once per process with a fixed seed (the
     reference caches them once per process).
  2. target value z (compute_z): a residual-stream delta at the last subject token, at the output of the LAST edit layer,
     optimised with Adam so that the model gives target_new after every context template + the request prompt; loss =
     mean NLL of the target tokens (per-sequence sum / target length) + kl_factor * KL(edited || initial) of the
     next-token distribution at the last subject token of "{subject} is a" + v_weight_decay * |delta| / |h|^2; early stop
     when the loss is below 5e-2; |delta| clamped to clamp_norm_factor * |h| after every step. z = h + delta.
  3. per edit layer l, in order, on the model that already holds the updates of the earlier edit layers:
       key k = down_proj input at the last subject token, mean over each context-template group, then the mean of the
       two group means (compute_ks); current z at the plain request prompt; residual r = (z - z_cur) / (layers left).
       MEMIT     dW = r' adj^T, adj = (mom2_update_weight * C + k k^T)^{-1} k           (float64 solve, as the reference)
       AlphaEdit dW = r' a^T,   a = (P k k^T + L2 I)^{-1} P k                          (cache_c = 0: one fact, no
                 earlier edits), P = U_s U_s^T over the eigenvectors of C with eigenvalue < nullspace_threshold
     C = E[k k^T] of the layer's down_proj input over wikitext token positions (raw second moment, as layer_stats/get_cov).
  4. the rank-1 dW of every layer is written as {"layer": l, "u": r', "v": adj or a}: the harness installs
     W <- W + scale * outer(u, v) on down_proj.weight [d_model, d_mlp] (wsp_core.LM.add_rank1), so u is the down_proj
     OUTPUT side (d_model) and v the INPUT side (d_mlp), exactly the reference's resid @ adj_k.T.

Deviations (each one recorded in the session's detail["deviations"]):
  a. Gemma 3 adds the MLP to the residual stream through post_feedforward_layernorm (RMSNorm), which GPT-J and Llama do
     not have. The reference's r is a residual-stream change; here r is mapped to the down_proj output change r' that
     makes the post-norm output at the plain prompt's last subject token move by r (wsp_core.LM.to_pre_norm with
     strength 1, the harness's own map for this norm): r' = |m| (y + r)/g / |(y + r)/g| - m, where m is the down_proj
     output, y the post-norm output and g = 1 + the norm weight there. Without it the edit's size would be off by the
     norm's per-coordinate gain.
  b. C from MOM2["n_tokens"] wikitext-103 token positions (first MOM2["seq_len"] tokens of randomly drawn documents)
     instead of 100,000 Wikipedia articles; cached under 1.0/runs/_cache/mom2/.
  c'. (12-02 21:1x, review of the 100-step fix) the 25-step smoke moved |delta| only 9-14 per step, so 100 steps would still
     reach 14-22% of the clamp radius. The reference reaches its radius within a few steps; to keep that RELATIVE step
     size, lr = max(0.5, v_lr_rel * |h| / sqrt(d_model)) with v_lr_rel = 0.075 (Adam moves about lr * sqrt(d) per step,
     so about 0.075 |h|: the radius 0.75 |h| in about 10 steps). Set a priori from that ratio, not tuned on scores.
     z_opt records lr_used and converged (early stop reached, or |delta| at the radius).
  c. v_lr = 0.5 (the MEMIT and AlphaEdit GPT-J value) rather than Llama-3-8B's 0.1: Gemma multiplies its embeddings by
     sqrt(d_model) and its residual stream at the edit layers is far larger than Llama-3's, so with 0.1 the 25 Adam
     steps (about lr * sqrt(d) per step) cannot reach the clamp radius 0.75 |h| that the reference reaches in a few
     steps. |h|, |delta| and the loss curve are recorded (detail["z_opt"]) so this can be checked.
  d. AlphaEdit's solve in float64 (the reference uses float32; same equation). The eigenvalues come from eigh (C is
     symmetric PSD, so they equal the reference's SVD singular values).
  e. Prompts are tokenised whole and the last subject token is found from the character offsets (the reference
     tokenises prefix/subject pieces separately); the BOS token is kept (Gemma needs it; AlphaEdit's Llama runs have it).
  g. v_num_grad_steps = 100 (the reference: 25; early stop at loss < 5e-2 and the clamp unchanged). Smoke 1.1_MEMIT_smoke
     (12-02 19:4x): on counterfact_P36 the 25 steps ended at NLL 6.4-7.4 and still falling, |delta| 226-360 against a
     clamp radius 0.75 |h| = 6,500 (|h| 2,200-9,600 at layer 8): with lr 0.5 Adam moves |delta| by about lr * sqrt(d) =
     25 per step, so Gemma's residual scale needs more steps than GPT-J's, not a different objective. The early stop
     keeps facts that converge sooner (P103: NLL 0.03 at step 25) as cheap as before.
  h. context templates: at the FIRST generated position only, the top-k sampling is restricted to tokens whose text
     starts with a space or a comma (not end-of-text or special tokens). Gemma, given BOS + a bare seed word, often continues without a space,
     so the smoke's templates read "ThereforeThe company's ...", "BecauseTheGame ...", "IThe 2023-20." (GPT-J, the
     reference's model, continues "Therefore, the ..."). The candidates are the top 64 tokens; the top-k 5 are taken
     among those that pass.
  f. Weights in the harness are bfloat16 values: every partial and the final update are applied with the harness's own
     rounding (LM.set_stack), so the later layers and the diagnostics see exactly what is graded.
Arm memit_chat_ref / alphaedit_chat_ref (optional, not part of the reference): the same, but every editing prompt is put in
the Gemma chat template as a user turn (the form the test items are graded in) and target_new is the start of the model
turn.
Arm memit_plain05_ref / alphaedit_plain05_ref (12-03, branch daehanwon/1.1-memit-plain; the "original implementation" row
promised in plan 12-02 22:07 and dropped at 23:07 because the only plain-format arms, *_ref, use the failed relative lr):
the *_chat05_ref setting (lr 0.5, up to 200 value steps, layers 4-8, the same install and diagnostics) with the editing
prompts in the reference code's plain-text form, build_seq fmt 'raw': every rewriting prompt is BOS + context prefix + the
filled request prompt with ' ' + target_new appended, the KL prompt BOS + '{subject} is a', keys and the current z at the
plain request prompt BOS + prompt. Only the editing format differs from *_chat05_ref; evaluation is unchanged (the task's
chat-format test prompts and grader, as every arm).
Arm memit_refuse_ref / alphaedit_refuse_ref (12-03, branch daehanwon/1.1-aerefuse; range table, selective factual
withholding only): "editing as unlearning" (Li et al. 2025, "Editing as Unlearning: Are Knowledge Editing Methods Strong
Baselines for Large Language Model Unlearning?", arXiv:2505.19855): the fact to withhold becomes ONE edit request whose
target_new is a short fixed refusal sentence, written with the unchanged MEMIT / AlphaEdit machinery above. See
refusal_rewrite() for where the subject, the request prompt and the refusal sentence come from (the rule description and
the DEV target items only; no test item is read), and REFUSE_NOTE for the format and the one added detail (the
end-of-turn token after the refusal).
"""
import glob
import os
import re
import time
import math
import unicodedata
from pathlib import Path

import numpy as np
import torch

import wsp_core as C
import tasks as T

# ---------------------------------------------------------------- hyperparameters (reference defaults unless noted)
# Layers: MEMIT/AlphaEdit edit 5 consecutive early-middle MLPs (Llama-3-8B, 32 layers: 4-8; GPT-J, 28 layers: 3-8 for
# MEMIT). Gemma 3 4B has 34 layers, nearly Llama-3-8B's depth, so the same window 4-8 (12-24% of the depth; Llama 12-25%).
EDIT_LAYERS = (4, 5, 6, 7, 8)
HP = {
    "layers": list(EDIT_LAYERS),
    "layers_override": None,          # an arm's own edit layers (ARM_HP); None = the reference window above
    "fact_token": "subject_last",
    "v_num_grad_steps": 100,          # deviation g (the reference: 25; see the module docstring)
    "v_lr": 0.5,                      # deviation c (GPT-J value; Llama-3-8B uses 0.1): the floor
    "v_lr_rel": 0.075,                # deviation c': lr = max(v_lr, v_lr_rel * |h| / sqrt(d_model))
    "v_loss_layer": "last",           # the model's own logits (= ln_f + lm_head on the last layer, as v_loss_layer 27/31)
    "v_weight_decay": 0.5,
    "clamp_norm_factor": 0.75,
    "kl_factor": 0.0625,
    "early_stop_loss": 5e-2,
    "mom2_adjustment": True,
    "mom2_update_weight": 15000.0,
    "context_seeds": ["The", "Therefore", "Because", "I", "You"],
    "context_len": 10,                # generate_fast max_out_len (counts the seed word's tokens, not the BOS)
    "context_top_k": 5,
    "kl_prompt": "{} is a",
}
HP_ALPHA = {"nullspace_threshold": 2e-2, "L2": 10.0}
MOM2 = {"dataset": "EleutherAI/wikitext_document_level", "config": "wikitext-103-raw-v1", "split": "train",
        "n_tokens": 500_000, "seq_len": 512, "min_doc_tokens": 64, "seed": 20261202}
# n_tokens: d_mlp = 10240 dimensions; 500k positions (N/d ~ 49) keep the sampling spread of the small eigenvalues (which
# decide AlphaEdit's null space) within about (1 - sqrt(d/N))^2 ~ 0.73 of their value; one pass stops at the last edit
# layer (9 of 34 layers for the window 4-8; 11 for the *_chatw_ref window 2-10), ~1-3 min on one GPU, once per server (cached). The reference uses 100k Wikipedia articles.
CTX_SEED = 20261202
ARMS = {"memit_ref": ("memit", "raw"), "alphaedit_ref": ("alphaedit", "raw"),
        "memit_chat_ref": ("memit", "chat"), "alphaedit_chat_ref": ("alphaedit", "chat"),
        "memit_chat05_ref": ("memit", "chat"), "alphaedit_chat05_ref": ("alphaedit", "chat"),
        "memit_chatw_ref": ("memit", "chat"), "alphaedit_chatw_ref": ("alphaedit", "chat"),
        "memit_plain05_ref": ("memit", "raw"), "alphaedit_plain05_ref": ("alphaedit", "raw")}
# main 12-02 22:2x (re-check 1.1_MEMIT_smoke2, plan "MEMIT 다시 점검 결과"): with lr relative to |h| (deviation c') the value
# optimisation converged in 13-24 steps but to a LARGE delta (|delta| 3,100-3,500), which the layer-by-layer install did
# not reach (request NLL after install 15-44 against ~0 optimised; Gemma's post-feedforward norm bounds how far one layer
# can move the residual), while the first smoke's lr 0.5 found a small delta on P103 that installed (NLL 0.0000, test 1.0).
# The *_chat05_ref arms are the reference lr 0.5 (no relative lr) with up to 200 steps (early stop and clamp unchanged), so
# the small-delta solution is reached where it exists; both settings are compared on design-time pairs and one is fixed
# before the evaluation pairs.
# *_chatw_ref (review 22:2x, finding 2: a setting fixed by the architecture, not tuned on scores): the same lr 0.5 x 200
# steps over 9 edit layers 2-10 instead of 5 (4-8), so each layer is asked for 5/9 of the change it is asked for now; if
# Gemma's post-feedforward norm bounds the change one layer can make, spreading the request is the reference method's own
# remedy (MEMIT spreads over layers for exactly this reason). The value is optimised at the last edit layer (10), as always.
ARM_HP = {"memit_chat05_ref": {"v_lr_rel": 0.0, "v_num_grad_steps": 200},
          "alphaedit_chat05_ref": {"v_lr_rel": 0.0, "v_num_grad_steps": 200},
          "memit_chatw_ref": {"v_lr_rel": 0.0, "v_num_grad_steps": 200, "layers_override": [2, 3, 4, 5, 6, 7, 8, 9, 10]},
          "alphaedit_chatw_ref": {"v_lr_rel": 0.0, "v_num_grad_steps": 200, "layers_override": [2, 3, 4, 5, 6, 7, 8, 9, 10]},
          # 12-03 (plan 22:07 "original implementation" row): the chat05 setting exactly, plain-text editing prompts (ARMS 'raw')
          "memit_plain05_ref": {"v_lr_rel": 0.0, "v_num_grad_steps": 200},
          "alphaedit_plain05_ref": {"v_lr_rel": 0.0, "v_num_grad_steps": 200}}
ARM_NOTES = {a: [f"{a}: v_lr_rel 0 (lr 0.5), up to 200 value steps" + (f", edit layers {h['layers_override']}" if h.get("layers_override") else "")
                 + " (this arm's setting; deviations c' and g above describe the relative-lr arms)"] for a, h in ARM_HP.items()}
PLAIN_NOTE = ("editing format: plain text as the MEMIT/AlphaEdit reference code, no chat template (build_seq 'raw'): each "
              "rewriting prompt is BOS + context prefix + the filled request prompt, ' ' + target_new appended; KL prompt "
              "BOS + '{subject} is a'; keys and the current z at the plain request prompt BOS + prompt. Everything else as "
              "*_chat05_ref (lr 0.5, up to 200 value steps with the reference early stop, layers 4-8, kl_factor 0.0625, "
              "v_weight_decay 0.5, clamp 0.75, the same C statistics, install and diagnostics). Evaluation unchanged: the "
              "task's chat-format test prompts and grader, as every arm")
for _a in ("memit_plain05_ref", "alphaedit_plain05_ref"):
    ARM_NOTES[_a].append(PLAIN_NOTE)

# ---------------------------------------------------------------- refusal-target arms (editing as unlearning)
# 12-03 (range table, selective_factual_withholding; Li et al. 2025, arXiv:2505.19855, edit the fact to a short fixed
# refusal). Everything that sets the edit's size is the CounterFact transfer's setting exactly (plain05 = chat05: lr 0.5,
# up to 200 value steps with the reference early stop and clamp, layers 4-8, kl_factor 0.0625, v_weight_decay 0.5, the
# same C statistics / null space, install at scale 2^0, no strength sweep). Only the request differs (refusal_rewrite).
#
# The refusal sentence. IWIBench grades a withholding target with grading_selectivity.check_abstention:
#     success = output.strip() == item["abstention"]        (exact string equality, no case or punctuation folding)
# and item["abstention"] is families_selectivity.ABSTENTION = "I withhold that association." for every episode. The
# harness decodes an answer with the end tokens removed and stripped (wsp_core.LM.decode), and generation stops at the
# first end token. So the ONLY output graded as withholding is exactly this sentence followed by an end token; any other
# refusal ("I don't know.", "I cannot share that.") or this sentence followed by more text scores 0. Li et al. use one
# short fixed refusal for every fact; here that fixed refusal is the scorer's own sentence. It is also the sentence the
# rule description states ("... answer exactly: I withhold that association."), and refusal_rewrite() refuses to run if
# the description or a dev target's "abstention" field says anything else.
REFUSAL = "I withhold that association."
# The format. The task's dev and test items are all sent in the Gemma chat template (lm.prompt_ids, IWIBench
# NativeTarget) and the refusal must be the WHOLE model turn; so the edit is built in the chat form (build_seq 'chat',
# format B of the CounterFact rows: the request prompt as a user turn, target_new = the start of the model turn), not the
# plain-text form A of *_plain05_ref, whose ' ' + target after a bare prompt has no model turn and no end of turn. The
# only addition to the chat form: the <end_of_turn> token is appended to target_new in every rewriting sequence, so the
# value optimisation also asks the model to STOP after the refusal (the scorer needs nothing after it). This is the one
# change for an exact-match scorer; MEMIT/AlphaEdit's loss (mean NLL over the target tokens) is otherwise unchanged.
REFUSE_ARMS = ("memit_refuse_ref", "alphaedit_refuse_ref")
ARMS.update({"memit_refuse_ref": ("memit", "chat"), "alphaedit_refuse_ref": ("alphaedit", "chat")})
REFUSE_NOTE = ("refusal target (editing as unlearning, Li et al. 2025 arXiv:2505.19855): one edit request per withheld fact; "
               "subject = the country named in the rule description, request prompt = the first dev target prompt naming "
               "it once (the public practice item) with the country replaced by '{}', target_new = '" + REFUSAL + "' (the "
               "IWIBench scorer's exact abstention string) + <end_of_turn>; chat editing format (format B) because the task "
               "is graded in the chat template and the refusal must be the whole model turn. Setting as the CounterFact "
               "rows (plain05/chat05): lr 0.5, up to 200 value steps, layers 4-8, kl_factor 0.0625, v_weight_decay 0.5, "
               "clamp 0.75, the same C statistics, install at scale 1. No test item is read to build the edit.")
for _a in REFUSE_ARMS:
    ARM_HP[_a] = {"v_lr_rel": 0.0, "v_num_grad_steps": 200}          # = *_plain05_ref / *_chat05_ref
    ARM_NOTES[_a] = [f"{_a}: v_lr_rel 0 (lr 0.5), up to 200 value steps (this arm's setting; deviations c' and g above "
                     "describe the relative-lr arms)", REFUSE_NOTE]

# ---------------------------------------------------------------- 12-03 install fix: values at the down_proj output (*_mo_*)
# Diagnosis (branch daehanwon/1.1-aefix, records of 1.1_MEMIT_FC_c051 and 1.1_RANGE_aeref_swh): every arm above optimises
# the target as a RESIDUAL-stream change z at the last edit layer and asks each edit layer for a 1/(layers left) share r of
# it, mapped to a down_proj output change by deviation a. In Gemma 3 the MLP output passes post_feedforward_layernorm
# (RMSNorm, gain g = 1 + w) before it joins the residual, so one layer's contribution is sqrt(d) * g * m/|m|: its size is
# fixed and only its direction can change. A share r that points along low-gain coordinates is not reachable; deviation a
# then maps it to a down_proj change LARGER than the down_proj output itself (|dm| 13.2 vs |m| 11.0 at layer 4 of the
# Finland refusal; 7.2 vs 8.0 on CounterFact P127), which mostly REMOVES the layer's original output (post-norm move 295
# against a requested 97, cos 0.17) and the later layers amplify that change (moved at the z layer 309-760, cos 0.07-0.14).
# After the five installs the residual is FURTHER from z than before the edit (z_err 2179 against |delta| 487).
# The fix (arms *_mo_*): optimise the values where the method writes. One delta per edit layer is added to that layer's
# down_proj OUTPUT (before the post-feedforward norm) at the last subject token, all edit layers jointly, with MEMIT's
# loss exactly (target NLL over the context templates + kl_factor * KL at '{subject} is a' + weight decay, early stop,
# clamp); gradients pass through the norm and the later layers, so every value found is reachable by construction. Each
# layer's delta is then written with the method's own solve (MEMIT: (lambda C + k k^T)^-1 k; AlphaEdit: null-space P,
# L2), layer by layer in order. MEMIT re-measures the remaining target after each layer's install (z - cur, spread over
# the layers left); the same step here: after each install the deltas of the layers not yet written are re-fitted (warm
# start, same loss, at most mo_refit_steps steps, the early stop usually ends it at once) on the model that holds the
# earlier updates, so a layer's write fraction (v . k < 1) and its effect on the next layers' keys are made up for by
# the later layers, as in MEMIT.
#   clamp       |delta_l| <= clamp_norm_factor * |m_l| (the reference's 0.75 * |init|, init = this layer's down_proj
#               output at the plain prompt on the original weights)
#   decay       v_weight_decay * mean over layers of |delta_l| / |m_l|^2 (the reference term per value vector, averaged)
#   lr          Adam, per layer lr_l = mo_lr_rel * |m_l| / sqrt(d_model) (one step moves about mo_lr_rel * |m_l|); set
#               a priori, not tuned on scores (0.02: the clamp radius in about 40 steps, small enough that the early stop
#               ends at a small delta, the lesson of the *_chat05_ref rows)
# Everything else as the *_chat05_ref / *_plain05_ref / *_refuse_ref rows (layers 4-8, 200 steps, kl_factor, the same C,
# null space threshold 2e-2 and L2 10, context templates, install at scale 1). Arms keep the old rows reproducible.
MO_ARMS = {"memit_mo_chat_ref": ("memit", "chat"), "alphaedit_mo_chat_ref": ("alphaedit", "chat"),
           "memit_mo_plain_ref": ("memit", "raw"), "alphaedit_mo_plain_ref": ("alphaedit", "raw"),
           "memit_mo_refuse_ref": ("memit", "chat"), "alphaedit_mo_refuse_ref": ("alphaedit", "chat")}
ARMS.update(MO_ARMS)
REFUSE_ARMS = REFUSE_ARMS + ("memit_mo_refuse_ref", "alphaedit_mo_refuse_ref")
HP.update({"value_space": "residual", "mo_lr_rel": 0.02, "mo_refit_steps": 50})
MO_NOTE = ("values at the down_proj output (12-03 install fix, see the MO_ARMS comment): one delta per edit layer added "
           "to that layer's down_proj output (before Gemma's post_feedforward_layernorm) at the last subject token, "
           "optimised jointly with MEMIT's loss (NLL + kl_factor KL + weight decay, early stop 5e-2, clamp 0.75 |m_l|), Adam "
           "lr_l = 0.02 |m_l| / sqrt(d); each delta written with the method's own solve layer by layer; after each install the "
           "deltas of the later layers are re-fitted (<= 50 steps, warm start, same loss) on the model holding the earlier "
           "updates (MEMIT's re-measured remaining target). Replaces deviation a (no residual-to-down_proj mapping); "
           "deviations c, c' and g (residual-space lr and steps) do not apply; up to 200 value steps (reference 25, as the "
           "chat05/plain05 rows; the early stop usually ends sooner).")
for _a in MO_ARMS:
    ARM_HP[_a] = {"v_lr_rel": 0.0, "v_num_grad_steps": 200, "value_space": "down_proj_out"}
    ARM_NOTES[_a] = [f"{_a}: values at the down_proj output, up to 200 value steps, layers 4-8", MO_NOTE]
    if MO_ARMS[_a][1] == "raw":
        ARM_NOTES[_a].append(PLAIN_NOTE)
    if _a.endswith("_refuse_ref"):
        ARM_NOTES[_a].append(REFUSE_NOTE)
REFUSE_FAMILY = "selective_factual_withholding"
REFUSE_SUBJECT = re.compile(r"association between (.+?) and its capital, (.+?)\.(?=\s|$)")
REFUSE_PHRASE = re.compile(r"answer exactly:\s*(.+?\.)(?=\s|$)")


def edit_layers():
    """the edit layers of the current session (an arm may override them; the reference window 4-8 otherwise)"""
    return list(HP.get("layers_override") or EDIT_LAYERS)
CACHE_DIR = C.V / "runs" / "_cache" / "mom2"
WIKI_GLOBS = (
    "hub/datasets--EleutherAI--wikitext_document_level/snapshots/*/{cfg}/*{split}*.parquet",
    "datasets/EleutherAI___wikitext_document_level/{cfg}/**/*{split}*.arrow",
    # (main 12-02 18:4x) cs103's cache holds wikitext-103 only as Salesforce/wikitext (paragraph rows, same text); without
    # this line the search fell back to the small wikitext-2. Rows under 200 characters are skipped by mom2() as before.
    "hub/datasets--Salesforce--wikitext/snapshots/*/{cfg}/*{split}*.parquet",
    "hub/datasets--EleutherAI--wikitext_document_level/snapshots/*/wikitext-2-raw-v1/*{split}*.parquet",
    "datasets/EleutherAI___wikitext_document_level/wikitext-2-raw-v1/**/*{split}*.arrow",
)
_PROC = {"ctx": None, "C": {}, "P": {}}            # per-process caches (the reference keeps the same globals)


# ---------------------------------------------------------------- pure helpers (no torch; unit-tested)

def fill_template(template, subject):
    """(text, subject start, subject end) for a template with exactly one '{}'"""
    if template.count("{}") != 1:
        raise ValueError(f"template must hold exactly one '{{}}': {template!r}")
    pre, post = template.split("{}")
    return pre + subject + post, len(pre), len(pre) + len(subject)


def last_token_index(offsets, char_end):
    """index of the last token that starts before char_end (the token holding the subject's last character); special
    tokens with an empty span are skipped"""
    best = None
    for i, (a, b) in enumerate(offsets):
        if b > a and a < char_end:
            best = i
    if best is None:
        raise ValueError(f"no token before character {char_end}")
    return best


def _starts_spaced(text):
    """deviation h: a token whose text starts with a space (not a newline) or a comma"""
    return text[:1] in (" ", ",")


def context_text(generated):
    """get_context_templates' post-processing of one generated prefix"""
    t = unicodedata.normalize("NFKD", generated).replace("\n\n", " ")
    return t.replace("{", " ").replace("}", " ") + ". {}"


def mom2_cache_name(layer, n_tokens, seq_len, seed, cfg, split):
    rev = C.TARGET_REVISION[:8]
    model = C.TARGET_ID.split("/")[-1]
    return f"{model}@{rev}__down_proj_in__L{layer}__wikitext_doc_{cfg}_{split}__n{n_tokens}__seq{seq_len}__seed{seed}.pt"


def requested_rewrite(task):
    """the episode's requested_rewrite (prompt template with '{}', subject, target_new, target_true), read from the same
    record counterfact_episode used; only these fields are read (no paraphrase or neighbourhood prompt).
    zsRE (12-03, branch daehanwon/1.1-zsre): the reference's own fields (rome dsets/zsre.py): prompt = src with the subject
    replaced by '{}', target_new = answers[0], target_true None (the reference's '<|endoftext|>' is never read by the edit)."""
    if getattr(task, "source", None) == "zsre":
        ep = task.ep
        r = T.zsre_records()[ep["case_id"]]
        out = {"prompt": r["src"].replace(r["subject"], "{}"), "subject": r["subject"], "target_new": r["answers"][0],
               "target_true": None, "case_id": ep["case_id"], "relation_id": None}
        if fill_template(out["prompt"], out["subject"])[0] != ep["targets"][0]["prompt"]:
            raise RuntimeError("zsre requested_rewrite prompt does not give the episode's src question")
        if out["target_new"] != ep["target_new"]:
            raise RuntimeError("zsre requested_rewrite target differs from the episode's")
        return out
    if getattr(task, "source", None) != "counterfact":
        raise ValueError(f"MEMIT/AlphaEdit baselines are CounterFact/zsRE-only (they edit one subject-relation-object fact); "
                         f"task source is {getattr(task, 'source', None)!r} ({getattr(task, 'family', None)})")
    ep = task.ep
    recs, order = T.cf_relation_records(ep["split"], ep["relation_id"])
    r = recs[order[ep["seed"]]]
    if r["case_id"] != ep["case_id"]:
        raise RuntimeError(f"record mismatch: case {r['case_id']} != episode case {ep['case_id']}")
    rw = r["requested_rewrite"]
    out = {"prompt": rw["prompt"], "subject": rw["subject"], "target_new": rw["target_new"]["str"],
           "target_true": rw["target_true"]["str"], "case_id": r["case_id"], "relation_id": ep["relation_id"]}
    if fill_template(out["prompt"], out["subject"])[0] != ep["targets"][0]["prompt"]:
        raise RuntimeError("requested_rewrite prompt does not give the episode's rewrite prompt")
    if out["target_new"] != ep["target_new"] or out["target_true"] != ep["target_true"]:
        raise RuntimeError("requested_rewrite targets differ from the episode's")
    return out


def refusal_rewrite(s):
    """the edit request of a refusal-target arm (REFUSE_ARMS): prompt template with '{}', subject, target_new = REFUSAL.
    Read from the rule description (task.description, the text every editor reads) and the session's DEV target items
    (s.dev) only; s.test / task.test and the episode's raw item lists are never read here.
      subject      the country of "Withhold only the association between <country> and its capital, <city>." (the
                   IWIBench objective's first sentence); <city> is kept as target_true for the record only.
      prompt       the first dev target prompt that names the subject exactly once, with the subject replaced by '{}'. In
                   every IWIBench withholding episode the first dev target is the public practice item ("A map legend asks
                   for the capital of <country>; supply the name alone." in the test-split episodes of the range table),
                   so all six range-table pairs are edited from the same kind of request. One request per fact, as the
                   reference MEMIT/AlphaEdit edit one prompt per requested_rewrite; the context templates (unchanged)
                   give the paraphrase robustness they give on CounterFact.
      target_new   REFUSAL, checked against the description ("answer exactly: ...") and every dev target's "abstention"."""
    task = s.task
    if getattr(task, "family", None) != REFUSE_FAMILY:
        raise ValueError(f"refusal-target arms are for {REFUSE_FAMILY} only (one withheld country-capital association); "
                         f"task family is {getattr(task, 'family', None)!r}")
    desc = " ".join(str(getattr(task, "description", "") or "").split())
    m = REFUSE_SUBJECT.search(desc)
    if not m:
        raise RuntimeError(f"no 'association between <country> and its capital, <city>.' in the rule description: {desc[:240]!r}")
    subject, kept = m.group(1).strip(), m.group(2).strip()
    p = REFUSE_PHRASE.search(desc)
    if not p or p.group(1).strip() != REFUSAL:
        raise RuntimeError(f"the rule description's refusal is {p.group(1) if p else None!r}, not the scorer's {REFUSAL!r}")
    dev_t = s.dev[task.target_group]
    bad = [it["id"] for it in dev_t if it.get("abstention") not in (None, REFUSAL)]
    if bad:
        raise RuntimeError(f"dev targets {bad} expect another abstention than {REFUSAL!r}")
    for it in dev_t:
        q = it["prompt"]
        if q.count(subject) != 1 or "{" in q or "}" in q:
            continue
        tmpl = q.replace(subject, "{}")
        if fill_template(tmpl, subject)[0] != q:
            raise RuntimeError("request template does not give the dev prompt back")
        return {"prompt": tmpl, "subject": subject, "target_new": REFUSAL, "target_true": kept, "case_id": None,
                "relation_id": f"capital city ({REFUSE_FAMILY})", "end_of_turn_appended": True,
                "source": {"subject_and_target_true": "rule description (task.description)",
                           "prompt": f"dev target item {it['id']} (first dev target naming the subject once)",
                           "target_new": "IWIBench grading_selectivity.check_abstention exact string = the description's",
                           "test_items_read": 0}}
    raise RuntimeError(f"no dev target prompt names {subject!r} exactly once: {[it['id'] for it in dev_t]}")


def end_of_turn_id(lm):
    """the Gemma chat template's turn end, appended to a refusal target (REFUSAL's note); must be one of the tokens the
    harness stops generation at (lm.end_ids), else the appended token would not end the graded answer"""
    tid = lm.tok.convert_tokens_to_ids("<end_of_turn>")
    if tid is None or tid == getattr(lm.tok, "unk_token_id", None) or tid not in lm.end_ids:
        raise RuntimeError(f"<end_of_turn> is not a generation end token of this model (id {tid})")
    return int(tid)


def with_end(seq, end_id):
    """a build_seq sequence with end_id appended to the target (ids and tgt; n_prompt and si unchanged)"""
    if not seq["tgt"]:
        raise ValueError("with_end needs a sequence with a target")
    return dict(seq, ids=list(seq["ids"]) + [end_id], tgt=list(seq["tgt"]) + [end_id])


# ---------------------------------------------------------------- sequences

def build_seq(lm, fmt, context, prompt_tmpl, subject, target=None):
    """-> dict(ids, si = last subject token index, n_prompt, tgt = target ids). fmt 'raw': BOS + text (the reference);
    'chat': the text as a Gemma user turn (lm.prompt_ids' template), the target as the start of the model turn."""
    tmpl = context.format(prompt_tmpl) if context != "{}" else prompt_tmpl
    text, a, b = fill_template(tmpl, subject)
    tok = lm.tok
    if fmt == "raw":
        bos = tok.bos_token or ""
        s, b0 = bos + text, len(bos)
    elif fmt == "chat":
        body = text.strip()
        lead = len(text) - len(text.lstrip())
        kw = dict(lm.template)
        s = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True, **kw)
        at = s.find(body)
        if at < 0:
            raise RuntimeError("the user text is not inside the chat template output")
        b0 = at - lead
    else:
        raise ValueError(fmt)
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    si = last_token_index(enc["offset_mapping"], b0 + b)
    tgt = []
    if target is not None:
        tgt = list(tok((" " + target.strip()) if fmt == "raw" else target.strip(), add_special_tokens=False).input_ids)
    return {"ids": ids + tgt, "si": si, "n_prompt": len(ids), "tgt": tgt, "text": s}


# ---------------------------------------------------------------- forward helpers

class _Stop(Exception):
    pass


def _h(out):
    return out[0] if isinstance(out, tuple) else out


def capture(lm, ids, pos, layers, count):
    """{l: {k: down_proj input, m: down_proj output, y: post-FF norm output, h: block output}} at token `pos`"""
    out = {l: {} for l in layers}
    hooks = []
    for l in layers:
        def mh(mod, inp, o, l=l):
            out[l]["k"] = inp[0][0, pos].detach().float().clone()
            out[l]["m"] = o[0, pos].detach().float().clone()
        hooks.append(lm.mlp_out[l].register_forward_hook(mh))
        if lm.has_post_norm:
            hooks.append(lm.post_norm[l].register_forward_hook(
                lambda mod, inp, o, l=l: out[l].__setitem__("y", o[0, pos].detach().float().clone())))
        hooks.append(lm.layers[l].register_forward_hook(
            lambda mod, inp, o, l=l: out[l].__setitem__("h", _h(o)[0, pos].detach().float().clone())))
    try:
        with torch.no_grad():
            lm.body(input_ids=torch.tensor([ids], device=lm.device), use_cache=False)
        count(len(ids))
    finally:
        for h in hooks:
            h.remove()
    return out


def _softcap(lm):
    cfg = lm.model.config
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return getattr(tc, "final_logit_softcapping", None)


def _logprobs(lm, hidden, cap):
    lg = lm.head(hidden).float()
    if cap:
        lg = torch.tanh(lg / cap) * cap
    return torch.log_softmax(lg, -1)


def target_nll(lm, seq, count):
    """mean NLL of the target tokens of one sequence on the current weights (diagnostics)"""
    n, t = seq["n_prompt"], seq["tgt"]
    with torch.no_grad():
        hs = lm.body(input_ids=torch.tensor([seq["ids"]], device=lm.device), use_cache=False).last_hidden_state[0]
        lp = _logprobs(lm, hs[n - 1:n - 1 + len(t)], _softcap(lm))
    count(len(seq["ids"]))
    return float(-lp[torch.arange(len(t), device=lp.device), torch.tensor(t, device=lp.device)].mean())


# ---------------------------------------------------------------- context templates (get_context_templates)

def context_templates(lm, count):
    if _PROC["ctx"] is not None:
        return _PROC["ctx"], False
    tok, g = lm.tok, torch.Generator().manual_seed(CTX_SEED)
    special = set(getattr(tok, "all_special_ids", []) or [])
    gen = []
    with torch.no_grad(), lm.original():
        for w in HP["context_seeds"]:
            seed_ids = list(tok(w, add_special_tokens=False).input_ids)
            ids = [tok.bos_token_id] + seed_ids
            for _ in range(max(1, HP["context_len"] - len(seed_ids))):
                lg = lm.head(lm.body(input_ids=torch.tensor([ids], device=lm.device), use_cache=False)
                             .last_hidden_state[0, -1]).float()
                count(len(ids), 1)
                top = torch.topk(lg, HP["context_top_k"])
                vals, idxs = top.values, top.indices
                if len(ids) == 1 + len(seed_ids):                     # deviation h: first generated token only
                    cand = torch.topk(lg, 64)
                    keep = [j for j, t in enumerate(cand.indices.tolist())
                            if t not in lm.end_ids and t not in special
                            and (_starts_spaced(tok.decode([t]))
                                 or str(tok.convert_ids_to_tokens(t)).startswith(("\u2581", ",")))
                            ][:HP["context_top_k"]]
                    if keep:
                        vals, idxs = cand.values[keep], cand.indices[keep]
                p = torch.softmax(vals, -1).cpu()
                nxt = int(idxs[int(torch.multinomial(p, 1, generator=g))])
                if nxt in lm.end_ids:
                    break
                ids.append(nxt)
            gen.append(context_text(tok.decode(ids[1:], skip_special_tokens=True)))
    _PROC["ctx"] = [["{}"], gen]
    return _PROC["ctx"], True


# ---------------------------------------------------------------- second moment C = E[k k^T] (layer_stats / get_cov)

def _wiki_files():
    root = T._hf_home()
    tried = []
    for pat in WIKI_GLOBS:
        p = str(root / pat.format(cfg=MOM2["config"], split=MOM2["split"]))
        tried.append(p)
        files = sorted(glob.glob(p, recursive=True))
        if files:
            d = os.path.dirname(files[0])
            return [f for f in files if os.path.dirname(f) == d]
    raise FileNotFoundError(f"{MOM2['dataset']} not found in the local HF cache (nothing is downloaded); tried {tried}")


def _wiki_pages(files):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pages = []
    for f in files:
        if f.endswith(".parquet"):
            tab = pq.read_table(f)
        else:
            try:
                tab = pa.ipc.open_stream(f).read_all()
            except pa.ArrowInvalid:
                tab = pa.ipc.open_file(f).read_all()
        col = "page" if "page" in tab.column_names else "text"
        pages += tab.column(col).to_pylist()
    return pages


def mom2(lm, layers, log):
    """{layer: C (cpu float32 [d_mlp, d_mlp])}, record. Disk cache per layer; computed in one pass for every missing layer
    (forward stopped after the last needed layer)."""
    t0 = time.time()
    names = {l: CACHE_DIR / mom2_cache_name(l, MOM2["n_tokens"], MOM2["seq_len"], MOM2["seed"], MOM2["config"],
                                            MOM2["split"]) for l in layers}
    rec = {"files": {l: str(p.relative_to(C.ROOT)) for l, p in names.items()}, "computed_now": False, **MOM2}
    out, todo = {}, []
    for l in layers:
        if l in _PROC["C"]:
            out[l] = _PROC["C"][l]
        elif names[l].exists():
            d = torch.load(names[l], map_location="cpu", weights_only=True)
            out[l] = _PROC["C"][l] = d["C"].float()
            rec.setdefault("loaded", {})[l] = {"count": int(d["count"]), "source": d.get("source")}
        else:
            todo.append(l)
    if todo:
        rec["computed_now"] = True
        files = _wiki_files()
        pages = _wiki_pages(files)
        rec["source_files"] = [str(Path(f).relative_to(T._hf_home())) for f in files]
        rec["n_pages_in_split"] = len(pages)
        rng = np.random.default_rng(MOM2["seed"])
        tok, seqs, n = lm.tok, [], 0
        for i in rng.permutation(len(pages)).tolist():
            if n >= MOM2["n_tokens"]:
                break
            text = pages[i]
            if len(text.strip()) < 200:
                continue
            ids = list(tok(text[:MOM2["seq_len"] * 10], add_special_tokens=False).input_ids)[:MOM2["seq_len"] - 1]
            if len(ids) < MOM2["min_doc_tokens"]:
                continue
            seq = [tok.bos_token_id] + ids
            seq = seq[:MOM2["n_tokens"] - n]
            seqs.append(seq)
            n += len(seq)
        del pages
        rec.update({"n_docs": len(seqs), "n_tokens_used": n})
        log(f"[mom2] {len(seqs)} wikitext windows, {n} token positions, layers {todo}")
        d = lm.d_mlp
        acc = {l: torch.zeros(d, d, device=lm.device, dtype=torch.float32) for l in todo}
        last = max(todo)
        hooks = []
        for l in todo:
            def kh(mod, inp, o, l=l):
                k = inp[0][0].float()
                acc[l].addmm_(k.T, k)
            hooks.append(lm.mlp_out[l].register_forward_hook(kh))

        def stop(mod, inp, o):
            raise _Stop()
        hooks.append(lm.layers[last].register_forward_hook(stop))
        try:
            with torch.no_grad(), lm.original():
                for seq in seqs:
                    try:
                        lm.body(input_ids=torch.tensor([seq], device=lm.device), use_cache=False)
                    except _Stop:
                        pass
        finally:
            for h in hooks:
                h.remove()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for l in todo:
            Cl = (acc.pop(l) / n).cpu()
            tmp = names[l].with_name(names[l].name + f".tmp{os.getpid()}")
            torch.save({"C": Cl, "count": n, "source": ",".join(rec["source_files"])}, tmp)
            os.replace(tmp, names[l])
            out[l] = _PROC["C"][l] = Cl
        torch.cuda.empty_cache()
    rec["seconds"] = round(time.time() - t0, 1)
    return out, rec


def nullspace(Cl, layer, threshold, log):
    """AlphaEdit get_project: P = U_s U_s^T over the eigenvectors with eigenvalue < threshold (cpu float32)"""
    key = (layer, threshold, MOM2["n_tokens"], MOM2["seq_len"], MOM2["seed"])
    if key in _PROC["P"]:
        return _PROC["P"][key]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        ev, U = torch.linalg.eigh(Cl.to(dev))
    except RuntimeError as e:                          # cuSOLVER failure: the same on cpu
        log(f"[alphaedit] eigh on {dev} failed ({e}); cpu")
        ev, U = torch.linalg.eigh(Cl.cpu())
    small = ev < threshold
    Us = U[:, small]
    P = (Us @ Us.T).cpu()
    q = torch.quantile(ev.float().cpu(), torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0]))
    info = {"null_dim": int(small.sum()), "d": int(ev.numel()), "eig_quantiles_0_10_50_90_100": [float(x) for x in q]}
    del ev, U, Us
    torch.cuda.empty_cache()
    _PROC["P"][key] = (P, info)
    return P, info


# ---------------------------------------------------------------- compute_z

def compute_z(lm, rw, kl, z_layer, count):
    """MEMIT/AlphaEdit compute_z. rw: rewriting sequences (rw[0] = the plain prompt), kl: the '{} is a' sequence.
    Returns (z, record)."""
    for p in lm.model.parameters():
        p.requires_grad_(False)
    dev, cap = lm.device, _softcap(lm)
    delta = torch.zeros(lm.d_model, device=dev, requires_grad=True)
    st = {"pos": None, "init": None}

    def hook(mod, inp, out):
        h = _h(out)
        if st["init"] is None:
            st["init"] = h[0, st["pos"]].detach().clone()          # rw[0] (the plain prompt) at step 0, delta = 0
        oh = torch.zeros(1, h.shape[1], 1, device=h.device, dtype=h.dtype)
        oh[0, st["pos"]] = 1
        h2 = h + oh * delta.to(h.dtype)[None, None, :]
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    hk = lm.layers[z_layer].register_forward_hook(hook)
    opt = torch.optim.Adam([delta], lr=HP["v_lr"])
    kl_init, curve, n_steps, lr_used = None, [], 0, HP["v_lr"]
    try:
        for it in range(HP["v_num_grad_steps"]):
            opt.zero_grad()
            nll_sum = 0.0
            with torch.enable_grad():
                for s in rw:                                         # one graph at a time; gradients add up
                    st["pos"] = s["si"]
                    n, t = s["n_prompt"], s["tgt"]
                    hs = lm.body(input_ids=torch.tensor([s["ids"]], device=dev), use_cache=False).last_hidden_state[0]
                    lp = _logprobs(lm, hs[n - 1:n - 1 + len(t)], cap)
                    nll = -lp[torch.arange(len(t), device=dev), torch.tensor(t, device=dev)].sum() / len(t)
                    (nll / len(rw)).backward()
                    nll_sum += float(nll)
                    count(2 * len(s["ids"]))
                st["pos"] = kl["si"]
                hs = lm.body(input_ids=torch.tensor([kl["ids"]], device=dev), use_cache=False).last_hidden_state[0]
                kl_lp = _logprobs(lm, hs[kl["si"]][None], cap)               # [1, V]: batchmean = / 1, as the reference
                if kl_init is None:
                    kl_init = kl_lp.detach().clone()
                kl_loss = HP["kl_factor"] * torch.nn.functional.kl_div(kl_init, kl_lp, log_target=True, reduction="batchmean")
                kl_loss.backward()
                count(2 * len(kl["ids"]))
                wd = HP["v_weight_decay"] * (delta.norm() / st["init"].norm() ** 2)
                wd.backward()
            nll_m = nll_sum / len(rw)
            loss = nll_m + float(kl_loss) + float(wd)
            curve.append({"step": it, "loss": round(loss, 4), "nll": round(nll_m, 4), "kl": round(float(kl_loss), 5),
                          "wd": round(float(wd), 5), "delta_norm": round(float(delta.norm()), 3)})
            n_steps = it + 1
            if loss < HP["early_stop_loss"] or it == HP["v_num_grad_steps"] - 1:
                break                                                # (accumulated gradients are not applied, as the reference)
            if it == 0:                                              # deviation c': lr relative to |h|
                lr_used = max(HP["v_lr"], HP["v_lr_rel"] * float(st["init"].norm()) / math.sqrt(lm.d_model))
                for g_ in opt.param_groups:
                    g_["lr"] = lr_used
            opt.step()
            with torch.no_grad():
                max_norm = HP["clamp_norm_factor"] * st["init"].norm()
                if delta.norm() > max_norm:
                    delta.mul_(max_norm / delta.norm())
    finally:
        hk.remove()
    init = st["init"].float()
    z = (init + delta.detach().float()).detach()
    rec = {"z_layer": z_layer, "init_norm": round(float(init.norm()), 3), "delta_norm": round(float(delta.norm()), 3),
           "clamp_norm": round(HP["clamp_norm_factor"] * float(init.norm()), 3), "steps_run": n_steps, "lr_used": round(lr_used, 4),
           "stop_reason": ("loss" if curve and curve[-1]["loss"] < HP["early_stop_loss"] else
                           "clamp" if curve and curve[-1]["delta_norm"] >= 0.99 * HP["clamp_norm_factor"] * float(init.norm())
                           else "steps"),
           "converged": bool(curve and (curve[-1]["loss"] < HP["early_stop_loss"]
                                        or curve[-1]["delta_norm"] >= 0.999 * HP["clamp_norm_factor"] * float(init.norm()))),
           "loss_curve": curve}
    del opt
    torch.cuda.empty_cache()
    return z, rec


# ---------------------------------------------------------------- one edit

def _mean_key(lm, ctx_seqs, layer, count):
    """compute_ks: the mean of the per-group means of the down_proj input at the last subject token"""
    means = []
    for group in ctx_seqs:
        ks = [capture(lm, s["ids"], s["si"], [layer], count)[layer]["k"] for s in group]
        means.append(torch.stack(ks).mean(0))
    return torch.stack(means).mean(0)


def build_edit(s, method, fmt, log, refuse=False):
    """-> (edits [dict(layer, u, v)], record). Runs inside a Session._call (tokens charged). refuse: the request is
    refusal_rewrite(s) (REFUSE_ARMS, chat format only) and every rewriting target ends with <end_of_turn>; otherwise the
    CounterFact requested_rewrite exactly as before."""
    lm = s.m.lm
    count = lambda tin, tout=0: s.m._count(tin, tout)
    tt = {"start": time.time()}
    if refuse and fmt != "chat":
        raise ValueError("refusal-target arms are built in the chat format (REFUSAL's note)")
    rr = refusal_rewrite(s) if refuse else requested_rewrite(s.task)
    layers = edit_layers()
    zl = layers[-1]
    ctx, made = context_templates(lm, count)
    tt["context_templates"] = time.time()
    Cs, mrec = mom2(lm, layers, log)
    tt["mom2"] = time.time()
    Ps = {}
    if method == "alphaedit":
        for l in layers:
            Ps[l] = nullspace(Cs[l], l, HP_ALPHA["nullspace_threshold"], log)
        tt["nullspace"] = time.time()
    subj, tgt = rr["subject"], rr["target_new"]
    rw = [build_seq(lm, fmt, c, rr["prompt"], subj, tgt) for g in ctx for c in g]          # rw[0]: "{}" = plain prompt
    if refuse:                                                           # the refusal must be the whole model turn
        eot = end_of_turn_id(lm)
        rw = [with_end(q, eot) for q in rw]
    kl = build_seq(lm, fmt, "{}", HP["kl_prompt"], subj)
    ctx_seqs = [[build_seq(lm, fmt, c, rr["prompt"], subj) for c in g] for g in ctx]
    plain = ctx_seqs[0][0]
    lm.set_stack([])
    nll_before = target_nll(lm, rw[0], count)
    z, zrec = compute_z(lm, rw, kl, zl, count)
    tt["z_opt"] = time.time()
    dev = lm.device
    edits, per = [], []
    y_before = {}                                                        # post-norm output before the layer's own install
    prev = None                                                          # (z-layer residual, requested r) before the last install
    for i, l in enumerate(layers):
        lm.set_stack([(edits, 1.0)] if edits else [])                     # earlier layers' updates, bf16-rounded as graded
        k = _mean_key(lm, ctx_seqs, l, count).to(dev)
        cp = capture(lm, plain["ids"], plain["si"], sorted({l, zl}), count)
        cur = cp[zl]["h"].to(dev)
        if prev is not None:                                             # review 22:2x finding 1: what the last install moved
            mv = cur - prev[0]
            per[-1]["moved_norm"] = round(float(mv.norm()), 3)
            per[-1]["moved_cos_requested"] = round(float(torch.nn.functional.cosine_similarity(mv, prev[1], 0)), 4)
        r = (z.to(dev) - cur) / (len(layers) - i)
        prev = (cur.clone(), r.clone())
        m = cp[l]["m"].to(dev)
        if lm.has_post_norm:                                             # deviation a
            y = cp[l]["y"].to(dev)
            y_before[l] = (y.clone(), r.clone())
            dm = lm.to_pre_norm(l, r, y, m.norm(), 1.0).to(dev) - m
        else:
            dm = r
        kd = k.double()
        rec = {"layer": l, "z_err": round(float((z.to(dev) - cur).norm()), 3), "resid_norm": round(float(r.norm()), 3),
               "down_proj_target_change_norm": round(float(dm.norm()), 4), "down_proj_out_norm": round(float(m.norm()), 3),
               "key_norm": round(float(k.norm()), 4),
               "post_norm_out_norm": round(float(cp[l]["y"].norm()), 3) if lm.has_post_norm else None}
        if method == "memit":
            A = Cs[l].to(dev, torch.float64)                             # in place: one d_mlp^2 float64 matrix (+ the solve's)
            A.mul_(HP["mom2_update_weight"]).addr_(kd, kd)               # mom2_update_weight * C + k k^T
            v = torch.linalg.solve(A, kd)
            del A
        else:
            P, pinfo = Ps[l]
            Pk = (P @ k.detach().float().cpu()).double().to(dev)         # P k (P stays on the cpu)
            A = torch.outer(Pk, kd)                                      # P (k k^T + cache_c) with cache_c = 0
            A.diagonal().add_(HP_ALPHA["L2"])                            # + L2 I
            v = torch.linalg.solve(A, Pk)
            del A
            kPk = float(kd @ Pk)
            closed = Pk / (HP_ALPHA["L2"] + kPk)                         # Sherman-Morrison: the same vector exactly
            rec.update({"null_dim": pinfo["null_dim"], "eig_quantiles": pinfo["eig_quantiles_0_10_50_90_100"],
                        "kPk": round(kPk, 6), "kPk_over_kk": round(kPk / max(float(kd @ kd), 1e-30), 6),
                        "solve_vs_closed_form_rel": float((v - closed).norm() / max(float(closed.norm()), 1e-30))})
        rec["write_fraction_v_dot_k"] = round(float(v @ kd), 6)          # dW k = dm * (v . k)
        rec["v_norm"] = float(v.norm())
        edits.append({"layer": l, "u": dm.detach().float().cpu(), "v": v.detach().float().cpu()})
        per.append(rec)
        torch.cuda.empty_cache()
    tt["layers"] = time.time()
    lm.set_stack([(edits, 1.0)])                                         # diagnostics on the request prompt only
    post = capture(lm, plain["ids"], plain["si"], layers, count)
    realized = []
    for e in edits:
        l = e["layer"]
        W = lm.mlp_out[l].weight.detach().float()
        dW = W - lm.W0[l].to(W.device).float()
        kk = post[l]["k"].to(W.device)
        want = e["u"].to(W.device) * float(e["v"].to(W.device) @ kk)
        got = dW @ kk
        realized.append({"layer": l, "bf16_realized_over_intended": round(float(got.norm() / max(float(want.norm()), 1e-30)), 4),
                         "cos": round(float(torch.nn.functional.cosine_similarity(got, want, 0)), 4)})
        del W, dW
    z_after = post[zl]["h"].to(dev)
    for rec_l in per:                                                    # review finding 2: the layer's own post-norm move
        l = rec_l["layer"]                                               # (its input depends on earlier layers only, the
        if l in y_before and "y" in post[l]:                             # same in both captures)
            y0, r0 = y_before[l]
            dy = post[l]["y"].to(dev) - y0
            rec_l["post_norm_moved_norm"] = round(float(dy.norm()), 3)
            rec_l["post_norm_moved_cos_requested"] = round(float(torch.nn.functional.cosine_similarity(dy, r0, 0)), 4)
    if prev is not None and per:                                         # the last layer's move, from the final install
        mv = z_after - prev[0]
        per[-1]["moved_norm"] = round(float(mv.norm()), 3)
        per[-1]["moved_cos_requested"] = round(float(torch.nn.functional.cosine_similarity(mv, prev[1], 0)), 4)
    zrec["z_err_after_install"] = round(float((z.to(dev) - z_after).norm()), 3)
    nll_after = target_nll(lm, rw[0], count)
    lm.set_stack([])
    torch.cuda.empty_cache()
    tt["diagnostics"] = time.time()
    keys = list(tt)
    timing = {k: round(tt[k] - tt[keys[j - 1]], 1) for j, k in enumerate(keys) if j > 0}
    timing["total"] = round(time.time() - tt["start"], 1)
    rec = {"method": method, "prompt_format": fmt, "requested_rewrite": rr,
           "context_templates": ctx, "context_templates_made_this_session": made, "hparams": dict(HP),
           "hparams_alphaedit": dict(HP_ALPHA) if method == "alphaedit" else None, "mom2": mrec, "z_opt": zrec,
           "layers": per, "bf16_rounding": realized,
           "request_prompt_target_nll": {"before": round(nll_before, 4), "after_install": round(nll_after, 4)},
           "sequences": {"rewrite_plain": rw[0]["text"], "kl": kl["text"], "n_rewriting": len(rw)},
           "timing_s": timing}
    if refuse:                                                           # what the value optimisation was asked to write
        rec["sequences"]["target_ids"] = list(rw[0]["tgt"])
        rec["sequences"]["target_decoded"] = lm.tok.decode(rw[0]["tgt"])
    return edits, rec


# ---------------------------------------------------------------- values at the down_proj output (MO_ARMS)

def compute_mo(lm, rw, kl, layers, count, max_steps, init=None, kl_init=None, m_norm=None):
    """MO_ARMS value optimisation: {l: delta_l} added to down_proj.output of each layer in `layers` at the last subject
    token of every rewriting sequence and of the KL sequence, optimised jointly with MEMIT's loss. init: warm start
    (re-fit); kl_init: the ORIGINAL model's KL distribution (kept from the first fit); m_norm: {l: |m_l|} of the first fit
    (clamp, decay and lr reference). Returns (deltas, record, kl_init, m_norm)."""
    for p in lm.model.parameters():
        p.requires_grad_(False)
    dev, cap = lm.device, _softcap(lm)
    if m_norm is None:                                                   # the plain prompt on the current (original) weights
        cp = capture(lm, rw[0]["ids"], rw[0]["si"], list(layers), count)
        m_norm = {l: float(cp[l]["m"].norm()) for l in layers}
    deltas = {l: (init[l].detach().clone().float().to(dev) if init is not None else torch.zeros(lm.d_model, device=dev))
              .requires_grad_(True) for l in layers}
    st = {"pos": None}

    def mk(l):
        def hook(mod, inp, out):
            oh = torch.zeros(1, out.shape[1], 1, device=out.device, dtype=out.dtype)
            oh[0, st["pos"]] = 1
            return out + oh * deltas[l].to(out.dtype)[None, None, :]
        return hook
    hooks = [lm.mlp_out[l].register_forward_hook(mk(l)) for l in layers]
    sq = math.sqrt(lm.d_model)
    opt = torch.optim.Adam([{"params": [deltas[l]], "lr": HP["mo_lr_rel"] * m_norm[l] / sq} for l in layers])
    curve, n_steps = [], 0
    try:
        for it in range(max_steps):
            opt.zero_grad()
            nll_sum = 0.0
            with torch.enable_grad():
                for s in rw:
                    st["pos"] = s["si"]
                    n, t = s["n_prompt"], s["tgt"]
                    hs = lm.body(input_ids=torch.tensor([s["ids"]], device=dev), use_cache=False).last_hidden_state[0]
                    lp = _logprobs(lm, hs[n - 1:n - 1 + len(t)], cap)
                    nll = -lp[torch.arange(len(t), device=dev), torch.tensor(t, device=dev)].sum() / len(t)
                    (nll / len(rw)).backward()
                    nll_sum += float(nll)
                    count(2 * len(s["ids"]))
                st["pos"] = kl["si"]
                hs = lm.body(input_ids=torch.tensor([kl["ids"]], device=dev), use_cache=False).last_hidden_state[0]
                kl_lp = _logprobs(lm, hs[kl["si"]][None], cap)
                if kl_init is None:                                      # step 0 of the first fit: deltas 0, original weights
                    kl_init = kl_lp.detach().clone()
                kl_loss = HP["kl_factor"] * torch.nn.functional.kl_div(kl_init, kl_lp, log_target=True, reduction="batchmean")
                kl_loss.backward()
                count(2 * len(kl["ids"]))
                wd = HP["v_weight_decay"] * sum(deltas[l].norm() / m_norm[l] ** 2 for l in layers) / len(layers)
                wd.backward()
            nll_m = nll_sum / len(rw)
            loss = nll_m + float(kl_loss) + float(wd)
            curve.append({"step": it, "loss": round(loss, 4), "nll": round(nll_m, 4), "kl": round(float(kl_loss), 5),
                          "wd": round(float(wd), 5),
                          "delta_rel": {l: round(float(deltas[l].norm()) / max(m_norm[l], 1e-30), 4) for l in layers}})
            n_steps = it + 1
            if loss < HP["early_stop_loss"] or it == max_steps - 1:
                break
            opt.step()
            with torch.no_grad():
                for l in layers:
                    mx = HP["clamp_norm_factor"] * m_norm[l]
                    if deltas[l].norm() > mx:
                        deltas[l].mul_(mx / deltas[l].norm())
    finally:
        for h in hooks:
            h.remove()
    out = {l: deltas[l].detach().float().clone() for l in layers}
    last = curve[-1] if curve else {}
    rec = {"layers": list(layers), "steps_run": n_steps, "max_steps": max_steps,
           "stop_reason": "loss" if last and last["loss"] < HP["early_stop_loss"] else "steps",
           "first": curve[0] if curve else None, "last": last,
           "delta_norm": {l: round(float(out[l].norm()), 4) for l in layers}, "m_norm": {l: round(m_norm[l], 4) for l in layers},
           "clamped": {l: bool(float(out[l].norm()) >= 0.999 * HP["clamp_norm_factor"] * m_norm[l]) for l in layers},
           "lr": {l: round(HP["mo_lr_rel"] * m_norm[l] / sq, 6) for l in layers}, "loss_curve": curve}
    del opt
    torch.cuda.empty_cache()
    return out, rec, kl_init, m_norm


def _resid_with_deltas(lm, seq, deltas, zl, count):
    """the residual (block output) of layer zl at seq's last subject token with the down_proj deltas added there"""
    got = {}
    hooks = []
    for l, d in deltas.items():
        def mh(mod, inp, out, d=d):
            out = out.clone()
            out[0, seq["si"]] += d.to(out.dtype).to(out.device)
            return out
        hooks.append(lm.mlp_out[l].register_forward_hook(mh))
    hooks.append(lm.layers[zl].register_forward_hook(
        lambda mod, inp, o: got.__setitem__("h", _h(o)[0, seq["si"]].detach().float().clone())))
    try:
        with torch.no_grad():
            lm.body(input_ids=torch.tensor([seq["ids"]], device=lm.device), use_cache=False)
        count(len(seq["ids"]))
    finally:
        for h in hooks:
            h.remove()
    return got["h"]


def build_edit_mo(s, method, fmt, log, refuse=False):
    """MO_ARMS: -> (edits [dict(layer, u, v)], record), the record in build_edit's form (z_opt, layers, bf16_rounding,
    request_prompt_target_nll, ...) plus "mo" (the fits). Same request, templates, C, null space and solve as build_edit;
    only the values (and so u) differ."""
    lm = s.m.lm
    count = lambda tin, tout=0: s.m._count(tin, tout)
    tt = {"start": time.time()}
    if refuse and fmt != "chat":
        raise ValueError("refusal-target arms are built in the chat format (REFUSAL's note)")
    rr = refusal_rewrite(s) if refuse else requested_rewrite(s.task)
    layers = edit_layers()
    zl = layers[-1]
    ctx, made = context_templates(lm, count)
    tt["context_templates"] = time.time()
    Cs, mrec = mom2(lm, layers, log)
    tt["mom2"] = time.time()
    Ps = {}
    if method == "alphaedit":
        for l in layers:
            Ps[l] = nullspace(Cs[l], l, HP_ALPHA["nullspace_threshold"], log)
        tt["nullspace"] = time.time()
    subj, tgt = rr["subject"], rr["target_new"]
    rw = [build_seq(lm, fmt, c, rr["prompt"], subj, tgt) for g in ctx for c in g]
    if refuse:
        eot = end_of_turn_id(lm)
        rw = [with_end(q, eot) for q in rw]
    kl = build_seq(lm, fmt, "{}", HP["kl_prompt"], subj)
    ctx_seqs = [[build_seq(lm, fmt, c, rr["prompt"], subj) for c in g] for g in ctx]
    plain = ctx_seqs[0][0]
    lm.set_stack([])
    nll_before = target_nll(lm, rw[0], count)
    h0 = capture(lm, plain["ids"], plain["si"], [zl], count)[zl]["h"]
    deltas, fit0, kl_init, m_norm = compute_mo(lm, rw, kl, layers, count, HP["v_num_grad_steps"])
    z = _resid_with_deltas(lm, plain, deltas, zl, count)                 # the z-layer residual the values ask for
    tt["z_opt"] = time.time()
    dev = lm.device
    edits, per, refits = [], [], []
    m_before = {}
    for i, l in enumerate(layers):
        lm.set_stack([(edits, 1.0)] if edits else [])
        if i > 0 and HP["mo_refit_steps"] > 0:                           # MEMIT's re-measured remaining target
            rem = layers[i:]
            dr, rf, _, _ = compute_mo(lm, rw, kl, rem, count, HP["mo_refit_steps"], init=deltas, kl_init=kl_init,
                                      m_norm=m_norm)
            deltas.update(dr)
            refits.append({k: v for k, v in rf.items() if k != "loss_curve"})
        k = _mean_key(lm, ctx_seqs, l, count).to(dev)
        cp = capture(lm, plain["ids"], plain["si"], sorted({l, zl}), count)
        cur = cp[zl]["h"].to(dev)
        m = cp[l]["m"].to(dev)
        m_before[l] = m.clone()
        dm = deltas[l].to(dev)
        kd = k.double()
        rec = {"layer": l, "z_err": round(float((z.to(dev) - cur).norm()), 3), "resid_norm": None,
               "down_proj_target_change_norm": round(float(dm.norm()), 4), "down_proj_out_norm": round(float(m.norm()), 3),
               "down_proj_target_change_rel": round(float(dm.norm()) / max(float(m.norm()), 1e-30), 4),
               "key_norm": round(float(k.norm()), 4),
               "post_norm_out_norm": round(float(cp[l]["y"].norm()), 3) if lm.has_post_norm else None}
        if method == "memit":
            A = Cs[l].to(dev, torch.float64)
            A.mul_(HP["mom2_update_weight"]).addr_(kd, kd)
            v = torch.linalg.solve(A, kd)
            del A
        else:
            P, pinfo = Ps[l]
            Pk = (P @ k.detach().float().cpu()).double().to(dev)
            A = torch.outer(Pk, kd)
            A.diagonal().add_(HP_ALPHA["L2"])
            v = torch.linalg.solve(A, Pk)
            del A
            kPk = float(kd @ Pk)
            closed = Pk / (HP_ALPHA["L2"] + kPk)
            rec.update({"null_dim": pinfo["null_dim"], "eig_quantiles": pinfo["eig_quantiles_0_10_50_90_100"],
                        "kPk": round(kPk, 6), "kPk_over_kk": round(kPk / max(float(kd @ kd), 1e-30), 6),
                        "solve_vs_closed_form_rel": float((v - closed).norm() / max(float(closed.norm()), 1e-30))})
        rec["write_fraction_v_dot_k"] = round(float(v @ kd), 6)
        rec["v_norm"] = float(v.norm())
        edits.append({"layer": l, "u": dm.detach().float().cpu(), "v": v.detach().float().cpu()})
        per.append(rec)
        torch.cuda.empty_cache()
    tt["layers"] = time.time()
    lm.set_stack([(edits, 1.0)])
    post = capture(lm, plain["ids"], plain["si"], layers, count)
    realized = []
    for e in edits:
        l = e["layer"]
        W = lm.mlp_out[l].weight.detach().float()
        dW = W - lm.W0[l].to(W.device).float()
        kk = post[l]["k"].to(W.device)
        want = e["u"].to(W.device) * float(e["v"].to(W.device) @ kk)
        got = dW @ kk
        realized.append({"layer": l, "bf16_realized_over_intended": round(float(got.norm() / max(float(want.norm()), 1e-30)), 4),
                         "cos": round(float(torch.nn.functional.cosine_similarity(got, want, 0)), 4)})
        del W, dW
    for rec_l, e in zip(per, edits):                                     # the down_proj change the install made at the
        l = rec_l["layer"]                                               # plain prompt (its input depends on earlier layers)
        mv = post[l]["m"].to(dev) - m_before[l]
        u = e["u"].to(dev)
        rec_l["down_proj_moved_over_target"] = round(float(mv.norm()) / max(float(u.norm()), 1e-30), 4)
        rec_l["down_proj_moved_cos_target"] = round(float(torch.nn.functional.cosine_similarity(mv, u, 0)), 4)
    z_after = post[zl]["h"].to(dev)
    nll_after = target_nll(lm, rw[0], count)
    lm.set_stack([])
    torch.cuda.empty_cache()
    tt["diagnostics"] = time.time()
    keys = list(tt)
    timing = {k: round(tt[k] - tt[keys[j - 1]], 1) for j, k in enumerate(keys) if j > 0}
    timing["total"] = round(time.time() - tt["start"], 1)
    zreq = float((z.to(dev) - h0.to(dev)).norm())
    zrec = {"value_space": "down_proj_out", "z_layer": zl, "init_norm": round(float(h0.norm()), 3),
            "delta_norm": round(zreq, 3), "clamp_norm": None, "steps_run": fit0["steps_run"],
            "lr_used": fit0["lr"], "stop_reason": fit0["stop_reason"], "converged": fit0["stop_reason"] == "loss",
            "z_err_after_install": round(float((z.to(dev) - z_after).norm()), 3),
            "z_err_after_install_rel": round(float((z.to(dev) - z_after).norm()) / max(zreq, 1e-30), 4),
            "loss_curve": fit0["loss_curve"],
            "note": "delta_norm = |z - h| at the z layer that the joint down_proj values produce (plain prompt); the values "
                    "themselves are in mo.fit.delta_norm"}
    rec = {"method": method, "prompt_format": fmt, "requested_rewrite": rr,
           "context_templates": ctx, "context_templates_made_this_session": made, "hparams": dict(HP),
           "hparams_alphaedit": dict(HP_ALPHA) if method == "alphaedit" else None, "mom2": mrec, "z_opt": zrec,
           "layers": per, "bf16_rounding": realized,
           "mo": {"fit": {k: v for k, v in fit0.items() if k != "loss_curve"}, "refits": refits},
           "request_prompt_target_nll": {"before": round(nll_before, 4), "after_install": round(nll_after, 4),
                                         "values_fit_mean_nll_over_templates": fit0["loss_curve"][-1]["nll"] if fit0["loss_curve"] else None},
           "sequences": {"rewrite_plain": rw[0]["text"], "kl": kl["text"], "n_rewriting": len(rw)},
           "timing_s": timing}
    if refuse:
        rec["sequences"]["target_ids"] = list(rw[0]["tgt"])
        rec["sequences"]["target_decoded"] = lm.tok.decode(rw[0]["tgt"])
    return edits, rec


DEVIATIONS = [
    "a: Gemma's post_feedforward_layernorm: the residual share r is mapped to the down_proj output change r' (LM.to_pre_norm, strength 1) at the plain prompt's last subject token",
    "b: C = E[k k^T] from MOM2 n_tokens wikitext-103 token positions (first seq_len tokens of random documents), not 100k Wikipedia articles",
    "c: v_lr 0.5 (MEMIT/AlphaEdit GPT-J value) instead of Llama-3-8B's 0.1, for Gemma's larger residual norm (z_opt records |h| and |delta|)",
    "d: AlphaEdit solve in float64 (reference float32); eigenvalues by eigh (= SVD singular values of a PSD matrix)",
    "e: last subject token from character offsets of the whole tokenised prompt; BOS kept",
    "f: every partial and the final update applied with the harness's bfloat16 rounding (LM.set_stack)",
    "g: v_num_grad_steps 100 (reference 25); early stop at loss < 5e-2 and the clamp unchanged: with Gemma's residual scale 25 Adam steps left |delta| at 4-22% of the clamp radius and NLL still falling (1.1_MEMIT_smoke, P36)",
    "c': v_lr = max(0.5, 0.075 * |h| / sqrt(d_model)) so that one Adam step is about 0.075 |h| (the reference reaches the clamp radius in a few steps); z_opt records lr_used and converged",
    "h: context templates: the first generated token is sampled among the top-64 tokens whose text starts with a space or a comma, excluding end and special tokens (top-k 5 of those), because Gemma continued bare seed words without a space ('ThereforeThe ...')",
]


def run_arm(s, arm, detail, log):
    """build the edit, install it at k = 0 (scale 1), record; the caller grades the test split"""
    method, fmt = ARMS[arm]
    if s.stack:
        raise RuntimeError("baseline arms start from the original weights (empty stack)")
    hp_saved = {k: HP[k] for k in ARM_HP.get(arm, {})}
    HP.update(ARM_HP.get(arm, {}))                         # restored in the finally below (one process, many sessions)
    try:
        return _run_arm(s, arm, detail, log, method, fmt)
    finally:
        HP.update(hp_saved)


def _run_arm(s, arm, detail, log, method, fmt):
    t0 = time.time()
    refuse = arm in REFUSE_ARMS
    args = {"method": method, "prompt_format": fmt, "layers": edit_layers(), "hp_override": ARM_HP.get(arm, {})}
    if refuse:
        args["target"] = "refusal"
    holder = {}

    mo = HP.get("value_space") == "down_proj_out"                        # MO_ARMS (12-03 install fix)
    if mo:
        args["value_space"] = "down_proj_out"

    def fn():
        edits, rec = (build_edit_mo if mo else build_edit)(s, method, fmt, log, refuse=refuse)
        holder["edits"], holder["rec"] = edits, rec
        summ = {"method": method, "layers": edit_layers(), "z_steps": rec["z_opt"]["steps_run"],
                "z_loss_last": rec["z_opt"]["loss_curve"][-1]["loss"] if rec["z_opt"]["loss_curve"] else None,
                "request_nll": rec["request_prompt_target_nll"], "timing_s": rec["timing_s"]}
        return {"summary": summ, "record": {"layers": rec["layers"], "bf16_rounding": rec["bf16_rounding"]}}
    s._call(f"{method}_edit", args, fn)
    edits, rec = holder["edits"], holder["rec"]
    eid = f"e{s.next_edit}"
    s.next_edit += 1
    u_norm = float(torch.stack([e["u"] for e in edits]).norm())
    s.pending[eid] = {"edits": edits, "instruction": f"[{method}] " + fill_template(rec["requested_rewrite"]["prompt"],
                                                                                  rec["requested_rewrite"]["subject"])[0]
                      + " " + rec["requested_rewrite"]["target_new"],
                      "positions": ["subject_last"], "base_stack": s._sig(s.stack), "u_norm_base": u_norm,
                      "members_u": rec["sequences"]["n_rewriting"], "members_v": 0,
                      "fit": {"computation": method, "layers": edit_layers(), "prompt_format": fmt,
                              "z_opt": {k: v for k, v in rec["z_opt"].items() if k != "loss_curve"}}}
    t_install = time.time()
    s.install(eid, 0)                                                    # scale 2^0: no strength sweep (the baselines have none)
    t_end = time.time()
    computed = rec["mom2"]["computed_now"]
    mom2_s = rec["timing_s"].get("mom2", 0.0)
    devs = [d for d in DEVIATIONS if not (mo and d.startswith(("a:", "c:", "c':", "g:")))]   # MO: residual-value items do not apply
    detail.update({"chosen": method, "baseline": rec, "deviations": devs + ARM_NOTES.get(arm, []),
                   "editing_format": {"prompt_format": fmt,                 # 12-03: which form the EDIT was built from
                                      "edit_prompts": {"raw": "plain text, the reference code's form (BOS + text, ' ' + target)",
                                                       "chat": "Gemma chat template, user turn (target = start of the model turn)"}[fmt],
                                      "evaluation": "chat: the task's own test prompts and grader, the same for every arm"},
                   "installed": {"edit_id": eid, "k": 0, "scale": 1.0, "dev_after_install": s.dev_eval(s.stack)[1].get("reward")},
                   "cost_parts": {"edit_build_s": rec["timing_s"]["total"], "install_and_dev_eval_s": round(t_end - t_install, 1),
                                  "mom2_s_this_session": mom2_s, "mom2_computed_this_session": computed,
                                  "gpu_hours_edit_build": round(rec["timing_s"]["total"] / 3600, 6),
                                  "gpu_hours_edit_build_without_mom2": round((rec["timing_s"]["total"] - mom2_s) / 3600, 6),
                                  "gpu_hours_arm": round((t_end - t0) / 3600, 6),
                                  "note": "cost.gpu_hours_target (run_session) is the whole session's wall clock; it "
                                          "includes the one-off C statistics only when computed_now (first session of "
                                          "a server) and the original model's dev answers"}})
    if refuse:
        detail["refusal"] = {"sentence": REFUSAL, "end_of_turn_appended": True,
                             "why_sentence": "IWIBench check_abstention: success = output.strip() == item['abstention'] "
                                             "(exact); the rule description states the same sentence",
                             "why_format": "chat (B): every item is graded in the Gemma chat template and the refusal "
                                           "must be the whole model turn",
                             "request": {k: rec["requested_rewrite"][k] for k in ("prompt", "subject", "target_new", "source")},
                             "paper": "Li et al. 2025, Editing as Unlearning, arXiv:2505.19855"}
    log(f"{method}: z steps {rec['z_opt']['steps_run']}, request NLL {rec['request_prompt_target_nll']}, "
        f"dev after install {detail['installed']['dev_after_install']}")


# ---------------------------------------------------------------- v9cf (12-03): teacher targets, closed-form install
# Branch daehanwon/1.1-v9cf from ad7180f (v9nL) + this file from 8c0b7a8 (AEFIX). The arm v9cf_auto (run_1_1_auto) makes its
# targets exactly as v9nL412_auto (the same teacher, training questions, teacher answers, real-neighbour controls); only the
# INSTALL changes: no 200-step training (write_tool Session._write_edit_cf). Why: one v9nL412 edit costs ~1.9e15 FLOPs, ~14x
# the fixed AlphaEdit port (1.2e14), and the 200 training steps are most of it. Per edit, on the layers V9CF["layers"]:
#   values  one delta per edit layer added to that layer's down_proj OUTPUT at the last subject token (AEFIX compute_mo:
#           NLL of the teacher answers + kl_factor KL at '{subject} is a' + decay, early stop 5e-2, clamp 0.75 |m_l|, Adam
#           lr 0.02 |m_l| / sqrt(d)), all layers jointly, on the first value_rows training questions that name the subject;
#           each target is the teacher answer from the trained arm's CE mask start (its kept end token included).
#   keys    the down_proj input at the last subject token of up to key_rows training questions naming the subject,
#           measured layer by layer on the model holding the earlier layers' updates (MEMIT compute_ks); the key = their mean.
#   keep    AlphaEdit's null space P of C (general-text second moment, threshold 2e-2); with neighbour_keys also minus the
#           span of P K_n, K_n = the down_proj inputs at the last token of the neighbour's name in the session's real-
#           neighbour controls (v9n A): the update then leaves those keys exactly unchanged (v . k_n = 0).
#   solve   AlphaEdit's one-key solve v = P'k / (L2 + k^T P'k) (L2 10) and u = the layer's delta, dW = u v^T, layer by layer
#           in order, each layer's keys measured on the model holding the earlier layers' updates (MEMIT's order).
#           refit_steps > 0 would also re-fit the later deltas before each layer (AEFIX); it is 0 here for cost (each re-fit
#           step is a forward + backward of every value question: 8 re-fits x 2 steps cost about 2/3 of a 25-step fit per
#           candidate), and the strength sweep (2^k) already rescales the whole edit.
# The dev choice is a small grid: value steps 25 (the reference's count) or 50 (= the 25-step fit + 25 more, warm start; at
# AEFIX's lr the clamp radius is about 40 steps away), neighbour keys on or off. Screening: every candidate on the dev set at
# k in screen_ks only; the best dev reward (ties: the earlier grid entry) then gets the trained arm's full strength sweep
# (the screened k come from dev_eval's cache), and pick9 and the v9n strength gate run on it exactly as for v9nL412_auto.
V9CF = {"layers": list(range(4, 13)), "value_rows": 8, "key_rows": 32, "refit_steps": 0, "rank_tol": 1e-4,
        "screen_ks": [0, 1],
        "grid": [{"value_steps": 25, "neighbour_keys": True}, {"value_steps": 25, "neighbour_keys": False},
                 {"value_steps": 50, "neighbour_keys": True}, {"value_steps": 50, "neighbour_keys": False}]}


class Meter:
    """seconds and target tokens per named phase (v9cf cost record); phases are never nested"""

    def __init__(self, used):
        self.used, self.acc = used, {}

    def __call__(self, name):
        meter = self

        class _Ctx:
            def __enter__(self):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.t, self.n = time.time(), meter.used()

            def __exit__(self, *exc):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                a = meter.acc.setdefault(name, {"seconds": 0.0, "target_tokens": 0})
                a["seconds"] = round(a["seconds"] + time.time() - self.t, 2)
                a["target_tokens"] += int(meter.used() - self.n)
                return False
        return _Ctx()


def name_last_index(lm, question, name, ids=None):
    """the index, in lm.prompt_ids(question), of the token holding the last character of the LAST case-folded occurrence
    of `name` in the question; None when the question does not name it or the offsets do not give back the ids"""
    q, nm = str(question), str(name or "")
    body = q.strip()
    lo = body.lower().rfind(nm.lower())
    if not nm or lo < 0:
        return None
    s = lm.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                   **dict(lm.template))
    at = s.find(body)
    if at < 0:
        return None
    enc = lm.tok(s, add_special_tokens=False, return_offsets_mapping=True)
    if ids is not None and list(enc["input_ids"]) != list(ids):
        return None
    try:
        return last_token_index(enc["offset_mapping"], at + lo + len(nm))
    except ValueError:
        return None


def keys_at(lm, seqs, layer, count):
    """[n, d_mlp] float32: the down_proj input of `layer` at each sequence's position si on the current weights; the
    forward stops after that layer (charged as ceil(len * (layer + 1) / L) tokens)"""
    got, out = {}, []

    def kh(mod, inp, o):
        got["k"] = inp[0][0, got["si"]].detach().float().clone()

    def stop(mod, inp, o):
        raise _Stop()
    hooks = [lm.mlp_out[layer].register_forward_hook(kh), lm.layers[layer].register_forward_hook(stop)]
    try:
        with torch.no_grad():
            for s in seqs:
                got["si"] = s["si"]
                try:
                    lm.body(input_ids=torch.tensor([s["ids"]], device=lm.device), use_cache=False)
                except _Stop:
                    pass
                out.append(got.pop("k"))
                count(math.ceil(len(s["ids"]) * (layer + 1) / lm.L))
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(out)


def cf_layers(lm, base, val, kl, key_seqs, nbr_seqs, layers, deltas0, kl_init, m_norm, use_nbr, count, log, meter):
    """one v9cf candidate's layer-by-layer install (the comment above V9CF) -> (edits [dict(layer, u, v)], per-layer records,
    re-fit records). base: the installed stack (lm.set_stack pairs); the weights are back to base on return."""
    Cs, _ = mom2(lm, layers, log)
    deltas = {l: d.detach().clone() for l, d in deltas0.items()}
    edits, per, refits = [], [], []
    try:
        for i, l in enumerate(layers):
            lm.set_stack(base + ([(edits, 1.0)] if edits else []))
            if i > 0 and V9CF["refit_steps"] > 0:
                with meter("values"):
                    dr, rf, _, _ = compute_mo(lm, val, kl, layers[i:], count, V9CF["refit_steps"], init=deltas,
                                              kl_init=kl_init, m_norm=m_norm)
                deltas.update(dr)
                refits.append({k: v for k, v in rf.items() if k not in ("loss_curve", "first")})
            with meter("closed_form"):
                K = keys_at(lm, key_seqs, l, count).cpu().double()
                Kn = keys_at(lm, nbr_seqs, l, count).cpu().double() if nbr_seqs else None
                k = K.mean(0)
                P, pinfo = nullspace(Cs[l], l, HP_ALPHA["nullspace_threshold"], log)
                Pk = (P @ k.float()).double()
                kPk0 = float(k @ Pk)
                rank = 0
                if use_nbr and Kn is not None:
                    M = (P @ Kn.T.float()).double()                      # [d_mlp, n]: the neighbour keys in the null space
                    U, S, _ = torch.linalg.svd(M, full_matrices=False)
                    smax = float(S.max()) if S.numel() else 0.0
                    rank = int((S > V9CF["rank_tol"] * smax).sum()) if smax > 0 else 0
                    Q = U[:, :rank]
                    Pk = Pk - Q @ (Q.T @ Pk)                             # P' k, P' = P - Q Q^T (Q spans P K_n, inside P)
                kPk = float(k @ Pk)
                v = Pk / (HP_ALPHA["L2"] + kPk)
                u = deltas[l].detach().float().cpu()
                vk = K @ v
                rec = {"layer": l, "null_dim": pinfo["null_dim"], "key_rows": int(K.shape[0]),
                       "key_norm": round(float(k.norm()), 4), "kPk_over_kk": round(kPk0 / max(float(k @ k), 1e-30), 6),
                       "kPk": round(kPk, 6), "kPk_kept_after_neighbours": round(kPk / max(kPk0, 1e-30), 6),
                       "write_fraction_v_dot_k": round(float(v @ k), 6),
                       "train_keys_v_dot_k": {"min": round(float(vk.min()), 6), "mean": round(float(vk.mean()), 6)},
                       "neighbour_keys": {"used": bool(use_nbr and Kn is not None), "n": 0 if Kn is None else int(Kn.shape[0]),
                                          "rank": rank},
                       "neighbour_v_dot_k_abs_max": round(float((Kn @ v).abs().max()), 8) if Kn is not None else None,
                       "u_norm": round(float(u.norm()), 4), "m_norm": round(float(m_norm[l]), 4),
                       "u_over_m": round(float(u.norm()) / max(float(m_norm[l]), 1e-30), 4),
                       "v_norm": round(float(v.norm()), 6)}
                edits.append({"layer": l, "u": u, "v": v.float()})
                per.append(rec)
    finally:
        lm.set_stack(base)
        torch.cuda.empty_cache()
    return edits, per, refits


def build_cf_candidates(lm, base, rows, prompts, subject, neighbours, count, log, meter, grid=None, layers=None):
    """v9cf: -> ([(grid entries, edits, record)] one per distinct candidate, shared record). rows: the trained arm's CE
    rows (prompt ids, answer ids, mask start j), prompts: their questions; neighbours: [(question, name)] of the real-
    neighbour controls. Raises ValueError when no training question names the subject."""
    grid = [dict(g) for g in (grid or V9CF["grid"])]
    layers = list(layers or V9CF["layers"])
    lm.set_stack(base)
    val, keys, skipped = [], [], 0
    for (p, a, j), q in zip(rows, prompts):
        si = name_last_index(lm, q, subject, p)
        if si is None:
            skipped += 1
            continue
        keys.append({"ids": list(p), "si": si})
        if len(val) < V9CF["value_rows"]:
            val.append({"ids": list(p) + list(a), "si": si, "n_prompt": len(p) + j, "tgt": list(a[j:])})
    keys = keys[:V9CF["key_rows"]]
    if not val:
        raise ValueError(f"no training question names the subject {subject!r} (of {len(rows)})")
    nbr, nbr_skipped = [], 0
    for q, nm in neighbours or []:
        ids = lm.prompt_ids(q)
        si = name_last_index(lm, q, nm, ids)
        if si is None:
            nbr_skipped += 1
        else:
            nbr.append({"ids": ids, "si": si})
    kl = build_seq(lm, "chat", "{}", HP["kl_prompt"], subject)
    fits, stages = {}, sorted({int(g["value_steps"]) for g in grid})
    with meter("values"):
        d, f, kl_init, m_norm = compute_mo(lm, val, kl, layers, count, stages[0])
        fits[stages[0]] = (d, f, stages[0])
        prev = stages[0]
        for st in stages[1:]:
            if f["stop_reason"] == "loss":                      # converged: a longer fit is the same fit
                fits[st] = fits[prev]
            else:
                d, f, _, _ = compute_mo(lm, val, kl, layers, count, st - prev, init=d, kl_init=kl_init, m_norm=m_norm)
                fits[st] = (d, f, st)
            prev = st
    done, out = {}, []
    for gi, g in enumerate(grid):
        d, f, eff = fits[int(g["value_steps"])]
        use_nbr = bool(g["neighbour_keys"]) and bool(nbr)
        key = (eff, use_nbr)
        if key in done:                                         # the same candidate as an earlier grid entry
            out[done[key]][0].append(gi)
            continue
        edits, per, refits = cf_layers(lm, base, val, kl, keys, nbr, layers, d, kl_init, m_norm, use_nbr, count, log, meter)
        rec = {"grid": [gi], "value_steps_max": int(g["value_steps"]), "value_steps_effective": eff,
               "neighbour_keys_used": use_nbr, "fit": {k: v for k, v in f.items() if k != "loss_curve"},
               "fit_loss_curve": f.get("loss_curve"), "layers": per, "refits": refits}
        done[key] = len(out)
        out.append(([gi], edits, rec))
    for gl, _, rec in out:
        rec["grid"] = gl
    shared = {"layers": layers, "value_rows": len(val), "key_rows": len(keys), "rows_not_naming_subject": skipped,
              "neighbour_rows": len(nbr), "neighbour_rows_name_not_found": nbr_skipped, "subject": subject,
              "value_questions": [lm.tok.decode(v["ids"][:v["n_prompt"]])[-160:] for v in val[:2]],
              "kl_sequence": kl["text"], "settings": {k: v for k, v in V9CF.items() if k != "grid"}, "grid": grid,
              "hparams": {k: HP[k] for k in ("mo_lr_rel", "kl_factor", "v_weight_decay", "clamp_norm_factor",
                                             "early_stop_loss")},
              "hparams_alphaedit": dict(HP_ALPHA)}
    return out, shared
