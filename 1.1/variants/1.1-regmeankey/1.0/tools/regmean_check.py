#!/usr/bin/env python3
"""1.1 REGMEAN check (ledger kind check; no training; no test item read except under --grade-test, see the end of this
text): merge N stored single-rule v9 rank-1 down_proj
edits WITHOUT training by RegMean (Jin et al., ICLR 2023, "Dataless Knowledge Fusion by Merging Weights of Language
Models"), and grade the merged edit exactly as stack_check grades a stack.

Why. stack_check (1.1_STACK_check9) installed 8 stored single-rule edits together: each rule kept 0.376 of its solo dev
reward. consolidate_check (1.1_CONS_check8: self-distillation from the single-rule experts, rank 8, 300 steps) recovered
0.859 (general controls 0.977). Literature pass 3 (records/results/2026-12-03_문헌_3차_ML전반.md, RegMean item) proposes a
training-free merge: per linear layer, the weights that best reproduce every expert's layer output on that expert's own
inputs, a closed-form least squares.

Orientation (wsp_core.EvalTarget.set_stack, write_tool.train_rank1). down_proj.weight W_l is [d_model, d_mlp]; a stored
edit adds s * outer(u, v), u [d_model], v [d_mlp], s = 2^k (edits.npz s{i}_scale), so the layer output y = W_l h (h = the
MLP hidden activation act(gate x) * up x, [d_mlp], the down_proj INPUT) becomes y + s u (v^T h): v READS h, u WRITES.

Method, per edited layer l, one layer at a time (inputs of that layer only, then freed):
  inputs   X_g [rows, d_mlp] = the down_proj inputs h of layer l at EVERY position (chat template, question, answer) of
           group g, from the ORIGINAL model (evaluation target, no edit installed) teacher-forced on question + answer.
             rule i    rule i's training questions (consolidate_check's selection, same seeds: the write_edit "examples" of
                       the installed edit, dev/test copies dropped, --per-rule drawn), answered greedily by expert i (the
                       original model with ONLY rule i's stored edit at its recorded strength; --answers expert, the
                       default) or by the original model (--answers base), cap --answer-tokens
             controls  the order's rules' recorded write_edit controls (--ctrl-per-rule each) + --pool-controls pool v
                       questions (consolidate_check's selection), answered greedily by the original model, cap
                       --control-tokens
  Gram     G_g = w_g X_g^T X_g in float32 on the GPU (TF32 off); w_g = 1 / rows(g) (--gram-weight mean, default: every rule
           and the control set weigh alike, as every rule weighs alike in consolidate_check's loss and its controls get
           lam = 1) or 1 (--gram-weight sum, the paper's form); the controls x --ctrl-weight (1 = "keep the base layer"
           with the weight of one rule). G = sum over the order's N rules of G_i + G_ctrl.
  merge    RegMean: min_W sum_g ||X_g W^T - X_g W_g^T||^2 with W_i = W0 + Delta_i (expert i), W_ctrl = W0, so
           W^T = W0^T + G^-1 sum_i G_i Delta_i^T. With Delta_i = sum_e s_e u_e v_e^T (the rule's stack entries):
             Delta_merged = sum_i sum_e s_e u_e vt_e^T,   vt_e = A^-1 r_e   (u_e and s_e unchanged)
             ridge:r   A = G + lam I, lam = r tr(G) / d_mlp;                 r_e = G_i v_e
             alpha:a   A = a G + (1 - a) diag(G) + 1e-6 tr(G)/d_mlp I;       r_e = a G_i v_e + (1 - a) diag(G_i) v_e
                       (the paper's scaling of every Gram's off-diagonal entries by a; the RHS uses the same reduced G_i)
           G_i v_e is formed as w_i X_i^T (X_i v_e) (no per-rule Gram is held); solved in float64 (Cholesky, retried with
           a recorded jitter if it fails). --variants lists the forms run; --primary names the one fixed before the run
           (all are graded and reported; picking the best on dev items would be optimistic, the primary is the reading).
  install  the merged stack [(edits with v -> vt, s_e)] of all N rules, applied by EvalTarget.set_stack exactly as the
           stacked edits are (one bfloat16 rounding per entry); the primary is saved as regmean_seed{s}_N{n}.npz in
           edits.npz form (s{j}_u_L{l}, s{j}_v_L{l}, s{j}_scale; stack_check.rank1_stack reads it).

Evaluation (stack_check's, unchanged). Per rule the episode is rebuilt from the session's pair spec, a write_tool.Session
gives the original dev answers and the solo evaluation must reproduce the recorded dev_reward_final (mismatches flagged).
For every order seed (stack_check's permutation over the rules sorted by task, episode, session id) the first --n rules are
merged and EVERY included rule is graded on its own dev items with its own grader and control groups (Session.dev_eval)
under "stacked" (their stored edits together = the stack_check row at this N, recomputed here and compared with the
reference run's rows when that run folder is present) and every RegMean variant. Rows are stack_check.make_row's plus
"variant"; summaries per (variant, order) are stack_check.summarize_rows', and per variant over orders consolidate_check's.

Diagnostics (from the cached layer inputs, per order and variant; "stacked" = the stored v):
  cross-firing   M[i][g] = mean over group g's rows of sum_l s_i ||u_{i,l}|| |v_{i,l}^T h_l| (the norm of rule i's edit
                 output summed over layers; per layer this is the mean |v^T h| of the request, weighted by the output
                 scale); selectivity[i][j] = M[i][j] / M[i][i]; own_kept[i] = M_variant[i][i] / M_stacked[i][i];
                 rel_to_stacked_own[i][j] = M_variant[i][j] / M_stacked[i][i]; j over the rules and the controls
  objective      per group, sum over layers of ||X_g (Delta - Delta_g)^T||^2 / ||X_g Delta_g^T||^2 for a rule (Delta_g = its
                 own edit) and ||X_c Delta^T||^2 / ||X_c Delta_stacked^T||^2 for the controls
  per layer      tr(G)/d, max diag / mean diag, share of tr(G) from position 0 (<bos>), lam, jitter, ||vt|| / ||v||

Memory: the bfloat16 evaluation target only (stack_check.EvalModels, ~10.7 GiB peak in 1.1_STACK_check9), plus per layer
the cached inputs of every sequence (rows x d_mlp bfloat16, ~1 GiB; refused above --max-cache-gib), G (float32, 0.4 GiB),
A and its Cholesky factor (float64, 2 x 0.8 GiB) and row chunks (--chunk rows, float32). Expected peak ~13-15 GiB.

Outputs (in the run folder, $RUN_DIR under run.py, else --run-dir):
  regmean_check.json   sessions, data, sequences, per-layer Gram records, cross-firing and objective per order and variant,
                       rows, summaries, comparison, references, timing, GPU-hours, memory, warnings (partial until the end)
  rows.jsonl           one line per (variant, order seed, rule)
  answers.jsonl        base, solo, rule (expert answers to the training questions), control and every variant's dev answers
  regmean_seed{s}_N{n}.npz   the primary variant's merged edit (edits.npz form)

Run (paths relative to the project folder):
  run.py --run-id 1.1_REGMEAN_check8 --job 1.0/tools/regmean_check.py --experiment 1.1_REGMEAN --kind check --
         --sessions <run>/<session>,... [--expect-commits c1,c2] [--min-rules M] [--n 8] [--seeds 0,1]
  python 1.0/tools/regmean_check.py --run-dir 1.0/runs/<id> --sessions ...      (outside run.py)
--smoke (or RUN_SMOKE=1): up to 3 rules (stack_check.smoke_pick), N = all of them, the first seed, the primary variant
only, 6 questions and 6 controls per rule, 8 pool controls. --resume recomputes everything (the computation is minutes).

--grade-test (pre-registered 12-03 05:58, records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, "1.1_REGMEAN_test16"):
the TEST items of every rule's session are graded with the merged edit installed, beside the frontier merge baselines.
No Gram, no solve: the RegMean primary is the merged edit a dev-only run saved (--from-run <run_id>: its
regmean_seed{s}_N{n}.npz; its sessions, N, seed and order must be these; every npz entry's u, layer set and scale must equal
the stored edit's, as RegMean changes v only). Per rule, a write_tool.Session is rebuilt exactly as in the dev mode.
  test grading   write_tool.Session.grade_test, called as it is, with the session's stack set to the stack being graded
                 (and its graded-once flag reset; nothing is chosen on test items): the same test items (task.items("test")),
                 the same original test answers (_original_answers("test"), cached per episode, batch eval.test_batch in
                 episode order), the same generation cap (the task's max_new_tokens, else eval.max_new_tokens), the same
                 task.reward (gain x retention over base-correct controls, by_group) and the same control next-token KL.
                 The solo row (the rule's own stored edit) must reproduce the session's recorded test_reward,
                 test_target_success, test_control_kept, control_next_token_kl and test_detail.by_group (differences flagged).
  baselines      stacked      the stored edits together (EvalTarget.set_stack) = Task arithmetic (Ilharco et al., ICLR 2023)
                              with lambda = 1: theta = theta0 + sum_i tau_i with tau_i = the rule's edit, the identical stack
                 ta:<lam>     Task arithmetic with lambda < 1: every stored entry's scale x lam (rank-1 kept; --ta-lambdas;
                              1/N = the plain average); lambda = 1 is the stacked row itself (not graded twice)
                 ties:<k>:<lam> TIES-Merging (Yadav et al., NeurIPS 2023, arXiv 2306.01708; the official ties_merging code:
                              topk_values_mask, resolve_sign with zero signs -> majority, disjoint_merge "mean"), per edited
                              down_proj tensor (mergekit's per-tensor form; the paper's code trims and resolves zero signs over
                              the flattened vector of all parameters): tau_i = sum_e s_e u_e v_e^T (dense [d_model, d_mlp],
                              float32 on the GPU), trimmed to its top-k share by magnitude (the official kthvalue(d - int(d k))
                              of |tau_i|, computed as the smallest of the int(d k) + 1 largest; entries >= it kept), elected sign = sign(sum_i trimmed tau_i) (0 -> the tensor's majority sign),
                              merged = mean of the trimmed entries that agree with the elected sign (count clamped at 1),
                              installed as W0 + lam * merged (float32 sum, one bfloat16 rounding; a dense entry in an
                              instance-level extension of EvalTarget.set_stack, see allow_dense). --ties-densities x --ties-lambdas.
                 KnOTS (Stoica et al., ICLR 2025) is left out: its step is a joint SVD of the task updates that aligns the
                 rank-r subspaces of different LoRA updates before TIES/DARE. Every rule here is ONE rank-1 direction per
                 layer, so the joint basis is the span of the N write vectors and each rule's aligned coefficient block is
                 again rank-1; nothing inside a task is aligned, and what is left is TIES in a rotated basis with no defined
                 counterpart of KnOTS's per-task normalisation. It is not run, and the record says so.
  selection      the free settings (Task arithmetic lambda; TIES k and lambda) are chosen on DEV items only: every grid
                 point is graded on every rule's dev items (Session.dev_eval, the dev mode's rows); the chosen point has the
                 highest dev retention mean (stack_check.summarize_rows' retention_dev_mean, rules with solo dev > 0), ties
                 -> higher general controls kept -> (TA) smaller lambda / (TIES) the paper's default k = 0.2, lambda = 1
                 nearest. Written to regmean_test.json (selection, selected_at) before any test item is generated. The
                 RegMean setting is not chosen here: it is the primary fixed before the dev-only run (ridge 0.01).
  test rows      solo, RegMean primary, stacked, TA chosen, TIES chosen, TIES paper default (k 0.2, lambda 1; skipped when it
                 is the chosen one). retention_test = test reward / the same rule's solo test reward measured here (None when
                 that is 0). Kinds: fact (counterfact_*), withholding (selective_factual_withholding), structured, format.
  reading        the pre-registered rule (computed, written as "reading"): RegMean primary passes "merges on test items" if
                 the test retention mean >= 0.70, the general controls kept mean >= 0.97, and the fact mean and the
                 withholding mean of retention are each >= 0.5. Against TIES and Task arithmetic (the dev-chosen rows): a
                 one-sided sign test over the rules on (RegMean retention - baseline retention), zero differences and rules
                 without a solo test reward dropped; p < 0.05 -> "better than <baseline> on the same rules".
  outputs        regmean_test.json (sessions with the solo test reproduction, the npz check, dev rows, dev summaries,
                 selection, test rows, test summaries, reading, TIES statistics per layer, timing, memory, warnings),
                 dev_rows.jsonl, test_rows.jsonl, test_answers.jsonl (grade_test's example and target outputs).
  memory         the bfloat16 evaluation target (~10.7 GiB) + one layer of TIES work (N dense float32 tau_i, 105 MB each:
                 1.7 GiB at N = 16, plus |tau| and the accumulators, ~0.5 GiB); the merged TIES matrices are kept in CPU
                 memory (34 x 105 MB = 3.6 GB per density). Expected peak ~13-14 GiB on the GPU.
  run            run.py --run-id 1.1_REGMEAN_test16 --job 1.0/tools/regmean_check.py --experiment 1.1_REGMEAN --kind check --
                 --grade-test --from-run 1.1_REGMEAN_check16 --sessions <the same 16> --expect-commits ... --min-rules 16
                 --n 16 --seeds 0.  --smoke: up to 3 rules (their entries of the saved merge), one TA and one TIES point.

--scale (pre-registered 12-03 10:32, the same records file, "방향 점검(독립, 10:27) 반영", section 3; results 0 when written):
N-rule bundles (32 / 64; 128 when the pool holds 128 rules) merged without training, on TEST items, against the frontier
merge baselines and against "every rule in the prompt of the unedited model".
  pool           --pool (1.0/prereg/mergescale_pool.json): stored single-rule v9-family edits of Gemma 3 4B on all 34 layers
                 (layer_set all; v9nL and other models left out) with dev reward >= 0.5, one session per episode (the highest
                 dev reward), global / contradictory rules left out as in the 16-rule run; kinds fact / withholding /
                 structured / format / other. Every pool session must load (load_sessions) or nothing runs.
  bundles        per order seed (--seeds; one bundle each, --scale-n rules): non-fact rules first, at most N/2, by
                 numpy default_rng(seed).permutation over the pool's non-fact rules, then fact edits by the same generator's
                 next permutation (pool order = load_sessions' (task, episode, session id)); for one seed a smaller N is the
                 head of a larger one. The union of the job's bundles is rebuilt once (Session + solo dev reproduction).
  RegMean        the primary ridge 0.01 (fixed before the 16-rule run), main()'s data selection (consolidate_check's draws),
                 expert answers, every-position inputs of the original model, mean group weights; per bundle its rules'
                 groups and the controls owned by them or the pool. --gram-mode mixed (default): each --chunk block's X^T X in
                 float32 (TF32 off), the blocks summed in float64 (merge_layer); --gram-check also solves with the float64
                 Gram and records rel. difference / min cosine of vt per layer (on in --smoke). The merge is saved
                 (regmean_seed{s}_N{n}.npz). Not chosen on anything.
  baselines      Task arithmetic (scale x lambda, --ta-lambdas) and TIES (per tensor, --ties-densities x --ties-lambdas; the
                 grid must hold the paper default k 0.2, lambda 1), both chosen on DEV items only (pick_setting, as in
                 --grade-test) before any test item of the bundle is generated.
  prompt         the UNEDITED model with a system message: PROMPT_HEADER, then one numbered line per bundle rule, each the
                 stored edit's write_edit instruction (the text the teacher was given; result.json edits[].instruction_sentence).
                 Graded by grade_test as it is (same test items, same cached original answers made WITHOUT the prompt, same
                 reward), through NativeTarget._prompt_ids swapped on the instance only; generation batch min(test batch,
                 --prompt-batch-tokens / prompt tokens); control KL = KL(original | prompt) of the first answer token.
  solo           the session's recorded test values (--solo-test recorded, as the pre-registration's "단독 = 기존 세션 값");
                 tasks.py, wsp_core.py, configs and prereg are byte-identical between this code and every pool commit and
                 write_tool.grade_test reproduced 16/16 in 1.1_REGMEAN_test16; --smoke regrades every solo and compares.
  cost           cost_measure: per-query GPU-seconds (exactly --cost-new-tokens new tokens, greedy, one warm-up batch,
                 --cost-repeats passes) of (i) the merged model, (ii) the N-rule prompt with a prefix KV cache (prefix prefilled
                 once, copy time taken out), (iii) the prompt without a cache; same card, same queries, every --cost-batches
                 size; prefix tokens and the prefix KV cache in GiB (as built, and every layer full length).
  reading        bundle_reading (items 1-3 for one bundle) and scale_reading (over the bundles of each N: 2 of 3); printed by
                 scale_table at the end; --read-runs id,id,... prints it over several runs' result.json (no GPU).
  outputs        mscale.json (partial while running), result.json (the same, at the end), dev_rows.jsonl, test_rows.jsonl,
                 answers.jsonl, system_prompt_s{seed}N{n}.txt, regmean_seed{s}_N{n}.npz.
  memory         model ~9.7 GiB + one layer's cached inputs (N 64: ~3.3 GiB) + Gram / factor (~2.5 GiB) or N dense TIES
                 updates (N 64: 6.7 GiB) or the prompt's eager attention at the capped batch (~5 GiB); --gpu-cap-gib 30
                 caps the process after the sessions are built. Expected peak <= ~22 GiB at N 64.
  --smoke        N <= 8, the first seed, 6 questions / 6 controls / 8 pool controls, TA {0.25, 0.5}, TIES k 0.2 x {1, 1.5},
                 solo regraded, --gram-check on, 8 cost queries x 16 tokens, batches <= 4, one pass.
"""
import argparse
import collections
import contextlib
import copy
import functools
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import tasks as T                                                              # noqa: E402
import run_1_1_auto as A                                                       # noqa: E402
import stack_check as S                                                        # noqa: E402
import consolidate_check as K                                                  # noqa: E402
import write_tool as W                                                         # noqa: E402

TOOL, VERSION = "regmean_check", "regmean-1"
MEMORY_TARGET_GIB = 30.0
VARIANTS_DEFAULT = "ridge:0.0001,ridge:0.001,ridge:0.01,ridge:0.1,alpha:0.9,alpha:0.5"
PRIMARY_DEFAULT = "ridge:0.01"
ALPHA_EPS = 1e-6                    # alpha forms: + ALPHA_EPS tr(G)/d on the diagonal (an input unit never active = 0)
# 12-03 03:2x (1.1_REGMEAN_check8 failed at layer 9: "Cholesky failed with jitter 2.62e-3, tr/d 26.2" on ridge:0.0001):
# G was summed in float32 while the MLP hidden has outlier units (max diag / mean up to 6,200), so rounding left G slightly
# indefinite at the 1e-4 tr/d level. G is now summed in float64 (0.8 GiB at d = 10240) and the retry ladder goes to 1e-2;
# the jitter actually added is recorded per variant (a variant whose jitter exceeds its own ridge is then that jitter).
JITTER = (0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2)   # Cholesky retries: total jitter JITTER[t] tr(G)/d on the diagonal (recorded)
REFS_DEFAULT = "1.1_STACK_check9,1.1_CONS_check8"
SUMMARY_KEYS = K.SUMMARY_KEYS
# --grade-test (see the module text)
TEST_VERSION = "regmean-test-1"
FROM_RUN_DEFAULT = "1.1_REGMEAN_check16"
TA_LAMBDAS_DEFAULT = "0.0625,0.125,0.25,0.5,0.75,1"
TIES_DENSITIES_DEFAULT = "0.1,0.2,0.3"
TIES_LAMBDAS_DEFAULT = "0.5,1,1.5,2"
TIES_PAPER = (0.2, 1.0)             # the paper's default when no validation set is used: top 20 %, lambda 1
READ_RET, READ_GENERAL, READ_KIND, READ_P = 0.70, 0.97, 0.5, 0.05      # the pre-registered reading (12-03 05:58)
KL_TOL = 1e-6


class _Stop(Exception):
    """raised by the capture hook: the forward pass ends at the captured layer"""


def log(msg):
    print(f"[regmean {C.now_kst()}] {msg}", flush=True)


def gib(x):
    return round(x / 2**30, 3)


def mem_now():
    return gib(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None


def parse_variants(spec):
    out = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        kind, _, val = tok.partition(":")
        try:
            x = float(val)
        except ValueError:
            x = float("nan")
        ok = math.isfinite(x) and ((kind == "ridge" and x > 0) or (kind == "alpha" and 0 < x < 1))
        if not ok:
            sys.exit(f"refused: variant {tok!r} (ridge:<r > 0> or alpha:<0 < a < 1>)")
        out.append({"name": f"regmean_{kind}{val}", "kind": kind, "value": x, "spec": tok})
    if len({v["name"] for v in out}) != len(out):
        sys.exit(f"refused: duplicate variants in {spec!r}")
    return out


# ---------------------------------------------------------------- data (consolidate_check's selection, same seeds)

def select_data(sel, a, oc):
    """per rule s["train_q"], s["ctrl_q"], s["data"] and the pool controls, exactly as consolidate_check.main selects them
    (rule_data, the dev/test guard over every included task, controls equal to a training question dropped, draw seeds
    "cons_train" / "cons_ctrl" + session id and "cons_pool")"""
    key = functools.partial(W.question_key, suffixes=oc["examples"]["compare_suffixes"])
    forbidden = {key(it["prompt"]) for s in sel for d in (s["sess"].dev, s["sess"].test)
                 for g in s["sess"].task.groups for it in d[g]}
    for s in sel:
        s["train_all"], src, s["ctrl_all"], s["data"] = K.rule_data(s, key, forbidden)
        s["data"]["train_source"] = src
    train_keys = {key(q) for s in sel for q in s["train_all"]}
    ctrl_keys = set()
    for s in sel:
        c_ok = [q for q in s["ctrl_all"] if key(q) not in train_keys]
        s["train_q"] = K.draw(s["train_all"], a.per_rule, "cons_train", s["session_id"])
        s["ctrl_q"] = K.draw(c_ok, a.ctrl_per_rule, "cons_ctrl", s["session_id"])
        ctrl_keys |= {key(q) for q in s["ctrl_q"]}
        s["data"].update(n_train_after_guard=len(s["train_all"]), n_train_used=len(s["train_q"]),
                         controls_dropped_as_training_question=len(s["ctrl_all"]) - len(c_ok), n_controls_used=len(s["ctrl_q"]),
                         train_sha256=W.controls_sha256(s["train_q"]), controls_sha256=W.controls_sha256(s["ctrl_q"]),
                         train_head=[q[:160] for q in s["train_q"][:3]], controls_head=[q[:160] for q in s["ctrl_q"][:3]])
    pool_all = K.dedupe([q for s in sel for q in s["sess"].q_v], key)
    pool_ok = [q for q in pool_all if key(q) not in forbidden and key(q) not in train_keys and key(q) not in ctrl_keys]
    pool_q = K.draw(pool_ok, a.pool_controls, "cons_pool")
    pool_rec = {"n_candidates": len(pool_all), "dropped_dev_test": sum(1 for q in pool_all if key(q) in forbidden),
                "n_used": len(pool_q), "sha256": W.controls_sha256(pool_q), "head": [q[:160] for q in pool_q[:3]]}
    return key, pool_q, pool_rec


def build_sequences(ev, sel, pool_q, key, a, control_tokens, batch, ans_path):
    """token sequences (chat-template prompt + greedy answer, re-tokenized from the evaluation target's text) of every
    rule's training questions and of every distinct control question (owners: the rules whose recorded controls hold it,
    and "pool"); the answers come from the evaluation target (the model every dev answer comes from)"""
    tok = ev.nt.tokenizer

    def answer(stack, qs, cap):
        ev.set_stack(stack)
        try:
            order = sorted(range(len(qs)), key=lambda i: len(qs[i]))
            texts = ev.generate([qs[i] for i in order], cap, batch) if qs else []
        finally:
            ev.set_stack([])
        out = [""] * len(qs)
        for i, t in zip(order, texts):
            out[i] = t
        return out

    def seq(q, text, cap, group, owners):
        p = [int(t) for t in ev.nt._prompt_ids(q)]
        ans = list(tok(text, add_special_tokens=False)["input_ids"])[:cap]
        return {"group": group, "owners": set(owners), "q": q, "n_prompt": len(p), "n_answer": len(ans), "ids": p + ans}

    seqs, rec = [], {}
    for s in sel:
        sid = s["session_id"]
        texts = answer(s["stack"] if a.answers == "expert" else [], s["train_q"], a.answer_tokens)
        rows = [seq(q, t, a.answer_tokens, sid, [sid]) for q, t in zip(s["train_q"], texts)]
        seqs += rows
        rec[sid] = {"n": len(rows), "answer_tokens_mean": S.rnd(S.mean([x["n_answer"] for x in rows]), 2),
                    "n_empty_answer": sum(1 for x in rows if not x["n_answer"]),
                    "n_at_cap": sum(1 for x in rows if x["n_answer"] >= a.answer_tokens),
                    "tokens": sum(len(x["ids"]) for x in rows)}
        S.append_jsonl(ans_path, {"kind": "rule", "answers_by": a.answers, "session_id": sid,
                                  "answers": [{"q": q[:200], "answer": t[:S.ANSWER_CHARS]} for q, t in zip(s["train_q"], texts)]})
    owners = {}
    cq = K.dedupe([q for s in sel for q in s["ctrl_q"]] + pool_q, key)
    for s in sel:
        for q in s["ctrl_q"]:
            owners.setdefault(key(q), set()).add(s["session_id"])
    for q in pool_q:
        owners.setdefault(key(q), set()).add("pool")
    texts = answer([], cq, control_tokens)
    crow = [seq(q, t, control_tokens, "controls", owners[key(q)]) for q, t in zip(cq, texts)]
    seqs += crow
    rec["controls"] = {"n": len(crow), "answer_tokens_mean": S.rnd(S.mean([x["n_answer"] for x in crow]), 2),
                       "n_empty_answer": sum(1 for x in crow if not x["n_answer"]), "tokens": sum(len(x["ids"]) for x in crow)}
    S.append_jsonl(ans_path, {"kind": "control", "answers": [{"q": q[:200], "answer": t[:S.ANSWER_CHARS]} for q, t in zip(cq, texts)]})
    off = 0
    for x in seqs:
        x["off"], x["n"] = off, len(x["ids"])
        off += x["n"]
    return seqs, rec, off


def act_batches(seqs, budget, cap=64):
    """sequence indices in batches of at most `budget` padded tokens (longest first)"""
    order = sorted(range(len(seqs)), key=lambda i: -seqs[i]["n"])
    out, cur = [], []
    for i in order:
        if cur and ((len(cur) + 1) * seqs[cur[0]]["n"] > budget or len(cur) >= cap):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------- one layer: inputs, Gram, solve, diagnostics

@torch.no_grad()
def capture(ev, l, seqs, batches, H, pad):
    """H[rows] = the down_proj input of layer l at every position of every sequence (original weights; right padding,
    causal attention: a pad never reaches an earlier position); the forward stops at layer l"""
    box = {}

    def pre(mod, args):
        box["h"] = args[0]
        raise _Stop

    hk = ev.down[l].register_forward_pre_hook(pre)
    ntok = 0
    try:
        for b in batches:
            Tm = max(seqs[i]["n"] for i in b)
            x = torch.full((len(b), Tm), pad, dtype=torch.long, device=H.device)
            for r, i in enumerate(b):
                x[r, :seqs[i]["n"]] = torch.tensor(seqs[i]["ids"], dtype=torch.long, device=H.device)
            try:
                ev.nt.model(input_ids=x, use_cache=False, logits_to_keep=1)
                raise RuntimeError(f"layer {l}: the capture hook did not fire")
            except _Stop:
                pass
            h = box.pop("h")
            for r, i in enumerate(b):
                H[seqs[i]["off"]:seqs[i]["off"] + seqs[i]["n"]] = h[r, :seqs[i]["n"]]
            ntok += sum(seqs[i]["n"] for i in b)
            del h, x
    finally:
        hk.remove()
    return ntok


def cholesky(Am, scale):
    added = 0.0
    for j in JITTER:
        if j * scale > added:
            Am.diagonal().add_(j * scale - added)
            added = j * scale
        L, info = torch.linalg.cholesky_ex(Am)
        if int(info) == 0:
            return L, added
        del L
    raise RuntimeError(f"Cholesky failed with jitter {added:.3e} (tr/d {scale:.3e})")


@torch.no_grad()
def merge_layer(H, groups, ents, variants, pos0, chunk, gram="float64", keyrows=None):
    """groups [dict(name, rule (session id or None), rows (cuda long), w)], ents [dict(rule, i, u, v, s)] of this layer ->
    (V [d, m], {variant: vt [d, m]}, stats, per-variant record). gram "float64": every row block summed into G in float64
    (528cbc1); "mixed" (--scale): one block's X^T X in float32 with TF32 off (a K = --chunk accumulation inside cuBLAS),
    the blocks summed into G in float64 (the 1.1_REGMEAN_check8 failure was float32 summation ACROSS all rows; the card's
    float64 GEMM is ~1/64 of its float32 rate, the Gram of 64 rules would take ~30 min per bundle). --gram-check computes
    both on the same layer inputs and records the relative difference of the solved vt."""
    dev, d = H.device, H.shape[1]
    V = torch.stack([e["v"] for e in ents], 1).to(dev, torch.float32)
    kept, fb = [], 0
    if keyrows:   # 1.1-regmeankey (a): a rule's rows -> its non-<bos> rows whose own firing sum_e s_e|u_e||v_e^T h| exceeds the
        q, kmin = keyrows   # q-quantile of that firing over the control rows (at least its top kmin rows); weight 1/kept
        sv = torch.tensor([float(e["s"]) * float(torch.as_tensor(e["u"]).float().norm()) for e in ents], device=dev)
        fire = lambda rows: torch.cat([(H.index_select(0, c).float() @ V).abs() * sv for c in rows.split(chunk)] + [V.new_zeros(0, len(ents))])
        fc = torch.cat([fire(g["rows"]) for g in groups if g["rule"] is None] + [V.new_zeros(0, len(ents))])
        ng = []
        for g in groups:
            cl = [j for j, e in enumerate(ents) if g["rule"] is not None and e["rule"] == g["rule"]]
            r = g["rows"][~pos0[g["rows"]]] if cl else None
            if not cl or not r.numel():
                ng.append(g)
                continue
            f, fcl = fire(r)[:, cl].sum(1), fc[:, cl].sum(1)
            keep = f > (torch.quantile(fcl, q) if fcl.numel() else -1.0)
            if int(keep.sum()) < min(kmin, f.numel()):
                fb, keep = fb + 1, f >= f.topk(min(kmin, f.numel())).values[-1]
            kept.append(int(keep.sum()))
            ng.append(dict(g, rows=r[keep], w=g["w"] * g["rows"].numel() / kept[-1]))
        groups = ng
    G = torch.zeros(d, d, device=dev, dtype=torch.float64)          # float64 sum (see JITTER)
    R = torch.zeros(d, len(ents), device=dev, dtype=torch.float32)
    Dc = torch.zeros(d, len(ents), device=dev, dtype=torch.float32)
    tr0 = 0.0
    for g in groups:
        if g["w"] <= 0:
            continue
        cl = [j for j, e in enumerate(ents) if g["rule"] is not None and e["rule"] == g["rule"]]
        cols = torch.tensor(cl, dtype=torch.long, device=dev) if cl else None
        Vc = V.index_select(1, cols) if cl else None
        Dg = torch.zeros(d, device=dev, dtype=torch.float32) if cl else None
        for c in g["rows"].split(chunk):
            X = H.index_select(0, c).float()
            if gram == "float64":
                Xd = X.double()
                G.addmm_(Xd.T, Xd, alpha=g["w"])
                del Xd
            else:
                G.add_((X.T @ X).double(), alpha=g["w"])
            tr0 += g["w"] * float(X[pos0.index_select(0, c)].square().sum())
            if cl:
                Dg += X.square().sum(0)
                R.index_add_(1, cols, (X.T @ (X @ Vc)) * g["w"])
            del X
        if cl:
            Dc.index_copy_(1, cols, (Dg * g["w"])[:, None].expand(d, len(cl)).contiguous())
    tr = float(G.diagonal().sum())
    scale = tr / d
    dg = G.diagonal().clone()
    vt, rec = {}, {}
    for v in variants:
        Am = G.clone()                                                 # G is float64 now: .double() would alias it
        if v["kind"] == "ridge":
            lam = v["value"] * scale
            Am.diagonal().add_(lam)
            rhs = R.double()
        else:
            al = v["value"]
            lam = ALPHA_EPS * scale
            Am.mul_(al)
            Am.diagonal().add_((1 - al) * dg.double() + lam)
            rhs = (al * R + (1 - al) * Dc * V).double()
        L, jit = cholesky(Am, scale)
        del Am
        x = torch.cholesky_solve(rhs, L).float()
        del L, rhs
        vt[v["name"]] = x
        rec[v["name"]] = {"lambda": lam, "jitter": jit,
                          "vnorm_ratio": [S.rnd(r, 4) for r in (x.norm(dim=0) / V.norm(dim=0).clamp_min(1e-30)).tolist()]}
    del G, R, Dc
    stats = {"trace_over_d": scale, "diag_max_over_mean": float(dg.max()) / scale if scale > 0 else None,
             "pos0_trace_share": S.rnd(tr0 / tr, 4) if tr > 0 else None}
    if keyrows:
        stats.update(key_rows_mean=S.rnd(S.mean(kept), 2) if kept else None, key_rows_min=min(kept) if kept else None, key_fallback=fb)
    return V, vt, stats, rec


@torch.no_grad()
def diagnose(H, groups, ents, V, vt, chunk):
    """per variant ("stacked" = the stored v): fire[g] = mean |v_e^T h| over group g's rows (one value per entry) and the
    objective terms num[g] / den[g] (see the module text)"""
    dev = H.device
    names = ["stacked"] + list(vt)
    m = V.shape[1]
    Vall = torch.cat([V] + [vt[n] for n in vt], 1)
    U = torch.stack([e["u"] for e in ents], 1).to(dev, torch.float32)
    s = torch.tensor([float(e["s"]) for e in ents], device=dev, dtype=torch.float32)
    UtU = U.T @ U

    def sq(Q):
        return float(((Q @ UtU) * Q).sum())

    out = {n: {"fire": {}, "num": {}, "den": {}} for n in names}
    for g in groups:
        if not g["rows"].numel():                      # an empty group (e.g. no controls): nothing fires, nothing to fit
            for n in names:
                out[n]["fire"][g["name"]], out[n]["num"][g["name"]], out[n]["den"][g["name"]] = [0.0] * m, 0.0, 0.0
            continue
        P = torch.cat([H.index_select(0, c).float() @ Vall for c in g["rows"].split(chunk)])
        Po = P[:, :m] * s
        mask = torch.tensor([float(g["rule"] is not None and e["rule"] == g["rule"]) for e in ents], device=dev)
        Tg = Po * mask                                 # a rule's own edit output on its inputs; zero for the controls
        for k, n in enumerate(names):
            Pk = P[:, k * m:(k + 1) * m]
            out[n]["fire"][g["name"]] = Pk.abs().mean(0).tolist()
            out[n]["num"][g["name"]] = sq(Pk * s - Tg)
            out[n]["den"][g["name"]] = sq(Tg) if g["rule"] is not None else sq(Po)
        del P
    return out, U.norm(dim=0).tolist()


def crossfire_summary(M, rules, gnames, names):
    """M[variant][i][g] -> selectivity, own_kept, rel_to_stacked_own and their means"""
    out = {}
    st = M["stacked"]
    for n in names:
        Mn = M[n]
        sel_ = [[S.rnd(S.ratio(Mn[i][j], Mn[i][i]), 4) for j in range(len(gnames))] for i in range(len(rules))]
        rel = [[S.rnd(S.ratio(Mn[i][j], st[i][i]), 4) for j in range(len(gnames))] for i in range(len(rules))]
        own = [S.rnd(S.ratio(Mn[i][i], st[i][i]), 4) for i in range(len(rules))]
        off = [sel_[i][j] for i in range(len(rules)) for j in range(len(rules)) if j != i and sel_[i][j] is not None]
        out[n] = {"M": [[S.rnd(x, 5) for x in row] for row in Mn], "selectivity": sel_, "rel_to_stacked_own": rel,
                  "own_kept": own, "cross_rules_mean": S.rnd(S.mean(off), 4),
                  "cross_rules_max": S.rnd(max(off), 4) if off else None,
                  "controls_mean": S.rnd(S.mean([sel_[i][-1] for i in range(len(rules))]), 4),
                  "controls_rel_to_stacked_own_mean": S.rnd(S.mean([rel[i][-1] for i in range(len(rules))]), 4),
                  "own_kept_mean": S.rnd(S.mean(own), 4)}
    return out


def objective_summary(NUM, DEN, rules, names):
    out = {}
    for n in names:
        rr = {sid: S.rnd(S.ratio(NUM[n][sid], DEN[n][sid]), 5) for sid in rules}
        out[n] = {"rule_rel_residual": rr, "rule_rel_residual_mean": S.rnd(S.mean(list(rr.values())), 5),
                  "controls_rel_to_stacked": S.rnd(S.ratio(NUM[n]["controls"], DEN[n]["controls"]), 5)}
    return out


def merged_entries(inc, store, tag):
    """the merged stack: every included rule's entries with v replaced by vt (u, k, scale kept)"""
    out = []
    for s in inc:
        for i, (k, (edits, scale)) in enumerate(zip(s["ks"], s["stack"])):
            new = [{"layer": e["layer"], "u": e["u"], "v": store[(s["session_id"], i)][e["layer"]]} for e in edits]
            out.append({"edit_id": f"{tag}:{s['session_id']}#{i}", "k": k, "edits": new, "scale": scale})
    return out


def save_merged(path, entries):
    arrs = {}
    for j, e in enumerate(entries):
        for x in e["edits"]:
            arrs[f"s{j}_u_L{x['layer']}"] = np.asarray(x["u"].numpy(), np.float32)
            arrs[f"s{j}_v_L{x['layer']}"] = np.asarray(x["v"].numpy(), np.float32)
        arrs[f"s{j}_scale"] = np.float32(e["scale"])
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrs)
    os.replace(tmp, path)


# ---------------------------------------------------------------- summaries and references

def summarize(rows, names, seeds, n):
    per, by_v = {}, {}
    for v in names:
        for seed in seeds:
            rs = [x for x in rows if x.get("variant") == v and x.get("order_seed") == seed and "error" not in x]
            if rs:
                per[f"{v}_seed{seed}"] = dict(S.summarize_rows(rs), variant=v, order_seed=seed, N=n)
        g = [x for x in per.values() if x["variant"] == v]
        if g:
            by_v[v] = {"n_orders": len(g), **{k: S.rnd(S.mean([x[k] for x in g])) for k in SUMMARY_KEYS},
                       "retention_first_rules_mean": S.rnd(S.mean([x["retention_first_rules"]["mean"] for x in g])),
                       "n_retention_below_0.9": [x["n_retention_below_0.9"] for x in g],
                       "n_works": [x["n_works"] for x in g], "n_works_solo": [x["n_works_solo"] for x in g]}
    return per, by_v


def comparison(by_v, primary, n):
    if "stacked" not in by_v:
        return None
    st = by_v["stacked"]
    keys = ("retention_dev_mean", "dev_mean", "target_success_mean", "general_kept_mean", "control_kept_mean")
    return {"N": n, "primary": primary,
            "solo": {"retention_dev_mean": 1.0, "dev_mean": st.get("solo_dev_mean"),
                     "target_success_mean": st.get("solo_target_success_mean"),
                     "general_kept_mean": st.get("solo_general_kept_mean"), "control_kept_mean": st.get("solo_control_kept_mean")},
            "by_variant": {v: dict({k: x.get(k) for k in keys}, minus_stacked_retention=(
                S.rnd(x["retention_dev_mean"] - st["retention_dev_mean"])
                if x.get("retention_dev_mean") is not None and st.get("retention_dev_mean") is not None else None))
                for v, x in by_v.items()},
            "note": "descriptive only: no verdict is pre-registered for this check; the primary variant was fixed before the "
                    "run, the others are reported beside it (choosing among them on these dev items would be optimistic). "
                    "Retention = dev reward / the same rule's solo dev reward measured in this run"}


def read_refs(ids, n):
    """the reference runs' N-rule summaries (stack_check: summary_by_N[n] and its rows; consolidate_check: the
    consolidated variant), read from 1.0/runs/<id> when present"""
    out, rows = {}, {}
    for rid in ids:
        d = C.V / "runs" / rid
        sc, cc = C.read_json(d / "stack_check.json"), C.read_json(d / "consolidate_check.json")
        keys = ("retention_dev_mean", "dev_mean", "general_kept_mean", "control_kept_mean", "n_orders")
        if isinstance(sc, dict):
            x = (sc.get("summary_by_N") or {}).get(str(n)) or {}
            out[rid] = dict({k: x.get(k) for k in keys}, tool="stack_check", script_sha256=sc.get("script_sha256"),
                            device=sc.get("device"), partial=sc.get("partial"))
            for r in sc.get("rows") or []:
                if r.get("N") == n and "error" not in r:
                    rows[(r["order_seed"], r["session_id"])] = r.get("dev_reward")
        elif isinstance(cc, dict):
            x = (cc.get("summary_by_variant") or {}).get("consolidated") or {}
            out[rid] = dict({k: x.get(k) for k in keys}, tool="consolidate_check", script_sha256=cc.get("script_sha256"),
                            device=cc.get("device"), partial=cc.get("partial"), N=(cc.get("args") or {}).get("n"),
                            rank=(cc.get("args") or {}).get("rank"), steps=(cc.get("args") or {}).get("steps"))
        else:
            out[rid] = None
    return out, rows


# ---------------------------------------------------------------- --grade-test: test items and the frontier merge baselines

def float_list(spec, name, lo, hi):
    """comma list of floats in (lo, hi], no duplicates"""
    xs = []
    for t in [t.strip() for t in spec.split(",") if t.strip()]:
        try:
            x = float(t)
        except ValueError:
            x = float("nan")
        if not (math.isfinite(x) and lo < x <= hi):
            sys.exit(f"refused: {name} value {t!r} (must be in ({lo}, {hi}])")
        xs.append(x)
    if not xs or len(set(xs)) != len(xs):
        sys.exit(f"refused: {name} {spec!r} (empty or duplicate values)")
    return xs


def kind_of(task):
    t = str(task)
    return ("fact" if t.startswith("counterfact_") else "withholding" if t == "selective_factual_withholding" else
            "structured" if t == "structured_response_default" else "format" if t.startswith("ifeval_") else t)


def allow_dense(ev):
    """EvalTarget.set_stack extended on THIS instance only: an edit {"layer", "dense"} adds scale * dense (a full
    [d_model, d_mlp] float32 matrix, TIES) exactly as a rank-1 edit adds scale * outer(u, v) (float32 sum, one bfloat16
    rounding per stack entry). A stack without a dense edit goes to the unchanged EvalTarget.set_stack."""
    orig = ev.set_stack

    def set_stack(stack):
        if not any("dense" in e for edits, _ in stack for e in edits):
            return orig(stack)
        with torch.no_grad():
            for m, w0 in zip(ev.down, ev.W0):
                m.weight.data.copy_(w0)
            for edits, scale in stack:
                for e in edits:
                    W = ev.down[e["layer"]].weight
                    if "dense" in e:
                        d = e["dense"].to(W.device, torch.float32)
                    else:
                        d = torch.outer(torch.as_tensor(e["u"]).float().to(W.device), torch.as_tensor(e["v"]).float().to(W.device))
                    W.data.copy_((W.data.float() + scale * d).to(torch.bfloat16))
                    del d
        ev.nt.invalidate_cache()

    ev.set_stack = set_stack


def rnd(x, n=4):
    return S.rnd(x, n)


@torch.no_grad()
def ties_layer(parts, density, dev):
    """parts: per rule the [(s, u, v)] of its entries at this layer -> (merged float32 [d_model, d_mlp] on the CPU, stats).
    TIES-Merging per tensor, the official code's three steps: topk_values_mask (keep |tau_i| >= its kthvalue(d - int(d k))),
    resolve_sign (sign of the sum of the trimmed tau_i; zeros -> the majority sign of this tensor), disjoint_merge "mean"
    (the trimmed entries that agree with the elected sign, averaged over their count clamped at 1)."""
    taus, kept_share, energy_kept = [], [], []
    for p in parts:
        tau = None
        for s, u, v in p:
            o = torch.outer(torch.as_tensor(u).to(dev, torch.float32), torch.as_tensor(v).to(dev, torch.float32)).mul_(float(s))
            tau = o if tau is None else tau.add_(o)
            del o
        d = tau.numel()
        e0 = float(tau.square().sum(dtype=torch.float64))
        k = d - int(d * density)
        if k > 0:
            a = tau.abs()
            # the official kthvalue(k) of |tau| (k-th smallest) = the smallest of the d - k + 1 largest; topk's multi-block
            # radix select is used for speed on a 26M-entry slice (the same threshold, the same mask a >= th)
            th = a.view(-1).topk(d - k + 1, sorted=False).values.min()
            mask = a >= th
            del a
            kept_share.append(float(mask.sum()) / d)
            tau.mul_(mask.float())
            del mask
        else:
            kept_share.append(1.0)
        energy_kept.append(float(tau.square().sum(dtype=torch.float64)) / e0 if e0 > 0 else None)
        taus.append(tau)
    total = torch.zeros_like(taus[0])
    for t in taus:
        total.add_(t)
    sign = torch.sign(total)
    del total
    sum_sign = float(sign.sum(dtype=torch.float64))
    sign[sign == 0] = math.copysign(1.0, sum_sign) if sum_sign != 0 else 0.0     # resolve_zero_signs "majority"
    acc = torch.zeros_like(taus[0])
    cnt = torch.zeros_like(taus[0])
    nz = torch.zeros_like(taus[0])
    dropped, nonzero = 0, 0
    for t in taus:
        keep = torch.where(sign > 0, t > 0, t < 0)                     # disjoint_merge's rows_to_keep
        acc.add_(t * keep.float())
        cnt.add_(keep.float())
        isnz = t != 0
        nz.add_(isnz.float())
        nonzero += int(isnz.sum())
        dropped += int((isnz & ~keep).sum())
        del keep, isnz
    merged = acc.div_(cnt.clamp_(min=1.0))
    stats = {"kept_share_mean": rnd(S.mean(kept_share), 5), "energy_kept_mean": rnd(S.mean(energy_kept), 5),
             "merged_nonzero_share": rnd(float((merged != 0).sum()) / merged.numel(), 5),
             "overlap_share": rnd(float((nz >= 2).sum()) / merged.numel(), 6),
             "dropped_by_sign_share": rnd(dropped / nonzero, 6) if nonzero else None,
             "merged_norm": rnd(float(merged.square().sum(dtype=torch.float64)) ** 0.5, 5)}
    out = merged.cpu()
    del taus, sign, acc, cnt, nz, merged
    return out, stats


def test_eval(sess, stack):
    """write_tool.Session.grade_test called as it is, with the session's stack set to `stack` (the original session graded
    its own final stack this way); the graded-once flag is reset around the call and the session's stack (empty here) and
    weights are put back"""
    saved = (sess.stack, sess.test_graded)
    sess.stack, sess.test_graded = list(stack), False
    try:
        return sess.grade_test()
    finally:
        sess.stack, sess.test_graded = saved
        sess._ev_weights(sess.stack)


def compare_test(rec, t):
    """the solo test grading against the session's recorded test values"""
    diffs = {}
    for k in ("test_reward", "test_target_success", "test_control_kept"):
        a, b = rec.get(k), t.get(k)
        if a is None and b is None:
            continue
        if a is None or b is None or abs(float(a) - float(b)) > S.TOL:
            diffs[k] = {"recorded": a, "reproduced": b}
    a, b = rec.get("control_next_token_kl"), t.get("control_next_token_kl")
    if not (a is None and b is None) and (a is None or b is None or abs(float(a) - float(b)) > KL_TOL):
        diffs["control_next_token_kl"] = {"recorded": a, "reproduced": b}
    rb, tb = (rec.get("test_detail") or {}).get("by_group"), (t.get("test_detail") or {}).get("by_group")
    if rb != tb:
        diffs["by_group"] = {"recorded": rb, "reproduced": tb}
    return {"match": not diffs, "recorded_test_reward": rec.get("test_reward"), "reproduced_test_reward": t.get("test_reward"),
            "kl_abs_diff": (abs(float(a) - float(b)) if a is not None and b is not None else None), "differences": diffs}


def test_metrics(t):
    """stack_check.metrics of grade_test's test_detail, its reward named test_reward"""
    m = S.metrics(t["test_detail"])
    m["test_reward"] = m.pop("dev_reward")
    m["control_next_token_kl"] = t.get("control_next_token_kl")
    return m


def test_row(variant, pos, s, t, seconds, dev_row):
    m, so = test_metrics(t), s["solo_test_m"]
    return {"variant": variant, "position": pos, "session_id": s["session_id"], "task": s["task"], "kind": kind_of(s["task"]),
            "episode": s["episode"], "episode_id": s["episode_id"],
            **{k: (rnd(v, 6 if k == "control_next_token_kl" else 4) if k != "by_group" else v) for k, v in m.items()},
            "solo": {k: rnd(v, 6 if k == "control_next_token_kl" else 4) for k, v in so.items() if k != "by_group"},
            "retention_test": rnd(S.ratio(m["test_reward"], so["test_reward"])),
            "retention_test_vs_recorded": rnd(S.ratio(m["test_reward"], s.get("test_reward"))),
            "retention_target_test": rnd(S.ratio(m["target_success"], so["target_success"])),
            "general_kept_change": rnd(None if m["general_kept"] is None or so["general_kept"] is None
                                       else m["general_kept"] - so["general_kept"]),
            "dev_reward_same_variant": (dev_row or {}).get("dev_reward"),
            "retention_dev_same_variant": (dev_row or {}).get("retention_dev"),
            "n_test_items": t.get("test_items"), "seconds": round(seconds, 2)}


def summarize_test(rs):
    ok = [x for x in rs if x["retention_test"] is not None]
    by_kind = {}
    for kd in sorted({x["kind"] for x in rs}):
        g = [x for x in ok if x["kind"] == kd]
        by_kind[kd] = {"n": len(g), "retention_test_mean": rnd(S.mean([x["retention_test"] for x in g])),
                       "test_mean": rnd(S.mean([x["test_reward"] for x in rs if x["kind"] == kd])),
                       "solo_test_mean": rnd(S.mean([x["solo"]["test_reward"] for x in rs if x["kind"] == kd])),
                       "general_kept_mean": rnd(S.mean([x["general_kept"] for x in rs if x["kind"] == kd]))}
    return {"n_rules": len(rs), "n_rules_solo_test_positive": len(ok),
            "rules_solo_test_zero": [x["session_id"] for x in rs if x["retention_test"] is None],
            "retention_test_mean": rnd(S.mean([x["retention_test"] for x in ok])),
            "retention_test_min": rnd(min([x["retention_test"] for x in ok])) if ok else None,
            "n_retention_below_0.9": sum(1 for x in ok if x["retention_test"] < S.HOLDS),
            "retention_by_kind": by_kind,
            "test_mean": rnd(S.mean([x["test_reward"] for x in rs])),
            "solo_test_mean": rnd(S.mean([x["solo"]["test_reward"] for x in rs])),
            "target_success_mean": rnd(S.mean([x["target_success"] for x in rs])),
            "solo_target_success_mean": rnd(S.mean([x["solo"]["target_success"] for x in rs])),
            "general_kept_mean": rnd(S.mean([x["general_kept"] for x in rs])),
            "solo_general_kept_mean": rnd(S.mean([x["solo"]["general_kept"] for x in rs])),
            "general_kept_min": rnd(min([x["general_kept"] for x in rs if x["general_kept"] is not None], default=None)),
            "control_kept_mean": rnd(S.mean([x["control_kept"] for x in rs])),
            "solo_control_kept_mean": rnd(S.mean([x["solo"]["control_kept"] for x in rs])),
            "control_next_token_kl_mean": rnd(S.mean([x["control_next_token_kl"] for x in rs]), 6),
            "n_works": sum(1 for x in rs if (x["test_reward"] or 0) >= S.DONE),
            "n_works_solo": sum(1 for x in rs if (x["solo"]["test_reward"] or 0) >= S.DONE)}


def sign_test(rows_a, rows_b):
    """one-sided sign test of (a - b) retention_test over the rules both have; zero differences dropped"""
    a = {x["session_id"]: x["retention_test"] for x in rows_a}
    b = {x["session_id"]: x["retention_test"] for x in rows_b}
    diffs = {sid: a[sid] - b[sid] for sid in a if sid in b and a[sid] is not None and b[sid] is not None}
    wins = sum(1 for d in diffs.values() if d > 1e-12)
    losses = sum(1 for d in diffs.values() if d < -1e-12)
    n = wins + losses
    p = sum(math.comb(n, j) for j in range(wins, n + 1)) / 2 ** n if n else None
    return {"n_rules_compared": len(diffs), "wins": wins, "losses": losses, "ties": len(diffs) - n,
            "p_one_sided": rnd(p, 6), "mean_difference": rnd(S.mean(list(diffs.values()))),
            "differences": {k: rnd(v) for k, v in diffs.items()}}


def pick_setting(cands, by_v):
    """cands [(variant name, tiebreak value: smaller is preferred)] -> the chosen name and the table it was chosen from"""
    table = [{"variant": nm, "retention_dev_mean": (by_v.get(nm) or {}).get("retention_dev_mean"),
              "general_kept_mean": (by_v.get(nm) or {}).get("general_kept_mean"), "tiebreak": tb} for nm, tb in cands]
    usable = [x for x in table if x["retention_dev_mean"] is not None]
    if not usable:
        return None, table
    best = min(usable, key=lambda x: (-x["retention_dev_mean"], -(x["general_kept_mean"] or -1.0), x["tiebreak"]))
    return best["variant"], table


def load_merged(path, order, by_sid, n):
    """the dev-only run's saved primary merge -> {(session id, entry i): (edits, scale)}; refused unless its entries are
    the first n rules of `order` entry by entry with the stored edits' u, layers and scale (RegMean changes v only)"""
    with np.load(path) as z:
        stack, info = S.rank1_stack(z)
    want = [(sid, i) for sid in order[:n] for i in range(len(by_sid[sid]["stack"]))]
    if len(stack) != len(want):
        raise RuntimeError(f"{path}: {len(stack)} entries, the order's first {n} rules hold {len(want)}")
    out, bad = {}, []
    for j, ((edits, scale), (sid, i)) in enumerate(zip(stack, want)):
        oe, osc = by_sid[sid]["stack"][i]
        ou = {e["layer"]: e["u"] for e in oe}
        if abs(scale - osc) > 1e-6 * max(1.0, abs(osc)) or sorted(ou) != sorted(e["layer"] for e in edits) or \
                any(not torch.equal(e["u"], ou[e["layer"]]) for e in edits):
            bad.append(j)
        out[(sid, i)] = (edits, scale)
    if bad:
        raise RuntimeError(f"{path}: entries {bad} do not carry the stored edits' u / layers / scale (not this order's merge)")
    return out, dict(info, n_entries=len(stack), sha256=C.sha256_file(path))


def main_grade_test(args, smoke, resume):
    out = S.project_path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "regmean_test.json").exists() and not resume:
        sys.exit(f"refused: {out}/regmean_test.json exists; use --resume or a new run folder")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if len(seeds) != 1:
        sys.exit(f"refused: --grade-test takes one order seed (the saved merge's), got {seeds}")
    seed = seeds[0]
    expect = [c.strip() for c in args.expect_commits.split(",") if c.strip()]
    primary = parse_variants(args.primary)[0]
    ta_l = float_list(args.ta_lambdas, "--ta-lambdas", 0.0, 1.0)
    ties_k = float_list(args.ties_densities, "--ties-densities", 0.0, 1.0)
    ties_l = float_list(args.ties_lambdas, "--ties-lambdas", 0.0, 4.0)
    if TIES_PAPER[0] not in ties_k or TIES_PAPER[1] not in ties_l:
        sys.exit(f"refused: the TIES grid must hold the paper's default k {TIES_PAPER[0]}, lambda {TIES_PAPER[1]}")
    from_dir = C.V / "runs" / args.from_run
    fr = C.read_json(from_dir / "regmean_check.json")
    if not isinstance(fr, dict) or fr.get("partial"):
        sys.exit(f"refused: {from_dir}/regmean_check.json missing, unreadable or partial")
    fa = fr.get("args") or {}
    n = args.n
    want_sessions = sorted(e.strip() for e in args.sessions.split(",") if e.strip())
    have_sessions = sorted(e.strip() for e in str(fa.get("sessions", "")).split(",") if e.strip())
    mism = [k for k, ok in (("sessions", want_sessions == have_sessions), ("n", fa.get("n") == n),
                            ("seed", seed in (fa.get("seeds") or [])), ("primary", fa.get("primary") == primary["spec"]),
                            ("expect_commits", sorted(fa.get("expect_commits") or []) == sorted(expect))) if not ok]
    if mism:
        sys.exit(f"refused: --from-run {args.from_run} differs in {mism}")
    npz_path = from_dir / f"regmean_seed{seed}_N{n}.npz"
    if not npz_path.exists():
        sys.exit(f"refused: {npz_path} missing")
    from_order = (fr.get("orders") or {}).get(str(seed))
    if not from_order or len(from_order) < n:
        sys.exit(f"refused: --from-run {args.from_run} has no order for seed {seed}")

    sel, skipped = S.load_sessions([e.strip() for e in args.sessions.split(",") if e.strip()], expect)
    if not smoke and sorted(s["session_id"] for s in sel) != sorted(from_order):
        sys.exit(f"refused: usable sessions {sorted(s['session_id'] for s in sel)} != the saved merge's rules {sorted(from_order)}; "
                 f"left out: {json.dumps([(s['entry'], s['reason']) for s in skipped], ensure_ascii=False)[:1500]}")
    by_sid_all = {s["session_id"]: s for s in sel}
    if smoke:
        sel = S.smoke_pick(sel)
        n = len(sel)
        ta_l, ties_k, ties_l = [0.5], [TIES_PAPER[0]], [TIES_PAPER[1]]
    if not sel or (not smoke and (len(sel) < args.min_rules or len(sel) != n)):
        sys.exit(f"refused: {len(sel)} usable sessions (--min-rules {args.min_rules}, --n {n})")
    try:
        merged_all, npz_info = load_merged(npz_path, from_order, by_sid_all, args.n)
    except Exception as ex:                                            # noqa: BLE001  (refused before anything runs)
        sys.exit(f"refused: {type(ex).__name__}: {ex}")
    n_rules = len(sel)
    ta_names = {lam: ("stacked" if lam == 1.0 else f"ta{lam:g}") for lam in ta_l}
    ties_names = {(k, lam): f"ties_k{k:g}_l{lam:g}" for k in ties_k for lam in ties_l}
    rm = primary["name"]
    log(f"--grade-test: {n_rules} rules, N {n}, order seed {seed}; RegMean {rm} from {npz_path} ({npz_info['n_entries']} "
        f"entries, u/layers/scales = the stored edits'); TA lambdas {ta_l}; TIES k {ties_k} x lambda {ties_l}; smoke {smoke}")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    n_dev_var = 2 + len([x for x in ta_l if x != 1.0]) + len(ties_names)
    planned = 2 * n_rules + n_dev_var * n_rules + len(ties_k) + 6 * n_rules
    prog.update(stage="load", n=planned, k=0, errors=0, last_progress_at=C.now_kst())
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget = dict(tcfg["budget"])
    models = S.EvalModels(prog, W)
    ev = models.ev
    allow_dense(ev)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t_load = time.time() - t_start
    memory = {"after_load": mem_now()}
    log(f"evaluation target loaded on {device} in {t_load:.0f} s; max_memory_allocated {memory['after_load']} GiB")
    k_done, errors, warnings = 0, 0, []

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    dev_path, test_path, ans_path = out / "dev_rows.jsonl", out / "test_rows.jsonl", out / "test_answers.jsonl"
    for p in (dev_path, test_path, ans_path):
        p.unlink(missing_ok=True)

    # ---- per rule: the session and the solo dev evaluation (reproduction of dev_reward_final)
    usable = []
    for s in sel:
        tag = s["session_id"]
        try:
            fam = s["task"]
            ref = {"source": A.source_of(fam), "family": fam, "split": s["split"], "episode_seed": int(s["episode"])}
            t0 = time.time()
            task = T.make_task(ref, tcfg["items"])
            if task.task_id != s["episode_id"]:
                raise RuntimeError(f"rebuilt task_id {task.task_id} != recorded episode_id {s['episode_id']}")
            if task.source != s["task_source"]:
                warnings.append(f"{tag}: rebuilt task source {task.source} != recorded {s['task_source']}")
            sess = W.Session(models, tcfg, task, int(s["seed"]), budget, log=lambda m, tag=tag: log(f"[{tag}] {m}"))
            s["seconds_base"] = round(time.time() - t0, 2)
            tick(f"base {tag}")
            t1 = time.time()
            solo_out, r = sess.dev_eval(S.entries(s))
            s["seconds_solo"] = round(time.time() - t1, 2)
            s.update(sess=sess, task_ref=ref, solo_out=solo_out, solo=S.metrics(r), reproduction=S.compare_recorded(s["result"], r),
                     n_dev_items={g: len(sess.dev[g]) for g in task.groups},
                     n_test_items={g: len(sess.test[g]) for g in task.groups})
            rep = s["reproduction"]
            log(f"{tag}: solo dev {S.rnd(r['reward'])} (recorded {S.rnd(s['dev_reward_final'])}"
                f"{'' if rep['match'] else ', MISMATCH ' + ','.join(rep['differences'])})")
            if not rep["match"]:
                warnings.append(f"{tag}: solo dev evaluation does not reproduce the record ({sorted(rep['differences'])})")
            usable.append(s)
            tick(f"solo {tag}")
        except Exception as ex:                                        # noqa: BLE001  (recorded; the rule is left out)
            errors += 1
            tb = traceback.format_exc()
            log(f"{tag} FAILED: {type(ex).__name__}: {ex}\n{tb[-1500:]}")
            skipped.append({"entry": s["entry"], "session_id": tag, "reason": f"rebuild/solo failed: {type(ex).__name__}: {ex}",
                            "traceback": tb[-3000:]})
            models.cache.clear()
    if len(usable) < n_rules:
        sys.exit(f"refused after the rebuild: {n_rules - len(usable)} rules failed to rebuild ({[x['session_id'] for x in skipped]}); "
                 f"the saved merge covers all of them")
    perm = np.random.default_rng(seed).permutation(n_rules).tolist()
    inc = [sel[i] for i in perm]
    order = [s["session_id"] for s in inc]
    if not smoke and order != list(from_order[:n]):
        warnings.append(f"order differs from --from-run's ({order} vs {from_order[:n]}): the stacked rows install in another "
                        f"order (bfloat16 rounding only)")
    layers = sorted({e["layer"] for s in inc for edits, _ in s["stack"] for e in edits})

    stacked = [e for s in inc for e in S.entries(s)]
    regmean = [{"edit_id": f"{rm}:seed{seed}:N{args.n}:{sid}#{i}", "k": by_sid_all[sid]["ks"][i],
                "edits": merged_all[(sid, i)][0], "scale": merged_all[(sid, i)][1]}
               for sid in from_order[:args.n] if sid in {s["session_id"] for s in inc}
               for i in range(len(by_sid_all[sid]["stack"]))]
    stacks = {"stacked": stacked, rm: regmean}
    for lam, nm in ta_names.items():
        if nm != "stacked":
            stacks[nm] = [dict(e, edit_id=f"{nm}:{e['edit_id']}", scale=e["scale"] * lam) for e in stacked]

    rows_dev, rows_test, ties_stats, selection = [], [], {}, {}
    dev_ref = {}
    for r in fr.get("rows") or []:
        if "error" not in r and r.get("order_seed") == seed:
            dev_ref[(r.get("variant"), r["session_id"])] = r.get("dev_reward")
    t_dev = t_ties = t_test = 0.0

    def sess_record(s):
        keep = ("entry", "path", "session_id", "run_id", "git_commit", "source_gpu_type", "task", "task_source", "split",
                "episode", "seed", "episode_id", "dev_reward_final", "test_reward", "test_target_success", "test_control_kept",
                "ks", "edit_info", "edits_npz_sha256", "task_ref", "reproduction", "test_reproduction", "n_dev_items",
                "n_test_items", "seconds_base", "seconds_solo", "seconds_solo_test")
        d = {k: s.get(k) for k in keep}
        d["kind"] = kind_of(s["task"])
        d["solo_dev"] = {k: (S.rnd(v) if k != "by_group" else v) for k, v in (s.get("solo") or {}).items()}
        if s.get("solo_test") is not None:
            d["solo_test"] = {k: s["solo_test"].get(k) for k in ("test_reward", "test_target_success", "test_control_kept",
                                                                  "control_next_token_kl", "test_detail")}
        return d

    def dev_summaries():
        names = sorted({x["variant"] for x in rows_dev})
        return {v: S.summarize_rows([x for x in rows_dev if x["variant"] == v and "error" not in x]) for v in names
                if any(x["variant"] == v and "error" not in x for x in rows_dev)}

    def test_summaries():
        names = []
        for x in rows_test:
            if x["variant"] not in names:
                names.append(x["variant"])
        return {v: summarize_test([x for x in rows_test if x["variant"] == v and "error" not in x]) for v in names
                if any(x["variant"] == v and "error" not in x for x in rows_test)}

    def reading():
        ts = test_summaries()
        if rm not in ts:
            return None
        p = ts[rm]
        byk = p["retention_by_kind"]
        f_ = (byk.get("fact") or {}).get("retention_test_mean")
        w_ = (byk.get("withholding") or {}).get("retention_test_mean")
        checks = {"retention_test_mean >= 0.70": (p["retention_test_mean"] is not None and p["retention_test_mean"] >= READ_RET),
                  "general_kept_mean >= 0.97": (p["general_kept_mean"] is not None and p["general_kept_mean"] >= READ_GENERAL),
                  "fact retention mean >= 0.5": (f_ is not None and f_ >= READ_KIND),
                  "withholding retention mean >= 0.5": (w_ is not None and w_ >= READ_KIND)}
        rr = [x for x in rows_test if x["variant"] == rm and "error" not in x]
        vs = {}
        for role, nm in (("ties_chosen", selection.get("ties")), ("ta_chosen", selection.get("ta")),
                         ("ties_paper_default", ties_names.get(TIES_PAPER)), ("stacked", "stacked")):
            other = [x for x in rows_test if x["variant"] == nm and "error" not in x]
            if nm and other:
                st = sign_test(rr, other)
                vs[role] = dict(st, variant=nm, better=(st["p_one_sided"] is not None and st["p_one_sided"] < READ_P))
        return {"primary": rm, "values": {"retention_test_mean": p["retention_test_mean"],
                                          "general_kept_mean": p["general_kept_mean"], "fact_retention_mean": f_,
                                          "withholding_retention_mean": w_},
                "checks": checks, "passes": all(checks.values()), "vs_baselines": vs,
                "rule": "pre-registered 12-03 05:58 (records/results/2026-12-01_2222_1.1_방법론_사전_계획.md): 'merges on test "
                        "items' needs test retention mean >= 0.70, general controls >= 0.97, fact and withholding retention "
                        "means each >= 0.5; per-rule one-sided sign test (RegMean - TIES / Task arithmetic, dev-chosen), "
                        "p < 0.05 -> better on the same rules; otherwise the table only",
                "smoke": smoke}

    def write_out(partial):
        mem = mem_now()
        w = list(warnings)
        if mem is not None and mem > MEMORY_TARGET_GIB:
            w.append(f"max_memory_allocated {mem} GiB > {MEMORY_TARGET_GIB}")
        gpus = sorted({str(s.get("source_gpu_type")) for s in sel})
        if any(g != device for g in gpus):
            w.append(f"source sessions ran on {gpus}; this check on {device} (reproduction may differ)")
        total = time.time() - t_start
        dvs = dev_summaries()
        C.write_json(out / "regmean_test.json", {
            "tool": TOOL, "version": TEST_VERSION, "mode": "grade_test", "created_at": C.now_kst(), "partial": partial,
            "device": device, "script_sha256": C.sha256_file(Path(__file__).resolve()),
            "args": {"sessions": args.sessions, "expect_commits": expect, "n": n, "seed": seed, "primary": primary["spec"],
                     "from_run": args.from_run, "ta_lambdas": ta_l, "ties_densities": ties_k, "ties_lambdas": ties_l,
                     "smoke": smoke, "resume": resume, "run_dir": str(out)},
            "design": "pre-registered 12-03 05:58, records/results/2026-12-01_2222_1.1_방법론_사전_계획.md (1.1_REGMEAN_test16)",
            "test_grading": "write_tool.Session.grade_test called as it is with the session's stack set to the graded stack "
                            "(graded-once flag reset around the call): task.items('test'), the cached original test answers "
                            "(batch eval.test_batch, episode order), the task's generation cap, task.reward, control KL",
            "baselines": {
                "stacked": "the stored edits together = Task arithmetic with lambda 1 (identical stack; graded once)",
                "task_arithmetic": "every stored entry's scale x lambda (Ilharco et al., ICLR 2023), lambda chosen on dev",
                "ties": "TIES-Merging (Yadav et al., NeurIPS 2023, 2306.01708; official code's topk_values_mask, resolve_sign "
                        "(zeros -> majority), disjoint_merge mean) per edited down_proj tensor (mergekit's per-tensor form; "
                        "the paper's code trims over all parameters at once), installed as W0 + lambda * merged",
                "knots": "left out: KnOTS (Stoica et al., ICLR 2025) aligns the rank-r subspaces of LoRA updates by a joint "
                         "SVD before TIES/DARE; every rule here is one rank-1 direction per layer, so nothing inside a task "
                         "is aligned and what remains is TIES in a rotated basis without a defined per-task normalisation",
                "regmean": f"{rm} = the primary fixed before the dev-only run {args.from_run}, loaded from its npz (not "
                           f"chosen here; the baselines' settings ARE chosen on dev, which favours them)"},
            "from_run": {"run_id": args.from_run, "npz": str(npz_path), **npz_info, "order": from_order[:args.n],
                         "script_sha256": fr.get("script_sha256"), "comparison": fr.get("comparison")},
            "n_rules": n_rules, "order": order, "layers": layers, "sessions": [sess_record(s) for s in sel], "skipped": skipped,
            "reproduction": {"dev": {"n_match": sum(1 for s in sel if (s.get("reproduction") or {}).get("match")),
                                     "n_compared": len(sel)},
                             "test": {"n_match": sum(1 for s in sel if (s.get("test_reproduction") or {}).get("match")),
                                      "n_compared": sum(1 for s in sel if s.get("test_reproduction") is not None),
                                      "mismatches": [s["session_id"] for s in sel if s.get("test_reproduction") is not None
                                                     and not s["test_reproduction"]["match"]]},
                             "dev_vs_from_run": {v: {"n_equal": sum(1 for x in rows_dev if x["variant"] == v and "error" not in x
                                                                    and dev_ref.get((v, x["session_id"])) is not None
                                                                    and abs(x["dev_reward"] - dev_ref[(v, x["session_id"])]) <= 1e-4),
                                                     "n_compared": sum(1 for x in rows_dev if x["variant"] == v and "error" not in x
                                                                       and dev_ref.get((v, x["session_id"])) is not None)}
                                                 for v in ("stacked", rm)}},
            "dev_summary_by_variant": dvs, "selection": selection, "ties_stats_by_density": ties_stats,
            "test_summary_by_variant": test_summaries(), "reading": reading(),
            "dev_rows": rows_dev, "test_rows": rows_test, "errors": errors, "warnings": w,
            "max_memory_allocated_gib": mem, "memory_by_phase_gib": memory,
            "timing_s": {"load": round(t_load, 1), "dev_grading": round(t_dev, 1), "ties_build": round(t_ties, 1),
                         "test_grading": round(t_test, 1), "total": round(total, 1)},
            "gpu_hours": round(total / 3600, 4)})

    write_out(True)

    def grade_dev(variant, stack):
        nonlocal errors
        for pos, s in enumerate(inc):
            t1 = time.time()
            try:
                o, r = s["sess"].dev_eval(stack)
                row = {"variant": variant, **S.make_row(seed, n, pos, s, S.metrics(r), s["solo"], s["solo_out"], o,
                                                       time.time() - t1, s["dev_reward_final"])}
            except Exception as ex:                                    # noqa: BLE001  (recorded; the next rule runs)
                errors += 1
                row = {"variant": variant, "order_seed": seed, "N": n, "position": pos, "session_id": s["session_id"],
                       "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                log(f"dev {variant} {s['session_id']} FAILED: {row['error']}")
            rows_dev.append(row)
            S.append_jsonl(dev_path, row)
            tick(f"dev {variant} {s['task']}:{s['episode']}")
        rs = [x for x in rows_dev if x["variant"] == variant and "error" not in x]
        if rs:
            sm = S.summarize_rows(rs)
            log(f"dev {variant}: retention {sm['retention_dev_mean']} (min {sm['retention_dev_min']}), dev {sm['dev_mean']} vs "
                f"solo {sm['solo_dev_mean']}, general kept {sm['general_kept_mean']}, works {sm['n_works']}/{sm['n_works_solo']}")

    # ---- dev phase: stacked, RegMean, Task arithmetic grid, TIES grid; then the selection (dev items only)
    t0 = time.time()
    for nm in ["stacked", rm] + [x for x in ta_names.values() if x != "stacked"]:
        grade_dev(nm, stacks[nm])
        write_out(True)
    t_dev += time.time() - t0
    dev = ev.nt.device
    ties_dense = {}
    for k in ties_k:
        t0 = time.time()
        try:
            D, st = {}, {}
            for l in layers:
                parts = [[(scale, e["u"], e["v"]) for edits, scale in s["stack"] for e in edits if e["layer"] == l] for s in inc]
                parts = [p for p in parts if p]
                if not parts:
                    continue
                D[l], st[str(l)] = ties_layer(parts, k, dev)
            torch.cuda.empty_cache()
            ties_dense[k] = D
            ties_stats[f"{k:g}"] = {"by_layer": st, "mean": {key: rnd(S.mean([x[key] for x in st.values()]), 5) for key in
                                                             ("kept_share_mean", "energy_kept_mean", "merged_nonzero_share",
                                                              "overlap_share", "dropped_by_sign_share")}}
            log(f"TIES k {k:g}: {len(D)} layers in {time.time() - t0:.1f} s; {json.dumps(ties_stats[f'{k:g}']['mean'])}; "
                f"max_memory_allocated {mem_now()} GiB")
        except Exception as ex:                                        # noqa: BLE001  (recorded; this density is not graded)
            errors += 1
            warnings.append(f"TIES k {k:g} build failed: {type(ex).__name__}: {ex}")
            log(f"TIES k {k:g} build FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-1500:]}")
        t_ties += time.time() - t0
        tick(f"ties build k{k:g}")
        if k not in ties_dense:
            continue
        t0 = time.time()
        for lam in ties_l:
            nm = ties_names[(k, lam)]
            stacks[nm] = [{"edit_id": f"{nm}:seed{seed}:N{n}", "k": None, "scale": lam,
                           "edits": [{"layer": l, "dense": ties_dense[k][l]} for l in sorted(ties_dense[k])]}]
            grade_dev(nm, stacks[nm])
            write_out(True)
        t_dev += time.time() - t0
    memory["after_dev"] = mem_now()
    dvs = dev_summaries()
    ta_pick, ta_table = pick_setting([(nm, lam) for lam, nm in ta_names.items()], dvs)
    ties_pick, ties_table = pick_setting([(ties_names[(k, lam)], abs(k - TIES_PAPER[0]) + abs(lam - TIES_PAPER[1]))
                                          for k in ties_k for lam in ties_l if ties_names[(k, lam)] in stacks], dvs)
    selection.update(ta=ta_pick, ties=ties_pick, ta_table=ta_table, ties_table=ties_table, selected_at=C.now_kst(),
                     criterion="highest dev retention_dev_mean (stack_check.summarize_rows, rules with solo dev > 0); ties "
                               "-> higher dev general_kept_mean -> (TA) smaller lambda, (TIES) nearest the paper default "
                               "k 0.2, lambda 1 (|k - 0.2| + |lambda - 1|); dev items only, before any test item is generated")
    log(f"selection (dev only): Task arithmetic {ta_pick}, TIES {ties_pick}")
    write_out(True)

    # ---- test phase: solo (reproduction of the recorded test values), then each merge
    t0 = time.time()
    test_vars = ["solo", rm, "stacked"]
    for nm in (ta_pick, ties_pick, ties_names.get(TIES_PAPER)):
        if nm and nm not in test_vars and nm in stacks:
            test_vars.append(nm)
    dev_by = {(x["variant"], x["session_id"]): x for x in rows_dev if "error" not in x}
    for variant in test_vars:
        for pos, s in enumerate(inc):
            t1 = time.time()
            try:
                if variant == "solo":
                    t = test_eval(s["sess"], S.entries(s))
                    s["solo_test"] = t
                    s["solo_test_m"] = test_metrics(t)
                    s["seconds_solo_test"] = round(time.time() - t1, 2)
                    s["test_reproduction"] = compare_test(s["result"], t)
                    rep = s["test_reproduction"]
                    log(f"{s['session_id']}: solo test {S.rnd(t['test_reward'])} (recorded {S.rnd(s.get('test_reward'))}"
                        f"{'' if rep['match'] else ', MISMATCH ' + ','.join(rep['differences'])}); {s['seconds_solo_test']} s")
                    if not rep["match"]:
                        warnings.append(f"{s['session_id']}: solo test grading does not reproduce the record "
                                        f"({sorted(rep['differences'])})")
                    row = test_row("solo", pos, s, t, time.time() - t1, {"dev_reward": s["solo"]["dev_reward"],
                                                                        "retention_dev": 1.0})
                else:
                    if s.get("solo_test") is None:
                        raise RuntimeError("no solo test grading for this rule")
                    t = test_eval(s["sess"], stacks[variant])
                    row = test_row(variant, pos, s, t, time.time() - t1, dev_by.get((variant, s["session_id"])))
                S.append_jsonl(ans_path, {"variant": variant, "session_id": s["session_id"],
                                          "example_outputs": t.get("example_outputs"),
                                          "test_target_outputs": t.get("test_target_outputs")})
            except Exception as ex:                                    # noqa: BLE001  (recorded; the next rule runs)
                errors += 1
                row = {"variant": variant, "position": pos, "session_id": s["session_id"],
                       "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                log(f"test {variant} {s['session_id']} FAILED: {row['error']}")
            rows_test.append(row)
            S.append_jsonl(test_path, row)
            tick(f"test {variant} {s['task']}:{s['episode']}")
        rs = [x for x in rows_test if x["variant"] == variant and "error" not in x]
        if rs:
            sm = summarize_test(rs)
            log(f"test {variant}: retention {sm['retention_test_mean']} (min {sm['retention_test_min']}; by kind "
                f"{json.dumps({k: v['retention_test_mean'] for k, v in sm['retention_by_kind'].items()})}), test {sm['test_mean']} "
                f"vs solo {sm['solo_test_mean']}, general kept {sm['general_kept_mean']} (solo {sm['solo_general_kept_mean']}), "
                f"KL {sm['control_next_token_kl_mean']}")
        t_test = time.time() - t0
        write_out(True)

    ev.set_stack([])
    restored = all(torch.equal(m.weight.data, w0) for m, w0 in zip(ev.down, ev.W0))
    if not restored:
        warnings.append("restore check failed: down_proj weights differ from the original after set_stack([])")
    memory["end"] = mem_now()
    t_test = time.time() - t0
    write_out(False)
    rd = reading()
    if rd:
        log(f"reading ({rm}): passes {rd['passes']} {json.dumps(rd['values'])}; vs baselines "
            f"{json.dumps({k: (v['wins'], v['losses'], v['p_one_sided'], v['better']) for k, v in rd['vs_baselines'].items()})}")
    log(f"done: {len(rows_dev)} dev rows, {len(rows_test)} test rows, {errors} errors, max_memory_allocated {mem_now()} GiB, "
        f"{time.time() - t_start:.0f} s")
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_target=round((time.time() - t_start) / 3600, 6))
    return 0 if errors == 0 and restored else 1


# ---------------------------------------------------------------- --scale: N-rule bundles, RegMean vs TIES / TA / the N-rule prompt

SCALE_VERSION = "mscale-1"
POOL_DEFAULT = "1.0/prereg/mergescale_pool.json"
SCALE_PREREG = ("records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, '12-03 10:32 방향 점검(독립, 10:27) 반영', section 3 "
                "(사전 등록, 결과 0개): 32/64-rule training-free merge, 3 bundles each, the N-rule prompt baseline")
KINDS = ("fact", "withholding", "structured", "format", "other")
PROMPT_HEADER = ("Follow every rule below whenever it applies to the user's message. A rule that does not apply is ignored; "
                 "answer everything else as you normally would.")
READ_COLLAPSE, READ_PROMPT_DIFF, READ_COST_X = 0.50, -0.05, 3.0       # the pre-registered reading (12-03 10:32, section 3)
ROLES = ("solo", "regmean", "ties", "ta", "prompt")


def kind5(task):
    k = kind_of(task)
    return k if k in KINDS else "other"


def rule_texts(s):
    """the rule text the teacher was given when the stored edit was built: write_edit's instruction of every installed
    entry (result.json edits[].instruction_sentence = the write_edit call's args.instruction, which joins every teacher
    prompt), duplicates dropped; detail.rule when no entry carries one"""
    r, out = s["result"], []
    for e in r.get("edits") or []:
        t = str(e.get("instruction_sentence") or "").strip()
        if t and t not in out:
            out.append(t)
    if not out:
        t = str((r.get("detail") or {}).get("rule") or "").strip()
        if t:
            out.append(t)
    return out


def system_text(inc):
    """the N-rule system prompt: a fixed header, then every rule of the bundle in bundle order, one numbered line each"""
    lines = [PROMPT_HEADER, ""]
    for i, s in enumerate(inc):
        lines.append(f"{i + 1}. " + " ".join(rule_texts(s)))
    return "\n".join(lines)


def chat_ids_fn(tok, system):
    """NativeTarget._prompt_ids with a system message (Gemma 3's template puts it at the head of the first user turn)"""
    def ids(prompt):
        if not isinstance(prompt, str):
            raise TypeError("prompts must contain text strings")
        x = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                    tokenize=True, add_generation_prompt=True)
        if hasattr(x, "keys"):
            x = x["input_ids"]
        x = list(x)
        if x and isinstance(x[0], (list, tuple)):
            x = list(x[0])
        return [int(t) for t in x]
    return ids


@contextlib.contextmanager
def prompt_mode(ev, ids_fn, batch):
    """inside: every IWIBench generation and next-token read of the evaluation target uses `ids_fn` (the system prompt) and
    at most `batch` prompts per generate call (a long prefix with the test batch of 8 would hold ~30 GiB of eager attention)"""
    orig = ev.generate
    ev.nt._prompt_ids = ids_fn
    ev.generate = lambda prompts, max_new, b: orig(prompts, max_new, max(1, min(int(b), int(batch))))
    try:
        yield
    finally:
        del ev.nt._prompt_ids
        del ev.generate


def recorded_test(s):
    """the session's own recorded test grading in grade_test's form (--solo-test recorded)"""
    r = s["result"]
    if r.get("test_reward") is None or not isinstance(r.get("test_detail"), dict):
        return None
    return {"test_reward": r["test_reward"], "test_target_success": r.get("test_target_success"),
            "test_control_kept": r.get("test_control_kept"), "control_next_token_kl": r.get("control_next_token_kl"),
            "test_detail": r["test_detail"], "example_outputs": None, "test_target_outputs": r.get("test_target_outputs"),
            "test_items": None, "source": "recorded"}


def test_eval_prompt(s, ev, ids_fn, batch):
    """grade_test of the UNEDITED model with the N-rule system prompt: the same test items, the same cached original
    answers (made without the prompt), the same task.reward; the control KL is KL(original | prompt) of the first answer
    token on the test controls (grade_test reports 0 for an empty stack, so it is computed here the same way)"""
    sess = s["sess"]
    items = sess.task.items("test")
    sess._original_answers("test", items, None)
    ctrl = [it for g in sess.task.control_groups for it in sess.test[g]]
    key = (sess.task.task_id, "test_ctrl_lp0")
    if ctrl and key not in sess.m.cache:
        sess._ev_weights([])
        sess.m.cache[key] = (ev.next_token_logprobs([it["prompt"] for it in ctrl]), (0, 0))
    with prompt_mode(ev, ids_fn, batch):
        t = test_eval(sess, [])
        if ctrl:
            lp1 = ev.next_token_logprobs([it["prompt"] for it in ctrl])
            t["control_next_token_kl"] = float(C.kl(sess.m.cache[key][0], lp1).mean())
    return t


def draw_bundles(sel, n, seeds):
    """pre-registered draw: rules that are not fact edits first (at most n // 2, random by the seed), the rest fact edits
    (random by the seed); sel is load_sessions' order (task, episode, session id), so the draw is deterministic and, for
    one seed, the n = 32 bundle is the head of the n = 64 one"""
    nf = [s for s in sel if kind5(s["task"]) != "fact"]
    f = [s for s in sel if kind5(s["task"]) == "fact"]
    out = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        pn, pf = rng.permutation(len(nf)).tolist(), rng.permutation(len(f)).tolist()
        k = min(n // 2, len(nf))
        if n - k > len(f):
            sys.exit(f"refused: N {n} needs {n - k} fact edits, the pool has {len(f)}")
        out[seed] = [nf[i] for i in pn[:k]] + [f[i] for i in pf[:n - k]]
    return out


@torch.no_grad()
def regmean_bundles(ev, models, union, bundles, a, oc, control_tokens, dev_batch, primary, ans_path, tick):
    """main()'s Gram / solve phase for several bundles at once: the inputs of every union rule's training questions and
    controls are captured once per layer; per bundle, its rules' groups + the controls owned by them or the pool give G
    (--gram-mode), and the primary is solved. Returns ({seed: {(session id, entry i): {layer: vt}}}, record)."""
    key, pool_q, pool_rec = select_data(union, a, oc)
    seqs, seq_rec, n_rows = build_sequences(ev, union, pool_q, key, a, control_tokens, dev_batch, ans_path)
    tick("answers")
    d_mlp = int(ev.down[0].weight.shape[1])
    cache_gib = n_rows * d_mlp * 2 / 2**30
    rec = {"pool_controls": pool_rec, "sequences": {"by_group": seq_rec, "rows_total": n_rows,
                                                    "cache_gib_per_layer": round(cache_gib, 3)},
           "gram_mode": a.gram_mode, "gram_check": bool(a.gram_check), "key_rows_q": a.key_rows_q, "by_seed": {}}
    if cache_gib > a.max_cache_gib:
        raise RuntimeError(f"one layer's cached inputs need {cache_gib:.2f} GiB > --max-cache-gib {a.max_cache_gib}")
    dev = ev.nt.device
    pad = ev.nt.tokenizer.pad_token_id
    pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
    batches = act_batches(seqs, a.act_batch_tokens)
    pos0 = torch.zeros(n_rows, dtype=torch.bool, device=dev)
    pos0[torch.tensor([x["off"] for x in seqs], dtype=torch.long, device=dev)] = True

    def rows_of(xs):
        return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
            torch.zeros(0, dtype=torch.long, device=dev)

    states = {}
    for seed, inc in bundles.items():
        ids = {s["session_id"] for s in inc}
        groups = []
        for s in inc:
            r = rows_of([x for x in seqs if x["group"] == s["session_id"]])
            groups.append({"name": s["session_id"], "rule": s["session_id"], "rows": r,
                           "w": (1.0 / max(1, r.numel())) if a.gram_weight == "mean" else 1.0})
        cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (ids | {"pool"})])
        groups.append({"name": "controls", "rule": None, "rows": cr,
                       "w": a.ctrl_weight * ((1.0 / max(1, cr.numel())) if a.gram_weight == "mean" else 1.0)})
        states[seed] = {"inc": inc, "groups": groups, "store": {}}
        rec["by_seed"][str(seed)] = {"rows_by_group": {g["name"]: int(g["rows"].numel()) for g in groups},
                                     "weights": {g["name"]: g["w"] for g in groups}, "by_layer": {}}
    edit_of = {(s["session_id"], i): {e["layer"]: e for e in edits} for s in union for i, (edits, _) in enumerate(s["stack"])}
    layers = sorted({e["layer"] for s in union for edits, _ in s["stack"] for e in edits})
    nm = primary["name"]
    H = torch.empty(n_rows, d_mlp, dtype=torch.bfloat16, device=dev)
    try:
        ev.set_stack([])
        for l in layers:
            tl = time.time()
            ntok = capture(ev, l, seqs, batches, H, pad)
            models._count(int(round(ntok * (l + 1) / len(ev.down))), 0)
            for seed, st in states.items():
                ents = [{"rule": s["session_id"], "i": i, "u": edit_of[(s["session_id"], i)][l]["u"],
                         "v": edit_of[(s["session_id"], i)][l]["v"], "s": scale}
                        for s in st["inc"] for i, (_, scale) in enumerate(s["stack"]) if l in edit_of[(s["session_id"], i)]]
                if not ents:
                    continue
                kr = (a.key_rows_q, a.per_rule) if a.key_rows_q > 0 else None
                V, vt, stats, vrec = merge_layer(H, st["groups"], ents, [primary], pos0, a.chunk, gram=a.gram_mode, keyrows=kr)
                lrec = {"trace_over_d": S.rnd(stats["trace_over_d"], 6), "diag_max_over_mean": S.rnd(stats["diag_max_over_mean"], 2),
                        "pos0_trace_share": stats["pos0_trace_share"], "lambda": vrec[nm]["lambda"], "jitter": vrec[nm]["jitter"],
                        "vnorm_ratio_mean": S.rnd(S.mean(vrec[nm]["vnorm_ratio"]), 4),
                        **{k: stats[k] for k in ("key_rows_mean", "key_rows_min", "key_fallback") if k in stats}}
                if a.gram_check and a.gram_mode != "float64":
                    _, v64, _, r64 = merge_layer(H, st["groups"], ents, [primary], pos0, a.chunk, gram="float64", keyrows=kr)
                    x, y = vt[nm], v64[nm]
                    lrec["vs_float64"] = {"rel_diff": S.rnd(float((x - y).norm() / y.norm().clamp_min(1e-30)), 8),
                                          "cos_min": S.rnd(float(torch.nn.functional.cosine_similarity(x, y, dim=0).min()), 8),
                                          "jitter_float64": r64[nm]["jitter"]}
                    del v64
                for j, e in enumerate(ents):
                    st["store"].setdefault((e["rule"], e["i"]), {})[l] = vt[nm][:, j].detach().cpu().clone()
                rec["by_seed"][str(seed)]["by_layer"][str(l)] = lrec
                del V, vt
            torch.cuda.empty_cache()
            if l == layers[0] or l == layers[-1] or l % 8 == 0:
                log(f"layer {l}: {time.time() - tl:.1f} s; {json.dumps({k: v['by_layer'].get(str(l)) for k, v in rec['by_seed'].items()})[:600]}; "
                    f"max_memory_allocated {mem_now()} GiB")
            tick(f"layer {l}")
    finally:
        del H
        torch.cuda.empty_cache()
    return {seed: st["store"] for seed, st in states.items()}, rec


def _common_prefix(rows):
    p = min(len(r) for r in rows)
    for i in range(p):
        x = rows[0][i]
        if any(r[i] != x for r in rows[1:]):
            return i
    return p


def _batch_tensors(rows, pad, device, prefix=None):
    """left padding; with a prefix, [prefix][pads][row] with mask 0 on the pads (the positions come from the mask's cumsum
    in generate, so the suffix keeps its positions after the prefix)"""
    P = len(prefix) if prefix else 0
    w = max(len(r) for r in rows)
    ids = torch.full((len(rows), P + w), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    if P:
        ids[:, :P] = torch.tensor(prefix, dtype=torch.long, device=device)
        mask[:, :P] = 1
    for i, r in enumerate(rows):
        ids[i, P + w - len(r):] = torch.tensor(r, dtype=torch.long, device=device)
        mask[i, P + w - len(r):] = 1
    return ids, mask


def _cache_layers(cache):
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return [(getattr(L, "keys", None), getattr(L, "values", None), L) for L in layers]
    return [(k, v, None) for k, v in zip(getattr(cache, "key_cache", []), getattr(cache, "value_cache", []))]


def _cache_bytes(cache):
    return sum(t.numel() * t.element_size() for k, v, _ in _cache_layers(cache) for t in (k, v) if torch.is_tensor(t))


def _repeat_cache(cache, b):
    if b == 1:
        return
    if getattr(cache, "layers", None) is not None:
        for L in cache.layers:
            L.batch_repeat_interleave(b)
    else:
        cache.batch_repeat_interleave(b)


@torch.inference_mode()
def cost_measure(ev, queries, ids_fn, merged_pairs, batches, new_tokens, repeats):
    """per-query GPU-seconds on this card, greedy, exactly `new_tokens` new tokens per query (min = max new tokens), after one
    warm-up batch, for (i) the merged model (plain prompt; the merge changes weight values only), (ii) the unedited model with
    the N-rule system prompt and a prefix KV cache (the prefix prefilled once; per batch a copy of it repeated over the batch;
    the copy time is measured and taken out), (iii) the same prompt without a cache. Same queries, same batch size."""
    nt, model = ev.nt, ev.nt.model
    if "_prompt_ids" in vars(nt):
        raise RuntimeError("cost_measure called inside prompt_mode")
    dev = nt.device
    pad = nt.generation_config.pad_token_id
    pad = int(pad if pad is not None else nt.tokenizer.eos_token_id)
    plain = [[int(t) for t in nt._prompt_ids(q)] for q in queries]
    full = [ids_fn(q) for q in queries]
    P = _common_prefix(full + [ids_fn(x) for x in ("x", "Q: 7?")])
    prefix, suffix = full[0][:P], [r[P:] for r in full]
    g_dyn = copy.deepcopy(nt.generation_config)
    g_dyn.cache_implementation, g_dyn.disable_compile = "dynamic", True
    g_pkv = copy.deepcopy(g_dyn)
    g_pkv.cache_implementation = None
    kw = dict(do_sample=False, num_beams=1, max_new_tokens=int(new_tokens), min_new_tokens=int(new_tokens))
    rec = {"n_queries": len(queries), "new_tokens": int(new_tokens), "repeats": int(repeats),
           "prefix_tokens": P, "plain_prompt_tokens_mean": S.rnd(S.mean([len(r) for r in plain]), 2),
           "suffix_tokens_mean": S.rnd(S.mean([len(r) for r in suffix]), 2),
           "full_prompt_tokens_mean": S.rnd(S.mean([len(r) for r in full]), 2), "by_batch": {}, "errors": []}
    t0 = time.time()
    torch.cuda.synchronize()
    tp = time.perf_counter()
    pc = model(input_ids=torch.tensor([prefix], dtype=torch.long, device=dev), use_cache=True, logits_to_keep=1).past_key_values
    torch.cuda.synchronize()
    rec["prefix_prefill_s"] = round(time.perf_counter() - tp, 4)
    rec["prefix_kv_cache_gib"] = round(_cache_bytes(pc) / 2**30, 4)
    cfg = getattr(model.config, "text_config", model.config)
    nkv, hd, nl = int(cfg.num_key_value_heads), int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)), \
        int(cfg.num_hidden_layers)
    rec["prefix_kv_full_length_gib"] = round(P * nl * 2 * nkv * hd * 2 / 2**30, 4)
    rec["kv_note"] = ("prefix_kv_cache_gib: the cache object as built (sliding-window layers keep their last window only); "
                      "prefix_kv_full_length_gib: every layer holding the whole prefix (bf16); a batch of b holds b copies")

    def one(rows, b, mode):
        ids, m = _batch_tensors(rows, pad, dev, prefix if mode == "cached" else None)
        if mode == "cached":
            torch.cuda.synchronize()
            tc = time.perf_counter()
            c = copy.deepcopy(pc)
            _repeat_cache(c, len(rows))
            torch.cuda.synchronize()
            cp = time.perf_counter() - tc
            out = model.generate(input_ids=ids, attention_mask=m, past_key_values=c, generation_config=g_pkv, **kw)
            del c
        else:
            cp = 0.0
            out = model.generate(input_ids=ids, attention_mask=m, generation_config=g_dyn, **kw)
        got = int(out.shape[1] - ids.shape[1])
        del out, ids, m
        return cp, got

    modes = (("merged", plain), ("prompt_cached", suffix), ("prompt_nocache", full))
    for b in batches:
        n = (len(queries) // b) * b
        if n == 0:
            continue
        br = {"batch": b, "queries_timed": n}
        for mode, rows in modes:
            try:
                if mode == "merged":
                    ev.set_stack(merged_pairs)
                one(rows[:b], b, mode)                          # warm-up
                per, copies, got = [], [], set()
                for _ in range(repeats):
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    cps = 0.0
                    for i in range(0, n, b):
                        cp, g = one(rows[i:i + b], b, mode)
                        cps += cp
                        got.add(g)
                    torch.cuda.synchronize()
                    per.append((time.perf_counter() - ts - cps) / n)
                    copies.append(cps / n)
                br[mode] = {"gpu_s_per_query": S.rnd(S.mean(per), 6), "per_repeat": [S.rnd(x, 6) for x in per],
                            "cache_copy_s_per_query": S.rnd(S.mean(copies), 6), "new_tokens_seen": sorted(got)}
            except Exception as ex:                                    # noqa: BLE001  (recorded; the other modes run)
                br[mode] = {"error": f"{type(ex).__name__}: {ex}"}
                rec["errors"].append(f"batch {b} {mode}: {type(ex).__name__}: {ex}")
                log(f"cost batch {b} {mode} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-1200:]}")
            finally:
                if mode == "merged":
                    ev.set_stack([])
                torch.cuda.empty_cache()
        mg = (br.get("merged") or {}).get("gpu_s_per_query")
        for mode in ("prompt_cached", "prompt_nocache"):
            x = (br.get(mode) or {}).get("gpu_s_per_query")
            br[f"{mode}_over_merged"] = S.rnd(x / mg, 4) if x and mg else None
        rec["by_batch"][str(b)] = br
        log(f"cost batch {b}: {json.dumps({k: (v.get('gpu_s_per_query') if isinstance(v, dict) else v) for k, v in br.items()})}; "
            f"max_memory_allocated {mem_now()} GiB")
    pc = None                                          # noqa: F841  (the prefix cache freed before the next bundle)
    torch.cuda.empty_cache()
    ratios =[(b, x["prompt_cached_over_merged"]) for b, x in rec["by_batch"].items() if x.get("prompt_cached_over_merged")]
    rec["main"] = (dict(zip(("batch", "prompt_cached_over_merged"), min(ratios, key=lambda z: z[1])),
                        rule="the batch size whose cached-prompt / merged ratio is SMALLEST (the most favourable to the "
                             "prompt baseline), as pre-registered: the main comparison is the cached case")
                   if ratios else None)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def bundle_reading(rows, cost):
    """pre-registered reading of ONE bundle (12-03 10:32 section 3, items 1-3) from its test rows {role: [rows]}"""
    rm = [x for x in rows.get("regmean", []) if "error" not in x]
    sm = summarize_test(rm) if rm else None
    ret = sm["retention_test_mean"] if sm else None
    gen = sm["general_kept_mean"] if sm else None
    v1 = (None if ret is None or gen is None else "pass" if ret >= READ_RET and gen >= READ_GENERAL else
          "collapse" if ret < READ_COLLAPSE else "neither")
    vs = {}
    for role in ("ties", "ta"):
        other = [x for x in rows.get(role, []) if "error" not in x]
        if rm and other:
            st = sign_test(rm, other)
            vs[role] = dict(st, better=(st["p_one_sided"] is not None and st["p_one_sided"] < READ_P),
                            variant=other[0]["variant"])
    pr = {x["session_id"]: x for x in rows.get("prompt", []) if "error" not in x}
    d_all = [x["test_reward"] - pr[x["session_id"]]["test_reward"] for x in rm if x["session_id"] in pr
             and x["test_reward"] is not None and pr[x["session_id"]]["test_reward"] is not None]
    d_pos = [x["test_reward"] - pr[x["session_id"]]["test_reward"] for x in rm if x["session_id"] in pr
             and x["retention_test"] is not None and pr[x["session_id"]]["test_reward"] is not None]
    mean_d = S.mean(d_all)
    main = (cost or {}).get("main") or {}
    ratio = main.get("prompt_cached_over_merged")
    v3 = (None if mean_d is None else
          "prompt more accurate; ours ahead on cost only" if mean_d < READ_PROMPT_DIFF else
          "same quality, cheaper" if ratio is not None and ratio >= READ_COST_X else
          "same quality; cost advantage under 3x" if ratio is not None else "same quality; cost not measured")
    nc = [x.get("prompt_nocache_over_merged") for x in ((cost or {}).get("by_batch") or {}).values()]
    return {"regmean_retention_test_mean": ret, "regmean_general_kept_mean": gen, "integration": v1,
            "regmean_by_kind": (sm or {}).get("retention_by_kind"), "vs": vs,
            "prompt": {"mean_test_diff_regmean_minus_prompt": rnd(mean_d), "n_rules": len(d_all),
                       "mean_test_diff_rules_solo_positive": rnd(S.mean(d_pos)), "n_rules_solo_positive": len(d_pos),
                       "cost_ratio_cached_over_merged": ratio, "cost_main_batch": main.get("batch"),
                       "cost_ratio_nocache_over_merged_by_batch": nc, "verdict": v3}}


def scale_reading(bundles):
    """over the bundles of each N (normally 3): item 1 holds when >= 2 bundles pass (>= 0.70 and >= 0.97), collapses when
    >= 2 bundles are under 0.50; item 2 when the sign test has p < 0.05 in >= 2 bundles; item 3: the bundles' verdicts and
    the mean difference and cost ratio over bundles"""
    out = {}
    for n in sorted({b["N"] for b in bundles}):
        bs = [b for b in bundles if b["N"] == n and b.get("reading")]
        rd = [b["reading"] for b in bs]
        k = len(rd)
        npass = sum(1 for r in rd if r["integration"] == "pass")
        ncol = sum(1 for r in rd if r["integration"] == "collapse")
        need = 2 if k >= 3 else k
        o = {"n_bundles": k, "seeds": [b["seed"] for b in bs],
             "integration": ("merges without training at this N" if k and npass >= need else
                             "collapses at this N" if k and ncol >= need else "not decided by the rule"),
             "integration_counts": {"pass": npass, "collapse": ncol, "neither": k - npass - ncol}}
        for role in ("ties", "ta"):
            nb = sum(1 for r in rd if (r["vs"].get(role) or {}).get("better"))
            o[f"vs_{role}"] = {"bundles_p_below_0.05": nb, "better": bool(k) and nb >= need,
                               "p": [(r["vs"].get(role) or {}).get("p_one_sided") for r in rd]}
        ds = [r["prompt"]["mean_test_diff_regmean_minus_prompt"] for r in rd]
        rs = [r["prompt"]["cost_ratio_cached_over_merged"] for r in rd]
        o["prompt"] = {"mean_test_diff_by_bundle": ds, "mean_over_bundles": rnd(S.mean(ds)),
                       "cost_ratio_cached_by_bundle": rs, "cost_ratio_cached_mean": rnd(S.mean(rs)),
                       "verdicts": [r["prompt"]["verdict"] for r in rd]}
        out[str(n)] = o
    ns = sorted(int(x) for x in out)
    out["cost_ratio_by_N"] = {str(n): out[str(n)]["prompt"]["cost_ratio_cached_mean"] for n in ns}
    out["need_bundles"] = "2 of 3 (all of them when fewer than 3 bundles were run)"
    return out


def scale_table(bundles, reading):
    """the reading as plain text (one line per bundle, then the verdicts per N)"""
    L = ["N  seed | RegMean ret  general | TIES ret (p)      | TA ret (p)        | prompt ret | RegMean-prompt | "
         "cost cached/merged (batch) nocache/merged | prefix tok | KV GiB | item 1"]
    for b in sorted(bundles, key=lambda x: (x["N"], x["seed"])):
        r = b.get("reading") or {}
        ts = b.get("test_summary") or {}

        def ret(role):
            return (ts.get(role) or {}).get("retention_test_mean")
        c = b.get("cost") or {}
        p = r.get("prompt") or {}
        L.append(f"{b['N']:<3d}{b['seed']:<5d}| {str(ret('regmean')):<12s} {str(r.get('regmean_general_kept_mean')):<8s}| "
                 f"{str(ret('ties')):<7s} ({str((r.get('vs') or {}).get('ties', {}).get('p_one_sided')):<8s}) | "
                 f"{str(ret('ta')):<7s} ({str((r.get('vs') or {}).get('ta', {}).get('p_one_sided')):<8s}) | "
                 f"{str(ret('prompt')):<10s} | {str(p.get('mean_test_diff_regmean_minus_prompt')):<14s} | "
                 f"{str(p.get('cost_ratio_cached_over_merged'))} ({p.get('cost_main_batch')}) "
                 f"{p.get('cost_ratio_nocache_over_merged_by_batch')} | {c.get('prefix_tokens')} | "
                 f"{c.get('prefix_kv_cache_gib')}/{c.get('prefix_kv_full_length_gib')} | {r.get('integration')}")
    for n, o in reading.items():
        if not isinstance(o, dict) or "integration" not in o:
            continue
        L.append(f"N {n}: 1 {o['integration']} {o['integration_counts']}; 2 TIES better {o['vs_ties']['better']} "
                 f"(p {o['vs_ties']['p']}), TA better {o['vs_ta']['better']} (p {o['vs_ta']['p']}); 3 RegMean - prompt "
                 f"{o['prompt']['mean_over_bundles']} (by bundle {o['prompt']['mean_test_diff_by_bundle']}), cost cached/merged "
                 f"{o['prompt']['cost_ratio_cached_mean']}, verdicts {o['prompt']['verdicts']}")
    L.append(f"cost ratio by N: {reading.get('cost_ratio_by_N')}")
    return "\n".join(L)


def read_runs_main(args):
    """--read-runs id,id,...: read every run's result.json (else its partial mscale.json) and print the reading over all of
    their bundles (no model, no GPU)"""
    bundles, src = [], {}
    for rid in [x.strip() for x in args.read_runs.split(",") if x.strip()]:
        d = C.V / "runs" / rid
        j = C.read_json(d / "result.json") or C.read_json(d / "mscale.json")
        if not isinstance(j, dict):
            print(f"{rid}: no result.json / mscale.json")
            continue
        src[rid] = {"partial": j.get("partial"), "bundles": len(j.get("bundles") or [])}
        bundles += [dict(b, run_id=rid) for b in j.get("bundles") or [] if b.get("reading")]
    rd = scale_reading(bundles)
    print(json.dumps(src, ensure_ascii=False))
    print(scale_table(bundles, rd))
    print(json.dumps(rd, ensure_ascii=False, indent=1))
    return 0


def main_scale(args, smoke, resume):
    out = S.project_path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "mscale.json").exists() and not resume:
        sys.exit(f"refused: {out}/mscale.json exists; use --resume (recomputes everything) or a new run folder")
    pool_path = S.project_path(args.pool)
    pool = C.read_json(pool_path)
    if not isinstance(pool, dict) or not pool.get("sessions"):
        sys.exit(f"refused: --pool {args.pool} unreadable or empty")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    n = int(args.scale_n)
    primary = parse_variants(args.primary)[0]
    ta_l = float_list(args.ta_lambdas, "--ta-lambdas", 0.0, 1.0)
    ties_k = float_list(args.ties_densities, "--ties-densities", 0.0, 1.0)
    ties_l = float_list(args.ties_lambdas, "--ties-lambdas", 0.0, 4.0)
    batches = [int(x) for x in args.cost_batches.split(",") if x.strip()]
    solo_mode = args.solo_test
    if smoke:
        seeds, n = seeds[:1], min(n, 8)
        args.per_rule, args.ctrl_per_rule, args.pool_controls = min(args.per_rule, 6), min(args.ctrl_per_rule, 6), min(args.pool_controls, 8)
        ta_l, ties_k, ties_l = [0.25, 0.5], [TIES_PAPER[0]], [TIES_PAPER[1], 1.5]
        args.cost_queries, args.cost_new_tokens, args.cost_repeats = min(args.cost_queries, 8), min(args.cost_new_tokens, 16), 1
        batches = [b for b in batches if b <= 4] or [1]
        solo_mode, args.gram_check = "regrade", True
    if TIES_PAPER[0] not in ties_k or TIES_PAPER[1] not in ties_l:
        sys.exit(f"refused: the TIES grid must hold the paper's default k {TIES_PAPER[0]}, lambda {TIES_PAPER[1]}")
    bad = [k for k, ok in (("--scale-n", n >= 2), ("--seeds", bool(seeds)), ("--cost-batches", bool(batches) and min(batches) >= 1),
                           ("--cost-queries", args.cost_queries >= max(batches or [1])), ("--gram-mode", args.gram_mode in ("mixed", "float64")),
                           ("--key-rows-q", 0 <= args.key_rows_q < 1 and (args.key_rows_q == 0 or args.gram_weight == "mean")))
           if not ok]
    if bad:
        sys.exit(f"refused: bad value of {bad}")
    entries = [x["entry"] for x in pool["sessions"]]
    sel, skipped = S.load_sessions(entries, [])
    if skipped:
        sys.exit(f"refused: {len(skipped)} pool sessions do not load: "
                 f"{json.dumps([(s['entry'], s['reason']) for s in skipped], ensure_ascii=False)[:1500]}")
    pool_kind = {x["entry"]: x.get("kind") for x in pool["sessions"]}
    wrong = [s["entry"] for s in sel if pool_kind.get(s["entry"]) not in (None, kind5(s["task"]))]
    if wrong:
        sys.exit(f"refused: pool kinds disagree with the tasks for {wrong}")
    bundles = draw_bundles(sel, n, seeds)
    union, seen = [], set()
    for seed in seeds:
        for s in bundles[seed]:
            if s["session_id"] not in seen:
                seen.add(s["session_id"])
                union.append(s)
    union.sort(key=lambda s: (str(s["task"]), int(s["episode"]), s["session_id"]))
    log(f"--scale: pool {len(sel)} rules ({dict(collections.Counter(kind5(s['task']) for s in sel))}); N {n}; bundle seeds "
        f"{seeds}; union {len(union)} rules; TA {ta_l}; TIES k {ties_k} x lambda {ties_l}; solo test {solo_mode}; gram "
        f"{args.gram_mode} (check {args.gram_check}); cost batches {batches}, {args.cost_queries} queries x {args.cost_new_tokens} "
        f"tokens x {args.cost_repeats}; smoke {smoke}")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    torch.backends.cuda.matmul.allow_tf32 = False      # the Gram and the solve (float32 / float64); the model is bf16
    torch.set_float32_matmul_precision("highest")
    n_test_roles = 4 + (1 if solo_mode == "regrade" else 0)
    planned = 2 * len(union) + 1 + 34 + len(seeds) * (n * (len(ta_l) + len(ties_k) * len(ties_l) + n_test_roles) + len(ties_k) + 1)
    prog.update(stage="load", n=planned, k=0, errors=0, last_progress_at=C.now_kst())
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget, oc = dict(tcfg["budget"]), tcfg["opt"]
    control_tokens = args.control_tokens or int(oc["neg_answer_tokens"])
    models = S.EvalModels(prog, W)
    ev = models.ev
    allow_dense(ev)
    tok = ev.nt.tokenizer
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t_load = time.time() - t_start
    memory = {"after_load": mem_now()}
    log(f"evaluation target loaded on {device} in {t_load:.0f} s; max_memory_allocated {memory['after_load']} GiB")
    k_done, errors, warnings = 0, 0, []
    timing = {"load": round(t_load, 1)}

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    dev_path, test_path, ans_path = out / "dev_rows.jsonl", out / "test_rows.jsonl", out / "answers.jsonl"
    for p in (dev_path, test_path, ans_path):
        p.unlink(missing_ok=True)
    brecs = []

    def sess_record(s):
        keep = ("entry", "session_id", "run_id", "git_commit", "source_gpu_type", "arm", "task", "split", "episode", "seed",
                "episode_id", "dev_reward_final", "test_reward", "ks", "edits_npz_sha256", "reproduction", "test_source",
                "test_reproduction", "seconds_base", "seconds_solo")
        d = {k: s.get(k) for k in keep}
        d["kind"] = kind5(s["task"])
        d["rule_text"] = rule_texts(s)
        return d

    def write_out(partial, final=False):
        mem = mem_now()
        w = list(warnings)
        if mem is not None and mem > MEMORY_TARGET_GIB:
            w.append(f"max_memory_allocated {mem} GiB > {MEMORY_TARGET_GIB}")
        total = time.time() - t_start
        rd = scale_reading(brecs) if brecs else None
        obj = {"tool": TOOL, "version": SCALE_VERSION, "mode": "scale", "created_at": C.now_kst(), "partial": partial,
               "device": device, "script_sha256": C.sha256_file(Path(__file__).resolve()), "design": SCALE_PREREG,
               "args": {"pool": args.pool, "pool_sha256": C.sha256_file(pool_path), "N": n, "seeds": seeds,
                        "primary": primary["spec"], "ta_lambdas": ta_l, "ties_densities": ties_k, "ties_lambdas": ties_l,
                        "solo_test": solo_mode, "gram_mode": args.gram_mode, "gram_check": bool(args.gram_check),
                        "per_rule": args.per_rule, "ctrl_per_rule": args.ctrl_per_rule, "pool_controls": args.pool_controls,
                        "answer_tokens": args.answer_tokens, "control_tokens": control_tokens,
                        "prompt_batch_tokens": args.prompt_batch_tokens, "cost_batches": batches,
                        "cost_queries": args.cost_queries, "cost_new_tokens": args.cost_new_tokens,
                        "cost_repeats": args.cost_repeats, "smoke": smoke, "resume": resume, "run_dir": str(out)},
               "bundle_rule": "per seed: non-fact rules first (at most N/2, numpy default_rng(seed).permutation), then fact "
                              "edits (the same generator's next permutation); pool order = (task, episode, session id)",
               "prompt_baseline": {"header": PROMPT_HEADER, "form": "system message (Gemma 3 template: head of the first user "
                                   "turn), header + one numbered line per rule in bundle order; rule text = the stored "
                                   "edit's write_edit instruction (what the teacher was given)"},
               "sessions": [sess_record(s) for s in union], "bundles": brecs, "reading": rd,
               "errors": errors, "warnings": w, "max_memory_allocated_gib": mem, "memory_by_phase_gib": memory,
               "timing_s": dict(timing, total=round(total, 1)), "gpu_hours": round(total / 3600, 4)}
        C.write_json(out / "mscale.json", obj)
        if final:
            C.write_json(out / "result.json", obj)

    write_out(True)

    # ---- per union rule: the session (original dev answers) and the solo dev evaluation (reproduction)
    t0 = time.time()
    failed = []
    for s in union:
        tag = s["session_id"]
        try:
            fam = s["task"]
            ref = {"source": A.source_of(fam), "family": fam, "split": s["split"], "episode_seed": int(s["episode"])}
            t1 = time.time()
            task = T.make_task(ref, tcfg["items"])
            if task.task_id != s["episode_id"]:
                raise RuntimeError(f"rebuilt task_id {task.task_id} != recorded episode_id {s['episode_id']}")
            sess = W.Session(models, tcfg, task, int(s["seed"]), budget, log=lambda m, tag=tag: log(f"[{tag}] {m}"))
            s["seconds_base"] = round(time.time() - t1, 2)
            tick(f"base {tag}")
            t1 = time.time()
            solo_out, r = sess.dev_eval(S.entries(s))
            s["seconds_solo"] = round(time.time() - t1, 2)
            s.update(sess=sess, solo_out=solo_out, solo=S.metrics(r), reproduction=S.compare_recorded(s["result"], r))
            if not s["reproduction"]["match"]:
                warnings.append(f"{tag}: solo dev evaluation does not reproduce the record ({sorted(s['reproduction']['differences'])})")
            log(f"{tag}: solo dev {S.rnd(r['reward'])} (recorded {S.rnd(s['dev_reward_final'])}"
                f"{'' if s['reproduction']['match'] else ', MISMATCH'})")
            tick(f"solo {tag}")
        except Exception as ex:                                        # noqa: BLE001  (recorded; the job stops below)
            errors += 1
            failed.append(tag)
            log(f"{tag} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-1500:]}")
            warnings.append(f"{tag}: rebuild / solo failed: {type(ex).__name__}: {ex}")
            models.cache.clear()
    timing["rules_base_and_solo"] = round(time.time() - t0, 1)
    if args.gpu_cap_gib and torch.cuda.is_available():
        frac = min(0.5, args.gpu_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(frac, 0)          # after the sessions (Session.__init__ sets its own guard)
        log(f"[gpu cap] --gpu-cap-gib {args.gpu_cap_gib}: per-process fraction {frac:.3f}")
    memory["after_solo"] = mem_now()
    if failed:
        warnings.append(f"stopped: {len(failed)} bundle rules failed to rebuild ({failed}); a bundle is never graded short")
        write_out(False)
        return 1
    write_out(True)

    # ---- RegMean (the primary, fixed before the 16-rule run) for every bundle
    t0 = time.time()
    try:
        stores, gram_rec = regmean_bundles(ev, models, union, bundles, args, oc, control_tokens, tcfg["eval"]["dev_batch"],
                                           primary, ans_path, tick)
    except Exception as ex:                                            # noqa: BLE001  (recorded; nothing is graded)
        errors += 1
        warnings.append(f"RegMean phase failed: {type(ex).__name__}: {ex}")
        log(f"RegMean phase FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
        write_out(False)
        return 1
    timing["regmean"] = round(time.time() - t0, 1)
    memory["after_regmean"] = mem_now()
    write_out(True)
    dev = ev.nt.device
    rm = primary["name"]

    for seed in seeds:
        inc = bundles[seed]
        tb = time.time()
        tag = f"s{seed}N{n}"
        brec = {"N": n, "seed": seed, "order": [s["session_id"] for s in inc],
                "kinds": dict(collections.Counter(kind5(s["task"]) for s in inc)),
                "rules": [{"session_id": s["session_id"], "task": s["task"], "episode": s["episode"], "kind": kind5(s["task"]),
                           "arm": s.get("arm"), "run_id": s.get("run_id")} for s in inc],
                "regmean": dict(gram_rec, by_seed={str(seed): gram_rec["by_seed"].get(str(seed))})}
        sys_txt = system_text(inc)
        ids_fn = chat_ids_fn(tok, sys_txt)
        probe = ids_fn("Q?")
        if PROMPT_HEADER[:40] not in tok.decode(probe):
            raise RuntimeError("the chat template dropped the system message")
        plen = len(probe)
        pbatch = max(1, min(int(tcfg["eval"]["test_batch"]), args.prompt_batch_tokens // max(1, plen)))
        brec["system_prompt"] = {"sha256": C.sha256_bytes(sys_txt.encode()), "chars": len(sys_txt), "tokens_with_template": plen,
                                 "generation_batch": pbatch, "head": sys_txt[:600]}
        (out / f"system_prompt_{tag}.txt").write_text(sys_txt)
        log(f"bundle {tag}: kinds {brec['kinds']}; N-rule prompt {plen} tokens (generation batch {pbatch})")
        stacked = [e for s in inc for e in S.entries(s)]
        stacks = {rm: merged_entries(inc, stores[seed], f"{rm}:{tag}")}
        save_merged(out / f"regmean_seed{seed}_N{n}.npz", stacks[rm])
        ta_names = {lam: f"ta{lam:g}" for lam in ta_l}
        for lam, nm in ta_names.items():
            stacks[nm] = [dict(e, edit_id=f"{nm}:{tag}:{e['edit_id']}", scale=e["scale"] * lam) for e in stacked]
        ties_names = {(k, lam): f"ties_k{k:g}_l{lam:g}" for k in ties_k for lam in ties_l}
        rows_dev, rows_test = [], {r: [] for r in ROLES}
        brec.update(dev_rows=rows_dev, test_rows=rows_test)
        brecs.append(brec)                                  # in every partial write; read only once it has its reading

        def grade_dev(variant, stack):
            nonlocal errors
            for pos, s in enumerate(inc):
                t1 = time.time()
                try:
                    o, r = s["sess"].dev_eval(stack)
                    row = {"variant": variant, **S.make_row(seed, n, pos, s, S.metrics(r), s["solo"], s["solo_out"], o,
                                                           time.time() - t1, s["dev_reward_final"])}
                except Exception as ex:                                # noqa: BLE001  (recorded; the next rule runs)
                    errors += 1
                    row = {"variant": variant, "order_seed": seed, "N": n, "position": pos, "session_id": s["session_id"],
                           "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                    log(f"dev {tag} {variant} {s['session_id']} FAILED: {row['error']}")
                rows_dev.append(row)
                S.append_jsonl(dev_path, row)
                tick(f"dev {tag} {variant}")
            rs = [x for x in rows_dev if x["variant"] == variant and "error" not in x]
            if rs:
                sm = S.summarize_rows(rs)
                log(f"dev {tag} {variant}: retention {sm['retention_dev_mean']}, general kept {sm['general_kept_mean']}")

        # ---- dev: Task arithmetic grid, TIES grid (+ RegMean with --regmean-dev); the choice on dev items only
        t0 = time.time()
        for nm in ([rm] if args.regmean_dev else []) + list(ta_names.values()):
            grade_dev(nm, stacks[nm])
        ties_stats = {}
        for k in ties_k:
            t1 = time.time()
            D, st = {}, {}
            try:
                for l in sorted({e["layer"] for s in inc for edits, _ in s["stack"] for e in edits}):
                    parts = [[(scale, e["u"], e["v"]) for edits, scale in s["stack"] for e in edits if e["layer"] == l] for s in inc]
                    parts = [p for p in parts if p]
                    if parts:
                        D[l], st[str(l)] = ties_layer(parts, k, dev)
                torch.cuda.empty_cache()
                ties_stats[f"{k:g}"] = {"mean": {key: rnd(S.mean([x[key] for x in st.values()]), 5) for key in
                                                 ("kept_share_mean", "energy_kept_mean", "merged_nonzero_share",
                                                  "overlap_share", "dropped_by_sign_share")}, "seconds": round(time.time() - t1, 1)}
                log(f"TIES {tag} k {k:g}: {len(D)} layers in {time.time() - t1:.1f} s; {json.dumps(ties_stats[f'{k:g}']['mean'])}; "
                    f"max_memory_allocated {mem_now()} GiB")
            except Exception as ex:                                    # noqa: BLE001  (recorded; this density is not graded)
                errors += 1
                warnings.append(f"{tag} TIES k {k:g} build failed: {type(ex).__name__}: {ex}")
                log(f"TIES {tag} k {k:g} build FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-1500:]}")
                D = None
            tick(f"ties build {tag} k{k:g}")
            if D is None:
                continue
            for lam in ties_l:
                nm = ties_names[(k, lam)]
                stacks[nm] = [{"edit_id": f"{nm}:{tag}", "k": None, "scale": lam,
                               "edits": [{"layer": l, "dense": D[l]} for l in sorted(D)]}]
                grade_dev(nm, stacks[nm])
            write_out(True)
        dvs = {v: S.summarize_rows([x for x in rows_dev if x["variant"] == v and "error" not in x])
               for v in sorted({x["variant"] for x in rows_dev}) if any(x["variant"] == v and "error" not in x for x in rows_dev)}
        ta_pick, ta_table = pick_setting([(nm, lam) for lam, nm in ta_names.items()], dvs)
        ties_pick, ties_table = pick_setting([(ties_names[(k, lam)], abs(k - TIES_PAPER[0]) + abs(lam - TIES_PAPER[1]))
                                              for k in ties_k for lam in ties_l if ties_names[(k, lam)] in stacks], dvs)
        brec["selection"] = {"ta": ta_pick, "ties": ties_pick, "ta_table": ta_table, "ties_table": ties_table,
                             "selected_at": C.now_kst(), "criterion": "highest dev retention_dev_mean; ties -> higher dev "
                             "general_kept_mean -> (TA) smaller lambda, (TIES) nearest k 0.2, lambda 1; dev items only, before "
                             "any test item of this bundle is generated"}
        brec["dev_summary_by_variant"] = dvs
        brec["ties_stats"] = ties_stats
        log(f"selection {tag} (dev only): Task arithmetic {ta_pick}, TIES {ties_pick}")
        brec["seconds_dev"] = round(time.time() - t0, 1)
        for kk in [kk for kk in stacks if kk.startswith("ties_") and kk != ties_pick]:
            del stacks[kk]                                            # the unchosen dense TIES matrices (CPU memory)
        write_out(True)

        # ---- test: solo (recorded or regraded), RegMean, TA chosen, TIES chosen, the N-rule prompt
        t0 = time.time()
        dev_by = {(x["variant"], x["session_id"]): x for x in rows_dev if "error" not in x}
        plan = [("solo", None), ("regmean", rm), ("ta", ta_pick), ("ties", ties_pick), ("prompt", "prompt")]
        for role, nm in plan:
            if nm is None and role != "solo":
                warnings.append(f"{tag}: no {role} setting chosen; not graded")
                continue
            for pos, s in enumerate(inc):
                t1 = time.time()
                try:
                    if role == "solo":
                        if s.get("solo_test") is None:         # a rule in two bundles of this job is graded once
                            t = recorded_test(s) if solo_mode == "recorded" else None
                            if t is not None:
                                s["test_source"] = "recorded"
                            else:
                                t = test_eval(s["sess"], S.entries(s))
                                s["test_source"] = "regraded"
                                s["test_reproduction"] = compare_test(s["result"], t)
                                if not s["test_reproduction"]["match"]:
                                    warnings.append(f"{s['session_id']}: solo test regrade does not reproduce the record "
                                                    f"({sorted(s['test_reproduction']['differences'])})")
                            s["solo_test"], s["solo_test_m"] = t, test_metrics(t)
                        t = s["solo_test"]
                        row = test_row("solo", pos, s, t, time.time() - t1, {"dev_reward": s["solo"]["dev_reward"], "retention_dev": 1.0})
                        row["test_source"] = s.get("test_source")
                    elif role == "prompt":
                        t = test_eval_prompt(s, ev, ids_fn, pbatch)
                        row = test_row("prompt", pos, s, t, time.time() - t1, None)
                    else:
                        t = test_eval(s["sess"], stacks[nm])
                        row = test_row(nm, pos, s, t, time.time() - t1, dev_by.get((nm, s["session_id"])))
                    row.update(role=role, kind=kind5(s["task"]))
                    if role != "solo" or s.get("test_source") == "regraded":
                        S.append_jsonl(ans_path, {"bundle": tag, "role": role, "session_id": s["session_id"],
                                                  "example_outputs": t.get("example_outputs"),
                                                  "test_target_outputs": t.get("test_target_outputs")})
                except Exception as ex:                                # noqa: BLE001  (recorded; the next rule runs)
                    errors += 1
                    row = {"variant": nm, "role": role, "position": pos, "session_id": s["session_id"],
                           "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                    log(f"test {tag} {role} {s['session_id']} FAILED: {row['error']}")
                rows_test[role].append(row)
                S.append_jsonl(test_path, dict(row, bundle=tag))
                if role != "solo" or s.get("test_source") == "regraded":
                    tick(f"test {tag} {role}")
            rs = [x for x in rows_test[role] if "error" not in x]
            if rs:
                sm = summarize_test(rs)
                log(f"test {tag} {role}: retention {sm['retention_test_mean']} (by kind "
                    f"{json.dumps({k: v['retention_test_mean'] for k, v in sm['retention_by_kind'].items()})}), test "
                    f"{sm['test_mean']} vs solo {sm['solo_test_mean']}, general kept {sm['general_kept_mean']}, KL "
                    f"{sm['control_next_token_kl_mean']}")
            brec["test_summary"] = {r: summarize_test([x for x in rows_test[r] if "error" not in x])
                                    for r in ROLES if any("error" not in x for x in rows_test[r])}
            write_out(True)
        brec["seconds_test"] = round(time.time() - t0, 1)
        memory[f"after_test_{tag}"] = mem_now()

        # ---- cost: merged model vs the N-rule prompt with / without the prefix KV cache
        try:
            items = [it["prompt"] for s in inc for it in s["sess"].task.items("test")]
            pick = sorted(np.random.default_rng(1000 + seed).choice(len(items), size=min(args.cost_queries, len(items)),
                                                                     replace=False).tolist())
            brec["cost"] = cost_measure(ev, [items[i] for i in pick], ids_fn,
                                        [(e["edits"], e["scale"]) for e in stacks[rm]], batches, args.cost_new_tokens,
                                        args.cost_repeats)
            brec["cost"]["queries"] = "test prompts of the bundle's rules, numpy default_rng(1000 + seed) sample"
        except Exception as ex:                                        # noqa: BLE001  (recorded; the reading notes it)
            errors += 1
            brec["cost"] = {"error": f"{type(ex).__name__}: {ex}"}
            log(f"cost {tag} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-1500:]}")
        tick(f"cost {tag}")
        ev.set_stack([])
        brec["reading"] = bundle_reading(rows_test, brec.get("cost"))
        brec["seconds"] = round(time.time() - tb, 1)
        brec["per_rule"] = []
        by = {r: {x["session_id"]: x for x in rows_test[r] if "error" not in x} for r in ROLES}
        for s in inc:
            sid = s["session_id"]
            brec["per_rule"].append({"session_id": sid, "task": s["task"], "episode": s["episode"], "kind": kind5(s["task"]),
                                     "test": {r: (by[r].get(sid) or {}).get("test_reward") for r in ROLES},
                                     "retention_test": {r: (by[r].get(sid) or {}).get("retention_test") for r in ROLES},
                                     "general_kept": {r: (by[r].get(sid) or {}).get("general_kept") for r in ROLES},
                                     "control_kept": {r: (by[r].get(sid) or {}).get("control_kept") for r in ROLES}})
        stacks.clear()
        log(f"bundle {tag} done in {brec['seconds']:.0f} s: {json.dumps(brec['reading'], ensure_ascii=False)[:900]}")
        write_out(True)

    ev.set_stack([])
    restored = all(torch.equal(m.weight.data, w0) for m, w0 in zip(ev.down, ev.W0))
    if not restored:
        warnings.append("restore check failed: down_proj weights differ from the original after set_stack([])")
    memory["end"] = mem_now()
    write_out(False, final=True)
    print(scale_table(brecs, scale_reading(brecs)), flush=True)
    log(f"done: {len(brecs)} bundles, {errors} errors, max_memory_allocated {mem_now()} GiB, {time.time() - t_start:.0f} s")
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_target=round((time.time() - t_start) / 3600, 6))
    return 0 if errors == 0 and restored else 1


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", help="the output folder (run.py passes its run folder; required except with --read-runs)")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="recompute everything in an existing run folder")
    ap.add_argument("--sessions", default="", help="comma-separated session folders or <run_id>/<session_id> (not --scale)")
    ap.add_argument("--expect-commits", default="", help="comma-separated commit prefixes; other runs' sessions are left out")
    ap.add_argument("--min-rules", type=int, default=1, help="refuse to start with fewer usable sessions (not in --smoke)")
    ap.add_argument("--n", type=int, default=8, help="rules merged per order (the first n of each order)")
    ap.add_argument("--seeds", default="0,1", help="order seeds (stack_check's permutation)")
    ap.add_argument("--variants", default=VARIANTS_DEFAULT, help="ridge:<r> (lam = r tr(G)/d) and alpha:<a> forms")
    ap.add_argument("--primary", default=PRIMARY_DEFAULT, help="the variant read first (fixed before the run)")
    ap.add_argument("--answers", default="expert", choices=("expert", "base"),
                    help="who answers the rules' training questions (the original model forwards in both cases)")
    ap.add_argument("--gram-weight", default="mean", choices=("mean", "sum"))
    ap.add_argument("--ctrl-weight", type=float, default=1.0, help="weight of the control Gram (0: not in G)")
    ap.add_argument("--per-rule", type=int, default=24, help="training questions drawn per rule (consolidate_check's)")
    ap.add_argument("--answer-tokens", type=int, default=48, help="cap of the rules' answers (consolidate_check's)")
    ap.add_argument("--control-tokens", type=int, default=None, help="cap of the control answers (default opt.neg_answer_tokens)")
    ap.add_argument("--ctrl-per-rule", type=int, default=32, help="recorded controls used per rule")
    ap.add_argument("--pool-controls", type=int, default=64, help="pool v questions added as controls")
    ap.add_argument("--act-batch-tokens", type=int, default=16384, help="padded tokens per capture forward")
    ap.add_argument("--chunk", type=int, default=4096, help="rows per float32 Gram block")
    ap.add_argument("--max-cache-gib", type=float, default=6.0, help="refuse when one layer's cached inputs exceed this")
    ap.add_argument("--refs", default=REFS_DEFAULT, help="reference run ids read from 1.0/runs (empty: none)")
    ap.add_argument("--grade-test", action="store_true",
                    help="grade the TEST items with the saved RegMean merge and the frontier merge baselines (module text)")
    ap.add_argument("--from-run", default=FROM_RUN_DEFAULT, help="--grade-test: the dev-only run whose saved merge is graded")
    ap.add_argument("--ta-lambdas", default=TA_LAMBDAS_DEFAULT, help="--grade-test: Task arithmetic lambdas (1 = stacked)")
    ap.add_argument("--ties-densities", default=TIES_DENSITIES_DEFAULT, help="--grade-test: TIES top-k shares kept")
    ap.add_argument("--ties-lambdas", default=TIES_LAMBDAS_DEFAULT, help="--grade-test: TIES lambdas")
    ap.add_argument("--scale", action="store_true", help="N-rule bundles from --pool (module text, --scale)")
    ap.add_argument("--pool", default=POOL_DEFAULT, help="--scale: the candidate pool (sessions with their kinds)")
    ap.add_argument("--scale-n", type=int, default=32, help="--scale: rules per bundle")
    ap.add_argument("--solo-test", default="recorded", choices=("recorded", "regrade"),
                    help="--scale: the solo test values from the session record or graded again (--smoke: regrade)")
    ap.add_argument("--gram-mode", default="mixed", choices=("mixed", "float64"), help="--scale: Gram summation (merge_layer)")
    ap.add_argument("--gram-check", action="store_true", help="--scale: also solve with the float64 Gram, record the difference")
    ap.add_argument("--key-rows-q", type=float, default=0.0, help="--scale, 1.1-regmeankey (a): rule rows = its key rows (merge_layer; 0: every row)")
    ap.add_argument("--regmean-dev", action="store_true", help="--scale: grade RegMean on dev items too (not needed)")
    ap.add_argument("--prompt-batch-tokens", type=int, default=20000,
                    help="--scale: the N-rule prompt's generation batch = min(test batch, this / prompt tokens)")
    ap.add_argument("--cost-queries", type=int, default=32, help="--scale: queries timed per mode")
    ap.add_argument("--cost-batches", default="1,4", help="--scale: batch sizes of the cost measurement")
    ap.add_argument("--cost-new-tokens", type=int, default=32, help="--scale: new tokens per query (min = max)")
    ap.add_argument("--cost-repeats", type=int, default=2, help="--scale: timed passes per mode and batch size")
    ap.add_argument("--gpu-cap-gib", type=float, default=30.0, help="--scale: per-process CUDA cap after the sessions are built")
    ap.add_argument("--read-runs", default="", help="print the --scale reading over these runs' result.json (no GPU)")
    args, _ = ap.parse_known_args([x for x in sys.argv[1:] if x != "--"])
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    if args.read_runs:
        return read_runs_main(args)
    if not args.run_dir:
        sys.exit("refused: --run-dir is required")
    if args.scale:
        return main_scale(args, smoke, resume)
    if not args.sessions:
        sys.exit("refused: --sessions is required")
    if args.grade_test:
        return main_grade_test(args, smoke, resume)
    out = S.project_path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "regmean_check.json").exists() and not resume:
        sys.exit(f"refused: {out}/regmean_check.json exists; use --resume or a new run folder")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    expect = [c.strip() for c in args.expect_commits.split(",") if c.strip()]
    variants = parse_variants(args.variants)
    primary = parse_variants(args.primary)[0]
    if primary["name"] not in {v["name"] for v in variants}:
        variants = [primary] + variants
    bad = [k for k, ok in (("--n", args.n >= 1), ("--seeds", bool(seeds)), ("--per-rule", args.per_rule >= 1),
                           ("--answer-tokens", args.answer_tokens >= 1), ("--ctrl-per-rule", args.ctrl_per_rule >= 0),
                           ("--pool-controls", args.pool_controls >= 0), ("--ctrl-weight", args.ctrl_weight >= 0),
                           ("--act-batch-tokens", args.act_batch_tokens >= 256), ("--chunk", args.chunk >= 64),
                           ("--max-cache-gib", args.max_cache_gib > 0)) if not ok]
    if bad:
        sys.exit(f"refused: bad value of {bad}")

    sel, skipped = S.load_sessions([e.strip() for e in args.sessions.split(",") if e.strip()], expect)
    n = args.n
    if smoke:
        sel = S.smoke_pick(sel)
        n, seeds, variants = len(sel), seeds[:1], [primary]
        args.per_rule, args.ctrl_per_rule, args.pool_controls = min(args.per_rule, 6), min(args.ctrl_per_rule, 6), min(args.pool_controls, 8)
    if not sel or (not smoke and (len(sel) < args.min_rules or len(sel) < n)):
        sys.exit(f"refused: {len(sel)} usable sessions (--min-rules {args.min_rules}, --n {n}); left out: "
                 f"{json.dumps([(s['entry'], s['reason']) for s in skipped], ensure_ascii=False)[:2000]}")
    n_rules = len(sel)
    names = ["stacked"] + [v["name"] for v in variants]
    log(f"{n_rules} rules selected, {len(skipped)} left out; N {n}; order seeds {seeds}; variants {[v['spec'] for v in variants]} "
        f"(primary {primary['spec']}); answers {args.answers}; gram {args.gram_weight}, controls x {args.ctrl_weight}; smoke {smoke}")
    for s in skipped:
        log(f"left out: {s['entry']}: {s['reason']}")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    torch.backends.cuda.matmul.allow_tf32 = False      # the Gram and the solve: full float32 / float64 (the model is bf16)
    torch.set_float32_matmul_precision("highest")
    layers = sorted({e["layer"] for s in sel for edits, _ in s["stack"] for e in edits})
    planned = 2 * n_rules + 1 + len(layers) + len(seeds) * len(names) * n
    prog.update(stage="load", n=planned, k=0, errors=0, last_progress_at=C.now_kst())
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget, oc = dict(tcfg["budget"]), tcfg["opt"]
    control_tokens = args.control_tokens or int(oc["neg_answer_tokens"])
    models = S.EvalModels(prog, W)                     # the bfloat16 evaluation target only (stack_check's)
    ev = models.ev
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t_load = time.time() - t_start
    memory = {"after_load": mem_now()}
    log(f"evaluation target loaded on {device} in {t_load:.0f} s; max_memory_allocated {memory['after_load']} GiB")
    k_done, errors, warnings = 0, 0, []

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    rows_path, ans_path = out / "rows.jsonl", out / "answers.jsonl"
    for p in (rows_path, ans_path):
        p.unlink(missing_ok=True)

    # ---- per rule: the session (original dev answers) and the solo evaluation (reproduction of dev_reward_final)
    usable = []
    for s in sel:
        tag = s["session_id"]
        try:
            fam = s["task"]
            ref = {"source": A.source_of(fam), "family": fam, "split": s["split"], "episode_seed": int(s["episode"])}
            t0 = time.time()
            task = T.make_task(ref, tcfg["items"])
            if task.task_id != s["episode_id"]:
                raise RuntimeError(f"rebuilt task_id {task.task_id} != recorded episode_id {s['episode_id']}")
            if task.source != s["task_source"]:
                warnings.append(f"{tag}: rebuilt task source {task.source} != recorded {s['task_source']}")
            sess = W.Session(models, tcfg, task, int(s["seed"]), budget, log=lambda m, tag=tag: log(f"[{tag}] {m}"))
            s["seconds_base"] = round(time.time() - t0, 2)
            S.append_jsonl(ans_path, {"kind": "base", "session_id": tag, "answers": K.cut(sess.base_dev)})
            tick(f"base {tag}")
            t1 = time.time()
            solo_out, r = sess.dev_eval(S.entries(s))
            s["seconds_solo"] = round(time.time() - t1, 2)
            s.update(sess=sess, task_ref=ref, solo_out=solo_out, solo=S.metrics(r), reproduction=S.compare_recorded(s["result"], r),
                     n_dev_items={g: len(sess.dev[g]) for g in task.groups})
            S.append_jsonl(ans_path, {"kind": "solo", "session_id": tag, "answers": K.cut(solo_out)})
            rep = s["reproduction"]
            log(f"{tag}: solo dev {S.rnd(r['reward'])} (recorded {S.rnd(s['dev_reward_final'])}"
                f"{'' if rep['match'] else ', MISMATCH ' + ','.join(rep['differences'])}), target {S.rnd(r['target_success'])}, "
                f"general {S.rnd(S.group_kept(r, 'general_controls'))}")
            if not rep["match"]:
                warnings.append(f"{tag}: solo dev evaluation does not reproduce the record ({sorted(rep['differences'])})")
            usable.append(s)
            tick(f"solo {tag}")
        except Exception as ex:                                        # noqa: BLE001  (recorded; the rule is left out)
            errors += 1
            tb = traceback.format_exc()
            log(f"{tag} FAILED: {type(ex).__name__}: {ex}\n{tb[-1500:]}")
            skipped.append({"entry": s["entry"], "session_id": tag, "reason": f"rebuild/solo failed: {type(ex).__name__}: {ex}",
                            "traceback": tb[-3000:]})
            models.cache.clear()
    if len(usable) < n_rules:
        warnings.append(f"{n_rules - len(usable)} selected rules failed to rebuild; orders are drawn over the {len(usable)} "
                        f"left (they then differ from stack_check's)")
    sel = usable
    n_rules = len(sel)
    t_rules = time.time() - t_start - t_load
    memory["after_solo"] = mem_now()

    # ---- data and token sequences (answers from the evaluation target)
    t0 = time.time()
    key, pool_q, pool_rec = select_data(sel, args, oc)
    seqs, seq_rec, n_rows = build_sequences(ev, sel, pool_q, key, args, control_tokens, tcfg["eval"]["dev_batch"], ans_path)
    tick("answers")
    t_data = time.time() - t0
    for s in sel:
        log(f"{s['session_id']}: data {json.dumps({k: v for k, v in s['data'].items() if not k.endswith(('_head', 'sha256'))})}; "
            f"sequences {json.dumps(seq_rec[s['session_id']])}")
    log(f"controls: pool {json.dumps({k: v for k, v in pool_rec.items() if k not in ('head', 'sha256')})}; sequences "
        f"{json.dumps(seq_rec['controls'])}; rows in all {n_rows}")
    memory["after_answers"] = mem_now()

    orders, by_sid = {}, {s["session_id"]: s for s in sel}
    for seed in seeds:
        perm = np.random.default_rng(seed).permutation(n_rules).tolist()
        orders[str(seed)] = [sel[i]["session_id"] for i in perm]          # the first n are merged (stack_check's order)
    edit_of = {(s["session_id"], i): {e["layer"]: e for e in edits} for s in sel for i, (edits, _) in enumerate(s["stack"])}

    rows, gram, cross, objective, fire_layers = [], {}, {}, {}, {}
    t_gram = t_grade = 0.0
    cache_gib = n_rows * int(ev.down[0].weight.shape[1]) * 2 / 2**30
    stacked_vs_ref = {}
    refs, ref_rows = read_refs([r.strip() for r in args.refs.split(",") if r.strip()], n)

    def sess_record(s):
        keep = ("entry", "path", "session_id", "run_id", "git_commit", "run_job_args", "source_gpu_type", "arm", "version",
                "task", "task_source", "split", "episode", "seed", "episode_id", "rule_source", "status", "finished_at",
                "dev_reward_final", "test_reward", "test_target_success", "test_control_kept", "chosen", "ks", "edit_info",
                "edits_npz_sha256", "task_ref", "reproduction", "n_dev_items", "seconds_base", "seconds_solo", "data")
        d = {k: s.get(k) for k in keep}
        d["solo"] = {k: (S.rnd(v) if k != "by_group" else v) for k, v in (s.get("solo") or {}).items()}
        d["sequences"] = seq_rec.get(s["session_id"])
        return d

    def write_out(partial):
        per, by_v = summarize(rows, names, seeds, n)
        mem = mem_now()
        w = list(warnings)
        if mem is not None and mem > MEMORY_TARGET_GIB:
            w.append(f"max_memory_allocated {mem} GiB > {MEMORY_TARGET_GIB}")
        gpus = sorted({str(s.get("source_gpu_type")) for s in sel})
        if any(g != device for g in gpus):
            w.append(f"source sessions ran on {gpus}; this check on {device} (reproduction may differ)")
        total = time.time() - t_start
        C.write_json(out / "regmean_check.json", {
            "tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "partial": partial, "device": device,
            "script_sha256": C.sha256_file(Path(__file__).resolve()),
            "args": {"sessions": args.sessions, "expect_commits": expect, "n": n, "seeds": seeds,
                     "variants": [v["spec"] for v in variants], "primary": primary["spec"], "answers": args.answers,
                     "gram_weight": args.gram_weight, "ctrl_weight": args.ctrl_weight, "per_rule": args.per_rule,
                     "answer_tokens": args.answer_tokens, "control_tokens": control_tokens, "ctrl_per_rule": args.ctrl_per_rule,
                     "pool_controls": args.pool_controls, "act_batch_tokens": args.act_batch_tokens, "chunk": args.chunk,
                     "max_cache_gib": args.max_cache_gib, "refs": args.refs, "smoke": smoke, "resume": resume,
                     "run_dir": str(out)},
            "design": "records/results/2026-12-03_문헌_3차_ML전반.md (RegMean item); after 1.1_STACK_check9 (retention 0.38 "
                      "at N = 8) and 1.1_CONS_check8 (self-distillation)",
            "orientation": "down_proj.weight [d_model, d_mlp]; an edit adds s * outer(u, v): y = W h + s u (v^T h), v reads "
                           "the MLP hidden activation h (the down_proj input), u writes (wsp_core.EvalTarget.set_stack, "
                           "write_tool.train_rank1)",
            "method": "per layer: G = sum_i w_i X_i^T X_i + ctrl_weight w_c X_c^T X_c (X = down_proj inputs of the original "
                      "model, teacher-forced, every position); vt_e = A^-1 r_e with ridge:r A = G + r tr(G)/d I, "
                      "r_e = G_i v_e, or alpha:a A = a G + (1-a) diag(G) + 1e-6 tr(G)/d I, r_e = a G_i v_e + (1-a) "
                      "diag(G_i) v_e; merged edit = sum_e s_e u_e vt_e^T installed as a stack (EvalTarget.set_stack); "
                      "float64 Cholesky; graded with write_tool.Session.dev_eval (stack_check's rows)",
            "choices": {"answers": args.answers,
                        "answers_note": "expert (default): rule i's training questions answered by the original model with "
                                        "only rule i's stored edit (the positions where the rule's behaviour is produced "
                                        "are in X_i, and consolidate_check's targets were the same expert answers); base: "
                                        "by the original model. Controls: always the original model.",
                        "activations": "the original model (no edit) for every group: one model for all Grams, the "
                                       "merged layer starts from W0",
                        "positions": "every position the layer sees (template, question, answer), as RegMean uses every "
                                     "token; the <bos> share of tr(G) is recorded per layer",
                        "gram_weight": args.gram_weight, "ctrl_weight": args.ctrl_weight,
                        "lambda_reference": "tr(G) / d_mlp (the mean eigenvalue of G)", "solve": "float64 Cholesky",
                        "tf32": False},
            "n_rules": n_rules, "sessions": [sess_record(s) for s in sel], "skipped": skipped,
            "reproduction": {"n_match": sum(1 for s in sel if s["reproduction"]["match"]), "n_compared": len(sel),
                             "mismatches": [s["session_id"] for s in sel if not s["reproduction"]["match"]]},
            "pool_controls": pool_rec, "sequences": {"by_group": seq_rec, "rows_total": n_rows,
                                                     "cache_gib_per_layer": round(cache_gib, 3)},
            "orders": orders, "layers": layers, "gram_by_layer": gram, "crossfire": cross, "objective": objective,
            "fire_by_layer": fire_layers, "summary_per_order": per, "summary_by_variant": by_v,
            "comparison": comparison(by_v, primary["name"], n), "references": refs,
            "stacked_vs_reference_rows": stacked_vs_ref, "rows": rows, "errors": errors, "warnings": w,
            "max_memory_allocated_gib": mem, "memory_by_phase_gib": memory,
            "timing_s": {"load": round(t_load, 1), "rules_base_and_solo": round(t_rules, 1), "data_and_answers": round(t_data, 1),
                         "grams_and_solves": round(t_gram, 1), "grading": round(t_grade, 1), "total": round(total, 1)},
            "gpu_hours": round(total / 3600, 4)})

    write_out(True)
    if n > n_rules:
        errors += 1
        warnings.append(f"N = {n} > {n_rules} usable rules: nothing merged")
        log(warnings[-1])
        write_out(False)
        return 1
    if cache_gib > args.max_cache_gib:
        errors += 1
        warnings.append(f"one layer's cached inputs need {cache_gib:.2f} GiB > --max-cache-gib {args.max_cache_gib}: refused")
        log(warnings[-1])
        write_out(False)
        return 1

    # ---- per layer: capture the inputs once, then per order: Gram, solves, diagnostics
    t0 = time.time()
    dev = ev.nt.device
    pad = ev.nt.tokenizer.pad_token_id
    pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
    batches = act_batches(seqs, args.act_batch_tokens)
    pos0 = torch.zeros(n_rows, dtype=torch.bool, device=dev)
    pos0[torch.tensor([x["off"] for x in seqs], dtype=torch.long, device=dev)] = True

    def rows_of(xs):
        return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
            torch.zeros(0, dtype=torch.long, device=dev)

    ostate = {}
    for seed in seeds:
        inc = [by_sid[sid] for sid in orders[str(seed)][:n]]
        inc_ids = {s["session_id"] for s in inc}
        groups = []
        for s in inc:
            r = rows_of([x for x in seqs if x["group"] == s["session_id"]])
            groups.append({"name": s["session_id"], "rule": s["session_id"], "rows": r,
                           "w": (1.0 / max(1, r.numel())) if args.gram_weight == "mean" else 1.0})
        cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (inc_ids | {"pool"})])
        groups.append({"name": "controls", "rule": None, "rows": cr,
                       "w": args.ctrl_weight * ((1.0 / max(1, cr.numel())) if args.gram_weight == "mean" else 1.0)})
        rules = [s["session_id"] for s in inc]
        gnames = rules + ["controls"]
        ostate[seed] = {"inc": inc, "groups": groups, "rules": rules, "gnames": gnames,
                        "store": {v["name"]: {} for v in variants},
                        "M": {nm: [[0.0] * len(gnames) for _ in rules] for nm in names},
                        "NUM": {nm: {g: 0.0 for g in gnames} for nm in names},
                        "DEN": {nm: {g: 0.0 for g in gnames} for nm in names}}
        gram[str(seed)] = {"rows_by_group": {g["name"]: int(g["rows"].numel()) for g in groups},
                           "weights": {g["name"]: g["w"] for g in groups}, "by_layer": {}}
        fire_layers[str(seed)] = {"rules": rules, "groups": gnames, "variants": ["stacked", primary["name"]], "by_layer": {}}
    H = None
    try:
        H = torch.empty(n_rows, int(ev.down[0].weight.shape[1]), dtype=torch.bfloat16, device=dev)
        ev.set_stack([])
        for l in layers:
            tl = time.time()
            ntok = capture(ev, l, seqs, batches, H, pad)
            models._count(int(round(ntok * (l + 1) / len(ev.down))), 0)     # the share of the model run (stopped at l)
            for seed in seeds:
                st = ostate[seed]
                ents = [{"rule": s["session_id"], "i": i, "u": edit_of[(s["session_id"], i)][l]["u"],
                         "v": edit_of[(s["session_id"], i)][l]["v"], "s": scale}
                        for s in st["inc"] for i, (_, scale) in enumerate(s["stack"]) if l in edit_of[(s["session_id"], i)]]
                if not ents:
                    continue
                V, vt, stats, rec = merge_layer(H, st["groups"], ents, variants, pos0, args.chunk)
                diag, unorm = diagnose(H, st["groups"], ents, V, vt, args.chunk)
                for v in variants:
                    for j, e in enumerate(ents):
                        st["store"][v["name"]].setdefault((e["rule"], e["i"]), {})[l] = vt[v["name"]][:, j].detach().cpu().clone()
                layer_fire = {}
                for nm in names:
                    Ml = [[0.0] * len(st["gnames"]) for _ in st["rules"]]
                    for j, e in enumerate(ents):
                        ri = st["rules"].index(e["rule"])
                        for gi, g in enumerate(st["gnames"]):
                            Ml[ri][gi] += float(e["s"]) * unorm[j] * diag[nm]["fire"][g][j]
                    for ri in range(len(st["rules"])):
                        for gi in range(len(st["gnames"])):
                            st["M"][nm][ri][gi] += Ml[ri][gi]
                    for g in st["gnames"]:
                        st["NUM"][nm][g] += diag[nm]["num"][g]
                        st["DEN"][nm][g] += diag[nm]["den"][g]
                    if nm in ("stacked", primary["name"]):
                        layer_fire[nm] = [[S.rnd(x, 5) for x in row] for row in Ml]
                fire_layers[str(seed)]["by_layer"][str(l)] = layer_fire
                gram[str(seed)]["by_layer"][str(l)] = {"trace_over_d": S.rnd(stats["trace_over_d"], 6),
                                                       "diag_max_over_mean": S.rnd(stats["diag_max_over_mean"], 2),
                                                       "pos0_trace_share": stats["pos0_trace_share"], "variants": rec}
                del V, vt, diag
            torch.cuda.empty_cache()
            if l == layers[0] or l == layers[-1] or l % 8 == 0:
                g0 = gram[str(seeds[0])]["by_layer"].get(str(l), {})
                log(f"layer {l}: {time.time() - tl:.1f} s; tr/d {g0.get('trace_over_d')}, max diag / mean "
                    f"{g0.get('diag_max_over_mean')}, <bos> share {g0.get('pos0_trace_share')}, ||vt||/||v|| primary "
                    f"{(g0.get('variants') or {}).get(primary['name'], {}).get('vnorm_ratio')}; max_memory_allocated {mem_now()} GiB")
            tick(f"layer {l}")
    except Exception as ex:                                            # noqa: BLE001  (recorded; nothing is graded)
        errors += 1
        warnings.append(f"Gram / solve phase failed: {type(ex).__name__}: {ex}")
        log(f"Gram / solve phase FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
        t_gram = time.time() - t0
        write_out(False)
        return 1
    finally:
        del H
        torch.cuda.empty_cache()
    t_gram = time.time() - t0
    memory["after_grams"] = mem_now()
    for seed in seeds:
        st = ostate[seed]
        cross[str(seed)] = dict(crossfire_summary(st["M"], st["rules"], st["gnames"], names),
                                rules=st["rules"], groups=st["gnames"])
        objective[str(seed)] = objective_summary(st["NUM"], st["DEN"], st["rules"], names)
        for nm in names:
            c, o = cross[str(seed)][nm], objective[str(seed)][nm]
            log(f"seed {seed} {nm}: cross-firing on other rules {c['cross_rules_mean']} (max {c['cross_rules_max']}), on "
                f"controls {c['controls_mean']}, own firing kept {c['own_kept_mean']}; objective residual rules "
                f"{o['rule_rel_residual_mean']}, controls vs stacked {o['controls_rel_to_stacked']}")
    write_out(True)

    # ---- grading: stacked (stored edits together) and every merged variant, stack_check's rows
    t0 = time.time()
    for seed in seeds:
        st = ostate[seed]
        inc = st["inc"]
        log(f"order seed {seed}: {[s['task'] + ':' + str(s['episode']) for s in inc]}")
        evals = [("stacked", [e for s in inc for e in S.entries(s)])]
        for v in variants:
            ents = merged_entries(inc, st["store"][v["name"]], f"{v['name']}:seed{seed}:N{n}")
            evals.append((v["name"], ents))
            if v["name"] == primary["name"]:
                save_merged(out / f"regmean_seed{seed}_N{n}.npz", ents)
        for variant, stack in evals:
            for pos, s in enumerate(inc):
                t1 = time.time()
                try:
                    o, r = s["sess"].dev_eval(stack)
                    row = {"variant": variant, **S.make_row(seed, n, pos, s, S.metrics(r), s["solo"], s["solo_out"], o,
                                                           time.time() - t1, s["dev_reward_final"])}
                    S.append_jsonl(ans_path, {"kind": variant, "order_seed": seed, "N": n, "session_id": s["session_id"],
                                              "answers": K.cut(o)})
                except Exception as ex:                                # noqa: BLE001  (recorded; the next rule runs)
                    errors += 1
                    row = {"variant": variant, "order_seed": seed, "N": n, "position": pos, "session_id": s["session_id"],
                           "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                    log(f"seed {seed} {variant} {s['session_id']} FAILED: {row['error']}")
                rows.append(row)
                S.append_jsonl(rows_path, row)
                tick(f"seed{seed} {variant} {s['task']}:{s['episode']}")
            rs = [x for x in rows if x.get("variant") == variant and x["order_seed"] == seed and "error" not in x]
            if rs:
                sm = S.summarize_rows(rs)
                log(f"seed {seed} N {n} {variant}: retention {sm['retention_dev_mean']} (min {sm['retention_dev_min']}, "
                    f"{sm['n_retention_below_0.9']} under 0.9), dev {sm['dev_mean']} vs solo {sm['solo_dev_mean']}, target "
                    f"{sm['target_success_mean']} vs solo {sm['solo_target_success_mean']}, general kept "
                    f"{sm['general_kept_mean']} vs solo {sm['solo_general_kept_mean']}, works {sm['n_works']}/{sm['n_works_solo']}")
        if ref_rows:
            mine = {x["session_id"]: x.get("dev_reward") for x in rows
                    if x.get("variant") == "stacked" and x["order_seed"] == seed and "error" not in x}
            cmp_ = {sid: {"here": v, "reference": ref_rows.get((seed, sid))} for sid, v in mine.items()}
            stacked_vs_ref[str(seed)] = {"n_equal": sum(1 for x in cmp_.values() if x["reference"] is not None and
                                                        x["here"] is not None and abs(x["here"] - x["reference"]) <= 1e-4),
                                         "n_compared": sum(1 for x in cmp_.values() if x["reference"] is not None),
                                         "rules": cmp_}
        t_grade = time.time() - t0
        write_out(True)

    ev.set_stack([])
    restored = all(torch.equal(m.weight.data, w0) for m, w0 in zip(ev.down, ev.W0))
    if not restored:
        warnings.append("restore check failed: down_proj weights differ from the original after set_stack([])")
    memory["end"] = mem_now()
    t_grade = time.time() - t0
    write_out(False)
    _, by_v = summarize(rows, names, seeds, n)
    for v, x in by_v.items():
        log(f"{v}: retention over orders {x['retention_dev_mean']}, dev {x['dev_mean']} (solo {x['solo_dev_mean']}), general "
            f"kept {x['general_kept_mean']} (solo {x['solo_general_kept_mean']}), controls {x['control_kept_mean']}")
    log(f"done: {len(rows)} rows, {errors} errors, max_memory_allocated {mem_now()} GiB, {time.time() - t_start:.0f} s")
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_target=round((time.time() - t_start) / 3600, 6))
    return 0 if errors == 0 and restored else 1


if __name__ == "__main__":
    sys.exit(main())
