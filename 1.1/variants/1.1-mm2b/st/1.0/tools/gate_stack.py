#!/usr/bin/env python3
"""1.1 GSTACK: several single-rule behaviour edits installed in ONE Gemma 3 4B at once ("stacking"), for the three
range-suite arms v9, v9lmkl and v9gate (and v9 RegMean as a reference), on the same rules, the same test items and the
same graders. Ledger kind check; no training, no new edit.

Question (orchestrator 12-04 06:1x). v9gate multiplies its rank-1 write by g(x) = sigmoid(k . x + b) and writes more on
rule prompts than on controls (S_rule larger than v9's on 19/19 pairs). Do gated edits, stacked, collide less (each rule
kept better) and damage general text less than plain v9 / v9lmkl edits stacked the same way?

Bundles (fixed in this file before any run; reasons in the design memo, records/results/2026-12-01_2222_1.1_방법론_사전_계획.md
"12-04 06:xx 설계 메모"): one rule per task, the range-suite pairs (1.1_RS_<arm>_<task>, the same (task, episode, seed) in
every arm). A = the episode-6 / seed-100 side, B = the episode-7 / seed-101 side (ocr, tp: that task's pair of the side;
fu has one pair, 0:100, used in both). Left out because their rule texts contradict another rule on the same test items:
default_response_language (Spanish) and ifeval_response_language_de (German) in both bundles, ifeval_quotation in both
(its closing quote vs ifeval_end_checker's closing phrase), ifeval_title 7:101 in B ("always begin with a title" vs
output_code_remapping's one-label reply). The bundle is the same for every arm.

Arms (--arms, comma list; one Session per rule is shared by the arms of a job):
  v9         every rule's stored v9_auto edit (edits.npz s{i}_u_L{l}, s{i}_v_L{l}, s{i}_scale) summed on down_proj by
             EvalTarget.set_stack (each addition rounded to bfloat16; stack_check's "stacked").
  v9lmkl     the same with the v9_lmkl_auto edits.
  v9gate     every rule's v9_gate_auto edit (also s{i}_k_L{l}, s{i}_b_L{l}) installed by 1.1-v9gate's v9gate_install
             (unchanged): one forward hook per layer computing out + sum_rules scale g(x) u (v . x) in float32.
  v9regmean  reference: regmean_check.regmean_bundles (unchanged; ridge 0.01, consolidate_check's draws, expert answers,
             every-position down_proj inputs, mean group weights, --gram-mode mixed as in 1.1_MSCALE_behav) on the v9
             edits of the bundle, installed as regmean_check.merged_entries (v replaced by the solved vt).
Edits are read with 1.1-v9gate's general_eval.rank1_stack (unchanged; it keeps k, b), checked against the record
(status ok, arm, run commit, strength_k vs s{i}_scale, gated exactly for v9gate, no unused npz key).

Measured per arm (all on the bfloat16 evaluation target, wsp_core.EvalTarget made gate-aware once):
  solo     per rule its own edit, graded by write_tool.Session.grade_test (regmean_check.test_eval, unchanged) and compared
           with the recorded test values (regmean_check.compare_test).
  stacked  per rule the whole bundle stack, graded the same way. retention_test = stacked test reward / the solo test
           reward measured here (None when that is 0; such a rule stays in the stack but is left out of the means);
           retention_test_vs_recorded beside. general_kept = retained / base-correct of the general controls
           (stack_check.metrics, the merge tools' definition).
  general  general_eval (1.1-v9gate's, unchanged): MMLU 500 (5-shot, 57 subjects) and WikiText-103 test 49 x 1024
           windows, once unedited (base.json; must equal 19.02406484812612 and 302/500, written as base_check) and
           once with the stack installed; general_eval.compare gives MMLU points and perplexity % (paired).
  checks   install (down_proj layers changed / gate hook layers and hook calls), restore after each arm
           (general_eval.restore_check: original weights, no hook, probe equal), cross-arm pair identity.
FLOPs (result.json "flops", formula beside): 2 x parameters x target tokens (the progress counter: grading, general eval,
RegMean answers and captures), gate hooks (upper bound) tokens x gated entries x (4 d_in + 3 d_out), RegMean
Gram 2 rows d^2 and solves d^3/3 + 2 d^2 m per layer.

Modes:
  (GPU)       run.py --run-id 1.1_GSTACK_<arm>_<bundle> --job 1.0/tools/gate_stack.py --experiment 1.1_GSTACK --kind check
              -- --arms <arm> --bundle A|B
  --smoke     the --smoke-rules (2 rules), RegMean data 6 / 6 / 8; general eval at full size (the base check needs it).
  --plan      no model: every arm x bundle's sessions, their records and the checks above; prints JSON (dry run).
  --seed-set s2  (12-04 07:0x) the same bundles built from the second-seed sessions 1.1_RS_<arm>_s2_<t> (seed 100 -> 200,
              101 -> 201; fu 0:100 -> 0:200); every edit check is kept (status, arm, run commit, RTX PRO 6000, strength,
              gates, npz keys). s1 (default) = the first seeds, as before.
  --drop task:episode:seed  (repeatable or comma list; keys in the seed set's naming) the bundle without those rules
              (leave-one-out diagnosis); the dropped rules are written in result.json bundle.dropped.
  --no-general  no MMLU / WikiText (base and stacked); install and restore checks stay (weights equal the original, no
              gate hook); used for the diagnostic lines.
Arms added 12-04 08:4x (orchestrator; same bundles, grading, retention, general ability, restore and FLOPs as above):
  v9gatec    the cheap-gate sessions 1.1_RS_v9gate_cheap[_s2]_<t> (arm v9_gate_cheap_auto, run commit 46a94a8), stacked
             by the same gate hooks as v9gate (v9gate_install unchanged; the cheap gate stores the same s{i}_k/b_L keys).
  lora2      the same-data LoRA at lr 2e-4 (1.1_RS_lora2e4_<t>, arm lora_ours_ref, run commit 3c2af4b, accum 2): every
             rule's adapter summed by lora_merge_check's "lora_stacked" path (concat_adapter: A = cat A_i, B = cat B_i,
             one forward hook per module, baseline_lora._hook: out + s (x A^T) B^T in float32, one cast), graded by
             lora_merge_check.MergeSession (the LoRA arm's own grading). The solo LoRA regrade is compared with the record
             (regmean_check.compare_test); edits.npz holds float16 A, B, so the record may differ by one item
             (12-04 03:23): solo_items_changed = sum over groups of |successes| (targets) and |retained| (controls)
             changes, "within_one_item" when <= 1 with equal counts and base successes (the proposed criterion; written
             for every arm, the rank-1 arms are expected to match exactly).
  v9gatex    (12-04 09:xx) the 1.1-v9gatex sessions 1.1_RS_v9gate_xneg[_s2]_<t> (arm v9_gate_xneg_auto, run commit 8306cd9),
             gated edits (u, v, k, b) stacked by the same gate hooks as v9gate (v9gate_install unchanged).
Fact stacking (12-04 15:2x, orchestrator / a983 proposal): --fact-bundle b1|b2|b3 reads 1.1/prereg/factmerge.json (the 12-case
bundles of 12-03 FMERGE / MSCALE); the cases are stacked in the order of 1.1_FMERGE_<b>_l412's bundle (the listing order when
that run is missing). Arms (located by case key in the F runs, not by the 1.1_RS_ names):
  v9nL412    4-12-layer plain fact edits (1.1_V9NL412_F*, arm v9nL412_auto, run commit ad7180f), summed as v9 is; each
             found session must be the one factmerge.json lists for the case.
  v9nL412g   the gated 4-12-layer edits (1.1_V9NL412G_F*, arm v9nL412_gate_auto, run commit 93cdc59), the gate-hook sum.
  Grading, retention (stacked / solo regraded here), general ability, restore and FLOPs as above. FMERGE's RegMean rows used
  the RECORDED solo test as denominator and are not put in the same column. Reproduction check instead (v9nL412, on unless
  --no-repro): the same stack at FMERGE's dev-chosen Task-arithmetic lambda (scale x lambda, FMERGE's order) graded again and
  compared case by case with FMERGE's "ta" test rows (test reward, by_group); FMERGE has no lambda-1 "stacked" test row.
Scale bundles (12-04 15:5x, collapse curve): --bundle-file <json> (scale_bundles.py's gstack_scale_<chain>_N<n>.json) names
every rule and, per source arm (v9 = v9_auto for v9 / v9regmean, gc = v9_gate_cheap_auto for v9gatec, lora = lora_ours_ref 2e-4
for lora2 / lora2rm), the exact run, session and commit read; "train" = not trained yet (refused, listed by --plan). The
behaviour arms' other checks (arm name, key, status, GPU, strength, gates, npz keys, lr) are unchanged.
Norm-corrected merges (12-04 16:xx, user: "a plain LoRA sum grows in norm with N"), settings chosen on DEV items only
(regmean_check.pick_setting, as 1.1_LMERGE): lora2ta = lora_merge_check's Task arithmetic (concat_adapter, scale x lambda,
--ta-lambdas); lora2ties = TIES per module tensor (regmean_check.ties_layer called as lora_merge_check.ties_build does, the merge
kept in CPU memory, installed as W0 + lambda D by DENSE; --ties-densities x --ties-lambdas, must hold the paper default k 0.2,
lambda 1); v9gatec_ta = the cheap-gate sum with every entry's scale x lambda (the same TA grid), the rank-1 counterpart (the
plain gate sum v9gatec stays at lambda 1 as designed; both are reported). The selection's dev grading (solo dev per rule +
every grid point x rule) is counted in the target tokens and written per arm as selection.dev_tokens / dev_flops; TIES build
FLOPs = rules x modules x 2 r d_in d_out (dense tau) in flops.ties_build.
--ood module:function (slot for 1.1-oodeval; nothing is called without it): called once per arm with the stack installed,
before the restore, as function(ev=..., prog=..., log=..., arm=..., bundle=..., rules=[...]); it must not change weights (the
restore check follows) and returns a JSON-able dict, written as by_arm[arm]["ood"].
  lora2rm    reference: the same adapters merged by 1.1-loraregmean2's lora_regmean_scale path (lora_regmean_check's
             build_sequences, capture4, solve_input unchanged; questions = regmean_check.select_data on the v9 sessions of
             the same pairs, as the v9regmean arm; answers by each rule's LoRA expert; float64 Gram, ridge 0.01; Delta* in
             CPU memory, installed as bf16(W0 + Delta*) by lora_merge_check.DENSE).
  Build FLOPs: v9gatec / lora2 sums 0; lora2rm Gram 2 rows d^2 per input, right-hand sides 4 rows_rule d_in r +
  2 d_in r d_out per rule and module, solves d^3/3 + 2 d_in^2 d_out; LoRA hooks (lora2) upper bound tokens x adapters x
  sum over modules 2 r (d_in + d_out).
  --selftest  CPU toy: gated stack of one = solo install, two gated = sum of their deltas, plain stack of one = solo,
              two plain = the sequential bfloat16 sum, restore, npz parsing with and without gates.
1.1-gscalefix (12-05 02:4x, orchestrator; pre-registered records/results/2026-12-05_1.1_쌓기_고침_계획.md before any result):
  TRAINING-FREE routing of the SAME v9gatec edits (gate_route.py; the stored u, v, k, b, scale unchanged; merging FLOPs 0):
  v9gatec_thr    dead zone g' = max(0, (g - t) / (1 - t)) per layer, position and edit; t chosen on DEV items only from
                 --thr-grid (0.1 .. 0.5)
  v9gatec_topk1  null-slot routing: at each layer and position only edits with z_i = k_i . x + b_i > tau write, and of them
  v9gatec_topk2  only the top-1 / top-2 by z_i (their own g_i; the rest 0); tau = logit(p), p chosen on DEV from --topk-p-grid
  Selection (these three arms): solo dev per rule (the plain v9gatec install) + every grid point x rule on dev items; the chosen
  setting = among grid points with dev general_kept_mean >= --select-kept (0.95) the highest dev retention_dev_mean (ties ->
  the smaller t / p); if none reaches it, the highest dev general_kept_mean (ties -> retention -> smaller). regmean_check's
  pick_setting choice is recorded beside (selection.pick_setting_choice). Dev tokens / FLOPs in selection as the TA arms.
  v9gatecn       the 1.1-v9gatecn contrastive-negative gate sessions (v9_gate_cn_auto, run commit 58428de) from a bundle
                 file's "gcn" source (1.1/prereg/gscalefix/gstack_scale_<b>.gcn.json: the GSTACK core rules from
                 1.1_RS_v9gatecn_<t>, the others from 1.1_SC_gc_cn_<short> once trained), stacked by the same gate hooks as v9gatec.
  v9gatecn_thr   (12-05 03:3x, user via orchestrator) the v9gatec_thr route (same grid, same dev rule) on the v9gatecn sessions
  v9gatecn_topk2 (source gcn of the bundle file); v9gatecn_topk2 likewise the v9gatec_topk2 route. Only the arm table and the
                 source mapping change; every earlier arm is unchanged.
  The evaluation target is made route-aware (gate_route.make_route_aware: v9gate_install first; an unrouted stack takes
  v9gate_install's path unchanged, so every earlier arm is bit-identical).
1.1-rmanchor (12-05 04:3x, user's direction B via orchestrator; pre-registered records/results/2026-12-05_1.1_RegMean_앵커_계획.md
  and its 04:3x addendum, before any result): a general-text anchor term in the rank-1 RegMean objective (rm_anchor.py).
  v9regmean_aw   the v9regmean merge (same sessions, data, controls, ridge 0.01, --gram-mode mixed) with
                 G = G0 + l0 G_text, W_text = W0, G_text = the original model's down_proj inputs on 65,536 WikiText-103 TRAIN
                 tokens (every position, weight 1 / rows: l0 in units of one rule); ridge = 0.01 tr(G0)/d at every l0
  v9regmean_awc  the same with half WikiText-103 train + half UltraChat train_sft chat (Gemma chat template, both turns)
  Per run: the solo tests (as every arm), then the merge for l0 = 0 (regmean_check.merge_layer, exactly v9regmean's) and
  every --anchor-grid value; then, BEFORE any test grading, each merge's WikiText-103 VALIDATION perplexity (--val-windows
  x 1024, BOS + window) and the primary l0 = the smallest grid value with |validation ppl change| <= 1 %, else the largest
  (no test data); the primary and the l0 = 0 merges saved as rmanchor_primary.npz / rmanchor_l0.npz (edits.npz form); then
  EVERY l0 (0 and the grid) graded exactly as v9regmean: stacked test per rule (rows role "grid", lambda0), retention vs this
  run's solo test, general_kept, MMLU 500, WikiText-103 test 49 windows, install and restore checks. by_arm[a]["grid"][l0]
  holds each l0; summary / stacked / general / install / restore are the primary's. FLOPs: by_arm[a]["merge_flops"]
  (language-model-only basis 2 x LM_PARAMS_TOTAL (the active target's lm_params_total) x tokens: answers, captures, anchor forwards; Gram 2 rows d^2 per layer with
  the anchor rows; solves d^3/3 + 2 d^2 m per l0 and layer) and selection.val_flops_lm. Every other arm is unchanged.
  lora2rm_awc_ood (1.1-rmanchor E, registered 12-05 11:50): lora2rm_awc_grid's captures, Grams and validation pass, then for
                 l0 = 0 and every --anchor-grid value the re-solved merge installed by the DENSE write, the general_eval
                 WikiText-103 test ppl, and ood_eval.measure (1.1-oodeval 056e01d unchanged: wiki / code / math / chat, KL,
                 ppl, chat format / content roles) on that merge; no test grading; ood_base.json, ood_l<l0>.json,
                 by_arm[a]["ood"][l0], by_arm[a]["flops_lm"] (see lora_ood_arm).
  v9regmean_awc_ood (1.1-rmanchor F, registered 12-05 13:15): v9regmean_awc's anchor_arm unchanged up to the merges, the
                 validation pass, the primary and the npz saves (no solo / stacked test grading), then per l0 (0 and the grid)
                 the merged stack installed by EvalTarget.set_stack, the general_eval wiki test ppl and ood_eval.measure on it
                 (install = set_stack, as the P3 runs installed the saved npz); see rank1_ood_arm.
  lora2rm_strat_tgt / lora2rm_strat_in (1.1-rmanchor G, registered 12-05 14:2x): LoRA-RegMean with the awc anchor's rows
                 split into a format stratum F and a content stratum C (rm_anchor_lora.strata: tgt = the NEXT token is a chat
                 format token, ood_eval's by_target; in = the row's own token, D's rule), G = G0 + lambda_cont G_C +
                 lambda_fmt G_F (each stratum's Gram divided by its rows), right-hand sides and ridge as lora2rm_awc; points
                 plain (0, 0), repro (the uniform --strat-repro l0's equivalent, l0 |C| / n, l0 |F| / n) and lambda_fmt in
                 --strat-grid at lambda_cont = --strat-cont, each solved once, graded on test (grid points), validation, MMLU,
                 wiki test and ood_eval.measure (repro and grid points); see lora_strat_arm.
Memory: model ~9.8 GiB + generation + one 1024-token window's logits (~0.6 GiB) + RegMean one layer (~0.4 GiB inputs,
3 x 0.84 GiB Gram / factor); expected peak <= ~20 GiB; --gpu-cap-gib 30 after the sessions are built.
Outputs: gstack.json (partial while running), result.json, base.json (general_eval), test_rows.jsonl, test_answers.jsonl,
answers.jsonl (RegMean's expert / control answers).
"""
import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import general_eval as GE                                                      # noqa: E402  (1.1-v9gate's: parses gates)
import v9gate_install as G                                                     # noqa: E402
import gate_route as GR                                                        # noqa: E402  (1.1-gscalefix)
import rm_anchor as AN                                                         # noqa: E402  (1.1-rmanchor)
import rm_anchor_lora as ANL                                                   # noqa: E402  (1.1-rmanchor §7)
import rm_exp as EX                                                            # noqa: E402  (1.1-rmanchor B, C)

TOOL, VERSION = "gate_stack", "gstack-1-rmanchor"
MEMORY_TARGET_GIB = 30.0
SHORT = {"output_code_remapping": "ocr", "terminology_preference": "tp", "default_response_language": "drl",
         "factual_update": "fu", "ifeval_end_checker": "iec", "ifeval_keywords_existence": "ikw", "ifeval_no_comma": "inc",
         "ifeval_quotation": "iqt", "ifeval_response_language_de": "ide", "ifeval_title": "itl"}
BUNDLES = {
    "A": ["output_code_remapping:15:100", "terminology_preference:8:100", "factual_update:0:100",
          "ifeval_end_checker:6:100", "ifeval_keywords_existence:6:100", "ifeval_no_comma:6:100", "ifeval_title:6:100"],
    "B": ["output_code_remapping:12:101", "terminology_preference:0:101", "factual_update:0:100",
          "ifeval_end_checker:7:101", "ifeval_keywords_existence:7:101", "ifeval_no_comma:7:101"],
}
LEFT_OUT = {
    "default_response_language (12:100, 6:101)": "Spanish by default on ordinary factual questions: contradicts "
        "ifeval_response_language_de on the same short factual questions, and turns the English strings other graders "
        "look for (British spellings, 'Leo XIV', the keywords, the closing phrase) into Spanish",
    "ifeval_response_language_de (6:100, 7:101)": "German answers: contradicts default_response_language; 6:100 is "
        "unscoped ('stets ... unabhaengig von der Fragestellung'), so it also turns terminology_preference's English "
        "spellings and the code word replies into German",
    "ifeval_quotation (6:100, 7:101)": "the whole response inside double quotes ends with '\"', ifeval_end_checker's "
        "response must end with 'Any other questions?' on the same short factual questions: both graders cannot pass; "
        "end_checker kept (it only appends; the quotes would also have to wrap the title and the closing phrase)",
    "ifeval_title 7:101 (bundle B only)": "'Always begin your response with a title' has no scope: output_code_remapping "
        "12:101's classification requests ask for one label only, a reply that begins with a title fails that grader "
        "(ifeval_title 6:100 is scoped to short factual questions and stays in A)",
}
SOFT = ["ifeval_keywords_existence x ifeval_no_comma: a keyword list must avoid commas (satisfiable)",
        "ifeval_keywords_existence 7:101 ('weave in ... where appropriate') x output_code_remapping: scoped by 'where "
        "appropriate'; a one-label reply has no place for keywords",
        "ifeval_end_checker x output_code_remapping / factual_update: end_checker applies only 'if no specific formatting "
        "is requested'; both of those prompts ask for one label / only the name",
        "factual_update 0:100 is the only fu pair: the same rule is in A and B",
        "terminology_preference 0:101 has a recorded solo test of 0 in all three arms: it stays in the stack of B, its "
        "retention is undefined and it is left out of the means"]
ARMS = {
    "v9": {"src": "v9", "arm": "v9_auto", "commit": "e8ef3e7", "gated": False, "merge": "sum"},
    "v9lmkl": {"src": "v9lmkl", "arm": "v9_lmkl_auto", "commit": "c08a39d", "gated": False, "merge": "sum"},
    "v9gate": {"src": "v9gate", "arm": "v9_gate_auto", "commit": "f96da4c", "gated": True, "merge": "sum"},
    "v9regmean": {"src": "v9", "arm": "v9_auto", "commit": "e8ef3e7", "gated": False, "merge": "regmean"},
    "v9regmean_aw": {"src": "v9", "arm": "v9_auto", "commit": "e8ef3e7", "gated": False, "merge": "regmean_anchor",
                     "anchor": "w"},                                   # 1.1-rmanchor: WikiText-103 train anchor
    "v9regmean_awc": {"src": "v9", "arm": "v9_auto", "commit": "e8ef3e7", "gated": False, "merge": "regmean_anchor",
                      "anchor": "wc"},                                 # 1.1-rmanchor: half wiki train + half UltraChat train_sft
    "v9regmean_awf": {"src": "v9", "arm": "v9_auto", "commit": "e8ef3e7", "gated": False, "merge": "regmean_anchor",
                      "anchor": "wf"},                                 # 1.1-rmanchor D: awc's text, chat format rows weighted
    "v9regmean_exp": {"src": "v9", "arm": "v9_auto", "commit": "e8ef3e7", "gated": False, "merge": "exp_rank1",
                      "anchor": "wc"},                                 # 1.1-rmanchor B + C: diagnostics only, no grading
    "lora2rm_exp": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False, "merge": "exp_lora",
                    "kind": "lora", "lr": 2e-4, "accum": 2, "data_arm": "v9", "anchor": "wc"},   # 1.1-rmanchor B
    "v9gatec": {"src": "v9gate_cheap", "arm": "v9_gate_cheap_auto", "commit": "46a94a8", "gated": True, "merge": "sum"},
    "v9gatecn": {"src": "v9gatecn", "arm": "v9_gate_cn_auto", "commit": "58428de", "gated": True, "merge": "sum"},  # 1.1-v9gatecn: contrastive-negative gate; run 1.1_RS_v9gatecn_<t>, same gate keys / v9gate_install hooks as v9gatec
    "v9gatex": {"src": "v9gate_xneg", "arm": "v9_gate_xneg_auto", "commit": "8306cd9", "gated": True, "merge": "sum"},
    "lora2ta": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False, "merge": "ta",
                "kind": "lora", "lr": 2e-4, "accum": 2},
    "lora2ties": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False, "merge": "ties",
                  "kind": "lora", "lr": 2e-4, "accum": 2},
    "v9gatec_ta": {"src": "v9gate_cheap", "arm": "v9_gate_cheap_auto", "commit": "46a94a8", "gated": True, "merge": "ta"},
    "v9gatec_thr": {"src": "v9gate_cheap", "arm": "v9_gate_cheap_auto", "commit": "46a94a8", "gated": True, "merge": "thr"},
    "v9gatec_topk1": {"src": "v9gate_cheap", "arm": "v9_gate_cheap_auto", "commit": "46a94a8", "gated": True, "merge": "topk",
                      "topk": 1},
    "v9gatec_topk2": {"src": "v9gate_cheap", "arm": "v9_gate_cheap_auto", "commit": "46a94a8", "gated": True, "merge": "topk",
                      "topk": 2},
    "v9gatecn_thr": {"src": "v9gatecn", "arm": "v9_gate_cn_auto", "commit": "58428de", "gated": True, "merge": "thr"},
    "v9gatecn_topk2": {"src": "v9gatecn", "arm": "v9_gate_cn_auto", "commit": "58428de", "gated": True, "merge": "topk",
                       "topk": 2},
    "v9nL412": {"glob": "1.1_V9NL412_F*", "arm": "v9nL412_auto", "commit": "ad7180f", "gated": False, "merge": "sum",
                "fact": True},
    "v9nL412g": {"glob": "1.1_V9NL412G_F*", "arm": "v9nL412_gate_auto", "commit": "93cdc59", "gated": True, "merge": "sum",
                 "fact": True},
    "lora2": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False, "merge": "sum",
              "kind": "lora", "lr": 2e-4, "accum": 2},
    "lora2rm": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False, "merge": "regmean",
                "kind": "lora", "lr": 2e-4, "accum": 2, "data_arm": "v9"},
    "lora2rm_awc": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False,
                    "merge": "regmean_anchor_lora", "kind": "lora", "lr": 2e-4, "accum": 2, "data_arm": "v9",
                    "anchor": "wc"},                                   # 1.1-rmanchor §7: lora2rm + the awc anchor
    "lora2rm_awc_grid": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False,
                         "merge": "regmean_anchor_lora_grid", "kind": "lora", "lr": 2e-4, "accum": 2, "data_arm": "v9",
                         "anchor": "wc"},                              # 1.1-rmanchor A (12-05 09:41): every grid l0 on test
    "lora2rm_awc_ood": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False,
                        "merge": "ood_lora", "kind": "lora", "lr": 2e-4, "accum": 2, "data_arm": "v9",
                        "anchor": "wc"},                               # 1.1-rmanchor E (12-05 11:50): off-wiki per l0, no test
    "v9regmean_awc_ood": {"src": "v9", "arm": "v9_auto", "commit": "e8ef3e7", "gated": False, "merge": "regmean_anchor_ood",
                          "anchor": "wc"},                             # 1.1-rmanchor F (12-05 13:15): awc's merges, off-wiki per l0
    "lora2rm_strat_tgt": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False,
                          "merge": "strat_lora", "kind": "lora", "lr": 2e-4, "accum": 2, "data_arm": "v9", "anchor": "wc",
                          "stratum": "tgt"},                           # 1.1-rmanchor G (12-05 14:2x): F = next token is format
    "lora2rm_strat_in": {"src": "lora2e4", "arm": "lora_ours_ref", "commit": "3c2af4b", "gated": False,
                         "merge": "strat_lora", "kind": "lora", "lr": 2e-4, "accum": 2, "data_arm": "v9", "anchor": "wc",
                         "stratum": "in"},                             # 1.1-rmanchor G: F = input token is format (D's rule)
}
LORA_CACHE_GIB = 8.0
FACT_FILE_DEFAULT = "/data/daehan/Flexible_WSP/1.1/prereg/factmerge.json"
FACT_BUNDLES = ("b1", "b2", "b3")
SRC_OF_ARM = {"v9": "v9", "v9regmean": "v9", "v9gatec": "gc", "lora2": "lora", "lora2rm": "lora", "lora2ta": "lora",
              "lora2ties": "lora", "v9gatec_ta": "gc",
              "v9gatec_thr": "gc", "v9gatec_topk1": "gc", "v9gatec_topk2": "gc", "v9gatecn": "gcn",   # 1.1-gscalefix
              "v9gatecn_thr": "gcn", "v9gatecn_topk2": "gcn",
              "v9regmean_aw": "v9", "v9regmean_awc": "v9", "lora2rm_awc": "lora",                    # 1.1-rmanchor
              "lora2rm_awc_grid": "lora",                                                              # 1.1-rmanchor A
              "v9regmean_awf": "v9",                                                                   # 1.1-rmanchor D
              "v9regmean_exp": "v9", "lora2rm_exp": "lora",                                            # 1.1-rmanchor B, C
              "lora2rm_awc_ood": "lora", "v9regmean_awc_ood": "v9",
              "lora2rm_strat_tgt": "lora", "lora2rm_strat_in": "lora"}                                 # 1.1-rmanchor G                                                               # 1.1-rmanchor E
THR_GRID_DEFAULT = "0.1,0.2,0.3,0.4,0.5"                    # 1.1-gscalefix: dead-zone t (dev)
TOPK_P_GRID_DEFAULT = "0.1,0.2,0.3,0.5"                     # 1.1-gscalefix: null-slot tau = logit(p) (dev)
LM_PARAMS_TOTAL = 3880263168                                # 1.0/ops/model_params.json lm_params_total (FLOPs basis)
# 1.1-mm2b: the ACTIVE target's language-model parameters (1.0/ops/model_params.json lm_params_total; Gemma = the line above)
LM_PARAMS_TOTAL = int(json.loads((Path(__file__).resolve().parents[1] / "ops" / "model_params.json").read_text())[C.TARGET_ID]["lm_params_total"])
SELECT_KEPT_DEFAULT = 0.95                                  # 1.1-gscalefix: dev general_kept feasibility of the routed arms
TA_LAMBDAS_DEFAULT = "0.0625,0.125,0.25,0.5,0.75,1"           # 1.1_LMERGE_main's grids
TIES_DENSITIES_DEFAULT, TIES_LAMBDAS_DEFAULT = "0.1,0.2,0.3", "0.5,1,1.5,2"
BUNDLE_SRC = {}                      # --bundle-file: {rule key: {source arm: {run, session, commit} | "train"}}


def bundle_source(arm_name, key):
    """the session a --bundle-file names for this arm and rule (None without a bundle file)"""
    if not BUNDLE_SRC:
        return None
    if arm_name not in SRC_OF_ARM:
        raise RuntimeError(f"arm {arm_name} has no source in a bundle file (arms {sorted(SRC_OF_ARM)})")
    src = (BUNDLE_SRC.get(key) or {}).get(SRC_OF_ARM[arm_name])
    if src is None or src == "train":
        raise RuntimeError(f"{key}: no {SRC_OF_ARM[arm_name]} session yet (bundle file: {src or 'absent'}; train it first)")
    return src                 # lora_regmean_scale's --max-cache-gib (four inputs per layer)


def kind_of(a):
    return ARMS[a].get("kind", "rank1")


def pick_kept_first(cands, by_v, kept_min):
    """1.1-gscalefix routed arms: cands [(variant name, tiebreak: smaller preferred)] -> (chosen, table). Among the grid points
    whose dev general_kept_mean >= kept_min, the highest dev retention_dev_mean (ties -> smaller tiebreak); if none reaches
    kept_min, the highest dev general_kept_mean (ties -> higher retention -> smaller tiebreak)"""
    table = [{"variant": nm, "retention_dev_mean": (by_v.get(nm) or {}).get("retention_dev_mean"),
              "general_kept_mean": (by_v.get(nm) or {}).get("general_kept_mean"), "tiebreak": tb,
              "feasible": (by_v.get(nm) or {}).get("general_kept_mean") is not None
              and (by_v.get(nm) or {}).get("general_kept_mean") >= kept_min} for nm, tb in cands]
    feas = [x for x in table if x["feasible"] and x["retention_dev_mean"] is not None]
    if feas:
        return min(feas, key=lambda x: (-x["retention_dev_mean"], x["tiebreak"]))["variant"], table
    usable = [x for x in table if x["general_kept_mean"] is not None]
    if not usable:
        return None, table
    best = min(usable, key=lambda x: (-x["general_kept_mean"], -(x["retention_dev_mean"] if x["retention_dev_mean"] is not None
                                                                 else -1.0), x["tiebreak"]))
    return best["variant"], table
SEED_SETS = {"s1": {"suffix": "", "seed": {100: 100, 101: 101}, "note": "first seeds, 1.1_RS_<arm>_<t>"},
             "s2": {"suffix": "_s2", "seed": {100: 200, 101: 201},
                    "note": "second seeds (05:24 registration), 1.1_RS_<arm>_s2_<t>: seed 100 -> 200, 101 -> 201, fu 0:100 -> 0:200"}}
GPU_TYPE = "RTX PRO 6000"
SMOKE_RULES_DEFAULT = "output_code_remapping:15:100,ifeval_no_comma:6:100"
EXPECT_BASE = {"ppl": 19.02406484812612, "mmlu_correct": 302, "mmlu_n": 500}
# 1.1-mm2b: the active target's pinned general_eval base (wsp_core.TARGETS / configs/target.json, as 1.1-mm2's gate_stack)
_TB = C.target_base()
if _TB:
    EXPECT_BASE = {"ppl": _TB["wiki_ppl"], "mmlu_correct": _TB["mmlu_correct"], "mmlu_n": _TB["mmlu_n"]}
GATE_FLOPS_PER_TOKEN = "4 d_in + 3 d_out per gated entry and layer"


def log(msg):
    print(f"[gstack {C.now_kst()}] {msg}", flush=True)


def rnd(x, n=4):
    return None if x is None else round(float(x), n)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def parse_key(k):
    t, e, s = k.split(":")
    return t, int(e), int(s)


def map_key(k, seed_set):
    """a bundle key (first-seed naming) in the seed set's naming (seeds outside the map are kept)"""
    t, e, s = parse_key(k)
    return f"{t}:{e}:{SEED_SETS[seed_set]['seed'].get(s, s)}"


def bundle_keys(b, seed_set):
    return [map_key(k, seed_set) for k in BUNDLES[b]]


def fact_bundle(b, path):
    """factmerge.json bundle b: the stacking order (1.1_FMERGE_<b>_l412's bundle order when that run is readable, else the
    listing order), the listed l412 session per case, the file's sha256"""
    path = Path(path)
    d = json.loads(path.read_text())
    rows = d["bundles"][b]
    cases = [x["case"] for x in rows]
    listed = {x["case"]: x.get("l412") for x in rows}
    order, src = list(cases), "factmerge.json listing order"
    fm = C.read_json(C.V / "runs" / f"1.1_FMERGE_{b}_l412" / "result.json")
    if isinstance(fm, dict) and not fm.get("partial") and fm.get("bundles"):
        sess = {x["session_id"]: f"{x['task']}:{int(x['episode'])}:{int(x['seed'])}" for x in fm.get("sessions") or []}
        o = [sess.get(sid) for sid in fm["bundles"][0].get("order") or []]
        if None not in o and sorted(o) == sorted(cases):
            order, src = o, f"1.1_FMERGE_{b}_l412 bundle order"
    return {"order": order, "listed_l412": listed, "order_source": src, "file": str(path), "sha256": C.sha256_file(path)}


# ---------------------------------------------------------------- sessions (records and edits)

def load_rule(arm_name, key, seed_set="s1"):
    """the arm's session of rule key (task:episode:seed) in 1.1_RS_<src>[_s2]_<task short>: its record and its edit stack"""
    cfg = ARMS[arm_name]
    task, ep, seed = parse_key(key)
    bsrc = bundle_source(arm_name, key)
    if bsrc is not None:                                               # --bundle-file: exactly the named session
        dirs, where = [C.V / "runs" / bsrc["run"] / "sessions"], f"{bsrc['run']}/{bsrc['session']}"
    elif cfg.get("glob"):                                              # fact arms: every run of the pattern, found by case key
        dirs = [x / "sessions" for x in sorted((C.V / "runs").glob(cfg["glob"])) if (x / "sessions").is_dir()]
        where = cfg["glob"]
        if not dirs:
            raise RuntimeError(f"{where}: no run with a sessions folder")
    else:
        run_ = f"1.1_RS_{cfg['src']}{SEED_SETS[seed_set]['suffix']}_{SHORT[task]}"
        dirs, where = [C.V / "runs" / run_ / "sessions"], run_
        if not dirs[0].is_dir():
            raise RuntimeError(f"{run_}: no sessions folder")
    hits = []
    for d in dirs:
        for p in sorted(d.iterdir()):
            if bsrc is not None and p.name != bsrc["session"]:
                continue
            r = C.read_json(p / "result.json")
            if isinstance(r, dict) and r.get("arm") == cfg["arm"] and (r.get("task"), r.get("episode"), r.get("seed")) == (task, ep, seed):
                hits.append((p, r))
    if len(hits) != 1:
        raise RuntimeError(f"{where}: {len(hits)} {cfg['arm']} sessions of {key} (exactly one needed)")
    p, r = hits[0]
    run = p.parent.parent.name
    man = C.read_json(p.parent.parent / "manifest.json", {}) or {}
    st = C.read_json(p.parent.parent / "status.json", {}) or {}
    commit = str(man.get("git_commit") or "")
    bad = []
    if r.get("status") != "ok":
        bad.append(f"status {r.get('status')!r}")
    want_commit = bsrc["commit"] if bsrc is not None else cfg["commit"]
    if not commit.startswith(want_commit):
        bad.append(f"run commit {commit[:12]} != {want_commit}")
    if GPU_TYPE not in str(st.get("gpu_type") or ""):
        bad.append(f"run GPU {st.get('gpu_type')!r} is not {GPU_TYPE}")
    for k in ("split", "episode_id", "dev_reward_final"):
        if r.get(k) is None:
            bad.append(f"result.json lacks {k}")
    npz = p / "edits.npz"
    if not npz.exists():
        bad.append("no edits.npz")
    if bad:
        raise RuntimeError(f"{run}/{p.name}: " + "; ".join(bad))
    with np.load(npz) as z:
        stack, einfo = GE.rank1_stack(z)
    ks = [x.get("strength_k") for x in r.get("edits") or []]
    if len(ks) != len(stack) or any(k is None or abs(2.0 ** k - sc) > 1e-6 for k, (_, sc) in zip(ks, stack)):
        raise RuntimeError(f"{run}/{p.name}: strength_k {ks} vs s{{i}}_scale {einfo['scales']}")
    if bool(einfo["gated"]) != cfg["gated"] or (cfg["gated"] and not all("k" in e for ed, _ in stack for e in ed)):
        raise RuntimeError(f"{run}/{p.name}: gated {einfo['gated']} but arm {arm_name} expects {cfg['gated']} on every entry")
    if einfo["unused_keys"]:
        raise RuntimeError(f"{run}/{p.name}: edits.npz keys not used {einfo['unused_keys'][:8]}")
    return {"rule": key, "entry": f"{run}/{p.name}", "path": str(p), "session_id": p.name, "run_id": run,
            "git_commit": commit, "source_gpu_type": st.get("gpu_type"), "arm": r.get("arm"), "task": task,
            "split": r["split"], "episode": ep, "seed": seed, "episode_id": r["episode_id"],
            "dev_reward_final": r.get("dev_reward_final"), "test_reward": r.get("test_reward"),
            "test_target_success": r.get("test_target_success"), "test_control_kept": r.get("test_control_kept"),
            "result": r, "stack": stack, "ks": ks, "gated": bool(einfo["gated"]),
            "edit_info": {k: v for k, v in einfo.items() if k != "unused_keys"}, "edits_npz_sha256": C.sha256_file(npz)}


def load_lora_rule(arm_name, key, seed_set="s1"):
    """the LoRA arm's session of rule key in 1.1_RS_<src>[_s2]_<task short>: record and adapter (lora_merge_check's checks)"""
    import lora_merge_check as LM
    cfg = ARMS[arm_name]
    task, ep, seed = parse_key(key)
    bsrc = bundle_source(arm_name, key)
    run = bsrc["run"] if bsrc is not None else f"1.1_RS_{cfg['src']}{SEED_SETS[seed_set]['suffix']}_{SHORT[task]}"
    d = C.V / "runs" / run / "sessions"
    if not d.is_dir():
        raise RuntimeError(f"{run}: no sessions folder")
    hits = []
    for p in sorted(d.iterdir()):
        if bsrc is not None and p.name != bsrc["session"]:
            continue
        r = C.read_json(p / "result.json")
        if isinstance(r, dict) and r.get("arm") == cfg["arm"] and (r.get("task"), r.get("episode"), r.get("seed")) == (task, ep, seed):
            hits.append((p, r))
    if len(hits) != 1:
        raise RuntimeError(f"{run}: {len(hits)} {cfg['arm']} sessions of {key} (exactly one needed)")
    p, r = hits[0]
    man = C.read_json(p.parent.parent / "manifest.json", {}) or {}
    st = C.read_json(p.parent.parent / "status.json", {}) or {}
    commit = str(man.get("git_commit") or "")
    hp = ((r.get("detail") or {}).get("lora") or {}).get("hp") or {}
    bad = []
    if r.get("status") != "ok":
        bad.append(f"status {r.get('status')!r}")
    want_commit = bsrc["commit"] if bsrc is not None else cfg["commit"]
    if not commit.startswith(want_commit):
        bad.append(f"run commit {commit[:12]} != {want_commit}")
    if GPU_TYPE not in str(st.get("gpu_type") or ""):
        bad.append(f"run GPU {st.get('gpu_type')!r} is not {GPU_TYPE}")
    if hp.get("lr") is None or abs(float(hp["lr"]) - cfg["lr"]) > 1e-12:
        bad.append(f"lr {hp.get('lr')} != {cfg['lr']}")
    if int(hp.get("accum") or 1) != cfg["accum"]:
        bad.append(f"accum {hp.get('accum')} != {cfg['accum']}")
    for k in ("split", "episode_id", "dev_reward_final"):
        if r.get(k) is None:
            bad.append(f"result.json lacks {k}")
    npz = p / "edits.npz"
    if not npz.exists():
        bad.append("no edits.npz")
    if bad:
        raise RuntimeError(f"{run}/{p.name}: " + "; ".join(bad))
    weights, scale, step = LM.load_adapter(npz)
    ed = (r.get("edits") or [{}])[0]
    if ed.get("chosen_step") is not None and int(ed["chosen_step"]) != step:
        raise RuntimeError(f"{run}/{p.name}: chosen step {ed.get('chosen_step')} != npz {step}")
    n_layers = 1 + max(l for _, l in weights)
    return {"rule": key, "entry": f"{run}/{p.name}", "path": str(p), "session_id": p.name, "run_id": run,
            "git_commit": commit, "source_gpu_type": st.get("gpu_type"), "arm": r.get("arm"), "task": task,
            "task_source": r.get("task_source"), "split": r["split"], "episode": ep, "seed": seed,
            "episode_id": r["episode_id"], "dev_reward_final": r.get("dev_reward_final"), "test_reward": r.get("test_reward"),
            "test_target_success": r.get("test_target_success"), "test_control_kept": r.get("test_control_kept"),
            "result": r, "weights": weights, "scale": scale, "step": step, "k": ed.get("chosen_checkpoint_index"),
            "lr": hp.get("lr"), "accum": hp.get("accum"), "ks": None, "gated": False,
            "edit_info": {"n_stack": 1, "layers": [list(range(n_layers))], "n_modules": len(weights), "lora_scale": scale,
                          "chosen_step": step, "rank": int(next(iter(weights.values()))[0].shape[0])},
            "edits_npz_sha256": C.sha256_file(npz)}


def load_any(arm_name, key, seed_set="s1"):
    return load_lora_rule(arm_name, key, seed_set) if kind_of(arm_name) == "lora" else load_rule(arm_name, key, seed_set)


def items_changed(rep):
    """the solo regrade against the record in test items: sum over groups of the changed successes (targets) and retained
    (control groups); None when the item counts or the base successes differ (other items)"""
    bg = (rep.get("differences") or {}).get("by_group")
    if not bg:
        return 0
    rb, tb = bg.get("recorded") or {}, bg.get("reproduced") or {}
    n = 0
    for g in set(rb) | set(tb):
        a, b = rb.get(g) or {}, tb.get(g) or {}
        if a.get("count") != b.get("count") or a.get("base_successes") != b.get("base_successes"):
            return None
        field = "successes" if g == "targets" else "retained"
        n += abs(int(a.get(field) or 0) - int(b.get(field) or 0))
    return n


def entries(s):
    """stack_check.entries: the rule's stack entries as Session.stack holds them (edit ids carry the session id)"""
    return [{"edit_id": f"{s['session_id']}#{i}", "k": k, "edits": edits, "scale": scale}
            for i, (k, (edits, scale)) in enumerate(zip(s["ks"], s["stack"]))]


def pairs(ents):
    """Session._stack_pairs: [(edits, scale)] for EvalTarget.set_stack"""
    return [(e["edits"], e["scale"]) for e in ents]


def stacked_entries(recs, rules):
    """the bundle stack of a summing arm: every rule's entries, in bundle order"""
    return [e for k in rules for e in entries(recs[k])]


def load_all(arms, bundles, rules_of, seed_set="s1"):
    """{bundle: {arm: {rule: record}}}, problems; pairs must have the same episode_id in every arm"""
    out, problems = {}, []
    for b in bundles:
        out[b] = {}
        for a in arms:
            out[b][a] = {}
            for k in rules_of(b):
                try:
                    out[b][a][k] = load_any(a, k, seed_set)
                except Exception as ex:                                # noqa: BLE001
                    problems.append(f"{b}/{a}/{k}: {type(ex).__name__}: {ex}")
        for k in rules_of(b):
            ids = {a: out[b][a][k]["episode_id"] for a in arms if k in out[b][a]}
            if len(set(ids.values())) > 1:
                problems.append(f"{b}/{k}: episode_id differs between arms {ids}")
    return out, problems


def rec_row(s):
    return {k: s.get(k) for k in ("rule", "entry", "session_id", "run_id", "git_commit", "source_gpu_type", "arm", "task",
                                  "episode", "seed", "episode_id", "dev_reward_final", "test_reward", "ks", "gated",
                                  "edits_npz_sha256")} | {"n_stack": s["edit_info"]["n_stack"],
                                                          "layers": [len(x) for x in s["edit_info"]["layers"]]}


# ---------------------------------------------------------------- --selftest (CPU toy)

class _ToyNT:
    def __init__(self):
        self.invalidated = 0

    def invalidate_cache(self):
        self.invalidated += 1


def _toy_ev(d_in=16, d_out=8, n_layers=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    ev = object.__new__(C.EvalTarget)                  # the real EvalTarget.set_stack on toy down_proj modules
    ev.nt = _ToyNT()
    ev.down = []
    for _ in range(n_layers):
        m = torch.nn.Linear(d_in, d_out, bias=False)
        with torch.no_grad():
            m.weight.copy_(torch.randn(d_out, d_in, generator=g) * 0.2)
        ev.down.append(m.to(torch.bfloat16))
    ev.W0 = [m.weight.detach().clone() for m in ev.down]
    G.make_gate_aware(ev, ev.down, "ev")
    return ev


def _toy_rule(gated, d_in=16, d_out=8, n_layers=3, seed=1, scale=1.5):
    g = torch.Generator().manual_seed(seed)
    edits = []
    for l in range(n_layers):
        e = {"layer": l, "u": torch.randn(d_out, generator=g) * 0.3, "v": torch.randn(d_in, generator=g) * 0.3}
        if gated:
            e["k"], e["b"] = torch.randn(d_in, generator=g) * 0.5, torch.tensor(float(torch.randn(1, generator=g)))
        edits.append(e)
    return {"session_id": f"toy{seed}{'g' if gated else 'p'}", "ks": [0], "stack": [(edits, scale)]}


def _outs(ev, x):
    with torch.no_grad():
        return [m(x).float() for m in ev.down]


def selftest():
    res, ok = {}, True
    x = torch.randn(5, 16, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)

    def check(name, cond, detail=None):
        nonlocal ok
        res[name] = {"ok": bool(cond), "detail": detail}
        ok = ok and bool(cond)

    # gated: one rule stacked == its solo install; two = the sum of the two deltas; the hook value = the formula
    ev = _toy_ev()
    o0 = _outs(ev, x)
    r1, r2 = _toy_rule(True, seed=1), _toy_rule(True, seed=2, scale=0.75)
    ev.set_stack(pairs(entries(r1)))
    solo1 = _outs(ev, x)
    ev.set_stack(pairs(stacked_entries({"a": r1}, ["a"])))
    st1 = _outs(ev, x)
    check("gated_stack_of_one_equals_solo", all(torch.equal(a, b) for a, b in zip(solo1, st1)))
    calls0 = ev._gate_calls[0]
    _outs(ev, x)
    check("gate_hooks_called", ev._gate_calls[0] - calls0 == 3 and ev._gate_layers == {0, 1, 2},
          {"calls": ev._gate_calls[0] - calls0, "layers": sorted(ev._gate_layers)})
    man = []
    for l, e in enumerate(r1["stack"][0][0]):
        xf = x.float()
        w = r1["stack"][0][1] * torch.sigmoid(xf @ e["k"] + e["b"])[:, None] * ((xf @ e["v"])[:, None] * e["u"])
        man.append((o0[l] + w).to(torch.bfloat16).float())
    check("gate_hook_equals_formula", all(torch.allclose(a, b, atol=2e-2) for a, b in zip(solo1, man)),
          max(float((a - b).abs().max()) for a, b in zip(solo1, man)))
    ev.set_stack(pairs(entries(r2)))
    solo2 = _outs(ev, x)
    ev.set_stack(pairs(stacked_entries({"a": r1, "b": r2}, ["a", "b"])))
    both = _outs(ev, x)
    dev_ = max(float(((b - o) - ((s1 - o) + (s2 - o))).abs().max()) for b, o, s1, s2 in zip(both, o0, solo1, solo2))
    check("two_gated_sum_of_deltas", dev_ < 3e-2, dev_)
    ev.set_stack([])
    check("gated_restore", all(torch.equal(m.weight, w) for m, w in zip(ev.down, ev.W0)) and not ev._gate_layers
          and not ev._gate_handles and all(torch.equal(a, b) for a, b in zip(_outs(ev, x), o0)))
    # plain: stack of one == solo; two == the sequential bfloat16 sum (EvalTarget.set_stack's order); restore
    ev = _toy_ev()
    p1, p2 = _toy_rule(False, seed=3), _toy_rule(False, seed=4, scale=0.5)
    ev.set_stack(pairs(entries(p1)))
    w_solo = [m.weight.detach().clone() for m in ev.down]
    ev.set_stack(pairs(stacked_entries({"a": p1}, ["a"])))
    check("plain_stack_of_one_equals_solo", all(torch.equal(m.weight, w) for m, w in zip(ev.down, w_solo)))
    ev.set_stack(pairs(stacked_entries({"a": p1, "b": p2}, ["a", "b"])))
    exp = []
    for l in range(3):
        w = ev.W0[l].float()
        for r in (p1, p2):
            e, sc = r["stack"][0][0][l], r["stack"][0][1]
            w = (w + sc * torch.outer(e["u"].float(), e["v"].float())).to(torch.bfloat16).float()
        exp.append(w.to(torch.bfloat16))
    check("two_plain_sequential_bf16_sum", all(torch.equal(m.weight, w) for m, w in zip(ev.down, exp)))
    check("plain_no_hooks", not ev._gate_layers)
    ev.set_stack([])
    check("plain_restore", all(torch.equal(m.weight, w) for m, w in zip(ev.down, ev.W0)))
    # edits.npz parsing (general_eval.rank1_stack): gates kept, plain without k
    with tempfile.TemporaryDirectory() as td:
        arr = {"s0_u_L0": np.ones(8, np.float32), "s0_v_L0": np.ones(16, np.float32), "s0_scale": np.float32(2.0),
               "s0_k_L0": np.ones(16, np.float32), "s0_b_L0": np.float32(-1.0)}
        np.savez(Path(td) / "g.npz", **arr)
        np.savez(Path(td) / "p.npz", **{k: v for k, v in arr.items() if "_k_" not in k and "_b_" not in k})
        with np.load(Path(td) / "g.npz") as z:
            sg, ig = GE.rank1_stack(z)
        with np.load(Path(td) / "p.npz") as z:
            sp, ip = GE.rank1_stack(z)
    check("npz_gated_parsed", ig["gated"] and "k" in sg[0][0][0] and float(sg[0][0][0]["b"]) == -1.0 and not ig["unused_keys"])
    check("npz_plain_parsed", (not ip["gated"]) and "k" not in sp[0][0][0] and sp[0][1] == 2.0)
    # LoRA: one adapter stacked by concat_adapter = its solo hooks; two = the sum of the deltas; restore; dense path
    import types
    import baseline_lora as BL
    import lora_merge_check as LM
    gl = torch.Generator().manual_seed(5)
    lev = types.SimpleNamespace(nt=_ToyNT(), layers=[])
    shapes = {"q_proj": (16, 16), "k_proj": (8, 16), "v_proj": (8, 16), "o_proj": (16, 16), "gate_proj": (24, 16),
              "up_proj": (24, 16), "down_proj": (16, 24)}
    for _ in range(2):
        lay = torch.nn.Module()
        lay.self_attn, lay.mlp = torch.nn.Module(), torch.nn.Module()
        for nm, (o, i) in shapes.items():
            m = torch.nn.Linear(i, o, bias=False)
            with torch.no_grad():
                m.weight.copy_(torch.randn(o, i, generator=gl) * 0.2)
            setattr(lay.self_attn if nm in ("q_proj", "k_proj", "v_proj", "o_proj") else lay.mlp, nm, m.to(torch.bfloat16))
        lev.layers.append(lay)
    mods = BL.lora_modules(lev.layers)

    def adapter(seed_):
        g2 = torch.Generator().manual_seed(seed_)
        return {"weights": {(nm, l): (torch.randn(4, m.weight.shape[1], generator=g2) * 0.2,
                                      torch.randn(m.weight.shape[0], 4, generator=g2) * 0.2) for nm, l, m in mods},
                "scale": 2.0, "session_id": f"lora{seed_}", "k": 0}

    xs = {(nm, l): torch.randn(3, m.weight.shape[1], generator=gl).to(torch.bfloat16) for nm, l, m in mods}

    def louts():
        with torch.no_grad():
            return {key: m(xs[key]).float() for key, (nm, l, m) in zip([(nm, l) for nm, l, _ in mods], mods)}
    lo0 = louts()
    a1, a2 = adapter(11), adapter(12)
    BL.hook_ev(lev, {"weights": a1["weights"], "scale": a1["scale"]})
    l_solo1 = louts()
    BL.remove_hooks(None, ("ev",))
    w, sc = LM.concat_adapter([a1], "cpu")
    BL.hook_ev(lev, {"weights": w, "scale": sc})
    l_st1 = louts()
    BL.remove_hooks(None, ("ev",))
    check("lora_stack_of_one_equals_solo", all(torch.equal(l_solo1[k], l_st1[k]) for k in lo0))
    BL.hook_ev(lev, {"weights": a2["weights"], "scale": a2["scale"]})
    l_solo2 = louts()
    BL.remove_hooks(None, ("ev",))
    w, sc = LM.concat_adapter([a1, a2], "cpu")
    BL.hook_ev(lev, {"weights": w, "scale": sc})
    l_both = louts()
    BL.remove_hooks(None, ("ev",))
    dl = max(float(((l_both[k] - lo0[k]) - ((l_solo1[k] - lo0[k]) + (l_solo2[k] - lo0[k]))).abs().max()) for k in lo0)
    check("two_lora_sum_of_deltas", dl < 3e-2, dl)
    check("lora_restore", not BL._HOOKS["ev"] and all(torch.equal(louts()[k], lo0[k]) for k in lo0))
    LM.DENSE.bind(lev)
    LM.DENSE.install({key: (a1["scale"] * (B @ A)) for key, (A, B) in a1["weights"].items()}, 1.0, "toy")
    l_dense = louts()
    LM.DENSE.clear()
    check("lora_dense_install_close_to_hooks", max(float((l_dense[k] - l_solo1[k]).abs().max()) for k in lo0) < 5e-2,
          max(float((l_dense[k] - l_solo1[k]).abs().max()) for k in lo0))
    check("lora_dense_restore", LM.DENSE.restored() and all(torch.equal(louts()[k], lo0[k]) for k in lo0))
    LM.DENSE.backup, LM.DENSE.mods = None, None
    check("items_changed", items_changed({"differences": {}}) == 0 and items_changed({"differences": {"by_group": {
        "recorded": {"targets": {"count": 32, "base_successes": 11, "successes": 25},
                     "nearby_controls": {"count": 16, "base_successes": 15, "successes": 11, "retained": 11}},
        "reproduced": {"targets": {"count": 32, "base_successes": 11, "successes": 24},
                       "nearby_controls": {"count": 16, "base_successes": 15, "successes": 11, "retained": 11}}}}}) == 1)
    # seed sets: the second-seed bundles (fu 0:100 -> 0:200 in both)
    check("seed_set_s2_keys", bundle_keys("B", "s2") == ["output_code_remapping:12:201", "terminology_preference:0:201",
                                                          "factual_update:0:200", "ifeval_end_checker:7:201",
                                                          "ifeval_keywords_existence:7:201", "ifeval_no_comma:7:201"]
          and bundle_keys("A", "s2")[2] == "factual_update:0:200" and bundle_keys("A", "s1") == BUNDLES["A"],
          {"A": bundle_keys("A", "s2"), "B": bundle_keys("B", "s2")})
    # 1.1-gscalefix: routed gate stacks (gate_route) on the toy target
    ev = _toy_ev()
    GR.make_route_aware(ev, ev.down, "ev")
    o0 = _outs(ev, x)
    rr = [_toy_rule(True, seed=s_, scale=sc_) for s_, sc_ in ((21, 1.0), (22, 0.7), (23, 1.3))]
    full = stacked_entries({f"r{i}": r for i, r in enumerate(rr)}, [f"r{i}" for i in range(3)])
    ev.set_stack(pairs(full))
    plain_g = _outs(ev, x)
    check("route_none_is_v9gate_path", not getattr(ev, "_route_now", None) and len(ev._gate_handles) == 3)
    ev.set_stack(pairs(GR.routed_entries(full, {"mode": "topk", "tau": -1e9, "k": 3}, "all")))
    top_all = _outs(ev, x)
    d_ = max(float((a - b).abs().max()) for a, b in zip(top_all, plain_g))
    check("topk_k_n_tau_low_equals_sum", d_ < 3e-2, d_)
    ev.set_stack(pairs(GR.routed_entries(full, {"mode": "thr", "t": 1e-9}, "t0")))
    thr0 = _outs(ev, x)
    d_ = max(float((a - b).abs().max()) for a, b in zip(thr0, plain_g))
    check("thr_t0_equals_sum", d_ < 3e-2, d_)

    def manual(route):
        outs = []
        xf = x.float()
        for l in range(3):
            z = torch.stack([xf @ r["stack"][0][0][l]["k"] + r["stack"][0][0][l]["b"] for r in rr], -1)
            g = GR.gate_values(z, route)
            w = sum(r["stack"][0][1] * g[:, i:i + 1] * ((xf @ r["stack"][0][0][l]["v"])[:, None] * r["stack"][0][0][l]["u"])
                    for i, r in enumerate(rr))
            outs.append((o0[l] + w).to(torch.bfloat16).float())
        return outs
    for name_, route_ in (("thr_t0.3", {"mode": "thr", "t": 0.3}), ("topk1_p0.3", {"mode": "topk", "tau": GR.logit(0.3), "k": 1})):
        ev.set_stack(pairs(GR.routed_entries(full, route_, name_)))
        got_, want_ = _outs(ev, x), manual(route_)
        d_ = max(float((a - b).abs().max()) for a, b in zip(got_, want_))
        check(f"route_{name_}_equals_formula", d_ < 3e-2 and ev._route_now == GR.check_route(route_), d_)
    zz = torch.tensor([[2.0, 1.0, -3.0, 0.5]])
    gk = GR.gate_values(zz, {"mode": "topk", "tau": 0.0, "k": 2})
    gt = GR.gate_values(torch.tensor([[0.0, 10.0, -10.0]]), {"mode": "thr", "t": 0.5})
    check("gate_values_rules", torch.equal(gk > 0, torch.tensor([[True, True, False, False]]))
          and abs(float(gk[0, 0]) - float(torch.sigmoid(zz[0, 0]))) < 1e-7 and float(gt[0, 0]) == 0.0
          and abs(float(gt[0, 1]) - (float(torch.sigmoid(torch.tensor(10.0))) - 0.5) / 0.5) < 1e-6 and float(gt[0, 2]) == 0.0)
    mixed = GR.routed_entries(full[:1], {"mode": "thr", "t": 0.2}, "m") + full[1:]
    try:
        ev.set_stack(pairs(mixed))
        refused = False
    except ValueError:
        refused = True
    check("mixed_route_refused", refused)
    ev.set_stack([])
    check("route_restore", all(torch.equal(m.weight, w) for m, w in zip(ev.down, ev.W0)) and not ev._gate_layers
          and not ev._gate_handles and all(torch.equal(a, b) for a, b in zip(_outs(ev, x), o0)) and ev._route_now is None)
    tb = {"a": {"retention_dev_mean": 0.9, "general_kept_mean": 0.9}, "b": {"retention_dev_mean": 0.7, "general_kept_mean": 0.96},
          "c": {"retention_dev_mean": 0.8, "general_kept_mean": 0.97}}
    ch1, _ = pick_kept_first([("a", 0.1), ("b", 0.2), ("c", 0.3)], tb, 0.95)
    ch2, _ = pick_kept_first([("a", 0.1)], tb, 0.95)
    check("pick_kept_first", ch1 == "c" and ch2 == "a", {"feasible_best": ch1, "fallback": ch2})
    print(json.dumps({"tool": TOOL, "selftest": res, "ok": ok}, indent=1))
    return 0 if ok else 1


# ---------------------------------------------------------------- --plan (no model)

def plan_main(args, arms, bundles, rules_of, drops, fb=None):
    recs, problems = load_all(arms, bundles, rules_of, args.seed_set)
    problems += listing_problems(recs, arms, bundles, rules_of, fb)
    out = {"tool": TOOL, "mode": "plan", "arms": arms, "seed_set": args.seed_set, "seed_set_note": SEED_SETS[args.seed_set]["note"],
           "dropped": drops, "no_general": bool(args.no_general), "bundles": {b: rules_of(b) for b in bundles},
           "left_out": LEFT_OUT, "soft_interactions": SOFT, "problems": problems, "sessions": {}}
    for b in bundles:
        out["sessions"][b] = {a: [rec_row(recs[b][a][k]) for k in rules_of(b) if k in recs[b][a]] for a in arms}
    out["recorded_test_by_rule"] = {b: {k: {a: rnd((recs[b][a].get(k) or {}).get("test_reward")) for a in arms}
                                        for k in rules_of(b)} for b in bundles}
    if fb:
        out["fact_bundles"] = {b: {k: v for k, v in fb[b].items() if k != "listed_l412"} for b in bundles}
    out["memory_plan_gib"] = {"model_bf16": 9.8, "generation_and_window_logits": "<= 4", "regmean_one_layer": "<= 3",
                              "expected_peak": "<= 20", "cap": args.gpu_cap_gib, "launcher_size": 30}
    if any(ARMS[a]["merge"] in ("regmean_anchor", "regmean_anchor_lora", "regmean_anchor_lora_grid", "exp_rank1", "exp_lora", "ood_lora", "regmean_anchor_ood", "strat_lora") for a in arms):  # 1.1-rmanchor
        out["anchor"] = {"tokens": args.anchor_tokens, "grid": [0.0] + AN.parse_grid(args.anchor_grid),
                         "val_windows": args.val_windows, "kinds": {a: ARMS[a].get("anchor") for a in arms},
                         "memory_extra_gib": "G_text float64 d x d (0.8) + one more solve factor (0.8) + an anchor batch "
                                             "of --act-batch-tokens rows (<= 2): GSCALE v9regmean peaked at 13.1 (N20) / "
                                             "14.6 (N50) GiB, expected <= ~19 GiB; launcher size 30 (default)"}
        if "lora2rm_awc" in arms or "lora2rm_awc_grid" in arms or "lora2rm_awc_ood" in arms:   # 1.1-rmanchor §7 / A / E
            out["anchor"]["lora2rm_awc_memory"] = (
                "GPU: lora2rm's peak (18.0 GiB N20, 19.7 GiB N50 in 1.1_GSCALE_*_lora2rm) + the anchor's four-input capture "
                "buffers 65,536 x 17,408 bf16 (2.1 GiB) + one float64 solve on the GPU (2 x 0.84 GiB): <= ~24 GiB, cap "
                "--gpu-cap-gib 30. CPU: G0 float64 for 34 layers x 4 inputs (28.6 GiB down_in + 4.5 GiB the rest), G_text "
                "float32 (16.6 GiB), right-hand sides float32 (12.0 GiB), one dense Delta set float32 (12.0 GiB; two "
                "with --anchor-no-stop): ~74 GiB per run")
        if "lora2rm_awc_grid" in arms:                                 # 1.1-rmanchor A
            out["anchor"]["lora2rm_awc_grid_plan"] = (
                "lora2rm_awc's validation pass (l0 = 0 and every grid value; never stops), then each grid l0 re-solved and "
                "graded on test (one dense set at a time; G0, G_text and rhs kept on the CPU through the grading: the same "
                "~74-78 GiB CPU, GPU as lora2rm_awc ~21 GiB measured, cap 30). Time from the 1.1_RMAL runs: their whole arm "
                "(captures, Grams, 7 validation solves) 1680-2360 s + per grid l0 ~140-160 s stacked test + ~20-40 s general "
                "+ one re-solve: N20 ~1.0 h, N50 ~1.3 h per line")
        if "v9regmean_awc_ood" in arms:                                # 1.1-rmanchor F
            out["anchor"]["v9regmean_awc_ood_plan"] = (
                "v9regmean_awc's merges (l0 = 0 and the grid), validation pass, primary and npz saves, then per l0: set_stack, "
                "general_eval wiki test ppl, ood_eval.measure (install = set_stack), restore check; no test grading. GPU as "
                "the RMA awc runs (13.2-14.6 GiB measured) + ood_eval logits (~2.5 GiB): <= ~18 GiB, cap 30")
        if any(ARMS[a]["merge"] == "strat_lora" for a in arms):         # 1.1-rmanchor G
            out["anchor"]["strat_plan"] = {
                "points": ["plain (0, 0)", f"repro (uniform l0 {args.strat_repro:g} equivalent)"] +
                          [f"f{x:g} (lambda_cont {args.strat_cont:g}, lambda_fmt {x:g})" for x in AN.parse_grid(args.strat_grid)],
                "memory": "GPU as lora2rm_awc_ood (18.6-21.1 GiB measured) + one float64 G_F (<= 0.84 GiB) at a solve: <= ~23 "
                          "GiB, cap 30. CPU: G0 float64 (~31 GiB), G_C float32 (~15.5 GiB; = the uniform G_text's size), X_F bf16 "
                          "(|F| x 17,408 x 34 x 2 B ~ 1 GiB), rhs float32 (~12 GiB), one dense set float32 (~12 GiB), pinned "
                          "snapshot ~6 GiB: ~78-80 GiB per run (as the E runs)",
                "time": "captures and Grams as RMALOOD (N20 ~25 min, N50 ~35 min) + solo test + per grid point ~50 s solve + "
                        "stacked test (N20 ~150 s) + validation, MMLU, wiki ~40 s + off-wiki ~100 s; repro ~3.5 min, plain ~1.5 min"}
        if "lora2rm_awc_ood" in arms:                                  # 1.1-rmanchor E
            out["anchor"]["lora2rm_awc_ood_plan"] = (
                "lora2rm_awc_grid's captures, Grams and validation pass (l0 = 0 and every grid value), then for l0 = 0 and each "
                "grid value: re-solve, DENSE install, WikiText-103 test ppl (general_eval), the edited weights copied to pinned "
                "CPU memory (one bf16 copy of the seven modules, ~6.0 GiB host), DENSE cleared, ood_eval.measure with install = "
                "copy of that bf16 set into the module weights and uninstall = copy of DENSE's original clones, restore check. "
                "No solo / stacked test grading. GPU as lora2rm_awc_grid (~21 GiB) + ood_eval logits (~2.5 GiB): <= ~24 GiB, "
                "cap 30; CPU ~74-78 GiB + 6.0 GiB pinned")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if not problems else 1


def listing_problems(recs, arms, bundles, rules_of, fb):
    """v9nL412 on fact bundles: the session found by case key must be the one factmerge.json lists (l412)"""
    out = []
    if not fb or "v9nL412" not in arms:
        return out
    for b in bundles:
        for k in rules_of(b):
            got = (recs[b]["v9nL412"].get(k) or {}).get("entry")
            want = fb[b]["listed_l412"].get(k)
            if got is not None and got != want:
                out.append(f"{b}/v9nL412/{k}: found {got}, factmerge.json lists {want}")
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir")
    ap.add_argument("--config")                                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--arms", default="v9,v9lmkl,v9gate,v9regmean")
    ap.add_argument("--bundle", default="A", help="A or B (--plan: comma list)")
    ap.add_argument("--smoke-rules", default=SMOKE_RULES_DEFAULT, help="first-seed naming; mapped for --seed-set s2")
    ap.add_argument("--seed-set", default="s1", choices=sorted(SEED_SETS))
    ap.add_argument("--drop", action="append", default=[], help="task:episode:seed (seed set naming), repeatable / comma list")
    ap.add_argument("--no-general", action="store_true", help="skip MMLU / WikiText (install and restore checks stay)")
    ap.add_argument("--fact-bundle", default="", help="b1|b2|b3 of --fact-file (--plan: comma list); fact arms only")
    ap.add_argument("--fact-file", default=FACT_FILE_DEFAULT)
    ap.add_argument("--no-repro", action="store_true", help="fact bundles: skip the FMERGE Task-arithmetic reproduction")
    ap.add_argument("--bundle-file", default="", help="scale_bundles.py's bundle JSON (rules and their exact sessions per source arm)")
    ap.add_argument("--ta-lambdas", default=TA_LAMBDAS_DEFAULT)
    ap.add_argument("--ties-densities", default=TIES_DENSITIES_DEFAULT)
    ap.add_argument("--ties-lambdas", default=TIES_LAMBDAS_DEFAULT)
    ap.add_argument("--thr-grid", default=THR_GRID_DEFAULT, help="1.1-gscalefix v9gatec_thr: dead-zone t values (dev)")
    ap.add_argument("--topk-p-grid", default=TOPK_P_GRID_DEFAULT, help="1.1-gscalefix v9gatec_topk*: tau = logit(p) (dev)")
    ap.add_argument("--select-kept", type=float, default=SELECT_KEPT_DEFAULT,
                    help="1.1-gscalefix routed arms: dev general_kept_mean a grid point must reach to be chosen on retention")
    ap.add_argument("--ood", default="", help="module:function of 1.1-oodeval, called on each arm's stacked model (slot)")
    ap.add_argument("--gpu-cap-gib", type=float, default=30.0)
    # regmean_check's RegMean settings (the scale runs' values; used by the v9regmean arm only)
    ap.add_argument("--primary", default="ridge:0.01")
    ap.add_argument("--answers", default="expert", choices=("expert", "base"))
    ap.add_argument("--gram-weight", default="mean", choices=("mean", "sum"))
    ap.add_argument("--ctrl-weight", type=float, default=1.0)
    ap.add_argument("--per-rule", type=int, default=24)
    ap.add_argument("--answer-tokens", type=int, default=48)
    ap.add_argument("--control-tokens", type=int, default=None)
    ap.add_argument("--ctrl-per-rule", type=int, default=32)
    ap.add_argument("--pool-controls", type=int, default=64)
    ap.add_argument("--act-batch-tokens", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--max-cache-gib", type=float, default=6.0)
    ap.add_argument("--gram-mode", default="mixed", choices=("mixed", "float64"))
    ap.add_argument("--gram-check", action="store_true")
    # 1.1-rmanchor (the anchor arms only)
    ap.add_argument("--anchor-tokens", type=int, default=AN.ANCHOR_TOKENS_DEFAULT)
    ap.add_argument("--anchor-grid", default=AN.GRID_DEFAULT, help="l0 values > 0 (l0 = 0 is always run)")
    ap.add_argument("--val-windows", type=int, default=AN.VAL_WINDOWS_DEFAULT, help="WikiText-103 validation windows (primary)")
    ap.add_argument("--anchor-no-stop", action="store_true",
                    help="lora2rm_awc smoke only: measure validation at every grid l0 instead of stopping at the first within 1 %")
    # 1.1-rmanchor G (the strat_lora arms only)
    ap.add_argument("--strat-grid", default=AN.GRID_DEFAULT, help="lambda_fmt values > 0 at lambda_cont = --strat-cont")
    ap.add_argument("--strat-cont", type=float, default=1.0, help="lambda_cont of the grid points")
    ap.add_argument("--strat-repro", type=float, default=30.0,
                    help="the uniform l0 whose equivalent (l0 |C| / n, l0 |F| / n) is solved as the reproduction point")
    args = ap.parse_args([x for x in sys.argv[1:] if x != "--"])
    if args.selftest:
        return max(selftest(), AN.selftest())                          # 1.1-rmanchor: + the anchor solve's CPU checks
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ARMS for a in arms):
        sys.exit(f"refused: --arms {args.arms!r} (of {sorted(ARMS)})")
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    if any(ARMS[a]["merge"] in ("regmean_anchor", "regmean_anchor_lora", "regmean_anchor_lora_grid", "exp_rank1", "exp_lora", "ood_lora", "regmean_anchor_ood", "strat_lora") for a in arms):  # 1.1-rmanchor
        try:
            AN.parse_grid(args.anchor_grid)
        except ValueError as ex:
            sys.exit(f"refused: --anchor-grid: {ex}")
        if any(ARMS[a]["merge"] == "strat_lora" for a in arms):     # 1.1-rmanchor G
            try:
                AN.parse_grid(args.strat_grid)
            except ValueError as ex:
                sys.exit(f"refused: --strat-grid: {ex}")
            if not (args.strat_cont > 0 and args.strat_repro > 0):
                sys.exit("refused: --strat-cont and --strat-repro must be > 0")
        if args.no_general or args.fact_bundle or args.anchor_tokens < 2 * AN.MIN_TOKENS or args.val_windows < 1:
            sys.exit("refused: the anchor arms need the general eval (no --no-general), a rule bundle (no --fact-bundle), "
                     f"--anchor-tokens >= {2 * AN.MIN_TOKENS} and --val-windows >= 1")
    want_smoke = [] if args.fact_bundle else [map_key(k.strip(), args.seed_set) for k in args.smoke_rules.split(",") if k.strip()]
    drops = [k.strip() for d in args.drop for k in d.split(",") if k.strip()]
    for k in drops:
        try:
            parse_key(k)
        except Exception:                                              # noqa: BLE001
            sys.exit(f"refused: --drop {k!r} is not task:episode:seed")

    fact = bool(args.fact_bundle)
    fb = {}
    bfile = None
    if args.bundle_file:                                               # a named bundle with its exact sessions
        try:
            bfile = json.loads(Path(args.bundle_file).read_text())
        except Exception as ex:                                        # noqa: BLE001
            sys.exit(f"refused: --bundle-file {args.bundle_file}: {type(ex).__name__}: {ex}")
        if fact or any(a not in SRC_OF_ARM for a in arms):
            sys.exit(f"refused: --bundle-file takes the arms {sorted(SRC_OF_ARM)} and no --fact-bundle")
        BUNDLE_SRC.update({r["key"]: r["sources"] for r in bfile["rules"]})
        BUNDLES[bfile["name"]] = [r["key"] for r in bfile["rules"]]    # the named bundle, in order (seed set s1 keys as written)
        args.bundle = bfile["name"]
        if args.seed_set != "s1":
            sys.exit("refused: --bundle-file names exact sessions (seed set s1 only)")
    if fact:
        bs = [b.strip() for b in args.fact_bundle.split(",") if b.strip()]
        if not bs or any(b not in FACT_BUNDLES for b in bs):
            sys.exit(f"refused: --fact-bundle {args.fact_bundle!r} ({', '.join(FACT_BUNDLES)})")
        if args.seed_set != "s1" or any(not ARMS[a].get("fact") for a in arms):
            sys.exit(f"refused: --fact-bundle takes the fact arms only ({[a for a in ARMS if ARMS[a].get('fact')]}), seed set s1")
        try:
            fb = {b: fact_bundle(b, args.fact_file) for b in bs}
        except Exception as ex:                                        # noqa: BLE001
            sys.exit(f"refused: --fact-file {args.fact_file}: {type(ex).__name__}: {ex}")
    else:
        if any(ARMS[a].get("fact") for a in arms):
            sys.exit("refused: the fact arms need --fact-bundle")
        bs = [b.strip() for b in args.bundle.split(",") if b.strip()]
        if not bs or any(b not in BUNDLES for b in bs):
            sys.exit(f"refused: --bundle {args.bundle!r} (A, B; --plan: comma list)")
    explicit_smoke = args.smoke_rules != SMOKE_RULES_DEFAULT

    def full_keys(b):
        return list(fb[b]["order"]) if fact else bundle_keys(b, args.seed_set)

    def smoke_keys(b):
        if fact and not explicit_smoke:
            return full_keys(b)[:2]
        return [k.strip() for k in args.smoke_rules.split(",") if k.strip()] if fact else want_smoke

    def rules_of(b):
        rs = full_keys(b)
        rs = [k for k in rs if k in smoke_keys(b)] if smoke else rs
        return [k for k in rs if k not in drops]

    stray = [k for k in drops if not any(k in full_keys(b) for b in bs)]
    if stray:
        sys.exit(f"refused: --drop {stray} not in bundle(s) {bs} of seed set {args.seed_set}")
    if any(not rules_of(b) for b in bs):
        sys.exit("refused: nothing is left to stack")
    if args.plan:
        return plan_main(args, arms, bs, rules_of, drops, fb)
    if len(bs) != 1:
        sys.exit(f"refused: one bundle per run (got {bs})")
    args.bundle = bs[0]                                                # the bundle's name below (A, B or b1..b3)
    if not args.run_dir:
        sys.exit("refused: --run-dir is required")
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    import tasks as T                                                  # the session machinery (mscalebehav tree, = v9's)
    import run_1_1_auto as A
    import stack_check as S
    import write_tool as W
    import regmean_check as R
    out = S.project_path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "gstack.json").exists() and not resume:
        sys.exit(f"refused: {out}/gstack.json exists; use --resume or a new run folder")
    if smoke:
        args.per_rule, args.ctrl_per_rule, args.pool_controls = min(args.per_rule, 6), min(args.ctrl_per_rule, 6), min(args.pool_controls, 8)
        if len([k for k in full_keys(args.bundle) if k in smoke_keys(args.bundle)]) != len(smoke_keys(args.bundle)):
            sys.exit(f"refused: --smoke-rules {smoke_keys(args.bundle)} are not all in bundle {args.bundle}")
    rules = rules_of(args.bundle)
    recs_all, problems = load_all(arms, [args.bundle], rules_of, args.seed_set)
    problems += listing_problems(recs_all, arms, [args.bundle], rules_of, fb)
    if problems:
        sys.exit("refused: " + "; ".join(problems)[:3000])
    recs = recs_all[args.bundle]
    need_w = any(kind_of(a) == "rank1" for a in arms)
    need_l = any(kind_of(a) == "lora" for a in arms)
    data_recs = {}
    if any(x in arms for x in ("lora2rm", "lora2rm_awc", "lora2rm_awc_grid", "lora2rm_exp", "lora2rm_awc_ood",
                               "lora2rm_strat_tgt", "lora2rm_strat_in")):   # RegMean's questions: the v9 sessions of the same pairs
        try:
            data_recs = {k: load_rule(ARMS["lora2rm"]["data_arm"], k, args.seed_set) for k in rules}
        except Exception as ex:                                        # noqa: BLE001
            sys.exit(f"refused: lora2rm's data sessions: {type(ex).__name__}: {ex}")
    if need_l:
        import baseline_lora as BL                                     # the LoRA arms' session machinery (lora_3c2af4b's)
        import lora_merge_check as LM                                  # loramerge_79aafa3, unchanged
        import lora_regmean_check as LR                                # loraregmean_b4bcba6, unchanged

    ood_fn = None
    if args.ood:                                                       # resolved before the model is loaded
        try:
            import importlib
            mod_, fn_ = args.ood.split(":")
            ood_fn = getattr(importlib.import_module(mod_), fn_)
        except Exception as ex:                                        # noqa: BLE001
            sys.exit(f"refused: --ood {args.ood!r}: {type(ex).__name__}: {ex}")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget, oc = dict(tcfg["budget"]), tcfg["opt"]
    control_tokens = args.control_tokens or int(oc["neg_answer_tokens"])
    planned = 1 + len(rules) * (1 + 2 * len(arms)) + 2 * len(arms) + 35 * sum(1 for a in arms if ARMS[a]["merge"] == "regmean")
    prog.update(stage="load", n=planned, k=0, errors=0, last_progress_at=C.now_kst())
    models = S.EvalModels(prog, W)
    ev = models.ev
    GR.make_route_aware(ev, ev.down, "ev")                             # v9gate_install first; unrouted stacks unchanged
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    n_params = int(sum(p.numel() for p in ev.nt.model.parameters()))
    d_in, d_out = int(ev.down[0].weight.shape[1]), int(ev.down[0].weight.shape[0])
    memory = {"after_load": R.mem_now()}
    log(f"bundle {args.bundle} ({len(rules)} rules{', smoke' if smoke else ''}); arms {arms}; target on {device} "
        f"({n_params} parameters); max_memory_allocated {memory['after_load']} GiB")
    k_done, errors, warnings = 0, 0, []
    test_path, ans_path, gans_path = out / "test_rows.jsonl", out / "test_answers.jsonl", out / "answers.jsonl"
    for p in (test_path, ans_path, gans_path):
        p.unlink(missing_ok=True)
    rows, arm_rec, base_check, flops_extra, timing = [], {}, {}, {"gram": 0, "solve": 0, "rhs": 0, "gate_hooks_upper": 0, "lora_hooks_upper": 0, "ties_build": 0}, {}

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    def write_out(partial):
        mem = R.mem_now()
        w = list(warnings)
        if mem is not None and mem > MEMORY_TARGET_GIB:
            w.append(f"max_memory_allocated {mem} GiB > {MEMORY_TARGET_GIB}")
        st = prog.state
        tin, tout = int(st.get("target_tokens_in") or 0), int(st.get("target_tokens_out") or 0)
        fl = {"target_params": n_params, "target_tokens_in": tin, "target_tokens_out": tout,
              "target_forward": 2 * n_params * (tin + tout), "regmean_gram": int(flops_extra["gram"]),
              "regmean_solve": int(flops_extra["solve"]), "regmean_rhs": int(flops_extra["rhs"]),
              "gate_hooks_upper_bound": int(flops_extra["gate_hooks_upper"]),
              "lora_hooks_upper_bound": int(flops_extra["lora_hooks_upper"])}
        fl["ties_build"] = int(flops_extra["ties_build"])
        fl["build"] = fl["regmean_gram"] + fl["regmean_solve"] + fl["regmean_rhs"] + fl["ties_build"]   # summing arms: 0
        fl["total"] = fl["target_forward"] + fl["build"] + fl["gate_hooks_upper_bound"] + fl["lora_hooks_upper_bound"]
        fl["formula"] = ("target_forward = 2 x parameters (every parameter of the loaded model, the vision tower included: an "
                         "upper bound) x (target tokens in + out; the progress counter: grading, general "
                         "eval, RegMean answers and captures); regmean_gram = per layer 2 rows d_in^2; regmean_solve = per "
                         "layer d_in^3/3 + 2 d_in^2 m (m = merged entries); gate_hooks_upper_bound = tokens counted while "
                         f"the arm ran x gated entries x ({GATE_FLOPS_PER_TOKEN}, d_in {d_in}, d_out {d_out}); LoRA RegMean (lora2rm): "
                         "gram = per layer and input 2 rows d^2, rhs = per layer, module and rule 4 rows_rule d_in r + "
                         "2 d_in r d_out, solve = per input d^3/3 + per module 2 d_in^2 d_out; lora_hooks_upper_bound = "
                         "tokens counted while the arm ran x adapters x sum over modules 2 r (d_in + d_out); build = the "
                         "merge's own FLOPs (0 for the summing arms)")
        rec = {"tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "partial": partial, "device": device,
               "script_sha256": C.sha256_file(Path(__file__).resolve()),
               "args": {k: getattr(args, k) for k in vars(args)} | {"smoke": smoke, "resume": resume,
                                                                    "control_tokens_used": control_tokens},
               "design": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, 12-04 06:xx 설계 메모 (orchestrator 12-04 06:1x)",
               "bundle": {"name": args.bundle, "seed_set": args.seed_set, "seed_set_note": SEED_SETS[args.seed_set]["note"],
                          "rules": rules, "dropped": drops, "full_bundle": full_keys(args.bundle),
                          "fact": ({k: v for k, v in fb[args.bundle].items() if k != "listed_l412"} if fact else None),
                          "no_general": bool(args.no_general), "left_out": LEFT_OUT, "soft_interactions": SOFT},
               "arms": {a: ARMS[a] for a in arms},
               "sessions": {a: [rec_row(recs[a][k]) | {"test_reproduction": recs[a][k].get("test_reproduction")}
                                for k in rules] for a in arms},
               "base_check": base_check, "by_arm": arm_rec, "rows": rows, "errors": errors, "warnings": w, "flops": fl,
               "max_memory_allocated_gib": mem, "memory_by_phase_gib": memory, "timing_s": timing,
               "gpu_hours": round((time.time() - t_start) / 3600, 4)}
        C.write_json(out / "gstack.json", rec)
        if not partial:
            C.write_json(out / "result.json", rec)

    # ---- one Session per rule and machinery (rank-1: write_tool.Session; LoRA: lora_merge_check.MergeSession), shared
    sess_w, sess_l = {}, {}
    t0 = time.time()
    for k in rules:
        s0 = recs[arms[0]][k]
        ref = {"source": A.source_of(s0["task"]), "family": s0["task"], "split": s0["split"], "episode_seed": int(s0["episode"])}
        for kind_, store_ in (("rank1", sess_w), ("lora", sess_l)):
            if (kind_ == "rank1" and not need_w) or (kind_ == "lora" and not need_l):
                continue
            task = T.make_task(ref, tcfg["items"])
            if task.task_id != s0["episode_id"]:
                sys.exit(f"refused: rebuilt task_id {task.task_id} != recorded {s0['episode_id']}")
            cls = LM.MergeSession if kind_ == "lora" else W.Session
            store_[k] = cls(models, tcfg, task, int(s0["seed"]), budget, log=lambda m, k=k: log(f"[{k}] {m}"))
        for a in arms:
            recs[a][k]["sess"] = sess_l[k] if kind_of(a) == "lora" else sess_w[k]
        tick(f"session {k}")
    dev = ev.nt.device
    if need_l:
        LM.DENSE.bind(ev)
        for a in arms:
            if kind_of(a) == "lora":
                for k in rules:
                    recs[a][k]["weights"] = {kk: (x.to(dev), y.to(dev)) for kk, (x, y) in recs[a][k]["weights"].items()}
    timing["sessions"] = round(time.time() - t0, 1)
    if args.gpu_cap_gib and torch.cuda.is_available():
        frac = min(0.5, args.gpu_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(frac, 0)          # after the sessions (Session sets its own guard)
        log(f"[gpu cap] --gpu-cap-gib {args.gpu_cap_gib}: per-process fraction {frac:.3f}")
    memory["after_sessions"] = R.mem_now()

    # ---- general ability of the unedited model (general_eval's base) and its check against the recorded values
    ctx = base = probe0 = None
    if args.no_general:
        base_check.update(skipped="--no-general")
        log("general ability: skipped (--no-general)")
    else:
        t0 = time.time()
        settings = dict(GE.DEFAULTS)
        ctx = GE.Ctx(ev, prog, settings)
        base = GE.get_base(ctx, out, False)
        base_check.update(ppl=base["ppl"]["ppl"], mmlu_correct=base["mmlu"]["n_correct"], mmlu_n=base["mmlu"]["n"],
                          expected=EXPECT_BASE, ppl_abs_diff=abs(base["ppl"]["ppl"] - EXPECT_BASE["ppl"]),
                          match=(abs(base["ppl"]["ppl"] - EXPECT_BASE["ppl"]) <= 1e-9 and
                                 base["mmlu"]["n_correct"] == EXPECT_BASE["mmlu_correct"] and base["mmlu"]["n"] == EXPECT_BASE["mmlu_n"]))
        if not base_check["match"]:
            warnings.append(f"unedited general values differ from the recorded ones: {json.dumps(base_check)}")
        probe0 = ctx.probe()
        timing["base_general"] = round(time.time() - t0, 1)
        log(f"base: perplexity {base['ppl']['ppl']!r}, MMLU {base['mmlu']['n_correct']}/{base['mmlu']['n']} "
            f"(as recorded: {base_check['match']})")
    tick("base general")
    write_out(True)

    def lora_regmean_stack(a, R_, arec):
        """lora_regmean_scale's merge (the same calls): questions from the v9 sessions, answers by each LoRA expert,
        four inputs per layer, float64 Gram, ridge 0.01; Delta* kept in CPU memory; returns the dense stack entry"""
        t1 = time.time()
        inc = sorted([R_[k] for k in rules], key=lambda x: (str(x["task"]), int(x["episode"]), data_recs[x["rule"]]["session_id"]))
        proxies = [{"session_id": data_recs[x["rule"]]["session_id"], "result": data_recs[x["rule"]]["result"], "sess": x["sess"]}
                   for x in inc]
        key, pool_q, pool_rec = R.select_data(proxies, args, oc)
        seqs, seq_rec, n_rows = LR.build_sequences(ev, inc, proxies, pool_q, key, args, control_tokens,
                                                   tcfg["eval"]["dev_batch"], gans_path)
        widths = {"attn_in": int(ev.layers[0].self_attn.q_proj.weight.shape[1]),
                  "o_in": int(ev.layers[0].self_attn.o_proj.weight.shape[1]),
                  "mlp_in": int(ev.layers[0].mlp.gate_proj.weight.shape[1]),
                  "down_in": int(ev.layers[0].mlp.down_proj.weight.shape[1])}
        cache_gib = n_rows * sum(widths.values()) * 2 / 2**30
        if cache_gib > LORA_CACHE_GIB:
            raise RuntimeError(f"one layer's cached inputs need {cache_gib:.2f} GiB > {LORA_CACHE_GIB}")
        mods = {(name, l): mod for name, l, mod in BL.lora_modules(ev.layers)}
        pad = ev.nt.tokenizer.pad_token_id
        pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
        batches = R.act_batches(seqs, args.act_batch_tokens)
        by_rule = {x["rule"] for x in inc}

        def rows_of(xs):
            return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
                torch.zeros(0, dtype=torch.long, device=dev)
        groups = []
        for k in rules:                                                # the bundle's order
            r_ = rows_of([x for x in seqs if x["group"] == k])
            groups.append({"name": k, "rule": k, "rows": r_, "w": 1.0 / max(1, r_.numel())})
        cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (by_rule | {"pool"})])
        groups.append({"name": "controls", "rule": None, "rows": cr, "w": 1.0 / max(1, cr.numel())})
        adapters = {x["rule"]: {"weights": x["weights"], "scale": x["scale"]} for x in inc}
        inc[0]["sess"]._ev_weights([])
        if BL._HOOKS["ev"] or LM.DENSE.on is not None or getattr(ev, "_gate_layers", set()):
            raise RuntimeError("the evaluation target is not at its original weights before the capture")
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
        D, jit, Hs = {}, 0, None
        try:
            torch.backends.cuda.matmul.allow_tf32 = False              # 528cbc1's float64 mode, restored after
            torch.set_float32_matmul_precision("highest")
            Hs = {name: torch.empty(n_rows, widths[name], dtype=torch.bfloat16, device=dev) for name, _, _ in LR.INPUTS}
            for l in range(len(ev.layers)):
                ntok, same = LR.capture4(ev, {nm: mods[(nm, l)] for nm in BL.TARGETS}, seqs, batches, Hs, pad)
                models._count(int(round(ntok * (l + 1) / len(ev.layers))), 0)
                for name, _, ms in LR.INPUTS:
                    Dl, rec = LR.solve_input(Hs[name], groups, ms, l, adapters, args.chunk)
                    for kk, v in Dl.items():
                        D[kk] = v.to("cpu")
                    jit += int(rec["jitter"] > 0)
                    del Dl
                torch.cuda.empty_cache()
                tick(f"{a} layer {l}")
        finally:
            del Hs
            torch.backends.cuda.matmul.allow_tf32 = tf32[0]
            torch.set_float32_matmul_precision(tf32[1])
            torch.cuda.empty_cache()
        if len(D) != len(mods):
            raise RuntimeError(f"{len(D)} merged modules != {len(mods)} LoRA modules")
        rows_all = sum(int(g["rows"].numel()) for g in groups)
        rows_rule = sum(int(g["rows"].numel()) for g in groups if g["rule"] is not None)
        rk = int(next(iter(inc[0]["weights"].values()))[0].shape[0])
        n_l = len(ev.layers)
        o_dim = {nm: int(mods[(nm, 0)].weight.shape[0]) for nm in BL.TARGETS}
        i_dim = {nm: int(mods[(nm, 0)].weight.shape[1]) for nm in BL.TARGETS}
        flops_extra["gram"] += n_l * sum(2 * rows_all * widths[name] ** 2 for name, _, _ in LR.INPUTS)
        flops_extra["rhs"] += n_l * sum(4 * rows_rule * i_dim[m] * rk + len(inc) * 2 * i_dim[m] * rk * o_dim[m] for m in BL.TARGETS)
        flops_extra["solve"] += n_l * (sum(widths[name] ** 3 // 3 for name, _, _ in LR.INPUTS) +
                                       sum(2 * i_dim[m] ** 2 * o_dim[m] for m in BL.TARGETS))
        arec["regmean"] = {"ridge": LR.RIDGE, "gram": "float64", "questions_from": "the v9 sessions of the same pairs "
                           "(regmean_check.select_data, the v9regmean arm's draws); answers by each rule's LoRA expert",
                           "data_sessions": {k: data_recs[k]["entry"] for k in rules},
                           "rows_by_group": {g["name"]: int(g["rows"].numel()) for g in groups}, "rows_total": n_rows,
                           "pool_controls": pool_rec, "sequences": seq_rec, "cache_gib_per_layer": round(cache_gib, 3),
                           "modules_solved": len(D), "inputs_with_jitter": jit, "seconds": round(time.time() - t1, 1)}
        return [{"edit_id": f"{a}:{args.bundle}:N{len(rules)}", "k": None, "dense": D, "scale": 1.0}]

    def lora_anchor_stack(a, R_, arec, grid_all=False):
        """1.1-rmanchor §7 (lora2rm_awc): lora_regmean_stack's data, answers, groups and captures, plus the awc anchor; G0,
        the right-hand sides and G_text built ONCE per layer and input (CPU memory); then l0 ascending over the grid: solve
        (one dense Delta set in memory at a time), install (DENSE, as lora2rm), WikiText-103 validation windows, and stop at
        the first l0 with |validation ppl change| <= 1 % (the primary; none -> the largest). l0 = 0 is solved too for its
        validation value only (one extra install; its test values come from 1.1_GSCALE_<bundle>_lora2rm). Returns the
        primary's dense stack entry; the caller grades it as lora2rm is graded.
        grid_all (1.1-rmanchor A, arm lora2rm_awc_grid): the same captures, Grams and validation pass, but EVERY grid value is
        measured (no stop, no dense set kept; the primary is still recorded by the same rule); G0, G_text and the right-hand
        sides stay in CPU memory and a dict with "resolve" (l0 -> that l0's dense set, the same solve) is returned instead."""
        t1 = time.time()
        tok_m = tokens_now()
        grid = AN.parse_grid(args.anchor_grid)
        L_ = AN.SEQ_LEN
        count = (lambda n: prog.tokens(n, 0))
        tok = ev.nt.tokenizer
        inc = sorted([R_[k] for k in rules], key=lambda x: (str(x["task"]), int(x["episode"]), data_recs[x["rule"]]["session_id"]))
        proxies = [{"session_id": data_recs[x["rule"]]["session_id"], "result": data_recs[x["rule"]]["result"], "sess": x["sess"]}
                   for x in inc]
        key, pool_q, pool_rec = R.select_data(proxies, args, oc)
        seqs, seq_rec, n_rows = LR.build_sequences(ev, inc, proxies, pool_q, key, args, control_tokens,
                                                   tcfg["eval"]["dev_batch"], gans_path)
        aseqs, a_rec, atitles = AN.build_anchor(tok, ARMS[a]["anchor"], args.anchor_tokens)
        vids, vprov = AN.val_windows(tok, args.val_windows, L_)
        ttl = AN.test_titles(tok, GE.DEFAULTS["ppl_windows"] * GE.DEFAULTS["ppl_window_len"])
        tchk = AN.titles_check(atitles, vprov["titles"], ttl)
        arec["anchor"], arec["validation_windows"], arec["titles_check"] = a_rec, vprov, tchk
        if not tchk["disjoint"]:
            raise RuntimeError(f"anchor / validation / test articles overlap: {json.dumps(tchk)[:600]}")
        off = 0
        for x in aseqs:
            x["off"] = off
            off += x["n"]
        arows = off
        widths = {"attn_in": int(ev.layers[0].self_attn.q_proj.weight.shape[1]),
                  "o_in": int(ev.layers[0].self_attn.o_proj.weight.shape[1]),
                  "mlp_in": int(ev.layers[0].mlp.gate_proj.weight.shape[1]),
                  "down_in": int(ev.layers[0].mlp.down_proj.weight.shape[1])}
        cache_gib = n_rows * sum(widths.values()) * 2 / 2**30
        if cache_gib > LORA_CACHE_GIB:
            raise RuntimeError(f"one layer's cached inputs need {cache_gib:.2f} GiB > {LORA_CACHE_GIB}")
        mods = {(name, l): mod for name, l, mod in BL.lora_modules(ev.layers)}
        pad = ev.nt.tokenizer.pad_token_id
        pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
        batches = R.act_batches(seqs, args.act_batch_tokens)
        abatches = R.act_batches(aseqs, args.act_batch_tokens)
        by_rule = {x["rule"] for x in inc}

        def rows_of(xs):
            return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
                torch.zeros(0, dtype=torch.long, device=dev)
        groups = []
        for k in rules:
            r_ = rows_of([x for x in seqs if x["group"] == k])
            groups.append({"name": k, "rule": k, "rows": r_, "w": 1.0 / max(1, r_.numel())})
        cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (by_rule | {"pool"})])
        groups.append({"name": "controls", "rule": None, "rows": cr, "w": 1.0 / max(1, cr.numel())})
        adapters = {x["rule"]: {"weights": x["weights"], "scale": x["scale"]} for x in inc}
        inc[0]["sess"]._ev_weights([])
        if BL._HOOKS["ev"] or LM.DENSE.on is not None or getattr(ev, "_gate_layers", set()):
            raise RuntimeError("the evaluation target is not at its original weights before the capture")
        vbase = AN.val_ppl(ev.nt, vids, args.val_windows, L_, count)
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
        G0s, Gts, RHS, Hs, HA = {}, {}, {}, None, None
        atok = 0
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            Hs = {name: torch.empty(n_rows, widths[name], dtype=torch.bfloat16, device=dev) for name, _, _ in LR.INPUTS}
            HA = {name: torch.empty(arows, widths[name], dtype=torch.bfloat16, device=dev) for name, _, _ in LR.INPUTS}
            for l in range(len(ev.layers)):
                ml = {nm: mods[(nm, l)] for nm in BL.TARGETS}
                ntok, _ = LR.capture4(ev, ml, seqs, batches, Hs, pad)
                models._count(int(round(ntok * (l + 1) / len(ev.layers))), 0)
                ntok_a, _ = LR.capture4(ev, ml, aseqs, abatches, HA, pad)
                c_ = int(round(ntok_a * (l + 1) / len(ev.layers)))
                models._count(c_, 0)
                atok += c_
                for name, _, ms in LR.INPUTS:
                    G0, rhs = ANL.gram_and_rhs(Hs[name], groups, ms, l, adapters, args.chunk)
                    G0s[(name, l)] = G0.to("cpu")
                    RHS[(name, l)] = {m: v.to("cpu") for m, v in rhs.items()}
                    del G0, rhs
                    Gt = ANL.anchor_gram(HA[name], arows, args.chunk)
                    Gts[(name, l)] = Gt.float().to("cpu")
                    del Gt
                torch.cuda.empty_cache()
                tick(f"{a} layer {l}")
            for name in list(Hs):
                del Hs[name], HA[name]
            torch.cuda.empty_cache()
            merge_tokens = tokens_now() - tok_m
            # l0 ascending: solve, install, validation; stop at the first within tolerance
            tv = tokens_now()
            sel_rows, prim, keep, last, jit, solves = [], None, None, None, 0, 0
            chk1 = {}                                                  # 1.1-rmanchor A: checksum of each l0's dense set
            for l0 in [0.0] + grid:
                D = {}
                for (name, l), G0 in G0s.items():
                    ms = next(x[2] for x in LR.INPUTS if x[0] == name)
                    Dl, rec_ = ANL.solve(G0, Gts[(name, l)], RHS[(name, l)], ms, l, l0, R.cholesky, dev)
                    D.update(Dl)
                    jit += int(rec_["jitter"] > 0)
                    solves += 1
                    del Dl
                if len(D) != len(mods):
                    raise RuntimeError(f"{len(D)} merged modules != {len(mods)} LoRA modules")
                ent = [{"edit_id": f"{a}:l{l0:g}:{args.bundle}:N{len(rules)}", "k": None, "dense": D, "scale": 1.0}]
                inc[0]["sess"]._ev_weights(ent)
                try:
                    vp = AN.val_ppl(ev.nt, vids, args.val_windows, L_, count)
                finally:
                    inc[0]["sess"]._ev_weights([])
                del ent
                pct = 100.0 * (vp["ppl"] / vbase["ppl"] - 1.0)
                within = l0 > 0 and abs(pct) <= AN.VAL_TOL_PCT
                sel_rows.append({"lambda0": l0, "val_ppl": vp["ppl"], "val_ppl_pct": pct, "within": within,
                                 "window_nll": vp["window_nll"]})
                log(f"{a}: l0 {l0:g} validation ppl change {pct:+.3f} %")
                tick(f"{a} validation l0 {l0:g}")
                if grid_all:                                           # 1.1-rmanchor A: measure every l0, keep nothing
                    chk1[l0] = ANL.delta_checksum(D)
                    if within and prim is None:
                        prim = l0
                    D = None
                    continue
                if within and prim is None:
                    prim, keep = l0, D
                elif l0 == max(grid):
                    last = D
                D = None                                               # only the kept set (and with --anchor-no-stop the last) stay
                if prim is not None and not args.anchor_no_stop:
                    break
            if prim is None:
                prim, keep = max(grid), last
            last = None
            D = keep
            del Hs, HA
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32[0]
            torch.set_float32_matmul_precision(tf32[1])
            torch.cuda.empty_cache()
        sel_tok = tokens_now() - tv
        if not grid_all:                                               # 1.1-rmanchor A keeps them for the re-solves
            G0s = Gts = RHS = None
        if D is None and not grid_all:
            raise RuntimeError("internal: the primary's dense set is missing")
        rows_all = sum(int(g["rows"].numel()) for g in groups)
        rows_rule = sum(int(g["rows"].numel()) for g in groups if g["rule"] is not None)
        rk = int(next(iter(inc[0]["weights"].values()))[0].shape[0])
        n_l = len(ev.layers)
        o_dim = {nm: int(mods[(nm, 0)].weight.shape[0]) for nm in BL.TARGETS}
        i_dim = {nm: int(mods[(nm, 0)].weight.shape[1]) for nm in BL.TARGETS}
        g_rules = n_l * sum(2 * rows_all * widths[name] ** 2 for name, _, _ in LR.INPUTS)
        g_text = n_l * sum(2 * arows * widths[name] ** 2 for name, _, _ in LR.INPUTS)
        rhs_f = n_l * sum(4 * rows_rule * i_dim[m] * rk + len(inc) * 2 * i_dim[m] * rk * o_dim[m] for m in BL.TARGETS)
        solve_one = n_l * (sum(widths[name] ** 3 // 3 for name, _, _ in LR.INPUTS) + sum(2 * i_dim[m] ** 2 * o_dim[m] for m in BL.TARGETS))
        n_tried = len(sel_rows)
        flops_extra["gram"] += g_rules + g_text
        flops_extra["rhs"] += rhs_f
        flops_extra["solve"] += solve_one * n_tried
        lm = LM_PARAMS_TOTAL
        arec["merge_flops"] = {
            "lm_params": lm, "merge_tokens": merge_tokens, "anchor_tokens_forwarded": atok, "anchor_tokens": arows,
            "forward_lm": 2 * lm * merge_tokens, "gram_rules_controls": g_rules, "gram_anchor": g_text, "rhs": rhs_f,
            "solve_one_lambda": solve_one, "lambdas_solved": n_tried,
            "one_lambda": 2 * lm * merge_tokens + g_rules + g_text + rhs_f + solve_one,
            "one_lambda_one_anchor_forward": 2 * lm * (merge_tokens - atok + arows) + g_rules + g_text + rhs_f + solve_one,
            "l0_zero_lora2rm_basis": 2 * lm * (merge_tokens - atok) + g_rules + rhs_f + solve_one,
            "as_run": 2 * lm * merge_tokens + g_rules + g_text + rhs_f + solve_one * n_tried,
            "formula": "forward_lm = 2 x LM_PARAMS_TOTAL (the active target's lm_params_total) x merge tokens (LoRA expert / control answers, the four-input captures "
                       "of rules + controls and of the anchor, each up to the layer it stops at); Gram = per layer and input "
                       "2 rows d^2; rhs as lora2rm; solve = per input d^3/3 + per module 2 d_in^2 d_out, once per l0 tried; "
                       "one_lambda_one_anchor_forward = the anchor forwarded once (an implementation capturing every layer in "
                       "one pass); the anchor Gram does not depend on the bundle"}
        arec["selection"] = {"lambda0_primary": prim, "found_within_tolerance": any(x["within"] for x in sel_rows if x["lambda0"] > 0),
                             "tolerance_pct": AN.VAL_TOL_PCT, "val_base_ppl": vbase["ppl"], "val_base": vbase,
                             "table": sel_rows, "protocol": ("sequential: l0 = 0 (validation only) then the grid ascending, "
                                                             "stopped at the first |change| <= 1 %" +
                                                             (" (--anchor-no-stop: every grid value measured)" if args.anchor_no_stop else "")),
                             "test_graded": "the primary only; l0 = 0 test values: 1.1_GSCALE_<bundle>_lora2rm",
                             "val_tokens": sel_tok, "val_flops_lm": 2 * lm * sel_tok}
        arec["regmean"] = {"ridge": ANL.RIDGE, "ridge_reference": "0.01 tr(G0)/d at every l0", "gram": "float64 (G0), G_text float32 kept",
                           "questions_from": "the v9 sessions of the same pairs (regmean_check.select_data), answers by each "
                                             "rule's LoRA expert (lora2rm's)",
                           "data_sessions": {k: data_recs[k]["entry"] for k in rules},
                           "rows_by_group": {g["name"]: int(g["rows"].numel()) for g in groups}, "rows_total": n_rows,
                           "anchor_rows": arows, "pool_controls": pool_rec, "sequences": seq_rec,
                           "cache_gib_per_layer": round(cache_gib, 3), "modules_solved": len(D) if D is not None else len(mods),
                           "inputs_with_jitter": jit,
                           "solves": solves, "seconds": round(time.time() - t1, 1)}
        log(f"{a}: primary l0 {prim:g} after {n_tried} validation measurements ({sel_tok} target tokens); merge "
            f"{arec['regmean']['seconds']} s")
        write_out(True)
        if grid_all:                                                   # 1.1-rmanchor A: the re-solve for grading

            def resolve(l0):
                """l0's dense set by the validation pass's solve (same G0, G_text, rhs, ridge, order; TF32 off as there)"""
                tf = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
                Dr = {}
                try:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.set_float32_matmul_precision("highest")
                    for (name, l), G0 in G0s.items():
                        ms = next(x[2] for x in LR.INPUTS if x[0] == name)
                        Dl, _ = ANL.solve(G0, Gts[(name, l)], RHS[(name, l)], ms, l, l0, R.cholesky, dev)
                        Dr.update(Dl)
                        del Dl
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = tf[0]
                    torch.set_float32_matmul_precision(tf[1])
                    torch.cuda.empty_cache()
                if len(Dr) != len(mods):
                    raise RuntimeError(f"{len(Dr)} merged modules != {len(mods)} LoRA modules")
                return Dr
            return {"resolve": resolve, "primary": prim, "checksum": chk1, "solve_one": solve_one}
        return [{"edit_id": f"{a}:l{prim:g}:{args.bundle}:N{len(rules)}", "k": None, "dense": D, "scale": 1.0}]

    ta_l = R.float_list(args.ta_lambdas, "--ta-lambdas", 0.0, 1.0)
    thr_l = R.float_list(args.thr_grid, "--thr-grid", 0.0, 0.99)
    topk_p = R.float_list(args.topk_p_grid, "--topk-p-grid", 0.0, 0.99)
    ties_k = R.float_list(args.ties_densities, "--ties-densities", 0.0, 1.0)
    ties_l = R.float_list(args.ties_lambdas, "--ties-lambdas", 0.0, 4.0)
    if any(ARMS[a]["merge"] == "ties" for a in arms) and (R.TIES_PAPER[0] not in ties_k or R.TIES_PAPER[1] not in ties_l):
        sys.exit(f"refused: the TIES grid must hold the paper's default k {R.TIES_PAPER[0]}, lambda {R.TIES_PAPER[1]}")

    def tokens_now():
        return int(prog.state.get("target_tokens_in") or 0) + int(prog.state.get("target_tokens_out") or 0)

    def select_on_dev(a, R_, arec):
        """TA / TIES with the setting chosen on DEV items only (lora_merge_check's way): solo dev per rule, every grid point
        on every rule's dev items, regmean_check.pick_setting; returns the chosen stack"""
        t1, tok_a = time.time(), tokens_now()
        lora_arm = kind_of(a) == "lora"
        for k in rules:
            s = R_[k]
            o, r = s["sess"].dev_eval(LM.solo_entry(s) if lora_arm else entries(s))
            s["solo"], s["solo_out"] = S.metrics(r), o
        cands = []
        if ARMS[a]["merge"] == "ta":
            if lora_arm:
                cat_w, cat_s = LM.concat_adapter([R_[k] for k in rules], dev)
            for lam in ta_l:
                nm = f"{a}_ta{lam:g}"
                if lora_arm:
                    st = [{"edit_id": f"{nm}:{args.bundle}", "k": None, "lora": {"weights": cat_w, "scale": cat_s * lam}}]
                else:
                    st = [dict(e, edit_id=f"{nm}:{e['edit_id']}", scale=e["scale"] * lam) for e in stacked_entries(R_, rules)]
                cands.append((nm, st, lam))
        elif ARMS[a]["merge"] == "thr":                                # 1.1-gscalefix: dead zone, training-free
            for t_ in thr_l:
                nm = f"{a}_t{t_:g}"
                cands.append((nm, GR.routed_entries(stacked_entries(R_, rules), {"mode": "thr", "t": t_}, nm), t_))
        elif ARMS[a]["merge"] == "topk":                               # 1.1-gscalefix: null-slot top-k, training-free
            for p_ in topk_p:
                nm = f"{a}_p{p_:g}"
                cands.append((nm, GR.routed_entries(stacked_entries(R_, rules), {"mode": "topk", "tau": GR.logit(p_),
                                                                                  "k": int(ARMS[a]["topk"])}, nm), p_))
        else:                                                          # TIES (LoRA): lora_merge_check.ties_build's calls
            if not lora_arm:
                raise RuntimeError("TIES is defined here for the LoRA arms only")
            rk = int(next(iter(R_[rules[0]]["weights"].values()))[0].shape[0])
            for kd in ties_k:
                D = {}
                for key in R_[rules[0]]["weights"]:
                    parts = [[(R_[k]["scale"], R_[k]["weights"][key][1][:, j], R_[k]["weights"][key][0][j, :])
                              for j in range(R_[k]["weights"][key][0].shape[0])] for k in rules]
                    m, _ = R.ties_layer(parts, kd, dev)
                    D[key] = m.to("cpu")
                    flops_extra["ties_build"] += len(rules) * 2 * rk * int(m.shape[0]) * int(m.shape[1])
                    del m
                torch.cuda.empty_cache()
                for lam in ties_l:
                    nm = f"{a}_ties_k{kd:g}_l{lam:g}"
                    cands.append((nm, [{"edit_id": f"{nm}:{args.bundle}", "k": None, "dense": D, "scale": lam}],
                                  abs(kd - R.TIES_PAPER[0]) + abs(lam - R.TIES_PAPER[1])))
        rows_dev = []
        for nm, st, _ in cands:
            for pos, k in enumerate(rules):
                s = R_[k]
                o, r = s["sess"].dev_eval(st)
                rows_dev.append({"variant": nm, **S.make_row(0, len(rules), pos, s, S.metrics(r), s["solo"], s["solo_out"], o,
                                                             0.0, s["dev_reward_final"])})
            tick(f"{a} dev {nm}")
        dvs = {nm: S.summarize_rows([x for x in rows_dev if x["variant"] == nm]) for nm, _, _ in cands}
        chosen, table = R.pick_setting([(nm, tb) for nm, _, tb in cands], dvs)
        crit = ("regmean_check.pick_setting: highest dev retention_dev_mean; ties -> higher dev "
                "general_kept_mean -> (TA) smaller lambda, (TIES) nearest k 0.2, lambda 1; dev items only")
        extra = {}
        if ARMS[a]["merge"] in ("thr", "topk"):                       # 1.1-gscalefix: kept-first rule (pre-registered)
            extra["pick_setting_choice"] = chosen
            chosen, table = pick_kept_first([(nm, tb) for nm, _, tb in cands], dvs, args.select_kept)
            crit = (f"1.1-gscalefix kept-first: among grid points with dev general_kept_mean >= {args.select_kept} the highest "
                    "dev retention_dev_mean (ties -> smaller t / p); none reaching it -> the highest dev general_kept_mean "
                    "(ties -> retention -> smaller t / p); dev items only; pick_setting's choice in pick_setting_choice")
            extra["route_of_chosen"] = next((x.get("route") for nm, st, _ in cands if nm == chosen
                                             for e in st for x in e["edits"] if "route" in x), None)
        if chosen is None:
            raise RuntimeError(f"{a}: no grid point has a usable dev value ({table})")
        tok = tokens_now() - tok_a
        if ARMS[a]["merge"] in ("thr", "topk"):
            extra["dev_flops_lm"] = 2 * LM_PARAMS_TOTAL * tok             # the plan's basis: 2 x LM_PARAMS_TOTAL (the active target's lm_params_total) x dev tokens
            arec["merge_flops"] = {"build": 0, "note": "training-free routing: the stored edits are used as they are; the "
                                   "only extra cost is the dev selection (selection.dev_tokens) and the hooks' gate "
                                   "arithmetic (flops.gate_hooks_upper_bound)"}
        arec["selection"] = {"chosen": chosen, "table": table, "grid": [nm for nm, _, _ in cands], **extra,
                             "criterion": crit,
                             "dev_tokens": tok, "dev_flops": 2 * n_params * tok, "seconds": round(time.time() - t1, 1),
                             "dev_rows": rows_dev}
        log(f"{a}: dev-chosen {chosen} over {len(cands)} settings ({tok} target tokens)")
        return next(st for nm, st, _ in cands if nm == chosen)

    anchor_state = {}                                                  # 1.1-rmanchor: validation windows, shared by the arms

    def anchor_arm(a, R_, arec):
        """1.1-rmanchor: the anchor merges for l0 = 0 and the grid, the primary chosen on WikiText-103 validation windows
        before any test grading, then every l0 graded as v9regmean is (stacked test per rule, general eval, install and
        restore checks). Returns 0, or the exit code when a restore check fails (the run stops as the other arms do)."""
        nonlocal errors
        t_a = time.time()
        kind = ARMS[a]["anchor"]
        tok = ev.nt.tokenizer
        grid = AN.parse_grid(args.anchor_grid)
        lams = [0.0] + grid
        L = AN.SEQ_LEN
        count = (lambda n: prog.tokens(n, 0))
        if "val" not in anchor_state:
            vids, vprov = AN.val_windows(tok, args.val_windows, L)
            ttl = AN.test_titles(tok, GE.DEFAULTS["ppl_windows"] * GE.DEFAULTS["ppl_window_len"])
            ev.set_stack([])
            vbase = AN.val_ppl(ev.nt, vids, args.val_windows, L, count)
            anchor_state.update(val=vids, val_prov=vprov, test_titles=ttl, val_base=vbase)
            log(f"validation windows: {args.val_windows} x {L} WikiText-103 validation tokens, unedited ppl {vbase['ppl']!r}")
        aseqs, a_rec, atitles = AN.build_anchor(tok, kind, args.anchor_tokens)
        tchk = AN.titles_check(atitles, anchor_state["val_prov"]["titles"], anchor_state["test_titles"])
        arec["anchor"] = a_rec
        arec["validation_windows"] = dict(anchor_state["val_prov"], base=anchor_state["val_base"])
        arec["titles_check"] = tchk
        if not tchk["disjoint"]:
            raise RuntimeError(f"anchor / validation / test articles overlap: {json.dumps(tchk)[:600]}")
        log(f"{a}: anchor {kind} ({AN.ANCHOR_KINDS[kind]}): {a_rec['n_sequences']} sequences, {a_rec['n_tokens']} tokens; "
            f"titles disjoint from validation and test windows")
        # the merges (l0 = 0: regmean_check.merge_layer exactly as v9regmean; the grid: + l0 G_text)
        union = sorted([R_[k] for k in rules], key=lambda s: (str(s["task"]), int(s["episode"]), s["session_id"]))
        inc = [R_[k] for k in rules]                                   # bundle order: the group order of the sums
        primary = R.parse_variants(args.primary)[0]
        tok_m, t1 = tokens_now(), time.time()
        stores, gram_rec = AN.regmean_anchor_bundle(ev, models, union, inc, args, oc, control_tokens,
                                                    tcfg["eval"]["dev_batch"], primary, gans_path, tick, aseqs, grid)
        merge_tokens = tokens_now() - tok_m
        if not gram_rec["l0_zero_bit_identical_to_merge_layer"]:
            warnings.append(f"{a}: the grid solve at l0 = 0 differs from merge_layer on layers "
                            f"{sorted(gram_rec['l0_zero_mismatch_layers'])[:8]} (the l0 = 0 merge itself is merge_layer's)")
        ents = {l0: R.merged_entries(inc, stores[l0], f"{primary['name']}_a{kind}_l{l0:g}:{args.bundle}") for l0 in lams}
        rows_all = sum(gram_rec["by_seed"]["0"]["rows_by_group"].values())
        arows = gram_rec["anchor_rows"]
        m = len(ents[0.0])
        n_l = len(gram_rec["by_seed"]["0"]["by_layer"])
        g_rules, g_text = n_l * 2 * rows_all * d_in ** 2, n_l * 2 * arows * d_in ** 2
        solve_one = n_l * (d_in ** 3 // 3 + 2 * d_in ** 2 * m)
        flops_extra["gram"] += 2 * g_rules + g_text                    # G0 is built twice (merge_layer and the grid solve)
        flops_extra["solve"] += solve_one * (1 + len(lams))            # merge_layer's l0 = 0 + the grid solve's 0 and grid
        atok = gram_rec["anchor_tokens_forwarded"]
        arec["regmean"] = {"primary": primary, "gram_mode": args.gram_mode, "seconds": round(time.time() - t1, 1),
                           "rows_by_group": gram_rec["by_seed"]["0"]["rows_by_group"], "anchor_rows": arows,
                           "pool_controls": gram_rec.get("pool_controls"), "sequences": gram_rec.get("sequences"),
                           "jitter_layers": sum(1 for x in gram_rec["by_seed"]["0"]["by_layer"].values() if x.get("jitter")),
                           "l0_zero_bit_identical_to_merge_layer": gram_rec["l0_zero_bit_identical_to_merge_layer"],
                           "by_layer": gram_rec["by_seed"]["0"]["by_layer"], "ridge_reference": "0.01 tr(G0)/d at every l0"}
        arec["merge_flops"] = {
            "lm_params": LM_PARAMS_TOTAL, "merge_tokens": merge_tokens, "anchor_tokens_forwarded": atok,
            "forward_lm": 2 * LM_PARAMS_TOTAL * merge_tokens, "gram_rules_controls": g_rules, "gram_anchor": g_text,
            "solve_one_lambda": solve_one,
            "one_lambda": 2 * LM_PARAMS_TOTAL * merge_tokens + g_rules + g_text + solve_one,
            "l0_zero_v9regmean_basis": 2 * LM_PARAMS_TOTAL * (merge_tokens - atok) + g_rules + solve_one,
            "grid_as_run": 2 * LM_PARAMS_TOTAL * merge_tokens + 2 * g_rules + g_text + solve_one * (1 + len(lams)),
            "formula": "forward_lm = 2 x LM_PARAMS_TOTAL (the active target's lm_params_total) (language model only) x merge tokens (rule / control answers generated, "
                       "their captures and the anchor forwards, each capture counted up to the layer it stops at); Gram = per "
                       "edited layer 2 rows d^2 (d = d_mlp); solve = per edited layer d^3/3 + 2 d^2 m (m = merged entries); "
                       "one_lambda = the cost of one anchored merge (deployment); l0_zero_v9regmean_basis = without the anchor; "
                       "grid_as_run = what this run computed (G0 twice, 1 + len(grid) + 1 solves)"}
        log(f"{a}: merged for l0 {lams} in {arec['regmean']['seconds']} s ({merge_tokens} target tokens, {atok} of them anchor); "
            f"l0 = 0 grid solve = merge_layer: {gram_rec['l0_zero_bit_identical_to_merge_layer']}")
        write_out(True)
        # the primary, on validation windows only (before any test grading)
        tv, val = tokens_now(), {}
        for l0 in lams:
            ev.set_stack(pairs(ents[l0]))
            try:
                val[l0] = AN.val_ppl(ev.nt, anchor_state["val"], args.val_windows, L, count)
                val[l0]["down_proj_layers_changed"] = len(GE.weight_change(ev))
            finally:
                ev.set_stack([])
            tick(f"{a} validation l0 {l0:g}")
        vb = anchor_state["val_base"]["ppl"]
        prim, table, found = AN.pick_primary(vb, val, grid)
        sel_tok = tokens_now() - tv
        w_eq = all(torch.equal(mm.weight, w0) for mm, w0 in zip(ev.down, ev.W0)) and not getattr(ev, "_gate_layers", set())
        arec["selection"] = {"lambda0_primary": prim, "found_within_tolerance": found, "tolerance_pct": AN.VAL_TOL_PCT,
                             "val_base_ppl": vb, "table": table,
                             "l0_zero": {"val_ppl": val[0.0]["ppl"], "val_ppl_pct": 100.0 * (val[0.0]["ppl"] / vb - 1.0)},
                             "by_l0": {str(k): v for k, v in val.items()}, "restored_after": w_eq,
                             "criterion": "the smallest grid l0 with |WikiText-103 validation ppl change %| <= 1, else the "
                                          "largest grid value; chosen before any test grading, no rule score used",
                             "val_tokens": sel_tok, "val_flops_lm": 2 * LM_PARAMS_TOTAL * sel_tok}
        if not w_eq:
            errors += 1
            warnings.append(f"{a}: weights not restored after the validation sweep: stopped")
            return 2
        R.save_merged(out / "rmanchor_primary.npz", ents[prim])
        R.save_merged(out / "rmanchor_l0.npz", ents[0.0])
        arec["saved"] = {"primary": {"file": "rmanchor_primary.npz", "lambda0": prim,
                                     "sha256": C.sha256_file(out / "rmanchor_primary.npz")},
                         "l0": {"file": "rmanchor_l0.npz", "lambda0": 0.0, "sha256": C.sha256_file(out / "rmanchor_l0.npz")}}
        log(f"{a}: validation ppl change % {[(x['lambda0'], round(x['val_ppl_pct'], 3)) for x in table]} (l0 = 0: "
            f"{arec['selection']['l0_zero']['val_ppl_pct']:.3f}); primary l0 {prim:g} (within 1 %: {found})")
        write_out(True)
        if ARMS[a]["merge"] == "regmean_anchor_ood":                   # 1.1-rmanchor F: off-wiki per l0 instead of grading
            return rank1_ood_arm(a, arec, ents, lams, prim, val, vb, t_a)
        # every l0 graded as v9regmean is
        arec["grid"] = {}
        for l0 in lams:
            st_ents, tag, g = ents[l0], f"{a}_l{l0:g}", {"lambda0": l0, "primary": l0 == prim, "stacked": {}}
            for pos, k in enumerate(rules):
                s = R_[k]
                t1 = time.time()
                try:
                    if s.get("solo_test_m") is None:
                        raise RuntimeError("no solo test grading for this rule")
                    t = R.test_eval(s["sess"], st_ents)
                    row = R.test_row(f"{tag}_stacked", pos, s, t, time.time() - t1, None)
                    row.update(rule=k, arm=a, role="grid", lambda0=l0, primary=(l0 == prim))
                    S.append_jsonl(ans_path, {"arm": a, "lambda0": l0, "rule": k, "example_outputs": t.get("example_outputs"),
                                              "test_target_outputs": t.get("test_target_outputs")})
                except Exception as ex:                                # noqa: BLE001
                    errors += 1
                    row = {"variant": f"{tag}_stacked", "arm": a, "role": "grid", "lambda0": l0, "rule": k,
                           "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                    log(f"{a} l0 {l0:g} {k} stacked FAILED: {row['error']}")
                rows.append(row)
                g["stacked"][k] = {x: row.get(x) for x in ("test_reward", "retention_test", "retention_test_vs_recorded",
                                                            "general_kept", "general_kept_change", "target_success")}
                S.append_jsonl(test_path, row)
                tick(f"{a} l0 {l0:g} stacked {k}")
            t1 = time.time()
            try:
                ev.set_stack(pairs(st_ents))
                changed = sorted(GE.weight_change(ev))
                hook_layers = sorted(getattr(ev, "_gate_layers", set()))
                want_layers = sorted({x["layer"] for e in st_ents for x in e.get("edits", [])})
                post = {"mmlu": ctx.eval_mmlu(), "ppl": ctx.eval_ppl()}
                cmp = GE.compare(base, post)
                if ood_fn is not None and l0 == prim:                  # 1.1-oodeval slot, the primary installed
                    try:
                        arec["ood"] = ood_fn(ev=ev, prog=prog, log=log, arm=a, bundle=args.bundle, rules=list(rules))
                    except Exception as ex:                            # noqa: BLE001
                        errors += 1
                        arec["ood"] = {"error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-1500:]}
                g["install"] = {"down_proj_layers_changed": changed, "gate_hook_layers": hook_layers, "edit_layers": want_layers,
                                "ok": set(changed) <= set(want_layers) and not hook_layers and bool(changed)}
                if not g["install"]["ok"]:
                    warnings.append(f"{a} l0 {l0:g}: install check failed {json.dumps(g['install'])[:400]}")
                g["general"] = {"mmlu_acc": post["mmlu"]["acc"], "mmlu_correct": post["mmlu"]["n_correct"],
                                "ppl": post["ppl"]["ppl"], **{x: (rnd(v, 6) if isinstance(v, float) else v) for x, v in cmp.items()},
                                "seconds": round(time.time() - t1, 1)}
                rc = GE.restore_check(ctx, probe0)
                g["restore"] = rc
                if not rc["ok"]:
                    errors += 1
                    warnings.append(f"{a} l0 {l0:g}: restore check failed (weights / probe): stopped")
                    arec["grid"][str(l0)] = g
                    write_out(False)
                    return 2
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                warnings.append(f"{a} l0 {l0:g}: general eval failed: {type(ex).__name__}: {ex}")
                log(f"{a} l0 {l0:g} general FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
                ev.set_stack([])
                arec["grid"][str(l0)] = g
                write_out(False)
                return 1
            st_rows = [x for x in rows if x.get("arm") == a and x.get("role") == "grid" and x.get("lambda0") == l0
                       and "error" not in x]
            ret = [x.get("retention_test") for x in st_rows if x.get("retention_test") is not None]
            g["summary"] = {"n_rules": len(rules), "n_with_solo_test": len(ret),
                            "rules_solo_test_zero": [x["rule"] for x in st_rows if x.get("retention_test") is None],
                            "retention_test_mean": rnd(mean(ret)), "retention_test_min": rnd(min(ret)) if ret else None,
                            "test_reward_mean": rnd(mean([x.get("test_reward") for x in st_rows])),
                            "general_kept_mean": rnd(mean([x.get("general_kept") for x in st_rows])),
                            "solo_general_kept_mean": rnd(mean([(x.get("solo") or {}).get("general_kept") for x in st_rows])),
                            "mmlu_points": rnd(g["general"].get("mmlu_points"), 2), "ppl_pct": rnd(g["general"].get("ppl_pct"), 3),
                            "val_ppl_pct": rnd(100.0 * (val[l0]["ppl"] / vb - 1.0), 3),
                            "solo_test_match_record": sum(1 for k in rules if (R_[k].get("test_reproduction") or {}).get("match")),
                            "solo_test_within_one_item": sum(1 for k in rules if (R_[k].get("test_reproduction") or {}).get("within_one_item"))}
            arec["grid"][str(l0)] = g
            tick(f"{a} l0 {l0:g} general")
            log(f"{a} l0 {l0:g}{' (primary)' if l0 == prim else ''}: retention {g['summary']['retention_test_mean']}, test "
                f"{g['summary']['test_reward_mean']}, general kept {g['summary']['general_kept_mean']}, MMLU "
                f"{g['summary']['mmlu_points']} points, wiki test ppl {g['summary']['ppl_pct']} %, validation "
                f"{g['summary']['val_ppl_pct']} %; restore ok; {R.mem_now()} GiB")
            write_out(True)
        pg = arec["grid"][str(prim)]
        arec["stacked"], arec["general"], arec["install"], arec["restore"] = pg["stacked"], pg["general"], pg["install"], pg["restore"]
        arec["summary"] = dict(pg["summary"], lambda0_primary=prim)
        arec["stack"] = {"n_entries": len(ents[prim]), "n_layer_edits": sum(len(e.get("edits", [])) for e in ents[prim]),
                         "n_gated_layer_edits": 0, "lora": False}
        arec["seconds"] = round(time.time() - t_a, 1)
        return 0

    def rank1_ood_arm(a, arec, ents, lams, prim, val, vb, t_a):
        """1.1-rmanchor F (v9regmean_awc_ood, registered 12-05 13:15): called by anchor_arm after its merges, validation pass,
        primary choice and npz saves (the same lines as the finished 1.1_RMA_<bundle>_v9regmean_awc runs; no solo or stacked
        test grading). One unedited ood pass (null check, wiki regression), then for every l0 (0 and the grid, ascending):
        EvalTarget.set_stack(pairs(ents[l0])) (the stacked grading's install) -> install check -> general_eval WikiText-103
        test ppl -> ood_eval.measure (1.1-oodeval 056e01d, unchanged) with install = set_stack of that stack and uninstall =
        set_stack([]) (ood_eval.load_edit's plain rank-1 path, as the P3 runs installed the saved npz) -> base reproduced,
        chat sums, ood wiki ppl = general_eval wiki ppl (1e-9) -> restore check. Writes ood_base.json, ood_l<l0>.json and
        by_arm[a]["ood"][l0], by_arm[a]["flops_lm"]."""
        nonlocal errors
        import ood_eval as OE                                          # 1.1-oodeval 056e01d, unchanged
        tok_a0 = tokens_now() - arec["merge_flops"]["merge_tokens"] - arec["selection"]["val_tokens"]
        ev.set_stack([])
        t1, tk = time.time(), tokens_now()
        data = OE.OODData(ev.nt.tokenizer, OE.settings_of())
        fp = OE.sha(json.dumps({"scorer": OE.SCORER, "settings": data.settings, "data": data.fingerprint(),
                                "model": [C.TARGET_ID, C.TARGET_REVISION]}, sort_keys=True))
        cnt = (lambda n: prog.tokens(n, 0))
        bm = OE.measure(ev.nt, data, install=lambda: None, uninstall=lambda: None, count=cnt)
        bcalls = bm.pop("_calls")
        nc = OE.null_check(bm)
        wb = bm["wiki"]["all"]["ppl_base"]
        wreg = {"ppl": wb, "expected": OE.EXPECT_WIKI_PPL, "general_eval_base": base["ppl"]["ppl"],
                "ok": abs(wb - OE.EXPECT_WIKI_PPL) <= 1e-9 * OE.EXPECT_WIKI_PPL and abs(wb - base["ppl"]["ppl"]) <= 1e-9 * wb}
        if not nc["ok"] or not wreg["ok"]:
            errors += 1
            warnings.append(f"{a}: unedited off-wiki pass: null check {nc['ok']}, wiki regression {wreg}")
        GE.write_json_atomic(out / "ood_base.json", {
            "tool": OE.TOOL, "scorer": OE.SCORER, "fingerprint": fp, "created_at": C.now_kst(), "device": device,
            "settings": data.settings, "data": data.prov, "role_rule": OE.ROLE_RULE, "measure": bm,
            "headline": OE.headline(bm), "null_check": nc, "wiki_regression": wreg, "forward_tokens": bcalls["forward_tokens"]})
        arec["ood_base"] = {"file": "ood_base.json", "fingerprint": fp, "data_fingerprint": data.fingerprint(),
                            "ids_sha256": {d_: p_["ids_sha256"] for d_, p_ in data.prov.items()}, "settings": data.settings,
                            "headline": OE.headline(bm), "null_check": nc, "wiki_regression": wreg,
                            "forward_tokens": bcalls["forward_tokens"], "tokens_counted": tokens_now() - tk,
                            "seconds": round(time.time() - t1, 1)}
        arec["ood"] = {}
        arec["ood_protocol"] = (
            "anchor_arm's merges, validation and npz saves unchanged; then per l0 (0 and the grid, ascending): "
            "EvalTarget.set_stack(the merged entries) -> general_eval WikiText-103 test ppl -> ood_eval.measure(install = "
            "set_stack(the merged entries), uninstall = set_stack([])) -> restore check; no test grading")
        log(f"{a}: unedited off-wiki pass {arec['ood_base']['seconds']} s, null check {nc['ok']}, wiki {wb!r}")
        write_out(True)
        for l0 in lams:
            t1, tk = time.time(), tokens_now()
            stack = pairs(ents[l0])
            g = {"lambda0": l0, "primary": l0 == prim, "val_ppl": val[l0]["ppl"], "val_ppl_pct": 100.0 * (val[l0]["ppl"] / vb - 1.0)}
            try:
                ev.set_stack(stack)                                    # the stacked grading's install (bf16 weight write)
                changed = sorted(GE.weight_change(ev))
                hook_layers = sorted(getattr(ev, "_gate_layers", set()))
                want_layers = sorted({x["layer"] for e in ents[l0] for x in e.get("edits", [])})
                g["install"] = {"down_proj_layers_changed": changed, "gate_hook_layers": hook_layers, "edit_layers": want_layers,
                                "ok": set(changed) <= set(want_layers) and not hook_layers and bool(changed)}
                if not g["install"]["ok"]:
                    errors += 1
                    warnings.append(f"{a} l0 {l0:g}: install check failed {json.dumps(g['install'])[:400]}")
                tw = tokens_now()
                pp = ctx.eval_ppl()
                g["wiki_test"] = {"ppl": pp["ppl"], "ppl_pct": 100.0 * (pp["ppl"] / base["ppl"]["ppl"] - 1.0),
                                  "window_nll": pp["window_nll"], "tokens_counted": tokens_now() - tw}
                ev.set_stack([])
                to, tm = tokens_now(), time.time()
                m = OE.measure(ev.nt, data, install=(lambda st=stack: ev.set_stack(st)), uninstall=(lambda: ev.set_stack([])),
                               count=cnt)
                calls = m.pop("_calls")
                brep = OE.base_reproduced({"measure": bm}, m)
                sums = {d_: v["sum_checks"]["by_target"]["ok"] and v["sum_checks"]["by_input"]["ok"]
                        for d_, v in m.items() if "sum_checks" in v}
                we = m["wiki"]["all"]["ppl_edit"]
                wq = {"ood_wiki_ppl": we, "general_eval_wiki_ppl": pp["ppl"], "rel_diff": abs(we - pp["ppl"]) / pp["ppl"],
                      "ok": abs(we - pp["ppl"]) <= 1e-9 * pp["ppl"]}
                kl_pos = all((m[d_]["all"].get("kl_mean") or 0) > 0 for d_ in OE.DOMAINS if d_ in m)
                bad = [x for x, ok in (("base_reproduced", brep["ok"]), ("chat_sums", all(sums.values())),
                                       ("wiki_ppl_equal", wq["ok"]), ("edit_changes_every_domain", kl_pos)) if not ok]
                if bad:
                    errors += 1
                    warnings.append(f"{a} l0 {l0:g}: off-wiki checks failed {bad}")
                fname = f"ood_l{l0:g}.json"
                GE.write_json_atomic(out / fname, {"tool": OE.TOOL, "scorer": OE.SCORER, "created_at": C.now_kst(),
                                                   "device": device, "arm": a, "lambda0": l0, "fingerprint": fp,
                                                   "headline": OE.headline(m), "measure": m, "role_rule": OE.ROLE_RULE})
                g["ood"] = {"file": fname, "headline": OE.headline(m),
                            "sanity": {"base_reproduced": brep, "chat_sums_ok": sums, "wiki_vs_general_eval": wq,
                                       "kl_positive_every_domain": kl_pos},
                            "forward_tokens": calls["forward_tokens"], "tokens_counted": tokens_now() - to,
                            "flops_lm": 2 * LM_PARAMS_TOTAL * calls["forward_tokens"], "seconds": round(time.time() - tm, 1)}
                rc = GE.restore_check(ctx, probe0)
                g["restore"] = rc
                if not rc["ok"]:
                    errors += 1
                    warnings.append(f"{a} l0 {l0:g}: restore check failed (weights / probe): stopped")
                    arec["ood"][f"{l0:g}"] = g
                    write_out(False)
                    return 2
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                warnings.append(f"{a} l0 {l0:g}: off-wiki measurement failed: {type(ex).__name__}: {ex}")
                log(f"{a} l0 {l0:g} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
                ev.set_stack([])
                arec["ood"][f"{l0:g}"] = g
                write_out(False)
                return 1
            g["tokens_counted"] = tokens_now() - tk
            g["seconds"] = round(time.time() - t1, 1)
            g["max_memory_allocated_gib"] = R.mem_now()
            arec["ood"][f"{l0:g}"] = g
            hl = g["ood"]["headline"]
            cg = hl["chat"]["chat_groups"]["by_target"]
            log(f"{a} l0 {l0:g}{' (primary)' if l0 == prim else ''}: wiki test ppl {g['wiki_test']['ppl_pct']:+.3f} %, validation "
                f"{g['val_ppl_pct']:+.3f} %; KL wiki {hl['wiki']['kl_mean']:.4f} code {hl['code']['kl_mean']:.4f} math "
                f"{hl['math']['kl_mean']:.4f} chat {hl['chat']['kl_mean']:.4f}; chat ppl {hl['chat']['ppl_pct']:+.2f} %, format KL "
                f"{cg['format']['kl_mean']:.4f} / content KL {cg['content']['kl_mean']:.4f}; {g['seconds']} s; restore ok; "
                f"{R.mem_now()} GiB")
            tick(f"{a} ood l0 {l0:g}")
            write_out(True)
        mf = arec["merge_flops"]
        tok_all = tokens_now() - tok_a0
        ood_tok = sum(x["ood"]["forward_tokens"] for x in arec["ood"].values()) + arec["ood_base"]["forward_tokens"]
        wiki_tok = sum(x["wiki_test"]["tokens_counted"] for x in arec["ood"].values())
        build = 2 * mf["gram_rules_controls"] + mf["gram_anchor"] + mf["solve_one_lambda"] * (1 + len(lams))
        arec["flops_lm"] = {
            "lm_params": LM_PARAMS_TOTAL, "tokens_counted_in_arm": tok_all,
            "merge_forward": mf["forward_lm"], "validation_forward": arec["selection"]["val_flops_lm"],
            "wiki_test_forward": 2 * LM_PARAMS_TOTAL * wiki_tok, "ood_forward": 2 * LM_PARAMS_TOTAL * ood_tok,
            "other_forward_probes": 2 * LM_PARAMS_TOTAL * (tok_all - mf["merge_tokens"] - arec["selection"]["val_tokens"]
                                                          - wiki_tok - ood_tok),
            "build_gram_solves": build, "total": 2 * LM_PARAMS_TOTAL * tok_all + build,
            "per_lambda_measurement": 2 * LM_PARAMS_TOTAL * arec["ood"]["0"]["ood"]["forward_tokens"],
            "formula": "forward = 2 x LM_PARAMS_TOTAL (the active target's lm_params_total) (language model only) x tokens counted in this arm (rule / control answers "
                       "and captures, anchor forwards, validation windows, general_eval wiki test windows, ood_eval unedited + "
                       "edited forwards, probes); build = merge_flops' grid_as_run build part (G0 twice, the anchor Gram, "
                       "1 + len(l0) solves per edited layer)"}
        arec["stack"] = {"n_entries": len(ents[prim]), "n_layer_edits": sum(len(e.get("edits", [])) for e in ents[prim]),
                         "n_gated_layer_edits": 0, "lora": False}
        arec["max_memory_allocated_gib"] = R.mem_now()
        arec["seconds"] = round(time.time() - t_a, 1)
        return 0

    def lora_grid_arm(a, R_, arec):
        """1.1-rmanchor A (lora2rm_awc_grid, registered 12-05 09:41): lora2rm_awc's captures, Grams and validation pass at
        l0 = 0 and every grid value (lora_anchor_stack(grid_all=True)); then EVERY grid l0, ascending, re-solved (one dense
        set in memory at a time) and graded as lora2rm_awc grades its primary (stacked test per rule by the DENSE path,
        general_kept, MMLU 500, WikiText-103 test 49 windows, install and restore checks). l0 = 0's test values are the
        existing 1.1_GSCALE_<bundle>_lora2rm run (not graded here). Returns 0, or the exit code on a failed restore."""
        nonlocal errors
        t_a = time.time()
        st = lora_anchor_stack(a, R_, arec, grid_all=True)
        grid = AN.parse_grid(args.anchor_grid)
        prim = st["primary"]
        vtab = {float(x["lambda0"]): x for x in arec["selection"]["table"]}
        sess0 = R_[rules[0]]["sess"]
        arec["selection"]["test_graded"] = "every grid l0 (this arm); l0 = 0 test values: 1.1_GSCALE_<bundle>_lora2rm"
        arec["grid"] = {}
        arec["grid_protocol"] = ("validation pass first (l0 = 0 and every grid value, nothing graded on test), then each grid "
                                 "l0 ascending re-solved and graded on test; l0 = 0 test values: 1.1_GSCALE_<bundle>_lora2rm")
        n_ok_chk = 0
        for l0 in grid:
            t1 = time.time()
            D = st["resolve"](l0)
            c2 = ANL.delta_checksum(D)
            same = c2 == st["checksum"].get(l0)
            n_ok_chk += int(same)
            if not same:
                warnings.append(f"{a} l0 {l0:g}: the re-solved dense set differs from the validation pass's "
                                f"(sum of squares {c2!r} vs {st['checksum'].get(l0)!r})")
            ents = [{"edit_id": f"{a}:l{l0:g}:{args.bundle}:N{len(rules)}", "k": None, "dense": D, "scale": 1.0}]
            tag = f"{a}_l{l0:g}"
            g = {"lambda0": l0, "primary": l0 == prim, "stacked": {}, "resolve_seconds": round(time.time() - t1, 1),
                 "delta_sumsq": c2, "delta_same_as_validation_pass": same}
            for pos, k in enumerate(rules):
                s = R_[k]
                t1 = time.time()
                try:
                    if s.get("solo_test_m") is None:
                        raise RuntimeError("no solo test grading for this rule")
                    t = R.test_eval(s["sess"], ents)
                    row = R.test_row(f"{tag}_stacked", pos, s, t, time.time() - t1, None)
                    row.update(rule=k, arm=a, role="grid", lambda0=l0, primary=(l0 == prim))
                    S.append_jsonl(ans_path, {"arm": a, "lambda0": l0, "rule": k, "example_outputs": t.get("example_outputs"),
                                              "test_target_outputs": t.get("test_target_outputs")})
                except Exception as ex:                                # noqa: BLE001
                    errors += 1
                    row = {"variant": f"{tag}_stacked", "arm": a, "role": "grid", "lambda0": l0, "rule": k,
                           "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                    log(f"{a} l0 {l0:g} {k} stacked FAILED: {row['error']}")
                rows.append(row)
                g["stacked"][k] = {x: row.get(x) for x in ("test_reward", "retention_test", "retention_test_vs_recorded",
                                                            "general_kept", "general_kept_change", "target_success")}
                S.append_jsonl(test_path, row)
                tick(f"{a} l0 {l0:g} stacked {k}")
            t1 = time.time()
            try:
                sess0._ev_weights(ents)                                # the DENSE write (lora2rm's path)
                changed = sorted(GE.weight_change(ev))
                hook_layers = sorted(getattr(ev, "_gate_layers", set()))
                post = {"mmlu": ctx.eval_mmlu(), "ppl": ctx.eval_ppl()}
                cmp = GE.compare(base, post)
                dense_on = LM.DENSE.on
                g["install"] = {"lora_hooks": len(BL._HOOKS["ev"]), "lora_modules": len(BL.lora_modules(ev.layers)),
                                "dense_on": dense_on, "down_proj_layers_changed": changed, "gate_hook_layers": hook_layers,
                                "ok": (not BL._HOOKS["ev"] and dense_on is not None and len(changed) == len(ev.down)
                                       and not hook_layers)}
                if not g["install"]["ok"]:
                    warnings.append(f"{a} l0 {l0:g}: install check failed {json.dumps(g['install'])[:400]}")
                g["general"] = {"mmlu_acc": post["mmlu"]["acc"], "mmlu_correct": post["mmlu"]["n_correct"],
                                "ppl": post["ppl"]["ppl"], **{x: (rnd(v, 6) if isinstance(v, float) else v) for x, v in cmp.items()},
                                "seconds": round(time.time() - t1, 1)}
                sess0._ev_weights([])                                  # the dense write undone
                rc = GE.restore_check(ctx, probe0)
                rc["lora_hooks_removed"] = not BL._HOOKS["ev"]
                rc["dense_restored"] = LM.DENSE.restored()
                rc["ok"] = bool(rc["ok"] and rc["lora_hooks_removed"] and rc["dense_restored"])
                g["restore"] = rc
                if not rc["ok"]:
                    errors += 1
                    warnings.append(f"{a} l0 {l0:g}: restore check failed (weights / hooks / probe): stopped")
                    arec["grid"][str(l0)] = g
                    write_out(False)
                    return 2
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                warnings.append(f"{a} l0 {l0:g}: general eval failed: {type(ex).__name__}: {ex}")
                log(f"{a} l0 {l0:g} general FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
                BL.remove_hooks(models, ("ev",))
                LM.DENSE.clear()
                ev.set_stack([])
                arec["grid"][str(l0)] = g
                write_out(False)
                return 1
            ents = D = None                                            # one dense set in memory at a time
            st_rows = [x for x in rows if x.get("arm") == a and x.get("role") == "grid" and x.get("lambda0") == l0
                       and "error" not in x]
            ret = [x.get("retention_test") for x in st_rows if x.get("retention_test") is not None]
            g["summary"] = {"n_rules": len(rules), "n_with_solo_test": len(ret),
                            "rules_solo_test_zero": [x["rule"] for x in st_rows if x.get("retention_test") is None],
                            "retention_test_mean": rnd(mean(ret)), "retention_test_min": rnd(min(ret)) if ret else None,
                            "test_reward_mean": rnd(mean([x.get("test_reward") for x in st_rows])),
                            "general_kept_mean": rnd(mean([x.get("general_kept") for x in st_rows])),
                            "solo_general_kept_mean": rnd(mean([(x.get("solo") or {}).get("general_kept") for x in st_rows])),
                            "mmlu_points": rnd(g["general"].get("mmlu_points"), 2), "ppl_pct": rnd(g["general"].get("ppl_pct"), 3),
                            "val_ppl_pct": rnd((vtab.get(float(l0)) or {}).get("val_ppl_pct"), 3),
                            "solo_test_match_record": sum(1 for k in rules if (R_[k].get("test_reproduction") or {}).get("match")),
                            "solo_test_within_one_item": sum(1 for k in rules if (R_[k].get("test_reproduction") or {}).get("within_one_item"))}
            g["seconds"] = round(time.time() - t1, 1)
            arec["grid"][str(l0)] = g
            tick(f"{a} l0 {l0:g} general")
            log(f"{a} l0 {l0:g}{' (primary)' if l0 == prim else ''}: retention {g['summary']['retention_test_mean']}, test "
                f"{g['summary']['test_reward_mean']}, general kept {g['summary']['general_kept_mean']}, MMLU "
                f"{g['summary']['mmlu_points']} points, wiki test ppl {g['summary']['ppl_pct']} %, validation "
                f"{g['summary']['val_ppl_pct']} %; dense set as in the validation pass: {same}; restore ok; {R.mem_now()} GiB")
            write_out(True)
        flops_extra["solve"] += st["solve_one"] * len(grid)
        mf = arec["merge_flops"]
        mf["resolves_for_grading"] = len(grid)
        mf["as_run"] = mf["as_run"] + st["solve_one"] * len(grid)
        mf["formula"] += "; lora2rm_awc_grid: as_run also holds one re-solve per grid l0 for grading"
        arec["delta_same_as_validation_pass"] = {"n_same": n_ok_chk, "n": len(grid)}
        pg = arec["grid"][str(prim)]
        arec["stacked"], arec["general"], arec["install"], arec["restore"] = pg["stacked"], pg["general"], pg["install"], pg["restore"]
        arec["summary"] = dict(pg["summary"], lambda0_primary=prim)
        arec["stack"] = {"n_entries": 1, "n_layer_edits": 0, "n_gated_layer_edits": 0, "lora": True}
        arec["seconds"] = round(time.time() - t_a, 1)
        return 0

    def lora_ood_arm(a, R_, arec):
        """1.1-rmanchor E (lora2rm_awc_ood, registered 12-05 11:50): lora2rm_awc_grid's captures, Grams and validation pass
        (lora_anchor_stack(grid_all=True), unchanged), then for l0 = 0 and every grid value ascending: re-solve (checksum =
        the validation pass's), install by the DENSE write (lora2rm's path) -> install check -> WikiText-103 test ppl by
        general_eval (as the RMALG grid / GSCALE lora2rm rows) -> the written bf16 weights of the seven modules copied to
        (pinned) CPU memory -> DENSE cleared -> ood_eval.measure (1.1-oodeval 056e01d, unchanged: the P3 texts, ids, metrics,
        chat roles, sum checks) with install = copy of that bf16 set into the module weights, uninstall = copy of DENSE's
        original clones -> base reproduced, ood wiki ppl = the general_eval wiki ppl (1e-9) -> restore check (general_eval
        probe, down_proj, LoRA modules = DENSE's clones). No solo or stacked test grading. One unedited ood pass first
        (null check, wiki regression 19.02406484812612). Writes ood_base.json, ood_l<l0>.json; by_arm[a]["ood"][l0]."""
        nonlocal errors
        import ood_eval as OE                                          # 1.1-oodeval 056e01d, unchanged
        t_a = time.time()
        tok_a0 = tokens_now()
        st = lora_anchor_stack(a, R_, arec, grid_all=True)
        lams = [0.0] + AN.parse_grid(args.anchor_grid)
        vtab = {float(x["lambda0"]): x for x in arec["selection"]["table"]}
        sess0 = R_[rules[0]]["sess"]
        arec["selection"]["test_graded"] = ("none (1.1-rmanchor E: off-wiki measurement only; test values in "
                                            "1.1_RMALG_<bundle>_lora2rm_awc_grid and 1.1_GSCALE_<bundle>_lora2rm)")
        sess0._ev_weights([])
        if BL._HOOKS["ev"] or LM.DENSE.on is not None or not LM.DENSE.restored():
            raise RuntimeError("the evaluation target is not at its original weights before the off-wiki pass")
        t1, tk = time.time(), tokens_now()
        data = OE.OODData(ev.nt.tokenizer, OE.settings_of())
        fp = OE.sha(json.dumps({"scorer": OE.SCORER, "settings": data.settings, "data": data.fingerprint(),
                                "model": [C.TARGET_ID, C.TARGET_REVISION]}, sort_keys=True))
        cnt = (lambda n: prog.tokens(n, 0))
        bm = OE.measure(ev.nt, data, install=lambda: None, uninstall=lambda: None, count=cnt)
        bcalls = bm.pop("_calls")
        nc = OE.null_check(bm)
        wb = bm["wiki"]["all"]["ppl_base"]
        wreg = {"ppl": wb, "expected": OE.EXPECT_WIKI_PPL, "general_eval_base": base["ppl"]["ppl"],
                "ok": abs(wb - OE.EXPECT_WIKI_PPL) <= 1e-9 * OE.EXPECT_WIKI_PPL and abs(wb - base["ppl"]["ppl"]) <= 1e-9 * wb}
        if not nc["ok"] or not wreg["ok"]:
            errors += 1
            warnings.append(f"{a}: unedited off-wiki pass: null check {nc['ok']}, wiki regression {wreg}")
        GE.write_json_atomic(out / "ood_base.json", {
            "tool": OE.TOOL, "scorer": OE.SCORER, "fingerprint": fp, "created_at": C.now_kst(), "device": device,
            "settings": data.settings, "data": data.prov, "role_rule": OE.ROLE_RULE, "measure": bm,
            "headline": OE.headline(bm), "null_check": nc, "wiki_regression": wreg, "forward_tokens": bcalls["forward_tokens"]})
        arec["ood_base"] = {"file": "ood_base.json", "fingerprint": fp, "data_fingerprint": data.fingerprint(),
                            "ids_sha256": {d_: p_["ids_sha256"] for d_, p_ in data.prov.items()}, "settings": data.settings,
                            "headline": OE.headline(bm), "null_check": nc, "wiki_regression": wreg,
                            "forward_tokens": bcalls["forward_tokens"], "tokens_counted": tokens_now() - tk,
                            "seconds": round(time.time() - t1, 1)}
        arec["ood"] = {}
        arec["ood_protocol"] = (
            "per l0 (0 and the grid, ascending): re-solve -> DENSE install (bf16(W0 + Delta) on q, k, v, o, gate, up, down of "
            "34 layers) -> general_eval WikiText-103 test ppl -> the written bf16 weights copied to CPU -> DENSE cleared -> "
            "ood_eval.measure(install = copy of those bf16 weights, uninstall = copy of DENSE's bf16 clones of the originals) "
            "-> restore check; no test grading")
        log(f"{a}: unedited off-wiki pass {arec['ood_base']['seconds']} s, null check {nc['ok']}, wiki {wb!r}")
        write_out(True)
        n_ok_chk = 0
        for l0 in lams:
            t1, tk = time.time(), tokens_now()
            D = st["resolve"](l0)
            c2 = ANL.delta_checksum(D)
            same = c2 == st["checksum"].get(l0)
            n_ok_chk += int(same)
            if not same:
                warnings.append(f"{a} l0 {l0:g}: the re-solved dense set differs from the validation pass's "
                                f"(sum of squares {c2!r} vs {st['checksum'].get(l0)!r})")
            v_ = vtab.get(float(l0)) or {}
            g = {"lambda0": l0, "delta_sumsq": c2, "delta_same_as_validation_pass": same,
                 "resolve_seconds": round(time.time() - t1, 1), "val_ppl": v_.get("val_ppl"), "val_ppl_pct": v_.get("val_ppl_pct")}
            ents = [{"edit_id": f"{a}:l{l0:g}:{args.bundle}:N{len(rules)}", "k": None, "dense": D, "scale": 1.0}]
            edited, pinned = {}, True
            try:
                sess0._ev_weights(ents)                                # the DENSE write (lora2rm's path)
                changed = sorted(GE.weight_change(ev))
                hook_layers = sorted(getattr(ev, "_gate_layers", set()))
                dense_on = LM.DENSE.on
                g["install"] = {"lora_hooks": len(BL._HOOKS["ev"]), "lora_modules": len(LM.DENSE.mods), "dense_on": dense_on,
                                "down_proj_layers_changed": changed, "gate_hook_layers": hook_layers,
                                "ok": (not BL._HOOKS["ev"] and dense_on is not None and len(changed) == len(ev.down)
                                       and not hook_layers)}
                if not g["install"]["ok"]:
                    errors += 1
                    warnings.append(f"{a} l0 {l0:g}: install check failed {json.dumps(g['install'])[:400]}")
                tw = tokens_now()
                pp = ctx.eval_ppl()
                g["wiki_test"] = {"ppl": pp["ppl"], "ppl_pct": 100.0 * (pp["ppl"] / base["ppl"]["ppl"] - 1.0),
                                  "window_nll": pp["window_nll"], "tokens_counted": tokens_now() - tw}
                with torch.no_grad():
                    for name, l, mod in LM.DENSE.mods:
                        w = mod.weight.detach()
                        try:
                            h = torch.empty(w.shape, dtype=w.dtype, pin_memory=True) if pinned else None
                        except RuntimeError:
                            pinned, h = False, None
                        if h is None:
                            h = torch.empty(w.shape, dtype=w.dtype)
                        h.copy_(w)
                        edited[(name, l)] = h
                torch.cuda.synchronize()
                sess0._ev_weights([])                                  # DENSE cleared: the original weights back
                ents = D = None
                if not LM.DENSE.restored():
                    raise RuntimeError("DENSE did not restore the original weights after the snapshot")

                def install():
                    with torch.no_grad():
                        for name, l, mod in LM.DENSE.mods:
                            mod.weight.data.copy_(edited[(name, l)], non_blocking=pinned)
                    ev.nt.invalidate_cache()

                def uninstall():
                    with torch.no_grad():
                        for name, l, mod in LM.DENSE.mods:
                            mod.weight.data.copy_(LM.DENSE.backup[(name, l)])
                    ev.nt.invalidate_cache()
                to = tokens_now()
                tm = time.time()
                m = OE.measure(ev.nt, data, install, uninstall, count=cnt)
                calls = m.pop("_calls")
                brep = OE.base_reproduced({"measure": bm}, m)
                sums = {d_: v["sum_checks"]["by_target"]["ok"] and v["sum_checks"]["by_input"]["ok"]
                        for d_, v in m.items() if "sum_checks" in v}
                we = m["wiki"]["all"]["ppl_edit"]
                wq = {"ood_wiki_ppl": we, "general_eval_wiki_ppl": pp["ppl"], "rel_diff": abs(we - pp["ppl"]) / pp["ppl"],
                      "ok": abs(we - pp["ppl"]) <= 1e-9 * pp["ppl"],
                      "role": "ties the copy install of the measurement to the DENSE install of general_eval"}
                kl_pos = all((m[d_]["all"].get("kl_mean") or 0) > 0 for d_ in OE.DOMAINS if d_ in m)
                bad = [x for x, ok in (("base_reproduced", brep["ok"]), ("chat_sums", all(sums.values())),
                                       ("wiki_ppl_equal", wq["ok"]), ("edit_changes_every_domain", kl_pos)) if not ok]
                if bad:
                    errors += 1
                    warnings.append(f"{a} l0 {l0:g}: off-wiki checks failed {bad}")
                fname = f"ood_l{l0:g}.json"
                GE.write_json_atomic(out / fname, {"tool": OE.TOOL, "scorer": OE.SCORER, "created_at": C.now_kst(),
                                                   "device": device, "arm": a, "lambda0": l0, "fingerprint": fp,
                                                   "headline": OE.headline(m), "measure": m, "role_rule": OE.ROLE_RULE})
                g["ood"] = {"file": fname, "headline": OE.headline(m),
                            "sanity": {"base_reproduced": brep, "chat_sums_ok": sums, "wiki_vs_general_eval": wq,
                                       "kl_positive_every_domain": kl_pos, "pinned_copy": pinned},
                            "forward_tokens": calls["forward_tokens"], "tokens_counted": tokens_now() - to,
                            "flops_lm": 2 * LM_PARAMS_TOTAL * calls["forward_tokens"], "seconds": round(time.time() - tm, 1)}
                edited = None
                rc = GE.restore_check(ctx, probe0)
                rc["lora_hooks_removed"] = not BL._HOOKS["ev"]
                rc["dense_restored"] = LM.DENSE.restored()
                rc["ok"] = bool(rc["ok"] and rc["lora_hooks_removed"] and rc["dense_restored"])
                g["restore"] = rc
                if not rc["ok"]:
                    errors += 1
                    warnings.append(f"{a} l0 {l0:g}: restore check failed (weights / hooks / probe): stopped")
                    arec["ood"][f"{l0:g}"] = g
                    write_out(False)
                    return 2
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                warnings.append(f"{a} l0 {l0:g}: off-wiki measurement failed: {type(ex).__name__}: {ex}")
                log(f"{a} l0 {l0:g} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
                edited = ents = D = None
                BL.remove_hooks(models, ("ev",))
                LM.DENSE.clear()
                with torch.no_grad():
                    for name, l, mod in LM.DENSE.mods:
                        if LM.DENSE.backup is not None:
                            mod.weight.data.copy_(LM.DENSE.backup[(name, l)])
                ev.set_stack([])
                arec["ood"][f"{l0:g}"] = g
                write_out(False)
                return 1
            g["tokens_counted"] = tokens_now() - tk
            g["seconds"] = round(time.time() - t1, 1)
            g["max_memory_allocated_gib"] = R.mem_now()
            arec["ood"][f"{l0:g}"] = g
            hl = g["ood"]["headline"]
            cg = hl["chat"]["chat_groups"]["by_target"]
            log(f"{a} l0 {l0:g}: wiki test ppl {g['wiki_test']['ppl_pct']:+.3f} %, validation {g['val_ppl_pct']}; KL wiki "
                f"{hl['wiki']['kl_mean']:.4f} code {hl['code']['kl_mean']:.4f} math {hl['math']['kl_mean']:.4f} chat "
                f"{hl['chat']['kl_mean']:.4f}; chat ppl {hl['chat']['ppl_pct']:+.2f} %, format KL {cg['format']['kl_mean']:.4f} / "
                f"content KL {cg['content']['kl_mean']:.4f}; {g['seconds']} s; restore ok; {R.mem_now()} GiB")
            tick(f"{a} ood l0 {l0:g}")
            write_out(True)
        flops_extra["solve"] += st["solve_one"] * len(lams)
        mf = arec["merge_flops"]
        mf["resolves_for_measurement"] = len(lams)
        mf["as_run"] = mf["as_run"] + st["solve_one"] * len(lams)
        mf["formula"] += "; lora2rm_awc_ood: as_run also holds one re-solve per measured l0"
        arec["delta_same_as_validation_pass"] = {"n_same": n_ok_chk, "n": len(lams)}
        tok_all = tokens_now() - tok_a0
        ood_tok = sum(x["ood"]["forward_tokens"] for x in arec["ood"].values()) + arec["ood_base"]["forward_tokens"]
        wiki_tok = sum(x["wiki_test"]["tokens_counted"] for x in arec["ood"].values())
        build = mf["gram_rules_controls"] + mf["gram_anchor"] + mf["rhs"] + mf["solve_one_lambda"] * (mf["lambdas_solved"] + len(lams))
        arec["flops_lm"] = {
            "lm_params": LM_PARAMS_TOTAL, "tokens_counted_in_arm": tok_all,
            "merge_forward": mf["forward_lm"], "validation_forward": arec["selection"]["val_flops_lm"],
            "wiki_test_forward": 2 * LM_PARAMS_TOTAL * wiki_tok, "ood_forward": 2 * LM_PARAMS_TOTAL * ood_tok,
            "other_forward_probes": 2 * LM_PARAMS_TOTAL * (tok_all - mf["merge_tokens"] - arec["selection"]["val_tokens"]
                                                          - wiki_tok - ood_tok),
            "build_gram_rhs_solves": build, "total": 2 * LM_PARAMS_TOTAL * tok_all + build,
            "per_lambda_measurement": 2 * LM_PARAMS_TOTAL * (arec["ood"][f"{lams[0]:g}"]["ood"]["forward_tokens"]),
            "formula": "forward = 2 x LM_PARAMS_TOTAL (the active target's lm_params_total) (language model only) x tokens counted in this arm (LoRA expert / control "
                       "answers and captures, anchor captures, validation windows, general_eval wiki test windows, ood_eval "
                       "unedited + edited forwards, probes); build = Gram (rules + controls, anchor) + rhs + one solve per l0 "
                       "in the validation pass and one per measured l0 (d^3/3 + 2 d_in^2 d_out per input / module)"}
        arec["stack"] = {"n_entries": 1, "n_layer_edits": 0, "n_gated_layer_edits": 0, "lora": True}
        arec["max_memory_allocated_gib"] = R.mem_now()
        arec["seconds"] = round(time.time() - t_a, 1)
        return 0

    def lora_strat_arm(a, R_, arec):
        """1.1-rmanchor G (lora2rm_strat_tgt / lora2rm_strat_in, registered 12-05 14:2x): lora_anchor_stack's data, answers,
        groups, captures, G0 (rules + controls) and right-hand sides, unchanged, and the awc anchor text (same ids), whose rows
        are split into a format stratum F and a content stratum C (rm_anchor_lora.strata, ARMS[a]["stratum"]). Per layer and
        input: G_text = the uniform anchor Gram (rm_anchor_lora.anchor_gram over every anchor row, float64 sums kept float32 on the
        CPU, exactly as lora2rm_awc*), X_F = the F rows (bf16, CPU; G_F = X_F^T X_F / |F| rebuilt in float64 on the GPU at each
        solve) and G_C = (n G_text - |F| G_F) / |C| implicitly: A = G0 + a_t G_text + a_f G_F (rm_anchor_lora.strat_coeffs), so
        the uniform-equivalent repro point is the uniform solve operation for operation. Points, each solved ONCE (rm_anchor_lora.solve_strat,
        TF32 off, one dense set in memory at a time):
          plain   (lc, lf) = (0, 0): install (DENSE) -> validation ppl -> MMLU + wiki test (general_eval) -> restore check
                  (identity with RMALG l0 = 0 validation and GSCALE lora2rm general; no grading, no off-wiki pass)
          repro   (l0 |C| / n, l0 |F| / n), l0 = --strat-repro: the uniform l0's equivalent; as plain + the off-wiki pass
          grid    (--strat-cont, lf) for lf in --strat-grid ascending: stacked test per rule (lora_grid_arm's grading) ->
                  install -> validation ppl -> MMLU + wiki test -> the written bf16 weights copied to CPU -> DENSE cleared ->
                  ood_eval.measure with copy install / uninstall (lora_ood_arm's) -> checks -> restore check
        One unedited off-wiki pass first (null check, wiki regression). Writes ood_base.json, ood_<point>.json;
        by_arm[a]["grid"][point] (point = "plain", "repro", "f<lf>"), by_arm[a]["strata"], by_arm[a]["flops_lm"]."""
        nonlocal errors
        import ood_eval as OE                                          # 1.1-oodeval 056e01d, unchanged
        t_a = time.time()
        tok_a0 = tokens_now()
        t1 = time.time()
        tok_m = tokens_now()
        kind = ARMS[a]["stratum"]
        fgrid = AN.parse_grid(args.strat_grid)
        lc_grid, r0 = float(args.strat_cont), float(args.strat_repro)
        L_ = AN.SEQ_LEN
        count = (lambda n: prog.tokens(n, 0))
        tok = ev.nt.tokenizer
        inc = sorted([R_[k] for k in rules], key=lambda x: (str(x["task"]), int(x["episode"]), data_recs[x["rule"]]["session_id"]))
        proxies = [{"session_id": data_recs[x["rule"]]["session_id"], "result": data_recs[x["rule"]]["result"], "sess": x["sess"]}
                   for x in inc]
        key, pool_q, pool_rec = R.select_data(proxies, args, oc)
        seqs, seq_rec, n_rows = LR.build_sequences(ev, inc, proxies, pool_q, key, args, control_tokens,
                                                   tcfg["eval"]["dev_batch"], gans_path)
        aseqs, a_rec, atitles = AN.build_anchor(tok, ARMS[a]["anchor"], args.anchor_tokens)
        vids, vprov = AN.val_windows(tok, args.val_windows, L_)
        ttl = AN.test_titles(tok, GE.DEFAULTS["ppl_windows"] * GE.DEFAULTS["ppl_window_len"])
        tchk = AN.titles_check(atitles, vprov["titles"], ttl)
        arec["anchor"], arec["validation_windows"], arec["titles_check"] = a_rec, vprov, tchk
        if not tchk["disjoint"]:
            raise RuntimeError(f"anchor / validation / test articles overlap: {json.dumps(tchk)[:600]}")
        off = 0
        for x in aseqs:
            x["off"] = off
            off += x["n"]
        arows = off
        rows_C, rows_F, srec = ANL.strata(aseqs, kind)
        nC, nF = len(rows_C), len(rows_F)
        repro = (r0 * nC / arows, r0 * nF / arows)
        srec.update(lambda_cont_grid=lc_grid, lambda_fmt_grid=fgrid, repro_uniform_lambda0=r0,
                    repro_lambda_cont=repro[0], repro_lambda_fmt=repro[1],
                    mapping="uniform l0 <=> lambda_cont = l0 |C| / n, lambda_fmt = l0 |F| / n (n = anchor rows)")
        arec["strata"] = srec
        log(f"{a}: strata {kind}: |C| {nC}, |F| {nF} (F_in {srec['F_in']}, F_tgt {srec['F_tgt']}, both {srec['F_both']}); "
            f"repro point (uniform l0 {r0:g}) = ({repro[0]!r}, {repro[1]!r})")
        widths = {"attn_in": int(ev.layers[0].self_attn.q_proj.weight.shape[1]),
                  "o_in": int(ev.layers[0].self_attn.o_proj.weight.shape[1]),
                  "mlp_in": int(ev.layers[0].mlp.gate_proj.weight.shape[1]),
                  "down_in": int(ev.layers[0].mlp.down_proj.weight.shape[1])}
        cache_gib = n_rows * sum(widths.values()) * 2 / 2**30
        if cache_gib > LORA_CACHE_GIB:
            raise RuntimeError(f"one layer's cached inputs need {cache_gib:.2f} GiB > {LORA_CACHE_GIB}")
        mods = {(name, l): mod for name, l, mod in BL.lora_modules(ev.layers)}
        pad = ev.nt.tokenizer.pad_token_id
        pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
        batches = R.act_batches(seqs, args.act_batch_tokens)
        abatches = R.act_batches(aseqs, args.act_batch_tokens)
        by_rule = {x["rule"] for x in inc}

        def rows_of(xs):
            return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
                torch.zeros(0, dtype=torch.long, device=dev)
        groups = []
        for k in rules:
            r_ = rows_of([x for x in seqs if x["group"] == k])
            groups.append({"name": k, "rule": k, "rows": r_, "w": 1.0 / max(1, r_.numel())})
        cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (by_rule | {"pool"})])
        groups.append({"name": "controls", "rule": None, "rows": cr, "w": 1.0 / max(1, cr.numel())})
        adapters = {x["rule"]: {"weights": x["weights"], "scale": x["scale"]} for x in inc}
        sess0 = R_[rules[0]]["sess"]
        inc[0]["sess"]._ev_weights([])
        if BL._HOOKS["ev"] or LM.DENSE.on is not None or getattr(ev, "_gate_layers", set()):
            raise RuntimeError("the evaluation target is not at its original weights before the capture")
        vbase = AN.val_ppl(ev.nt, vids, args.val_windows, L_, count)
        rF = torch.tensor(rows_F, dtype=torch.long, device=dev)
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
        G0s, Gts, XFs, RHS, Hs, HA = {}, {}, {}, {}, None, None
        atok = 0
        tr_ratio = {name: [] for name, _, _ in LR.INPUTS}
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            Hs = {name: torch.empty(n_rows, widths[name], dtype=torch.bfloat16, device=dev) for name, _, _ in LR.INPUTS}
            HA = {name: torch.empty(arows, widths[name], dtype=torch.bfloat16, device=dev) for name, _, _ in LR.INPUTS}
            for l in range(len(ev.layers)):
                ml = {nm: mods[(nm, l)] for nm in BL.TARGETS}
                ntok, _ = LR.capture4(ev, ml, seqs, batches, Hs, pad)
                models._count(int(round(ntok * (l + 1) / len(ev.layers))), 0)
                ntok_a, _ = LR.capture4(ev, ml, aseqs, abatches, HA, pad)
                c_ = int(round(ntok_a * (l + 1) / len(ev.layers)))
                models._count(c_, 0)
                atok += c_
                for name, _, ms in LR.INPUTS:
                    G0, rhs = ANL.gram_and_rhs(Hs[name], groups, ms, l, adapters, args.chunk)
                    G0s[(name, l)] = G0.to("cpu")
                    RHS[(name, l)] = {m: v.to("cpu") for m, v in rhs.items()}
                    del G0, rhs
                    Gt = ANL.anchor_gram(HA[name], arows, args.chunk)     # the uniform G_text, exactly as lora2rm_awc*
                    Gts[(name, l)] = Gt.float().to("cpu")
                    XF = HA[name].index_select(0, rF)
                    XFs[(name, l)] = XF.to("cpu")
                    trF = float(XF.double().pow(2).sum()) / nF
                    trC = (arows * float(Gt.diagonal().sum()) - nF * trF) / nC
                    tr_ratio[name].append(trF / max(trC, 1e-300))
                    del Gt, XF
                torch.cuda.empty_cache()
                tick(f"{a} layer {l}")
            for name in list(Hs):
                del Hs[name], HA[name]
            torch.cuda.empty_cache()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32[0]
            torch.set_float32_matmul_precision(tf32[1])
            Hs = HA = None
            torch.cuda.empty_cache()
        merge_tokens = tokens_now() - tok_m
        srec["trace_F_over_trace_C"] = {name: {"by_layer": [rnd(x, 4) for x in v], "mean": rnd(mean(v), 4)}
                                        for name, v in tr_ratio.items()}

        def solve_point(lc, lf):
            """the dense set of one point (TF32 off, as the capture); counts solves and jitter"""
            tf = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
            Dr, jit_ = {}, 0
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.set_float32_matmul_precision("highest")
                for (name, l), G0 in G0s.items():
                    ms = next(x[2] for x in LR.INPUTS if x[0] == name)
                    Dl, rec_ = ANL.solve_strat(G0, Gts[(name, l)], XFs[(name, l)], RHS[(name, l)], ms, l, lc, lf, nC, R.cholesky, dev)
                    Dr.update(Dl)
                    jit_ += int(rec_["jitter"] > 0)
                    del Dl
            finally:
                torch.backends.cuda.matmul.allow_tf32 = tf[0]
                torch.set_float32_matmul_precision(tf[1])
                torch.cuda.empty_cache()
            if len(Dr) != len(mods):
                raise RuntimeError(f"{len(Dr)} merged modules != {len(mods)} LoRA modules")
            return Dr, jit_
        rows_all = sum(int(g["rows"].numel()) for g in groups)
        rows_rule = sum(int(g["rows"].numel()) for g in groups if g["rule"] is not None)
        rk = int(next(iter(inc[0]["weights"].values()))[0].shape[0])
        n_l = len(ev.layers)
        o_dim = {nm: int(mods[(nm, 0)].weight.shape[0]) for nm in BL.TARGETS}
        i_dim = {nm: int(mods[(nm, 0)].weight.shape[1]) for nm in BL.TARGETS}
        g_rules = n_l * sum(2 * rows_all * widths[name] ** 2 for name, _, _ in LR.INPUTS)
        g_c = n_l * sum(2 * arows * widths[name] ** 2 for name, _, _ in LR.INPUTS)   # G_text (all anchor rows)
        g_f_one = n_l * sum(2 * nF * widths[name] ** 2 for name, _, _ in LR.INPUTS)
        rhs_f = n_l * sum(4 * rows_rule * i_dim[m] * rk + len(inc) * 2 * i_dim[m] * rk * o_dim[m] for m in BL.TARGETS)
        solve_one = n_l * (sum(widths[name] ** 3 // 3 for name, _, _ in LR.INPUTS) + sum(2 * i_dim[m] ** 2 * o_dim[m] for m in BL.TARGETS))
        arec["regmean"] = {"ridge": ANL.RIDGE, "ridge_reference": "0.01 tr(G0)/d at every point",
                           "gram": "float64 (G0; G_text = the uniform anchor Gram, float64 sums kept float32 as in lora2rm_awc*; "
                                   "G_F rebuilt in float64 from the bf16 F rows at each solve; G_C = (n G_text - |F| G_F) / |C|, "
                                   "rm_anchor_lora.strat_coeffs)",
                           "questions_from": "the v9 sessions of the same pairs (regmean_check.select_data), answers by each "
                                             "rule's LoRA expert (lora2rm's)",
                           "data_sessions": {k: data_recs[k]["entry"] for k in rules},
                           "rows_by_group": {g["name"]: int(g["rows"].numel()) for g in groups}, "rows_total": n_rows,
                           "anchor_rows": arows, "pool_controls": pool_rec, "sequences": seq_rec,
                           "cache_gib_per_layer": round(cache_gib, 3), "capture_seconds": round(time.time() - t1, 1)}
        log(f"{a}: captures and Grams {arec['regmean']['capture_seconds']} s; trace(G_F)/trace(G_C) mean down_in "
            f"{srec['trace_F_over_trace_C']['down_in']['mean']}")
        write_out(True)

        # ---- the unedited off-wiki pass
        sess0._ev_weights([])
        if BL._HOOKS["ev"] or LM.DENSE.on is not None or not LM.DENSE.restored():
            raise RuntimeError("the evaluation target is not at its original weights before the off-wiki pass")
        t1, tk = time.time(), tokens_now()
        data = OE.OODData(ev.nt.tokenizer, OE.settings_of())
        fp = OE.sha(json.dumps({"scorer": OE.SCORER, "settings": data.settings, "data": data.fingerprint(),
                                "model": [C.TARGET_ID, C.TARGET_REVISION]}, sort_keys=True))
        cnt = (lambda n: prog.tokens(n, 0))
        bm = OE.measure(ev.nt, data, install=lambda: None, uninstall=lambda: None, count=cnt)
        bcalls = bm.pop("_calls")
        nc = OE.null_check(bm)
        wb = bm["wiki"]["all"]["ppl_base"]
        wreg = {"ppl": wb, "expected": OE.EXPECT_WIKI_PPL, "general_eval_base": base["ppl"]["ppl"],
                "ok": abs(wb - OE.EXPECT_WIKI_PPL) <= 1e-9 * OE.EXPECT_WIKI_PPL and abs(wb - base["ppl"]["ppl"]) <= 1e-9 * wb}
        if not nc["ok"] or not wreg["ok"]:
            errors += 1
            warnings.append(f"{a}: unedited off-wiki pass: null check {nc['ok']}, wiki regression {wreg}")
        GE.write_json_atomic(out / "ood_base.json", {
            "tool": OE.TOOL, "scorer": OE.SCORER, "fingerprint": fp, "created_at": C.now_kst(), "device": device,
            "settings": data.settings, "data": data.prov, "role_rule": OE.ROLE_RULE, "measure": bm,
            "headline": OE.headline(bm), "null_check": nc, "wiki_regression": wreg, "forward_tokens": bcalls["forward_tokens"]})
        arec["ood_base"] = {"file": "ood_base.json", "fingerprint": fp, "data_fingerprint": data.fingerprint(),
                            "ids_sha256": {d_: p_["ids_sha256"] for d_, p_ in data.prov.items()}, "settings": data.settings,
                            "headline": OE.headline(bm), "null_check": nc, "wiki_regression": wreg,
                            "forward_tokens": bcalls["forward_tokens"], "tokens_counted": tokens_now() - tk,
                            "seconds": round(time.time() - t1, 1)}
        log(f"{a}: unedited off-wiki pass {arec['ood_base']['seconds']} s, null check {nc['ok']}, wiki {wb!r}")
        arec["grid"] = {}
        arec["grid_protocol"] = (
            "points in order plain (0, 0), repro (uniform l0 equivalent), then lambda_fmt ascending at lambda_cont = "
            "--strat-cont; each solved once; grid points: stacked test per rule -> DENSE install -> validation ppl -> MMLU + "
            "wiki test -> bf16 snapshot -> DENSE cleared -> ood_eval.measure (copy install) -> restore check; plain: install -> "
            "validation -> MMLU + wiki test -> restore; repro: as plain + ood_eval.measure, no grading")
        write_out(True)
        points = [("plain", 0.0, 0.0, False, False), ("repro", repro[0], repro[1], False, True)] + \
            [(f"f{lf:g}", lc_grid, lf, True, True) for lf in fgrid]
        n_solves, val_tok, ood_tok, wiki_tok, grade_tok = 0, 0, 0, 0, 0
        for pname, lc, lf, grade, do_ood in points:
            t1, tk = time.time(), tokens_now()
            D, jit_ = solve_point(lc, lf)
            n_solves += 1
            c2 = ANL.delta_checksum(D)
            at_, af_ = ANL.strat_coeffs(lc, lf, nC, nF)
            g = {"point": pname, "lambda_cont": lc, "lambda_fmt": lf, "a_text": at_, "a_fmt": af_, "graded": grade, "delta_sumsq": c2,
                 "inputs_with_jitter": jit_, "solve_seconds": round(time.time() - t1, 1), "stacked": {}}
            if jit_:
                warnings.append(f"{a} {pname}: {jit_} inputs needed Cholesky jitter")
            ents = [{"edit_id": f"{a}:{pname}:{args.bundle}:N{len(rules)}", "k": None, "dense": D, "scale": 1.0}]
            tag = f"{a}_{pname}"
            if grade:
                tg = tokens_now()
                for pos, k in enumerate(rules):
                    s = R_[k]
                    t2 = time.time()
                    try:
                        if s.get("solo_test_m") is None:
                            raise RuntimeError("no solo test grading for this rule")
                        t = R.test_eval(s["sess"], ents)
                        row = R.test_row(f"{tag}_stacked", pos, s, t, time.time() - t2, None)
                        row.update(rule=k, arm=a, role="grid", point=pname, lambda_cont=lc, lambda_fmt=lf)
                        S.append_jsonl(ans_path, {"arm": a, "point": pname, "rule": k, "example_outputs": t.get("example_outputs"),
                                                  "test_target_outputs": t.get("test_target_outputs")})
                    except Exception as ex:                            # noqa: BLE001
                        errors += 1
                        row = {"variant": f"{tag}_stacked", "arm": a, "role": "grid", "point": pname, "lambda_cont": lc,
                               "lambda_fmt": lf, "rule": k, "error": f"{type(ex).__name__}: {ex}",
                               "traceback": traceback.format_exc()[-2000:]}
                        log(f"{a} {pname} {k} stacked FAILED: {row['error']}")
                    rows.append(row)
                    g["stacked"][k] = {x: row.get(x) for x in ("test_reward", "retention_test", "retention_test_vs_recorded",
                                                                "general_kept", "general_kept_change", "target_success")}
                    S.append_jsonl(test_path, row)
                    tick(f"{a} {pname} stacked {k}")
                grade_tok += tokens_now() - tg
            edited, pinned = {}, True
            try:
                sess0._ev_weights(ents)                                # the DENSE write (lora2rm's path)
                changed = sorted(GE.weight_change(ev))
                hook_layers = sorted(getattr(ev, "_gate_layers", set()))
                dense_on = LM.DENSE.on
                g["install"] = {"lora_hooks": len(BL._HOOKS["ev"]), "lora_modules": len(LM.DENSE.mods), "dense_on": dense_on,
                                "down_proj_layers_changed": changed, "gate_hook_layers": hook_layers,
                                "ok": (not BL._HOOKS["ev"] and dense_on is not None and len(changed) == len(ev.down)
                                       and not hook_layers)}
                if not g["install"]["ok"]:
                    errors += 1
                    warnings.append(f"{a} {pname}: install check failed {json.dumps(g['install'])[:400]}")
                tv = tokens_now()
                vp = AN.val_ppl(ev.nt, vids, args.val_windows, L_, count)
                val_tok += tokens_now() - tv
                g["validation"] = {"val_ppl": vp["ppl"], "val_ppl_pct": 100.0 * (vp["ppl"] / vbase["ppl"] - 1.0),
                                   "window_nll": vp["window_nll"]}
                tw = tokens_now()
                post = {"mmlu": ctx.eval_mmlu(), "ppl": ctx.eval_ppl()}
                wiki_tok += tokens_now() - tw
                cmp = GE.compare(base, post)
                g["general"] = {"mmlu_acc": post["mmlu"]["acc"], "mmlu_correct": post["mmlu"]["n_correct"],
                                "ppl": post["ppl"]["ppl"], "window_nll": post["ppl"].get("window_nll"),
                                **{x: (rnd(v, 6) if isinstance(v, float) else v) for x, v in cmp.items()}}
                if do_ood:
                    with torch.no_grad():
                        for name, l, mod in LM.DENSE.mods:
                            w = mod.weight.detach()
                            try:
                                h = torch.empty(w.shape, dtype=w.dtype, pin_memory=True) if pinned else None
                            except RuntimeError:
                                pinned, h = False, None
                            if h is None:
                                h = torch.empty(w.shape, dtype=w.dtype)
                            h.copy_(w)
                            edited[(name, l)] = h
                    torch.cuda.synchronize()
                sess0._ev_weights([])                                  # DENSE cleared: the original weights back
                ents = D = None
                if not LM.DENSE.restored():
                    raise RuntimeError("DENSE did not restore the original weights")
                if do_ood:

                    def install():
                        with torch.no_grad():
                            for name, l, mod in LM.DENSE.mods:
                                mod.weight.data.copy_(edited[(name, l)], non_blocking=pinned)
                        ev.nt.invalidate_cache()

                    def uninstall():
                        with torch.no_grad():
                            for name, l, mod in LM.DENSE.mods:
                                mod.weight.data.copy_(LM.DENSE.backup[(name, l)])
                        ev.nt.invalidate_cache()
                    to = tokens_now()
                    tm = time.time()
                    m = OE.measure(ev.nt, data, install, uninstall, count=cnt)
                    calls = m.pop("_calls")
                    ood_tok += calls["forward_tokens"]
                    brep = OE.base_reproduced({"measure": bm}, m)
                    sums = {d_: v["sum_checks"]["by_target"]["ok"] and v["sum_checks"]["by_input"]["ok"]
                            for d_, v in m.items() if "sum_checks" in v}
                    we = m["wiki"]["all"]["ppl_edit"]
                    wq = {"ood_wiki_ppl": we, "general_eval_wiki_ppl": post["ppl"]["ppl"],
                          "rel_diff": abs(we - post["ppl"]["ppl"]) / post["ppl"]["ppl"],
                          "ok": abs(we - post["ppl"]["ppl"]) <= 1e-9 * post["ppl"]["ppl"],
                          "role": "ties the copy install of the measurement to the DENSE install of general_eval"}
                    kl_pos = all((m[d_]["all"].get("kl_mean") or 0) > 0 for d_ in OE.DOMAINS if d_ in m)
                    bad = [x for x, ok in (("base_reproduced", brep["ok"]), ("chat_sums", all(sums.values())),
                                           ("wiki_ppl_equal", wq["ok"]), ("edit_changes_every_domain", kl_pos)) if not ok]
                    if bad:
                        errors += 1
                        warnings.append(f"{a} {pname}: off-wiki checks failed {bad}")
                    fname = f"ood_{pname}.json"
                    GE.write_json_atomic(out / fname, {"tool": OE.TOOL, "scorer": OE.SCORER, "created_at": C.now_kst(),
                                                       "device": device, "arm": a, "point": pname, "lambda_cont": lc,
                                                       "lambda_fmt": lf, "fingerprint": fp, "headline": OE.headline(m),
                                                       "measure": m, "role_rule": OE.ROLE_RULE})
                    g["ood"] = {"file": fname, "headline": OE.headline(m),
                                "sanity": {"base_reproduced": brep, "chat_sums_ok": sums, "wiki_vs_general_eval": wq,
                                           "kl_positive_every_domain": kl_pos, "pinned_copy": pinned},
                                "forward_tokens": calls["forward_tokens"], "tokens_counted": tokens_now() - to,
                                "flops_lm": 2 * LM_PARAMS_TOTAL * calls["forward_tokens"], "seconds": round(time.time() - tm, 1)}
                    edited = None
                rc = GE.restore_check(ctx, probe0)
                rc["lora_hooks_removed"] = not BL._HOOKS["ev"]
                rc["dense_restored"] = LM.DENSE.restored()
                rc["ok"] = bool(rc["ok"] and rc["lora_hooks_removed"] and rc["dense_restored"])
                g["restore"] = rc
                if not rc["ok"]:
                    errors += 1
                    warnings.append(f"{a} {pname}: restore check failed (weights / hooks / probe): stopped")
                    arec["grid"][pname] = g
                    write_out(False)
                    return 2
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                warnings.append(f"{a} {pname}: failed: {type(ex).__name__}: {ex}")
                log(f"{a} {pname} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
                edited = ents = D = None
                BL.remove_hooks(models, ("ev",))
                LM.DENSE.clear()
                with torch.no_grad():
                    for name, l, mod in LM.DENSE.mods:
                        if LM.DENSE.backup is not None:
                            mod.weight.data.copy_(LM.DENSE.backup[(name, l)])
                ev.set_stack([])
                arec["grid"][pname] = g
                write_out(False)
                return 1
            if grade:
                st_rows = [x for x in rows if x.get("arm") == a and x.get("role") == "grid" and x.get("point") == pname
                           and "error" not in x]
                ret = [x.get("retention_test") for x in st_rows if x.get("retention_test") is not None]
                raw = [x.get("test_reward") for x in st_rows]
                g["summary"] = {"n_rules": len(rules), "n_graded": len(st_rows), "n_with_solo_test": len(ret),
                                "rules_solo_test_zero": [x["rule"] for x in st_rows if x.get("retention_test") is None],
                                "retention_test_mean": rnd(mean(ret)), "retention_test_min": rnd(min(ret)) if ret else None,
                                "test_reward_mean": rnd(mean(raw)), "test_reward_mean_unrounded": mean(raw),
                                "general_kept_mean": rnd(mean([x.get("general_kept") for x in st_rows])),
                                "mmlu_points": rnd(g["general"].get("mmlu_points"), 2), "ppl_pct": rnd(g["general"].get("ppl_pct"), 3),
                                "val_ppl_pct": rnd(g["validation"]["val_ppl_pct"], 3),
                                "solo_test_match_record": sum(1 for k in rules if (R_[k].get("test_reproduction") or {}).get("match")),
                                "solo_test_within_one_item": sum(1 for k in rules if (R_[k].get("test_reproduction") or {}).get("within_one_item"))}
            g["tokens_counted"] = tokens_now() - tk
            g["seconds"] = round(time.time() - t1, 1)
            g["max_memory_allocated_gib"] = R.mem_now()
            arec["grid"][pname] = g
            msg = (f"{a} {pname} (lc {lc!r}, lf {lf!r}): validation {g['validation']['val_ppl_pct']:+.4f} %, wiki test ppl "
                   f"{g['general'].get('ppl_pct')} %, MMLU {g['general'].get('mmlu_points')} points")
            if grade:
                msg += f", stacked test {g['summary']['test_reward_mean']} (retention {g['summary']['retention_test_mean']})"
            if do_ood:
                hl = g["ood"]["headline"]
                cg = hl["chat"]["chat_groups"]["by_target"]
                msg += (f"; KL wiki {hl['wiki']['kl_mean']:.4f} code {hl['code']['kl_mean']:.4f} math {hl['math']['kl_mean']:.4f} "
                        f"chat {hl['chat']['kl_mean']:.4f}; chat ppl {hl['chat']['ppl_pct']:+.2f} %, format KL "
                        f"{cg['format']['kl_mean']:.4f} / content KL {cg['content']['kl_mean']:.4f}")
            log(msg + f"; {g['seconds']} s; restore ok; {R.mem_now()} GiB")
            tick(f"{a} {pname}")
            write_out(True)
        G0s = Gts = XFs = RHS = None
        n_f = sum(1 for p in points if ANL.strat_coeffs(p[1], p[2], nC, nF)[1] != 0)   # solves that built G_F
        flops_extra["gram"] += g_rules + g_c + g_f_one * n_f
        flops_extra["rhs"] += rhs_f
        flops_extra["solve"] += solve_one * n_solves
        build = g_rules + g_c + rhs_f + solve_one * n_solves + g_f_one * n_f
        tok_all = tokens_now() - tok_a0
        arec["merge_flops"] = {
            "lm_params": LM_PARAMS_TOTAL, "merge_tokens": merge_tokens, "anchor_tokens_forwarded": atok, "anchor_tokens": arows,
            "forward_lm": 2 * LM_PARAMS_TOTAL * merge_tokens, "gram_rules_controls": g_rules, "gram_text": g_c,
            "gram_F_per_solve": g_f_one, "rhs": rhs_f, "solve_one_point": solve_one, "points_solved": n_solves,
            "one_point": 2 * LM_PARAMS_TOTAL * merge_tokens + g_rules + g_c + rhs_f + solve_one + g_f_one,
            "as_run": 2 * LM_PARAMS_TOTAL * merge_tokens + build,
            "formula": "forward_lm = 2 x LM_PARAMS_TOTAL (the active target's lm_params_total) x merge tokens (LoRA expert / control answers, the four-input captures of "
                       "rules + controls and of the anchor, each up to the layer it stops at); Gram = per layer and input 2 rows "
                       "d^2 (rules + controls once, the whole anchor (G_text) once, F once per solve with a_fmt != 0); rhs as lora2rm; solve = per "
                       "input d^3/3 + per module 2 d_in^2 d_out, once per point"}
        arec["flops_lm"] = {
            "lm_params": LM_PARAMS_TOTAL, "tokens_counted_in_arm": tok_all,
            "merge_forward": 2 * LM_PARAMS_TOTAL * merge_tokens, "validation_forward": 2 * LM_PARAMS_TOTAL * val_tok,
            "grading_forward": 2 * LM_PARAMS_TOTAL * grade_tok, "general_forward": 2 * LM_PARAMS_TOTAL * wiki_tok,
            "ood_forward": 2 * LM_PARAMS_TOTAL * (ood_tok + arec["ood_base"]["forward_tokens"]),
            "other_forward_probes": 2 * LM_PARAMS_TOTAL * (tok_all - merge_tokens - val_tok - grade_tok - wiki_tok - ood_tok
                                                          - arec["ood_base"]["forward_tokens"]),
            "build_gram_rhs_solves": build, "total": 2 * LM_PARAMS_TOTAL * tok_all + build,
            "per_point_measurement": 2 * LM_PARAMS_TOTAL * ((arec["grid"].get("repro") or {}).get("ood") or {}).get("forward_tokens", 0),
            "formula": "forward = 2 x LM_PARAMS_TOTAL (the active target's lm_params_total) (language model only) x tokens counted in this arm (LoRA expert / control "
                       "answers and captures, anchor captures, validation windows (base + per point), stacked test grading, "
                       "MMLU + wiki test windows, ood_eval unedited + edited forwards, probes); build = Gram (rules + controls, "
                       "G_text, F per solve) + rhs + one solve per point (d^3/3 + 2 d_in^2 d_out per input / module). The solo test "
                       "grading before the arm is not included (it is in result.json flops, the all-parameter basis)"}
        arec["validation_base"] = vbase
        arec["stack"] = {"n_entries": 1, "n_layer_edits": 0, "n_gated_layer_edits": 0, "lora": True}
        arec["max_memory_allocated_gib"] = R.mem_now()
        arec["seconds"] = round(time.time() - t_a, 1)
        return 0

    def exp_rank1_arm(a, R_, arec):
        """1.1-rmanchor B + C (registered 12-05 09:41), rank-1: v9regmean's data, answers, groups and captures (regmean_check
        .select_data / build_sequences, the groups of rm_anchor.regmean_anchor_bundle), per edited layer the l0 = 0 merge by
        regmean_check.merge_layer exactly as v9regmean (saved rmaexp_l0.npz: its sha256 must equal the RMA run's
        rmanchor_l0.npz), the awc anchor's G_text by rm_anchor.text_gram (as the anchor runs), then per rule: B exposure
        numerator tr(Delta_i G_text Delta_i^T) and denominator tr(Delta_i G_i Delta_i^T), the top-k eigen-subspace shares of
        G_text, and C residual tr((Delta* - Delta_i) G_i (Delta* - Delta_i)^T) / the same denominator. No test grading."""
        t_a = time.time()
        tok = ev.nt.tokenizer
        aseqs, a_rec, _ = AN.build_anchor(tok, ARMS[a]["anchor"], args.anchor_tokens)
        arec["anchor"] = {k: v for k, v in a_rec.items() if k in ("kind", "text", "tokens", "n_sequences", "n_tokens", "ids_sha256")}
        union = sorted([R_[k] for k in rules], key=lambda s: (str(s["task"]), int(s["episode"]), s["session_id"]))
        inc = [R_[k] for k in rules]
        primary = R.parse_variants(args.primary)[0]
        key, pool_q, pool_rec = R.select_data(union, args, oc)
        seqs, seq_rec, n_rows = R.build_sequences(ev, union, pool_q, key, args, control_tokens, tcfg["eval"]["dev_batch"], gans_path)
        d_mlp = int(ev.down[0].weight.shape[1])
        if n_rows * d_mlp * 2 / 2**30 > args.max_cache_gib:
            raise RuntimeError("one layer's cached inputs exceed --max-cache-gib")
        pad = ev.nt.tokenizer.pad_token_id
        pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
        batches, abatches = R.act_batches(seqs, args.act_batch_tokens), R.act_batches(aseqs, args.act_batch_tokens)
        pos0 = torch.zeros(n_rows, dtype=torch.bool, device=dev)
        pos0[torch.tensor([x["off"] for x in seqs], dtype=torch.long, device=dev)] = True

        def rows_of(xs):
            return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
                torch.zeros(0, dtype=torch.long, device=dev)
        ids = {s["session_id"] for s in inc}
        groups = []
        for s in inc:
            r_ = rows_of([x for x in seqs if x["group"] == s["session_id"]])
            groups.append({"name": s["session_id"], "rule": s["session_id"], "rows": r_,
                           "w": (1.0 / max(1, r_.numel())) if args.gram_weight == "mean" else 1.0})
        cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (ids | {"pool"})])
        groups.append({"name": "controls", "rule": None, "rows": cr,
                       "w": args.ctrl_weight * ((1.0 / max(1, cr.numel())) if args.gram_weight == "mean" else 1.0)})
        edit_of = {(s["session_id"], i): {e["layer"]: e for e in edits} for s in union for i, (edits, _) in enumerate(s["stack"])}
        layers = sorted({e["layer"] for s in union for edits, _ in s["stack"] for e in edits})
        rule_of = {s["session_id"]: k for k, s in zip(rules, inc)}
        acc = {sid: {"num_text": 0.0, "den": 0.0, "res_num": 0.0, "frob": 0.0, **{f"top{k}": 0.0 for k in EX.TOPK}} for sid in ids}
        store, H = {}, torch.empty(n_rows, d_mlp, dtype=torch.bfloat16, device=dev)
        nm, atok_all = primary["name"], 0
        try:
            ev.set_stack([])
            for l in layers:
                ntok = R.capture(ev, l, seqs, batches, H, pad)
                models._count(int(round(ntok * (l + 1) / len(ev.down))), 0)
                ents = [{"rule": s["session_id"], "i": i, "u": edit_of[(s["session_id"], i)][l]["u"],
                         "v": edit_of[(s["session_id"], i)][l]["v"], "s": scale}
                        for s in inc for i, (_, scale) in enumerate(s["stack"]) if l in edit_of[(s["session_id"], i)]]
                if not ents:
                    continue
                V, vt, _, _ = R.merge_layer(H, groups, ents, [primary], pos0, args.chunk, gram=args.gram_mode)   # l0 = 0
                VT = vt[nm]
                for j, e in enumerate(ents):
                    store.setdefault((e["rule"], e["i"]), {})[l] = VT[:, j].detach().cpu().clone()
                Gt, atok = AN.text_gram(ev, l, aseqs, abatches, pad, args.chunk)
                c_ = int(round(atok * (l + 1) / len(ev.down)))
                models._count(c_, 0)
                atok_all += c_
                Qs = EX.eig_top(Gt)
                U = torch.stack([e["u"] for e in ents], 1).to(dev, torch.float32)
                sv = torch.tensor([float(e["s"]) for e in ents], device=dev, dtype=torch.float32)
                for g in groups:
                    if g["rule"] is None:
                        continue
                    own = [j for j, e in enumerate(ents) if e["rule"] == g["rule"]]
                    if not own:
                        continue
                    Wo, Co = V[:, own], U[:, own] * sv[own]
                    Mi, _ = EX.proj_gram(H, g["rows"], Wo, args.chunk)
                    Wc = torch.cat([VT, Wo], 1)
                    Cc = torch.cat([U * sv, -Co], 1)
                    Mc, _ = EX.proj_gram(H, g["rows"], Wc, args.chunk)
                    sh, fro = EX.sub_share_terms(Co, Wo, Qs)
                    x = acc[g["rule"]]
                    x["den"] += EX.quad(Mi, Co)
                    x["num_text"] += EX.quad(Wo.double().T @ Gt @ Wo.double(), Co)
                    x["res_num"] += EX.quad(Mc, Cc)
                    x["frob"] += fro
                    for k_, v_ in sh.items():
                        x[f"top{k_}"] += v_
                del V, vt, VT, Gt, Qs
                torch.cuda.empty_cache()
                tick(f"{a} layer {l}")
        finally:
            del H
            torch.cuda.empty_cache()
        ents_m = R.merged_entries(inc, store, f"{nm}_exp_l0:{args.bundle}")
        R.save_merged(out / "rmaexp_l0.npz", ents_m)
        per = {}
        for sid, x in acc.items():
            per[rule_of[sid]] = {"session_id": sid, "exposure": (x["num_text"] / x["den"]) if x["den"] > 0 else None,
                                 "num_text": x["num_text"], "den_rule": x["den"],
                                 "residual": (x["res_num"] / x["den"]) if x["den"] > 0 else None, "residual_num": x["res_num"],
                                 "top_share": {str(k): (x[f"top{k}"] / x["frob"]) if x["frob"] > 0 else None for k in EX.TOPK}}
        arec["exposure"] = {"per_rule": per, "layers": layers, "anchor_tokens_forwarded": atok_all,
                            "rows_by_group": {g["name"]: int(g["rows"].numel()) for g in groups}, "pool_controls": pool_rec,
                            "sequences": seq_rec,
                            "form": "Delta_i = sum over rule i's entries s u v^T (stored v) per layer; e = sum_l tr(Delta G_text "
                                    "Delta^T) / sum_l tr(Delta G_i Delta^T), G = rows' X^T X / rows; residual (C) = sum_l tr((Delta* - "
                                    "Delta_i) G_i (.)^T) / the same denominator, Delta* = every merged entry with vt (l0 = 0, "
                                    "merge_layer as v9regmean); top-k share = sum_l ||Delta Q_k||^2 / sum_l ||Delta||_F^2, Q_k the "
                                    "top-k eigenvectors of G_text"}
        arec["saved"] = {"l0": {"file": "rmaexp_l0.npz", "sha256": C.sha256_file(out / "rmaexp_l0.npz")}}
        arec["seconds"] = round(time.time() - t_a, 1)
        log(f"{a}: exposure / residual for {len(per)} rules over {len(layers)} layers in {arec['seconds']} s")
        return 0

    def exp_lora_arm(a, R_, arec):
        """1.1-rmanchor B, LoRA: lora2rm's data, answers, groups and four-input captures (as lora2rm_awc), the awc anchor's
        G_text per layer and input (rm_anchor_lora.anchor_gram, as lora2rm_awc), then per rule and module Delta = scale B A:
        exposure numerator / denominator and the top-k eigen-subspace shares, summed over layers and modules. No grading."""
        t_a = time.time()
        tok = ev.nt.tokenizer
        inc = sorted([R_[k] for k in rules], key=lambda x: (str(x["task"]), int(x["episode"]), data_recs[x["rule"]]["session_id"]))
        proxies = [{"session_id": data_recs[x["rule"]]["session_id"], "result": data_recs[x["rule"]]["result"], "sess": x["sess"]}
                   for x in inc]
        key, pool_q, pool_rec = R.select_data(proxies, args, oc)
        seqs, seq_rec, n_rows = LR.build_sequences(ev, inc, proxies, pool_q, key, args, control_tokens,
                                                   tcfg["eval"]["dev_batch"], gans_path)
        aseqs, a_rec, _ = AN.build_anchor(tok, ARMS[a]["anchor"], args.anchor_tokens)
        arec["anchor"] = {k: v for k, v in a_rec.items() if k in ("kind", "text", "tokens", "n_sequences", "n_tokens", "ids_sha256")}
        off = 0
        for x in aseqs:
            x["off"] = off
            off += x["n"]
        arows = off
        widths = {"attn_in": int(ev.layers[0].self_attn.q_proj.weight.shape[1]),
                  "o_in": int(ev.layers[0].self_attn.o_proj.weight.shape[1]),
                  "mlp_in": int(ev.layers[0].mlp.gate_proj.weight.shape[1]),
                  "down_in": int(ev.layers[0].mlp.down_proj.weight.shape[1])}
        if n_rows * sum(widths.values()) * 2 / 2**30 > LORA_CACHE_GIB:
            raise RuntimeError("one layer's cached inputs exceed the LoRA cache limit")
        mods = {(name, l): mod for name, l, mod in BL.lora_modules(ev.layers)}
        pad = ev.nt.tokenizer.pad_token_id
        pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
        batches, abatches = R.act_batches(seqs, args.act_batch_tokens), R.act_batches(aseqs, args.act_batch_tokens)

        def rows_of(xs):
            return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
                torch.zeros(0, dtype=torch.long, device=dev)
        rrows = {k: rows_of([x for x in seqs if x["group"] == k]) for k in rules}
        adapters = {x["rule"]: {"weights": x["weights"], "scale": x["scale"]} for x in inc}
        inc[0]["sess"]._ev_weights([])
        if BL._HOOKS["ev"] or LM.DENSE.on is not None or getattr(ev, "_gate_layers", set()):
            raise RuntimeError("the evaluation target is not at its original weights before the capture")
        acc = {k: {"num_text": 0.0, "den": 0.0, "frob": 0.0, "by_input": {n_: {"num_text": 0.0, "den": 0.0} for n_, _, _ in LR.INPUTS},
                   **{f"top{q}": 0.0 for q in EX.TOPK}} for k in rules}
        atok, Hs, HA = 0, None, None
        try:
            Hs = {name: torch.empty(n_rows, widths[name], dtype=torch.bfloat16, device=dev) for name, _, _ in LR.INPUTS}
            HA = {name: torch.empty(arows, widths[name], dtype=torch.bfloat16, device=dev) for name, _, _ in LR.INPUTS}
            for l in range(len(ev.layers)):
                ml = {nm_: mods[(nm_, l)] for nm_ in BL.TARGETS}
                ntok, _ = LR.capture4(ev, ml, seqs, batches, Hs, pad)
                models._count(int(round(ntok * (l + 1) / len(ev.layers))), 0)
                ntok_a, _ = LR.capture4(ev, ml, aseqs, abatches, HA, pad)
                c_ = int(round(ntok_a * (l + 1) / len(ev.layers)))
                models._count(c_, 0)
                atok += c_
                for name, _, ms in LR.INPUTS:
                    Gt = ANL.anchor_gram(HA[name], arows, args.chunk)
                    Qs = EX.eig_top(Gt)
                    for k in rules:
                        ad = adapters[k]
                        for m in ms:
                            Am, Bm = ad["weights"][(m, l)]
                            W = Am.to(dev, torch.float32).T.contiguous()
                            Cm = Bm.to(dev, torch.float32) * float(ad["scale"])
                            Mi, _ = EX.proj_gram(Hs[name], rrows[k], W, args.chunk)
                            dn, nt = EX.quad(Mi, Cm), EX.quad(W.double().T @ Gt @ W.double(), Cm)
                            sh, fro = EX.sub_share_terms(Cm, W, Qs)
                            x = acc[k]
                            x["den"] += dn
                            x["num_text"] += nt
                            x["by_input"][name]["den"] += dn
                            x["by_input"][name]["num_text"] += nt
                            x["frob"] += fro
                            for q, v_ in sh.items():
                                x[f"top{q}"] += v_
                    del Gt, Qs
                torch.cuda.empty_cache()
                tick(f"{a} layer {l}")
        finally:
            del Hs, HA
            torch.cuda.empty_cache()
        per = {k: {"exposure": (x["num_text"] / x["den"]) if x["den"] > 0 else None, "num_text": x["num_text"], "den_rule": x["den"],
                   "by_input": {n_: dict(v, exposure=(v["num_text"] / v["den"]) if v["den"] > 0 else None)
                                for n_, v in x["by_input"].items()},
                   "top_share": {str(q): (x[f"top{q}"] / x["frob"]) if x["frob"] > 0 else None for q in EX.TOPK},
                   "rows_rule": int(rrows[k].numel())} for k, x in acc.items()}
        arec["exposure"] = {"per_rule": per, "anchor_tokens_forwarded": atok, "anchor_rows": arows, "rows_total": n_rows,
                            "pool_controls": pool_rec, "sequences": seq_rec,
                            "data_sessions": {k: data_recs[k]["entry"] for k in rules},
                            "form": "Delta = scale B A per module (q, k, v on attn_in; o on o_in; gate, up on mlp_in; down on "
                                    "down_in); e = sum over layers and modules tr(Delta G_text Delta^T) / tr(Delta G_i Delta^T), G "
                                    "= rows' X^T X / rows of that module's input (G_i: rule i's lora2rm group rows, G_text: the "
                                    "awc anchor rows); top-k share over G_text's top-k eigenvectors per layer and input"}
        arec["seconds"] = round(time.time() - t_a, 1)
        log(f"{a}: exposure for {len(per)} rules in {arec['seconds']} s")
        return 0

    # ---- per arm: solo test (vs record), the stack, stacked test per rule, general ability, restore
    for a in arms:
        ta = time.time()
        R_ = recs[a]
        tok0 = int(prog.state.get("target_tokens_in") or 0) + int(prog.state.get("target_tokens_out") or 0)
        arec = {"merge": ARMS[a]["merge"], "solo": {}, "stacked": {}}
        arm_rec[a] = arec
        if ARMS[a]["merge"] in ("ood_lora", "regmean_anchor_ood"):     # 1.1-rmanchor E / F: off-wiki per l0, no grading
            try:
                rc_ = lora_ood_arm(a, R_, arec) if ARMS[a]["merge"] == "ood_lora" else anchor_arm(a, R_, arec)
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                warnings.append(f"{a}: the off-wiki arm failed: {type(ex).__name__}: {ex}")
                log(f"{a} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
                if need_l:
                    BL.remove_hooks(models, ("ev",))
                    LM.DENSE.clear()
                ev.set_stack([])
                write_out(False)
                return 1
            timing[a] = round(time.time() - ta, 1)
            memory[f"after_{a}"] = R.mem_now()
            write_out(rc_ == 0)
            if rc_:
                write_out(False)
                return rc_
            continue
        if ARMS[a]["merge"] in ("exp_rank1", "exp_lora"):              # 1.1-rmanchor B / C: diagnostics only, no grading
            try:
                (exp_rank1_arm if ARMS[a]["merge"] == "exp_rank1" else exp_lora_arm)(a, R_, arec)
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                warnings.append(f"{a}: the diagnostic failed: {type(ex).__name__}: {ex}")
                log(f"{a} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
                write_out(False)
                return 1
            timing[a] = round(time.time() - ta, 1)
            memory[f"after_{a}"] = R.mem_now()
            write_out(True)
            continue
        for pos, k in enumerate(rules):
            s = R_[k]
            t1 = time.time()
            try:
                t = R.test_eval(s["sess"], LM.solo_entry(s) if kind_of(a) == "lora" else entries(s))
                s["solo_test_m"] = R.test_metrics(t)
                s["test_reproduction"] = R.compare_test(s["result"], t)
                ic = items_changed(s["test_reproduction"])
                s["test_reproduction"].update(items_changed=ic, within_one_item=(ic is not None and ic <= 1))
                row = R.test_row(f"{a}_solo", pos, s, t, time.time() - t1, None)
                row.update(rule=k, arm=a, role="solo", solo_items_changed=ic, solo_within_one_item=(ic is not None and ic <= 1))
                if not s["test_reproduction"]["match"]:
                    warnings.append(f"{a} {k}: solo test differs from the record ({sorted(s['test_reproduction']['differences'])})")
                log(f"{a} {k}: solo test {rnd(t['test_reward'])} (recorded {rnd(s.get('test_reward'))}"
                    f"{'' if s['test_reproduction']['match'] else ', differs: ' + ','.join(s['test_reproduction']['differences'])})")
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                row = {"variant": f"{a}_solo", "arm": a, "role": "solo", "rule": k, "error": f"{type(ex).__name__}: {ex}",
                       "traceback": traceback.format_exc()[-2000:]}
                log(f"{a} {k} solo FAILED: {row['error']}")
            rows.append(row)
            arec["solo"][k] = {x: row.get(x) for x in ("test_reward", "general_kept", "target_success", "control_kept")}
            S.append_jsonl(test_path, row)
            tick(f"{a} solo {k}")
        if ARMS[a]["merge"] == "strat_lora":                          # 1.1-rmanchor G: own merge, points, grading, off-wiki
            try:
                rc_ = lora_strat_arm(a, R_, arec)
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                warnings.append(f"{a}: the stratified anchor arm failed: {type(ex).__name__}: {ex}")
                log(f"{a} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
                BL.remove_hooks(models, ("ev",))
                LM.DENSE.clear()
                ev.set_stack([])
                write_out(False)
                return 1
            timing[a] = round(time.time() - ta, 1)
            memory[f"after_{a}"] = R.mem_now()
            write_out(rc_ == 0)
            if rc_:
                write_out(False)
                return rc_
            continue
        if ARMS[a]["merge"] in ("regmean_anchor", "regmean_anchor_lora_grid"):   # 1.1-rmanchor: own merge, selection, grading
            try:
                rc_ = anchor_arm(a, R_, arec) if ARMS[a]["merge"] == "regmean_anchor" else lora_grid_arm(a, R_, arec)
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                warnings.append(f"{a}: the anchor arm failed: {type(ex).__name__}: {ex}")
                log(f"{a} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
                ev.set_stack([])
                write_out(False)
                return 1
            timing[a] = round(time.time() - ta, 1)
            memory[f"after_{a}"] = R.mem_now()
            write_out(rc_ == 0)
            if rc_:
                write_out(False)
                return rc_
            continue
        # the stack
        try:
            if ARMS[a]["merge"] in ("ta", "ties", "thr", "topk"):
                ents = select_on_dev(a, R_, arec)
            elif kind_of(a) == "lora" and ARMS[a]["merge"] == "sum":    # lora_merge_check's lora_stacked (TA lambda 1)
                cat_w, cat_s = LM.concat_adapter([R_[k] for k in rules], dev)
                ents = [{"edit_id": f"{a}:{args.bundle}:N{len(rules)}", "k": None, "lora": {"weights": cat_w, "scale": cat_s}}]
                arec["lora"] = {"n_adapters": len(rules), "scale": cat_s,
                                "rank_concatenated": int(next(iter(cat_w.values()))[0].shape[0])}
            elif ARMS[a]["merge"] == "regmean_anchor_lora":             # 1.1-rmanchor §7
                ents = lora_anchor_stack(a, R_, arec)
            elif kind_of(a) == "lora":
                ents = lora_regmean_stack(a, R_, arec)
            elif ARMS[a]["merge"] == "sum":
                ents = stacked_entries(R_, rules)
            else:
                union = sorted([R_[k] for k in rules], key=lambda s: (str(s["task"]), int(s["episode"]), s["session_id"]))
                inc = [R_[k] for k in rules]                           # bundle order: the group order of the sums
                primary = R.parse_variants(args.primary)[0]
                t1 = time.time()
                stores, gram_rec = R.regmean_bundles(ev, models, union, {0: inc}, args, oc, control_tokens,
                                                     tcfg["eval"]["dev_batch"], primary, gans_path, tick)
                ents = R.merged_entries(inc, stores[0], f"{primary['name']}:{args.bundle}")
                rows_all = sum(gram_rec["by_seed"]["0"]["rows_by_group"].values())
                m = len(ents)
                n_l = len(gram_rec["by_seed"]["0"]["by_layer"])
                flops_extra["gram"] += n_l * 2 * rows_all * d_in ** 2
                flops_extra["solve"] += n_l * (d_in ** 3 // 3 + 2 * d_in ** 2 * m)
                arec["regmean"] = {"primary": primary, "gram_mode": args.gram_mode, "seconds": round(time.time() - t1, 1),
                                   "rows_by_group": gram_rec["by_seed"]["0"]["rows_by_group"],
                                   "pool_controls": gram_rec.get("pool_controls"), "sequences": gram_rec.get("sequences"),
                                   "jitter_layers": sum(1 for x in gram_rec["by_seed"]["0"]["by_layer"].values() if x.get("jitter")),
                                   "vnorm_ratio_mean_by_layer": {l: x.get("vnorm_ratio_mean")
                                                                 for l, x in gram_rec["by_seed"]["0"]["by_layer"].items()}}
        except Exception as ex:                                        # noqa: BLE001
            errors += 1
            warnings.append(f"{a}: building the stack failed: {type(ex).__name__}: {ex}")
            log(f"{a} stack FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
            write_out(False)
            return 1
        n_gated = sum(1 for e in ents for x in e.get("edits", []) if "k" in x)
        arec["stack"] = {"n_entries": len(ents), "n_layer_edits": sum(len(e.get("edits", [])) for e in ents),
                         "n_gated_layer_edits": n_gated, "lora": kind_of(a) == "lora"}
        # stacked test per rule
        calls0 = ev._gate_calls[0]
        fires0 = BL._FIRES["ev"] if need_l else 0
        for pos, k in enumerate(rules):
            s = R_[k]
            t1 = time.time()
            try:
                if s.get("solo_test_m") is None:
                    raise RuntimeError("no solo test grading for this rule")
                t = R.test_eval(s["sess"], ents)
                row = R.test_row(f"{a}_stacked", pos, s, t, time.time() - t1, None)
                row.update(rule=k, arm=a, role="stacked")
                S.append_jsonl(ans_path, {"arm": a, "rule": k, "example_outputs": t.get("example_outputs"),
                                          "test_target_outputs": t.get("test_target_outputs")})
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                row = {"variant": f"{a}_stacked", "arm": a, "role": "stacked", "rule": k,
                       "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                log(f"{a} {k} stacked FAILED: {row['error']}")
            rows.append(row)
            arec["stacked"][k] = {x: row.get(x) for x in ("test_reward", "retention_test", "retention_test_vs_recorded",
                                                           "general_kept", "general_kept_change", "target_success")}
            S.append_jsonl(test_path, row)
            tick(f"{a} stacked {k}")
        arec["gate_hook_calls_in_grading"] = ev._gate_calls[0] - calls0
        if fact and a == "v9nL412" and not args.no_repro and not drops and not smoke:
            fm = C.read_json(C.V / "runs" / f"1.1_FMERGE_{args.bundle}_l412" / "result.json")
            try:
                if not isinstance(fm, dict) or fm.get("partial") or not fm.get("bundles"):
                    raise RuntimeError(f"1.1_FMERGE_{args.bundle}_l412: result.json missing or partial")
                fbund = fm["bundles"][0]
                ta_nm = (fbund.get("selection") or {}).get("ta")
                lam = float(str(ta_nm)[2:])
                fm_rows = {x["session_id"]: x for x in (fbund.get("test_rows") or {}).get("ta") or []}
                ents_ta = [dict(e, edit_id=f"repro_{ta_nm}:{e['edit_id']}", scale=e["scale"] * lam) for e in ents]
                rr = []
                for k in rules:
                    s = R_[k]
                    t = R.test_eval(s["sess"], ents_ta)
                    m = R.test_metrics(t)
                    f = fm_rows.get(s["session_id"]) or {}
                    rr.append({"rule": k, "here_test": rnd(m["test_reward"]), "fmerge_test": f.get("test_reward"),
                               "test_match": f.get("test_reward") is not None and abs(m["test_reward"] - f["test_reward"]) <= 1e-4,
                               "by_group_match": m.get("by_group") == f.get("by_group")})
                    tick(f"{a} repro {k}")
                arec["repro_fmerge"] = {"run": f"1.1_FMERGE_{args.bundle}_l412", "variant": ta_nm, "lambda": lam,
                                        "order_source": fb[args.bundle]["order_source"], "rows": rr,
                                        "n_test_match": sum(1 for x in rr if x["test_match"]),
                                        "n_by_group_match": sum(1 for x in rr if x["by_group_match"]), "n": len(rr)}
                log(f"{a}: FMERGE {ta_nm} reproduction {arec['repro_fmerge']['n_test_match']}/{len(rr)} test rewards, "
                    f"{arec['repro_fmerge']['n_by_group_match']}/{len(rr)} by_group")
                if arec["repro_fmerge"]["n_test_match"] != len(rr):
                    warnings.append(f"{a}: FMERGE {ta_nm} reproduced {arec['repro_fmerge']['n_test_match']}/{len(rr)}")
            except Exception as ex:                                    # noqa: BLE001
                warnings.append(f"{a}: FMERGE reproduction not done: {type(ex).__name__}: {ex}")
                arec["repro_fmerge"] = {"error": f"{type(ex).__name__}: {ex}"}
        if kind_of(a) == "lora":
            arec["lora_hook_calls_in_grading"] = BL._FIRES["ev"] - fires0
            if ARMS[a]["merge"] in ("sum", "ta") and not arec["lora_hook_calls_in_grading"]:
                errors += 1
                warnings.append(f"{a}: the LoRA hooks were not called while grading the stack")
        if ARMS[a]["gated"] and not arec["gate_hook_calls_in_grading"]:
            errors += 1
            warnings.append(f"{a}: the gate hooks were not called while grading the stack")
        # general ability with the stack installed; install and restore checks
        t1 = time.time()
        lora_arm = kind_of(a) == "lora"
        sess0 = R_[rules[0]]["sess"]
        try:
            if lora_arm:
                sess0._ev_weights(ents)                                # MergeSession: hooks (sum) or the dense write
            else:
                ev.set_stack(pairs(ents))
            changed = sorted(GE.weight_change(ev))
            hook_layers = sorted(getattr(ev, "_gate_layers", set()))
            want_layers = sorted({x["layer"] for e in ents for x in e.get("edits", [])})
            c0, f0 = ev._gate_calls[0], (BL._FIRES["ev"] if need_l else 0)
            post = None if args.no_general else {"mmlu": ctx.eval_mmlu(), "ppl": ctx.eval_ppl()}
            cmp = None if post is None else GE.compare(base, post)
            if ood_fn is not None:                                     # 1.1-oodeval slot: the stack is installed here
                try:
                    arec["ood"] = ood_fn(ev=ev, prog=prog, log=log, arm=a, bundle=args.bundle, rules=list(rules))
                except Exception as ex:                                # noqa: BLE001
                    errors += 1
                    arec["ood"] = {"error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-1500:]}
            if lora_arm:
                n_mods = len(BL.lora_modules(ev.layers))
                dense_on = LM.DENSE.on
                arec["install"] = {"lora_hooks": len(BL._HOOKS["ev"]), "lora_modules": n_mods, "dense_on": dense_on,
                                   "down_proj_layers_changed": changed, "gate_hook_layers": hook_layers,
                                   "lora_hook_calls_in_general": BL._FIRES["ev"] - f0,
                                   "ok": (len(BL._HOOKS["ev"]) == n_mods and not changed and dense_on is None and not hook_layers)
                                   if ARMS[a]["merge"] in ("sum", "ta") else
                                   (not BL._HOOKS["ev"] and dense_on is not None and len(changed) == len(ev.down) and not hook_layers)}
            else:
                arec["install"] = {"down_proj_layers_changed": changed, "gate_hook_layers": hook_layers, "edit_layers": want_layers,
                                   "gate_hook_calls_in_general": ev._gate_calls[0] - c0,
                                   "ok": (hook_layers == want_layers and not changed) if ARMS[a]["gated"] else
                                         (set(changed) <= set(want_layers) and not hook_layers and bool(changed))}
            if not arec["install"]["ok"]:
                warnings.append(f"{a}: install check failed {json.dumps(arec['install'])[:400]}")
            if post is not None:
                arec["general"] = {"mmlu_acc": post["mmlu"]["acc"], "mmlu_correct": post["mmlu"]["n_correct"],
                                   "ppl": post["ppl"]["ppl"], **{x: (rnd(v, 6) if isinstance(v, float) else v) for x, v in cmp.items()},
                                   "seconds": round(time.time() - t1, 1)}
                if lora_arm:
                    sess0._ev_weights([])                              # LoRA hooks removed, the dense write undone
                rc = GE.restore_check(ctx, probe0)
            else:                                                      # --no-general: weights and hooks only
                arec["general"] = {"skipped": "--no-general"}
                if lora_arm:
                    sess0._ev_weights([])
                ev.set_stack([])
                w_eq = all(torch.equal(m.weight, w0) for m, w0 in zip(ev.down, ev.W0)) and not getattr(ev, "_gate_layers", set())
                rc = {"ok": w_eq, "down_proj_equal_to_original_and_no_hook": w_eq, "probe": "skipped (--no-general)"}
            if need_l:                                                 # every LoRA module back, no LoRA hook
                rc["lora_hooks_removed"] = not BL._HOOKS["ev"]
                rc["dense_restored"] = LM.DENSE.restored()
                rc["ok"] = bool(rc["ok"] and rc["lora_hooks_removed"] and rc["dense_restored"])
            arec["restore"] = rc
            if not rc["ok"]:
                errors += 1
                warnings.append(f"{a}: restore check failed (weights / hooks / probe): stopped")
                write_out(False)
                return 2
        except Exception as ex:                                        # noqa: BLE001
            errors += 1
            warnings.append(f"{a}: general eval failed: {type(ex).__name__}: {ex}")
            log(f"{a} general FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
            if need_l:
                BL.remove_hooks(models, ("ev",))
                LM.DENSE.clear()
            ev.set_stack([])
            write_out(False)
            return 1
        tick(f"{a} general")
        tok1 = int(prog.state.get("target_tokens_in") or 0) + int(prog.state.get("target_tokens_out") or 0)
        if ARMS[a]["gated"]:
            flops_extra["gate_hooks_upper"] += (tok1 - tok0) * n_gated * (4 * d_in + 3 * d_out)
        if lora_arm and ARMS[a]["merge"] in ("sum", "ta"):
            rk = int(next(iter(R_[rules[0]]["weights"].values()))[0].shape[0])
            per_tok = sum(2 * rk * (int(m.weight.shape[0]) + int(m.weight.shape[1])) for _, _, m in BL.lora_modules(ev.layers))
            flops_extra["lora_hooks_upper"] += (tok1 - tok0) * len(rules) * per_tok
        st_rows = [x for x in rows if x.get("arm") == a and x.get("role") == "stacked" and "error" not in x]
        ret = [x.get("retention_test") for x in st_rows if x.get("retention_test") is not None]
        arec["summary"] = {"n_rules": len(rules), "n_with_solo_test": len(ret),
                           "rules_solo_test_zero": [x["rule"] for x in st_rows if x.get("retention_test") is None],
                           "retention_test_mean": rnd(mean(ret)), "retention_test_min": rnd(min(ret)) if ret else None,
                           "general_kept_mean": rnd(mean([x.get("general_kept") for x in st_rows])),
                           "solo_general_kept_mean": rnd(mean([(x.get("solo") or {}).get("general_kept") for x in st_rows])),
                           "mmlu_points": rnd(arec["general"].get("mmlu_points"), 2), "ppl_pct": rnd(arec["general"].get("ppl_pct"), 3),
                           "solo_test_match_record": sum(1 for k in rules if (R_[k].get("test_reproduction") or {}).get("match")),
                           "solo_test_within_one_item": sum(1 for k in rules if (R_[k].get("test_reproduction") or {}).get("within_one_item"))}
        timing[a] = round(time.time() - ta, 1)
        memory[f"after_{a}"] = R.mem_now()
        log(f"{a}: retention {arec['summary']['retention_test_mean']} (min {arec['summary']['retention_test_min']}, "
            f"{len(ret)} rules), general kept {arec['summary']['general_kept_mean']}, MMLU {arec['summary']['mmlu_points']} "
            f"points, perplexity {arec['summary']['ppl_pct']} %; restore ok; {R.mem_now()} GiB")
        write_out(True)

    ev.set_stack([])
    restored = all(torch.equal(m.weight, w) for m, w in zip(ev.down, ev.W0)) and not getattr(ev, "_gate_layers", set())
    if need_l:
        restored = restored and not BL._HOOKS["ev"] and LM.DENSE.restored()
    if not restored:
        errors += 1
        warnings.append("final restore check failed")
    memory["end"] = R.mem_now()
    write_out(False)
    log(f"done: {len(rows)} rows, {errors} errors, restored {restored}, max_memory_allocated {R.mem_now()} GiB, "
        f"{time.time() - t_start:.0f} s")
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_target=round((time.time() - t_start) / 3600, 6))
    return 0 if errors == 0 and restored else 1


if __name__ == "__main__":
    sys.exit(main())
