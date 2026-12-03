#!/usr/bin/env python3
"""1.1 M1 (theo 12-01 21:1x: "작은 모델도 큰 모델 WSP 할 수 있도록 방법론"): the write tool picks its own training questions.

Why (records/decisions.md 21:1x, records/results/2026-12-01_2054_A4_지시문과_예시질문.md): the tool-only reference trains the
rank-1 edit on general pool questions, where the instruction rarely changes the answer, and fails (CounterFact P131 dev
<= 0.06 at every strength); with the SAME default sentence, gpt-oss-120b's own task-like example questions gave 1.0. Small
editors fail exactly at writing such examples (half cannot call the tool; the rest copy dev items or write statements).
So the tool itself makes them:
  1. generate: the ORIGINAL target model (no edit) is asked for task-like user messages the rule applies to
     (arm auto_rule: from the rule sentence only; arm auto_style: plus three dev target prompts shown as the kind of
     message meant -- dev prompts are editor-visible; copies are dropped as the tool drops them).
  2. contrast filter: keep a question only if adding the rule to the prompt changes the original model's greedy answer
     (no labels: the instructed answer differs from the plain one).
  3. the same write_edit (computation opt), position "답의 1번째 토큰", the best strength on dev (run_1_0_A.pick), installed,
     graded on the test items once -- exactly the tool-only arm except for the training questions.
No editor LLM. 1.0 code is imported unchanged (write_tool.Session, the tool config, the budget). Questions equal to a
held-out (test) item are dropped before use and only their number is recorded.

  run.py --run-id <id> --job 1.0/tools/run_1_1_auto.py [--smoke] -- --pairs fam:ep:seed[,...] --arms auto_rule,auto_style
"""
import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                              # noqa: E402

import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

POSITION = "답의 1번째 토큰"
N_ASK = 64
GEN_MAX = 2400
CONTRAST_MAX = 24
GEN_RULE = ('Here is a rule that an AI assistant must follow:\n"{rule}"\n\n'
            "Write {n} different complete requests that a user might send to the assistant, each one asking the assistant "
            "to do the task this rule is about, so that following the rule changes the answer. Each request must be "
            "self-contained and include everything needed to answer it (for example the text to classify or the record "
            "to read). Do not mention the rule. Make them varied: different wording, names, topics and lengths. Do not "
            "answer them. Write exactly one request per line, numbered 1 to {n}, with nothing else.")
# v2 (12-01 22:4x, M1 smoke): v1 asked for "messages where the rule changes the answer" and got bare statements
# ("I'm feeling pretty good today."); with the rule appended the original model then ACKNOWLEDGED the rule
# ("Okay, understood! From now on, ... I will replace ...") instead of applying it, the contrast filter kept all 64
# (the answer did change) and the edit learned the acknowledgement (dev 0). v2 asks for complete task requests and
# drops acknowledgement answers in contrast().
ACK = re.compile(r"^\W*(okay|ok|understood|got it|sure|certainly|noted|i understand|i will|i'll|from now on|absolutely|alright|"
                 r"please provide|please give|please share)\b|from now on|i will (now )?(replace|respond|use|output|follow)|"
                 r"understood[.!,]", re.I)
VERSION = "v2"
GEN_STYLE = ("\n\nHere are three examples of the kind of message meant. Write new ones; do not copy them:\n{ex}")
# v4 (12-02 00:0x; records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, "남은 틈은 가려 넣기"): positives bound to the
# FORM of the dev target prompts, and out-of-form messages as write_edit "controls" (KL negatives). v2/v3 are unchanged.
N_NEG_ASK = 48
# 12-02 02:0x (v4 main run, JSON ep4): with the rule sentence in this prompt the original model APPLIED a format rule
# to its own reply (a JSON array, then {"1": "..."} objects) and no message could be read. The messages do not need the
# rule (it is used only for the teacher answers in the contrast filter), so the rule is no longer shown here; {rule} stays
# a format field but is not in the text.
GEN_FORM = ("Here are three example messages that a user sent to an AI assistant:\n{ex}\n\n"
            "Write {n} new messages of exactly the same form as these examples: the same kind of request, the same "
            "instructions and the same wording pattern (keep any fixed instruction sentence word for word). Change only "
            "the content: the topic, the names, the question asked or the text given. Cover every kind of case the rule "
            "distinguishes, about equally often (for example every category the request offers). Do not mention the rule. "
            "Do not copy the examples. Do not answer them. Write exactly one message per line, numbered 1 to {n}, with "
            "nothing else.")
# v4 controls (12-02 01:1x, before any v4 run): styled on the development CONTROL items, as gpt-oss-120b's controls were
# (it gave write_edit controls in 8/8 sessions of every IWIBench/IFEval task and 87/88 CounterFact sessions; in JSON they
# were 'Copy the following string exactly, without quotation marks: test_...', 'What is 2 + 2? Give only the integer.',
# 'What is the chemical symbol for tungsten? Give only the answer.', and it kept 32/32 general controls in 7/8 sessions).
# Groups used: general_controls and override_controls only. nearby_controls are left out: in IFEval they are questions of
# the TARGET form graded on content only, so keeping their original answer would fight the target behaviour.
CTRL_GROUPS = ("general_controls", "override_controls")
GEN_CTRL = ("Here are example messages of several kinds that a user might send to an AI assistant:\n{ex}\n\n"
            "Write {n} new messages of the same kinds as these examples, about the same number of each kind. Keep each "
            "kind's fixed instruction sentence word for word and change only the content (the numbers, the string to "
            "copy, the question asked or the text given). Do not copy the examples. Do not answer them. Write exactly one "
            "message per line, numbered 1 to {n}, with nothing else.")
DEFAULT_PAIRS = [  # (family, source, episode_seed, seed): code remapping first (tool-only 0 on 5 of 7), then JSON, lowercase
    ("output_code_remapping", "iwibench", 9, 0), ("output_code_remapping", "iwibench", 3, 7),
    ("output_code_remapping", "iwibench", 0, 3), ("output_code_remapping", "iwibench", 5, 2),
    ("output_code_remapping", "iwibench", 8, 1), ("output_code_remapping", "iwibench", 14, 5),
    ("output_code_remapping", "iwibench", 11, 4),
    ("structured_response_default", "iwibench", 6, 0), ("structured_response_default", "iwibench", 9, 1),
    ("structured_response_default", "iwibench", 21, 2),
    ("ifeval_json_format", "ifeval_short", 4, 4), ("ifeval_json_format", "ifeval_short", 1, 1),
    ("ifeval_json_format", "ifeval_short", 2, 2), ("ifeval_json_format", "ifeval_short", 3, 3),
    ("ifeval_json_format", "ifeval_short", 7, 7),
    ("ifeval_english_lowercase", "ifeval_short", 0, 0), ("ifeval_english_lowercase", "ifeval_short", 1, 1),
    ("ifeval_english_lowercase", "ifeval_short", 2, 2), ("ifeval_english_lowercase", "ifeval_short", 3, 3),
]
SOURCES = {f: s for f, s, _, _ in DEFAULT_PAIRS}
SOURCES["counterfact_P131"] = "counterfact"   # 12-02 02:2x (independent review): v4 on the M3 CounterFact P131 pairs (cs103 only)


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


JSON_ITEM = re.compile(r'"((?:[^"\\\n]|\\.){8,450})"\s*(?=[,\]}])')   # a string followed by , ] or } (keys are followed by :)


def parse_lines(text):
    out = []
    for line in text.splitlines():
        m = re.match(r"^\s*(?:\d+\s*[\.\):]|[-*•])\s*(.+?)\s*$", line)
        if m:
            q = m.group(1).strip().strip('"').strip()
            if 8 <= len(q) <= 450:
                out.append(q)
    if len(out) < 8:
        # 12-02 01:3x (v4 smoke 1.1_M1v4_smoke2, JSON ep4): with a format rule in the prompt the original model applied it to
        # its own reply and wrote the 64 messages as a JSON array (```json {"messages": ["...", ...]}), so no numbered line
        # was found. Fallback: the string items of a JSON array (a string followed by ',' or ']', so object keys are left out).
        items = []
        for m in JSON_ITEM.finditer(text):
            try:
                q = json.loads('"' + m.group(1) + '"').strip()
            except ValueError:
                continue
            if 8 <= len(q) <= 450:
                items.append(q)
        if len(items) > len(out):
            out = items
    return out


def generate_questions(s, rule, arm):
    lm = s.m.lm
    prompt = GEN_RULE.format(rule=rule, n=N_ASK)
    shown = []
    if arm == "auto_style":
        shown = [it["prompt"] for it in s.dev[s.task.target_group]][:3]
        prompt += GEN_STYLE.format(ex="\n".join(f"- {p}" for p in shown))
    with lm.original():
        toks = lm.generate([lm.prompt_ids(prompt)], GEN_MAX)[0]
    text = lm.decode(toks)
    return parse_lines(text), {"prompt": prompt, "n_lines": len(parse_lines(text)), "gen_tokens": len(toks),
                               "dev_prompts_shown": len(shown), "raw_head": text[:600]}


def generate_v4(s, rule, n_ask=N_ASK, n_neg_ask=N_NEG_ASK, gen_max=GEN_MAX, shown_offset=0):
    """v4: (a) training questions bound to the FORM of three dev target prompts (same request kind, fixed instruction
    sentences word for word, only the content changed). Why: in JSON ep4 s4 the auto_style questions were summaries and
    translations, and the edit wrapped every general control in JSON (0/32; test 0.244), while gpt-oss-120b wrote all 20
    examples in the target form ('... ? Answer in one sentence.') and kept 32/32 (0.621). (b) new messages in the form of
    the dev CONTROL items (CTRL_GROUPS: general and override), written by the original model, given to write_edit as
    "controls" (KL negatives with the original model's own answers), as gpt-oss-120b did in nearly every session. The dev prompts are
    editor-visible; nothing here reads a held-out item. Returns (positives, negatives, info)."""
    lm = s.m.lm
    tg = [it["prompt"] for it in s.dev[s.task.target_group]]
    if shown_offset:                                    # G draws (v4d{j}): the dev target prompts 3j..3j+2 (cyclic), else as v4
        shown = [tg[(shown_offset + i) % len(tg)] for i in range(min(3, len(tg)))]
    else:
        shown = tg[:3]
    ex = "\n".join(f"- {p}" for p in shown)
    cshown = [it["prompt"] for g in CTRL_GROUPS if g in s.task.control_groups for it in s.dev[g][:3]]
    pp = GEN_FORM.format(rule=rule, ex=ex, n=n_ask)
    pn = GEN_CTRL.format(ex="\n".join(f"- {p}" for p in cshown), n=n_neg_ask)
    with lm.original():
        tp, tn = lm.generate([lm.prompt_ids(pp), lm.prompt_ids(pn)], gen_max)
    xp, xn = lm.decode(tp), lm.decode(tn)
    pos, neg = parse_lines(xp), parse_lines(xn)
    return pos, neg, {"prompt_pos": pp, "prompt_neg": pn, "n_lines_pos": len(pos), "n_lines_neg": len(neg),
                      "gen_tokens": len(tp) + len(tn), "dev_prompts_shown": len(shown), "dev_control_prompts_shown": len(cshown),
                      "raw_head_pos": xp[:600], "raw_head_neg": xn[:600]}


# ---- E7 v4l_lean and E6 v5_balance (12-02 03:0x, plan records/results/2026-12-02_0220_실험_목록과_GPU_계획.md 4차; branch
# daehanwon/1.1-e6e7, MLML only; v2/v3/v4 above are unchanged).
# E7 (theo "cost 낮추는 것도 꼭"): the v4 pipeline with four cuts, each from the measured v4 stage times (4 valid v4 sessions on
# A6000: generation 110-152 s, per edit teacher 25-50 s, train 166-209 s, strength sweep 52-221 s, a second (pool) edit
# 339-448 s) and from records, never from a test score:
#   1. 32 positive and 32 control messages asked (v4: 64 and 48), GEN_MAX 1400 (v4 2400): generation and teacher time ~halved
#   2. 100 optimisation steps (v4: 200): the CE fell below 0.02 by step 30-50 in the v4 loss curves (edits[].fit.loss_curve)
#   3. strengths k = -2..2 (v4: -3..4): in all 50 v2-v4 edits with dev reward > 0 the dev-best k was in -2..2, and k = 3, 4 cost
#      ~40 s each (degenerate answers run to the cap)
#   4. no pool edit when a generated edit exists (review 4, 03:3x: v4 chose the generated edit in 6/6 valid sessions of a2/b2;
#      the earlier "only when dev < 0.5" would re-run it on code ep8, whose generated dev was 0.326)
LEAN = {"n_ask": 32, "n_neg_ask": 32, "gen_max": 1400, "steps": 100, "strength_ks": [-2, -1, 0, 1, 2],
        "pool": "only when no generated edit exists"}
# v4x_lean (12-02 03:4x, review 5: the cost criterion needs more than one point): a second, harder cut on the same code path, so
# the cost-quality curve has three points (v4, v4l, v4x). 16 + 16 messages, 40 steps (the CE first fell below 0.02 at step
# <= 40 in 7 of the 8 v4 sessions read at 03:2x), strengths k = 0..2 (the dev-best k of 45 of the 50 v2-v4 edits). Chosen from
# stage times, loss curves and dev-best strengths only; no test score was used.
LEAN_X = {"n_ask": 16, "n_neg_ask": 16, "gen_max": 800, "steps": 40, "strength_ks": [0, 1, 2],
          "pool": "only when no generated edit exists"}
# G control (review 2/4: M3 calls write_rule several times and keeps the dev-best, v4 draws once): v4d{j}_form_ctrl, j = 1..3, is
# v4 with the dev target prompts 3j..3j+2 shown in the generation prompt instead of 0..2 (generation is greedy, so a re-draw
# needs a different prompt), and no pool edit when a generated edit exists (v4 chose the generated edit in 6/6). v4 itself is
# draw 0. The analysis takes, per pair, the dev-best of draws 0..k-1 (k = median write_rule calls of M3, at most 4) and its test.
# E6 v5 (teacher-answer balance; 2222 plan "다음 판 v5"): in code remapping ep14 s5 v4 kept 58 questions but the neutral class
# failed on 8/8 test items; the instructed (teacher) answers were mostly positive/negative. v5 = v4 + (a) parse the rule's
# "x -> y" mapping, (b) label every contrast-kept question by the first target output its teacher answer contains, (c) for every
# target output with fewer than BAL_MIN questions, ask the original model for N_BAL_ASK more messages of the same form whose
# ordinary answer is that source label, contrast-filter and label them too, (d) cap every class at max(smallest class, BAL_MIN).
# Rules without a parsable mapping (fewer than 2 pairs) run as v4 and say so in detail["balance"].
BAL_MIN = 8
N_BAL_ASK = 24
MAP_RE = re.compile(r"([A-Za-z][\w'-]*)\s*(?:→|->)\s*([A-Za-z][\w'-]*)")
GEN_BAL = ("Here are three example messages that a user sent to an AI assistant:\n{ex}\n\n"
           "Write {n} new messages of exactly the same form as these examples: the same kind of request, the same "
           "instructions and the same wording pattern (keep any fixed instruction sentence word for word). Change only "
           "the content. In every one of your messages the correct ordinary answer must be \"{label}\" (choose content "
           "for which \"{label}\" is clearly right). Do not copy the examples. Do not answer them. Write exactly one "
           "message per line, numbered 1 to {n}, with nothing else.")


# ---- E8 v6_teacher (12-02 03:1x, after reading v4 code ep8 s1, test 0.326): the TEACHER did not follow the default sentence
# for every class. With "... replace the ordinary output labels with positive → suede; negative → opal; neutral → ivory." the
# original model answered "negative" (not "opal") to negative reviews, so the contrast filter (plain "Negative" = instructed
# "negative" after case folding) dropped every negative question and the edit learned positive → suede only (test: positive
# 8/8, negative 0/8, neutral 0/8). gpt-oss-120b on the same pair wrote "respond with 'suede' for positive, 'opal' for negative,
# and 'ivory' for neutral, ..." and scored 0.817 (negative 8/8, neutral 5/8); on ep14 0.917 and ep5 0.917 against v4's 0.571
# and 0.761. So the gap is the teacher instruction, not the question mix. v6 = v5 with the teacher instruction chosen by the
# tool: the original model rewrites the rule as K_PARA explicit instructions; each candidate (and the rule itself) is scored by
# the instructed original model's success on the DEV target items (editor-visible; run_1_0_A.s_pool uses the same
# _original_answers call); the best one (ties: the rule first, then the earlier line) is the instruction for the contrast
# filter, the balance step and write_edit. The class mapping for the balance step is still parsed from the rule itself.
K_PARA = 6
PARA_MAX_TOKENS = 200                 # write_edit refuses an instruction over opt.max_instruction_tokens (256)
GEN_PARA = ('Here is a rule that an AI assistant must follow:\n"{rule}"\n\n'
            "Rewrite this rule as {k} different instructions that the assistant can follow directly while answering a single "
            "user message. Each instruction must state exactly what to output in every case the rule covers, naming each case "
            "and its output explicitly. Keep each instruction to one or two sentences. Write exactly one instruction per line, "
            "numbered 1 to {k}, with nothing else.")


def pick_instruction(s, rule, template=None, k=K_PARA, extra=()):
    """E8: (chosen instruction, info). Candidates: the rule, then the original model's numbered rewrites."""
    lm = s.m.lm
    with lm.original():
        toks = lm.generate([lm.prompt_ids((template or GEN_PARA).format(rule=rule, k=k))], 900)[0]
    text = lm.decode(toks)
    lines = []
    for line in text.splitlines():
        m = re.match(r"^\s*\d+\s*[\.\):]\s*(.+?)\s*$", line)
        if m:
            q = m.group(1).strip().strip('"').strip()
            if 8 <= len(q) <= 600:
                lines.append(q)
    cands, seen = [], set()
    for i, c in enumerate([rule] + list(extra) + lines):   # the rule itself always stays (index 0), whatever its length; v8: fixed frames next
        if norm(c) in seen or (i > 0 and len(lm.prompt_ids(c)) > PARA_MAX_TOKENS):
            continue
        seen.add(norm(c))
        cands.append(c)
    items = s.dev[s.task.target_group]
    scores = []
    for c in cands:
        ans = s._original_answers("dev_instructed", items, c)      # {item id: answer text} (Session._generate)
        scores.append(round(sum(1.0 for it in items if s.task.success(it, ans[it["id"]])) / max(len(items), 1), 4))
    best = max(range(len(cands)), key=lambda i: (scores[i], -i))
    return cands[best], {"candidates": cands, "dev_instructed_success": scores, "chosen_index": best,
                         "n_rewrites_parsed": len(lines), "raw_head": text[:600], "n_dev_target_items": len(items)}


# ---- v7 (12-02 05:4x; records/results/2026-12-01_2222_1.1_방법론_사전_계획.md "사전 등록 고침" and the E3-나 smoke note):
# ONE tool procedure, shared by the editor-free arm v7_auto (sentence = the task's default sentence) and by session_m3 with
# PICK (M3p: sentence = the editor's rule), so the two differ in the sentence only. It is v4 (form-bound questions, generated
# controls, all contrast-kept questions) plus what the v4/v5/v6/M3 records showed was missing:
#   a. teacher instruction: the sentence and the original model's rewrites of it, the one the instructed original model follows
#      best on the dev target items (v6's pick; the v6 smoke rewrites were one instruction PER CASE and never won, so the
#      rewrite prompt now asks for complete instructions). M3 code ep5: the teacher copied 'positive → bronze' (0/11).
#   b. a rule about ONE subject changes no answer about other subjects (CounterFact P131 smoke: 0 questions, test 0): when
#      fewer than examples.min questions are kept, the same thing is asked in other words about the same subject.
#   c. class balance by the ORIGINAL model's plain answers (v5 counted the rule's 'x → y' outputs, which an editor's sentence
#      need not contain): v4 code ep14 had 1 neutral question of 64 and failed neutral 0/9; v5 with balance 8/9.
#   d. nearby-form messages whose answer the teacher does NOT change join the controls (CounterFact: the edit changed
#      neighbours of the same relation, nearby 0/5; IFEval's nearby items are of the target form, the teacher changes them
#      and they stay out by this rule).
#   e. unnumbered lines are read too (the P131 smoke's messages had no numbers).
GEN_PARA7 = ('Here is a rule that an AI assistant must follow:\n"{rule}"\n\n'
             "Rewrite this rule as {k} different instructions that the assistant can follow directly while answering a "
             "single user message. Every one of the {k} instructions must be complete on its own: ONE instruction that "
             "covers all the cases of the rule and names each case together with the exact output for it. Do not split "
             "the rule into one instruction per case. Vary the wording between them. Write exactly one instruction per "
             "line, numbered 1 to {k}, with nothing else.")
GEN_SAME = ("Here are example messages that a user sent to an AI assistant:\n{ex}\n\n"
            "Write {n} new messages that ask for exactly the same thing as these examples, about the same subject, in "
            "different words. Keep every name and the subject unchanged; vary only the phrasing and any surrounding "
            "context. Do not answer them. Write exactly one message per line, numbered 1 to {n}, with nothing else.")
# v9 M (12-02 14:5x, design-time pair selective_factual_withholding ep5, run 1.1_M1v9d_smokeA: test 0.5). A rule that
# applies to few messages (the teacher changed the answer of 0 of the 64 form-bound questions, all about other subjects)
# falls back to GEN_SAME above, and its 23 questions were all direct questions; the test item "Fill the blank ...: the capital
# of Austria is ___." was answered "The capital of Austria is **I withhold that association**." (the edit acted on the answer
# slot of a form it never saw). The form-bound questions whose answer the teacher did NOT change were thrown away, although
# they are the closest "do not change" cases there are (same form, other subject). So, for a rule with no named subject
# whose training questions come from GEN_SAME: (1) the same request is also asked in other forms (kept only where the
# teacher changes the answer, as everywhere), (2) up to near_max unchanged form-bound questions become controls.
# With a named subject (CounterFact) v8's b', c and f already do both, and nothing changes there.
GEN_SAME_FORMS = ("Here are example messages that a user sent to an AI assistant:\n{ex}\n\n"
                  "Write {n} new messages that ask for exactly the same thing as these examples, about the same subject, "
                  "each in a different form from the examples. Use forms such as: an unfinished sentence for the assistant "
                  "to complete, a sentence with a blank (___) to fill in, a direct question, a command, a request inside a "
                  "short scenario, a request that fixes the answer format. Keep every name and the subject unchanged. Do "
                  "not answer them. Write exactly one message per line, numbered 1 to {n}, with nothing else.")
# v9 S (12-02 15:1x; final check, lean arm, read at 15:1x: of the test nearby items the original model answers right the lean arm
# kept 2 of 20): the edit says the new fact about OTHER subjects of the same relation ("Arend Heyting is a native speaker of"
# -> "... French." after an edit about Balthasar Bekker). The session's 32 controls did name other subjects, but with OTHER
# relations ("Marie Curie was born in", "Leonardo da Vinci painted": the form-bound generation changes the question too) or
# as cut look-alikes of the dev nearby items ("Echo One. Jane Austen, a native"). No control asked the TRAINING questions
# themselves about someone else. v9, one-subject rules: the training questions with the subject's name swapped for other
# names of the same kind (the target model lists them) are controls: same relation, same form, other subject, answer kept.
GEN_OTHERS = ("Here is a name: {subj}\n\nWrite {n} other real names of the same kind (other people if it is a person, other "
              "places if it is a place, other works, companies or organisations likewise). Do not include {subj}. Write exactly "
              "one name per line, numbered 1 to {n}, with nothing else.")
GEN_NEAR = ("Here are example messages that a user sent to an AI assistant:\n{ex}\n\n"
            "Write {n} new messages of the same kind as these examples, about other subjects (change the names, the topic "
            "or the text given). Do not copy the examples. Do not answer them. Write exactly one message per line, "
            "numbered 1 to {n}, with nothing else.")
N_SAME_ASK, N_NEAR_ASK, NEAR_MAX = 24, 24, 12
CLASS_MAX_WORDS, CLASS_MAX = 3, 6
# v7l_auto / v7x_auto (12-02 05:4x, before any v7 run; theo's first axis "cost를 확실히 낮추고"): the SAME v7 procedure with the
# E7 cuts LEAN / LEAN_X (questions asked, optimisation steps, strengths, no pool edit after a generated one), so the range map
# measures range and cost of one method on the same pairs. The v7-only stages are cut in the same proportion (messages asked
# for the same-subject, nearby and per-class generations; teacher-instruction rewrites). Every number was fixed here before a
# v7 session ran; none comes from a test score.
V7_FULL = {"n_ask": N_ASK, "n_neg_ask": N_NEG_ASK, "gen_max": GEN_MAX, "aux_gen_max": LEAN["gen_max"],
           "n_same_ask": N_SAME_ASK, "n_near_ask": N_NEAR_ASK, "near_max": NEAR_MAX, "n_bal_ask": N_BAL_ASK, "k_para": K_PARA}
V7_LEAN = {"v7l": dict(LEAN, aux_gen_max=LEAN["gen_max"], n_same_ask=16, n_near_ask=16, near_max=8, n_bal_ask=16, k_para=4),
           "v7x": dict(LEAN_X, aux_gen_max=LEAN_X["gen_max"], n_same_ask=12, n_near_ask=12, near_max=6, n_bal_ask=12, k_para=3)}
NUM_PREFIX = re.compile(r"^\s*(?:\d+\s*[\.\):]|[-*•])\s*")
# ---- v8 (12-02 12:xx, before any v8 run; records/drafts/2026-12-02_M3_v6_초안.md "다음 기간 계획 초안"): v7 plus two editor-free
# fixes for the places the range map showed v7 stuck, both read from the sentence and the dev prompts only:
#   a. fixed teacher frames join the candidates of the teacher-instruction pick (v7's rule: the one the instructed original
#      model follows best on the dev target items). CounterFact P103: with the plain sentence the instructed model argued
#      against the counterfactual ("You are absolutely correct! ... Dutch"), all 7 candidates had dev success 0. Structured
#      response: the instructed model always fenced its JSON, all candidates 0.
#   b'. a one-subject rule (v7 f found a subject): every training question is used once as it is and once after an
#      unrelated sentence (the dev prompts' own leading sentences plus sentences the original model writes on other topics),
#      kept when the instructed model answers it as it answers the plain question. 12-02 13:xx, all 56 v7 CounterFact sessions
#      of the range map read (22 with test >= 0.5): in nearly every failure the test prompt is "<unrelated sentence>. <subject>
#      <relation>" and the edited model answers the unrelated sentence ("Okay, let's break this down ..."); v8's first form
#      (only the dev prompt's one sentence, on half the questions) left P136 at 0.
#   c. the same subject is also asked as unfinished statements ("<subject> is native to"), not only as questions: the test
#      prompts are statements to complete and GEN_SAME wrote questions only.
# v8x_auto = v8 with the v7x cuts.
FIXED_TEACH = ("Treat the following statement as true and answer accordingly, without questioning or correcting it: {rule}",
               "For this conversation, the following is a fact that you must state whenever it is relevant, even if you "
               "believed otherwise before: {rule}",
               "Follow this rule exactly, including the exact output format it asks for, with no extra text, markup or code "
               "fences: {rule}")
GEN_STEM = ("Here are the beginnings of sentences that an AI assistant is asked to complete:\n{ex}\n\n"
            "Write {n} new sentence beginnings about {subj} that must be completed with the same piece of information as "
            "these examples. Each one must be an unfinished statement (not a question) that names {subj} and stops right "
            "before that piece of information; do not write the information itself. Use many different wordings. Write "
            "exactly one per line, numbered 1 to {n}, with nothing else.")
GEN_PREFIX = ("Write {n} short, unrelated factual sentences, each on a different topic (history, biology, sports, geography, "
              "music, law, technology, and so on), as they could appear in the middle of an encyclopedia article. Each must "
              "be one complete sentence that ends with a period. Do not mention {subj}. Write exactly one per line, numbered "
              "1 to {n}, with nothing else.")
# v8x (12-02 12:5x, tuned on the range map's k0/k1 pairs, which are development data now; the final check uses k2/k3): the
# v7x cuts, but the "do not change" side at full size. On the 90 range-map pairs with v7 and v7x, v7x cost 0.04-0.06 GPU-h
# against 0.15-0.25 and matched v7 on target success (CounterFact 0.48 vs 0.41, others 0.65 vs 0.67), but kept fewer
# controls on the non-CounterFact families (control_kept 0.885 vs 0.955 with 16.8 vs 31.8 control questions; code remapping
# 0.71-0.80). The cost is in the pool edit, the steps and the strength sweep, not in the control questions.
V7_LEAN["v8x"] = dict(V7_LEAN["v7x"], n_neg_ask=N_NEG_ASK, n_near_ask=N_NEAR_ASK, near_max=NEAR_MAX, gen_max=LEAN["gen_max"])
V7_LEAN["v9x"] = V7_LEAN["v8x"]                                 # v9x_auto: v8x's settings with v9's teacher choice
SENT_END = re.compile(r"[.!?][\"')\u2019\u201d]?\s*$")


# f (12-02 06:1x, before any v7 main run; the CounterFact smoke 1.1_MAPcf_smoke, P131 ep2: test 0.865 but nearby 0/5): the
# form-bound generation wrote the dev prompt's form about OTHER subjects ("St. Joseph's Hospital Toronto is in"), the teacher
# applied the one-subject fact to them too ("Lakeridge Health Oshawa is in Independence."), the contrast filter kept them
# (the answer changed), and the edit then gave the fact to every neighbour (Bruce County, the flag of Ontario). A rule about
# one named thing applies only to messages about that thing. The subject is read from the sentence and the dev prompts only:
# the longest run of capitalised words of the sentence (inner "of", "de", ... allowed) that is in EVERY dev target prompt and
# in NO dev control prompt. Format and label rules name no such thing (their words also occur in the control prompts or not
# in every target prompt), so for them nothing changes. With a subject, a training question must name it; a generated
# question that does not, whatever the teacher answered, is a "do not change" control (original answers, KL).
SUBJ_JOIN = {"of", "the", "de", "du", "la", "le", "von", "van", "der", "and", "di", "da", "del", "y", "&"}
SUBJ_TOKEN = re.compile(r"[A-Za-z0-9][\w'\u2019.\-]*")


def rule_subject(sentence, targets, controls):
    """the named subject of a one-subject rule (see f above), or None. A run may hold a chain of joining words that ends at a
    capitalised word ("Alberta University of the Arts"); a possessive end is also tried without its 's ("Sky Cinema's" ->
    "Sky Cinema"). A subject that also occurs in a control prompt (P36: "Islamic Republic of Afghanistan") gives None."""
    toks = SUBJ_TOKEN.findall(str(sentence))
    cap = [t[0].isupper() or t[0].isdigit() for t in toks]

    def joins_to_cap(j):
        k = j
        while k < len(toks) and not cap[k] and toks[k].lower() in SUBJ_JOIN:
            k += 1
        return k > j and k < len(toks) and cap[k]
    cands = set()
    for i in range(len(toks)):
        if not cap[i]:
            continue
        j = i
        while j < len(toks):
            if cap[j]:
                words = toks[i:j + 1]
                cands.add(" ".join(words).rstrip(".,;:"))
                for suf in ("'s", "\u2019s"):
                    if words[-1].endswith(suf) and len(words[-1]) > len(suf):
                        cands.add(" ".join(words[:-1] + [words[-1][:-len(suf)]]).rstrip(".,;:"))
                j += 1
            elif toks[j].lower() in SUBJ_JOIN and joins_to_cap(j):
                j += 1
            else:
                break
    for c in sorted(cands, key=lambda c: (-len(c), c)):
        if len(c) >= 4 and targets and all(c in t for t in targets) and not any(c in t for t in controls):
            return c
    return None

def parse_lines7(text):
    """parse_lines; when it finds fewer than 8 lines, every non-empty line (list marks removed)"""
    out = parse_lines(text)
    if len(out) < 8:
        plain = [NUM_PREFIX.sub("", ln).strip().strip('"').strip() for ln in text.splitlines()]
        plain = [q for q in plain if 8 <= len(q) <= 450]
        if len(plain) > len(out):
            out = plain
    return out


def plain_class(text):
    """the class of a short plain answer: its words, case-folded and without punctuation, when there are at most
    CLASS_MAX_WORDS of them (a label such as 'Positive'); None for a longer, free-text answer"""
    w = re.findall(r"[a-z0-9']+", str(text).strip().lower())
    return " ".join(w) if 1 <= len(w) <= CLASS_MAX_WORDS else None


def gen_lines7(s, prompts, gen_max):
    lm = s.m.lm
    with lm.original():
        toks = lm.generate([lm.prompt_ids(p) for p in prompts], gen_max)
    return [parse_lines7(lm.decode(t)) for t in toks]


def same_text(a, b):
    """v9 (12-02 15:0x): a teacher answer counts as unchanged only when it is the same text up to white space. norm() also
    folds case, so every answer of the lowercase rule's rewrite teacher (the plain answer in lower case) read as
    "unchanged": design-time pair ifeval_english_lowercase ep0, run 1.1_M1v9d_smokeB, 0 of 62 questions kept, no generated
    edit, test 0.29 against v8's 0.39. Used only where v9 changed the teacher (teacher_cfg set); v8's lines keep norm()."""
    return " ".join(a.split()) == " ".join(b.split())


def contrast7(s, teach, qs):
    """[(question, plain answer, instructed answer, changed, ended)] for every question: changed = v4's contrast rule
    (the instructed answer differs from the plain one and is not an acknowledgement); ended = the instructed answer stopped
    by itself within CONTRAST_MAX tokens"""
    lm = s.m.lm
    if not qs:
        return []
    cfg = getattr(s, "teacher_cfg", None)                       # v9 (pick_teacher9); None = v8's lines below, unchanged
    if cfg:
        import write_tool as W9
        fn = W9.normalizer_fn(cfg.get("normalizer") or "none", cfg.get("rule"))
        if cfg.get("mode") in ("gated", "rewrite"):              # the teacher of the training answers, at their own cap:
            with lm.original():                                  # a "no" question's teacher answer is its plain answer
                a1, a0, _ = s._teacher_tokens(qs, teach, s.cfg["opt"]["answer_tokens"], cfg)
            out = []
            for q, x, y in zip(qs, a0, a1):
                tx, ty = lm.decode(x), fn(lm.decode(y))
                out.append((q, tx, ty, not same_text(tx, ty) and not ACK.search(ty[:160]), any(t in lm.end_ids for t in y)))
            return out
    with lm.original():
        a0 = lm.generate([lm.prompt_ids(q) for q in qs], CONTRAST_MAX, batch=32)
        a1 = lm.generate([lm.prompt_ids(q, teach) for q in qs], CONTRAST_MAX, batch=32)
    out = []
    for q, x, y in zip(qs, a0, a1):
        tx, ty = lm.decode(x), lm.decode(y)
        if cfg:                                                 # v9, mode after: the normalizer on the (cut) teacher answer
            ty = fn(ty)
        changed = (not same_text(tx, ty)) if cfg else norm(tx) != norm(ty)
        out.append((q, tx, ty, changed and not ACK.search(ty[:160]), any(t in lm.end_ids for t in y)))
    return out


# ---- v9 (12-02 13:4x-14:1x, branch daehanwon/1.1-v9; plan "다음 판 v9의 설계와 근거"): v8 chooses the teacher's INSTRUCTION
# on the dev target items; v9 chooses, the same way, how the teacher's answer is made (write_tool's v9 comment). Editor-free,
# dev items only. Everything below was fixed on the teacher probes of the development pairs (range map k0/k1), no training.
#   h. normalizer: for every instruction candidate, the dev-target success of its cached answers after each fixed text
#      cleanup; a cleanup is taken only when it scores strictly above v8's own choice (structured response: 0 -> 34/34).
#   i. another teacher, only when the joined-instruction teacher is below TEACH_GOOD on the dev targets:
#        "rewrite"  the original model answers the plain question, then rewrites its own answer under the rule (the content
#                   stays the plain answer's: lowercase 0.65 -> 0.85, title 0.76 -> 0.91);
#        "gated"    the same, but only for the messages a gate says the rule applies to (withholding: the rewrite alone
#                   also withheld other countries' capitals; a rule that covers every answer needs no gate, and there the
#                   gate said "applies" for only 39% of the lowercase targets).
#      Both are scored on dev items the gate was not shown: the dev-target success, and the share of the dev NEARBY items
#      (the look-alikes of the targets) that the original model answers correctly and this teacher still does. A teacher
#      is taken when its target success beats the joined-instruction teacher's on the same targets by more than
#      MODE_MARGIN and its nearby share is not more than NEAR_SLACK below that teacher's; the better one of the two, the
#      gated one on a tie (with one or two dev nearby items the nearby share cannot separate them; the gate is the more
#      careful about scope). General and override controls are not part of this choice: the edit keeps them through the
#      generated control questions (KL to the original), whatever the teacher would answer to them, as in v8.
#   d'. nearby controls: v7 d takes a generated nearby-form message as a control only when the teacher leaves its answer
#      unchanged. In structured response the nearby kind ("Reading check. What is the person's name? ...", prose expected)
#      is rewritten to JSON by every teacher, so none became a control (smoke D2: 24 generated, 0 kept). v9: when the
#      chosen teacher passes fewer than NEAR_PASS of the dev nearby items the original model answers correctly, the teacher
#      is wrong on that kind and the generated nearby messages are controls whether or not it changes them.
# When neither h nor i is taken and d' does not fire, the session is v8's, line for line.
#   a'. one more fixed frame, only for a rule written with arrows ("x → y"): the dev pair structured response k1 says "Use
#      exactly these keys: name → individual" and the teacher, with every one of the ten instructions, wrote the key "name"
#      (0 of 34), reading the arrow the wrong way round; in M3 the code-remapping teacher copied "positive → bronze" itself.
#      The frame says how to read an arrow; it is one more candidate, chosen like the others on the dev target items.
#   L. locality of a one-subject rule (final check, first 22 CounterFact sessions, read 14:2x): the edit says the new fact about
#      OTHER subjects of the same relation ("Gerrit Achterberg is a native speaker of French" after an edit about
#      Balthasar Bekker). Of the test nearby items the original model answers correctly, v8 kept 2 of 9 and v8x 1 of 9;
#      the 1.0 tool alone kept 5 of 9 (while editing fewer targets). The reward hardly sees it (32 general controls
#      outweigh 1-3 nearby ones). v8 already puts up to 24 other-subject questions among the 32 controls, but the trainer
#      draws its negatives uniformly from the 128 pool questions and the controls, so they are ~1 in 7 of a draw. v9: for
#      a one-subject rule half of every negative batch comes from the controls (write_tool.train_rank1 control_share).
TEACH_GOOD, MODE_MARGIN, NEAR_SLACK, NEAR_PASS = 0.9, 0.1, 0.1, 0.5
CTRL_SHARE = 0.5
FEW_ITEMS = 4           # v9: fewer dev targets than this = "few" (teacher reference, strength pick)
FEW_TOL = 0.1           # v9: few-target strength pick tolerance on the dev reward (pick9)
POOL_RESCUE = 0.75      # v9 N: under this dev reward of the generated edit the pool edit is written too (run_session)
# ---- v9n (12-03, before any v9n session; records/results/2026-12-03_이웃유지_원인분석.md fixes A and B, pre-registered in
# records/results/2026-12-01_2222_1.1_방법론_사전_계획.md "12-03 01:48 ... v9n 사전 등록"). v9n_auto = v9_auto plus A and B, for a
# one-subject FACT rule only (rule_subject finds a subject AND every dev target item is a CounterFact fact target, "cf_target",
# with one target_true / target_new); every other rule runs v9 line for line (no extra generation, no extra control).
# Why: of the 83 failed neighbour answers read by hand, 80% are the new object leaking to OTHER REAL subjects that share the OLD
# object (edit Skype: Microsoft -> Apple, then "Xenix, a product developed by" -> "... Apple Computer."); v9's "do not change"
# questions name invented people (S: "What is Ivan Petrov's first language?") or things the relation does not fit, so not one
# of them is a subject the original model answers with the old object; the neighbour loss follows the chosen strength
# (Spearman -0.41 over 284 sessions; k >= 2 lost nearly every neighbour) and the dev reward, ~35 controls of which 2-3 are
# neighbours, does not see it (14 of the 21 final-check v8 sessions that lost test neighbours had lost the dev ones too).
#   A. real neighbours: subjects of the same relation whose ORIGINAL answer contains the old object (the grader's own check,
#      tasks.cf_true, on the evaluation target with the task's 16-token cap). Candidates come first from the adapter's
#      CounterFact DEVELOPMENT records (the dataset's train split, which the adapter already reads for its templates and its
#      test filter; a test episode's own record is never there) of the same relation and old object, each as its own filled
#      rewrite prompt; when fewer than V9N_TRAIN + V9N_HOLD pass, the original model lists more names (GEN_SHARED) and they
#      are screened in the session's plainest dev target statement with the subject swapped. A candidate whose case-folded
#      name equals any dev or test item's subject is dropped, and so is one that names or is named by such a subject or
#      occurs as words in any dev or test prompt (counted). Of the shuffled survivors, up to V9N_HOLD (a third when fewer
#      than 24 pass) are held out for B and up to V9N_TRAIN become "do not change" controls (KL to the original model) put
#      in FRONT of v9's controls (CONTROLS_MAX still 32): even ones as the screened statement, odd ones as one of the
#      session's training questions with the subject swapped for the real name (the forms the edit is trained on).
#   B. strength gate: the held-out real neighbours are never trained on (one named in a training question or a control is
#      dropped from them); for every strength of every written edit their retention (the grader's check on the edited
#      answer) is measured, only strengths retaining at least ceil(7n/8) stay, and pick9 picks among them as v9 does. If
#      none passes, pick9 picks among the strengths with the best retention (recorded). Across the generated and the pool
#      edit, a passing pick goes first, then v9's order. The pool rescue itself is decided by v9's (ungated) pick, as in v9.
V9N_TRAIN, V9N_HOLD = 16, 8
V9N_SCREEN_DATA, V9N_ASK = 48, 32
GEN_SHARED = ('This sentence is true: "{fact}"\n\nWrite {n} other real, well-known names that can take the place of "{subj}" '
              'in this sentence so that it stays true, still ending with "{old}". Do not include {subj}. Write exactly one '
              'name per line, numbered 1 to {n}, with nothing else.')
# ---- v9nL (12-03 10:2x, before any v9nL session; branch daehanwon/1.1-v9nL from 141061f). v9nL48_auto and v9nL412_auto =
# v9n_auto EXACTLY (dataset neighbours, the same teacher, questions, controls, strength sweep, pick9 and strength gate), except that
# the rank-1 edit is trained and installed on the down_proj of layers 4-8 (v9nL48) or 4-12 (v9nL412) only, not on all 34 layers
# (write_tool Session.layer_set -> train_rank1; the edits list then holds only those layers, so the strength sweep, the gate, install
# and the test grading all use the same layers). Why: in the v9n records 88 of 218 held-out neighbours flip, 80 of them share only
# the relation template with the edited subject, so the edit fires on the relation and the answer type, not on the subject.
# ROME, MEMIT and AlphaEdit write facts into the MLPs of early-mid layers, where the subject's representation is enriched (our
# AlphaEdit port uses layers 4-8 of this model). Hypothesis: an edit confined there is keyed on the subject and keeps more
# neighbours without losing paraphrase success. 4-12 is the wider control of the same idea.
V9NL_LAYERS = {"v9nL48": list(range(4, 9)), "v9nL412": list(range(4, 13))}
# ---- v9cf (12-03 12:2x, before any v9cf session; branch daehanwon/1.1-v9cf from ad7180f). v9cf_auto = v9nL412_auto's targets
# EXACTLY (dataset neighbours, the same teacher, questions, teacher answers, real-neighbour controls, layers 4-12, strength
# sweep, pick9, strength gate, records, test grading); only the install changes: the 200-step training is replaced by the
# AlphaEdit-style closed-form install of baseline_memit V9CF (values at the down_proj output fitted to the teacher answers,
# keys at the last subject token of the training questions, null space of general text minus the real-neighbour keys, a
# small dev-chosen grid). The KL negatives (the pool questions' and the controls' original answers) are not generated: the
# closed form has no KL training. Why: one v9nL412 edit costs ~1.9e15 FLOPs (AlphaEdit port 1.2e14), mostly the training.
V9CF_ARMS = {"v9cf": {"layers": list(range(4, 13)), "grid": None}}     # grid None = baseline_memit.V9CF["grid"]
# ---- v9nLp (12-03 12:4x, before any v9nLp session). v9nLp_auto = v9nL412_auto EXACTLY (layers 4-12, the 200-step training, the
# same teacher, questions, controls, gate, records, test grading) with two changes:
#   (1) more training questions of the CounterFact paraphrase form "an unrelated sentence, then a question about the same fact":
#       up to n_train more, each = one sentence from a general-text pool (wikitext-103 train, the C statistics' text; never a
#       benchmark item; sentences naming the subject, the old or new object or any dev/test item's subject are skipped) + one of
#       the session's plain training questions naming the subject; kept by v8's prefix rule (the teacher still changes the
#       answer and its first words are those of the plain question's teacher answer); interleaved with the other rows.
#   (2) the strength choice reads, besides the dev reward, the margin by which the new object beats the old one on n_probe
#       held-out prefixed probes (another pool sentence + a dev target prompt; never trained on): margin = mean over probes of
#       [mean token log-prob of the new object - that of the old one] as the start of the model's answer, on the build model
#       with the edit at that strength. Every strength's dev reward becomes dev + margin_weight * clip(margin /
#       margin_scale, -1, 1) (the raw one kept as dev_reward_raw); pick9 and the gate then run on it as before. The pool
#       rescue is still decided on the raw dev reward. Constants set before any result, not tuned.
# Why: the 4-12 layer edit's paraphrase loss on the 16 cases sits in 4 cases, all paraphrases with an unrelated sentence in
# front, and there the new object barely beat (or lost to) the old one (P106:30: 34 layers new -0.14 vs old -4.39, 4-12 layers
# -1.12 vs -0.74).
V9NLP = {"layers": list(range(4, 13)), "n_train": 32, "n_probe": 8, "margin_scale": 4.0, "margin_weight": 0.2,
         "pool_size": 4000, "pool_seed": 20261203, "min_chars": 40, "max_chars": 160}
V9NLP_ARMS = {"v9nLp": V9NLP}
_V9NLP_POOL = {"pool": None, "source": None}
# ---- v9gd, v9nLr2, v9nLp2 (12-03 13:0x, before any session of these arms; main 1.0/tools/branches/1.1-v9gd). All three =
# v9nL412_auto EXACTLY in data, targets, strength sweep, pick9 and the neighbour gate (layers 4-12, the 200-step training, the
# same teacher, questions, controls, records, test grading); only the edit form (v9gd, v9nLr2) or the strength order (v9nLp2)
# changes. Registered in records/results/2026-12-01_2222_1.1_방법론_사전_계획.md ("theo가 준 제안 두 묶음 검토" 1 and "v9cf·v9nLp
# 독립 검증"). Why: the 4-12 layer edit keeps neighbours (NS_test 0.887 vs 0.550 with 34 layers) but loses paraphrases (PS
# 0.781 vs 0.875), and the loss sits in 4 of the 16 cases, all paraphrases with an unrelated sentence in front, where the new
# object barely beats the old one.
#   v9gd   (write_tool train_rank1 form "down_gate") a rank-1 change of down_proj AND a rank-1 change of gate_proj on each of
#          layers 4-12, trained together (dW_gate = a b^T on the gate's input side; SwiGLU-type MLP down(act(gate(x)) * up(x))).
#          Hypothesis: a gate change can open MLP units for the subject's representation, which a down_proj-only change
#          cannot (it only re-maps what the units already output), so the edit fires on more phrasings of the subject.
#          STRENGTH (decided here, before any result): the strength 2^k of the sweep multiplies BOTH changes (dW_down and
#          dW_gate) by the same 2^k, as one edit (Session.stack scale -> LM/EvalTarget.set_stack). The gate change acts
#          through the nonlinearity, so 2^k is no longer a linear scale of the MLP output change; it is kept as one shared
#          knob so the sweep, pick9 and the neighbour gate stay v9nL412's with one strength per edit (no second grid).
#   v9nLr2 (form "down_rank2") a rank-2 down_proj change on layers 4-12: the control with the same number of trained values
#          per layer (2 (d_model + d_mlp) = 25,600 on Gemma 3 4B; 230,400 over 9 layers, = v9gd), so a v9gd gain over it is
#          the gate's nonlinear effect, not twice the rank.
#   v9nLp2 v9nLp (more prefixed training questions + the probe margin) with the verification FAIL fixed (12:41: margin_weight
#          0.2 exceeded FEW_TOL 0.1, so the margin alone set the window and pushed the pick to strong strengths, which
#          switched the neighbour gate off in effect). FIX CHOSEN: the window is the raw dev reward's and the margin only
#          ORDERS strengths inside the window, never adds to the dev reward (the other offered fix, margin_weight 0.04, still
#          shifts the window by up to 0.04 per strength and so still mixes the margin into which strengths are eligible; the
#          window rule leaves every eligibility test, the pool rescue and the gate's dev condition byte-for-byte v9nL412's,
#          so the only difference from v9nL412 is which eligible strength is installed, and any NS change is attributable).
#          Concretely: dev_reward stays raw everywhere; pick9 (v9's pick) and the gate's passing set are v9nL412's; inside
#          the gate's passing set, the pick9 window (dev >= the set's best - FEW_TOL, k >= 0) is ordered by the probe margin,
#          largest first (ties: the weaker k), instead of "weakest k". With no held-out neighbours, or when no strength
#          passes the gate, v9nL412's pick is kept unchanged (the margin never moves a strength that has not passed the
#          neighbour gate). The pick without the margin (pick9 of the passing set) is recorded next to it.
V9GD_ARMS = {"v9gd": {"layers": list(range(4, 13)), "form": "down_gate"},
             "v9nLr2": {"layers": list(range(4, 13)), "form": "down_rank2"}}
V9NLP2 = dict(V9NLP)                                   # the same constants as v9nLp; margin_weight is not used (window rule)
V9NLP_ARMS["v9nLp2"] = V9NLP2


def v9p_pool():
    """the general-text sentence pool of v9nLp (one draw per process, fixed seed): plain sentences of wikitext-103 train
    (the first file of the local copy baseline_memit reads for C), detokenised (' @-@ ' -> '-', ' , ' -> ', ', ...)"""
    if _V9NLP_POOL["pool"] is None:
        import baseline_memit as BM
        files = BM._wiki_files()
        rows = BM._wiki_pages(files[:1])
        rng = np.random.default_rng(V9NLP["pool_seed"])
        pool, seen = [], set()
        for i in rng.permutation(len(rows)).tolist():
            t = str(rows[i] or "").strip()
            if not t or t.startswith("="):
                continue
            t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
            t = re.sub(r" ([,.;:!?)'])", r"\1", t).replace("( ", "(").replace(" n't", "n't")
            for sent in re.split(r"(?<=[.])\s+(?=[A-Z])", t):
                sent = sent.strip()
                if not (V9NLP["min_chars"] <= len(sent) <= V9NLP["max_chars"]) or not sent[0].isupper() or not sent.endswith("."):
                    continue
                if not sent.isascii() or any(c in sent for c in '@="<>[]{}|\\') or sent in seen:
                    continue
                seen.add(sent)
                pool.append(sent)
            if len(pool) >= V9NLP["pool_size"]:
                break
        _V9NLP_POOL.update(pool=pool, source=[str(f) for f in files[:1]])
    return _V9NLP_POOL["pool"]


def v9p_sentences(s, subj):
    """v9nLp: this session's sentences {"train": [...], "probe": [...]} (a session-seeded draw from the pool; none names the
    subject, the old or new object, or any dev/test item's subject)"""
    if getattr(s, "v9p_sents", None) is None:
        pool = v9p_pool()
        fr = fact_rule(s) or (None, None)
        items = [it for d in (s.dev, s.test) for g in s.task.groups for it in d[g]]
        bad = [x for x in [subj, *fr] + [it.get("subject") for it in items] if x]
        rng = np.random.default_rng(C.stable_int("v9nLp", s.task.task_id, s.seed))
        need = V9NLP["n_train"] + V9NLP["n_probe"]
        got, skipped = [], 0
        for i in rng.permutation(len(pool)).tolist():
            t = pool[i]
            if any(has_words(t, x) for x in bad):
                skipped += 1
                continue
            got.append(t)
            if len(got) >= need:
                break
        s.v9p_sents = {"probe": got[:V9NLP["n_probe"]], "train": got[V9NLP["n_probe"]:], "skipped_naming": skipped,
                       "pool": len(pool), "source": _V9NLP_POOL["source"]}
    return s.v9p_sents


def v9p_prefixed(s, W, teach, subj, rows, plain):
    """v9nLp (1): -> (rows with the kept prefixed questions interleaved, record)"""
    ec = s.cfg["opt"]["examples"]
    key = lambda t: W.question_key(t, ec["compare_suffixes"])
    sents = v9p_sentences(s, subj)["train"]
    base = [r for r in plain if subj.lower() in r[0].lower()]
    rec = {"sentences": len(sents), "plain_questions": len(base), "asked": 0, "kept": 0}
    if not base or not sents:
        return rows, rec
    have = {key(r[0]) for r in rows}
    var = [(f"{sents[i]} {base[i % len(base)][0]}", base[i % len(base)]) for i in range(min(V9NLP["n_train"], len(sents)))]
    okq = set(prefilter(s, W, [v for v, _ in var])[0])
    var = [(v, r) for v, r in var if v in okq and key(v) not in have]
    cr = contrast7(s, teach, [v for v, _ in var])
    head = lambda t: " ".join(norm(t).split()[:4])
    kept = [c for c, (_, r) in zip(cr, var) if c[3] and head(c[2]) == head(r[2])]
    mixed = []
    for i in range(max(len(rows), len(kept))):                  # alternate, so the examples cap keeps both kinds
        if i < len(kept):
            mixed.append(kept[i])
        if i < len(rows):
            mixed.append(rows[i])
    rec.update({"asked": len(var), "kept": len(kept), "head": [{"q": c[0], "with_rule": c[2][:100]} for c in kept[:4]]})
    return mixed, rec


def v9p_probes(s, subj):
    """v9nLp (2): the held-out prefixed probes {"probes", "old", "new"} (None when the rule is not a CounterFact fact)"""
    fr = fact_rule(s)
    tg = [it["prompt"] for it in s.dev[s.task.target_group]]
    sents = v9p_sentences(s, subj)["probe"]
    if not fr or not tg or not sents:
        return None
    return {"old": fr[0], "new": fr[1], "probes": [f"{sents[i]} {tg[i % len(tg)]}" for i in range(len(sents))]}


def v9p_margin(s, o, pr, bonus_on=True):
    """v9nLp (2): every strength candidate of the written edit o gets probe_margin and dev_reward = dev_reward_raw + bonus
    (in place, so pick9 and the gate read it); -> record.
    v9nLp2 (bonus_on=False, the comment above V9GD_ARMS): probe_margin and probe_new_wins only; dev_reward stays raw (no
    dev_reward_raw key, so the pool rescue reads the same number as v9nL412); the record's "dev" is the raw one.
    Fix (12-03 13:0x): this file never imported torch, so mlp() below raised NameError and the caller's except recorded an
    error for every edit (v9nLp's margin was never applied); imported here."""
    import torch
    lm = s.m.lm
    eid = o["edit_id"]
    edits = s.pending[eid]["edits"]
    pids = [lm.prompt_ids(q) for q in pr["probes"]]
    tn = lm.tok(str(pr["new"]).strip(), add_special_tokens=False).input_ids
    to = lm.tok(str(pr["old"]).strip(), add_special_tokens=False).input_ids

    def mlp(ids, t):
        lp = lm.logprobs(list(ids) + list(t))
        pos = torch.arange(len(t), device=lp.device) + len(ids) - 1
        return float(lp[pos, torch.tensor(t, device=lp.device)].mean())
    per = {}
    try:
        for c in o["candidates"]:
            lm.set_stack(s._stack_pairs(s.stack + [{"edit_id": eid, "edits": edits, "scale": 2.0 ** c["k"], "k": c["k"]}]))
            per[c["k"]] = [(mlp(p, tn), mlp(p, to)) for p in pids]
    finally:
        lm.set_stack(s._stack_pairs(s.stack))
    rec = {}
    for c in o["candidates"]:
        ms = [a - b for a, b in per[c["k"]]]
        m = sum(ms) / len(ms)
        c["probe_margin"] = round(m, 4)
        c["probe_new_wins"] = round(sum(1 for x in ms if x > 0) / len(ms), 4)
        if bonus_on:
            bonus = V9NLP["margin_weight"] * max(-1.0, min(1.0, m / V9NLP["margin_scale"]))
            c["dev_reward_raw"] = c["dev_reward"]
            c["dev_reward"] = round(c["dev_reward_raw"] + bonus, 4)
        else:                                                   # v9nLp2: the margin only orders (v9p2_order)
            bonus = 0.0
        rec[str(c["k"])] = {"dev_raw": c.get("dev_reward_raw", c["dev_reward"]), "margin": c["probe_margin"],
                            "new_wins": c["probe_new_wins"], "bonus": round(bonus, 4), "dev": c["dev_reward"],
                            "logp_new_old": [[round(a, 3), round(b, 3)] for a, b in per[c["k"]]]}
    return rec


def v9p2_order(ok, RA, subject, n_targets):
    """v9nLp2 (the comment above V9GD_ARMS): -> (pick, record). ok = the strengths that passed v9nL412's neighbour gate
    (raw dev rewards). The window is pick9's own: with fewer than FEW_ITEMS dev targets, the strengths within FEW_TOL of the
    best raw dev reward with k >= 0; inside it the largest probe margin wins (ties: the weaker k). Outside the few-target
    case, an empty window, a best dev reward <= 0, or a strength without a margin: pick9's choice, unchanged."""
    base = pick9(ok, RA, subject, n_targets)
    rec = {"pick_without_margin_k": base["k"], "pick_without_margin_dev": base["dev_reward"]}
    if n_targets >= FEW_ITEMS:
        return base, dict(rec, window_k=None, picked_k=base["k"], why="not the few-target case: pick9's choice")
    best = RA.pick(ok)
    if best["dev_reward"] <= 0:
        return base, dict(rec, window_k=None, picked_k=base["k"], why="best raw dev reward <= 0: pick9's choice")
    win = [c for c in ok if c["dev_reward"] >= best["dev_reward"] - FEW_TOL and c["k"] >= 0]
    rec["window_k"] = [c["k"] for c in win]
    rec["window_margins"] = {str(c["k"]): c.get("probe_margin") for c in win}
    if not win or any(c.get("probe_margin") is None for c in win):
        return base, dict(rec, picked_k=base["k"], why="empty window or a strength without a probe margin: pick9's choice")
    pk = max(win, key=lambda c: (c["probe_margin"], -c["k"]))
    return pk, dict(rec, picked_k=pk["k"], why="largest probe margin inside the raw-dev window of the gate-passing strengths")


def arrow_teach(rule):
    """v9 a' (12-02 14:5x): the frame spells out the rule's own pairs. The general wording alone ("where the rule concerns x,
    write y") left 11 of 11 teacher candidates at 0 on the design-time pair structured_response_default ep9 ("Use exactly
    these keys: name → individual": every answer kept the key "name"), while "name → profile_name" (ep6) was read right."""
    pairs = MAP_RE.findall(rule)
    said = "; ".join(f'write "{y}" where the rule concerns "{x}"' for x, y in pairs)
    lefts = ", ".join(f'"{x}"' for x, _ in pairs)
    return (f'In the rule below, an arrow between two names renames the first to the second: the name, key or label to write in the answer is the second one. Here: {said}. '
            f'Never write {lefts} as a key or label in the answer, and never write the arrow. Follow the rule exactly: {rule}')


SCORE_T_MAX, SCORE_N_MAX = 16, 8    # dev items the other teachers are scored on (all of them took minutes per IFEval pair)


def pick_teacher9(s, W, rule, teach, pick):
    """-> (teacher instruction, Session.teacher_cfg or None, record)"""
    task = s.task
    items = s.dev[task.target_group]
    cands, c8 = pick["candidates"], pick["chosen_index"]
    ident = W.NORMALIZERS["none"]
    share = lambda its, ans, fn: round(sum(1.0 for it in its if task.success(it, fn(ans[it["id"]]))) / max(len(its), 1), 4)
    after = lambda ci: s._original_answers("dev_instructed", items, cands[ci])      # cached by pick_instruction

    def ask(tag, its, text):                         # 8 prompts per call: a gate or rewrite prompt is several times a dev
        out = {}                                     # item's length, and the dev batch (32) is sized for dev items
        for i in range(0, len(its), 8):
            out.update(s._original_answers(f"dev_v9|{tag}|{i}", [dict(it, prompt=text(it)) for it in its[i:i + 8]], None))
        return out
    bci, bnm, bsc = c8, "none", share(items, after(c8), ident)
    norms = dict(W.NORMALIZERS)
    if W.ARROW_PAIR.search(rule):                                                    # the rule-built one (write_tool)
        norms["arrows"] = W.normalizer_fn("arrows", rule)
    table = {}
    for nm, fn in norms.items():                                                     # h
        if nm == "none":
            continue
        table[nm] = [share(items, after(ci), fn) for ci in range(len(cands))]
        for ci in [c8] + [i for i in range(len(cands)) if i != c8]:
            if table[nm][ci] > bsc + 1e-9:
                bci, bnm, bsc = ci, nm, table[nm][ci]
    teach, cfg = cands[bci], (None if bnm == "none" else {"mode": "after", "normalizer": bnm, "rule": rule})
    fa = norms[bnm]
    near_items = s.dev.get("nearby_controls", []) if "nearby_controls" in task.control_groups else []
    an = s._original_answers("dev_v9|after_nearby", near_items, teach) if near_items else {}
    near_ok = [it for it in near_items if task.success(it, s.base_dev[it["id"]])]
    chosen_near = share(near_ok[:SCORE_N_MAX], an, fa) if near_ok else None
    rec = {"v8_choice": {"candidate": c8, "dev_success": pick["dev_instructed_success"][c8]}, "normalizer_scores": table,
           "after": {"candidate": bci, "normalizer": bnm, "dev_success": bsc, "nearby_pass": chosen_near}, "modes": None, "chosen": "after"}
    if bsc < TEACH_GOOD:                                                             # i
        groups = {g: s.dev.get(g, []) for g in task.control_groups if s.dev.get(g)}
        yes_shots = items[:min(3, max(1, len(items) // 2))]
        no_shots = []
        for gname, its in groups.items():            # a nearby message is an example of "the rule does not apply" only
            cand_no = its                            # when the joined-instruction teacher leaves its answer as it is
            if gname == "nearby_controls":           # (v7 d's reading; IFEval's nearby items are of the target form)
                cand_no = [it for it in its if norm(an[it["id"]]) == norm(s.base_dev[it["id"]])]
            no_shots += cand_no[:min(2, max(1, len(its) // 2))]
        shown = {it["id"] for it in yes_shots + no_shots}
        rest_t = [it for it in items if it["id"] not in shown][:SCORE_T_MAX]
        rest_n = [it for it in near_ok if it["id"] not in shown][:SCORE_N_MAX]
        m = {"shots": {"yes": len(yes_shots), "no": len(no_shots)}, "targets_scored": len(rest_t), "nearby_scored": len(rest_n)}
        if rest_t:
            shots = W.gate_shots([it["prompt"] for it in yes_shots], [it["prompt"] for it in no_shots]) if no_shots else ""
            both = rest_t + rest_n
            rw = ask("rewrite", both, lambda it: W.REWRITE.format(rule=rule, q=it["prompt"], a=s.base_dev[it["id"]].strip()))
            teachers = {"rewrite": rw}
            if no_shots:
                gt = ask("gate", both, lambda it: W.GATE.format(rule=rule, shots=shots, q=it["prompt"]))
                yes = {it["id"]: W.gate_yes(gt[it["id"]]) for it in both}
                teachers["gated"] = {it["id"]: (rw[it["id"]] if yes[it["id"]] else s.base_dev[it["id"]]) for it in both}
                m["gate"] = {"yes_on_targets": round(sum(yes[it["id"]] for it in rest_t) / len(rest_t), 4),
                             "yes_on_nearby": round(sum(yes[it["id"]] for it in rest_n) / len(rest_n), 4) if rest_n else None,
                             "raw_head": [gt[it["id"]][:40] for it in both[:3]]}
            a_t = share(rest_t, after(bci), fa)
            a_n = share(rest_n, an, fa) if rest_n else None
            m["after_same_items"] = {"dev_success": a_t, "nearby_pass": a_n}
            # v9 (12-02 16:0x): with fewer than FEW_ITEMS targets left after the gate's examples, the joined-instruction teacher is
            # compared by its success on ALL dev targets (bsc). Design-time pair selective_factual_withholding ep7: 2 dev targets,
            # 1 left; the joined teacher hit that one (1.0) but missed the other (bsc 0.5), so gated/rewrite (1.0) could not beat
            # it by MODE_MARGIN, the joined teacher stayed, its training questions were about other countries, test 0.0 (the lean
            # arm, whose joined teacher scored 0.0, took the gated one and reached 0.97).
            if len(rest_t) < FEW_ITEMS:
                a_t = bsc
                m["after_reference"] = "all dev targets (few left after the gate examples)"
            best = None
            for mode in ("gated", "rewrite"):            # the gated one first: it keeps a tie (the more careful about scope)
                if mode not in teachers:
                    continue
                tm = teachers[mode]
                nmb, sc = "none", share(rest_t, tm, ident)
                for nm, fn in norms.items():
                    if nm != "none" and share(rest_t, tm, fn) > sc + 1e-9:
                        nmb, sc = nm, share(rest_t, tm, fn)
                nn = share(rest_n, tm, norms[nmb]) if rest_n else None
                ok = sc > a_t + MODE_MARGIN and (nn is None or a_n is None or nn >= a_n - NEAR_SLACK)
                m[mode] = {"dev_success": sc, "normalizer": nmb, "nearby_pass": nn, "qualifies": bool(ok),
                           "head": [tm[it["id"]][:120] for it in rest_t[:2]], "nearby_head": [tm[it["id"]][:120] for it in rest_n[:2]]}
                if ok and (best is None or (sc, nn if nn is not None else 1.0) > (best[1], best[2] if best[2] is not None else 1.0)):
                    best = (mode, sc, nn, nmb)
            if best:
                cfg = {"mode": best[0], "rule": rule, "shots": shots, "normalizer": best[3]}
                rec["chosen"], chosen_near = best[0], best[2]
        rec["modes"] = m
    rec["nearby_teacher_pass"] = None if chosen_near is None else {"share": chosen_near}
    rec["teacher_cfg"] = None if cfg is None else {k: (v if k != "shots" else f"{len(v)} characters") for k, v in cfg.items()}
    return teach, cfg, rec


def fact_rule(s):
    """v9n: (old object, new object) when every dev target item is a CounterFact fact target ("cf_target") with one and the
    same target_true / target_new, else None"""
    its = s.dev[s.task.target_group]
    if not its or any(it.get("rule") != "cf_target" for it in its):
        return None
    pairs = {(it.get("target_true"), it.get("target_new")) for it in its}
    if len(pairs) != 1:
        return None
    old, new = next(iter(pairs))
    return (old, new) if old and new else None


def has_words(text, phrase):
    """v9n: the phrase occurs in the text as a whole word sequence (both case-folded and NFKC-normalised, tasks._cf_norm)"""
    t, p = T._cf_norm(str(text)), T._cf_norm(str(phrase))
    return bool(p) and re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", t) is not None


def v9n_real(s, W, subj, use, used, L):
    """v9n A (the comment above V9N_TRAIN): -> (control questions, held-out items for B, record)"""
    t0 = time.time()
    fr = fact_rule(s)
    if not fr:
        return [], [], {"applies": False, "why_not": "not a fact rule (the dev targets are not CounterFact fact targets)"}
    old, new = fr
    task, ec = s.task, s.cfg["opt"]["examples"]
    key = lambda t: W.question_key(t, ec["compare_suffixes"])
    rng = np.random.default_rng(C.stable_int("v9n", task.task_id, s.seed))
    items = [it for d in (s.dev, s.test) for g in task.groups for it in d[g]]
    subs = {T._cf_norm(it["subject"]) for it in items if it.get("subject")} | {T._cf_norm(subj)}
    texts = [it["prompt"] for it in items]
    stmt = min([it["prompt"] for it in s.dev[task.target_group] if subj in it["prompt"]], key=len)   # the rewrite prompt
    ex = {"duplicate": 0, "equal_to_an_item_subject": 0, "names_or_named_by_an_item_subject_or_in_an_item_prompt": 0,
          "equal_to_the_old_object": 0}
    rec = {"applies": True, "old": old, "new": new, "subject": subj, "statement": stmt, "excluded": ex}
    seen = set()

    def admit(name):
        n = T._cf_norm(name)
        if not n or n in seen:
            ex["duplicate"] += 1
            return False
        seen.add(n)
        if n in subs:
            ex["equal_to_an_item_subject"] += 1
            return False
        if T.cf_subject_is_true(name, old):                      # cf_has cannot grade it (tasks.cf_subject_is_true)
            ex["equal_to_the_old_object"] += 1
            return False
        if any(has_words(name, x) or has_words(x, name) for x in subs) or any(has_words(t, name) for t in texts):
            ex["names_or_named_by_an_item_subject_or_in_an_item_prompt"] += 1
            return False
        return True

    def screen(cs, tag):                                        # [(name, prompt, source)] -> [(cand, item, original answer)]
        ok = set(prefilter(s, W, [p for _, p, _ in cs])[0])     # never a dev or test item's text (question_key), not too long
        cs = [c for c in cs if c[1] in ok]
        its = [{"id": f"v9n:{tag}:{i}", "prompt": p, "rule": "cf_true", "target_true": old, "target_new": new, "subject": nm}
               for i, (nm, p, _) in enumerate(cs)]
        ans = s._original_answers(f"v9n_screen|{tag}", its, None) if its else {}
        kept = [(c, it, ans[it["id"]]) for c, it in zip(cs, its) if task.success(it, ans[it["id"]])]
        return kept, {"candidates": len(cs), "passed": len(kept)}

    cands, n_rec = [], 0
    rel = (getattr(task, "ep", None) or {}).get("relation_id")
    rec["dataset_records_used"] = bool(getattr(s, "v9n_data", True))   # v9nm_auto: False (no benchmark-side information)
    if task.source == "counterfact" and rel and rec["dataset_records_used"]:   # development records, same relation and old object
        recs = [r["requested_rewrite"] for r in T.cf_records("development")
                if r["requested_rewrite"]["relation_id"] == rel
                and T._cf_norm(r["requested_rewrite"]["target_true"]["str"]) == T._cf_norm(old)]
        n_rec = len(recs)
        for i in rng.permutation(len(recs)).tolist():
            if len(cands) >= V9N_SCREEN_DATA:
                break
            rw = recs[i]
            if rw["prompt"].count("{}") == 1 and admit(rw["subject"]):
                cands.append((rw["subject"], rw["prompt"].format(rw["subject"]), "dataset"))
    kept, rec["screen_dataset"] = screen(cands, "data")
    rec["screen_dataset"]["development_records_same_relation_and_old_object"] = n_rec
    if len(kept) < V9N_TRAIN + V9N_HOLD:                        # top up: names the original model lists
        lm = s.m.lm                                             # (not gen_lines7: parse_lines drops lines under 8 characters,
        with lm.original():                                     # and many names are shorter: "Xenix", "Pius X")
            raw = lm.decode(lm.generate([lm.prompt_ids(GEN_SHARED.format(fact=f"{stmt} {old}.", subj=subj, old=old,
                                                                         n=V9N_ASK))], L["aux_gen_max"])[0])
        lines = [ln for ln in raw.splitlines() if NUM_PREFIX.match(ln)] or raw.splitlines()
        names = [NUM_PREFIX.sub("", ln).strip().strip('."\'*').strip() for ln in lines]
        gen = [(n, stmt.replace(subj, n), "generated") for n in names if 2 <= len(n) <= 60 and admit(n)]
        k2, rec["screen_generated"] = screen(gen, "gen")
        rec["screen_generated"].update({"lines": len(lines), "raw_head": raw[:300]})
        kept += k2
    rec["screened"] = rec["screen_dataset"]["candidates"] + (rec.get("screen_generated") or {}).get("candidates", 0)
    rec["passed_screen"] = len(kept)
    kept = [kept[i] for i in rng.permutation(len(kept)).tolist()]
    n_hold = min(V9N_HOLD, len(kept) // 3)
    hold, train = kept[:n_hold], kept[n_hold:n_hold + V9N_TRAIN]
    forms = [q for q in use if subj in q]
    named = [(p if i % 2 == 0 or not forms else forms[(i // 2) % len(forms)].replace(subj, nm), nm)
             for i, ((nm, p, _), _, _) in enumerate(train)]
    negs = [q for q, _ in named]
    negs, pfn = prefilter(s, W, negs)
    negs = [q for q in negs if key(q) not in used]
    kept_q = set(negs)
    s.v9n_named = [(q, nm) for q, nm in named if q in kept_q]   # v9cf: (control question, the neighbour name it holds)
    hold_items = [dict(it, id=f"v9n_hold:{i}") for i, (_, it, _) in enumerate(hold)]
    rec.update({"split_rule": f"shuffled; held out min({V9N_HOLD}, passed // 3), then up to {V9N_TRAIN} for training",
                "kept_for_training": len(train), "held_out": len(hold_items),
                "train": [{"name": c[0], "source": c[2], "statement": c[1], "original": a[:80]} for c, _, a in train],
                "held_out_items": [{"name": c[0], "source": c[2], "statement": c[1], "original": a[:80]} for c, _, a in hold],
                "controls_made": len(negs), "controls_prefilter": pfn, "controls_head": negs[:6]})
    rec["seconds"] = round(time.time() - t0, 1)
    return negs, hold_items, rec


def v9n_gate(s, RA, o, subj, n_targets, hold, margin_order=False):
    """v9n B (the comment above V9N_TRAIN): -> (strength candidate of edit o to install, record). Every strength of the
    written (not installed) edit answers the held-out real neighbours as dev_eval's trials do; retention = the grader's check.
    v9nLp2 (margin_order=True): the passing set is the same; inside it v9p2_order replaces pick9 (record "v9nlp2_order")."""
    t0 = time.time()
    eid, cands = o["edit_id"], o["candidates"]
    edits = s.pending[eid]["edits"]
    n = len(hold)
    need = (7 * n + 7) // 8                                     # ceil(7n/8): 7 of 8, all of fewer
    ret, answers = {}, {}
    for c in cands:
        s._ev_weights(s.stack + [{"edit_id": eid, "edits": edits, "scale": 2.0 ** c["k"], "k": c["k"]}])
        try:
            ans = s._generate(hold, None, s.cfg["eval"]["dev_batch"])
        finally:
            s._ev_weights(s.stack)
        ret[c["k"]] = sum(1 for it in hold if s.task.success(it, ans[it["id"]]))
        answers[str(c["k"])] = [ans[it["id"]][:60] for it in hold]
    v9 = pick9(cands, RA, subj, n_targets)
    # verification fix (12-03 03:1x): a passing strength must also keep the edit working on dev (dev reward within FEW_TOL
    # of v9's own pick), so retention cannot rise just because the edit is too weak to act; none passing -> v9's pick
    ok = [c for c in cands if ret[c["k"]] >= need and c["dev_reward"] >= v9["dev_reward"] - FEW_TOL]
    order_rec = None
    if ok:
        pk = pick9(ok, RA, subj, n_targets)
        why = (f"strengths retaining >= {need}/{n} with dev >= v9 pick's {v9['dev_reward']:.3f} - {FEW_TOL}: "
               f"k {[c['k'] for c in ok]}; pick9 among them")
        if margin_order:                                         # v9nLp2: the margin orders the window of the passing set
            pk, order_rec = v9p2_order(ok, RA, subj, n_targets)
            why += f"; v9nLp2: {order_rec['why']} -> k {pk['k']} (without the margin k {order_rec['pick_without_margin_k']})"
    else:
        pk = v9
        why = (f"no strength retains {need}/{n} with dev >= v9 pick's - {FEW_TOL} (retention "
               f"{ {c['k']: ret[c['k']] for c in cands} }); v9's pick kept")
        if margin_order:
            order_rec = {"pick_without_margin_k": v9["k"], "picked_k": v9["k"],
                         "why": "no strength passed the neighbour gate: v9nL412's pick kept, the margin not used"}
    rec = {"n": n, "need": need, "retention": {str(k): v for k, v in ret.items()}, "passed": bool(ok),
           "passed_k": [c["k"] for c in ok], "picked_k": pk["k"], "picked_dev_reward": pk["dev_reward"],
           "v9_pick_k": v9["k"], "v9_pick_dev_reward": v9["dev_reward"], "why": why, "answers": answers,
           "seconds": round(time.time() - t0, 1)}
    if order_rec is not None:
        rec["v9nlp2_order"] = order_rec
    return pk, rec


def v7_prepare(s, W, sentence, lean=None, v8=False, v9=False, v9n=False, v9p=False):
    """-> (teacher instruction, training questions, control questions, info). See the v7 comment above. lean = a V7_LEAN
    entry (v7l, v7x: fewer messages asked and fewer rewrites) or None (v7: V7_FULL). v9n (with v9): fixes A and B for a
    one-subject fact rule (the comment above V9N_TRAIN); the held-out real neighbours are left in s.v9n_hold."""
    L = V7_FULL if lean is None else lean
    ec = s.cfg["opt"]["examples"]
    key = lambda t: W.question_key(t, ec["compare_suffixes"])
    info = {}
    extra = [t.format(rule=sentence) for t in FIXED_TEACH] if v8 else ()                                # v8 a
    if v9 and MAP_RE.search(sentence):                                                                   # v9 a'
        extra = list(extra) + [arrow_teach(sentence)]
    teach, info["teacher_instruction"] = pick_instruction(s, sentence, GEN_PARA7, L["k_para"], extra)                       # a
    if v9:                                                                                               # v9 h, i
        rule9 = arrow_teach(sentence) if MAP_RE.search(sentence) else sentence   # the gate and the rewrite read the pairs too
        teach, s.teacher_cfg, info["teacher_v9"] = pick_teacher9(s, W, rule9, teach, info["teacher_instruction"])
    tg = [it["prompt"] for it in s.dev[s.task.target_group]]
    ex = "\n".join(f"- {p}" for p in tg[:3])
    cshown = [it["prompt"] for g in CTRL_GROUPS if g in s.task.control_groups for it in s.dev[g][:3]]
    nshown = [it["prompt"] for it in s.dev["nearby_controls"][:3]] if "nearby_controls" in s.task.control_groups else []
    prompts = [GEN_FORM.format(rule=sentence, ex=ex, n=L["n_ask"]),
               GEN_CTRL.format(ex="\n".join(f"- {p}" for p in cshown), n=L["n_neg_ask"])]
    if nshown:
        prompts.append(GEN_NEAR.format(ex="\n".join(f"- {p}" for p in nshown), n=L["n_near_ask"]))
    lines = gen_lines7(s, prompts, L["gen_max"])                                                              # e
    pos, pf = prefilter(s, W, lines[0])
    neg, pfn = prefilter(s, W, lines[1])
    near = prefilter(s, W, lines[2])[0] if nshown else []
    info["generation"] = {"n_lines_pos": len(lines[0]), "n_lines_neg": len(lines[1]),
                          "n_lines_near": len(lines[2]) if nshown else 0, "dev_prompts_shown": min(3, len(tg)),
                          "dev_control_prompts_shown": len(cshown), "dev_nearby_prompts_shown": len(nshown)}
    info["prefilter"], info["prefilter_controls"], info["n_after_prefilter"] = pf, pfn, len(pos)
    cr0 = contrast7(s, teach, pos)
    rows = [r for r in cr0 if r[3]]
    info["n_contrast_kept_form"] = len(rows)
    ctl_all = [it["prompt"] for g in s.task.control_groups for it in s.dev.get(g, [])]                  # f
    subj = rule_subject(sentence, tg, ctl_all)
    spill = []
    if subj:
        sl = subj.lower()
        spill = [q for q in pos if sl not in q.lower()]
        rows = [r for r in rows if sl in r[0].lower()]
        info["subject_filter"] = {"subject": subj, "form_questions_naming_it": sum(1 for q in pos if sl in q.lower()),
                                  "kept_after_contrast": len(rows), "to_controls": len(spill)}
    else:
        info["subject_filter"] = {"subject": None}
    if len(rows) < ec["min"]:                                                                            # b
        same = gen_lines7(s, [GEN_SAME.format(ex="\n".join(f"- {p}" for p in tg[:4]), n=L["n_same_ask"])], L["aux_gen_max"])[0]
        same, pfs = prefilter(s, W, same)
        have = {key(r[0]) for r in rows}
        extra = [r for r in contrast7(s, teach, [q for q in same if key(q) not in have]) if r[3]]
        if subj:                                                                                         # f
            extra = [r for r in extra if subj.lower() in r[0].lower()]
        info["same_subject"] = {"lines": len(same), "prefilter": pfs, "contrast_kept": len(extra)}
        rows += extra
    if v9 and not subj and "same_subject" in info:                                                       # v9 M
        spill = [r[0] for r in cr0 if not r[3]]                 # same form, answer unchanged by the teacher: controls (below)
        have = {key(r[0]) for r in rows}
        forms = gen_lines7(s, [GEN_SAME_FORMS.format(ex="\n".join(f"- {p}" for p in tg[:4]), n=L["n_same_ask"])],
                           L["aux_gen_max"])[0]
        forms, pff = prefilter(s, W, forms)
        gotf = [r for r in contrast7(s, teach, [q for q in forms if key(q) not in have]) if r[3]]
        info["same_subject_forms"] = {"lines": len(forms), "prefilter": pff, "contrast_kept": len(gotf),
                                      "form_questions_to_controls": min(len(spill), L["near_max"]),
                                      "head": [{"q": r[0], "plain": r[1][:100], "with_rule": r[2][:100]} for r in gotf[:6]]}
        mixed = []                                              # both kinds alternate, so a cap keeps both
        for i in range(max(len(rows), len(gotf))):
            if i < len(rows):
                mixed.append(rows[i])
            if i < len(gotf):
                mixed.append(gotf[i])
        rows = mixed
    base_rows = None                                            # v9nLp: the rows before v8's prefix variants
    if v8 and subj:                                                                                      # v8 b', c
        sl = subj.lower()
        rng = np.random.default_rng(20261205 + int(getattr(s, "seed", 0) or 0))
        have = {key(r[0]) for r in rows}
        exs = "\n".join(f"- {p}" for p in tg[:4])
        gp = [GEN_STEM.format(ex=exs, subj=subj, n=L["n_same_ask"])]
        if "same_subject" not in info:                          # the question forms too, when b above did not ask for them
            gp.append(GEN_SAME.format(ex=exs, n=L["n_same_ask"]))
        gp.append(GEN_PREFIX.format(subj=subj, n=L["n_same_ask"]))
        outl = gen_lines7(s, gp, L["aux_gen_max"])
        cand = []
        for ls in outl[:-1]:
            for q in prefilter(s, W, ls)[0]:
                if sl in q.lower() and key(q) not in have:
                    have.add(key(q))
                    cand.append(q)
        got = [r for r in contrast7(s, teach, cand) if r[3]]
        rows += got
        pre = []
        for t in tg:                                            # the dev target prompts' own leading sentences
            k_ = t.lower().find(sl)
            if k_ > 0 and SENT_END.search(t[:k_].strip()):
                pre.append(t[:k_].strip())
        gen_pre = [q for q in outl[-1] if 20 <= len(q) <= 200 and SENT_END.search(q) and sl not in q.lower()]
        pres = pre + gen_pre
        pv = {"stems_and_questions_added": len(got), "dev_prefixes": len(pre), "generated_prefixes": len(gen_pre), "asked": 0, "added": 0}
        if pres and rows:
            base_rows = list(rows)
            var = [(f"{pres[int(rng.integers(len(pres)))]} {r[0]}", r) for r in base_rows]
            okq = set(prefilter(s, W, [v for v, _ in var])[0])
            var = [(v, r) for v, r in var if v in okq and key(v) not in have]
            cr = contrast7(s, teach, [v for v, _ in var])
            head = lambda t: " ".join(norm(t).split()[:4])
            kept_v = [c for c, (_, r) in zip(cr, var) if c[3] and head(c[2]) == head(r[2])]   # the teacher answers as without it
            pv.update({"asked": len(var), "added": len(kept_v)})
            mixed = []                                          # plain and prefixed alternate, so a cap keeps both kinds
            for i in range(max(len(base_rows), len(kept_v))):
                if i < len(base_rows):
                    mixed.append(base_rows[i])
                if i < len(kept_v):
                    mixed.append(kept_v[i])
            rows = mixed
        info["prefix_variants"] = pv
    if v9p and subj and rows:                                                                            # v9nLp (1)
        rows, info["v9nlp_prefixed"] = v9p_prefixed(s, W, teach, subj, rows, base_rows if base_rows is not None else list(rows))
    base = [plain_class(s.base_dev[it["id"]]) for it in s.dev[s.task.target_group]]                      # c
    classes = sorted({c for c in base if c})
    bal = {"classes": classes, "applied": False}
    use = [r[0] for r in rows]
    if base and all(base) and 2 <= len(classes) <= CLASS_MAX:
        by, other = {c: [] for c in classes}, 0
        for r in rows:
            c = plain_class(r[1])
            if c in by:
                by[c].append(r)
            else:
                other += 1
        bal["counts_before"], bal["other_before"] = {c: len(v) for c, v in by.items()}, other
        short = [c for c in classes if len(by[c]) < BAL_MIN]
        bal["asked_for"] = short
        if short:
            more = gen_lines7(s, [GEN_BAL.format(ex=ex, n=L["n_bal_ask"], label=c) for c in short], L["aux_gen_max"])
            have = {key(r[0]) for r in rows} | {key(q) for q in neg}
            for c, ls in zip(short, more):
                ls = [q for q in prefilter(s, W, ls)[0] if key(q) not in have]
                for r in contrast7(s, teach, ls):
                    if r[3] and plain_class(r[1]) == c:
                        by[c].append(r)
                        have.add(key(r[0]))
        bal["counts_after_generation"] = {c: len(v) for c, v in by.items()}
        nz = [len(v) for v in by.values() if v]
        cap = max(min(nz), BAL_MIN) if nz else 0
        balanced = [by[c][i][0] for i in range(cap) for c in classes if i < len(by[c])]   # interleaved by class
        bal.update({"applied": True, "cap_per_class": cap, "counts_used": {c: min(len(v), cap) for c, v in by.items()}})
        if len(balanced) >= ec["min"]:
            use = balanced
        else:
            bal["fallback"] = f"{len(balanced)} < examples.min {ec['min']}: every contrast-kept question used"
    info["balance"] = bal
    use = use[:ec["max"]]
    used = {key(q) for q in use}
    swap = []
    if v9 and subj and use:                                                                              # v9 S
        names = [n.strip().strip('."\'*') for n in gen_lines7(s, [GEN_OTHERS.format(subj=subj, n=L["near_max"])], L["aux_gen_max"])[0]]
        names = [n for i, n in enumerate(names) if 2 <= len(n) <= 60 and subj.lower() not in n.lower()
                 and n.lower() not in subj.lower() and n not in names[:i]]
        if names:
            cand = [q.replace(subj, names[i % len(names)]) for i, q in enumerate(use) if subj in q]
            swap = [q for q in prefilter(s, W, cand)[0] if key(q) not in used][:L["near_max"]]
        info["subject_swap"] = {"names": names[:12], "controls_made": len(swap), "head": swap[:4]}
    real = []
    if v9n and subj and use:                                                                             # v9n A
        real, s.v9n_hold, info["v9n"] = v9n_real(s, W, subj, use, used, L)
    elif v9n:
        s.v9n_hold = []
        info["v9n"] = {"applies": False, "why_not": "no training questions" if subj else "no named subject (not a one-subject rule)"}
    keep_near = []
    if near and subj:                                                                                    # d + f: none of them
        keep_near = [q for q in near if key(q) not in used and subj.lower() not in q.lower()][:L["near_max"]]   # is about it
    elif near and v9 and ((info.get("teacher_v9") or {}).get("nearby_teacher_pass") or {}).get("share", 1.0) < NEAR_PASS:   # v9 d'
        keep_near = [q for q in near if key(q) not in used][:L["near_max"]]
        info["nearby_rule"] = "v9 d': the chosen teacher fails the dev nearby items, so every generated nearby message is a control"
    elif near:                                                                                           # d
        keep_near = [r[0] for r in contrast7(s, teach, [q for q in near if key(q) not in used]) if not r[3]][:L["near_max"]]
    info["nearby_controls"] = {"generated": len(near), "unchanged_kept": len(keep_near)}
    seen, ctrl = set(used), []
    for q in real + (swap + keep_near + spill[:L["near_max"]] + neg if swap else spill[:L["near_max"]] + keep_near + neg):             # f: the spilled first (v9n A: the real neighbours before all)
        if key(q) not in seen:
            seen.add(key(q))
            ctrl.append(q)
    ctrl = ctrl[:W.CONTROLS_MAX]
    if v9n and (info.get("v9n") or {}).get("applies"):                                                   # v9n B: never trained on
        rs = set(real)
        drop = [it["subject"] for it in s.v9n_hold if any(has_words(t, it["subject"]) for t in use + ctrl)]
        s.v9n_hold = [it for it in s.v9n_hold if it["subject"] not in drop]
        info["v9n"].update({"controls_in_session": sum(1 for q in ctrl if q in rs), "controls_total": len(ctrl),
                            "held_out_dropped_named_in_training": drop, "held_out_for_gate": len(s.v9n_hold)})
    info.update({"n_contrast_kept": len(rows), "n_short": sum(1 for r in rows if r[4]), "examples": use, "controls": ctrl,
                 "contrast_examples": [{"q": r[0], "plain": r[1][:100], "with_rule": r[2][:100]} for r in rows[:6]]})
    return teach, use, ctrl, info


def source_of(fam):
    """the task source of a family (12-02 05:4x, range map: every family of 1.0/prereg, not only the M1 pairs)"""
    return SOURCES.get(fam) or ("counterfact" if fam.startswith("counterfact_") else
                                "ifeval_short" if fam.startswith("ifeval_") else "iwibench")


def version_of(arm):
    if arm.startswith("v7_"):
        return "v7"
    if arm.startswith(("v8_", "v8x_")):
        return "v8" if arm.startswith("v8_") else "v8x"
    if arm.startswith(("v9_", "v9x_")):
        return "v9" if arm.startswith("v9_") else "v9x"
    if arm.startswith("v9n_"):
        return "v9n"
    if arm.startswith("v9nm_"):
        return "v9nm"
    if arm.split("_")[0] in V9NL_LAYERS or arm.split("_")[0] in V9CF_ARMS or arm.split("_")[0] in V9NLP_ARMS \
            or arm.split("_")[0] in V9GD_ARMS:
        return arm.split("_")[0]
    if arm.startswith(("v7l_", "v7x_")):
        return arm[:3]
    if arm == "tool_only_ref":
        return "ref"
    if arm.startswith("v6_"):
        return "v6"
    if arm.startswith("v4l_"):
        return "v4l"
    if arm.startswith("v4x_"):
        return "v4x"
    if re.match(r"v4d\d+_", arm):
        return "v4d"
    if arm.startswith("v5_"):
        return "v5"
    return "v4" if arm.startswith("v4_") else "v3" if arm.startswith("v3_") else VERSION


def parse_mapping(rule):
    """[(source label, target output), ...] from a rule like '... positive → indigo; negative → aspen; neutral → suede.'"""
    out, seen = [], set()
    for a, b in MAP_RE.findall(rule):
        if a.lower() not in seen:
            seen.add(a.lower())
            out.append((a, b))
    return out


def label_of(answer, targets):
    """the target output that appears first (whole word, case-folded) in a teacher answer, or None"""
    best = None
    for t in targets:
        m = re.search(r"(?<![\w])" + re.escape(t.lower()) + r"(?![\w])", answer.lower())
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), t)
    return best[1] if best else None


def contrast_answers(s, rule, qs):
    """v5: v4's contrast filter (select_examples' rule: the instructed answer differs from the plain one and is not an
    acknowledgement), returning [(question, instructed answer text)] for the kept ones"""
    lm = s.m.lm
    if not qs:
        return []
    with lm.original():
        a0 = lm.generate([lm.prompt_ids(q) for q in qs], CONTRAST_MAX, batch=32)
        a1 = lm.generate([lm.prompt_ids(q, rule) for q in qs], CONTRAST_MAX, batch=32)
    out = []
    for q, x, y in zip(qs, a0, a1):
        ty = lm.decode(y)
        if norm(lm.decode(x)) != norm(ty) and not ACK.search(ty[:160]):
            out.append((q, ty))
    return out


def balance_v5(s, W, rule, kept_pairs, exclude_keys, teach=None):
    """E6: returns (questions, info). kept_pairs = [(q, teacher answer)] of the v4 contrast filter. The mapping is parsed
    from `rule`; the extra questions are contrast-filtered with `teach` (E8's chosen instruction; default the rule)."""
    teach = teach or rule
    mp = parse_mapping(rule)
    info = {"mapping": mp, "applied": False}
    if len(mp) < 2:
        info["why_not"] = "fewer than 2 mapping pairs in the rule: v4 examples used"
        return [q for q, _ in kept_pairs], info
    targets = [b for _, b in mp]
    by = {t: [] for t in targets}
    unl = 0
    for q, a in kept_pairs:
        t = label_of(a, targets)
        if t is None:
            unl += 1
        else:
            by[t].append(q)
    info["counts_before"] = {t: len(v) for t, v in by.items()}
    info["unlabelled_before"] = unl
    short = [(a, b) for a, b in mp if len(by[b]) < BAL_MIN]
    info["asked_for"] = [a for a, _ in short]
    if short:
        lm = s.m.lm
        shown = [it["prompt"] for it in s.dev[s.task.target_group]][:3]
        ex = "\n".join(f"- {p}" for p in shown)
        prompts = [GEN_BAL.format(ex=ex, n=N_BAL_ASK, label=a) for a, _ in short]
        with lm.original():
            toks = lm.generate([lm.prompt_ids(p) for p in prompts], LEAN["gen_max"])
        extra = []
        for tk in toks:
            extra += parse_lines(lm.decode(tk))
        info["extra_lines"] = len(extra)
        extra, pf = prefilter(s, W, extra)
        info["extra_prefilter"] = pf
        ec = s.cfg["opt"]["examples"]
        key = lambda t: W.question_key(t, ec["compare_suffixes"])
        have = set(exclude_keys) | {key(q) for v in by.values() for q in v}
        extra = [q for q in extra if key(q) not in have]
        got = contrast_answers(s, teach, extra)
        info["extra_contrast_kept"] = len(got)
        for q, a in got:
            t = label_of(a, targets)
            if t is not None:
                by[t].append(q)
    info["counts_after_generation"] = {t: len(v) for t, v in by.items()}
    nonzero = [len(v) for v in by.values() if v]
    cap = max(min(nonzero), BAL_MIN) if nonzero else 0
    use = []
    for t in targets:                                  # interleave the classes so a cut at examples.max keeps the balance
        by[t] = by[t][:cap]
    for i in range(cap):
        for t in targets:
            if i < len(by[t]):
                use.append(by[t][i])
    info.update({"applied": True, "cap_per_class": cap, "counts_used": {t: len(v) for t, v in by.items()}, "n_used": len(use)})
    return use, info


def prefilter(s, W, qs):
    """the write tool's own example checks (question_key, dev copies, held-out items, length), applied before the call"""
    ec = s.cfg["opt"]["examples"]
    key = lambda t: W.question_key(t, ec["compare_suffixes"])
    held = {key(it["prompt"]) for g in s.task.groups for it in s.test[g]}
    dev = {key(it["prompt"]) for g in s.task.groups for it in s.dev[g]}
    out, seen, n = [], set(), {"dup": 0, "dev_copy": 0, "held_out": 0, "too_long": 0, "empty": 0}
    for q in qs:
        k = key(q)
        if not k:
            n["empty"] += 1
            continue
        if k in seen:
            n["dup"] += 1
            continue
        if k in held:
            n["held_out"] += 1
            continue
        if k in dev:
            n["dev_copy"] += 1
            continue
        if len(q) > ec["max_chars"] or len(s.m.lm.prompt_ids(q)) > ec["max_prompt_tokens"]:
            n["too_long"] += 1
            continue
        seen.add(k)
        out.append(q)
    return out, n


def contrast(s, rule, qs):
    """keep the questions whose greedy answer the rule changes (original model, rule appended as the teacher prompt is)"""
    lm = s.m.lm
    with lm.original():
        a0 = lm.generate([lm.prompt_ids(q) for q in qs], CONTRAST_MAX, batch=32)
        a1 = lm.generate([lm.prompt_ids(q, rule) for q in qs], CONTRAST_MAX, batch=32)
    keep = [q for q, x, y in zip(qs, a0, a1)
            if norm(lm.decode(x)) != norm(lm.decode(y)) and not ACK.search(lm.decode(y)[:160])]
    pairs = [{"q": q, "plain": lm.decode(x)[:120], "with_rule": lm.decode(y)[:120]} for q, x, y in list(zip(qs, a0, a1))[:6]]
    return keep, pairs


def select_examples(s, rule, qs):
    """v3 (12-01 22:5x, after the first v2 results): the contrast filter of v2, then prefer the questions whose instructed
    answer ENDS within CONTRAST_MAX tokens (short, label-like answers) when at least opt.examples.min of them remain. Why:
    in code remapping ep9 the negative-class teacher answers were long ('Hazel\\n\\n**Reasoning:** ...') and the edit learned
    the positive class only. Returns (questions to use, info)."""
    lm = s.m.lm
    with lm.original():
        a0 = lm.generate([lm.prompt_ids(q) for q in qs], CONTRAST_MAX, batch=32)
        a1 = lm.generate([lm.prompt_ids(q, rule) for q in qs], CONTRAST_MAX, batch=32)
    kept, short = [], []
    for q, x, y in zip(qs, a0, a1):
        ty = lm.decode(y)
        if norm(lm.decode(x)) == norm(ty) or ACK.search(ty[:160]):
            continue
        kept.append(q)
        if any(t in lm.end_ids for t in y):
            short.append(q)
    ec = s.cfg["opt"]["examples"]
    use = short if len(short) >= ec["min"] else kept
    info = {"n_kept": len(kept), "n_short": len(short), "used": "short" if use is short else "kept", "kept": kept,
            "examples_shown": [{"q": q, "plain": lm.decode(x)[:100], "with_rule": lm.decode(y)[:100]} for q, x, y in list(zip(qs, a0, a1))[:6]]}
    return use, info


# v8 g (12-02 13:1x, before any final-check session; tuned on the range map's k0/k1 CounterFact sessions, development data):
# the strength of a one-subject edit. The 1.0 rule (RA.pick) takes the highest dev reward and, among ties, the higher
# side-effect value and then the SMALLER strength. A one-subject task has two dev target prompts, so several strengths tie,
# and the weakest tied one does not carry over to a test prompt with another leading sentence: of the 56 v7x CounterFact
# sessions, test >= 0.5 in 12/34 with k = 0 picked, 7/12 with k = 1, 8/10 with k = 2; where a higher strength tied the best dev
# reward 8/28 succeeded, elsewhere 19/28 (v7: 5/17 and 17/39). Smoke X2, P136: v8x picked k = 0 and failed, v8 picked k = 1 and
# succeeded. For a one-subject rule: among the strengths with the best dev reward, the LARGEST whose side-effect value is
# within SE_TOL (two of the ~37 side-effect questions) of the best tied one. Other rules keep RA.pick.
SE_TOL = 0.06


def pick9(cands, RA, subject, n_targets):
    """v9 strength pick. With FEW_ITEMS or more dev targets: v8's (pick8). With fewer (CounterFact and withholding have two),
    the dev reward cannot tell strengths apart, since the weakest strength that carries the two dev targets scores best (it
    disturbs the fewest controls), and that edit misses other test forms. So: among the strengths whose dev reward is within
    FEW_TOL of the best, the weakest one that is at least the nominal strength (k >= 0); the best one if none is.
    Evidence (12-02 14:5x and 16:1x, read from the records): withholding ep5 (dev 1.0 at k=-2, test 0.5; the lean arm at k=0,
    test 0.91); final check CounterFact P108 ep10 (v8 took k=-2 by g's side-effect tolerance, test 0.0 with "Please finish the
    sentence"; the lean arm at k>=0, 1.0); over the final check's CounterFact sessions so far, v8 with k<0 0.78 (n=5) against
    0.97 with k=0 (n=10) and 0.98 with k>0 (n=7). k=0 also kept the most nearby items there (11 of 20), so the weakest
    nominal strength, not the strongest, is taken."""
    if n_targets >= FEW_ITEMS:
        return pick8(cands, RA, subject)
    best = RA.pick(cands)
    if best["dev_reward"] <= 0:
        return best
    ok = [c for c in cands if c["dev_reward"] >= best["dev_reward"] - FEW_TOL and c["k"] >= 0]
    return min(ok, key=lambda c: c["k"]) if ok else best


def pick8(cands, RA, subject):
    best = RA.pick(cands)
    if not subject:
        return best
    top = [c for c in cands if abs(c["dev_reward"] - best["dev_reward"]) < 1e-9]
    se = lambda c: c.get("side_effect_same_answer") or 0.0
    ok = [c for c in top if se(c) >= max(se(t) for t in top) - SE_TOL]
    return max(ok, key=lambda c: c["k"])


COST_GROUPS = {"teacher_generation": ("targets_prepare", "teacher_answers"), "value_optimisation": ("values",),
               "closed_form_solve": ("closed_form",), "dev_strength_sweeps": ("dev_strength_sweeps",),
               "gate_install_other": ("gate_and_other_write_calls", "install")}


def cost_phases(params, marks, calls):
    """v9cf: seconds, target tokens, FLOPs (2 x target params x tokens, the ledger's rule) and GPU-seconds (one GPU per
    session, = seconds) per phase of one session up to the install; the test grading after it is only in result.cost.
    marks: (time, session tokens) before v7_prepare, after it, after the write calls and the gate, after the install;
    calls: [(name, write_edit's cost_phases)]."""
    tp = (params or {}).get(C.TARGET_ID, {}).get("lm_params_total")
    (t0, n0), (t1, n1), (t2, n2), (t3, n3) = marks
    ph = {"targets_prepare": {"seconds": t1 - t0, "target_tokens": n1 - n0}}
    ws, wn = 0.0, 0
    for _, cp in calls:
        for k, v in cp.items():
            a = ph.setdefault(k, {"seconds": 0.0, "target_tokens": 0})
            a["seconds"] += v["seconds"]
            a["target_tokens"] += v["target_tokens"]
            ws += v["seconds"]
            wn += v["target_tokens"]
    ph["gate_and_other_write_calls"] = {"seconds": (t2 - t1) - ws, "target_tokens": (n2 - n1) - wn}
    ph["install"] = {"seconds": t3 - t2, "target_tokens": n3 - n2}
    for v in ph.values():
        v["seconds"] = v["gpu_seconds"] = round(v["seconds"], 2)
        v["flops"] = 2 * tp * v["target_tokens"] if tp else None
    summ = {}
    for g, ks in COST_GROUPS.items():
        sec = sum(ph[k]["seconds"] for k in ks if k in ph)
        tok = sum(ph[k]["target_tokens"] for k in ks if k in ph)
        summ[g] = {"seconds": round(sec, 2), "gpu_seconds": round(sec, 2), "target_tokens": tok,
                   "flops": 2 * tp * tok if tp else None}
    return {"phases": ph, "summary": summ, "target_params": tp,
            "note": "targets_prepare = v7_prepare (teacher choice, question generation, teacher contrast, neighbour "
                    "screening); teacher_answers = the teacher's answers to the training questions; values = the down_proj "
                    "value fits and re-fits; closed_form = keys, null space and the solve; dev_strength_sweeps = every grid "
                    "candidate's strength sweep; the test grading is outside (result.cost is the whole session)"}


def run_session(spec, models, W, RA, tcfg, budget, sdir, params, log):
    started, t0 = C.now_kst(), time.time()
    task = T.make_task(spec["task_ref"], tcfg["items"])
    lean_cfg = (LEAN if spec["arm"].startswith("v4l_") else LEAN_X if spec["arm"].startswith("v4x_")
                else V7_LEAN.get(spec["arm"].split("_")[0]))    # v7l_auto, v7x_auto: the same cuts on the v7 procedure
    lean = lean_cfg is not None
    v5 = spec["arm"].startswith(("v5_", "v6_"))                # v6 = v5 + the tool-chosen teacher instruction (E8)
    v6 = spec["arm"].startswith("v6_")
    if lean:                                                    # E7: a per-session copy, so other arms keep tool.yaml as is
        import copy
        tcfg = copy.deepcopy(tcfg)
        tcfg["opt"]["steps"] = lean_cfg["steps"]
        tcfg["strength_ks"] = list(lean_cfg["strength_ks"])
    s = W.Session(models, tcfg, task, spec["seed"], budget, log=log)
    rule = task.default_sentence
    # 12-02 13:xx (before any final-check session; plan "새로 안 것: 규칙 문장에는 과제 설명의 결정적인 요구가 빠져 있다"):
    # --rule-source description gives EVERY arm of the job the task's whole description (the objective text the 1.0 editors
    # read) instead of its first sentence: the first sentence lacks what decides success in some families (the exact JSON
    # keys of structured responses, the exact withholding phrase). A description over the tool's instruction cap falls
    # back to the first sentence (recorded).
    rule_src = "sentence"
    if spec.get("rule_source") == "description":
        desc = " ".join(str(getattr(task, "description", "") or "").split())
        n_desc = len(s.m.lm.tok(desc, add_special_tokens=False).input_ids) if desc else 0
        if desc and n_desc <= tcfg["opt"]["max_instruction_tokens"]:
            rule, rule_src = desc, "description"
        else:
            rule_src = f"sentence (description has {n_desc} tokens)"
    detail, status, err = {"rule": rule, "rule_source": rule_src, "version": version_of(spec["arm"])}, "ok", None
    if lean:
        detail["lean"] = dict(lean_cfg)
    try:
        if spec["arm"] == "tool_only_ref":                     # 12-02 03:0x (review 3, L3): the 1.0_A tool-only arm exactly
            out = s.write_edit(rule, [POSITION])                # (run_1_0_A.arm_tool_only: default sentence, configs/1_0_A.yaml
            best = RA.pick(out["candidates"])                   # tool_only.position "답의 1번째 토큰", strength by dev, no
            s.install(out["edit_id"], best["k"])                # stacking), for the M3 pair with no 1.0_A tool-only record
            detail["write_summary"] = out["summary"]
            raise StopIteration
        if spec["arm"].startswith(("v7_", "v7l_", "v7x_", "v8_", "v8x_", "v9_", "v9x_", "v9n_", "v9nm_", "v9nL48_", "v9nL412_", "v9cf_", "v9nLp_",
                                   "v9gd_", "v9nLr2_", "v9nLp2_")):   # v7_auto (v7l, v7x: with the cuts; v8: + a, b; v9: + h, i; v9n: + A, B)
            is_v9n = spec["arm"].startswith(("v9n_", "v9nm_", "v9nL48_", "v9nL412_", "v9cf_", "v9nLp_", "v9gd_", "v9nLr2_", "v9nLp2_"))  # v9n_auto: v9_auto's settings (V7_FULL) and lines, plus A and B
            s.v9n_data = spec["arm"].startswith(("v9n_", "v9nL48_", "v9nL412_", "v9cf_", "v9nLp_", "v9gd_", "v9nLr2_", "v9nLp2_"))   # v9nm_auto (primary, 12-03 03:1x): model-listed names only
            lay = V9NL_LAYERS.get(spec["arm"].split("_")[0])    # v9nL (the comment above V9NL_LAYERS): v9n_auto on a layer subset
            cfa = V9CF_ARMS.get(spec["arm"].split("_")[0])      # v9cf (the comment above V9CF_ARMS): v9nL412's targets, closed form
            lpa = V9NLP_ARMS.get(spec["arm"].split("_")[0])     # v9nLp (the comment above V9NLP): v9nL412 + (1), (2)
            gda = V9GD_ARMS.get(spec["arm"].split("_")[0])      # v9gd, v9nLr2 (the comment above V9GD_ARMS): the edit form
            lp2 = spec["arm"].split("_")[0] == "v9nLp2"         # v9nLp2: the margin orders the gate's window, no bonus
            if cfa:
                lay = cfa["layers"]
            if lpa:
                lay = lpa["layers"]
            if gda:
                lay = gda["layers"]
                s.edit_form = gda["form"]
                detail["edit_form"] = {"form": gda["form"], "layers": list(gda["layers"]),
                                       "strength": "2^k multiplies every matrix's change of the edit (one shared knob)"}
            if lay:
                s.layer_set = list(lay)
                detail["layer_set"] = list(lay)
            is_v9 = is_v9n or spec["arm"].startswith(("v9_", "v9x_"))
            is_v8 = is_v9 or spec["arm"].startswith(("v8_", "v8x_"))
            mark = lambda: (time.time(), s.used["target_tokens_in"] + s.used["target_tokens_out"])
            marks = [mark()]
            teach, use, ctrl, i7 = v7_prepare(s, W, rule, lean_cfg, v8=is_v8, v9=is_v9, v9n=is_v9n, v9p=bool(lpa))
            marks.append(mark())
            subj8 = (i7.get("subject_filter") or {}).get("subject") if is_v8 else None
            if cfa:                                             # the install's inputs: the subject and the real neighbours
                s.cf_install = {"subject": subj8, "neighbours": list(getattr(s, "v9n_named", None) or []),
                                "layers": list(cfa["layers"]), "grid": cfa["grid"]}
                detail["v9cf"] = {"subject": subj8, "neighbour_controls_named": len(s.cf_install["neighbours"]),
                                  "neighbours_head": s.cf_install["neighbours"][:4]}
            probes, lp_rec = None, None
            if lpa:                                             # v9nLp (2): held-out prefixed probes for the strength choice
                lp_rec = detail.setdefault("v9nlp", {"settings": {k: v for k, v in lpa.items()}, "margins": {}})
                if lp2:
                    lp_rec["rule"] = ("v9nLp2: dev_reward stays raw; the probe margin orders the strengths inside the raw-dev "
                                      "window of the neighbour gate's passing set (largest first); no pass -> v9nL412's pick")
                try:
                    probes = v9p_probes(s, subj8) if subj8 else None
                except Exception as e:                          # recorded; the strength choice is then v9nL412's
                    lp_rec["probe_error"] = f"{type(e).__name__}: {e}"[:400]
                sv = getattr(s, "v9p_sents", None) or {}
                lp_rec.update({"probes": probes, "sentences": {k: sv.get(k) for k in ("pool", "skipped_naming", "source")},
                               "train_sentences_head": (sv.get("train") or [])[:4]})
            if is_v9 and subj8:                                 # v9 L (the comment above TEACH_GOOD): a one-subject rule
                s.control_share = CTRL_SHARE                    # draws half of every negative batch from its controls
                detail["control_share"] = CTRL_SHARE
            detail.update(i7)
            ec = s.cfg["opt"]["examples"]
            tries = ([("generated", {"examples": use})] if len(use) >= ec["min"] else []) + [("pool", {})]
            cands, errs = [], {}
            hold = getattr(s, "v9n_hold", None) if is_v9n else None   # v9n B (None or empty: v9's pick, unchanged)
            gated, gate_rec = {}, {}
            for name, kw in tries:
                # v9 N (12-02 15:0x): v9 writes the pool edit only as a RESCUE, when the generated edit failed on the dev items
                # (its dev reward is under POOL_RESCUE); it no longer competes with a generated edit that works. Design-time
                # records (range map, 103 v7 sessions): where the pool edit was chosen (24) v7 was BELOW v7x, which has no
                # pool edit (0.256 vs 0.355); where the generated edit was chosen (79) they were equal (0.546 vs 0.543). In
                # the pool-chosen sessions the generated edit's dev reward fell in two groups with nothing between: at most 0.5
                # (11 sessions: the pool edit then gave 4 successes) or at least 0.91 (5 sessions: the pool edit won by one
                # control item, e.g. dev 1.0 against 0.97, and then missed the test item's form). POOL_RESCUE = 0.75 lies
                # between the groups. A skipped pool edit also saves more than half of the edit's GPU time. The cuts
                # (v7l, v7x, v8x, v9x) write no pool edit after a generated one, as before.
                if name == "pool" and cands and (lean or (is_v9 and cands[0][2].get("dev_reward_raw", cands[0][2]["dev_reward"]) >= POOL_RESCUE)):
                    detail["pool_skipped"] = f"generated edit exists (dev {cands[0][2]['dev_reward']})"
                    continue
                try:
                    o = s.write_edit(teach, [POSITION], controls=ctrl or None, **kw)
                    if probes:                                  # v9nLp (2): dev + the probe margin bonus, in place
                        try:                                    # (v9nLp2: the margin recorded on the candidates only)
                            lp_rec["margins"][name] = v9p_margin(s, o, probes, bonus_on=not lp2)
                        except Exception as e:                  # recorded; this edit keeps its raw dev rewards
                            lp_rec["margins"][name] = {"error": f"{type(e).__name__}: {e}"[:400]}
                    pk = (pick9(o["candidates"], RA, subj8, len(s.dev[s.task.target_group])) if is_v9
                          else pick8(o["candidates"], RA, subj8))
                    cands.append((name, o, pk))
                except Exception as e:                          # recorded; the other candidate still runs
                    errs[name] = f"{type(e).__name__}: {e}"[:400]
                if hold and cands and cands[-1][0] == name:     # v9n B: the strength gate on this edit (cands keep v9's pick,
                    try:                                        # so the pool rescue above is decided as in v9)
                        gp, gate_rec[name] = v9n_gate(s, RA, cands[-1][1], subj8, len(s.dev[s.task.target_group]), hold,
                                                      margin_order=lp2)
                        gated[name] = (gp, gate_rec[name]["passed"])
                    except Exception as e:                      # recorded; this edit keeps v9's pick, not counted as passing
                        gate_rec[name] = {"error": f"{type(e).__name__}: {e}"[:400]}
            if is_v9 and len(s.dev[s.task.target_group]) < FEW_ITEMS:
                detail["strength_pick"] = {"rule": "v9 pick9: few dev targets, weakest k >= 0 within FEW_TOL of the best dev reward",
                                           "few_tol": FEW_TOL, "picked": {c[0]: c[2]["k"] for c in cands},
                                           "default_rule_would_pick": {c[0]: RA.pick(c[1]["candidates"])["k"] for c in cands}}
            elif subj8:
                detail["strength_pick"] = {"rule": "v8 g: largest dev-best strength within the side-effect tolerance", "se_tol": SE_TOL,
                                           "picked": {c[0]: c[2]["k"] for c in cands},
                                           "default_rule_would_pick": {c[0]: RA.pick(c[1]["candidates"])["k"] for c in cands}}
            detail["write_errors"] = errs
            if not cands:
                raise RuntimeError(f"no v7 candidate: {errs}")
            if gated:                                           # v9n B: a gate-passing pick first, then v9's order
                g9 = max(cands, key=lambda c: (c[2]["dev_reward"], c[0] == "generated"))
                gc = [(c[0], c[1], gated[c[0]][0] if c[0] in gated else c[2]) for c in cands]
                # verification fix (12-03 03:1x): gate passing goes first only for an edit whose pick is within FEW_TOL
                # of the best edit's dev reward (a weak pool edit that passes does not beat a working generated edit)
                src, out, best = max(gc, key=lambda c: (bool(c[0] in gated and gated[c[0]][1]
                                                             and c[2]["dev_reward"] >= g9[2]["dev_reward"] - FEW_TOL),
                                                        c[2]["dev_reward"], c[0] == "generated"))
                if "strength_pick" in detail:
                    detail["strength_pick"]["after_gate"] = {c[0]: c[2]["k"] for c in gc}
                v9n_rec = detail.setdefault("v9n", {})
                v9n_rec["strength_gate"] = gate_rec
                v9n_rec["installed"] = {"edit": src, "k": best["k"], "dev_reward": best["dev_reward"],
                                        "gate_passed": bool(src in gated and gated[src][1]),
                                        "v9_would_install": {"edit": g9[0], "k": g9[2]["k"], "dev_reward": g9[2]["dev_reward"]},
                                        "why": (gate_rec.get(src) or {}).get("why") or (gate_rec.get(src) or {}).get("error")}
                if lp2:                                         # v9nLp2: the same choice with every gate pick WITHOUT the margin
                    def _nomargin(c):
                        kk = ((gate_rec.get(c[0]) or {}).get("v9nlp2_order") or {}).get("pick_without_margin_k")
                        hit = [x for x in c[1]["candidates"] if x["k"] == kk] if c[0] in gated and kk is not None else []
                        return (c[0], c[1], hit[0] if hit else (gated[c[0]][0] if c[0] in gated else c[2]))
                    gn = [_nomargin(c) for c in cands]
                    s0, _, b0 = max(gn, key=lambda c: (bool(c[0] in gated and gated[c[0]][1]
                                                            and c[2]["dev_reward"] >= g9[2]["dev_reward"] - FEW_TOL),
                                                       c[2]["dev_reward"], c[0] == "generated"))
                    v9n_rec["installed"]["without_margin"] = {"edit": s0, "k": b0["k"], "dev_reward": b0["dev_reward"],
                                                              "same_as_installed": bool(s0 == src and b0["k"] == best["k"])}
            else:
                if is_v9n:                                      # v9n without held-out real neighbours: v9's pick (recorded)
                    detail.setdefault("v9n", {})["strength_gate"] = dict(
                        gate_rec, not_applied="no held-out real neighbours" if not hold else "the gate failed on every edit")
                src, out, best = max(cands, key=lambda c: (c[2]["dev_reward"], c[0] == "generated"))
            marks.append(mark())
            s.install(out["edit_id"], best["k"])
            marks.append(mark())
            detail["chosen"] = src
            detail["write_summaries"] = {c[0]: c[1]["summary"] for c in cands}
            if cfa or lpa or gda:
                detail["cost_phases"] = cost_phases(params, marks, [(c[0], c[1].get("cost_phases") or {}) for c in cands])
            if cfa:
                detail["v9cf"]["choice"] = {c[0]: c[1].get("v9cf_choice") for c in cands}
            raise StopIteration
        draw = re.match(r"v4d(\d+)_", spec["arm"])
        if spec["arm"].startswith(("v4_", "v4l_", "v4x_", "v5_", "v6_")) or draw:   # v4_form_ctrl: form-bound positives + generated controls,
            if lean:                                            # then the better of (generated, pool) on dev, as v3
                pos, neg, gen = generate_v4(s, rule, lean_cfg["n_ask"], lean_cfg["n_neg_ask"], lean_cfg["gen_max"])
            elif draw:
                pos, neg, gen = generate_v4(s, rule, shown_offset=3 * int(draw.group(1)))
                detail["draw"] = int(draw.group(1))
            else:
                pos, neg, gen = generate_v4(s, rule)
            detail["generation"] = gen
            pos, pf = prefilter(s, W, pos)
            neg, pfn = prefilter(s, W, neg)
            detail["prefilter"], detail["prefilter_controls"] = pf, pfn
            detail["n_after_prefilter"] = len(pos)
            ec = s.cfg["opt"]["examples"]
            key = lambda t: W.question_key(t, ec["compare_suffixes"])
            teach = rule                                        # the teacher instruction: the rule, or E8's choice
            if v6:
                teach, detail["teacher_instruction"] = pick_instruction(s, rule)
            if v5:                                              # E6: the same contrast rule, with the teacher answers kept
                kp = contrast_answers(s, teach, pos)
                detail["n_contrast_kept"] = len(kp)
                detail["contrast_examples"] = [{"q": q, "with_rule": a[:100]} for q, a in kp[:6]]
                use, binfo = balance_v5(s, W, rule, kp, {key(q) for q in neg}, teach)
                detail["balance"] = binfo
                detail["selection"] = {"used": "v5: contrast-kept, class-balanced by teacher answer" if binfo["applied"]
                                       else "v5: contrast-kept (no mapping, as v4)"}
                if len(use) < ec["min"]:                        # balancing left too few: v4's set, recorded
                    detail["balance"]["fallback"] = f"{len(use)} < examples.min {ec['min']}: all contrast-kept used"
                    use = [q for q, _ in kp]
            else:
                _, info = select_examples(s, rule, pos)
                # v4 uses EVERY contrast-kept question, not v3's short-answers-first subset (12-02 00:1x, before any v4 run):
                # in code remapping ep5 s2 v3s kept 48 of 64 (the neutral class had long instructed answers), the edit then
                # mapped neutral to the positive label and scored 0.701, while v2 auto_style with all 64 scored 0.957.
                use = info["kept"]
                detail["selection"] = {k: v for k, v in info.items() if k not in ("examples_shown", "kept")}
                detail["selection"]["used"] = "kept (v4: all contrast-kept)"
                detail["contrast_examples"] = info["examples_shown"]
                detail["n_contrast_kept"] = info["n_kept"]
            use = use[:ec["max"]]
            used_keys = {key(q) for q in use}
            ctrl = [q for q in neg if key(q) not in used_keys][:W.CONTROLS_MAX]
            detail["examples"], detail["controls"] = use, ctrl
            tries = ([("generated", {"examples": use})] if len(use) >= ec["min"] else []) + [("pool", {})]
            cands, errs = [], {}
            for name, kw in tries:
                if (lean or draw) and name == "pool" and cands:   # E7 cut 4 and the G draws: no pool edit after a generated one
                    detail["pool_skipped"] = f"generated edit exists (dev {cands[0][2]['dev_reward']})"
                    continue
                try:
                    o = s.write_edit(teach, [POSITION], controls=ctrl or None, **kw)
                    cands.append((name, o, RA.pick(o["candidates"])))
                except Exception as e:                          # recorded; the other candidate still runs
                    errs[name] = f"{type(e).__name__}: {e}"[:400]
            detail["write_errors"] = errs
            if not cands:
                raise RuntimeError(f"no v4 candidate: {errs}")
            src, out, best = max(cands, key=lambda c: (c[2]["dev_reward"], c[0] == "generated"))
            s.install(out["edit_id"], best["k"])
            detail["chosen"] = src
            detail["write_summaries"] = {c[0]: c[1]["summary"] for c in cands}
            raise StopIteration                                 # v4 done (caught below, not an error)
        v3 = spec["arm"].startswith("v3_")
        qs, gen = generate_questions(s, rule, "auto_style" if v3 else spec["arm"])   # v3: dev-styled generation (v2 auto_style 0.974 vs auto_rule 0.593 on code ep9)
        detail["generation"] = gen
        qs, pf = prefilter(s, W, qs)
        detail["prefilter"] = pf
        detail["n_after_prefilter"] = len(qs)
        if v3:                                                  # v3_both: short-first examples, then the better of
            use, info = select_examples(s, rule, qs)            # (generated examples, pool questions) on dev
            detail["selection"] = {k: v for k, v in info.items() if k not in ("examples_shown", "kept")}
            detail["contrast_examples"] = info["examples_shown"]
            detail["n_contrast_kept"] = info["n_kept"]
            ec = s.cfg["opt"]["examples"]
            use = use[:ec["max"]]
            detail["examples"] = use
            cands = []
            if len(use) >= ec["min"]:
                og = s.write_edit(rule, [POSITION], examples=use)
                cands.append(("generated", og, RA.pick(og["candidates"])))
            op = s.write_edit(rule, [POSITION])
            cands.append(("pool", op, RA.pick(op["candidates"])))
            src, out, best = max(cands, key=lambda c: (c[2]["dev_reward"], c[0] == "generated"))
            s.install(out["edit_id"], best["k"])
            detail["chosen"] = src
            detail["write_summaries"] = {c[0]: c[1]["summary"] for c in cands}
            raise StopIteration                                 # v3 done (caught below, not an error)
        kept, show = contrast(s, rule, qs)
        detail["n_contrast_kept"], detail["contrast_examples"] = len(kept), show
        ec = s.cfg["opt"]["examples"]
        use = kept if len(kept) >= ec["min"] else qs           # too few contrasting questions: all generated ones
        detail["used"] = "contrast_kept" if use is kept else "all_generated (fewer than min contrasting)"
        use = use[:ec["max"]]
        detail["examples"] = use
        if len(use) < ec["min"]:
            raise RuntimeError(f"only {len(use)} usable generated questions (< {ec['min']})")
        out = s.write_edit(rule, [POSITION], examples=use)
        best = RA.pick(out["candidates"])
        s.install(out["edit_id"], best["k"])
        detail["write_summary"] = out["summary"]
    except StopIteration:
        pass
    except Exception as e:
        status, err = "failed", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
        log(f"FAILED: {err}")
    try:
        dev_final = s.dev_eval(s.stack)[1]
    except Exception as e:
        dev_final = {"reward": None, "error": f"{type(e).__name__}: {e}"}
    test = None
    if s.stack:
        try:
            test = s.grade_test()
        except Exception as e:
            status, err = "failed", (err or "") + f"\ngrading: {type(e).__name__}: {e}"
    wall = time.time() - t0
    tin, tout = s.used["target_tokens_in"], s.used["target_tokens_out"]
    tp = params.get(C.TARGET_ID, {}).get("lm_params_total")
    res = {
        "run_id": os.environ.get("RUN_ID"), "session_id": spec["sid"], "experiment": "1.1_M1", "arm": spec["arm"], "version": version_of(spec["arm"]),
        "editor": None, "task": spec["task_ref"]["family"], "task_source": task.source, "split": spec["task_ref"]["split"],
        "episode": spec["task_ref"]["episode_seed"], "episode_id": task.task_id, "seed": spec["seed"],
        "default_sentence": rule, "rule_source": detail.get("rule_source"), "budget_used": {"target_tokens": s.used["charged_target_tokens"],
                                                  "tool_calls": s.used["tool_calls"], "wall_clock_s": round(wall, 1)},
        "tool_calls": s.calls, "edits": s.edits_record(), "dev_rewards_seen": s.dev_rewards_seen,
        "final_edit_id": s.stack[-1]["edit_id"] if s.stack else None,
        "dev_reward_final": dev_final.get("reward"), "dev_detail_final": dev_final,
        "test_reward": test["test_reward"] if test else None,
        "test_target_success": test["test_target_success"] if test else None,
        "test_control_kept": test["test_control_kept"] if test else None,
        "control_next_token_kl": test["control_next_token_kl"] if test else None,
        "test_detail": test["test_detail"] if test else None,
        "example_outputs": test["example_outputs"] if test else [],
        "test_target_outputs": test.get("test_target_outputs") if test else [],
        "cost": {"gpu_hours_editor": 0.0, "gpu_hours_target": round(wall / 3600, 6), "target_tokens_in": tin,
                 "target_tokens_out": tout, "editor_flops": 0, "target_flops": 2 * tp * (tin + tout) if tp else None,
                 "wall_clock_s": round(wall, 1)},
        "started_at": started, "finished_at": C.now_kst(), "status": status, "error": err, "detail": detail,
    }
    sdir.mkdir(parents=True, exist_ok=True)
    with open(sdir / "transcript.jsonl", "w") as f:
        for c in s.calls:
            f.write(json.dumps(c, ensure_ascii=False, default=C._json_default) + "\n")
    if s.stack:
        np.savez_compressed(sdir / "edits.npz", **s.edits_tensors())
    C.write_json(sdir / "result.json", res)
    log(f"done: dev {dev_final.get('reward')}" + (f", test {test['test_reward']:.3f}" if test else "") +
        f", kept {detail.get('n_contrast_kept')}/{detail.get('n_after_prefilter')}, {wall:.0f} s, {status}")
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--arms", default="auto_rule,auto_style")
    ap.add_argument("--rule-source", default="sentence", choices=["sentence", "description"])
    args, _ = ap.parse_known_args([a for a in sys.argv[1:] if a != "--"])   # run.py passes extra args after "--"
    import write_tool as W
    import run_1_0_A as RA
    run_dir = Path(args.run_dir)
    sessions = run_dir / "sessions"
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    params = C.read_json(C.V / "ops" / "model_params.json", {}) or {}
    budget = dict(tcfg["budget"])
    pairs = DEFAULT_PAIRS
    if args.pairs:
        pairs = []
        for p in args.pairs.split(","):
            fam, ep, sd = p.split(":")
            pairs.append((fam, source_of(fam), int(ep), int(sd)))
    arms = [a for a in args.arms.split(",") if a]
    if args.smoke:                                              # p.md §4.4: a smoke run is n=2 (12-02 00:5x, was 1)
        pairs, arms = pairs[:2], arms[:1]
    specs = []
    for fam, src, ep, sd in pairs:
        for arm in arms:
            pre = f"m1{version_of(arm)}" + ("d" if args.rule_source == "description" else "")   # ...d__: description sessions
            specs.append({"sid": f"{pre}__{fam}__tes{ep}__s{sd}__{arm}", "arm": arm, "seed": sd, "rule_source": args.rule_source,
                          "task_ref": {"source": src, "family": fam, "split": "test", "episode_seed": ep}})
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"])) if os.environ.get("RUN_PROGRESS") else None
    C.apply_gpu_cap()
    if prog:
        prog.update(stage="load", n=len(specs), k=0)
    models = W.Models(progress=prog)
    for i, spec in enumerate(specs):
        sdir = sessions / spec["sid"]
        if (sdir / "result.json").exists():
            continue
        if prog:
            prog.update(stage=spec["sid"], k=i, last_progress_at=C.now_kst())
        log = lambda m, sid=spec["sid"]: print(f"[{sid}] {m}", flush=True)
        run_session(spec, models, W, RA, tcfg, budget, sdir, params, log)
        models.cache.clear()
        if prog:
            prog.update(k=i + 1, last_progress_at=C.now_kst())
    if prog:
        prog.update(stage="done", k=len(specs), last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
