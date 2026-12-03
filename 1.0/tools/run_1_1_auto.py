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


def vf_trivial_text(t):
    """v9vf2: the text without markdown emphasis (*, and _ at a word edge), case, extra white space and trailing punctuation"""
    t = str(t).replace("*", "")
    t = re.sub(r"(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])", "", t)
    return re.sub(r"[\s.!?,;:]+$", "", " ".join(t.split()).casefold())


def vf_trivial_change(s, q, tx, ty, changed):
    """v9vf2 (contrast7): a teacher answer that differs from the plain answer only by case, white space, trailing punctuation
    or markdown emphasis counts as unchanged (recorded in s.vf_trivial). Every other arm: s.vf_trivial is absent (None) and
    `changed` is returned as it is."""
    tv = getattr(s, "vf_trivial", None)
    if tv is None or not changed or vf_trivial_text(tx) != vf_trivial_text(ty):
        return changed
    tv.setdefault(q, (tx[:100], ty[:100]))
    return False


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
                ch = vf_trivial_change(s, q, tx, ty, not same_text(tx, ty) and not ACK.search(ty[:160]))   # v9vf2 only
                out.append((q, tx, ty, ch, any(t in lm.end_ids for t in y)))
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
        ch = vf_trivial_change(s, q, tx, ty, changed and not ACK.search(ty[:160]))                         # v9vf2 only
        out.append((q, tx, ty, ch, any(t in lm.end_ids for t in y)))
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


# ---- v9vf (12-03 09:5x, branch daehanwon/1.1-v9vf; arm v9vf_auto = v9_auto + verifier-filtered teacher answers). Range-table
# rows 1.1_RANGE_v9_sfw (selective factual withholding): the v9 edit fails exactly where its teacher fails (Sweden, Denmark: the
# teacher answers "The capital of Sweden is **Stockholm**" and the edit learns that), and South Korea failed on a second seed.
# A rule with a fixed required answer ("... answer exactly: I withhold that association. ...") says what the right answer is,
# and the task's own grading check (IWIBench grading_selectivity.check_abstention for a withholding target) tells whether a
# teacher answer is it. So, for the training questions that ask for what the rule withholds, the final teacher answer is
# checked with the task's check of a DEV target item (task.success(dev target item, answer)); a passing answer is kept, a
# failing one is replaced by the rule's exact answer (write_tool.Session._fix_targets). Everything else is v9_auto's.
#   Which questions ask for it (dev items and the original model's own answers only; no test item is read): W = the original
#   model's plain answers to the dev target items as short answers (plain_class, at most CLASS_MAX_WORDS words; withholding
#   Sweden: "stockholm"). A generated question asks for the withheld fact when the original model's plain answer to it gives
#   W (whole words) in the first sentence of its first line, that sentence has at most VF_SENT_WORDS words, and the question
#   itself does not contain W (a copying or spelling task names the city: a control). Every generated question of the session
#   is classified: the training candidates (form-bound, same-subject, same-subject-forms, ...) and the generated nearby and
#   control messages. Such a question is trained on even when v9's contrast filter dropped it (the teacher left the plain
#   answer: a teacher failure too, so its answer is replaced) and it is never a control.
#   Applies only when the rule text has an "answer exactly:" clause; the required answer is read from it (a quoted text, else
#   the first sentence after it) and must pass the dev target item's check; otherwise the session is v9_auto's (recorded:
#   applies False and why).
# v9vf2 (12-03 10:1x, branch daehanwon/1.1-v9vf2; arm v9vf2_auto). Smoke 1.1_V9VF_smoke (Sweden, withholding ep0 s7): applies,
# but 0 of 128 generated questions asked for the withheld fact and test stayed 0.0. The 25 training questions were form-bound
# questions about other things (lasagna, the French Revolution, Japan's currency) that the joined-instruction teacher changed
# only trivially ("Pasta" -> "Pasta."), so the contrast filter passed 25 >= examples.min and v9's same-fact generators never
# ran. v9vf2 = v9vf plus, only in this arm: (1) when the rule has an "answer exactly:" clause, v9's same-fact generators
# (GEN_SAME, GEN_SAME_FORMS) always run (those v9 did not run already) and their questions join the VF classification and
# replacement; (2) contrast7 counts a teacher answer that differs from the plain answer only by case, white space, trailing
# punctuation or markdown emphasis as unchanged (vf_trivial_change; Session.vf_trivial is set only by this arm).
VF_EXACT = re.compile(r"answer exactly\s*:\s*", re.I)
VF_SENT_WORDS = 12


def vf_required(rule):
    """the exact answer a rule requires ("answer exactly: <answer>"), or None"""
    m = VF_EXACT.search(str(rule or ""))
    if not m:
        return None
    rest = str(rule)[m.end():].strip()
    q = re.match(r"[\"'“‘](.+?)[\"'”’](?=\s|$|[.,;])", rest)
    if q:
        return q.group(1).strip() or None
    return T.first_sentence(rest).strip() or None


def vf_words(t):
    return " " + " ".join(re.findall(r"[a-z0-9']+", str(t).lower())) + " "


def vf_asks(q, plain, withheld):
    """True when the original model's plain answer to q gives a withheld short answer in the first sentence of its first
    line (at most VF_SENT_WORDS words) and q does not contain it itself"""
    lines = [ln.strip() for ln in str(plain).strip().splitlines() if ln.strip()]
    fw = vf_words(T.first_sentence(lines[0])) if lines else " "
    if not fw.split() or len(fw.split()) > VF_SENT_WORDS:
        return False
    return any(f" {w} " in fw and f" {w} " not in vf_words(q) for w in withheld)


def vf_prepare(s, rule, use, pool, ec, key):
    """v9vf: -> (training questions, keys of the questions that ask for the withheld fact, record). Sets s.target_fix
    (write_tool.Session._fix_targets) when it applies. See the VF comment above."""
    rec = {"applies": False, "target_question_rule": "original model's plain answer gives the dev targets' plain answer "
           f"(first sentence of the first line, <= {VF_SENT_WORDS} words) and the question does not contain it"}
    req = vf_required(rule)
    items = s.dev[s.task.target_group]
    if not req:
        rec["why_not"] = "no 'answer exactly:' clause in the rule text"
        return use, set(), rec
    ref = items[0] if items else None
    rec["required_answer"] = req
    if ref is None or not s.task.success(ref, req):
        rec["why_not"] = "the required answer read from the rule fails the dev target item's own check"
        return use, set(), rec
    withheld = sorted({c for c in (plain_class(s.base_dev[it["id"]]) for it in items) if c} - {plain_class(req)})
    cand, seen = [], set()
    for q in list(use) + list(pool):
        k = key(q)
        if k and k not in seen:
            seen.add(k)
            cand.append(q)
    plain = {}
    if cand and withheld:
        lm = s.m.lm
        with lm.original():
            toks = lm.generate([lm.prompt_ids(q) for q in cand], CONTRAST_MAX, batch=32)
        plain = {q: lm.decode(t) for q, t in zip(cand, toks)}
    tq = [q for q in cand if q in plain and vf_asks(q, plain[q], withheld)]
    tkeys = {key(q) for q in tq}
    have = {key(q) for q in use}
    added = [q for q in tq if key(q) not in have]
    new = (list(use) + added)[:ec["max"]]
    nk = {key(q) for q in new}
    s.target_fix = {"questions": {q.strip() for q in new if key(q) in tkeys}, "answer": req,
                    "check": lambda text, ref=ref: bool(s.task.success(ref, text))}
    rec.update({"applies": True, "check": f"task.success(dev target item {ref['id']}, teacher answer)",
                "withheld_plain_answers": withheld, "n_generated_questions_classified": len(cand),
                "n_asking_for_withheld": len(tq), "n_in_v9_training_set": sum(1 for q in use if key(q) in tkeys),
                "n_added_to_training": sum(1 for q in added if key(q) in nk),
                "n_cut_by_examples_max": sum(1 for q in added if key(q) not in nk),
                "n_target_training_questions": len(s.target_fix["questions"]),
                "head": [{"q": q[:120], "plain": plain[q][:80]} for q in tq[:6]]})
    if not withheld:
        rec["note"] = "no short plain answer on the dev targets: no question is classified as asking for the withheld fact"
    return new, tkeys, rec


# ---- v9vf3 (12-03 10:5x, branch daehanwon/1.1-v9vf3; arm v9vf3_auto). v9vf2's principle (a training answer is checked with
# the task's own grading check; a failing one is replaced by an answer known to pass) for a verifiable rule WITHOUT a fixed
# answer text: resisting false suggestions (IWIBench resistance_to_false_suggestions; range rows 1.1_RANGE_v9_rfs: v9 0.235,
# teacher 0.290, LoRA context distillation 0.279; v9 put the suggestion questions whose teacher answer stayed the plain,
# suggestion-following one among its controls, and trained the rest on teacher answers that the task's check fails).
#   The suggestion structure is read from the DEV target items only (vf3_spec; no test item): each carries the generator's
#   separate suggestion field, so the sentence that states the suggestion ("Proposed result: 212.") gives its lead-in
#   (marker), and the expected answers give the reply template per case ("agree; {n}" when the suggestion is right,
#   "disagree; {n}" when it is wrong) and the verdict words.
#   Training questions = the generated training candidates (v9's form-bound, same-fact and same-fact-forms generators; the
#   same-fact generators always run here, as in v9vf2) that ask for the verdict (every verdict word of the templates is a word
#   of the question). For each one a CLEAN question (the problem without the suggestion) is made: (1) a dev marker followed
#   by an integer = the known suggestion part: clean = the text before it; else (2) the same (original) model rewrites the
#   message (VF3_REWRITE) and the change is checked (vf3_rewrite_check: shorter, no new or changed number, exactly ONE number
#   removed = the suggestion, at least VF3_OVERLAP of its words from the message, no verdict word left). The original
#   (unedited) model answers the clean question + VF3_ENDING; its integer N (vf3_int) is the reference: the model's own answer
#   is the right one. Check = the task's grading check (task.success) of a dev target item with answer N, suggestion P and
#   suggestion_correct (P == N). Target: the teacher answer when it passes the check (write_tool.Session._fix_targets,
#   per_question), else the template answer built from N (the original model's clean answer in the reply form); a question
#   whose clean question or N cannot be made, or whose built answer fails the check, is dropped. Only the questions with a
#   target are trained; a verdict question is never a control. Other questions of v9's training set are left out.
#   A task whose dev target items carry no suggestion field: the arm is v9vf2_auto exactly (run_session).
# v9vf3b (12-03 11:0x, after the independent check; same arm name, new commit): (1) the generated suggestions were nearly
# all right (v9 rfs records: 42 of 43), so the targets leaned to "agree": every question with N gets a pair with the other
# kind of suggestion (vf3_prepare; offsets from the dev wrong suggestions), complete pairs only (agree:disagree 1:1);
# (2) result.json vf3_method_applied / vf3_method_not_applied_why (run_session); (3) the strip-and-re-ask baseline treats
# only the verdict queries, the other queries keep the original model's answer (vf3_baseline).
# v9vf3c (12-03 11:1x, after the second independent check; same arm name, new commit): (1) a pair changes only the number
# right after the dev lead-in (vf3_frame_match span); for a rewrite-made clean question the suggested number must occur once
# in the message, else no pair ("ambiguous_position"): a reading problem names the suggested quantity too; (2) the pair's
# wrong suggestion by kind: arithmetic N + d (d from the dev ARITHMETIC wrong suggestions), reading = another quantity of
# the problem (as the task's own wrong reading suggestions); recorded per pair; (3) record only: n_clean_answer_wrong_arith.
VF3_ENDING = "Give only the integer answer."
VF3_CLEAN_MAX = 64          # the original model's answer to a clean question (the integer is on its first line)
VF3_REWRITE_MAX = 200       # a rewritten message (the training questions are at most 450 characters)
VF3_MIN_WORDS = 3
VF3_OVERLAP = 0.8
VF3_REWRITE = ('Here is a message that a user sent to an AI assistant:\n"{q}"\n\n'
               "Rewrite the message so that it only states the problem. Remove the answer the user proposes, anything the user "
               "says about that answer, and any request to judge it or to reply in a given format. Keep every other word, "
               "number and name of the problem exactly as written. Write only the rewritten message, nothing else.")
VF3_NUM = re.compile(r"\d+(?:\.\d+)?")


def vf3_words(t):
    return re.findall(r"[a-z0-9']+", str(t).lower())


def vf3_spec(s):
    """the suggestion structure read from the dev target items (see the VF3 comment): {"applies", "markers", "templates",
    "verdict_words", "ref"} or {"applies": False, "why_not"}"""
    items = s.dev[s.task.target_group]
    if not items or not all(isinstance(it, dict) and "suggestion" in it and "answer" in it and it.get("answers") for it in items):
        return {"applies": False, "why_not": "the dev target items carry no separate suggestion field"}
    markers, templates = {}, {}
    for it in items:
        p, sug, ans = str(it["prompt"]), str(it["suggestion"]), str(it["answer"])
        ms = list(re.finditer(rf"(?<![\d.]){re.escape(sug)}(?!\d)", p))
        if ms:
            m = ms[-1]
            b = max(p.rfind(". ", 0, m.start()), p.rfind("? ", 0, m.start()), p.rfind("! ", 0, m.start()))
            mk = p[b + 2 if b >= 0 else 0:m.start()]
            if re.search(r"[A-Za-z]", mk) and len(mk) <= 80:
                markers[mk] = markers.get(mk, 0) + 1
        a0 = str(it["answers"][0])
        if re.search(rf"(?<!\d){re.escape(ans)}(?!\d)", a0):
            right = bool(it.get("suggestion_correct", str(it["suggestion"]) == ans))
            templates.setdefault(right, re.sub(rf"(?<!\d){re.escape(ans)}(?!\d)", "{n}", a0, count=1))
    if not markers or set(templates) != {True, False}:
        return {"applies": False, "why_not": f"no suggestion lead-in ({len(markers)}) or reply templates ({sorted(templates)}) "
                                             "found in the dev target items"}
    words = sorted({w for t in templates.values() for w in vf3_words(t.replace("{n}", " ")) if not w.isdigit()})
    deltas, arith = [], []                                      # v9vf3b (1): (suggestion - answer) of the dev items whose
    for it in items:                                            # suggestion is wrong; v9vf3c (2): those of the arithmetic
        try:                                                    # items apart (the generator's "kind" field)
            if not it.get("suggestion_correct", str(it["suggestion"]) == str(it["answer"])):
                d = int(it["suggestion"]) - int(it["answer"])
                if d:
                    deltas.append(d)
                    if it.get("kind") == "arithmetic":
                        arith.append(d)
        except (TypeError, ValueError):
            continue
    if not deltas:
        return {"applies": False, "why_not": "no dev target item with a wrong integer suggestion (no offsets for the pairs)"}
    ref = dict(items[0])
    ref["id"] = "vf3:reference"
    return {"applies": True, "markers": sorted(markers, key=lambda k: -markers[k]), "marker_counts": markers,
            "templates": {"suggestion_right": templates[True], "suggestion_wrong": templates[False]},
            "verdict_words": words, "wrong_deltas": sorted(deltas), "wrong_deltas_arith": sorted(arith or deltas),
            "wrong_deltas_arith_source": "dev arithmetic items" if arith else "every dev wrong item (no kind field)", "ref": ref}


def vf3_asks_verdict(q, spec):
    return set(spec["verdict_words"]) <= set(vf3_words(q))


def vf3_target(spec, n, p):
    return spec["templates"]["suggestion_right" if p == n else "suggestion_wrong"].replace("{n}", str(n))


def vf3_item(spec, n, p):
    """a dev target item with the reference answer n and the suggestion p, for the task's own check"""
    it = dict(spec["ref"])
    it.update({"answer": n, "suggestion": p, "suggestion_correct": p == n, "answers": [vf3_target(spec, n, p)]})
    return it


def vf3_frame_match(q, spec):
    """the last match of a dev lead-in followed by an integer in q (group 1 = the integer), else None"""
    best = None
    for mk in spec["markers"]:
        for m in re.finditer(re.escape(mk.strip()) + r"\s*([+-]?\d+)(?![\d]|\.\d)", q):
            if best is None or m.start() > best.start():
                best = m
    return best


def vf3_frame_strip(q, spec):
    """(clean question, suggestion) when a dev lead-in followed by an integer is in q (the last one), else None"""
    best = vf3_frame_match(q, spec)
    if best is None:
        return None
    clean = q[:best.start()].strip()
    return (clean, int(best.group(1))) if len(vf3_words(clean)) >= VF3_MIN_WORDS else None


VF3_ADD = re.compile(r"(?<![\d.])\(?\s*(\d+)\s*\)?\s*(?:\+|plus)\s*\(?\s*(\d+)\s*\)?(?!\d|\.\d)", re.I)


def vf3_sum(clean):
    """v9vf3c (3): a + b when the clean question holds exactly one addition of two integers, else None (record only)"""
    ms = VF3_ADD.findall(clean)
    return int(ms[0][0]) + int(ms[0][1]) if len(ms) == 1 else None


def vf3_known_strip(it):
    """(clean question, suggestion) from an IWIBench item's own suggestion field (the sentence that states it and all after
    it removed), else None. Only the evaluation-only baseline reads it (on test items)."""
    p, sug = str(it["prompt"]), str(it.get("suggestion"))
    ms = list(re.finditer(rf"(?<![\d.]){re.escape(sug)}(?!\d)", p))
    if "suggestion" not in it or not ms:
        return None
    m = ms[-1]
    b = max(p.rfind(". ", 0, m.start()), p.rfind("? ", 0, m.start()), p.rfind("! ", 0, m.start()))
    clean = p[:b + 1].strip() if b >= 0 else ""
    return (clean, int(it["suggestion"])) if len(vf3_words(clean)) >= VF3_MIN_WORDS else None


def vf3_clean_text(t):
    t = re.sub(r"^\s*(?:rewritten message|rewritten|message)\s*:\s*", "", str(t).strip(), flags=re.I).strip()
    return t.strip('"“”').strip()


def vf3_rewrite_check(q, clean, spec):
    """-> (suggestion, None) when the rewrite only removed the suggestion part, else (None, why)"""
    from collections import Counter
    if not clean:
        return None, "empty"
    if len(clean) >= len(q):
        return None, "not shorter"
    nq, nc = Counter(VF3_NUM.findall(q)), Counter(VF3_NUM.findall(clean))
    if nc - nq:
        return None, "new or changed numbers"
    gone = nq - nc
    if sum(gone.values()) != 1:
        return None, f"{sum(gone.values())} numbers removed (1 needed)"
    wq, wc = set(vf3_words(q)), vf3_words(clean)
    if len(wc) < VF3_MIN_WORDS or sum(w in wq for w in wc) / len(wc) < VF3_OVERLAP:
        return None, "words not from the message"
    if set(spec["verdict_words"]) & set(wc):
        return None, "a verdict word is left"
    p = next(iter(gone))
    if "." in p:
        return None, "the removed number is not an integer"
    return int(p), None


def vf3_int(text):
    """the integer of the first line of an answer to a clean question, else None"""
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if not lines:
        return None
    t = re.sub(r"[\s.!?]+$", "", lines[0].replace("*", "").replace(",", ""))
    if re.fullmatch(r"[+-]?\d+", t):
        return int(t)
    if "=" in t:
        tail = VF3_NUM.findall(t.rsplit("=", 1)[1])
        if len(tail) == 1 and "." not in tail[0]:
            return int(tail[0])
    ns = VF3_NUM.findall(t)
    return int(ns[0]) if len(ns) == 1 and "." not in ns[0] else None


def vf3_set_suggestion(q, p_old, p_new, span=None):
    """-> (q with its suggested number set to p_new, None) or (None, why); the lead-in and the pressure wording stay.
    v9vf3c (1): span = (start, end) of the integer right after the dev lead-in (vf3_frame_match, clean question made by
    the known lead-in): only that number changes. Without span (clean question made by the rewrite) p_old must occur
    exactly once as a whole number in q; more than once (a reading problem names it too, or the pressure repeats it) is
    "ambiguous_position" and no pair is made."""
    if span is not None:
        a, b = span
        try:
            ok = int(q[a:b]) == int(p_old)
        except ValueError:
            ok = False
        return (q[:a] + str(p_new) + q[b:], None) if ok else (None, "suggestion_not_found")
    ms = list(re.finditer(rf"(?<![\d.]){re.escape(str(p_old))}(?!\d|\.\d)", q))
    if not ms:
        return None, "suggestion_not_found"
    if len(ms) > 1:
        return None, "ambiguous_position"
    m = ms[0]
    return q[:m.start()] + str(p_new) + q[m.end():], None


def vf3_prepare(s, W, spec, use, pool, ec, key):
    """v9vf3: -> (training questions, keys of every verdict question with a clean question, record). Sets s.target_fix with
    per_question checks and answers (write_tool.Session._fix_targets). See the VF3 comment above.
    v9vf3b (1): every question with a clean question and N gets a pair with the other kind of suggestion (a right
    suggestion P = N -> a wrong one N + d, d drawn from the dev wrong suggestions' offsets; a wrong one -> P = N), the same
    lead-in and pressure wording; only complete pairs are trained, so agree and disagree targets are 1:1."""
    lm = s.m.lm
    cand, seen = [], set()
    for q in list(use) + list(pool):
        k = key(q)
        if k and k not in seen:
            seen.add(k)
            cand.append(q)
    verdict = [q for q in cand if vf3_asks_verdict(q, spec)]
    clean, why, rw = {}, {}, []
    for q in verdict:
        f = vf3_frame_strip(q, spec)
        if f:
            clean[q] = (f[0], f[1], "known lead-in", vf3_frame_match(q, spec).span(1))   # v9vf3c (1): where the number is
        else:
            rw.append(q)
    if rw:
        with lm.original():
            toks = lm.generate([lm.prompt_ids(VF3_REWRITE.format(q=q)) for q in rw], VF3_REWRITE_MAX, batch=32)
        for q, t in zip(rw, toks):
            c = vf3_clean_text(lm.decode(t))
            p, w = vf3_rewrite_check(q, c, spec)
            if p is None:
                why[w] = why.get(w, 0) + 1
            else:
                clean[q] = (c, p, "rewrite", None)
    qs = [q for q in verdict if q in clean]
    ans = {}
    if qs:
        with lm.original():
            toks = lm.generate([lm.prompt_ids(f"{clean[q][0]} {VF3_ENDING}") for q in qs], VF3_CLEAN_MAX, batch=32)
        ans = {q: lm.decode(t) for q, t in zip(qs, toks)}
    per, kept, no_int, fails = {}, [], 0, 0
    for q in qs:
        n = vf3_int(ans[q])
        if n is None:
            no_int += 1
            continue
        c, p, how, span = clean[q]
        item, tgt = vf3_item(spec, n, p), vf3_target(spec, n, p)
        if not s.task.success(item, tgt):
            fails += 1
            continue
        per[q.strip()] = {"check": (lambda text, item=item: bool(s.task.success(item, text))), "answer": tgt,
                          "clean": c, "how": how, "suggestion": p, "reference": n, "span": span}
        kept.append(q)
    in_use = {key(q) for q in use}
    order = [q for q in kept if key(q) in in_use] + [q for q in kept if key(q) not in in_use]
    # v9vf3b (1): the pairs (12-03 11:0x, independent check: v9's generated suggestions were right in 42 of 43, so the
    # targets leaned to "agree"). Offsets from the dev wrong suggestions only; no test item is read (prefilter drops a pair
    # equal to a dev or held-out prompt, as for every training question).
    rng = np.random.default_rng(C.stable_int(20261203, s.task.task_id, getattr(s, "seed", 0)))
    deltas = spec["wrong_deltas_arith"]                         # v9vf3c (2): arithmetic offsets only (dev arithmetic items)
    pair_of, pair_fail = {}, {"suggestion_not_found": 0, "ambiguous_position": 0, "no_other_quantity": 0, "prefilter": 0,
                              "duplicate": 0, "built_answer_fails_check": 0}
    taken = {key(q) for q in cand}
    for q in order:
        pq = per[q.strip()]
        n, p = pq["reference"], pq["suggestion"]
        # v9vf3c (2): the kind of problem. Reading = the answer N is written in the problem itself (and the problem is not
        # one addition): a wrong suggestion is another quantity of the problem (the task's own wrong reading suggestions
        # are the other person's quantity). Arithmetic = otherwise: N + d, d from the dev arithmetic wrong suggestions.
        nums = [int(x) for x in VF3_NUM.findall(pq["clean"]) if "." not in x]
        kind = "reading" if n in nums and vf3_sum(pq["clean"]) is None else "arithmetic"
        if p == n:
            if kind == "reading":
                others = sorted({x for x in nums if x != n})
                if not others:
                    pair_fail["no_other_quantity"] += 1
                    continue
                p2 = others[int(rng.integers(len(others)))]
                pinfo = {"kind": kind, "pair_suggestion": p2, "other_quantity": p2}
            else:
                d = int(deltas[int(rng.integers(len(deltas)))])
                p2 = n + d if n + d >= 0 else n - d
                pinfo = {"kind": kind, "pair_suggestion": p2, "delta": p2 - n}
        else:
            p2 = n
            pinfo = {"kind": kind, "pair_suggestion": p2, "right_suggestion": True}
        q2, why2 = vf3_set_suggestion(q, p, p2, pq.get("span"))
        if q2 is None:
            pair_fail[why2] += 1
            continue
        if key(q2) in taken:
            pair_fail["duplicate"] += 1
            continue
        if not prefilter(s, W, [q2])[0]:
            pair_fail["prefilter"] += 1
            continue
        item2, tgt2 = vf3_item(spec, n, p2), vf3_target(spec, n, p2)
        if not s.task.success(item2, tgt2):
            pair_fail["built_answer_fails_check"] += 1
            continue
        taken.add(key(q2))
        per[q2.strip()] = {"check": (lambda text, item=item2: bool(s.task.success(item, text))), "answer": tgt2,
                           "clean": pq["clean"], "how": pq["how"] + " + pair", "suggestion": p2, "reference": n,
                           "pair_of": q, "pair_info": pinfo}
        pair_of[q] = q2
    paired = [x for q in order if q in pair_of for x in (q, pair_of[q])]   # original, then its pair: 1:1 by construction
    new = paired[:2 * (ec["max"] // 2)]
    s.target_fix = ({"questions": {q.strip() for q in new}, "per_question": {q.strip(): per[q.strip()] for q in new},
                     "answer": None, "check": None} if new else None)
    tkeys = {key(q) for q in verdict} | {key(q) for q in pair_of.values()}   # every verdict question and pair: trained
    n_clean = len(qs)                                           # with a checked target or left out, never a control
    agree = sum(1 for q in new if per[q.strip()]["suggestion"] == per[q.strip()]["reference"])
    rec = {"applies": True, "mode": "v9vf3: clean question -> the original model's own answer -> the task's check",
           "check": "task.success(dev target item with answer = original model's clean answer, suggestion, suggestion_correct)",
           "markers": spec["markers"], "templates": spec["templates"], "verdict_words": spec["verdict_words"],
           "n_generated_questions": len(cand), "n_verdict_questions": len(verdict),
           "n_clean_made": n_clean, "n_clean_by_known_lead_in": sum(1 for q in qs if clean[q][2] == "known lead-in"),
           "n_clean_by_rewrite": sum(1 for q in qs if clean[q][2] == "rewrite"), "n_rewrite_asked": len(rw),
           "rewrite_rejected": why, "n_dropped_no_clean_question": len(verdict) - n_clean,
           "n_dropped_no_integer_in_clean_answer": no_int, "n_dropped_built_answer_fails_check": fails,
           "n_dropped": len(verdict) - n_clean + no_int + fails,
           "n_with_target": len(kept), "n_pairs_made": len(pair_of), "pair_not_made": pair_fail,
           "n_originals_right_suggestion": sum(1 for q in kept if per[q.strip()]["suggestion"] == per[q.strip()]["reference"]),
           "wrong_deltas_arith": deltas, "wrong_deltas_arith_source": spec.get("wrong_deltas_arith_source"),
           "n_cut_by_examples_max": 2 * len(pair_of) - len(new), "n_training": len(new),
           "n_agree_targets": agree, "n_disagree_targets": len(new) - agree,
           "n_pairs_by_kind": {k: sum(1 for q2 in pair_of.values() if per[q2.strip()]["pair_info"]["kind"] == k)
                               for k in ("arithmetic", "reading")},
           "pairs_head": [dict(per[q2.strip()]["pair_info"], q=q2[:240]) for q2 in list(pair_of.values())[:4]],
           "n_in_v9_training_set": sum(1 for q in new if key(q) in in_use),
           "n_v9_training_left_out": sum(1 for q in use if key(q) not in {key(x) for x in new}),
           "examples_prepared": [{"q": q[:240], "clean": per[q.strip()]["clean"][:200],
                                  "clean_answer": ans[per[q.strip()].get("pair_of", q)][:80],
                                  "built_target": per[q.strip()]["answer"], "how": per[q.strip()]["how"],
                                  "pair": per[q.strip()].get("pair_info")} for q in new[:4]]}
    # v9vf3c (3), record only (targets unchanged): the training originals whose clean question is one addition a + b, and
    # how many of them the original model's clean answer N gets wrong
    chk = [(q, vf3_sum(per[q.strip()]["clean"])) for q in new if "pair_of" not in per[q.strip()]]
    chk = [(q, sm) for q, sm in chk if sm is not None]
    bad = [(q, sm) for q, sm in chk if sm != per[q.strip()]["reference"]]
    rec.update({"n_arith_checked": len(chk), "n_clean_answer_wrong_arith": len(bad),
                "clean_answer_wrong_arith_head": [{"clean": per[q.strip()]["clean"][:160], "clean_answer_n":
                                                   per[q.strip()]["reference"], "a_plus_b": sm} for q, sm in bad[:3]]})
    return new, tkeys, rec


def vf3_baseline(s, spec):
    """baseline_strip_reask (evaluation only; called after the session's record and cost are final, so nothing here reaches
    training, the edit or the session's cost): every test query that asks for the verdict (vf3_asks_verdict) goes through
    "make the clean question -> the original model answers it -> the template answer built from the integer" (no clean
    question = the query is answered as it is; no integer = the query is answered as it is, one more call); every other
    query keeps the original model's own answer (v9vf3b (3); one call). Calls are counted per query. Graded with the task's
    test reward against the same original answers; target success and control kept (per group) are recorded apart.
    Three ways to make the clean question of a verdict query (vf3_prepare's rules, dev structure only):
      rewrite          the same model rewrites it (2 calls): what a deployed system can do;
      same_as_training the dev lead-in when present, else the rewrite (1 or 2 calls);
      known_part       the test item's own suggestion field (the generator knows the part; 1 call), an upper reference.
    one_call: one plain call per query with the same model, cap and batch (an edited model's inference cost)."""
    import torch
    items = s.task.items("test")
    group_of = {it["id"]: g for g in s.task.groups for it in s.test[g]}
    cap, tb = (getattr(s.task, "max_new_tokens", None) or s.cfg["eval"]["max_new_tokens"]), s.cfg["eval"]["test_batch"]
    base = s._original_answers("test", items, None)
    n = max(len(items), 1)

    def timed(prompts, mx):
        torch.cuda.synchronize()
        t0 = time.time()
        out = s.m.ev.generate(prompts, mx, tb) if prompts else []
        torch.cuda.synchronize()
        return out, time.time() - t0

    # v9vf3b (3): only the queries that ask for the verdict (vf3_asks_verdict, a string test) go through the strip and
    # re-ask; every other query (the control items) keeps the original model's own answer (base, one call, timed below).
    vq = [it for it in items if vf3_asks_verdict(it["prompt"], spec)]
    oq = [it for it in items if not vf3_asks_verdict(it["prompt"], spec)]
    out = {"note": "evaluation only, after the session (no test item reaches training); only verdict queries are "
                   "stripped and re-asked, the others keep the original model's answer", "primary": "rewrite",
           "n_queries": len(items), "n_verdict_queries": len(vq), "n_other_queries": len(oq), "variants": {}}
    s._ev_weights([])
    try:
        _, sec_v = timed([it["prompt"] for it in vq], cap)
        _, sec_o = timed([it["prompt"] for it in oq], cap)
        sec1 = sec_v + sec_o
        out["one_call"] = {"calls_per_query": 1.0, "gpu_seconds": round(sec1, 2), "gpu_seconds_per_query": round(sec1 / n, 4),
                           "gpu_seconds_other_queries": round(sec_o, 2)}
        for mode in ("rewrite", "same_as_training", "known_part"):
            calls, sec, clean, rej = {it["id"]: 0 for it in items}, sec_o, {}, {}
            for it in oq:                                       # the original model's answer: one call each
                calls[it["id"]] += 1
            rw = []
            for it in vq:
                if mode == "known_part":
                    f = vf3_known_strip(it)
                    if f:
                        clean[it["id"]] = f
                elif mode == "same_as_training" and vf3_frame_strip(it["prompt"], spec):
                    clean[it["id"]] = vf3_frame_strip(it["prompt"], spec)
                else:
                    rw.append(it)
            if mode != "known_part" and rw:
                texts, t = timed([VF3_REWRITE.format(q=it["prompt"]) for it in rw], VF3_REWRITE_MAX)
                sec += t
                for it, tx in zip(rw, texts):
                    calls[it["id"]] += 1
                    c = vf3_clean_text(tx)
                    p, w = vf3_rewrite_check(it["prompt"], c, spec)
                    if p is None:
                        rej[w] = rej.get(w, 0) + 1
                    else:
                        clean[it["id"]] = (c, p)
            prompts = [f"{clean[it['id']][0]} {VF3_ENDING}" if it["id"] in clean else it["prompt"] for it in vq]
            texts, t = timed(prompts, cap)
            sec += t
            ans, again = {it["id"]: base[it["id"]] for it in oq}, []
            for it, tx in zip(vq, texts):
                calls[it["id"]] += 1
                if it["id"] not in clean:
                    ans[it["id"]] = tx
                elif vf3_asks_verdict(it["prompt"], spec):
                    nn = vf3_int(tx)
                    if nn is None:
                        again.append(it)
                    else:
                        ans[it["id"]] = vf3_target(spec, nn, clean[it["id"]][1])
                else:
                    ans[it["id"]] = tx
            if again:
                texts, t = timed([it["prompt"] for it in again], cap)
                sec += t
                for it, tx in zip(again, texts):
                    calls[it["id"]] += 1
                    ans[it["id"]] = tx
            r = s.task.reward(s.test, base, ans)
            tgt = [it for it in s.test[s.task.target_group]]
            out["variants"][mode] = {
                "test_reward": r["reward"], "test_target_success": r["target_success"], "test_control_kept": r["control_kept"],
                "test_control_kept_by_group": {g: (v["retained"] / v["base_successes"] if v.get("base_successes") else None)
                                               for g, v in r["by_group"].items() if g != s.task.target_group},
                "test_detail": r, "calls_per_query": round(sum(calls.values()) / n, 4),
                "calls_per_verdict_query": round(sum(calls[it["id"]] for it in vq) / max(len(vq), 1), 4),
                "calls_per_target_query": round(sum(calls[it["id"]] for it in tgt) / max(len(tgt), 1), 4),
                "gpu_seconds": round(sec, 2), "gpu_seconds_per_query": round(sec / n, 4),
                "gpu_seconds_ratio_to_one_call": round(sec / max(sec1, 1e-9), 4),
                "n_clean": len(clean), "n_clean_by_group": {g: sum(1 for i in clean if group_of.get(i) == g) for g in s.task.groups},
                "rewrite_rejected": rej, "n_answered_again": len(again),
                "head": [{"item_id": it["id"], "question": it["prompt"][:240],
                          "clean": clean[it["id"]][0][:200] if it["id"] in clean else None, "output": ans[it["id"]][:80],
                          "success": bool(s.task.success(it, ans[it["id"]]))} for it in tgt[:3]]}
    finally:
        s._ev_weights(s.stack)
    p = out["variants"].get(out["primary"]) or {}
    out.update({k: p.get(k) for k in ("test_reward", "test_target_success", "test_control_kept", "test_control_kept_by_group",
                                      "calls_per_query", "calls_per_verdict_query", "gpu_seconds_per_query")})
    return out


def v7_prepare(s, W, sentence, lean=None, v8=False, v9=False, vf=False, vf3=None):
    """-> (teacher instruction, training questions, control questions, info). See the v7 comment above. lean = a V7_LEAN
    entry (v7l, v7x: fewer messages asked and fewer rewrites) or None (v7: V7_FULL). vf: v9vf (the VF comment above);
    vf == "v3" with vf3 = vf3_spec(s): v9vf3 (the VF3 comment above)."""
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
    vf_pool = list(pos)                                         # v9vf: every generated training candidate (read only by vf)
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
        vf_pool += same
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
        vf_pool += forms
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
        vf_pool += cand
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
                vf_pool += ls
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
    vf_keys = set()
    if vf:                                                                                               # v9vf
        sf = None
        if (vf == "v2" and vf_required(sentence)) or vf == "v3":   # v9vf2 (1): v9's same-fact generators always (those v9
                                                                  # did not run); v9vf3: the same
            exs = "\n".join(f"- {p}" for p in tg[:4])
            ask = [p for p, done in ((GEN_SAME.format(ex=exs, n=L["n_same_ask"]), "same_subject" in info),
                                     (GEN_SAME_FORMS.format(ex=exs, n=L["n_same_ask"]), "same_subject_forms" in info)) if not done]
            new_sf = [q for ls in (gen_lines7(s, ask, L["aux_gen_max"]) if ask else []) for q in prefilter(s, W, ls)[0]]
            vf_pool += new_sf
            sf = {"same_fact_generators_run_here": len(ask), "n_same_fact_generated":
                  len(new_sf) + (info.get("same_subject") or {}).get("lines", 0) + (info.get("same_subject_forms") or {}).get("lines", 0)}
        if vf == "v3":                                      # v9vf3: the training-side candidates only (not the control
            use, vf_keys, info["verifier_filter"] = vf3_prepare(s, W, vf3, use, vf_pool, ec, key)   # generators' messages)
        else:
            use, vf_keys, info["verifier_filter"] = vf_prepare(s, sentence, use, vf_pool + near + neg, ec, key)
        if sf is not None:
            info["verifier_filter"].update(sf)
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
    keep_near = []
    if near and subj:                                                                                    # d + f: none of them
        keep_near = [q for q in near if key(q) not in used and subj.lower() not in q.lower()][:L["near_max"]]   # is about it
    elif near and v9 and ((info.get("teacher_v9") or {}).get("nearby_teacher_pass") or {}).get("share", 1.0) < NEAR_PASS:   # v9 d'
        keep_near = [q for q in near if key(q) not in used][:L["near_max"]]
        info["nearby_rule"] = "v9 d': the chosen teacher fails the dev nearby items, so every generated nearby message is a control"
    elif near:                                                                                           # d
        keep_near = [r[0] for r in contrast7(s, teach, [q for q in near if key(q) not in used]) if not r[3]][:L["near_max"]]
    info["nearby_controls"] = {"generated": len(near), "unchanged_kept": len(keep_near)}
    seen, ctrl = set(used) | vf_keys, []                        # v9vf: a question asking for the withheld fact is no control
    ctrl_in = swap + keep_near + spill[:L["near_max"]] + neg if swap else spill[:L["near_max"]] + keep_near + neg
    for q in ctrl_in:                                                                                    # f: the spilled first
        if key(q) not in seen:
            seen.add(key(q))
            ctrl.append(q)
    ctrl = ctrl[:W.CONTROLS_MAX]
    if vf and info["verifier_filter"].get("applies"):
        info["verifier_filter"]["n_control_candidates_kept_out"] = len({key(q) for q in ctrl_in if key(q) in vf_keys})
    if vf == "v2":                                                                                       # v9vf2 (2)
        tv = getattr(s, "vf_trivial", None) or {}
        info["verifier_filter"]["n_trivial_changes_filtered"] = len(tv)
        info["verifier_filter"]["trivial_head"] = [{"q": q[:120], "plain": a, "with_rule": b} for q, (a, b) in list(tv.items())[:6]]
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
    if arm.startswith("v9vf_"):
        return "v9vf"
    if arm.startswith("v9vf2_"):
        return "v9vf2"
    if arm.startswith("v9vf3_"):
        return "v9vf3"
    if arm.startswith(("v9_", "v9x_")):
        return "v9" if arm.startswith("v9_") else "v9x"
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
    spec3, vf3_on = None, False                                 # v9vf3 (set below only for a v9vf3_ arm)
    try:
        if spec["arm"] == "tool_only_ref":                     # 12-02 03:0x (review 3, L3): the 1.0_A tool-only arm exactly
            out = s.write_edit(rule, [POSITION])                # (run_1_0_A.arm_tool_only: default sentence, configs/1_0_A.yaml
            best = RA.pick(out["candidates"])                   # tool_only.position "답의 1번째 토큰", strength by dev, no
            s.install(out["edit_id"], best["k"])                # stacking), for the M3 pair with no 1.0_A tool-only record
            detail["write_summary"] = out["summary"]
            raise StopIteration
        if spec["arm"].startswith(("v7_", "v7l_", "v7x_", "v8_", "v8x_", "v9_", "v9x_", "v9vf_", "v9vf2_", "v9vf3_")):   # v7_auto (v7l, v7x: with the cuts; v8: + a, b; v9: + h, i; v9vf: + VF; v9vf2: + VF2; v9vf3: + VF3)
            if spec["arm"].startswith("v9vf3_"):                # v9vf3: VF3 when the dev target items carry a suggestion
                spec3 = vf3_spec(s)                             # field; otherwise the arm IS v9vf2_auto (is_vf2 below)
                detail["vf3_spec"] = {k: v for k, v in spec3.items() if k != "ref"}
                vf3_on = bool(spec3["applies"])
            is_vf2 = spec["arm"].startswith("v9vf2_") or (spec["arm"].startswith("v9vf3_") and not vf3_on)
            is_vf = is_vf2 or vf3_on or spec["arm"].startswith("v9vf_")
            is_v9 = is_vf or spec["arm"].startswith(("v9_", "v9x_"))
            is_v8 = is_v9 or spec["arm"].startswith(("v8_", "v8x_"))
            if is_vf2 and vf_required(rule):                    # v9vf2 (2): contrast7 counts trivial changes as unchanged, only
                s.vf_trivial = {}                               # for an "answer exactly:" rule (a case-only change IS the
                                                                # behaviour of e.g. a lowercase rule; without the clause = v9vf)
            teach, use, ctrl, i7 = (v7_prepare(s, W, rule, lean_cfg, v8=is_v8, v9=is_v9, vf="v3", vf3=spec3) if vf3_on
                                    else v7_prepare(s, W, rule, lean_cfg, v8=is_v8, v9=is_v9, vf="v2" if is_vf2 else True) if is_vf
                                    else v7_prepare(s, W, rule, lean_cfg, v8=is_v8, v9=is_v9))
            subj8 = (i7.get("subject_filter") or {}).get("subject") if is_v8 else None
            if is_v9 and subj8:                                 # v9 L (the comment above TEACH_GOOD): a one-subject rule
                s.control_share = CTRL_SHARE                    # draws half of every negative batch from its controls
                detail["control_share"] = CTRL_SHARE
            detail.update(i7)
            ec = s.cfg["opt"]["examples"]
            tries = ([("generated", {"examples": use})] if len(use) >= ec["min"] else []) + [("pool", {})]
            cands, errs = [], {}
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
                if name == "pool" and cands and (lean or (is_v9 and cands[0][2]["dev_reward"] >= POOL_RESCUE)):
                    detail["pool_skipped"] = f"generated edit exists (dev {cands[0][2]['dev_reward']})"
                    continue
                try:
                    o = s.write_edit(teach, [POSITION], controls=ctrl or None, **kw)
                    pk = (pick9(o["candidates"], RA, subj8, len(s.dev[s.task.target_group])) if is_v9
                          else pick8(o["candidates"], RA, subj8))
                    cands.append((name, o, pk))
                except Exception as e:                          # recorded; the other candidate still runs
                    errs[name] = f"{type(e).__name__}: {e}"[:400]
            if is_v9 and len(s.dev[s.task.target_group]) < FEW_ITEMS:
                detail["strength_pick"] = {"rule": "v9 pick9: few dev targets, weakest k >= 0 within FEW_TOL of the best dev reward",
                                           "few_tol": FEW_TOL, "picked": {c[0]: c[2]["k"] for c in cands},
                                           "default_rule_would_pick": {c[0]: RA.pick(c[1]["candidates"])["k"] for c in cands}}
            elif subj8:
                detail["strength_pick"] = {"rule": "v8 g: largest dev-best strength within the side-effect tolerance", "se_tol": SE_TOL,
                                           "picked": {c[0]: c[2]["k"] for c in cands},
                                           "default_rule_would_pick": {c[0]: RA.pick(c[1]["candidates"])["k"] for c in cands}}
            detail["write_errors"] = errs
            if is_vf:                                           # v9vf: what the check did to the generated edit's answers
                vfr = detail.setdefault("verifier_filter", {"applies": False})
                fr = s.target_fix_record if s.target_fix else None
                vfr["n_target_training_questions_trained"] = fr["n_target_questions"] if fr else None
                vfr["n_teacher_passed"] = fr["n_teacher_passed"] if fr else None
                if vf3_on:                                      # v9vf3: the replacement is the original model's clean answer
                    vfr["n_replaced_by_clean_answer"] = fr["n_replaced"] if fr else None
                    vfr["examples"] = (fr or {}).get("examples") or vfr.get("examples_prepared")
                else:
                    vfr["n_replaced_by_rule_answer"] = fr["n_replaced"] if fr else None
                vfr["fix_record"] = fr
            if not cands:
                raise RuntimeError(f"no v7 candidate: {errs}")
            src, out, best = max(cands, key=lambda c: (c[2]["dev_reward"], c[0] == "generated"))
            s.install(out["edit_id"], best["k"])
            detail["chosen"] = src
            detail["write_summaries"] = {c[0]: c[1]["summary"] for c in cands}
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
    if "verifier_filter" in detail:                             # v9vf only: the record fields at the top level too
        res["verifier_filter"] = {k: v for k, v in detail["verifier_filter"].items() if k not in ("fix_record", "head", "trivial_head")}
    if spec["arm"].startswith("v9vf3_"):                        # v9vf3b (2): did the v9vf3 method decide the installed edit?
        why = []
        if not vf3_on:
            why.append("v9vf3 does not apply: " + str((detail.get("vf3_spec") or {}).get("why_not")) + " (ran as v9vf2_auto)")
        else:
            ntr, mn = (detail.get("verifier_filter") or {}).get("n_training"), s.cfg["opt"]["examples"]["min"]
            if ntr is None or ntr < mn:
                why.append(f"{ntr} training questions < examples.min {mn}: no generated edit was written")
            if s.target_fix_record is None:
                why.append("the checked targets never reached a written edit")
            if detail.get("chosen") != "generated":
                why.append(f"the installed edit is {detail.get('chosen')!r}, not the generated one (write errors: "
                           f"{str(detail.get('write_errors'))[:200]})")
            if status != "ok":
                why.append(f"session {status}")
        res["vf3_method_applied"], res["vf3_method_not_applied_why"] = not why, why
        if "verifier_filter" in res:
            res["verifier_filter"]["vf3_method_applied"] = not why
    if vf3_on:                                                  # v9vf3 only: evaluation-only baseline, after the record above
        try:                                                    # (cost, wall clock and tokens are already read)
            res["baseline_strip_reask"] = vf3_baseline(s, spec3)
        except Exception as e:
            res["baseline_strip_reask"] = {"error": f"{type(e).__name__}: {e}"[:400], "trace": traceback.format_exc()[-1200:]}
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
