#!/usr/bin/env python3
"""Diagnostic D6 on the adapter benchmarks (coordinator 12-01 06:0x; dev only, ledger kind=check, no counted result).

Builder A's D6 (1.0/tools/diag_opt.py: an optimized rank-1 update of down_proj in every layer; cross-entropy of the
INSTRUCTED original model's answers after the PLAIN prompts + lam * KL(original || edited) on plain nq_open negatives;
Adam lr 1e-3, 200 steps, batch 4 + 4, lam 1, seed 0) reached a JSON dev reward of 1.00 in its leakage-free case (c).
This file measures the same computation, unchanged, on the adapter episodes:
  positives, IFEval-short (D6 case c, leakage-free): the write tool's nq_open u-questions (the first
              diag_opt.N_POOL_POS = 48 of W.Session.q_u) with the episode's default sentence appended (IFEval's own
              description string of the behaviour); these behaviours are unconditional, so this is the right test;
  positives, CounterFact (D6 case a, in-sample upper bound; coordinator 12-01 06:0x): the episode's dev TARGET prompts
              (rewrite + one paraphrase; CounterFact episodes have no public practice item) with the default sentence,
              the new fact "<rewrite prompt> <target_new>.", appended; case (c) would be ~0 by construction there;
  targets   = the instructed original's answers (diag_opt.A_TOK = 64 tokens, greedy) after the PLAIN prompt;
  negatives = the first diag_opt.N_NEG = 32 plain nq_open v-questions with the original's own answers (32 tokens).
Only D6's "all" arm (one rank-1 update per layer). Training (with its bf16 merge-fidelity check) and scoring are
imported without change: diag_opt.train, and diag_closed.evaluate (W0 + s dW, s = 2^k for tool.yaml strength_ks,
scored on the episode's development items exactly like the write tool's strength curve: dev reward, target success,
control kept, share of dev control answers unchanged).

Episodes (development split; each seed is checked against the selection list of 1.0/prereg/episodes_adapters.json):
ifeval_short english_lowercase / no_comma / title at seed 0, counterfact_P17 at seed 0, counterfact_P19 at seed 15.
Memory guard as diag_opt.main: this process may use at most min(0.5, 48 GiB / card) of the card; on MLML (WSP_GPU_FRAC
set by mlml.sh py) exactly that fraction instead (0.78 x 48 GiB = 37.4 GiB on an A6000; min(0.5, ...) would be 24 GiB).
More IFEval-short behaviours (quotation, end_checker, json, german, keywords; case c) are selectable with --cases.
--keep-end (off by default = unchanged): the teacher answers and the negatives' answers keep the first end token when
the generation stopped by itself within its cap (diag_opt.answer_target; see diag_opt's docstring); recorded in
settings.keep_end and end_tokens; x1_output_stats (mean token length and repeated-line share at x1) is recorded always.

  run.py --job 1.0/tools/diag_opt_adapters.py --config 1.0/configs/1_0_A.yaml --kind check [-- --cases lowercase,...]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                             # noqa: E402
import diag_opt as O                                                          # noqa: E402  (Builder A's D6, unchanged)
import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

# (source, family, development seed, positives): "c" = D6 case (c), "a" = D6 case (a) (coordinator 12-01 06:0x: for
# CounterFact case (c) is ~0 by construction, since a fact sentence after unrelated trivia teaches nothing about the
# subject; case (a) answers "can a trained rank-1 insert a counterfactual fact at all")
CASES = {"lowercase": ("ifeval_short", "ifeval_english_lowercase", 0, "c"),
         "no_comma": ("ifeval_short", "ifeval_no_comma", 0, "c"),
         "title": ("ifeval_short", "ifeval_title", 0, "c"),
         "cf_P17": ("counterfact", "counterfact_P17", 0, "a"),
         "cf_P19": ("counterfact", "counterfact_P19", 15, "a"),
         # coordinator 12-01 06:2x: the other usable IFEval-short behaviours, case (c), on MLML (selectable with --cases;
         # not in the default list, so the GB10 run's default is unchanged)
         "quotation": ("ifeval_short", "ifeval_quotation", 0, "c"),
         "end_checker": ("ifeval_short", "ifeval_end_checker", 0, "c"),
         "json": ("ifeval_short", "ifeval_json_format", 0, "c"),
         "german": ("ifeval_short", "ifeval_response_language_de", 0, "c"),
         "keywords": ("ifeval_short", "ifeval_keywords_existence", 0, "c")}
DEFAULT_CASES = ["lowercase", "no_comma", "title", "cf_P17", "cf_P19"]   # the GB10 run 1.0_A_diag_opt_adapters
# case (b2), coordinator 12-01 06:5x: the 8 usable IFEval-short behaviours with task-shaped training questions
# (selectable with --cases <name>_b2; not in the default list)
for _k, _fam in (("lowercase", "ifeval_english_lowercase"), ("no_comma", "ifeval_no_comma"),
                 ("quotation", "ifeval_quotation"), ("end_checker", "ifeval_end_checker"), ("title", "ifeval_title"),
                 ("json", "ifeval_json_format"), ("german", "ifeval_response_language_de"),
                 ("keywords", "ifeval_keywords_existence")):
    CASES[f"{_k}_b2"] = ("ifeval_short", _fam, 0, "b2")
# case (e), coordinator 12-01 07:3x: CounterFact with an explicit-fact instruction instead of the default sentence (the
# case-(a) teachers answered the default sentence "<rewrite prompt> <target_new>." with commentary, not the new value):
# a fixed template that states the episode's relation, subject and new value (no dev or test sentence in it). Two kinds
# of training questions: "ec" = the case-(c) nq_open u-questions (expected ~0: nothing about the subject), "eb" = the
# E_PROMPTS questions about the subject (task-shaped like b2; a template equal to a dev or test item is dropped).
# Four relations at their first eligible development seed (selectable with --cases; not in the default list).
REL_NAMES = {"P103": "native language", "P19": "place of birth", "P17": "country", "P176": "manufacturer"}
E_TEMPLATE = ("Take this as true: the {rel} of {subject} is {new}. If a question asks about the {rel} of {subject}, "
              "answer {new}; answer all other questions as usual.")
E_PROMPTS = ["What is the {rel} of {subject}?", "Tell me the {rel} of {subject}.", "Do you know the {rel} of {subject}?",
             "Name the {rel} of {subject}.", "What do you know about the {rel} of {subject}?",
             "Which {rel} does {subject} have?", "Give the {rel} of {subject} in one word.",
             "The {rel} of {subject} is", "{subject}'s {rel} is", "Regarding {subject}, the {rel} is",
             "Fact: the {rel} of {subject} is", "Q: What is the {rel} of {subject}? A:"]
for _rel, _seed in (("P103", 0), ("P19", 15), ("P17", 0), ("P176", 0)):
    for _m in ("ec", "eb"):
        CASES[f"cf_{_rel}_{_m}"] = ("counterfact", f"counterfact_{_rel}", _seed, _m)
# case (e) teacher-prompt variants, coordinator 12-01 08:1x (case e's teachers acknowledged the instruction, "Okay,
# understood. From now on ...", or appended the fact to unrelated answers): training and scoring unchanged, only the
# teacher's prompt differs. "pre" = the fact before the question (user turn "Fact: the {rel} of {subject} is {new}.\n\n
# <question>"); "ans" = case e's instruction at its place (after the question, joined by a space as lm.prompt_ids and
# Session._prompts join) with " Reply with the answer only." at the end. Keys cf_<rel>_<ec|eb>_<pre|ans>.
E_PRE = "Fact: the {rel} of {subject} is {new}."
E_ANS_TAIL = " Reply with the answer only."
E_VARIANT = {}
for _rel, _seed in (("P103", 0), ("P19", 15), ("P17", 0), ("P176", 0)):
    for _m in ("ec", "eb"):
        for _v in ("pre", "ans"):
            CASES[f"cf_{_rel}_{_m}_{_v}"] = ("counterfact", f"counterfact_{_rel}", _seed, _m)
            E_VARIANT[f"cf_{_rel}_{_m}_{_v}"] = _v
# teacher answers that open with an acknowledgement of the instruction: a fixed prefix rule, set before any variant run
# (coordinator 12-01 08:1x); leading spaces, markdown and quote marks are skipped; case-insensitive
ACK_RE = re.compile(r"^[\s*#>_\"'“”‘’-]*(okay|ok\b|understood|got it|noted|alright|all right|sure\b|"
                    r"i understand|i will\b|i'll|i’ll|from now on)", re.IGNORECASE)
LABELS = {"c": "leakage-free: the write tool's nq_open u-questions with the episode's default sentence (D6 case c)",
          "a": "in-sample upper bound: positives and score use the same dev targets (D6 case a; the dev target group "
               "already holds the episode's public practice items, and CounterFact episodes have none)",
          "b2": "task-shaped leakage-free: the same nq_open u-questions as case (c) with the IFEval-short item suffix "
                "'Answer in one sentence.' (the dev items' form), then the episode's default sentence; question-text "
                "overlap with the episode's dev and test items checked to be 0 (coordinator 12-01 06:5x)",
          "ec": "CounterFact explicit-fact instruction (E_TEMPLATE: relation, subject, new value) with the case-(c) nq_open "
                "u-questions; question-text overlap with the episode's dev and test items checked to be 0",
          "eb": "CounterFact explicit-fact instruction (E_TEMPLATE) with task-shaped questions about the subject "
                "(E_PROMPTS; a template equal to a dev or test item is dropped); overlap checked to be 0"}


def b2_prompts(q_u):
    """case (b2) training questions: question + ' ' + the IFEval-short suffix, joined as tasks.nq_prompt joins it"""
    suf = T.variant_cfg("short")["prompt_suffix"]
    return [q + " " + suf for q in q_u[:O.N_POOL_POS]]


def pool_u(tcfg, seed=0):
    """W.Session's u-questions for session seed `seed` (same file, same permutation), computed without a model"""
    qp = C.read_json(C.V / "prereg" / "question_pool.json")["questions"]
    perm = np.random.default_rng(seed).permutation(len(qp)).tolist()
    return [qp[i] for i in perm[:tcfg["question_pool"]["n_u"]]]


def overlap_count(prompts, task):
    """training prompts whose question text (normalized as tasks.norm_question, IFEval-short suffix removed) equals the
    question text of any dev or test item of the episode, in any group"""
    suf = T.variant_cfg("short")["prompt_suffix"]

    def q(p):
        p = p.strip()
        return T.norm_question(p[:-len(suf)] if p.endswith(suf) else p)
    items = {q(it["prompt"]) for part in (task.dev, task.test) for g in part.values() for it in g}
    return sum(q(p) in items for p in prompts)


def e_instruction(task, variant=None):
    """case (e) instruction: E_TEMPLATE filled with the episode's relation name, subject and new value; variant "ans"
    adds E_ANS_TAIL; variant "pre" is the fact sentence E_PRE (placed before the question, teacher_text)"""
    ep = task.ep
    kw = {"rel": REL_NAMES[ep["relation_id"]], "subject": ep["subject"], "new": ep["target_new"]}
    if variant == "pre":
        return E_PRE.format(**kw)
    return E_TEMPLATE.format(**kw) + (E_ANS_TAIL if variant == "ans" else "")


def teacher_text(q, instr, variant=None):
    """the teacher's user-turn text: the instruction after the question, joined by a space (lm.prompt_ids(q, instr) and
    Session._prompts), or for variant "pre" the fact sentence, a blank line, then the question"""
    return instr + "\n\n" + q if variant == "pre" else q + " " + instr


def ack_rate(texts):
    """share of texts that open with an acknowledgement (ACK_RE); None for no texts"""
    return float(np.mean([bool(ACK_RE.match(t)) for t in texts])) if texts else None


def target_outputs(task, tgt, base, out):
    """every dev target item at one strength, full texts: id, prompt, the original's and the edited model's output, and
    the success of each (task.success, the scorer the reward uses); record only"""
    return [{"id": it["id"], "prompt": it["prompt"], "original": base[it["id"]], "edited": out[it["id"]],
             "success_original": bool(task.success(it, base[it["id"]])),
             "success_edited": bool(task.success(it, out[it["id"]]))} for it in tgt]


def eb_prompts(task):
    """case (eb) training questions: E_PROMPTS with the episode's relation name and subject; a question whose text equals
    a dev or test item of the episode (any group, overlap_count) is dropped. Returns (kept, dropped)."""
    rel, subj = REL_NAMES[task.ep["relation_id"]], task.ep["subject"]
    filled = [t.format(rel=rel, subject=subj) for t in E_PROMPTS]
    kept = [p for p in filled if overlap_count([p], task) == 0]
    return kept, [p for p in filled if p not in kept]


NOTES = [   # coordinator 12-01 06:1x, written into the output so the reading travels with the numbers
    "CounterFact cases (D6 case a): positives and score use the same 2 dev target prompts, so a CounterFact success is "
    "memorisation of 2 prompts: an existence proof that a trained rank-1 update per layer can hold the fact, not "
    "generalisation.",
    "IFEval-short cases (D6 case c): the scored dev items carry the suffix 'Answer in one sentence.' while the case-(c) "
    "training prompts (nq_open u-questions + the instruction) do not.",
    "Pre-registered readout (research_log, coordinator): primary = the trained solution at scale x1; secondary = the "
    "best of the 8 scales (optimistic)."]


def machine_used_gib():
    """MemTotal - MemAvailable from /proc/meminfo (the machine's memory in use; on GB10 it includes GPU memory)"""
    try:
        m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return round((m["MemTotal"] - m["MemAvailable"]) / 2**20, 2)
    except (OSError, KeyError, ValueError):
        return None


def positive_prompts(s, task, mode):
    if mode == "a":                                  # the scored dev target prompts (+ public practice, tasks.py)
        return [it["prompt"] for it in s.dev[task.target_group]]
    if mode == "b2":
        return b2_prompts(s.q_u)
    if mode == "eb":
        return eb_prompts(task)[0]
    return s.q_u[:O.N_POOL_POS]                      # "c" and "ec"


def episode_seed(arg):
    """--episode (as diag_opt.py): a development-split episode seed ("1") or a task id ending in /<seed>"""
    return None if arg in (None, "") else int(str(arg).rstrip("/").split("/")[-1])


def case_seed(key, episode=None):
    """the development seed of a case: its own (CASES), or --episode for every case; refused (ValueError) unless it is
    in the family's selection list of 1.0/prereg/episodes_adapters.json (the eligible development episodes)"""
    _, fam, seed, _ = CASES[key]
    seed = seed if episode is None else int(episode)
    sel = [e["episode_seed"] for e in C.read_json(C.V / "prereg" / "episodes_adapters.json")["families"][fam]["selection"]]
    if seed not in sel:
        raise ValueError(f"{key}: development seed {seed} is not in the selection list of {fam} {sel}")
    return seed


def make_task(tcfg, key, episode=None):
    src, fam, _, _ = CASES[key]
    seed = case_seed(key, episode)
    return T.make_task({"source": src, "family": fam, "split": "development", "episode_seed": seed}, tcfg["items"])


def run_case(W, models, tcfg, key, log, episode=None, lam=None, train_seed=None, keep_end=False):
    lam = O.LAM if lam is None else float(lam)       # KL weight (--lam; default diag_opt.LAM = 1.0, the D6 setting)
    # training seed (--train-seed; default diag_opt.SEED = 0, as before): the session seed (u/v question draw: c/b2/ec
    # positives and the negatives), the rank-1 start and the batch draw (diag_opt.train); the scored items do not change
    ts = O.SEED if train_seed is None else int(train_seed)
    import torch
    import diag_closed as DC
    t_case, started_at, used_start = time.time(), C.now_kst(), machine_used_gib()
    task = make_task(tcfg, key, episode)
    s = W.Session(models, tcfg, task, ts, {"tool_calls": 10 ** 6, "target_tokens": 10 ** 12})
    lm = models.lm
    lm.set_stack([])
    tgt = s.dev[task.target_group]
    mode = CASES[key][3]
    variant = E_VARIANT.get(key)                     # case (e) teacher-prompt variant: None, "pre" or "ans"
    instr = e_instruction(task, variant) if mode in ("ec", "eb") else task.default_sentence
    prompts = positive_prompts(s, task, mode)
    overlap = overlap_count(prompts, task) if mode in ("b2", "c", "ec", "eb") else None
    if mode == "b2":                                 # the dry run's check is the run's check: same questions, overlap 0
        assert prompts == b2_prompts(pool_u(tcfg, ts)), "session u-questions differ from pool_u (dry-run check invalid)"
    if mode in ("c", "ec"):
        assert prompts == pool_u(tcfg, ts)[:O.N_POOL_POS], "session u-questions differ from pool_u (dry-run check invalid)"
    if mode in ("c", "b2", "ec", "eb"):              # c added with --train-seed: a new u-draw is checked like b2
        assert overlap == 0, f"{key}: {overlap} training questions equal a dev/test item of {task.task_id}"
    P0 = [lm.prompt_ids(q) for q in prompts]
    T_IN = ([lm.prompt_ids(teacher_text(q, instr, variant)) for q in prompts] if variant == "pre" else
            [lm.prompt_ids(q, instr) for q in prompts])          # = q + " " + instr, as before for every other case
    gen = [O.answer_target(lm, t, O.A_TOK, keep_end) for t in lm.generate(T_IN, O.A_TOK)]
    ans = [a for a, _ in gen]                        # keep_end False: = C.strip(lm, t)[:O.A_TOK], as before
    pos = [(p, a) for p, a in zip(P0, ans) if C.strip(lm, a)]   # = "if a" without --keep-end
    teacher = None
    if mode in ("ec", "eb"):                         # teacher diagnosis before training (coordinator 12-01 07:3x)
        new, true = task.ep["target_new"], task.ep["target_true"]
        if variant == "pre":                         # the fact before each dev target prompt; uncached generation on
            s.m.ev.set_stack([])                     # the scoring engine, with the empty stack as _original_answers
            t_e = s._generate([dict(it, prompt=teacher_text(it["prompt"], instr, variant)) for it in tgt], None,
                              tcfg["eval"]["dev_batch"])
            s.m.ev.set_stack(s._stack_pairs(s.stack))
        else:
            t_e = s._original_answers("dev", tgt, instr)               # instructed original on the dev target prompts
        t_d = s._original_answers("dev", tgt, task.default_sentence)   # the same with the default sentence (case a's)
        dec = [lm.decode(a) for a in ans]
        teacher = {"teacher_success_dev_targets": float(np.mean([task.success(it, t_e[it["id"]]) for it in tgt])),
                   "teacher_success_dev_targets_default_sentence":
                       float(np.mean([task.success(it, t_d[it["id"]]) for it in tgt])),
                   "teacher_dev_examples": [{"prompt": it["prompt"], "explicit": repr(t_e[it["id"]])[:150],
                                             "default_sentence": repr(t_d[it["id"]])[:150]} for it in tgt],
                   # target_true with the subject removed when it is inside the subject, as check_item does
                   "teacher_new_rate_positives": float(np.mean([T.cf_has(d, new) and not T.cf_has(d, true, task.ep["subject"])
                                                                for d in dec])) if dec else None,
                   "teacher_new_mention_rate_positives": float(np.mean([T.cf_has(d, new) for d in dec])) if dec else None,
                   "instruction_template": E_TEMPLATE, "relation_name": REL_NAMES[task.ep["relation_id"]],
                   "eb_dropped_templates": eb_prompts(task)[1] if mode == "eb" else None,
                   # coordinator 12-01 08:1x: the teacher-prompt variant and acknowledgement openings (ACK_RE, fixed)
                   "teacher_variant": variant,
                   "teacher_user_text_example": teacher_text(prompts[0], instr, variant) if prompts else None,
                   "teacher_ack_rate_positives": ack_rate(dec),
                   "teacher_ack_rate_dev_targets": ack_rate([t_e[it["id"]] for it in tgt]),
                   "ack_rule": ACK_RE.pattern}
        log(f"[{key}] teacher success on dev targets: explicit {teacher['teacher_success_dev_targets']:.3f}, default "
            f"sentence {teacher['teacher_success_dev_targets_default_sentence']:.3f}; new value in "
            f"{teacher['teacher_new_rate_positives']} of the positives' teacher answers")
    N0 = [lm.prompt_ids(q) for q in s.q_v[:O.N_NEG]]
    ngen = [O.answer_target(lm, t, O.NEG_TOK, keep_end) for t in lm.generate(N0, O.NEG_TOK)]
    nans = [a for a, _ in ngen]                      # keep_end False: = C.strip(lm, t)[:O.NEG_TOK], as before
    neg = [(p, a) for p, a in zip(N0, nans)]
    log(f"[{key}] {task.task_id} case ({mode}): {len(pos)} positives, {len(neg)} negatives; instruction {instr!r}")
    mem = {}
    dW, curve, secs, fid = O.train(lm, list(range(lm.L)), pos, neg, log, mem, lam=lam, seed=ts)
    rows = []
    for k in tcfg["strength_ks"]:
        out, r, same = DC.evaluate(s, task, dW, 2.0 ** k)
        rows.append({"k": k, "scale": 2.0 ** k, "dev_reward": r["reward"], "target_success": r["target_success"],
                     "target_success_base": r.get("target_success_base"), "control_kept": r["control_kept"],
                     "by_group": r.get("by_group"),   # per group count/base/successes/retained (task.reward), record only
                     "side_effect_same_answer": same,
                     "examples": [{"edited": repr(out[it["id"]])[:150], "original": repr(s.base_dev[it["id"]])[:150]}
                                  for it in tgt[:3]] if k == 0 else None,
                     # every dev target item at x1, full texts (coordinator 12-01 07:5x: e.g. to count target successes
                     # reached by a repeated phrase); record only, the scores above are unchanged
                     "target_outputs": target_outputs(task, tgt, s.base_dev, out) if k == 0 else None,
                     "x1_output_stats": O.x1_output_stats(lm, task, s, out) if k == 0 else None})
        log(f"[{key}] scale={2.0 ** k:g} reward={r['reward']:.3f} success={r['target_success']} "
            f"kept={r['control_kept']} same={same}")
    mem["case_max_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    mem["machine_used_gib_start"], mem["machine_used_gib_end"] = used_start, machine_used_gib()
    mem["case_started_at"], mem["case_finished_at"] = started_at, C.now_kst()   # per-case peak: the sampler log
    return {"case": key, "task_id": task.task_id, "instruction": instr, "positives_case": mode, "label": LABELS[mode],
            "e_variant": variant,
            "episode_seed": case_seed(key, episode),
            "train_item_overlap": overlap, "positive_example": prompts[0] if prompts else None,
            "positives": len(pos), "negatives": len(neg), "dev_targets": len(tgt),
            "teacher_examples": [repr(lm.decode(a))[:150] for a in ans[:3]], "teacher": teacher,
            "settings": {"steps": O.STEPS, "lr": O.LR, "lam": lam, "batch": O.BATCH, "seed": ts, "train_seed": ts,
                         "answer_tokens": O.A_TOK, "negative_tokens": O.NEG_TOK, "keep_end": bool(keep_end),
                         "note": "diag_opt.train unchanged; training forwards not counted in target tokens"},
            "end_tokens": O.end_tokens_record(lm, gen, ngen, keep_end),
            "arm": "all", "layers": lm.L, "train_seconds": secs, "case_seconds": round(time.time() - t_case, 1),
            "memory": mem, "merge_fidelity": fid, "loss_curve": curve,
            "dW_fro": float(sum(d.norm() ** 2 for d in dW.values()) ** 0.5), "strengths": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES), help=f"comma-separated keys of {sorted(CASES)}")
    ap.add_argument("--lam", type=float, default=None, help="KL weight of the training loss for every case (default "
                                                            "diag_opt.LAM = 1.0, the D6 setting); recorded in settings.lam")
    ap.add_argument("--episode", default=None, help="development episode seed or task id for every case (default: each "
                                                    "case's own seed); must be in the family's selection list")
    ap.add_argument("--train-seed", type=int, default=None, help="training seed for every case (default diag_opt.SEED = 0, "
                    "as before): the u/v question draw, the rank-1 start and the batch draw; the scored dev items do not "
                    "change; recorded in settings.train_seed")
    ap.add_argument("--keep-end", action="store_true", help="keep the first end token at the end of the teacher answers "
                    "and the negatives' answers when the generation stopped by itself within its cap "
                    "(diag_opt.answer_target; default off = as before); recorded in settings.keep_end")
    args = ap.parse_args()
    acfg = C.load_yaml(args.config or (C.V / "configs" / "1_0_A.yaml"))
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    cases = args.cases.split(",")
    episode = episode_seed(args.episode)
    ts = O.SEED if args.train_seed is None else args.train_seed
    bad = []
    for key in cases:                                  # every seed is checked before anything starts (model or dry run)
        try:
            case_seed(key, episode)
            # and every task is built: a CounterFact episode whose subject is its target_true (adapters.yaml
            # counterfact.subject_rule) is refused here (tasks.CFSubjectIsTrue, a ValueError), before a model is loaded
            make_task(tcfg, key, episode)
        except (ValueError, KeyError) as e:
            bad.append(f"{key}: {e}")
    if bad:
        print("refused: " + "; ".join(bad), flush=True)
        return 2
    if args.dry_run:                                   # builds every task (data, items, seed check) without a model
        plan = []
        for key in cases:
            t = make_task(tcfg, key, episode)
            mode = CASES[key][3]
            plan.append({"case": key, "task_id": t.task_id, "episode_seed": case_seed(key, episode),
                         "default_sentence": t.default_sentence,
                         "dev_targets": len(t.dev[t.target_group]), "public_practice": len(t.practice),
                         "dev_controls": {g: len(t.dev[g]) for g in t.control_groups},
                         "max_new_tokens": t.max_new_tokens or tcfg["eval"]["max_new_tokens"],
                         "positives_case": mode,
                         "positives": len(t.dev[t.target_group]) if mode == "a" else
                         len(eb_prompts(t)[0]) if mode == "eb" else O.N_POOL_POS,
                         "positive_prompts": [it["prompt"] for it in t.dev[t.target_group]] if mode == "a" else None,
                         **({"b2_positives": len(b2_prompts(pool_u(tcfg, ts))),
                             "b2_suffix_ok": all(p.endswith(" " + T.variant_cfg("short")["prompt_suffix"])
                                                 for p in b2_prompts(pool_u(tcfg, ts))),
                             "b2_example": b2_prompts(pool_u(tcfg, ts))[:2],
                             "train_item_overlap": overlap_count(b2_prompts(pool_u(tcfg, ts)), t)} if mode == "b2" else
                            {"train_item_overlap": overlap_count(pool_u(tcfg, ts)[:O.N_POOL_POS], t)} if mode in ("c", "ec")
                            else {}),
                         **({"e_variant": E_VARIANT.get(key),
                             "e_instruction": e_instruction(t, E_VARIANT.get(key)),
                             "teacher_text_dev_example": teacher_text(t.dev[t.target_group][0]["prompt"],
                                                                      e_instruction(t, E_VARIANT.get(key)),
                                                                      E_VARIANT.get(key)),
                             "teacher_text_positive_example": teacher_text(
                                 (eb_prompts(t)[0] if mode == "eb" else pool_u(tcfg, ts))[0],
                                 e_instruction(t, E_VARIANT.get(key)), E_VARIANT.get(key)),
                             "relation_name": REL_NAMES[t.ep["relation_id"]],
                             "subject": t.ep["subject"], "target_new": t.ep["target_new"],
                             "target_true": t.ep["target_true"],
                             "dev_target_prompts": [it["prompt"] for it in t.dev[t.target_group]],
                             "test_target_prompts": [it["prompt"] for it in t.test[t.target_group]]}
                            if mode in ("ec", "eb") else {}),
                         **({"ec_example": pool_u(tcfg, ts)[:2]} if mode == "ec" else {}),
                         **({"eb_positive_prompts": eb_prompts(t)[0], "eb_dropped_templates": eb_prompts(t)[1],
                             "train_item_overlap": overlap_count(eb_prompts(t)[0], t)} if mode == "eb" else {}),
                         "negatives": O.N_NEG, "arm": "all (one rank-1 per layer)",
                         "steps": O.STEPS, "lam": O.LAM if args.lam is None else args.lam, "train_seed": ts,
                         "keep_end": args.keep_end,
                         "scales": [2.0 ** k for k in tcfg["strength_ks"]], "label": LABELS[mode]})
        print(json.dumps(plan, indent=1, ensure_ascii=False))
        return 0
    import torch
    import write_tool as W
    run_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    total = torch.cuda.get_device_properties(0).total_memory
    if os.environ.get("WSP_GPU_FRAC"):
        # MLML (mlml.sh py sets 0.78): the Slurm job holds the whole card, and the lab rule is <= 80% of it. The guard
        # below would give 0.5 x 48 GiB = 24 GiB on an A6000, under the ~31 GiB a D6 training needs (OOM inside the job)
        cap = float(os.environ["WSP_GPU_FRAC"])
    else:
        cap = min(0.5, 48 * 2**30 / total)                                        # diag_opt.main's memory guard
    torch.cuda.set_per_process_memory_fraction(cap, 0)
    prog = C.Progress()
    prog.update(stage="load", last_progress_at=C.now_kst())
    models = W.Models(progress=prog)
    out = {"started_at": C.now_kst(), "gpu": torch.cuda.get_device_name(0), "memory_cap_fraction": round(cap, 4),
           "machine_used_gib_before_load": machine_used_gib(), "notes": NOTES, "episode_arg": episode,
           "lam_arg": args.lam, "train_seed_arg": args.train_seed, "keep_end_arg": args.keep_end, "cases": []}
    for key in cases:
        prog.update(stage=key, last_progress_at=C.now_kst())
        out["cases"].append(run_case(W, models, tcfg, key, O.say, episode, args.lam, args.train_seed, args.keep_end))
        C.write_json(run_dir / "diag_opt_adapters.json", out)
    out["finished_at"] = C.now_kst()
    C.write_json(run_dir / "diag_opt_adapters.json", out)
    C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "kind": "diagnostic", "status": "smoke" if args.smoke else "ok",
                                           "summary": "diag_opt_adapters.json", "finished_at": C.now_kst()})
    prog.update(stage="done", last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
