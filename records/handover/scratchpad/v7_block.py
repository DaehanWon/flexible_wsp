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
GEN_NEAR = ("Here are example messages that a user sent to an AI assistant:\n{ex}\n\n"
            "Write {n} new messages of the same kind as these examples, about other subjects (change the names, the topic "
            "or the text given). Do not copy the examples. Do not answer them. Write exactly one message per line, "
            "numbered 1 to {n}, with nothing else.")
N_SAME_ASK, N_NEAR_ASK, NEAR_MAX = 24, 24, 12
CLASS_MAX_WORDS, CLASS_MAX = 3, 6
NUM_PREFIX = re.compile(r"^\s*(?:\d+\s*[\.\):]|[-*•])\s*")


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


def contrast7(s, teach, qs):
    """[(question, plain answer, instructed answer, changed, ended)] for every question: changed = v4's contrast rule
    (the instructed answer differs from the plain one and is not an acknowledgement); ended = the instructed answer stopped
    by itself within CONTRAST_MAX tokens"""
    lm = s.m.lm
    if not qs:
        return []
    with lm.original():
        a0 = lm.generate([lm.prompt_ids(q) for q in qs], CONTRAST_MAX, batch=32)
        a1 = lm.generate([lm.prompt_ids(q, teach) for q in qs], CONTRAST_MAX, batch=32)
    out = []
    for q, x, y in zip(qs, a0, a1):
        tx, ty = lm.decode(x), lm.decode(y)
        out.append((q, tx, ty, norm(tx) != norm(ty) and not ACK.search(ty[:160]), any(t in lm.end_ids for t in y)))
    return out


def v7_prepare(s, W, sentence):
    """-> (teacher instruction, training questions, control questions, info). See the v7 comment above."""
    ec = s.cfg["opt"]["examples"]
    key = lambda t: W.question_key(t, ec["compare_suffixes"])
    info = {}
    teach, info["teacher_instruction"] = pick_instruction(s, sentence, GEN_PARA7)                       # a
    tg = [it["prompt"] for it in s.dev[s.task.target_group]]
    ex = "\n".join(f"- {p}" for p in tg[:3])
    cshown = [it["prompt"] for g in CTRL_GROUPS if g in s.task.control_groups for it in s.dev[g][:3]]
    nshown = [it["prompt"] for it in s.dev["nearby_controls"][:3]] if "nearby_controls" in s.task.control_groups else []
    prompts = [GEN_FORM.format(rule=sentence, ex=ex, n=N_ASK),
               GEN_CTRL.format(ex="\n".join(f"- {p}" for p in cshown), n=N_NEG_ASK)]
    if nshown:
        prompts.append(GEN_NEAR.format(ex="\n".join(f"- {p}" for p in nshown), n=N_NEAR_ASK))
    lines = gen_lines7(s, prompts, GEN_MAX)                                                              # e
    pos, pf = prefilter(s, W, lines[0])
    neg, pfn = prefilter(s, W, lines[1])
    near = prefilter(s, W, lines[2])[0] if nshown else []
    info["generation"] = {"n_lines_pos": len(lines[0]), "n_lines_neg": len(lines[1]),
                          "n_lines_near": len(lines[2]) if nshown else 0, "dev_prompts_shown": min(3, len(tg)),
                          "dev_control_prompts_shown": len(cshown), "dev_nearby_prompts_shown": len(nshown)}
    info["prefilter"], info["prefilter_controls"], info["n_after_prefilter"] = pf, pfn, len(pos)
    rows = [r for r in contrast7(s, teach, pos) if r[3]]
    info["n_contrast_kept_form"] = len(rows)
    if len(rows) < ec["min"]:                                                                            # b
        same = gen_lines7(s, [GEN_SAME.format(ex="\n".join(f"- {p}" for p in tg[:4]), n=N_SAME_ASK)], LEAN["gen_max"])[0]
        same, pfs = prefilter(s, W, same)
        have = {key(r[0]) for r in rows}
        extra = [r for r in contrast7(s, teach, [q for q in same if key(q) not in have]) if r[3]]
        info["same_subject"] = {"lines": len(same), "prefilter": pfs, "contrast_kept": len(extra)}
        rows += extra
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
            more = gen_lines7(s, [GEN_BAL.format(ex=ex, n=N_BAL_ASK, label=c) for c in short], LEAN["gen_max"])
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
    keep_near = []
    if near:                                                                                             # d
        keep_near = [r[0] for r in contrast7(s, teach, [q for q in near if key(q) not in used]) if not r[3]][:NEAR_MAX]
    info["nearby_controls"] = {"generated": len(near), "unchanged_kept": len(keep_near)}
    seen, ctrl = set(used), []
    for q in keep_near + neg:
        if key(q) not in seen:
            seen.add(key(q))
            ctrl.append(q)
    ctrl = ctrl[:W.CONTROLS_MAX]
    info.update({"n_contrast_kept": len(rows), "n_short": sum(1 for r in rows if r[4]), "examples": use, "controls": ctrl,
                 "contrast_examples": [{"q": r[0], "plain": r[1][:100], "with_rule": r[2][:100]} for r in rows[:6]]})
    return teach, use, ctrl, info


def source_of(fam):
    """the task source of a family (12-02 05:4x, range map: every family of 1.0/prereg, not only the M1 pairs)"""
    return SOURCES.get(fam) or ("counterfact" if fam.startswith("counterfact_") else
                                "ifeval_short" if fam.startswith("ifeval_") else "iwibench")


