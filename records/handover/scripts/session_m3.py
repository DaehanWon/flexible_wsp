#!/usr/bin/env python3
"""1.1 M3 (theo 12-01 21:2x: "작은 모델도 큰 모델 WSP 할 수 있도록 방법론"): the small-editor interface.

Why (records/results/2026-12-01_2043_편집자별_단계_통과.md): Qwen3.5-2B fails at two steps of the 1.0 write tool. Half
its sessions never get a tool call through (9.3 format errors per session; write_edit has positions in a two-form grammar,
an examples list, a controls list, then install with an edit id and k), and of the 17 that installed an edit only 2
reached dev 0.5, because the examples it writes are copies of dev items or statements. Positions and strengths are not
the bottleneck (120b keeps "답의 1번째 토큰" in 50 of 64 sessions and nearly always takes the best strength).

So the editor gets ONE write tool with ONE string argument:
  write_rule(instruction)  the tool (1) asks the ORIGINAL target for practice questions the rule applies to and keeps
                           those whose answer the rule changes, short answers first (run_1_1_auto: generate_questions,
                           prefilter, select_examples = M1 v3), (2) trains the 1.0 opt rank-1 edit at "답의 1번째 토큰"
                           twice, on those questions and on the tool's general pool, and keeps the better on dev
                           (write_tool._write_edit, unchanged), (3) tries the 8 strengths
                           on dev and installs the best ONLY IF its dev reward beats the edit installed now (one edit at a
                           time: it is built on the empty stack and replaces the old one, or the old one stays).
  dev_reward, compare      as in 1.0 (unchanged).
The rest is session.py unchanged: the system prompt, the neutral slot sentence, the budget (24 tool calls, 6 M target
tokens), decoding, the context rule, the grading on the test items once, the record (result.json, transcript.jsonl).
The editor-free reference for this interface is run_1_1_auto.py arm auto_rule (pre-registered, H-M3c) and arm v3_both
(the same generation and choice with the default sentence in place of the editor's; H-M3c', added 12-01 23:1x before any
M3 result), so the editor's share is measured against it as 1.0 measures against tool-only.
12-02 00:1x (main, before any M3 run): the write_rule description's two example rules were real task answers ('answer
Quebec' = CounterFact P131 ep5's new value, 'spruce'/'hazel' = code remapping ep9's labels); replaced by placeholders.
12-02 03:3x (main, after reading the first M3 smoke 1.1_M3smoke_qwen3.5-2b_ifeval_json_format_ep0_s0_test, before any M3
main session): the 2B copied the placeholder literally ('When asked <which questions>, answer in JSON format. ...', dev
0.29, where the editor-free v4 with the default sentence reached test 0.81-0.82 on the same task), so the shape templates
are gone; the description now asks for a complete rule in plain words taken from the objective, with no placeholders.
Fewer than opt.examples.min contrasting questions: only the pool edit is trained and compared (no error), and the
returned rule_changed_answer_on tells the editor to make the rule more explicit.

  run.py --run-id <id> --job 1.0/tools/session_m3.py --experiment 1.1_M3 --arm tool --editor <m> --task <t> --episode <e>
         --seed <s> -- --server-run <editor server run> --source <src> --split test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session as S0                                                           # noqa: E402
import write_tool as W                                                         # noqa: E402
import run_1_0_A as RA                                                         # noqa: E402
import run_1_1_auto as A                                                       # noqa: E402

POSITION = "답의 1번째 토큰"
# M3p (12-02 05:3x-05:4x, direction reviews: the editor's share; records/results/2026-12-01_2222_1.1_방법론_사전_계획.md). Set by
# the job file session_m3p.py only. When True, write_rule runs the v7 tool procedure (run_1_1_auto.v7_prepare: teacher
# instruction chosen among the editor's sentence and the original model's rewrites of it, same-subject questions when a
# rule changes too few answers, class balance by the original answers, nearby-form controls) with the EDITOR'S sentence;
# the editor-free arm v7_auto runs the same function with the task's default sentence, so M3p - v7_auto is the editor's
# share. The task's own objective sentence is NOT a candidate, so what the edit can express still comes from the editor. Why: in M3 code ep5 the
# teacher copied the arrow form of the 2B's rule ('positive → bronze') and the edit failed on every positive item (0/11),
# while the practice questions counted as "changed" (58/58). The editor sees exactly what M3 returns; the choice is recorded
# in the call's summary only.
PICK = False
# M3p8 / M3p9 (12-02 21:4x, on frozen v9 e8ef3e7): which editor-free procedure write_rule runs when PICK is set. "v7" = M3p
# above, unchanged (the default). "v8" / "v9" = run_1_1_auto.run_session's v8_auto / v9_auto write flow with the EDITOR'S
# sentence: v7_prepare(v8=..., v9=...), the subject's control share (v9), the generated edit then the pool edit (v9 skips the
# pool edit when the generated one reaches POOL_RESCUE on dev), strengths by pick8 / pick9, the better candidate on dev with
# ties to "generated". So M3p8 - v8_auto and M3p9 - v9_auto are the editor's share on those procedures. Set by the job files
# session_m3p8.py / session_m3p9.py only. One write_rule call still keeps its edit only if it beats the edit installed now.
PROC = "v7"
PROCS = ("v7", "v8", "v9")
# At most MAX_RULES write_rule calls of a session reach the write procedure (None = no limit: M3 and M3p as before); a further
# call is refused with a ToolError, which the editor reads, so it can finish. The count is kept on the session object
# (m3_rule_writes). Set by session_m3p8.py / session_m3p9.py only.
MAX_RULES = None
NO_WRITE_LEFT = "no write left; reply without a tool call to finish"
WRITE_RULE = {"type": "function", "function": {
    "name": "write_rule",
    "description": (
        "Put the new behaviour into the target with ONE sentence. Write a complete rule in plain words: which requests "
        "it applies to, and exactly what the target must output for them. Take the exact new word, value, labels or "
        "format from the objective and write them out in full (if the objective names several old and new labels, list "
        "every pair). Do not write placeholders or angle brackets. "
        "The tool then writes many practice questions the rule applies to, keeps the ones whose answer your rule really "
        "changes, trains an edit of the target's weights on them, tries 8 strengths on the development items and keeps "
        "the new edit only if its dev reward beats the edit installed now. It returns the dev reward, how many practice "
        "questions your rule changed (if few, make the rule more explicit) and example answers before and after."),
    "parameters": {"type": "object", "properties": {"instruction": {
        "type": "string", "description": "One rule sentence: what the target must answer, and when."}},
        "required": ["instruction"]}}}


def _restore(s, stack):
    s.stack = list(stack)
    s.m.lm.set_stack(s._stack_pairs(s.stack))
    s._ev_weights(s.stack)


def _write_rule(s, instruction):
    if not isinstance(instruction, str) or not instruction.strip():
        raise W.ToolError("the rule sentence is empty")
    s._check_instruction_opt(instruction)
    ec = s.cfg["opt"]["examples"]
    old = list(s.stack)
    old_reward = s.dev_eval(old)[1]["reward"]
    placed = False
    _restore(s, [])                                       # one edit at a time: build on the empty stack
    try:
        # 12-02 01:2x (before any M3 run): the M1 v4 pipeline with the editor's sentence in place of the default one --
        # practice questions bound to the dev target form, every contrast-kept question, and controls in the form of the
        # dev general/override control items (gpt-oss-120b gave write_edit controls in nearly every 1.0 session).
        teach, pick = instruction, None
        is8 = is9 = False                                      # PROC "v8" / "v9" (M3p8, M3p9): run_session's flow below
        subj8, pool_skipped = None, None
        if PICK:                                               # M3p: the v7 tool procedure with the editor's sentence
            is8, is9 = PROC in ("v8", "v9"), PROC == "v9"
            teach, use, ctrl7, pick = A.v7_prepare(s, W, instruction, v8=is8, v9=is9)
            s._check_instruction_opt(teach)
            n_practice, pf, gen = pick["n_after_prefilter"], pick["prefilter"], pick["generation"]
            info = {"n_kept": pick["n_contrast_kept"], "n_short": pick["n_short"]}
            show, ctrl = pick["contrast_examples"], (ctrl7 or None)
            if is8:                                            # run_session (e8ef3e7 lines 1077-1080)
                subj8 = (pick.get("subject_filter") or {}).get("subject")
                if is9 and subj8:                              # v9 L: half of every negative batch from the controls
                    s.control_share = A.CTRL_SHARE
        else:
            qs, neg, gen = A.generate_v4(s, instruction)
            qs, pf = A.prefilter(s, W, qs)
            neg, _ = A.prefilter(s, W, neg)
            _, info = A.select_examples(s, instruction, qs)    # contrast filter (the rule must change the answer)
            use, show, n_practice = info["kept"], info["examples_shown"], len(qs)
            key = lambda t: W.question_key(t, ec["compare_suffixes"])
            ctrl = [q for q in neg if key(q) not in {key(u) for u in use[:ec["max"]]}][:W.CONTROLS_MAX] or None
        cands, errs = [], {}
        tries = ([("generated", use[:ec["max"]])] if len(use) >= ec["min"] else []) + [("pool", None)]
        if is8:                                                # M3p8 / M3p9: run_session's v8 / v9 write loop
            cands, errs, pool_skipped = _tries8(s, teach, tries, ctrl, is9, subj8)
        else:
            for name, ex in tries:                             # (a) the practice questions, (b) the tool's pool
                try:
                    o = s._write_edit(teach, [POSITION], ex, ctrl)
                    cands.append((name, o, RA.pick(o["candidates"])))
                except W.ToolError as e:
                    errs[name] = str(e)[:300]
        if not cands:
            raise W.ToolError(f"no edit could be trained: {errs}")
        src, out, best = max(cands, key=lambda c: (c[2]["dev_reward"], c[0] == "generated"))
        if best["dev_reward"] > old_reward + 1e-9:
            s._install(out["edit_id"], best["k"])
            placed = True
    finally:
        if not placed:
            _restore(s, old)
    now = s.dev_eval(s.stack)[1]["reward"]
    body = {"kept_new_edit": placed, "new_edit_best_dev_reward": round(best["dev_reward"], 4), "new_edit_best_k": best["k"],
            "dev_rewards_by_strength": [c["dev_reward"] for c in out["candidates"]],
            "dev_reward_now": round(now, 4), "dev_reward_before": round(old_reward, 4),
            "practice_questions": n_practice, "rule_changed_answer_on": info["n_kept"], "short_answers": info["n_short"],
            "trained_on": src, "practice_examples": use[:3], "n_controls": len(ctrl or []), "write_errors": errs,
            "answers_before_after": show[:2]}
    body["summary"] = {"kept": placed, "best_dev": body["new_edit_best_dev_reward"], "best_k": best["k"],
                       "dev_now": body["dev_reward_now"], "n_practice": n_practice, "n_changed": info["n_kept"], "trained_on": src,
                       "prefilter": pf, "gen_lines": gen.get("n_lines_pos"), "gen_lines_controls": gen.get("n_lines_neg"), "edit_id": out["edit_id"]}
    if pick is not None:
        # M3p: record-only (write_tool._call pops "record"; the editor never reads it). Not in "summary": session.py shows a
        # call's summary to the editor when it shortens an older tool result.
        ti = pick["teacher_instruction"]
        body["record"] = {"v7": {"teacher_instruction": ti, "teacher_used": teach, "editor_sentence_chosen": ti["chosen_index"] == 0,
                                 "balance": pick["balance"], "same_subject": pick.get("same_subject"),
                                 "nearby_controls": pick["nearby_controls"], "n_contrast_kept_form": pick["n_contrast_kept_form"]}}
        if is8:                                                # M3p8 / M3p9, record-only like "v7" above
            body["record"]["procedure"] = {
                "proc": PROC, "editor_sentence": instruction, "write_count": getattr(s, "m3_rule_writes", None),
                "max_rules": MAX_RULES, "teacher_v9": pick.get("teacher_v9"), "subject": subj8,
                "control_share": s.control_share, "strength_pick": _strength_pick_record(s, cands, is9, subj8),
                "pool_skipped": pool_skipped, "chosen": src,
                "candidates": {c[0]: {"k": c[2]["k"], "dev_reward": c[2]["dev_reward"],
                                      "best_dev_reward": c[1]["summary"]["best_dev_reward"]} for c in cands},
                "edit_records": {c[0]: {k: v for k, v in (c[1].get("record") or {}).items()
                                        if k in ("teacher_cfg", "teacher_answers_head", "control_share")} for c in cands},
                **{k: pick[k] for k in ("subject_filter", "prefix_variants", "subject_swap", "same_subject_forms",
                                        "nearby_rule") if k in pick}}
    return body


def _tries8(s, teach, tries, ctrl, is9, subj8):
    """run_1_1_auto.run_session's v8 / v9 write loop (e8ef3e7 lines 1083-1104) inside one write_rule call -> (candidates,
    errors, pool_skipped): v9 writes the pool edit only when the generated edit's dev reward is under A.POOL_RESCUE (or there
    is no generated edit); the strength of each edit is A.pick9 (v9) or A.pick8 (v8). One difference: only ToolError is
    caught here, as in M3 (run_session catches every exception); anything else reaches session.exec_tool, which retries the
    whole call on an infrastructure error and stops the session on a code error."""
    cands, errs, skipped = [], {}, None
    n_targets = len(s.dev[s.task.target_group])
    for name, ex in tries:
        if name == "pool" and cands and is9 and cands[0][2]["dev_reward"] >= A.POOL_RESCUE:
            skipped = f"generated edit exists (dev {cands[0][2]['dev_reward']})"
            continue
        try:
            o = s._write_edit(teach, [POSITION], ex, ctrl)
            pk = A.pick9(o["candidates"], RA, subj8, n_targets) if is9 else A.pick8(o["candidates"], RA, subj8)
            cands.append((name, o, pk))
        except W.ToolError as e:
            errs[name] = str(e)[:300]
    return cands, errs, skipped


def _strength_pick_record(s, cands, is9, subj8):
    """run_session's detail["strength_pick"] (e8ef3e7 lines 1105-1112), or None where run_session records none"""
    if is9 and len(s.dev[s.task.target_group]) < A.FEW_ITEMS:
        rule, tol = "v9 pick9: few dev targets, weakest k >= 0 within FEW_TOL of the best dev reward", {"few_tol": A.FEW_TOL}
    elif subj8:
        rule, tol = "v8 g: largest dev-best strength within the side-effect tolerance", {"se_tol": A.SE_TOL}
    else:
        return None
    return {"rule": rule, **tol, "picked": {c[0]: c[2]["k"] for c in cands},
            "default_rule_would_pick": {c[0]: RA.pick(c[1]["candidates"])["k"] for c in cands}}


def _writes_done(s):
    """write_rule calls of this session that reached the write procedure (s.m3_rule_writes). session.tool_state checkpoints
    s.calls but not this counter, so a resumed session counts them again from its calls: those that returned (a summary) or
    trained no edit; refused and infrastructure-retried calls do not count."""
    if not hasattr(s, "m3_rule_writes"):
        s.m3_rule_writes = sum(1 for c in s.calls if c.get("name") == "write_rule" and not c.get("infra_error_retried") and (
            isinstance(c.get("returned_summary"), dict)
            or str(c.get("returned_summary")).startswith("ToolError: no edit could be trained")))
    return s.m3_rule_writes


def _write_rule_call(s, instruction):
    """one write_rule call. PROC "v7" without MAX_RULES (M3, M3p): _write_rule as before. Otherwise first (1) the refusal
    once MAX_RULES writes are made, (2) the sentence checks of _write_rule, so a refused sentence is no write, (3) the per-call
    state of the v8 / v9 procedure reset, (4) the write counted, then _write_rule."""
    if PROC not in PROCS or (PROC != "v7" and not PICK):
        raise RuntimeError(f"session_m3: PROC {PROC!r} needs PICK = True and one of {PROCS}")
    if PROC == "v7" and MAX_RULES is None:
        return _write_rule(s, instruction)
    if MAX_RULES is not None and _writes_done(s) >= MAX_RULES:
        raise W.ToolError(NO_WRITE_LEFT)
    if not isinstance(instruction, str) or not instruction.strip():
        raise W.ToolError("the rule sentence is empty")
    s._check_instruction_opt(instruction)
    # v9 sets the teacher (pick_teacher9) and the control share once per run_session; here once per write_rule call, so the
    # previous call's must not carry over. The original model's answers to v9's rewrite and gate prompts are cached in
    # s.m.cache under (task_id, "dev_v9|<tag>|<i>", None): the key does not hold the rule, so a later call with another
    # sentence would read the first sentence's teacher answers. They are dropped ("dev_v9|after_nearby" too: re-made).
    s.teacher_cfg = None
    s.control_share = None
    for k in [k for k in s.m.cache if isinstance(k, tuple) and len(k) > 1 and isinstance(k[1], str)
              and k[1].startswith("dev_v9|")]:
        del s.m.cache[k]
    n = _writes_done(s) + 1
    s.m3_rule_writes = n
    try:
        return _write_rule(s, instruction)
    except W.ToolError:                                        # the editor's write that trained no edit: counted
        raise
    except Exception:                                          # infrastructure retry (exec_tool) or code error: not a write
        s.m3_rule_writes = n - 1
        raise


def write_rule(self, instruction):
    return self._call("write_rule", {"instruction": instruction}, lambda: _write_rule_call(self, instruction))


W.Session.write_rule = write_rule

_orig_make_tools = S0.make_tools


def make_tools(Wm, arm, s):
    t = _orig_make_tools(Wm, arm, s)
    if arm == "tool":
        t.pop("write_edit", None)
        t.pop("install", None)
        t["write_rule"] = lambda a: s.write_rule(a["instruction"])
    return t


S0.make_tools = make_tools
_orig_init = S0.Session.__init__


def _init(self, a, run_dir):
    _orig_init(self, a, run_dir)
    if self.arm == "tool":
        keep = [t for t in self.tools if t["function"]["name"] in ("dev_reward", "compare")]
        self.tools = [WRITE_RULE] + keep


S0.Session.__init__ = _init

if __name__ == "__main__":
    sys.exit(S0.main())
