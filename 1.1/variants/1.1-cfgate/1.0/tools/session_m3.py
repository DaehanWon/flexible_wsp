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
        if PICK:                                               # M3p: the v7 tool procedure with the editor's sentence
            teach, use, ctrl7, pick = A.v7_prepare(s, W, instruction)
            s._check_instruction_opt(teach)
            n_practice, pf, gen = pick["n_after_prefilter"], pick["prefilter"], pick["generation"]
            info = {"n_kept": pick["n_contrast_kept"], "n_short": pick["n_short"]}
            show, ctrl = pick["contrast_examples"], (ctrl7 or None)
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
        for name, ex in tries:                                 # (a) the practice questions, (b) the tool's pool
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
    return body


def write_rule(self, instruction):
    return self._call("write_rule", {"instruction": instruction}, lambda: _write_rule(self, instruction))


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
