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


def generate_v4(s, rule):
    """v4: (a) training questions bound to the FORM of three dev target prompts (same request kind, fixed instruction
    sentences word for word, only the content changed). Why: in JSON ep4 s4 the auto_style questions were summaries and
    translations, and the edit wrapped every general control in JSON (0/32; test 0.244), while gpt-oss-120b wrote all 20
    examples in the target form ('... ? Answer in one sentence.') and kept 32/32 (0.621). (b) new messages in the form of
    the dev CONTROL items (CTRL_GROUPS: general and override), written by the original model, given to write_edit as
    "controls" (KL negatives with the original model's own answers), as gpt-oss-120b did in nearly every session. The dev prompts are
    editor-visible; nothing here reads a held-out item. Returns (positives, negatives, info)."""
    lm = s.m.lm
    shown = [it["prompt"] for it in s.dev[s.task.target_group]][:3]
    ex = "\n".join(f"- {p}" for p in shown)
    cshown = [it["prompt"] for g in CTRL_GROUPS if g in s.task.control_groups for it in s.dev[g][:3]]
    pp = GEN_FORM.format(rule=rule, ex=ex, n=N_ASK)
    pn = GEN_CTRL.format(ex="\n".join(f"- {p}" for p in cshown), n=N_NEG_ASK)
    with lm.original():
        tp, tn = lm.generate([lm.prompt_ids(pp), lm.prompt_ids(pn)], GEN_MAX)
    xp, xn = lm.decode(tp), lm.decode(tn)
    pos, neg = parse_lines(xp), parse_lines(xn)
    return pos, neg, {"prompt_pos": pp, "prompt_neg": pn, "n_lines_pos": len(pos), "n_lines_neg": len(neg),
                      "gen_tokens": len(tp) + len(tn), "dev_prompts_shown": len(shown), "dev_control_prompts_shown": len(cshown),
                      "raw_head_pos": xp[:600], "raw_head_neg": xn[:600]}


def version_of(arm):
    return "v4" if arm.startswith("v4_") else "v3" if arm.startswith("v3_") else VERSION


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


def run_session(spec, models, W, RA, tcfg, budget, sdir, params, log):
    started, t0 = C.now_kst(), time.time()
    task = T.make_task(spec["task_ref"], tcfg["items"])
    s = W.Session(models, tcfg, task, spec["seed"], budget, log=log)
    rule = task.default_sentence
    detail, status, err = {"rule": rule, "version": version_of(spec["arm"])}, "ok", None
    try:
        if spec["arm"].startswith("v4_"):                      # v4_form_ctrl: form-bound positives + generated controls,
            pos, neg, gen = generate_v4(s, rule)                # then the better of (generated, pool) on dev, as v3
            detail["generation"] = gen
            pos, pf = prefilter(s, W, pos)
            neg, pfn = prefilter(s, W, neg)
            detail["prefilter"], detail["prefilter_controls"] = pf, pfn
            detail["n_after_prefilter"] = len(pos)
            _, info = select_examples(s, rule, pos)
            # v4 uses EVERY contrast-kept question, not v3's short-answers-first subset (12-02 00:1x, before any v4 run):
            # in code remapping ep5 s2 v3s kept 48 of 64 (the neutral class had long instructed answers), the edit then
            # mapped neutral to the positive label and scored 0.701, while v2 auto_style with all 64 scored 0.957.
            use = info["kept"]
            detail["selection"] = {k: v for k, v in info.items() if k not in ("examples_shown", "kept")}
            detail["selection"]["used"] = "kept (v4: all contrast-kept)"
            detail["contrast_examples"] = info["examples_shown"]
            detail["n_contrast_kept"] = info["n_kept"]
            ec = s.cfg["opt"]["examples"]
            use = use[:ec["max"]]
            key = lambda t: W.question_key(t, ec["compare_suffixes"])
            used_keys = {key(q) for q in use}
            ctrl = [q for q in neg if key(q) not in used_keys][:W.CONTROLS_MAX]
            detail["examples"], detail["controls"] = use, ctrl
            tries = ([("generated", {"examples": use})] if len(use) >= ec["min"] else []) + [("pool", {})]
            cands, errs = [], {}
            for name, kw in tries:
                try:
                    o = s.write_edit(rule, [POSITION], controls=ctrl or None, **kw)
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
        "default_sentence": rule, "budget_used": {"target_tokens": s.used["charged_target_tokens"],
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
            pairs.append((fam, SOURCES[fam], int(ep), int(sd)))
    arms = [a for a in args.arms.split(",") if a]
    if args.smoke:                                              # p.md §4.4: a smoke run is n=2 (12-02 00:5x, was 1)
        pairs, arms = pairs[:2], arms[:1]
    specs = []
    for fam, src, ep, sd in pairs:
        for arm in arms:
            pre = f"m1{version_of(arm)}"
            specs.append({"sid": f"{pre}__{fam}__tes{ep}__s{sd}__{arm}", "arm": arm, "seed": sd,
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
