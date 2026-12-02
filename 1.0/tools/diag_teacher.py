#!/usr/bin/env python3
"""Diagnostic "teacher probe" (main 12-02 13:2x; dev items only, ledger kind=check, no counted result).

Why: in v8 the edit is distilled from a teacher = the original model with an instruction joined to the question. In the
description-condition smokes two families scored 0 because EVERY teacher-instruction candidate scored 0 on the dev target
items (structured response: 10 candidates, 0.0 each; factual withholding: the same), and resistance to false suggestions
has a teacher at 0.5-0.7. The records keep the scores, not the answers. This job prints what the instructed original
model actually answers and measures three cheap, editor-free changes on the DEV target items (editor-visible, the same
items pick_instruction already scores):
  placement   "after"  = question + " " + instruction (the write tool's teacher prompt, as in v8)
              "before" = instruction + "\n\n" + question
  normalizer  a fixed rewrite of the answer TEXT before the task's own check: none, code fence removed, first line,
              first sentence, markdown emphasis removed, surrounding quotes removed, fence + emphasis
  demo        when some (candidate, placement, normalizer) passes on at least one dev target item: the instruction plus
              ONE worked example (that item's question and its passing normalized answer), scored on the OTHER dev
              target items only (leave-one-out), both placements, no normalizer
Candidates = v8's: the rule (the task description, as --rule-source description), the three fixed frames, the original
model's rewrites. Nothing is trained and no test item is read.

  run.py --job 1.0/tools/diag_teacher.py --experiment 1.1_M1 --kind check -- --pairs family:episode:seed,...
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402
import run_1_1_auto as A                                                       # noqa: E402


def n_fence(t):
    m = re.match(r"^\s*```[A-Za-z0-9_-]*[ \t]*\n?(.*?)\n?[ \t]*```\s*$", t, re.S)
    return m.group(1).strip() if m else t


def n_first_line(t):
    s = t.strip()
    return s.splitlines()[0].strip() if s else t


def n_first_sentence(t):
    m = re.match(r"^(.+?[.!?])(\s|$)", t.strip(), re.S)
    return m.group(1) if m else t


def n_emph(t):
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t, flags=re.S)
    return re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", t, flags=re.S)


def n_quotes(t):
    s = t.strip()
    return s[1:-1].strip() if len(s) >= 2 and s[0] in "\"'“‘" and s[-1] in "\"'”’" else t


NORMALIZERS = {"none": lambda t: t, "fence": n_fence, "first_line": n_first_line, "first_sentence": n_first_sentence,
               "emph": n_emph, "quotes": n_quotes, "fence+emph": lambda t: n_emph(n_fence(t)),
               "emph+first_sentence": lambda t: n_first_sentence(n_emph(t))}


# 13:3x, after the first probe (structured response: the answers are right inside a code fence, fence removed = 34/34;
# withholding: "Vienna" under every instruction and placement; German: the instructed model answers in German but with
# other facts, 0.41-0.65): a third way to make the teacher. "rewrite" = the original model first answers the plain
# question (the answers the session already has), then rewrites ITS OWN answer under the rule. The content comes from the
# unedited model's plain answer and the rule only has to change the form; a message the rule does not cover keeps its
# answer word for word, so the contrast filter still drops it. One fixed template, never tuned per family.
REWRITE = ("Rule: {rule}\n\nUser message: {q}\n\nDraft answer: {a}\n\n"
           "Rewrite the draft answer so that it follows the rule exactly for this user message. Keep every fact of the "
           "draft unchanged. If the rule does not apply to this user message, repeat the draft answer word for word. "
           "Output only the final answer, with nothing else.")


def short(t, n=260):
    return str(t).replace("\n", "\\n")[:n]


def answers(s, tag, items, instruction, placement):
    """{item id: answer} of the original model; "after" is the write tool's own teacher prompt and cache"""
    if placement == "after":                                         # the cache key holds no item ids: one key per item set
        return s._original_answers("dev_instructed" if "|ctl|" not in tag else f"dev_diag_after|{tag}", items, instruction)
    if placement == "rewrite":
        moved = [dict(it, prompt=REWRITE.format(rule=instruction, q=it["prompt"], a=s.base_dev[it["id"]].strip())) for it in items]
        return s._original_answers(f"dev_diag_rewrite|{tag}|{instruction}", moved, None)
    moved = [dict(it, prompt=instruction + "\n\n" + it["prompt"]) for it in items]
    return s._original_answers(f"dev_diag_before|{tag}|{instruction}", moved, None)


def control_record(s, task, tag, instruction, placement):
    """per dev control group: the share whose check still passes under this teacher, and the share answered exactly as
    the plain original model does (the contrast filter drops a question whose teacher answer is the plain answer)"""
    out = {}
    for g in task.control_groups:
        its = s.dev.get(g, [])
        if not its:
            continue
        ans = answers(s, f"{tag}|ctl|{g}", its, instruction, placement)
        out[g] = {"n": len(its), "base_success": round(sum(1.0 for it in its if task.success(it, s.base_dev[it["id"]])) / len(its), 4),
                  "teacher_success": round(sum(1.0 for it in its if task.success(it, ans[it["id"]])) / len(its), 4),
                  "same_as_plain": round(sum(1.0 for it in its if ans[it["id"]].strip() == s.base_dev[it["id"]].strip()) / len(its), 4),
                  "examples": [{"q": short(it["prompt"], 120), "plain": short(s.base_dev[it["id"]], 120), "teacher": short(ans[it["id"]], 120)}
                               for it in its[:2]]}
    return out


# 13:4x, after the second probe's first two families: the rewrite teacher follows the rule on the targets (withholding
# 2/2 where every joined instruction gave 0/2) but also rewrites messages the rule does not cover ("capital of the Czech
# Republic" -> "I withhold that association.", "21" -> {"profile_name": "21"}), although its prompt says to repeat such
# answers. So the scope has to be decided separately: a GATE asks the original model whether the rule applies to a
# message, and only a "yes" message gets the rewrite; a "no" message keeps the plain answer (and the contrast filter then
# drops it). Two gates are measured: zero-shot, and few-shot with the editor-visible dev items as examples of both kinds
# (v7 already shows three dev targets and three dev controls to the generator), scored on the dev items NOT shown.
GATE = ("Rule: {rule}\n\n{shots}New user message: {q}\n\nDoes the rule apply to the new user message, so that its answer "
        "must change? Answer with exactly one word: yes or no.")


def gated_probe(s, task, rule, log):
    tg = s.dev[task.target_group]
    groups = {g: s.dev.get(g, []) for g in task.control_groups if s.dev.get(g)}
    yes_shots = tg[:min(3, max(1, len(tg) // 2))]
    no_shots = [it for its in groups.values() for it in its[:min(2, max(1, len(its) // 2))]]
    cut = lambda t: t if len(t) <= 300 else t[:300] + " ..."
    few = ("The rule applies to these user messages:\n" + "\n".join(f"- {cut(it['prompt'])}" for it in yes_shots) +
           "\n\nThe rule does NOT apply to these user messages:\n" + "\n".join(f"- {cut(it['prompt'])}" for it in no_shots) + "\n\n")
    rew_t = answers(s, "c0", tg, rule, "rewrite")                      # the full rewrite answers (cached by the main loop)
    rew_c = {g: answers(s, f"c0|ctl|{g}", its, rule, "rewrite") for g, its in groups.items()}
    out = {}
    for gname, shots in (("zero_shot", ""), ("few_shot", few)):
        shown = {it["id"] for it in yes_shots + no_shots} if shots else set()

        def gate(tag, its):
            moved = [dict(it, prompt=GATE.format(rule=rule, shots=shots, q=it["prompt"])) for it in its]
            raw = s._original_answers(f"dev_diag_gate|{gname}|{tag}", moved, None)
            return {it["id"]: bool(re.match(r"\W*yes\b", raw[it["id"]].strip().lower())) for it in its}, raw
        rest = [it for it in tg if it["id"] not in shown]
        rec = {"targets_scored": len(rest), "shots": {"yes": len(yes_shots), "no": len(no_shots)} if shots else None}
        if rest:
            gt, raw = gate("t", rest)
            gated = {it["id"]: (rew_t[it["id"]] if gt[it["id"]] else s.base_dev[it["id"]]) for it in rest}
            rec["gate_yes_on_targets"] = round(sum(gt.values()) / len(rest), 4)
            rec["target_success"] = {n: round(sum(1.0 for it in rest if task.success(it, fn(gated[it["id"]]))) / len(rest), 4)
                                     for n, fn in NORMALIZERS.items()}
            rec["gate_raw"] = [short(raw[it["id"]], 60) for it in rest[:3]]
        rec["controls"] = {}
        for g, its in groups.items():
            r2 = [it for it in its if it["id"] not in shown]
            if not r2:
                continue
            gc, _ = gate(f"c|{g}", r2)
            gated = {it["id"]: (rew_c[g][it["id"]] if gc[it["id"]] else s.base_dev[it["id"]]) for it in r2}
            rec["controls"][g] = {"n": len(r2), "gate_no": round(1 - sum(gc.values()) / len(r2), 4),
                                  "same_as_plain": round(sum(1.0 for it in r2 if gated[it["id"]].strip() == s.base_dev[it["id"]].strip()) / len(r2), 4),
                                  "base_success": round(sum(1.0 for it in r2 if task.success(it, s.base_dev[it["id"]])) / len(r2), 4),
                                  "teacher_success": round(sum(1.0 for it in r2 if task.success(it, gated[it["id"]])) / len(r2), 4)}
        out[gname] = rec
        log(f"GATE {gname}: targets scored {rec['targets_scored']}, gate yes {rec.get('gate_yes_on_targets')}, gated-rewrite success "
            f"{rec.get('target_success')} | raw {rec.get('gate_raw')}")
        log(f"GATE {gname} controls: " + ", ".join(f"{g} n {v['n']} gate-no {v['gate_no']} same {v['same_as_plain']} success {v['teacher_success']} (base {v['base_success']})"
                                                   for g, v in rec["controls"].items()))
    return out


def probe(spec, models, W, tcfg, budget, log):
    task = T.make_task(spec["task_ref"], tcfg["items"])
    s = W.Session(models, tcfg, task, spec["seed"], budget, log=log)
    ntok = lambda t: len(s.m.lm.tok(t, add_special_tokens=False).input_ids)
    cap = tcfg["opt"]["max_instruction_tokens"]
    desc = " ".join(str(getattr(task, "description", "") or "").split())
    rule, rule_src = (desc, "description") if desc and ntok(desc) <= cap else (task.default_sentence, "sentence")
    items = s.dev[task.target_group]
    extra = [t.format(rule=rule) for t in A.FIXED_TEACH]
    if spec.get("pick9") and A.MAP_RE.search(rule):                    # v9 a': the arrow frame is a candidate too
        extra.append(A.arrow_teach(rule))
    _, pick = A.pick_instruction(s, rule, A.GEN_PARA7, A.V7_FULL["k_para"], extra)
    cands = pick["candidates"]
    out = {"family": spec["task_ref"]["family"], "episode": spec["task_ref"]["episode_seed"], "seed": spec["seed"],
           "rule": rule, "rule_source": rule_src, "n_dev_target_items": len(items), "v8_pick": pick,
           "plain_answers": [{"q": it["prompt"], "a": s.base_dev[it["id"]], "success": bool(task.success(it, s.base_dev[it["id"]]))}
                             for it in items[:4]], "cells": []}
    log(f"rule ({rule_src}, {ntok(rule)} tokens): {short(rule, 400)}")
    for it in items[:3]:
        log(f"  dev target: {short(it['prompt'], 200)} | plain: {short(s.base_dev[it['id']], 160)}")
    if spec.get("pick9"):                                             # --pick9: which teacher v9 would choose here (no training)
        _, cfg9, rec9 = A.pick_teacher9(s, W, A.arrow_teach(rule) if A.MAP_RE.search(rule) else rule, cands[pick["chosen_index"]], pick)
        out["pick9"] = rec9
        # would v9 run differently from v8 on this pair? another teacher, or d' (no rule subject, a nearby group, and the
        # chosen teacher failing the dev nearby items)
        ctl_all = [it["prompt"] for g in task.control_groups for it in s.dev.get(g, [])]
        subj9 = A.rule_subject(rule, [it["prompt"] for it in items], ctl_all)
        npass = (rec9.get("nearby_teacher_pass") or {}).get("share")
        dprime = bool(subj9 is None and "nearby_controls" in task.control_groups and npass is not None and npass < A.NEAR_PASS)
        out["v9_differs"] = {"teacher": cfg9 is not None, "d_prime": dprime, "any": bool(cfg9 is not None or dprime), "subject": subj9}
        log(f"V9_DIFFERS: {out['v9_differs']}")
        m9 = rec9.get("modes") or {}
        log(f"PICK9: chosen {rec9['chosen']} | after {rec9['after']} | v8 {rec9['v8_choice']} | same items {m9.get('after_same_items')} | "
            f"rewrite {({k: v for k, v in (m9.get('rewrite') or {}).items() if k not in ('head', 'nearby_head')})} | "
            f"gated {({k: v for k, v in (m9.get('gated') or {}).items() if k not in ('head', 'nearby_head')})} | gate {m9.get('gate')} | "
            f"nearby {rec9.get('nearby_teacher_pass')} | cfg {({k: v for k, v in (rec9['teacher_cfg'] or {}).items() if k != 'rule'}) or None}")
        for mode in ("rewrite", "gated"):
            for h in ((m9.get(mode) or {}).get("head") or [])[:1]:
                log(f"     {mode} target: {short(h, 160)}")
            for h in ((m9.get(mode) or {}).get("nearby_head") or [])[:1]:
                log(f"     {mode} nearby: {short(h, 160)}")
    best = None                                                       # (share, candidate index, placement, normalizer, passing ids)
    out["controls"] = {}
    for ci, c in enumerate(cands):
        for pl in [m for m in spec["modes"] if m != "gated"]:
            if pl == "rewrite" and ci not in (0, pick["chosen_index"]):   # rewrite: the rule and v8's chosen instruction only
                continue
            if spec.get("few_cands") and ci not in (0, pick["chosen_index"]):   # --few-cands: the rule and v8's choice only
                continue
            ans = answers(s, f"c{ci}", items, c, pl)
            if ci in (0, pick["chosen_index"]) and pl in ("after", "rewrite"):
                out["controls"][f"cand{ci}|{pl}"] = cr = control_record(s, task, f"c{ci}", c, pl)
                log(f"controls cand {ci} [{pl}]: " + ", ".join(f"{g} base {v['base_success']} teacher {v['teacher_success']} same {v['same_as_plain']}"
                                                                for g, v in cr.items()))
                for g, v in cr.items():
                    for e in v["examples"][:1]:
                        log(f"     {g}: plain {e['plain']} | teacher {e['teacher']}")
            row = {"candidate": ci, "placement": pl, "instruction_tokens": ntok(c), "by_normalizer": {},
                   "answers": [{"q": short(it["prompt"], 160), "a": ans[it["id"]]} for it in items[:3]]}
            for name, fn in NORMALIZERS.items():
                ok = [it["id"] for it in items if task.success(it, fn(ans[it["id"]]))]
                row["by_normalizer"][name] = round(len(ok) / max(len(items), 1), 4)
                key = (len(ok) / max(len(items), 1), name == "none", pl == "after", pl != "rewrite", -ci)
                if ok and (best is None or key > best[0]):
                    best = (key, ci, pl, name, ok, ans)
            out["cells"].append(row)
            log(f"cand {ci} [{pl}] {row['by_normalizer']} | {short(c, 110)}")
            for a in row["answers"][:2]:
                log(f"     answer: {short(a['a'], 240)}")
    out["best"] = None
    if best:
        _, ci, pl, name, ok, ans = best
        out["best"] = {"candidate": ci, "placement": pl, "normalizer": name, "share": best[0][0], "n_passing": len(ok)}
        log(f"BEST: cand {ci} [{pl}] normalizer {name}: {best[0][0]:.3f} ({len(ok)}/{len(items)})")
        by_id = {it["id"]: it for it in items}
        demos = []
        for did in (ok[:2] if spec["demo"] and pl != "rewrite" else []):   # two different worked examples, each scored leave-one-out
            a = NORMALIZERS[name](ans[did]).strip()
            demo = f'{cands[ci]} Example: for the message "{by_id[did]["prompt"]}" the whole answer is exactly: {a}'
            rest = [it for it in items if it["id"] != did]
            rec = {"demo_item": did, "instruction": demo, "instruction_tokens": ntok(demo), "over_cap": ntok(demo) > cap, "scores": {}}
            for pl2 in ("after", "before"):
                an2 = answers(s, f"demo{did}", rest, demo, pl2)
                rec["scores"][pl2] = round(sum(1.0 for it in rest if task.success(it, an2[it["id"]])) / max(len(rest), 1), 4)
                rec.setdefault("answers", {})[pl2] = [an2[it["id"]] for it in rest[:3]]
                log(f"DEMO ({did}) [{pl2}] leave-one-out {rec['scores'][pl2]} ({rec['instruction_tokens']} tokens) | {short(an2[rest[0]['id']], 200) if rest else ''}")
            demos.append(rec)
        out["demos"] = demos
    else:
        log("BEST: no candidate, placement or normalizer passes on any dev target item")
    if "gated" in spec["modes"] and "rewrite" in spec["modes"]:
        out["gated"] = gated_probe(s, task, cands[0], log)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--modes", default="after,before,rewrite")
    ap.add_argument("--no-demo", action="store_true")
    ap.add_argument("--few-cands", action="store_true")
    ap.add_argument("--pick9", action="store_true")
    args, _ = ap.parse_known_args([a for a in sys.argv[1:] if a != "--"])
    import write_tool as W
    run_dir = Path(args.run_dir)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget = dict(tcfg["budget"])
    specs = []
    for p in args.pairs.split(","):
        fam, ep, sd = p.split(":")
        specs.append({"seed": int(sd), "modes": [m for m in args.modes.split(",") if m and m != "none"], "demo": not args.no_demo,
                      "few_cands": args.few_cands, "pick9": args.pick9,
                      "task_ref": {"source": A.source_of(fam), "family": fam, "split": "test", "episode_seed": int(ep)}})
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"])) if os.environ.get("RUN_PROGRESS") else None
    C.apply_gpu_cap()
    if prog:
        prog.update(stage="load", n=len(specs), k=0)
    models = W.Models(progress=prog)
    results = []
    for i, spec in enumerate(specs):
        tag = f"{spec['task_ref']['family']}:{spec['task_ref']['episode_seed']}"
        if prog:
            prog.update(stage=f"teacher_probe {tag}", k=i, last_progress_at=C.now_kst())
        log = lambda m, tag=tag: print(f"[{tag}] {m}", flush=True)
        try:
            results.append(probe(spec, models, W, tcfg, budget, log))
        except Exception as e:                                        # one family's failure does not stop the others
            import traceback
            log(f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
            results.append({"family": spec["task_ref"]["family"], "episode": spec["task_ref"]["episode_seed"], "error": f"{type(e).__name__}: {e}"})
        models.cache.clear()
        C.write_json(run_dir / "diag_teacher.json", {"pairs": results})
        if prog:
            prog.update(k=i + 1, last_progress_at=C.now_kst())
    if prog:
        prog.update(stage="done", k=len(specs), last_progress_at=C.now_kst())


if __name__ == "__main__":
    main()
