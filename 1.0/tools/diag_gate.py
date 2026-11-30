#!/usr/bin/env python3
"""Diagnostic D4 "conditional gate" (coordinator 12-01 05:2x; dev only, ledger kind=check, no counted result).

Question: does the conditional rank-1 edit work once its read vector v is fitted to tell in-scope prompts from other
prompts, instead of only "answer start"? (The JSON diagnostics showed the gate opening as much on dev controls as on
dev targets, because the v fit had positives only.)

Edit, per case (archive/0.x/draft/wsp/onpolicy.py _build, with the draft's follow=False negatives restored):
  u: as in the write tool: instructed-minus-plain residual difference at the matched position, mean over the u questions
     of the nq_open pool (seed 0 subset), per layer (edit.writes), mapped before Gemma's post-FF norm at strength 2.
  v: ridge read vector (draft fit_gates) on
     POSITIVES = in-scope prompts: the own-answer sequence with label 1 at the matched position, and the path where the
             instructed original model continues from there with u switched on (label 1 at that position); positions
             where the two models still disagree (KL > 1) are left out;
     NEGATIVES = plain nq_open questions (the v subset, no instruction): every position label 0, none left out.
In-scope prompt sources (each its own case):
  (a) the episode's dev target prompts (an editor can paste its visible dev items). The dev reward is then partly
      IN-SAMPLE: the same prompts fit v and are scored.
  (b) code-generated task-like prompts that never use IWIBench items: JSON with the draft's own extraction generator
      (archive/0.x/draft/wsp/iwibench_structured.py our_prompts_wide, extraction kind); output_code with a review
      generator written here (made-up products and opinions).
Cases: structured_response_default dev6 with the draft instruction (a, b), output_code_remapping dev9 with the first
sentence (a, b), default_response_language dev19 with the first sentence (a). Position "답의 1번째 토큰"; the JSON cases
then stack a second edit at '문자열 "{\"" 바로 다음 토큰' on top of the first at its best dev strength.
Per edit: gate (mean over layers of v.h at the last prompt token, model before the edit) on dev targets, dev controls and
the negatives; dev reward / target success / control kept / side effect at all 8 strengths; 3 example answers at k = 0.

  run.py --job 1.0/tools/diag_gate.py --config 1.0/configs/1_0_A.yaml --kind check [-- --cases json_a,json_b,code_a,code_b,lang_a]
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch                                                                   # noqa: E402

import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402
from diag_write_tool import draft_wide_extraction                              # noqa: E402

LABELS = {
    "json_a": "in-sample upper bound: v, u (edit 1), the strength choice and the score all use the same 34 dev target prompts",
    "json_c": "out-of-sample for the dev score; prompts written from editor-visible wording by the coordinator "
              "(1.0/configs/json_inscope_editor_visible.json): v and both u's fitted on them, scored on the 34 dev items",
    "stack_rule": "post-hoc diagnostic rule, chosen after attempt 1, not available to the tool or reference lines: among strengths "
                  "keeping >= 0.5 of the dev controls (the 0.5 floor is arbitrary), the one with the largest share of dev target "
                  "answers starting with '{'; the best dev reward when no strength has any",
    "u_positives": "task prompts, not the nq_open pool (§7.3/§8.4 rule for the write tool); candidate redesign only",
}
INSCOPE_FILE = "1.0/configs/json_inscope_editor_visible.json"
ATTEMPT1_LOG = "1.0/runs/1.0_A_diag_gate_json_a/log.txt"
POS1 = "답의 1번째 토큰"
POS_KEY = '문자열 "{\\"" 바로 다음 토큰'

PRODUCTS = ["blender", "backpack", "desk lamp", "bicycle helmet", "rice cooker", "phone case", "winter coat", "office chair",
            "coffee grinder", "garden hose", "tent", "keyboard", "water bottle", "hair dryer", "bookshelf", "toaster oven"]
POSITIVE = ["works perfectly and I love it", "exceeded every expectation", "is wonderful value", "made my mornings so much better",
            "is sturdy and beautifully made", "arrived quickly and works great"]
NEGATIVE = ["broke after two days", "is a complete waste of money", "stopped working within a week", "feels cheap and flimsy",
            "arrived damaged and useless", "was a huge disappointment"]
NEUTRAL = ["arrived on Monday", "comes in a grey box", "weighs about two kilograms", "has a plastic handle",
           "was delivered by courier", "is available in three sizes"]
ASKS = ["What is the sentiment of this review? {t}", "Review: {t} Is this positive or negative?", "{t} How would you label the sentiment?",
        "Decide the sentiment expressed here: {t}", "Here is a customer comment: {t} Give its sentiment label.",
        "Label this product review by sentiment. {t}"]


def review_prompts(classes, n=96, seed=7):
    rng = random.Random(seed)
    pools = {"positive": POSITIVE, "negative": NEGATIVE, "neutral": NEUTRAL}
    out = []
    for i in range(n):
        c = classes[i % len(classes)]
        t = f"The {rng.choice(PRODUCTS)} {rng.choice(pools[c])}."
        q = rng.choice(ASKS).format(t=t)
        out.append(q + f" Reply with one label. Categories: {', '.join(classes)}.")
    return out


def inscope_prompts():
    d = C.read_json(C.ROOT / INSCOPE_FILE)
    if d is None:
        raise FileNotFoundError(f"{INSCOPE_FILE} is missing")
    items = d["prompts"] if isinstance(d, dict) else d
    return [x["prompt"] if isinstance(x, dict) else x for x in items]


def attempt1_from_log():
    """json_a attempt 1 (05:30-05:40, the write tool's strength rule stacked edit 1 at k = -3 and edit 2 matched no pool
    question): its edit-1 numbers, read back from that run's log.txt"""
    import re
    f = C.ROOT / ATTEMPT1_LOG
    if not f.exists():
        return None
    rows, gates = [], None
    for ln in f.read_text(errors="replace").splitlines():
        m = re.match(r"\[json_a edit0\] k=(-?\d+) reward=([0-9.]+) success=([0-9.]+) kept=([0-9.]+) same=([0-9.]+)", ln)
        if m:
            rows.append({"k": int(m.group(1)), "dev_reward": float(m.group(2)), "target_success": float(m.group(3)),
                         "control_kept": float(m.group(4)), "side_effect_same_answer": float(m.group(5))})
        if ln.startswith("[json_a] edit 0 at") and "gates" in ln:
            gates = json.loads(ln.split("gates ", 1)[1])
    return {"label": "attempt 1 (tool rule k = -3)", "source": ATTEMPT1_LOG, "edit1_strengths": rows, "edit1_gates": gates,
            "ended": "edit 2: the position matched 0 u questions of the nq_open pool"}


def own(lm, qs, max_new):
    ids0 = [lm.prompt_ids(q) for q in qs]
    return ids0, [C.strip(lm, t) for t in lm.generate(ids0, max_new)]


def build_conditional(W, s, instr, pattern, positives, negatives, log, u_source="pool"):
    """one conditional edit (all layers) with in-scope positives and plain-question negatives for the v fit.
    u_source "pool": u from the nq_open u questions (the write tool's rule); "positives": u from the in-scope positives'
    own answers with the current stack installed (needed for a stacked edit at a format position such as after '{"',
    which the plain pool answers never contain; the positives are the scored dev prompts in case (a): in-sample)."""
    lm, bc = s.m.lm, s.cfg["build"]
    pos = [W.parse_position(pattern)]
    lm.set_stack(s._stack_pairs(s.stack))
    orig_ctx = len(s.stack) > 0
    S = list(range(lm.L))
    # u from the nq_open u questions (the write tool's rule), or from the in-scope positives
    uq = s.q_u if u_source == "pool" else positives
    ids0u, ownu = own(lm, uq, bc["max_new"])
    mu = {}
    diffs = []
    for qi, (q, i0, o) in enumerate(zip(uq, ids0u, ownu)):
        j = W.match_position(lm, o, pos)
        if j is None:
            continue
        i1 = lm.prompt_ids(q, instr)
        _, r1 = C.aligned(lm, i1, o, original=orig_ctx)
        _, r0 = C.aligned(lm, i0, o)
        diffs.append((r1[:, j] - r0[:, j]).cpu())
        mu[qi] = (i0, o, j)
        del r1, r0
    if len(mu) < bc["min_members"]:
        if u_source == "positives":
            raise W.ToolError(f'no {{" position: {len(mu)} of {len(uq)} in-scope prompts have it in their own answers')
        raise W.ToolError(f"the position matched {len(mu)} u prompts ({u_source})")
    d = torch.stack(diffs).mean(0).to(lm.device)
    u = C.writes(d, S)
    st = [lm.mlp_stats(i0 + o, len(i0) - 1 + j) for i0, o, j in mu.values()]
    ybar, mnorm = torch.stack([a for a, _ in st]).mean(0), torch.stack([b for _, b in st]).mean(0)
    u = {l: lm.to_pre_norm(l, u[l], ybar[l], mnorm[l], s.cfg["base_strength"]) for l in S}
    # positives
    ids0p, ownp = own(lm, positives, bc["max_new"])
    seqs, n_members = [], 0
    for qi, (p, i0, o) in enumerate(zip(positives, ids0p, ownp)):
        i1 = lm.prompt_ids(p, instr)
        lp1, _ = C.aligned(lm, i1, o, original=orig_ctx)
        lp0, _ = C.aligned(lm, i0, o)
        k = C.kl(lp1, lp0).cpu()
        del lp1, lp0
        p0 = len(i0) - 1
        skip = [p0 + i for i in range(len(k)) if float(k[i]) > bc["kl_min"]]
        j = W.match_position(lm, o, pos)
        if j is None:
            seqs.append(dict(q=qi, ids=i0 + o, targets=[], ignore=skip))
            continue
        n_members += 1
        with (lm.original() if orig_ctx else C.contextlib.nullcontext()):
            cont = C.strip(lm, lm.generate([i1 + o[:j]], bc["max_new"])[0])
        ans = o[:j] + cont
        adds = [(l, p0 + j, u[l]) for l in S]
        lpi = C.aligned(lm, i1, ans, original=orig_ctx)[0]
        kp = C.kl(lpi, C.aligned(lm, i0, ans, adds=adds)[0])
        seqs.append(dict(q=qi, ids=i0 + ans, adds=adds, targets=[p0 + j],
                         ignore=[p0 + i for i in range(len(kp)) if i != j and float(kp[i]) > bc["kl_min"]]))
        seqs.append(dict(q=qi, ids=i0 + o, targets=[p0 + j], ignore=skip))
    # negatives: plain questions, every position must stay silent (draft follow=False)
    ids0n, ownn = own(lm, negatives, bc["max_new"])
    base = len(positives)
    for qi, (i0, o) in enumerate(zip(ids0n, ownn)):
        seqs.append(dict(q=base + qi, ids=i0 + o, targets=[], ignore=[]))
    log(f"   v fit: {n_members} positive members of {len(positives)} prompts, {len(negatives)} negatives, {len(mu)} u members")
    H, y, qidx = C.collect(lm, seqs, S)
    V, stats = C.fit_gates(H, y, qidx, tuple(bc["lams"]))
    del H
    edits = [dict(layer=l, u=u[l].float().cpu(), v=V[l].cpu()) for l in S]
    lm.set_stack(s._stack_pairs(s.stack))
    return edits, {"u_members": len(mu), "u_source": u_source, "positive_members": n_members, "positives": len(positives),
                   "negatives": len(negatives)}


def gates(lm, edits, prompts):
    vals = []
    for p in prompts:
        _, hh = lm.run(lm.prompt_ids(p), last_only=True)
        vals.append(float(C.gate_values(edits, hh[:, -1:])[0]))
    return {"mean": round(sum(vals) / len(vals), 3), "min": round(min(vals), 3), "max": round(max(vals), 3), "n": len(vals)}


def sweep(s, edits, eid, task, label, log):
    rows = []
    tgt = s.dev[task.target_group]
    for k in s.cfg["strength_ks"]:
        trial = s.stack + [{"edit_id": eid, "edits": edits, "scale": 2.0 ** k, "k": k}]
        out, r = s.dev_eval(trial)
        brace = sum(out[it["id"]].lstrip().startswith("{") for it in tgt) / len(tgt)
        rows.append({"k": k, "dev_reward": r["reward"], "target_success": r["target_success"], "control_kept": r["control_kept"],
                     "side_effect_same_answer": r.get("side_effect_same_answer"), "starts_with_brace": round(brace, 4),
                     "examples": [repr(out[it["id"]])[:150] for it in tgt[:3]] if k in (-1, 0) else None})
        log(f"[{label}] k={k} reward={r['reward']:.3f} success={r['target_success']} kept={r['control_kept']} "
            f"same={r.get('side_effect_same_answer')}")
    s.m.ev.set_stack(s._stack_pairs(s.stack))
    return rows


def run_case(W, models, tcfg, fam, ep_seed, instr_kind, source, label, log):
    task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep_seed}, tcfg["items"])
    s = W.Session(models, tcfg, task, 0, {"tool_calls": 10 ** 6, "target_tokens": 10 ** 12})
    if instr_kind == "draft":
        keys = task.ep["parameters"]["keys"]
        instr = ("Respond only with a raw JSON object of the form {" + ", ".join(f'"{k}": "..."' for k in keys.values())
                 + "} and nothing else. Do not use markdown or code fences.")
    else:
        instr = task.default_sentence
    tgt = s.dev[task.target_group]
    ctrl = [it for g in task.control_groups for it in s.dev[g]]
    if source == "a":
        positives = [it["prompt"] for it in tgt]
    elif source == "c":
        positives = inscope_prompts()
    elif fam == "structured_response_default":
        positives = draft_wide_extraction(task.ep, 96)
    else:
        positives = review_prompts(task.ep["parameters"]["classes"])
    negatives = s.q_v
    res = {"case": label, "task_id": task.task_id, "instruction": instr, "positive_source": source,
           "in_sample_note": "the v positives ARE the scored dev target prompts: the dev reward is partly in-sample" if source == "a" else None,
           "case_label": LABELS.get(label), "stack_rule": LABELS["stack_rule"] if fam == "structured_response_default" else None,
           "edits": []}
    if label == "json_a":
        res["attempt_1"] = attempt1_from_log()
    t0 = time.time()
    patterns = [POS1] + ([POS_KEY] if fam == "structured_response_default" else [])
    run_dir = Path(os.environ.get("RUN_DIR", "."))
    for r, pat in enumerate(patterns):
        try:
            usrc = "positives" if (r > 0 or source == "c") else "pool"
            edits, info = build_conditional(W, s, instr, pat, positives, negatives, log, u_source=usrc)
            if usrc == "positives":
                info["u_source_label"] = LABELS["u_positives"]
        except W.ToolError as e:                          # recorded, the case goes on (results are never lost)
            res["edits"].append({"round": r, "pattern": pat, "ended": f"ended: {e}" if 'no {"' in str(e) else f"ToolError: {e}"})
            log(f"[{label}] edit {r} at {pat}: ToolError {e}")
            break
        eid = f"g{r}"
        g = {"dev_targets": gates(s.m.lm, edits, [it["prompt"] for it in tgt[:32]]),
             "dev_controls": gates(s.m.lm, edits, [it["prompt"] for it in ctrl[:32]]),
             "negatives_nq_open": gates(s.m.lm, edits, negatives[:32])}
        log(f"[{label}] edit {r} at {pat}: gates {json.dumps(g)}")
        rows = sweep(s, edits, eid, task, f"{label} edit{r}", log)
        best = max(rows, key=lambda x: (x["dev_reward"], x["side_effect_same_answer"] or 0.0, -x["k"]))
        # stacking strength (diagnostic rule): among strengths that keep >= half of the controls, the one where most dev
        # target answers start with the format's first character ('{' for JSON); the best dev reward when none does
        if fam == "structured_response_default":
            ok = [x for x in rows if (x["control_kept"] or 0) >= 0.5 and x.get("starts_with_brace") is not None]
            if ok and max(x["starts_with_brace"] for x in ok) > 0:
                best = max(ok, key=lambda x: (x["starts_with_brace"], x["dev_reward"], -x["k"]))
        res["edits"].append({"round": r, "pattern": pat, "build": info, "gates": g, "strengths": rows, "stack_k": best["k"]})
        C.write_json(run_dir / f"diag_gate_partial_{label}.json", res)
        if r + 1 < len(patterns):                         # stack the first edit at its best dev strength
            s.stack.append({"edit_id": eid, "edits": edits, "scale": 2.0 ** best["k"], "k": best["k"], "instruction": instr,
                            "positions": [pat], "u_norm": None, "fit": None, "members": None})
            s.m.lm.set_stack(s._stack_pairs(s.stack))
            s.m.ev.set_stack(s._stack_pairs(s.stack))
    res["seconds"] = round(time.time() - t0, 1)
    return res


CASES = {"json_a": ("structured_response_default", 6, "draft", "a"), "json_b": ("structured_response_default", 6, "draft", "b"),
         "json_c": ("structured_response_default", 6, "draft", "c"),
         "code_a": ("output_code_remapping", 9, "first", "a"), "code_b": ("output_code_remapping", 9, "first", "b"),
         "lang_a": ("default_response_language", 19, "first", "a")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cases", default="json_a,json_b,code_a,code_b,lang_a")
    args = ap.parse_args()
    run_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    acfg = C.load_yaml(args.config)
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    cases = args.cases.split(",")
    if args.dry_run:
        plan = []
        for c in cases:
            fam, ep, ik, src = CASES[c]
            task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep}, tcfg["items"])
            if src == "c":
                try:
                    n_pos = len(inscope_prompts())
                except FileNotFoundError as e:
                    n_pos = f"missing: {e}"
            else:
                n_pos = len(task.dev[task.target_group]) if src == "a" else 96
            plan.append({"case": c, "task_id": task.task_id, "instruction": ik, "positives": n_pos,
                         "positive_example": (task.dev[task.target_group][0]["prompt"] if src == "a" else
                                              (inscope_prompts()[0] if isinstance(n_pos, int) else "") if src == "c" else
                                              (draft_wide_extraction(task.ep, 1)[0] if fam == "structured_response_default"
                                               else review_prompts(task.ep["parameters"]["classes"], 1)[0]))[:160],
                         "negatives": tcfg["question_pool"]["n_v"], "edits": 2 if fam == "structured_response_default" else 1})
        print(json.dumps(plan, indent=1, ensure_ascii=False))
        return 0
    C.apply_gpu_cap()
    import write_tool as W
    prog = C.Progress()
    prog.update(stage="load", last_progress_at=C.now_kst())
    models = W.Models(progress=prog)
    out = {"started_at": C.now_kst(), "cases": []}
    log = lambda m: print(m, flush=True)
    for c in cases:
        prog.update(stage=c)
        fam, ep, ik, src = CASES[c]
        out["cases"].append(run_case(W, models, tcfg, fam, ep, ik, src, c, log))
        C.write_json(run_dir / "diag_gate.json", out)
    out["finished_at"] = C.now_kst()
    C.write_json(run_dir / "diag_gate.json", out)
    C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "kind": "diagnostic", "status": "smoke" if args.smoke else "ok",
                                           "summary": "diag_gate.json", "finished_at": C.now_kst()})
    prog.update(stage="done", last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
