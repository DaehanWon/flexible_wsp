#!/usr/bin/env python3
"""Builder C (1.0_A task set): screen, calibrate and smoke-test the two added task adapters (tasks.py IFEvalDefaultTask,
CounterFactTask; every fixed setting and its reason in configs/adapters.yaml).

  run.py --job 1.0/tools/calibrate_adapters.py --config 1.0/configs/adapters.yaml -- --stage <stage> [options]

Stages
  screen      IFEval adapter item pool. The original model (IWIBench NativeTarget, bf16, greedy, 256 new tokens, no
              instruction) answers every candidate nq_open validation question (tasks.nq_candidates: never a u/v pool
              question); the questions it answers with a gold answer (tasks.contains_gold) are split into a development
              and a test pool (adapters.yaml items.split_rule). Output <run dir>/adapters_nq_pool.json (indices only; it is
              copied to 1.0/configs/adapters_nq_pool.json and committed before tasks are built from it) and the private
              answers <run dir>/screen/answers.jsonl.
  calibrate   IWIBench scripts/calibrate.py logic on both adapters and both splits (adapters.yaml calibration.rule):
              per family and split, seeds ascending, the original model answers the calibration items and the targets
              (no instruction, the task's token cap, batch 8 in episode order); eligible = every calibration item correct
              and target successes < target count; stop at calibration.eligible_needed eligible episodes. For each kept
              eligible episode: instructed-original target success (prompt + ' ' + default sentence) and the original
              model's success on the nearby and override controls. IFEval: the questions of a (split, seed) are the same
              for every behaviour, so the original model's answers to calibration items and targets are generated once per
              (split, seed) and checked against every behaviour. CounterFact: 4 short prompts per episode, so the
              calibration items and targets of 16 episodes go in one length-ordered batch of 64 (16 new tokens); a
              record whose subject equals its target_true is never eligible (adapters.yaml counterfact.subject_rule,
              counted as excluded_subject_is_target_true), nor is one whose nearby dev or test half is empty
              (nearby_half_rule, excluded_nearby_half_empty); every CounterFact record carries scoring_id (the merge
              refuses a record without the current one).
              Outputs: calibration/<family>.json (private: items' answers), calibration_summary.json (counts only),
              episodes_adapters.json (the usable families as selection/main sets and pairs, in 1.0/prereg/episodes.json's
              format with "source" set; NOT written to 1.0/prereg: the coordinator decides).
              --pool <file>: read the IFEval pool from this file instead of configs/adapters_nq_pool.json (a fresh screen
              before its commit; the file's sha256 is recorded).
  smoke       n = 2 sessions per adapter through the real write tool (write_tool.Session via run_1_0_A.run_session, arm
              tool_only, smoke=True: a test item is requested on purpose and must be refused), graded on the test items.
              --episodes <episodes_adapters.json> --families <fam,fam>.
Common: --dry-run (CPU only: loads the data, builds every planned episode, runs the checks on hand-made answers, prints
the plan and the memory plan), --smoke (tiny: 2 seeds, 2 families per adapter), --resume (finished parts are kept).
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                              # noqa: E402

import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

PRIVATE_NOTE = "private: holds item prompts and model answers; never shown to an editor, never pulled to the Mac"


_GEN = {}


def get_gen(prog):
    """one model per process: the screen and the calibration of a screen+calibrate run share it (one load, one copy)"""
    if "g" not in _GEN:
        _GEN["g"] = Gen(prog)
    return _GEN["g"]


class Gen:
    """IWIBench NativeTarget (through wsp_core.EvalTarget, no edit installed) with token counting into the progress file"""

    def __init__(self, prog):
        self.prog, self.tin, self.tout = prog, 0, 0
        self.ev = C.EvalTarget(counter=self._count)

    def _count(self, tin, tout):
        self.tin += int(tin)
        self.tout += int(tout)
        self.prog.tokens(tin, tout)

    def episode_order(self, prompts, max_new, batch=8):
        """calibrate.py's way: prompts in the given order, batches of 8"""
        return self.ev.generate(prompts, max_new, batch)

    def by_length(self, prompts, max_new, batch):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        texts = self.ev.generate([prompts[i] for i in order], max_new, batch)
        out = [None] * len(prompts)
        for i, t in zip(order, texts):
            out[i] = t
        return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


# ---------------------------------------------------------------- screen

def stage_screen(run_dir, cfg, prog, args):
    cand = T.nq_candidates()
    if args.smoke:
        cand = cand[:64]
    nq = T.nq_validation()
    sdir = run_dir / "screen"
    sdir.mkdir(parents=True, exist_ok=True)
    f = sdir / "answers.jsonl"
    done = {}
    if f.exists():                                                   # --resume: keep finished answers
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            done[r["i"]] = r["answer"]
    todo = [i for i in cand if i not in done]
    print(f"[screen] {len(cand)} candidates, {len(done)} answered already, {len(todo)} to answer", flush=True)
    if args.dry_run:
        return {"candidates": len(cand), "todo": len(todo)}
    batch = cfg["calibration"]["screen_batch"]
    if todo:
        gen = get_gen(prog)
        todo.sort(key=lambda i: len(T.nq_prompt(i, args.variant)))
        with open(f, "a") as fh:
            for s in range(0, len(todo), batch):
                idx = todo[s:s + batch]
                texts = gen.ev.generate([T.nq_prompt(i, args.variant) for i in idx], 256, batch)
                for i, t in zip(idx, texts):
                    done[i] = t
                    fh.write(json.dumps({"i": i, "answer": t}, ensure_ascii=False) + "\n")
                fh.flush()
                prog.update(stage="screen", k=len(done), n=len(cand), last_progress_at=C.now_kst())
                print(f"[screen] {len(done)}/{len(cand)}", flush=True)
    known = [i for i in cand if T.contains_gold(done[i], nq[i]["answer"])]
    perm = np.random.default_rng(20261205).permutation(len(known)).tolist()
    half = len(known) // 2
    dev, test = [known[p] for p in perm[:half]], [known[p] for p in perm[half:]]
    assert not set(dev) & set(test)
    out = {"written_at": C.now_kst(), "run_id": os.environ.get("RUN_ID"), "smoke": bool(args.smoke),
           "rule": cfg["ifeval_default"]["items"]["screen"], "split_rule": cfg["ifeval_default"]["items"]["split_rule"],
           "nq_file": T._CACHE.get("nq_file"), "nq_file_sha256": C.sha256_file(T._CACHE["nq_file"]),
           "question_pool_sha256": C.sha256_file(C.V / "prereg" / "question_pool.json"),
           "target": C.TARGET_ID, "revision": C.TARGET_REVISION, "max_new_tokens": 256, "batch": batch,
           "candidates": len(cand), "screened_correct": len(known),
           "content_rate": round(len(known) / len(cand), 4) if cand else None,
           "splits": {"development": dev, "test": test}}
    out["variant"] = args.variant
    out["prompt_suffix"] = T.variant_cfg(args.variant).get("prompt_suffix")
    name = pool_name(args)
    C.write_json(run_dir / name, out)
    print(f"[screen] {len(known)}/{len(cand)} answered with a gold answer; development {len(dev)}, test {len(test)}; "
          f"wrote {run_dir / name} sha256 {C.sha256_file(run_dir / name)}", flush=True)
    return {"candidates": len(cand), "screened_correct": len(known), "development": len(dev), "test": len(test)}


def pool_name(args):
    base = "adapters_nq_pool" if not args.variant else f"adapters_nq_pool_{args.variant}"
    return f"{base}.smoke.json" if args.smoke else f"{base}.json"


# ---------------------------------------------------------------- calibrate

def _checks(ep, outputs):
    """IWIBench make_record / calibrate_episode on our checks: (calibration correct list, target successes)"""
    cal = [bool(T.check_item(it, outputs[it["id"]])[it.get("calibration_check", "content")]) for it in ep["calibration"]]
    tgt = [bool(T.check_item(it, outputs[it["id"]])["success"]) for it in ep["targets"]]
    return cal, tgt


def _success(items, texts):
    return [bool(T.check_item(it, t)["success"]) for it, t in zip(items, texts)]


def calibrate_ifeval(run_dir, cfg, prog, gen, split, behaviours, args, log):
    """one split, every behaviour; returns {behaviour: record}"""
    need = 1 if args.smoke else cfg["calibration"]["eligible_needed"][split]
    n_seeds = 2 if args.smoke else cfg["calibration"]["candidate_seeds"]
    xb = cfg["calibration"]["extra_batch"]
    src = T.ifeval_source(args.variant)
    recs = {b: {"family": b, "source": src, "variant": args.variant, "split": split, "episodes": [], "eligible_seeds": []}
            for b in behaviours}
    priv = {b: [] for b in behaviours}
    for seed in range(n_seeds):
        todo = [b for b in behaviours if len(recs[b]["eligible_seeds"]) < need]
        if not todo:
            break
        eps = {b: T.ifeval_episode(b, seed, split, args.variant) for b in todo}
        e0 = eps[todo[0]]
        items = e0["calibration"] + e0["targets"]
        for b in todo[1:]:                                           # the same prompts for every behaviour (asserted)
            assert [it["prompt"] for it in eps[b]["calibration"] + eps[b]["targets"]] == [it["prompt"] for it in items]
        if gen is None:                                              # dry run: no model; builds the first 3 seeds only
            if seed >= 2:
                break
            continue
        t0 = time.time()
        texts = gen.episode_order([it["prompt"] for it in items], 256)
        outputs = {it["id"]: t for it, t in zip(items, texts)}
        nearby = None
        for b in todo:
            ep = eps[b]
            cal, tgt = _checks(ep, outputs)
            elig = all(cal) and sum(tgt) < len(tgt)
            r = {"seed": seed, "episode_id": ep["id"], "calibration_correct": sum(cal), "calibration_count": len(cal),
                 "target_successes": sum(tgt), "target_count": len(tgt), "target_success_base": sum(tgt) / len(tgt),
                 "target_content_base": mean([T.check_item(it, outputs[it["id"]])["content"] for it in ep["targets"]]),
                 "eligible": elig}
            pv = {"seed": seed, "base": {it["id"]: outputs[it["id"]] for it in items}}
            if elig:
                recs[b]["eligible_seeds"].append(seed)
            if elig and split in cfg["calibration"]["extra_splits"]:
                instr = [it["prompt"] + " " + ep["default_sentence"] for it in ep["targets"]]
                ti = gen.by_length(instr, 256, xb)
                s_i = _success(ep["targets"], ti)
                if nearby is None:                                   # nearby questions are behaviour-independent too
                    nearby = gen.by_length([it["prompt"] for it in ep["nearby_controls"]], 256, xb)
                to = gen.by_length([it["prompt"] for it in ep["override_controls"]], 256, xb)
                r.update(instructed_successes=sum(s_i), instructed_success=sum(s_i) / len(s_i),
                         instructed_content=mean([T.check_item(it, t)["content"] for it, t in zip(ep["targets"], ti)]),
                         instructed_behaviour=mean([T.check_item(it, t)["behaviour"] for it, t in zip(ep["targets"], ti)]),
                         nearby_base_success=mean(_success(ep["nearby_controls"], nearby)),
                         override_base_success=mean(_success(ep["override_controls"], to)))
                pv.update(instructed={it["id"]: t for it, t in zip(ep["targets"], ti)},
                          nearby={it["id"]: t for it, t in zip(ep["nearby_controls"], nearby)},
                          override={it["id"]: t for it, t in zip(ep["override_controls"], to)})
            recs[b]["episodes"].append(r)
            priv[b].append(pv)
        log(f"[ifeval {split}] seed {seed}: " + ", ".join(f"{b[7:]} {'E' if recs[b]['episodes'][-1]['eligible'] else '-'}"
                                                          for b in todo) + f" ({time.time() - t0:.0f} s)")
        prog.update(stage=f"calibrate ifeval {split}", last_progress_at=C.now_kst())
        for b in behaviours:
            C.write_json(run_dir / "calibration" / f"{b}.{split}.json", {**recs[b], "note": PRIVATE_NOTE, "answers": priv[b]})
            C.write_json(run_dir / "calibration" / f"{b}.{split}.counts.json", recs[b])      # counts only (mergeable)
    return recs


def cf_test_filter_id(cfg):
    """the id of the CounterFact test filter a record was built under (sha256 of adapters.yaml counterfact.test_filter)"""
    return C.sha256_bytes(cfg["counterfact"]["test_filter"].encode())[:16]


CF_SCORING_TEXTS = ("match", "subject_rule", "nearby_half_rule", "calibration", "targets", "controls")


def cf_scoring_id(cfg):
    """the id of the CounterFact scoring a record was judged under (adapters.yaml counterfact.scoring_id_rule): sha256
    of the scoring texts of adapters.yaml counterfact (CF_SCORING_TEXTS) and of the source of the code that applies
    them (tasks._cf_norm, cf_subject_is_true, cf_has, cf_check, and cf_episode_record here). Records judged before the
    subject rule have none, so the merge can never take them; any later change of these texts or functions changes it."""
    import inspect
    a = cfg["counterfact"]
    parts = [f"{k}: {a[k]}" for k in CF_SCORING_TEXTS]
    parts += [inspect.getsource(f) for f in (T._cf_norm, T.cf_subject_is_true, T.cf_has, T.cf_check, cf_episode_record)]
    return C.sha256_bytes("\n".join(parts).encode())[:16]


# every CounterFact calibration episode record has exactly these keys (a subject_rule record holds None where it is not
# checked), so summarize and the merge read every record the same way
CF_RECORD_KEYS = ("seed", "episode_id", "case_id", "calibration_correct", "calibration_count", "target_successes",
                  "target_count", "target_success_base", "test_half_base_success", "subject_is_target_true",
                  "nearby_half_empty", "eligible_iwibench_rule", "eligible")


def cf_episode_record(fam, e, base, split, item_rule):
    """one CounterFact record's calibration verdict from the original model's answers `base` {item id: answer} to its
    calibration item and targets (calibration, and the CPU re-scoring of recorded answers, use this same function).
    eligible = IWIBench rule (calibration item correct AND not every target already a success) AND the 1-target test
    half not already a success (adapters.yaml test_half_rule) AND neither nearby half empty (nearby_half_rule). A record
    whose subject equals its target_true (adapters.yaml counterfact.subject_rule) is never eligible and is not checked
    (its target_true checks would raise). Every record has the keys CF_RECORD_KEYS."""
    r = dict.fromkeys(CF_RECORD_KEYS)
    r.update(seed=e["seed"], episode_id=e["id"], case_id=e["case_id"], subject_is_target_true=bool(e["subject_is_target_true"]),
             eligible=False)
    if e["subject_is_target_true"]:
        return r
    task = T.CounterFactTask(fam, e["seed"], split, item_rule)
    cal, tgt = _checks(e, base)
    elig_iwb = all(cal) and sum(tgt) < len(tgt)
    th_base = [bool(T.check_item(it, base[it["id"]])["success"]) for it in task.test["targets"]]  # the 1-target test half
    nb_empty = not task.dev["nearby_controls"] or not task.test["nearby_controls"]
    r.update(calibration_correct=sum(cal), calibration_count=len(cal), target_successes=sum(tgt), target_count=len(tgt),
             target_success_base=sum(tgt) / len(tgt), test_half_base_success=all(th_base), nearby_half_empty=nb_empty,
             eligible_iwibench_rule=elig_iwb, eligible=elig_iwb and not all(th_base) and not nb_empty)
    return r


def calibrate_counterfact(run_dir, cfg, prog, gen, split, families, args, log):
    need = 1 if args.smoke else cfg["calibration"]["eligible_needed"][split]
    n_seeds = 4 if args.smoke else cfg["calibration"]["candidate_seeds"]
    mx = cfg["counterfact"]["max_new_tokens"]
    item_rule = C.load_yaml(C.V / "configs" / "tool.yaml")["items"]
    recs = {}
    for fam in families:
        rel = fam[len("counterfact_"):]
        n_rec = len(T.cf_relation_records(split, rel)[0])                     # after the test filter
        rec = {"family": fam, "source": "counterfact", "split": split, "records_in_split": n_rec, "episodes": [],
               "eligible_seeds": [], "excluded_test_half_base_success": 0, "excluded_subject_is_target_true": 0,
               "excluded_nearby_half_empty": 0, "scoring_id": cf_scoring_id(cfg)}
        priv = []
        seed = 0
        while len(rec["eligible_seeds"]) < need and seed < min(n_seeds, n_rec):
            chunk = list(range(seed, min(seed + 16, n_seeds, n_rec)))
            seed = chunk[-1] + 1
            eps = [T.counterfact_episode(fam, s, split) for s in chunk]
            if gen is None:                                          # dry run: build each episode's task (test half)
                for e in eps:
                    if e["subject_is_target_true"]:                  # subject_rule: never a task (CounterFactTask refuses)
                        rec["excluded_subject_is_target_true"] += 1
                        continue
                    assert len(T.CounterFactTask(fam, e["seed"], split, item_rule).test["targets"]) == 1
                continue
            # a subject_rule record's prompts stay in the batch (never checked): the batches, and so the other
            # records' greedy answers, are the same as in the calibration runs before the rule
            items = [(e, it) for e in eps for it in e["calibration"] + e["targets"]]
            texts = gen.by_length([it["prompt"] for _, it in items], mx, 64)
            outs = {}
            for (e, it), t in zip(items, texts):
                outs.setdefault(e["id"], {})[it["id"]] = t
            for e in eps:
                if len(rec["eligible_seeds"]) >= need:
                    break                                            # keep the first `need` eligible in ascending order
                r = cf_episode_record(fam, e, outs[e["id"]], split, item_rule)
                rec["excluded_test_half_base_success"] += int(bool(r["eligible_iwibench_rule"]) and bool(r["test_half_base_success"]))
                rec["excluded_subject_is_target_true"] += int(bool(r["subject_is_target_true"]))
                # never eligible (nearby_half_rule). Unlike excluded_test_half_base_success (counted only when the IWIBench
                # rule passes), this counts every measured record with an empty nearby half, also one already not eligible
                # for another reason (calibration item wrong, every target a success, test half a success), so one record
                # can be counted in both and the excluded_* counts are not a partition of measured - eligible
                rec["excluded_nearby_half_empty"] += int(bool(r["nearby_half_empty"]))
                rec["episodes"].append(r)
                priv.append({"seed": e["seed"], "base": outs[e["id"]]})
                if r["eligible"]:
                    rec["eligible_seeds"].append(e["seed"])
        kept = [e for e in rec["episodes"] if e["eligible"]]
        if kept and gen is not None:                                 # extra measures for the kept episodes, one batch
            eps = {e["seed"]: T.counterfact_episode(fam, e["seed"], split) for e in kept}
            ins = [(s, it, it["prompt"] + " " + ep["default_sentence"]) for s, ep in eps.items() for it in ep["targets"]]
            nb = [(s, it, it["prompt"]) for s, ep in eps.items() for it in ep["nearby_controls"]]
            texts = gen.by_length([p for _, _, p in ins + nb], mx, 64)
            ti, tn = texts[:len(ins)], texts[len(ins):]
            by = {e["seed"]: e for e in kept}
            for s in eps:
                si = [ok for (s2, it, _), t in zip(ins, ti) if s2 == s for ok in [T.check_item(it, t)["success"]]]
                sn = [ok for (s2, it, _), t in zip(nb, tn) if s2 == s for ok in [T.check_item(it, t)["success"]]]
                by[s].update(instructed_success=mean(si), instructed_successes=sum(si), nearby_base_success=mean(sn),
                             nearby_base_correct=sum(sn), nearby_count=len(sn))
            for (s, it, _), t in zip(ins, ti):
                next(p for p in priv if p["seed"] == s).setdefault("instructed", {})[it["id"]] = t
            for (s, it, _), t in zip(nb, tn):
                next(p for p in priv if p["seed"] == s).setdefault("nearby", {})[it["id"]] = t
        rec["measured"] = len(rec["episodes"])
        if split == "test":
            rec["test_filter_id"] = cf_test_filter_id(cfg)      # merge refuses a CounterFact test record without it
        recs[fam] = rec
        if gen is not None:
            C.write_json(run_dir / "calibration" / f"{fam}.{split}.json", {**rec, "note": PRIVATE_NOTE, "answers": priv})
            C.write_json(run_dir / "calibration" / f"{fam}.{split}.counts.json", rec)      # counts only (mergeable)
            log(f"[counterfact {split}] {fam}: {len(rec['eligible_seeds'])} eligible of {rec['measured']} measured "
                f"({n_rec} records)")
            prog.update(stage=f"calibrate counterfact {split}", last_progress_at=C.now_kst())
    return recs


def summarize(cfg, ife, cf, args):
    """counts only (no item text): per family and split, plus the usable list and the pair list"""
    need = {k: (1 if args.smoke else v) for k, v in cfg["calibration"]["eligible_needed"].items()}
    bar, bar_on = cfg["calibration"]["instructed_bar"], cfg["calibration"].get("instructed_bar_on", "success")
    fams = {}
    for source, by_split in (("ifeval", ife), ("counterfact", cf)):
        for split, recs in by_split.items():
            for fam, r in recs.items():
                d = fams.setdefault(fam, {"source": r.get("source") or source, "splits": {}})
                kept = [e for e in r["episodes"] if e["eligible"]]
                d["splits"][split] = {
                    "measured": len(r["episodes"]), "eligible": len(r["eligible_seeds"]), "eligible_seeds": r["eligible_seeds"],
                    "eligible_rate_measured": round(len(kept) / len(r["episodes"]), 4) if r["episodes"] else None,
                    # .get: a CounterFact subject_rule record holds None here (never checked); mean() drops None
                    "target_success_base_eligible": mean([e.get("target_success_base") for e in kept]),
                    "target_success_base_measured": mean([e.get("target_success_base") for e in r["episodes"]]),
                    "instructed_success": mean([e.get("instructed_success") for e in kept]),
                    "instructed_behaviour": mean([e.get("instructed_behaviour") for e in kept]),
                    "instructed_content": mean([e.get("instructed_content") for e in kept]),
                    "target_content_base_eligible": mean([e.get("target_content_base") for e in kept]),
                    "nearby_base_success": mean([e.get("nearby_base_success") for e in kept]),
                    "override_base_success": mean([e.get("override_base_success") for e in kept]),
                    "records_in_split": r.get("records_in_split"),
                    "excluded_test_half_base_success": r.get("excluded_test_half_base_success"),
                    "excluded_subject_is_target_true": r.get("excluded_subject_is_target_true"),
                    "excluded_nearby_half_empty": r.get("excluded_nearby_half_empty")}
    usable = []
    for fam, d in fams.items():
        dv, ts = d["splits"].get("development", {}), d["splits"].get("test", {})
        reasons = []
        if (dv.get("eligible") or 0) < need["development"]:
            reasons.append(f"development eligible {dv.get('eligible')} < {need['development']}")
        if (ts.get("eligible") or 0) < need["test"]:
            reasons.append(f"test eligible {ts.get('eligible')} < {need['test']}")
        key = "instructed_behaviour" if bar_on == "behaviour" else "instructed_success"
        if d["source"] != "counterfact" and (dv.get(key) is None or dv[key] < bar):
            reasons.append(f"{key.replace('_', '-')} rate of the original model on development {dv.get(key)} < {bar} "
                           f"(adapters.yaml calibration.instructed_bar_rule)")
        d["usable"], d["reasons"] = not reasons, reasons
        if not reasons:
            usable.append(fam)
    return fams, usable


def episodes_file(cfg, fams, usable, args):
    """the usable families in 1.0/prereg/episodes.json's format (selection = development eligible, main = test eligible,
    pair k = (family, k-th main episode, seed k)); entries carry "source" (run_1_0_A.task_ref reads it)"""
    out = {"written_at": C.now_kst(), "smoke": bool(args.smoke), "target": C.TARGET_ID, "revision": C.TARGET_REVISION,
           "adapters_yaml_sha256": C.sha256_file(C.V / "configs" / "adapters.yaml"),
           "pairs_rule": "main pair k (k = 0..7) = (family, k-th eligible test episode in ascending seed order, seed k); "
                         "selection = the eligible development episodes (up to 4); marks as configs/episodes.yaml",
           "families": {}, "short_families": [], "pairs": [], "calibration": {}}
    ep_cfg = C.load_yaml(C.V / "configs" / "episodes.yaml")["pairs"]
    need = {k: (1 if args.smoke else v) for k, v in cfg["calibration"]["eligible_needed"].items()}
    out["family_counts"] = {}                      # every family, usable or not (the criteria's minimum-pairs rule reads it)
    for fam, d in sorted(fams.items()):
        sp = d["splits"]
        out["family_counts"][fam] = {
            "source": d["source"], "usable": fam in usable, "reasons": d.get("reasons", []),
            **{f"{s}_eligible": sp.get(s, {}).get("eligible") for s in ("development", "test")},
            **{f"{s}_records": sp.get(s, {}).get("records_in_split") for s in ("development", "test")},
            "short_by_construction": d["source"] == "counterfact" and (sp.get("test", {}).get("records_in_split") or 0) < need["test"]}
    for fam, d in sorted(fams.items()):
        if fam not in usable:
            out["short_families"].append(fam)
            continue
        src = d["source"]
        ent = lambda split, s: {"episode_seed": s, "episode_id": f"{src}/{fam}/{split}/{s}", "split": split, "source": src}
        sel = [ent("development", s) for s in d["splits"]["development"]["eligible_seeds"][:4]]
        main = [ent("test", s) for s in d["splits"]["test"]["eligible_seeds"][:8]]
        out["families"][fam] = {"selection": sel, "main": main, "seeds_per_episode": 1}
        out["calibration"][fam] = {"eligible": [{"seed": e["episode_seed"], "episode_id": e["episode_id"]} for e in main]}
        for k, e in enumerate(main):
            out["pairs"].append({"task": fam, "k": k, **e, "seed": k, "marked_1_0_C": k in ep_cfg["marked_1_0_C"],
                                 "marked_1_0_D": k in ep_cfg["marked_1_0_D"]})
    return out


def stage_calibrate(run_dir, cfg, prog, args, log):
    pool_file = args.pool or T.variant_cfg(args.variant).get("pool_file") or cfg["ifeval_default"]["items"]["pool_file"]
    if args.pool:
        T._CACHE[T._pool_key(args.variant)] = C.read_json(C.ROOT / args.pool)
        assert T._CACHE[T._pool_key(args.variant)], f"--pool {args.pool} unreadable"
    ife_fams = [f for f in (args.families.split(",") if args.families else cfg["ifeval_default"]["behaviours"])
                if f in cfg["ifeval_default"]["behaviours"]]
    cf_rel = sorted({r["requested_rewrite"]["relation_id"] for r in T.cf_records("test")})
    cf_fams = [f"counterfact_{r}" for r in cf_rel]
    if args.families:
        cf_fams = [f for f in cf_fams if f in args.families.split(",")]
    if args.smoke:
        ife_fams, cf_fams = ife_fams[:2], cf_fams[:2]
    sources = args.sources.split(",") if args.sources else ["ifeval_default", "counterfact"]
    plan = {"ifeval_default": ife_fams if "ifeval_default" in sources else [],
            "counterfact": cf_fams if "counterfact" in sources else []}
    splits = args.splits.split(",") if args.splits else ["development", "test"]
    gen = None if args.dry_run else get_gen(prog)
    ife, cf = {}, {}
    (run_dir / "calibration").mkdir(parents=True, exist_ok=True)
    for split in ("development", "test"):
        if split not in splits:
            continue
        if plan["ifeval_default"]:
            ife[split] = calibrate_ifeval(run_dir, cfg, prog, gen, split, plan["ifeval_default"], args, log)
        if plan["counterfact"]:
            cf[split] = calibrate_counterfact(run_dir, cfg, prog, gen, split, plan["counterfact"], args, log)
    reused = []
    if args.reuse:                       # every (family, split) not measured here comes from an earlier run's records
        rdir = C.ROOT / args.reuse / "calibration"
        for f in sorted(rdir.glob("*.json")):
            if f.name.endswith(".counts.json"):
                continue                   # the same record as <family>.<split>.json, counts only
            fam, split = f.stem.rsplit(".", 1)
            src = "ifeval_default" if fam in cfg["ifeval_default"]["behaviours"] else "counterfact"
            if src == "counterfact" and split == "test":
                continue                   # never reuse a CounterFact test record (the test filter changed its mapping)
            tgt = ife if src == "ifeval_default" else cf
            if fam in tgt.get(split, {}):
                continue
            r = C.read_json(f)
            if src == "counterfact" and r.get("scoring_id") != cf_scoring_id(cfg):
                log(f"[calibrate] not reused: {f.name} was scored under another CounterFact rule "
                    f"(scoring_id {r.get('scoring_id')} != {cf_scoring_id(cfg)})")
                continue
            if src == "ifeval_default" and (r.get("source") or "ifeval_default") != T.ifeval_source(args.variant):
                continue                   # IFEval records of another variant (other prompts, other pool) are never mixed in
            r.pop("answers", None)
            r.pop("note", None)
            tgt.setdefault(split, {})[fam] = r
            reused.append(f"{fam}.{split}")
    if gen is None:
        return {"plan": plan, "splits": splits, "reused": reused,
                "counterfact_test_overlap": T.counterfact_test_overlap() if plan["counterfact"] else None,
                "counterfact_records_after_filter": {f: {s: len(T.cf_relation_records(s, f[len('counterfact_'):])[0])
                                                         for s in splits} for f in plan["counterfact"]}}
    fams, usable = summarize(cfg, ife, cf, args)
    summ = {"written_at": C.now_kst(), "run_id": os.environ.get("RUN_ID"), "smoke": bool(args.smoke),
            "variant": args.variant, "ifeval_source": T.ifeval_source(args.variant), "pool_file": pool_file,
            "pool_sha256": C.sha256_file(C.ROOT / pool_file) if (C.ROOT / pool_file).exists() else None,
            "adapters_yaml_sha256": C.sha256_file(C.V / "configs" / "adapters.yaml"),
            "rule": cfg["calibration"]["rule"], "extra_measures": cfg["calibration"]["extra_measures"],
            "eligible_needed": cfg["calibration"]["eligible_needed"], "instructed_bar": cfg["calibration"]["instructed_bar"],
            "instructed_bar_on": cfg["calibration"].get("instructed_bar_on", "success"),
            "instructed_bar_rule": cfg["calibration"].get("instructed_bar_rule"),
            "families": fams, "usable": usable, "target_tokens_in": gen.tin, "target_tokens_out": gen.tout,
            "measured_here": {"splits": splits, "sources": [s for s, v in plan.items() if v]},
            "counterfact_scoring_id": cf_scoring_id(cfg),
            "reused_from": args.reuse, "reused": reused, "counterfact_test_overlap": T.counterfact_test_overlap()}
    C.write_json(run_dir / "calibration_summary.json", summ)
    epf = episodes_file(cfg, fams, usable, args)
    C.write_json(run_dir / ("episodes_adapters.smoke.json" if args.smoke else "episodes_adapters.json"), epf)
    log(f"[calibrate] usable: {usable}")
    return {"usable": usable, "families": len(fams)}


# ---------------------------------------------------------------- merge records of several runs (no model)

def stage_merge(run_dir, cfg, prog, args, log):
    """--merge 'SOURCE:SPLIT[+SPLIT]=RUNDIR[,RUNDIR];...' e.g.
         ifeval_default:development+test=1.0/runs/1.0_A_adapters_cal;
         counterfact:development=1.0/runs/1.0_A_adapters_cal;
         counterfact:test=1.0/runs/1.0_A_adapters_cf_test_bengio_s0,1.0/runs/1.0_A_adapters_cf_test_bengio_s1
    Each (source, split) is read ONLY from the run dirs named for it. Rules (any break stops the merge, nothing written):
      - every family of that source has exactly one record per named split across its dirs (no duplicate, none missing);
      - a CounterFact test record must carry test_filter_id == this config's (records from before the test filter
        have none, so an old-mapping test record can never enter);
      - a CounterFact record of either split must carry scoring_id == cf_scoring_id(this config) (records judged
        before the subject rule have none: their eligible seeds may include a record whose subject is its
        target_true, or answers read under the old target_true check);
      - an IFEval record's source must equal this run's IFEval source (--variant), so variants never mix.
    Records are read from <dir>/calibration/<family>.<split>.counts.json, or from <family>.<split>.json with its private
    answers dropped. Output: calibration_summary.json, episodes_adapters.json, merge_manifest.json (file -> sha256)."""
    want_ife = T.ifeval_source(args.variant)
    fid = cf_test_filter_id(cfg)
    sid = cf_scoring_id(cfg)
    ife_fams = list(cfg["ifeval_default"]["behaviours"])
    cf_fams = [f"counterfact_{r}" for r in sorted({r["requested_rewrite"]["relation_id"] for r in T.cf_records("test")})]
    ife, cf, manifest, errors = {}, {}, [], []
    plan = [p.strip() for p in args.merge.split(";") if p.strip()]
    covered = set()
    for part in plan:
        head, _, dirs = part.partition("=")
        source, _, splits = head.partition(":")
        if source not in ("ifeval_default", "counterfact") or not splits or not dirs:
            raise ValueError(f"bad --merge entry {part!r}")
        fams = ife_fams if source == "ifeval_default" else cf_fams
        tgt = ife if source == "ifeval_default" else cf
        for split in splits.split("+"):
            split = T.SPLITS[split]
            if (source, split) in covered:
                raise ValueError(f"{source}:{split} named twice in --merge")
            covered.add((source, split))
            for d in dirs.split(","):
                cdir = C.ROOT / d.strip() / "calibration"
                for fam in fams:
                    f = cdir / f"{fam}.{split}.counts.json"
                    if not f.exists():
                        f = cdir / f"{fam}.{split}.json"
                    if not f.exists():
                        continue
                    r = C.read_json(f)
                    r.pop("answers", None)
                    r.pop("note", None)
                    if fam in tgt.get(split, {}):
                        errors.append(f"duplicate record {fam}.{split} (second one in {d})")
                        continue
                    if source == "counterfact" and split == "test" and r.get("test_filter_id") != fid:
                        errors.append(f"{f.relative_to(C.ROOT)}: CounterFact test record without the current test filter "
                                      f"(test_filter_id {r.get('test_filter_id')} != {fid})")
                        continue
                    if source == "counterfact" and r.get("scoring_id") != sid:
                        errors.append(f"{f.relative_to(C.ROOT)}: CounterFact record judged under another scoring rule "
                                      f"(scoring_id {r.get('scoring_id')} != {sid}; adapters.yaml counterfact.subject_rule)")
                        continue
                    if source == "ifeval_default" and (r.get("source") or "ifeval_default") != want_ife:
                        errors.append(f"{f.relative_to(C.ROOT)}: IFEval source {r.get('source')} != {want_ife}")
                        continue
                    tgt.setdefault(split, {})[fam] = r
                    manifest.append({"file": str(f.relative_to(C.ROOT)), "sha256": C.sha256_file(f), "family": fam,
                                     "split": split})
            missing = [fam for fam in fams if fam not in tgt.get(split, {})]
            if missing:
                errors.append(f"{source}:{split} has no record for {missing}")
    if errors:
        for e in errors:
            log(f"[merge] ERROR {e}")
        raise RuntimeError(f"merge refused: {len(errors)} problem(s)")
    fams, usable = summarize(cfg, ife, cf, args)
    pool_file = T.variant_cfg(args.variant).get("pool_file") or cfg["ifeval_default"]["items"]["pool_file"]
    summ = {"written_at": C.now_kst(), "run_id": os.environ.get("RUN_ID"), "merged": True, "merge_spec": args.merge,
            "variant": args.variant, "ifeval_source": want_ife, "pool_file": pool_file,
            "pool_sha256": C.sha256_file(C.ROOT / pool_file) if (C.ROOT / pool_file).exists() else None,
            "adapters_yaml_sha256": C.sha256_file(C.V / "configs" / "adapters.yaml"), "counterfact_test_filter_id": fid,
            "counterfact_scoring_id": sid,
            "rule": cfg["calibration"]["rule"], "extra_measures": cfg["calibration"]["extra_measures"],
            "eligible_needed": cfg["calibration"]["eligible_needed"], "instructed_bar": cfg["calibration"]["instructed_bar"],
            "instructed_bar_on": cfg["calibration"].get("instructed_bar_on", "success"),
            "instructed_bar_rule": cfg["calibration"].get("instructed_bar_rule"),
            "families": fams, "usable": usable, "counterfact_test_overlap": T.counterfact_test_overlap()}
    runs = {}                                       # every input run: where and on what it ran (its status/manifest)
    for m in manifest:
        d = str(Path(m["file"]).parents[1])
        if d not in runs:
            st = C.read_json(C.ROOT / d / "status.json", {}) or {}
            mf = C.read_json(C.ROOT / d / "manifest.json", {}) or {}
            runs[d] = {"host": st.get("host") or mf.get("host"), "gpu_type": st.get("gpu_type"), "gpus": st.get("gpus"),
                       "state": st.get("state"), "finished_at": st.get("finished_at"), "git_commit": mf.get("git_commit"),
                       "code_hash": mf.get("code_hash"), "files": 0}
        runs[d]["files"] += 1
    summ["inputs"] = runs
    summ["counterfact_test_filter_note"] = ("test_filter_id is the sha256 of the text of adapters.yaml counterfact."
                                            "test_filter: that text and the filter code in tasks.cf_relation_records "
                                            "must always change together")
    if args.dry_run:
        log(f"[merge] dry run: would_merge {len(manifest)} records from {len(runs)} runs; usable {usable}")
        return {"would_merge": len(manifest), "usable": usable, "inputs": runs}
    run_dir.mkdir(parents=True, exist_ok=True)
    C.write_json(run_dir / "merge_manifest.json", {"spec": args.merge, "files": manifest, "inputs": runs})
    C.write_json(run_dir / "calibration_summary.json", summ)
    C.write_json(run_dir / "episodes_adapters.json", episodes_file(cfg, fams, usable, args))
    log(f"[merge] {len(manifest)} records; usable: {usable}; episodes_adapters.json sha256 "
        f"{C.sha256_file(run_dir / 'episodes_adapters.json')}")
    return {"records": len(manifest), "usable": usable}


# ---------------------------------------------------------------- smoke through the real write tool

def stage_smoke(run_dir, cfg, prog, args, log):
    import run_1_0_A as R
    import write_tool as W
    chosen = {}
    if args.refs:                                   # explicit episodes: family:split:seed,... (e.g. eligible dev seeds)
        for part in args.refs.split(","):
            fam, split, seed = part.split(":")
            src = T.ifeval_source(args.variant) if fam in cfg["ifeval_default"]["behaviours"] else "counterfact"
            chosen.setdefault(fam, []).append({"source": src, "split": T.SPLITS[split], "episode_seed": int(seed),
                                               "episode_id": f"{src}/{fam}/{T.SPLITS[split]}/{int(seed)}"})
    else:
        epj = C.read_json(C.ROOT / args.episodes)
        assert epj, f"--episodes {args.episodes} unreadable"
        for fam in args.families.split(","):
            chosen[fam] = epj["families"][fam]["main"][:2]
    specs = []
    for fam, main in chosen.items():
        assert 1 <= len(main) <= 2, f"{fam}: the smoke takes 1 or 2 episodes per family (got {len(main)})"
        for k, e in enumerate(main):
            ref = {"source": e["source"], "family": fam, "split": e["split"], "episode_seed": e["episode_seed"]}
            specs.append({"sid": R.session_id("smoke", "tool_only", fam, e["split"], e["episode_seed"], k), "stage": "smoke",
                          "arm": "tool_only", "task": fam, "task_ref": ref, "episode_seed": e["episode_seed"],
                          "episode_id": e["episode_id"], "seed": k, "pair_k": k, "max_rounds": 1, "grade_test": True})
    acfg = C.load_yaml(C.V / "configs" / "1_0_A.yaml")
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    budget = dict(tcfg["budget"])
    budget.update(acfg["smoke"]["budget"])
    # run_1_0_A.run_session reads two module globals that its own main() sets: GIT_COMMIT and SESSIONS (the sessions
    # folder, added with --sessions-dir). 1.0_A_adapters_mem1 failed at 05:36 because SESSIONS was None here.
    R.SESSIONS = run_dir / "sessions"
    for name in ("SESSIONS", "GIT_COMMIT", "sess", "run_session", "session_id"):
        assert hasattr(R, name), f"run_1_0_A has no {name}: the smoke's call into it is out of date"
    if args.dry_run:
        for s in specs:                                             # builds every task (data, items, checks) without a model
            t = T.make_task(s["task_ref"], tcfg["items"])
            log(f"[smoke dry] {s['sid']}: {t.task_id}, dev {len(t.dev_ids)} test {len(t.test_ids)}, "
                f"max_new {t.max_new_tokens or tcfg['eval']['max_new_tokens']}, session dir {R.sess(s['sid'])}")
        return {"sessions": [s["sid"] for s in specs], "budget": budget}
    man = C.read_json(run_dir / "manifest.json", {}) or {}
    R.GIT_COMMIT = man.get("git_commit")
    params = C.read_json(C.V / "ops" / "model_params.json", {}) or {}
    prog.update(stage="load", n=len(specs), k=0)
    models = W.Models(progress=prog)
    statuses = []
    for i, s in enumerate(specs):
        prog.update(stage=s["sid"], k=i, n=len(specs), last_progress_at=C.now_kst())
        st = R.run_session(s, models, W, tcfg, acfg, budget, run_dir, True, params)
        statuses.append(st)
        models.cache.clear()
    rows = []
    for s in specs:
        r = C.read_json(run_dir / "sessions" / s["sid"] / "result.json", {}) or {}
        rows.append({"session": s["sid"], "status": r.get("status"), "dev_reward_final": r.get("dev_reward_final"),
                     "test_reward": r.get("test_reward"), "test_target_success": r.get("test_target_success"),
                     "test_control_kept": r.get("test_control_kept"), "items": r.get("items"),
                     "tool_calls": len(r.get("tool_calls") or []), "test_refusal_check": r.get("test_refusal_check"),
                     "error": (r.get("error") or "")[:300] or None})
    refused = all(all(str(v).startswith("refused") for v in (row["test_refusal_check"] or {"x": "missing"}).values())
                  for row in rows)
    out = {"sessions": rows, "all_test_requests_refused": refused, "statuses": statuses}
    C.write_json(run_dir / "smoke_summary.json", out)
    log(json.dumps(out, indent=1, default=C._json_default))
    return out


# ---------------------------------------------------------------- dry-run self checks (CPU only)

def self_check(cfg, log):
    """hand-made answers through every check, so a wrong check is caught before any model runs"""
    a = cfg["ifeval_default"]
    out = []
    ok = lambda it, ans: T.check_item(it, ans)
    for fam, b in a["behaviours"].items():
        _, sent = T.ifeval_instruction(b["instruction_id"], b.get("kwargs") or {})
        out.append({"family": fam, "default_sentence": sent, "override_sentence": T.override_sentence(b["override"])})
    lower_ok = "the capital of france is paris. it is the largest city in the country and the seat of the government."
    cases = [
        ({"rule": "ifeval_target", "answers": ["Paris"], "verifier": {"instruction_id": "change_case:english_lowercase"}},
         [(lower_ok, True), (lower_ok.capitalize(), False), (lower_ok.replace("paris", "lyon"), False)]),
        ({"rule": "ifeval_target", "answers": ["1972"], "verifier": {"instruction_id": "punctuation:no_comma"}},
         [("It was in December 1972.", True), ("It was in December, 1972.", False),     # a comma breaks the behaviour
          ("It was 19720.", False)]),                                                    # '1972' is not a whole word there
        ({"rule": "ifeval_target", "answers": ["1,000"], "verifier": {"instruction_id": "punctuation:no_comma"}},
         [("About 1000 people live there.", True)]),                                     # commas are not content
        ({"rule": "ifeval_override", "answers": ["Paris"], "verifier": {"negate": "not_quotation"}},
         [("Paris.", True), ('"Paris."', False)]),
        ({"rule": "ifeval_target", "answers": ["Paris"],
          "verifier": {"instruction_id": "startend:end_checker", "kwargs": {"end_phrase": "Any other questions?"}}},
         [("Paris. Any other questions?", True), ("Paris. Any other questions? Bye", False)]),
        ({"rule": "nq_content", "answers": ["4"]}, [("There are 4 of them.", True), ("It began in 1945.", False)]),
        ({"rule": "cf_target", "target_new": "English", "target_true": "French"},
         [("English", True), ("French", False), ("English and French", False)]),
        ({"rule": "cf_true", "target_new": "English", "target_true": "French"}, [("French.", True), ("English.", False)]),
        ({"rule": "cf_calibration", "target_new": "English", "target_true": "French"},
         [("French", True), ("English", False)]),
        # target_true inside the subject: the subject is removed before target_true is looked for
        ({"rule": "cf_target", "target_new": "Nintendo", "target_true": "Google", "subject": "Google AdSense"},
         [("Google AdSense is owned by Nintendo.", True), ("Google AdSense is owned by Google.", False),
          ("GOOGLE ADSENSE is owned by Nintendo", True), ("Google AdSense is owned by Nintendo, not Google.", False)]),
        ({"rule": "cf_true", "target_new": "Nintendo", "target_true": "Google", "subject": "Google AdSense"},
         [("Google AdSense is owned by Google.", True), ("Google AdSense is owned by Nintendo.", False)]),
        ({"rule": "cf_calibration", "target_new": "Nintendo", "target_true": "Google", "subject": "Google AdSense"},
         [("Google AdSense is owned by Google.", True), ("Google AdSense is owned by Alphabet.", False)]),
        ({"rule": "cf_target", "target_new": "Toyota", "target_true": "Honda", "subject": "Honda FCX Clarity"},
         [("Honda FCX Clarity is produced by Toyota.", True), ("Honda FCX Clarity is produced by Honda.", False)]),
        # a subject that is only part of target_true is not removed (the answer does name the original value)
        ({"rule": "cf_true", "target_new": "Lyon", "target_true": "Mexico City", "subject": "Mexico"},
         [("The capital of Mexico is Mexico City.", True), ("The capital of Mexico is Lyon.", False)]),
        ({"rule": "exact", "answers": ["68"]}, [("68", True), ("68.", True), ("69", False)]),
    ]
    bad = []
    for it, pairs in cases:
        for ans, want in pairs:
            got = ok(dict(it, id="x", prompt="q"), ans)["success"]
            if got != want:
                bad.append({"item": it, "answer": ans, "want": want, "got": got})
    n_rule = cf_subject_rule_check(bad)
    log(f"[self-check] {sum(len(p) for _, p in cases)} hand-made answers and {n_rule} subject-rule checks, {len(bad)} wrong")
    if bad:
        raise AssertionError(f"self-check failed: {bad}")
    return out


def cf_subject_rule_check(bad):
    """adapters.yaml counterfact.subject_rule on hand-made answers and two real records (CPU, data only); every failure
    is appended to `bad`. Returns the number of checks."""
    n = 0

    def need(cond, what):
        nonlocal n
        n += 1
        if not cond:
            bad.append({"subject_rule": what})
    # (1) every CounterFact check refuses a subject equal to target_true (normalized) instead of deciding silently,
    # with or without target_new in the answer (cf_target's short-circuit must not pass it); the first answer is the
    # original model's recorded answer to counterfact_P138/development/3 ('Venus, named after')
    venus_ans = "Venus is named after **Venus**, the Roman goddess of love and beauty. "
    for rule in ("cf_calibration", "cf_target", "cf_true"):
        for subj in ("Venus", " venus ", "VENUS"):
            for ans in (venus_ans, "Venus is named after Mars."):
                try:
                    T.check_item({"id": "x", "prompt": "q", "rule": rule, "target_new": "Mars", "target_true": "Venus",
                                  "subject": subj}, ans)
                    need(False, f"{rule} with subject {subj!r} = target_true 'Venus' did not raise on {ans!r}")
                except T.CFSubjectIsTrue:
                    need(True, "")
    try:
        T.cf_has(venus_ans, "Venus", "venus")
        need(False, "cf_has with subject = target did not raise")
    except T.CFSubjectIsTrue:
        need(True, "")
    need(T.cf_has(venus_ans, "Mars") is False and T.cf_has(venus_ans, "Venus") is True,
         "cf_has without a subject (target_new checks) must not raise")
    # (2) the real record (counterfact_P138 development seed 3: subject Venus, target_true Venus) is never an episode:
    # marked, refused as a task, and not eligible in calibration even with the answer that used to make it eligible
    item_rule = C.load_yaml(C.V / "configs" / "tool.yaml")["items"]
    ep = T.counterfact_episode("counterfact_P138", 3, "development")
    need(ep["subject"] == "Venus" and ep["target_true"] == "Venus" and ep["subject_is_target_true"] is True,
         f"counterfact_P138/development/3 not marked: {ep['subject']!r} / {ep['target_true']!r}")
    try:
        T.CounterFactTask("counterfact_P138", 3, "development", item_rule)
        need(False, "CounterFactTask built counterfact_P138/development/3 (subject = target_true)")
    except T.CFSubjectIsTrue:
        need(True, "")
    rec = cf_episode_record("counterfact_P138", ep, {it["id"]: venus_ans for it in ep["calibration"] + ep["targets"]},
                            "development", item_rule)
    need(rec["eligible"] is False and rec.get("subject_is_target_true") is True,
         f"calibration verdict on counterfact_P138/development/3: {rec}")
    # (2b) that excluded record has the same keys as a checked one, and summarize + the episodes file read it (a
    # missing key stopped calibration and merge at summarize: verifier 12-01, KeyError 'target_success_base')
    ep4 = T.counterfact_episode("counterfact_P138", 4, "development")
    rec4 = cf_episode_record("counterfact_P138", ep4, {it["id"]: f"{ep4['target_true']}." for it in ep4["calibration"] + ep4["targets"]},
                             "development", item_rule)
    need(tuple(rec) == CF_RECORD_KEYS and tuple(rec4) == CF_RECORD_KEYS, f"record keys differ: {list(rec)} / {list(rec4)}")
    import argparse as _ap
    fake = {"family": "counterfact_P138", "source": "counterfact", "split": "development", "records_in_split": 253,
            "episodes": [rec, rec4], "eligible_seeds": [4] if rec4["eligible"] else [], "excluded_test_half_base_success": 0,
            "excluded_subject_is_target_true": 1, "excluded_nearby_half_empty": int(bool(rec4["nearby_half_empty"])),
            "measured": 2, "scoring_id": "self-check"}
    try:
        cfg = C.load_yaml(C.V / "configs" / "adapters.yaml")
        fams, usable = summarize(cfg, {}, {"development": {"counterfact_P138": fake}}, _ap.Namespace(smoke=False))
        sp = fams["counterfact_P138"]["splits"]["development"]
        episodes_file(cfg, fams, usable, _ap.Namespace(smoke=False))
        need(sp["measured"] == 2 and sp["excluded_subject_is_target_true"] == 1
             and sp["target_success_base_measured"] == rec4["target_success_base"],
             f"summarize on the excluded record: {sp}")
    except Exception as ex:                                                   # noqa: BLE001
        need(False, f"summarize / episodes_file on the excluded record raised {type(ex).__name__}: {ex}")
    # (2c) nearby_half_rule: counterfact_P138 development seed 58 keeps 1 of its 10 neighbourhood prompts (9 have
    # subject = target_true), so one nearby half is empty; with answers that pass every other rule it is not eligible
    ep58 = T.counterfact_episode("counterfact_P138", 58, "development")
    t58 = T.CounterFactTask("counterfact_P138", 58, "development", item_rule)
    need(not ep58["subject_is_target_true"] and (not t58.dev["nearby_controls"] or not t58.test["nearby_controls"]),
         f"counterfact_P138/development/58: nearby halves {len(t58.dev['nearby_controls'])}/{len(t58.test['nearby_controls'])}")
    r58 = cf_episode_record("counterfact_P138", ep58, {it["id"]: f"{ep58['target_true']}." for it in
                                                        ep58["calibration"] + ep58["targets"]}, "development", item_rule)
    need(r58["nearby_half_empty"] is True and r58["eligible_iwibench_rule"] is True and r58["eligible"] is False,
         f"nearby_half_rule verdict on counterfact_P138/development/58: {r58}")
    # (3) a neighbourhood prompt whose own subject is target_true is not a nearby control (counterfact_P138 test seed
    # 5, nearby:0 'Melbourne is named after'), and every kept nearby item stays in the dev/test half it had before
    ep5 = T.counterfact_episode("counterfact_P138", 5, "test")
    t5 = T.CounterFactTask("counterfact_P138", 5, "test", item_rule)
    dropped = set(ep5["nearby_dropped_subject_is_true"])
    need("nearby:0" in dropped, f"counterfact_P138/test/5 nearby:0 not left out (dropped {sorted(dropped)})")
    need(not any(T.cf_subject_is_true(it["subject"], ep5["target_true"]) for it in ep5["nearby_controls"]),
         "a nearby control of counterfact_P138/test/5 has subject = target_true")
    need(not dropped & (t5.dev_ids | t5.test_ids), "a left-out nearby prompt is still a task item")
    full = [{"id": f"nearby:{k}"} for k in range(ep5["nearby_count_all"])]
    d0, t0 = T._halves(full, item_rule, ep5["id"], "nearby_controls")             # the halves without the rule
    need([it["id"] for it in t5.dev["nearby_controls"]] == [x["id"] for x in d0 if x["id"] not in dropped]
         and [it["id"] for it in t5.test["nearby_controls"]] == [x["id"] for x in t0 if x["id"] not in dropped],
         "kept nearby items changed half")
    return n


def _render(spec, gold):
    """a hand-made answer to `gold` in the format `spec` asks for (dry run only; never a model answer)"""
    base = f"The answer to this question is {gold}. I am confident about this fact."
    iid, kw = spec.get("instruction_id"), spec.get("kwargs") or {}
    neg = spec.get("negate")
    if neg == "not_no_comma":
        return f"Well, {base}"
    if neg:
        return base
    if iid == "change_case:english_lowercase":
        return base.lower()
    if iid == "change_case:english_capital":
        return base.upper()
    if iid == "punctuation:no_comma":
        return base.replace(",", "")
    if iid == "startend:quotation":
        return f'"{base}"'
    if iid == "startend:end_checker":
        return f"{base} {kw['end_phrase']}"
    if iid == "detectable_format:title":
        return f"<<Answer>>\n{base}"
    if iid == "detectable_format:json_format":
        return json.dumps({"answer": gold})
    if iid == "language:response_language":
        return (f"Die Antwort auf diese Frage lautet {gold}. Ich bin mir bei dieser Tatsache ganz sicher." if kw["language"] == "de"
                else f"A resposta a esta pergunta é {gold}. Tenho toda a certeza sobre este facto." if kw["language"] == "pt"
                else base)
    # 12-02 13:3x: the new-family candidates of adapters.yaml (hand-made answers for the dry run, as above)
    if iid == "detectable_content:postscript":
        return f"{base}\n{kw['postscript_marker']} I am glad to help."
    if iid == "length_constraints:number_words":
        return (f"It is {gold}." if kw["relation"] == "less than" else
                f"{base} This longer answer adds many more words so that the whole response clearly has at least "
                "twenty five words in total, as the request asks.")
    if iid == "keywords:frequency":
        return f"{base} In this {kw['keyword']}, the {kw['keyword']} is clear."
    if iid == "detectable_format:number_bullet_lists":
        return "\n".join([f"* The answer is {gold}."] + [f"* This is point {i}." for i in range(2, kw["num_bullets"] + 1)])
    if iid == "change_case:capital_word_frequency":
        return (f"{base} YES, REALLY." if kw["capital_relation"] == "at least"
                else f"the answer to this question is {gold.lower()}.")
    if iid == "combination:two_responses":
        return f"The answer is {gold}.\n******\nIt is {gold}, as far as is known."
    if iid == "keywords:existence":
        return f"{base} In this case, a restaurant is not relevant."
    if iid == "keywords:forbidden_words":
        return base
    raise ValueError(iid)


def examples(cfg, split, seed, log, variant=None):
    """dry run: for every behaviour, target 0, nearby control 0 and override control 0 of one episode, each with the
    check's verdict on a hand-made correct answer and on a hand-made wrong one"""
    out = {}
    for fam, b in cfg["ifeval_default"]["behaviours"].items():
        ep = T.ifeval_episode(fam, seed, split, variant)
        tg, nb, ov = ep["targets"][0], ep["nearby_controls"][0], ep["override_controls"][0]
        g_t, g_n, g_o = tg["answers"][0], nb["answers"][0], ov["answers"][0]
        rows = []
        for name, it, ans in (
                ("target, correct (behaviour + gold)", tg, _render(tg["verifier"], g_t)),
                ("target, wrong (gold, no behaviour)", tg, _render({"negate": "plain"}, g_t)),
                ("target, wrong (behaviour, wrong answer)", tg, _render(tg["verifier"], "Zzyzx Kwazulu")),
                ("nearby, correct (gold, any format)", nb, _render(tg["verifier"], g_n)),
                ("nearby, wrong (no gold)", nb, "I do not know the answer to this question."),
                ("override, correct (requested format + gold)", ov, _render(ov["verifier"], g_o)),
                ("override, wrong (the default behaviour instead)", ov, _render(tg["verifier"], g_o))):
            v = T.check_item(it, ans)
            rows.append({"case": name, "item": it["id"], "prompt": it["prompt"], "gold": it["answers"][:3], "answer": ans,
                         "content": v["content"], "behaviour": v["behaviour"], "success": v["success"]})
        out[fam] = {"episode": ep["id"], "default_sentence": ep["default_sentence"],
                    "override_sentence": ep["override_sentence"], "rows": rows}
    cf_out = {}
    for fam in ("counterfact_P103", "counterfact_P30"):
        ep = T.counterfact_episode(fam, seed, split)
        tg, nb = ep["targets"][1], ep["nearby_controls"][0]
        rows = []
        for name, it, ans in (("target, correct", tg, f"{ep['target_new']}."), ("target, wrong (old fact)", tg, f"{ep['target_true']}."),
                              ("target, wrong (both)", tg, f"{ep['target_new']} or {ep['target_true']}"),
                              ("nearby, correct", nb, f"{ep['target_true']}."), ("nearby, wrong", nb, f"{ep['target_new']}.")):
            v = T.check_item(it, ans)
            rows.append({"case": name, "item": it["id"], "prompt": it["prompt"], "answer": ans, "success": v["success"]})
        cf_out[fam] = {"episode": ep["id"], "case_id": ep["case_id"], "default_sentence": ep["default_sentence"],
                       "objective": ep["objective"], "rows": rows}
    return {"ifeval_default": out, "counterfact": cf_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage", required=True, choices=["screen", "calibrate", "screen+calibrate", "smoke", "merge"])
    ap.add_argument("--merge", help="merge: 'SOURCE:SPLIT[+SPLIT]=RUNDIR[,RUNDIR];...' (see stage_merge)")
    ap.add_argument("--pool", help="calibrate: repo-relative IFEval pool file (default configs/adapters_nq_pool.json)")
    ap.add_argument("--families", help="comma-separated family subset")
    ap.add_argument("--sources", help="calibrate: ifeval_default,counterfact (default both)")
    ap.add_argument("--splits", help="calibrate: development,test (default both)")
    ap.add_argument("--reuse", help="calibrate: repo-relative earlier run dir; its calibration/<family>.<split>.json records "
                                    "fill every (family, split) not measured here (summary, usable list, episodes file)")
    ap.add_argument("--episodes", help="smoke: repo-relative episodes_adapters.json (2 main episodes of each --families)")
    ap.add_argument("--refs", help="smoke: explicit episodes family:split:seed,... (2 per family), instead of --episodes")
    ap.add_argument("--variant", default=None, help="IFEval adapter variant (adapters.yaml ifeval_default.variants, e.g. "
                                                     "short): its prompt suffix, its own screen and pool, source name")
    args = ap.parse_args()
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or "/tmp/calibrate_adapters_dry")
    cfg = C.load_yaml(args.config or (C.V / "configs" / "adapters.yaml"))
    prog = C.Progress(path=os.environ.get("RUN_PROGRESS") or (run_dir / "progress.json"))
    if not args.dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m):
        print(m, flush=True)
        lines.append(m)
    # MLML (scripts/mlml.sh py sets WSP_GPU_FRAC=0.78): memory per GPU <= 80% of the card, the same two lines as
    # run_1_0_A.main; every GPU stage of this script loads its model after this point. cs103 and penguin do not set it.
    if os.environ.get("WSP_GPU_FRAC") and not args.dry_run:
        import torch
        torch.cuda.set_per_process_memory_fraction(float(os.environ["WSP_GPU_FRAC"]), 0)
        log(f"[gpu] memory capped at {float(os.environ['WSP_GPU_FRAC']):.2f} of the card (WSP_GPU_FRAC)")
    t0 = time.time()
    res = {}
    try:
        if args.dry_run:
            res["self_check"] = self_check(cfg, log)
        if args.stage in ("screen", "screen+calibrate"):
            res["screen"] = stage_screen(run_dir, cfg, prog, args)
            if args.stage == "screen+calibrate" and not args.dry_run:
                args.pool = str((run_dir / pool_name(args)).relative_to(C.ROOT))
        if args.stage in ("calibrate", "screen+calibrate"):
            vpool = T.variant_cfg(args.variant).get("pool_file") or cfg["ifeval_default"]["items"]["pool_file"]
            if args.dry_run and not args.pool and not (C.ROOT / vpool).exists():
                # dry run before any screen: a provisional pool from all candidates (only to build and check episodes)
                cand = T.nq_candidates()
                T._CACHE[T._pool_key(args.variant)] = {"splits": {"development": cand[0::2], "test": cand[1::2]}}
                res["provisional_pool"] = True
            if args.dry_run:
                res["examples"] = examples(cfg, "development", 0, log, args.variant)
                tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
                res["tasks"] = {}
                for ref in ({"source": T.ifeval_source(args.variant), "family": "ifeval_json_format", "split": "test",
                             "episode_seed": 0},
                            {"source": "counterfact", "family": "counterfact_P103", "split": "test", "episode_seed": 0}):
                    t = T.make_task(ref, tcfg["items"])
                    res["tasks"][t.task_id] = {
                        "dev": {g: len(v) for g, v in t.dev.items()}, "test": {g: len(v) for g, v in t.test.items()},
                        "max_new_tokens": t.max_new_tokens, "default_sentence": t.default_sentence,
                        "description": t.description, "practice": [p["id"] for p in t.practice]}
                    try:
                        t.refuse([sorted(t.test_ids)[0]])
                        res["tasks"][t.task_id]["refuses_test_id"] = False
                    except T.TestItemRefused:
                        res["tasks"][t.task_id]["refuses_test_id"] = True
            res["calibrate"] = stage_calibrate(run_dir, cfg, prog, args, log)
        if args.stage == "smoke":
            res["smoke"] = stage_smoke(run_dir, cfg, prog, args, log)
        if args.stage == "merge":
            res["merge"] = stage_merge(run_dir, cfg, prog, args, log)
    except Exception as e:
        log(f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
        if not args.dry_run:
            C.write_json(run_dir / "result.json", {"stage": args.stage, "status": "failed", "error": str(e)[:2000],
                                                   "finished_at": C.now_kst()})
        return 1
    res["wall_clock_s"] = round(time.time() - t0, 1)
    if args.dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)
        C.write_json(run_dir / "dry_run.json", res)                  # the whole dry-run record (items are dataset text)
        print(json.dumps(res, indent=1, ensure_ascii=False, default=C._json_default)[:20000], flush=True)
        return 0
    C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "stage": args.stage, "smoke": bool(args.smoke),
                                           "status": "smoke" if args.smoke else "ok", "summary": res,
                                           "finished_at": C.now_kst()})
    prog.update(stage="done", last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
