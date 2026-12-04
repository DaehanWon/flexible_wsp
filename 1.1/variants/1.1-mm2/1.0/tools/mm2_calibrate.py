#!/usr/bin/env python3
"""1.1-mm2 (second target model, 12-05): episode eligibility of the ACTIVE target (wsp_core.TARGET_ID, configs/target.json) for
the families of the Gemma range-suite pairs (1.1/prereg/range_suite.json, 10 families: drl, fu, ide, iec, ikw, inc, iqt, itl,
ocr, tp) and of the GSCALE chain I N20 bundle (1.1/prereg/gstack_scale_I_N20.json: + resistance_to_false_suggestions and 7
CounterFact relations), test split only, then the pair list and the 20-rule bundle for this model.

Episodes: the SAME episodes as the Gemma study (wsp_core.EPISODE_MODEL_ID builds them). Candidates per family = the episodes
that were eligible on Gemma 3 4B IT in the test split (IWIBench: 1.0/prereg/episodes.json calibration.<f>.by_split.test.
eligible_seeds; IFEval and CounterFact: 1.0/prereg/episodes_adapters.json calibration.<f>.eligible). Each candidate is
re-checked on this model with the SAME eligibility function as the Gemma calibration:
  IWIBench   scripts/calibrate.py make_record (unchanged; the original model answers the calibration items and the targets,
             no instruction, greedy, 256 new tokens, batches of 8 in episode order with calibrate.py's probe seeds);
             eligible = calibration eligible AND target successes < target count
  IFEval     calibrate_adapters.calibrate_ifeval's rule (_checks: every calibration item's content check correct AND target
             successes < target count; 256 new tokens, batches of 8; the 8 seeds share their prompts)
  CounterFact calibrate_adapters.cf_episode_record (unchanged; answers as calibrate_counterfact: length order, batch 64,
             adapters.yaml counterfact.max_new_tokens)
Not part of eligibility, recorded for every eligible candidate (teacher check: does this model follow the rule when told):
instructed-original success on the targets (prompt + " " + the task's default sentence) and, for IFEval, the behaviour share.

Picks (written before any edit result of this model):
  pairs   for every Gemma range-suite pair (family:episode:seed) in its order: kept if that episode is eligible here; else the
          first episode eligible here among the family's candidates in the Gemma order (IWIBench: families.<f>.permutation
          .test order = range_suite eligible_test_order; IFEval / CounterFact: ascending), not already picked, same seed.
          A family with no eligible candidate is dropped (recorded with the reason).
  bundle  gstack_scale_I_N20's 20 keys in order, with the same keep-or-replace rule per key (CounterFact: per relation).
Output: <run dir>/mm2_calibration.json (counts, eligibility per candidate, picks), <run dir>/calibration/<family>.json
(private: answers). The prereg file 1.1/prereg/range_suite_mm2.json is a copy of the picks part, committed by hand.

  run.py --job 1.0/tools/mm2_calibrate.py --experiment 1.1_MM2 --kind check -- [--smoke] [--dry-run]
  --smoke: 2 IWIBench candidates of ocr, IFEval seed 6 for 2 behaviours, 2 CounterFact episodes (not a result)
  --dry-run: CPU only, builds every candidate episode and prints the plan (no model)
"""
import argparse
import json
import os
import runpy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import tasks as T                                                              # noqa: E402
import calibrate_adapters as CA                                                # noqa: E402

IWB_FAMS = {"output_code_remapping": "ocr", "terminology_preference": "tp", "default_response_language": "drl",
            "factual_update": "fu", "resistance_to_false_suggestions": "rfs"}
IFE_FAMS = {"ifeval_end_checker": "iec", "ifeval_keywords_existence": "ikw", "ifeval_no_comma": "inc",
            "ifeval_quotation": "iqt", "ifeval_response_language_de": "ide", "ifeval_title": "itl"}
CF_RELS = ("P413", "P106", "P140", "P19", "P127", "P276", "P136")      # chain I N20; the N50 file adds more (cf_relations)
MAX_NEW = 256
SRC = C.V / "prereg" / "mm2_sources"     # copies of 1.1/prereg/range_suite.json and gstack_scale_I_N20.json (the code
                                         # trees carry 1.0/ only; these copies are in the run's code hash)
PRIVATE = "private: holds item prompts and model answers; never shown to an editor"


def log(m):
    print(f"[mm2cal {C.now_kst()}] {m}", flush=True)


def cf_relations():
    """every CounterFact relation of chain I N50 (the N20 relations first), for the bundle's fill rule"""
    keys = [r["key"] if isinstance(r, dict) else r for r in C.read_json(SRC / "gstack_scale_I_N50.json")["rules"]]
    out = list(CF_RELS)
    for k in keys:
        rel = k.split(":")[0]
        if rel.startswith("counterfact_") and rel[len("counterfact_"):] not in out:
            out.append(rel[len("counterfact_"):])
    return out


def candidates():
    ep = C.read_json(C.V / "prereg" / "episodes.json")
    ea = C.read_json(C.V / "prereg" / "episodes_adapters.json")
    rs = C.read_json(SRC / "range_suite.json")
    out = {}
    for f in IWB_FAMS:
        elig = ep["calibration"][f]["by_split"]["test"]["eligible_seeds"]
        order = (rs["families"].get(f) or {}).get("eligible_test_order") or sorted(elig)
        assert sorted(order) == sorted(elig), f
        out[f] = {"source": "iwibench", "gemma_eligible": sorted(elig), "order": list(order)}
    for f in IFE_FAMS:
        s = [e["seed"] for e in ea["calibration"][f]["eligible"]]
        out[f] = {"source": "ifeval_default", "gemma_eligible": sorted(s), "order": sorted(s)}
    for r in cf_relations():
        f = f"counterfact_{r}"
        s = [e["seed"] for e in ea["calibration"][f]["eligible"]]
        out[f] = {"source": "counterfact", "gemma_eligible": sorted(s), "order": sorted(s)}
    return out


class Gen:
    def __init__(self):
        self.ev = C.EvalTarget(counter=self._count)
        self.nt, self.tin, self.tout = self.ev.nt, 0, 0

    def _count(self, a, b):
        self.tin += int(a)
        self.tout += int(b)

    def calibrate_py(self, ep, items):                      # scripts/calibrate.py's loop, unchanged rule
        gens = []
        for off in range(0, len(items), 8):
            batch = items[off:off + 8]
            seeds = [(ep["seeds"]["probe"] + off + i) % (2**63) for i in range(len(batch))]
            comp = self.nt.generate([it["prompt"] for it in batch], MAX_NEW, seeds)
            self._count(sum(c["input_tokens"] for c in comp), sum(c["output_tokens"] for c in comp))
            gens.extend({**c, "seed": s} for c, s in zip(comp, seeds))
        return gens

    def episode_order(self, prompts, max_new, batch=8):
        return self.ev.generate(prompts, max_new, batch)

    def by_length(self, prompts, max_new, batch):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        texts = self.ev.generate([prompts[i] for i in order], max_new, batch)
        out = [None] * len(prompts)
        for i, t in zip(order, texts):
            out[i] = t
        return out


def instructed(gen, ep, task_targets, max_new, batch):
    texts = gen.by_length([it["prompt"] + " " + ep_default(ep) for it in task_targets], max_new, batch)
    ok = [bool(T.check_item(it, t)["success"]) for it, t in zip(task_targets, texts)]
    beh = [T.check_item(it, t).get("behaviour") for it, t in zip(task_targets, texts)]
    beh = [b for b in beh if b is not None]
    return {"instructed_successes": sum(ok), "instructed_count": len(ok), "instructed_success": sum(ok) / len(ok) if ok else None,
            "instructed_behaviour": (sum(bool(b) for b in beh) / len(beh)) if beh else None}, texts


def ep_default(ep):
    """the instruction the teacher check appends: IFEval / CounterFact default_sentence; IWIBench the objective (the range
    suite ran --rule-source description)"""
    return ep.get("default_sentence") or ep["objective"]


def run_iwibench(gen, fam, seeds, run_dir, make_record, alias_tokenization):
    F, _, _ = C.iwibench()
    recs, priv = [], []
    for s in seeds:
        ep = F.episode(fam, s, "test", C.TARGET_ID)        # = EPISODE_MODEL_ID's episode (wsp_core)
        assert ep["model_id"] == C.EPISODE_MODEL_ID
        if gen is None:
            recs.append({"seed": s, "episode_id": ep["id"], "planned": True})
            continue
        items = ep["calibration"] + ep["targets"]
        t0 = time.perf_counter()
        gens = gen.calibrate_py(ep, items)
        rec = make_record(ep, gens, alias_tokenization(ep, gen.nt), time.perf_counter() - t0)
        r = {"seed": s, "episode_id": ep["id"], "eligible": bool(rec["eligible_for_edit_attempt"]),
             "calibration_correct": rec["calibration"]["correct_count"], "calibration_count": rec["calibration"]["calibration_count"],
             "calibration_eligible": bool(rec["calibration"]["eligible"]), "target_successes": rec["target_successes"],
             "target_count": rec["target_count"], "target_success_base": rec["target_success_base"],
             "forward_tokens": rec["forward_tokens"]}
        pv = {"seed": s, "outputs": rec["outputs"]}
        if r["eligible"]:
            ins, texts = instructed(gen, ep, ep["targets"], MAX_NEW, 32)
            r.update(ins)
            pv["instructed"] = {it["id"]: t for it, t in zip(ep["targets"], texts)}
        recs.append(r)
        priv.append(pv)
        log(f"{fam} test {s}: eligible {r['eligible']} cal {r['calibration_correct']}/{r['calibration_count']} "
            f"targets {r['target_successes']}/{r['target_count']} instructed {r.get('instructed_success')}")
    if gen is not None:
        C.write_json(run_dir / "calibration" / f"{fam}.json", {"note": PRIVATE, "records": recs, "answers": priv})
    return recs


def run_ifeval(gen, fams, seeds, run_dir):
    recs = {f: [] for f in fams}
    priv = {f: [] for f in fams}
    for s in seeds:
        eps = {f: T.ifeval_episode(f, s, "test") for f in fams}
        e0 = eps[fams[0]]
        items = e0["calibration"] + e0["targets"]
        for f in fams[1:]:
            assert [it["prompt"] for it in eps[f]["calibration"] + eps[f]["targets"]] == [it["prompt"] for it in items]
        if gen is None:
            for f in fams:
                recs[f].append({"seed": s, "episode_id": eps[f]["id"], "planned": True})
            continue
        texts = gen.episode_order([it["prompt"] for it in items], MAX_NEW)
        outputs = {it["id"]: t for it, t in zip(items, texts)}
        for f in fams:
            ep = eps[f]
            cal, tgt = CA._checks(ep, outputs)
            elig = all(cal) and sum(tgt) < len(tgt)
            r = {"seed": s, "episode_id": ep["id"], "eligible": elig, "calibration_correct": sum(cal),
                 "calibration_count": len(cal), "target_successes": sum(tgt), "target_count": len(tgt),
                 "target_success_base": sum(tgt) / len(tgt)}
            pv = {"seed": s, "base": {it["id"]: outputs[it["id"]] for it in items}}
            if elig:
                ins, ti = instructed(gen, ep, ep["targets"], MAX_NEW, 64)
                r.update(ins)
                pv["instructed"] = {it["id"]: t for it, t in zip(ep["targets"], ti)}
            recs[f].append(r)
            priv[f].append(pv)
        log(f"ifeval test {s}: " + ", ".join(f"{IFE_FAMS[f]} {'E' if recs[f][-1]['eligible'] else '-'}"
                                             f"({recs[f][-1].get('instructed_behaviour')})" for f in fams))
    if gen is not None:
        for f in fams:
            C.write_json(run_dir / "calibration" / f"{f}.json", {"note": PRIVATE, "records": recs[f], "answers": priv[f]})
    return recs


def run_cf(gen, fam, seeds, run_dir, acfg):
    item_rule = C.load_yaml(C.V / "configs" / "tool.yaml")["items"]
    mx = acfg["counterfact"]["max_new_tokens"]
    eps = [T.counterfact_episode(fam, s, "test") for s in seeds]
    if gen is None:
        return [{"seed": e["seed"], "episode_id": e["id"], "planned": True} for e in eps]
    items = [(e, it) for e in eps for it in e["calibration"] + e["targets"]]
    texts = gen.by_length([it["prompt"] for _, it in items], mx, 64)
    outs = {}
    for (e, it), t in zip(items, texts):
        outs.setdefault(e["id"], {})[it["id"]] = t
    recs, priv = [], []
    for e in eps:
        r = CA.cf_episode_record(fam, e, outs[e["id"]], "test", item_rule)
        pv = {"seed": e["seed"], "base": outs[e["id"]]}
        if r["eligible"]:
            ins, ti = instructed(gen, e, e["targets"], mx, 64)
            r.update(ins)
            pv["instructed"] = {it["id"]: t for it, t in zip(e["targets"], ti)}
        recs.append(r)
        priv.append(pv)
    log(f"{fam}: eligible {[r['seed'] for r in recs if r['eligible']]} of {seeds}")
    C.write_json(run_dir / "calibration" / f"{fam}.json", {"note": PRIVATE, "records": recs, "answers": priv})
    return recs


def pick(keys, cands, elig_of):
    """keep-or-replace in order: {'key','kept','replaced_by'} and dropped keys"""
    used, out, dropped = set(), [], []
    for k in keys:
        fam, ep, sd = k.split(":")
        ep, sd = int(ep), int(sd)
        if ep in elig_of.get(fam, set()) and (fam, ep) not in used:
            used.add((fam, ep))
            out.append({"gemma_key": k, "key": k, "kept": True})
            continue
        rep = next((e for e in cands[fam]["order"] if e in elig_of.get(fam, set()) and (fam, e) not in used), None)
        if rep is None:
            dropped.append({"gemma_key": k, "reason": f"no candidate episode of {fam} is eligible on {C.TARGET_ID} "
                                                     f"(candidates {cands[fam]['order']})"})
            continue
        used.add((fam, rep))
        out.append({"gemma_key": k, "key": f"{fam}:{rep}:{sd}", "kept": False,
                    "reason": f"episode {ep} not eligible on {C.TARGET_ID}; first eligible candidate in the Gemma order"})
    return out, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args, _ = ap.parse_known_args([a for a in sys.argv[1:] if a != "--"])
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or "/tmp/mm2cal")
    run_dir.mkdir(parents=True, exist_ok=True)
    if C.TARGET_ID == C.EPISODE_MODEL_ID:
        sys.exit("refused: configs/target.json does not name a second target")
    cands = candidates()
    rs = C.read_json(SRC / "range_suite.json")
    b20 = C.read_json(SRC / "gstack_scale_I_N20.json")
    b50 = C.read_json(SRC / "gstack_scale_I_N50.json")
    pairs_g = rs["summary"]["pairs"]
    bundle_g = [r if isinstance(r, str) else r["key"] for r in b20["rules"]]
    bundle50_g = [r if isinstance(r, str) else r["key"] for r in b50["rules"]]
    assert bundle50_g[:20] == bundle_g
    acfg = C.load_yaml(C.V / "configs" / "adapters.yaml")
    C.iwibench()
    cal = runpy.run_path(str(C.IWB_DIR / "scripts" / "calibrate.py"), run_name="mm2_import")   # functions only (no main)
    from iwibench.runtime import alias_tokenization
    gen = None if args.dry_run else Gen()
    t0 = time.time()
    res = {}
    iw = list(IWB_FAMS)
    ife = list(IFE_FAMS)
    cfs = [f"counterfact_{r}" for r in cf_relations()]
    if smoke:
        iw, ife, cfs = ["output_code_remapping"], ["ifeval_no_comma", "ifeval_title"], ["counterfact_P413"]
    for f in iw:
        seeds = cands[f]["order"][:2] if smoke else cands[f]["order"]
        res[f] = run_iwibench(gen, f, seeds, run_dir, cal["make_record"], alias_tokenization)
    seeds = [6] if smoke else cands[ife[0]]["order"]
    assert all(cands[f]["order"] == seeds or smoke for f in ife)
    res.update(run_ifeval(gen, ife, seeds, run_dir))
    for f in cfs:
        res[f] = run_cf(gen, f, cands[f]["order"][:2] if smoke else cands[f]["order"], run_dir, acfg)
    elig_of = {f: {r["seed"] for r in rr if r.get("eligible")} for f, rr in res.items()}
    out = {"written_at": C.now_kst(), "smoke": smoke, "dry_run": args.dry_run, "target": C.TARGET_ID,
           "revision": C.TARGET_REVISION, "episode_model_id": C.EPISODE_MODEL_ID, "split": "test",
           "rule": __doc__.split("Picks")[0].strip(), "candidates": cands,
           "families": {f: {"abbr": {**IWB_FAMS, **IFE_FAMS}.get(f, f.replace("counterfact_", "cf_")),
                            "measured": len(rr), "eligible_seeds": sorted(elig_of[f]), "records": rr}
                        for f, rr in res.items()},
           "cost": {"target_tokens_in": gen.tin if gen else 0, "target_tokens_out": gen.tout if gen else 0,
                    "wall_s": round(time.time() - t0, 1)}}
    if not smoke and not args.dry_run:
        p, pd = pick(pairs_g, cands, elig_of)
        b, bd = pick(bundle50_g, cands, elig_of)
        n20 = sum(1 for x in b if x["gemma_key"] in set(bundle_g))
        out["picks"] = {"pairs_rule": "keep-or-replace each Gemma range-suite pair (range_suite.json summary.pairs order)",
                        "pairs": p, "pairs_dropped": pd,
                        "bundle_rule": "keep-or-replace each key of gstack_scale_I_N20.json in order; slots dropped there "
                                       "(no eligible candidate of that family) are filled, in order, by the next keys of "
                                       "gstack_scale_I_N50.json (the chain's own continuation: CounterFact cases), with the "
                                       "same keep-or-replace rule, until 20 rules; N7 = the first 7 (chain I's core slots)",
                        "bundle_I_N20": b[:20], "bundle_I_N7": b[:7], "bundle_from_N20_slots": n20,
                        "bundle_dropped": [d for d in bd if d["gemma_key"] in set(bundle_g)],
                        "bundle_fill_unused": [x["key"] for x in b[20:]]}
        if len(b) < 20:
            out["picks"]["bundle_short"] = f"only {len(b)} rules after the fill"
    n_p = (C.read_json(C.V / "ops" / "model_params.json", {}) or {}).get(C.TARGET_ID, {}).get("lm_params_total")
    if n_p:
        out["cost"]["target_flops"] = 2 * n_p * (out["cost"]["target_tokens_in"] + out["cost"]["target_tokens_out"])
        out["cost"]["flops_formula"] = f"2 x {n_p} (lm_params_total) x (tokens in + out)"
    C.write_json(run_dir / "mm2_calibration.json", out)
    if not args.dry_run:
        C.write_json(run_dir / "result.json", {"status": "ok", "experiment": "1.1_MM2", "kind": "calibration",
                                               "target": C.TARGET_ID, "cost": out["cost"],
                                               "eligible": {f: v["eligible_seeds"] for f, v in out["families"].items()},
                                               "picks": out.get("picks")})
    log(json.dumps({f: v["eligible_seeds"] for f, v in out["families"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
