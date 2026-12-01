#!/usr/bin/env python3
"""Plan of the widened CounterFact same-relation comparison (builder F, 12-01; data only: no model, no GPU, no launch).

f841edd compared four settings of diag_opt_adapters (lam 1, training seed 0, teacher 'ans', training questions eb) on
four relations (P17, P19, P103, P176), one development episode each: base, --keep-end, --nearby-neg 16, both. Ten nearby
controls and six targets are too few. This script picks, by a rule fixed before any run, more relations and episodes of
the pre-registered list and writes the job list for three settings (ke, nnke, base).

Rule:
  1. Relations: the CounterFact families of 1.0/prereg/episodes_adapters.json minus the four already run (EXCLUDE),
     relation ids sorted by their number, then ordered by numpy default_rng(ORDER_SEED = 0).permutation.
  2. An episode qualifies when
     (a) it is in the family's selection list (the eligible development episodes);
     (b) the calibration record the list was merged from (--calibration: <run>/calibration/counterfact_<rel>.development
         [.counts].json) shows the original model correct on at least one nearby control of the episode's development
         half (the half the diagnostic scores; otherwise a spill onto nearby subjects cannot be seen): the record's
         per-item answers re-checked with tasks.check_item (the scorer the reward uses). The same recount over all the
         episode's nearby controls must equal the record's own nearby_base_correct, and the counts file's sha256 must be
         the one in the merge manifest (--merge-manifest), else refused;
     (c) diag_opt_adapters builds it as case cf_<rel>_eb_ans@<seed> (selection check, subject = target_true refused),
         its eb training questions are not empty and overlap no dev/test item (0), and its NN nearby negatives for
         training seed 0 can be chosen with overlap 0 with the scored items (nearby_negatives) and none equals a
         training question.
  3. Per relation the first N_EP qualifying episodes in selection-list order; a relation with fewer is skipped (reason
     recorded).
  4. The order of step 1 is walked until N_REL relations are taken.
Jobs: one per (setting, relation) with both episodes (keys cf_<rel>_eb_ans@<seed>; settings ARMS), each --lam 1.
Output: counts, seeds and ids only (no item text leaves the calibration record), JSON to stdout and --out.
  CUDA_VISIBLE_DEVICES= HF_HOME=/data/daehan/hf_home python 1.0/tools/plan_cf_wide.py \
      --calibration <cf dev calibration run>/calibration --merge-manifest <merge run>/merge_manifest.json [--out f]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                             # noqa: E402
import diag_opt_adapters as D                                                  # noqa: E402
import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

EXCLUDE = ("P17", "P19", "P103", "P176")          # run in f841edd
ORDER_SEED, N_REL, N_EP, NN, TRAIN_SEED = 0, 8, 2, 16, 0
ARMS = {"ke": ["--keep-end"], "nnke": ["--nearby-neg", str(NN), "--keep-end"], "base": []}
CASE = "cf_{rel}_eb_ans@{seed}"
RUN_ID = "1.0_A_diag_opt_adapters_cfw_{rel}_{arm}"
JOB = ("CS103_DEVICES=<GPU UUID> scripts/cs103.sh launch10 --run-id {rid}_g<card> --job 1.0/tools/diag_opt_adapters.py "
       "--config 1.0/configs/1_0_A.yaml --experiment 1.0_A --kind check --gpus <GPU UUID> -- --lam 1{flags} --cases {cases}")
# measured on cs103 (RTX PRO 6000, 96 GiB) in f841edd's runs, one case per job: cfnn_P17_nn16ke 111 s job / 93.4 s case /
# 28.79 GiB case_max_reserved; cfnn_P103_ke 105 s job / 88.5 s case / 28.35 GiB
MEASURED = {"case_seconds": [88.5, 93.4], "job_seconds_one_case": [105, 111], "case_max_reserved_gib": [28.35, 28.79]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel_num(rel):
    return int(rel[1:])


def record_counts(task, rec_ep, answers):
    """original-model nearby successes of one episode from the calibration record: dev half, all; and the record's own"""
    def ok(items):
        return [bool(T.check_item(it, answers[it["id"]])["success"]) for it in items]
    dev, test = task.dev["nearby_controls"], task.test["nearby_controls"]
    d, t = ok(dev), ok(test)
    return {"dev_nearby": len(dev), "dev_nearby_original_correct": sum(d), "test_nearby": len(test),
            "all_nearby_original_correct": sum(d) + sum(t), "record_nearby_base_correct": rec_ep.get("nearby_base_correct"),
            "record_nearby_count": rec_ep.get("nearby_count")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True, help="the CounterFact development calibration run's calibration/ dir")
    ap.add_argument("--merge-manifest", required=True, help="merge_manifest.json of the merge that wrote the prereg list")
    ap.add_argument("--out")
    args = ap.parse_args()
    acfg = C.load_yaml(C.V / "configs" / "1_0_A.yaml")
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    prereg_path = C.V / "prereg" / "episodes_adapters.json"
    prereg = C.read_json(prereg_path)
    cal = Path(args.calibration)
    merged = {Path(f["file"]).name: f["sha256"] for f in C.read_json(args.merge_manifest)["files"]}
    rels = sorted((f[len("counterfact_"):] for f in prereg["families"] if f.startswith("counterfact_")), key=rel_num)
    cand = [r for r in rels if r not in EXCLUDE]
    order = [cand[i] for i in np.random.default_rng(ORDER_SEED).permutation(len(cand)).tolist()]
    out = {"prereg_sha256": sha(prereg_path), "prereg_written_at": prereg.get("written_at"),
           "merge_manifest_sha256": sha(args.merge_manifest), "calibration_dir": str(cal),
           "rule": __doc__.split("Rule:")[1].split("Jobs:")[0].strip(),
           "excluded": list(EXCLUDE), "relations_in_prereg": rels, "order": order, "considered": [], "taken": [],
           "skipped": []}
    for rel in order:
        if len(out["taken"]) == N_REL:
            break
        fam = f"counterfact_{rel}"
        cf, pf = cal / f"{fam}.development.counts.json", cal / f"{fam}.development.json"
        if merged.get(cf.name) != sha(cf):
            raise SystemExit(f"refused: {cf.name} sha256 is not the merged one ({merged.get(cf.name)})")
        counts, priv = C.read_json(cf), C.read_json(pf)
        if priv.get("eligible_seeds") != counts.get("eligible_seeds"):
            raise SystemExit(f"refused: {pf.name} and {cf.name} differ in eligible_seeds")
        by_seed = {e["seed"]: e for e in counts["episodes"]}
        ans = {a["seed"]: a for a in priv["answers"]}
        sel = D.selection_seeds(fam)
        if sel != counts["eligible_seeds"][:len(sel)]:
            raise SystemExit(f"refused: {fam} selection {sel} is not the record's eligible seeds {counts['eligible_seeds']}")
        rows = []
        for s in sel:
            key = CASE.format(rel=rel, seed=s)
            row = {"seed": s, "case": key, "reasons": []}
            try:
                assert D.case_seed(key) == s
                task = D.make_task(tcfg, key)
            except (ValueError, KeyError) as e:
                row["reasons"].append(f"refused by diag_opt_adapters: {e}")
                rows.append(row)
                continue
            row["task_id"] = task.task_id
            row["dev_targets"] = len(task.dev[task.target_group])
            row.update(record_counts(task, by_seed[s], ans[s]["nearby"]))
            if row["all_nearby_original_correct"] != row["record_nearby_base_correct"]:
                raise SystemExit(f"refused: {task.task_id} recount {row['all_nearby_original_correct']} != record "
                                 f"{row['record_nearby_base_correct']}")
            if row["dev_nearby_original_correct"] == 0:
                row["reasons"].append("original model correct on 0 dev-half nearby controls in the calibration record")
            kept, dropped = D.eb_prompts(task)
            row["eb_positives"], row["eb_dropped"] = len(kept), len(dropped)
            row["eb_overlap"] = D.overlap_count(kept, task)
            if not kept or row["eb_overlap"]:
                row["reasons"].append(f"eb questions {len(kept)}, overlap {row['eb_overlap']}")
            try:
                nn = D.nearby_negatives(task, NN, TRAIN_SEED)
                pq = {D._np(q) for q in kept}
                row["nn_overlap_total"] = nn["overlap"]["total"]
                row["nn_positive_overlap"] = sum(D._np(x["prompt"]) in pq for x in nn["selected"])
                row["nn_same_target_true"], row["nn_other_target_true"] = nn["same_target_true"], nn["other_target_true"]
                row["nn_test_episodes_checked"] = len(nn["overlap"]["test_episodes_checked"])
                if row["nn_positive_overlap"]:
                    row["reasons"].append(f"{row['nn_positive_overlap']} nearby negatives equal a training question")
            except (ValueError, KeyError, AssertionError) as e:
                row["reasons"].append(f"nearby negatives: {e}")
            row["qualifies"] = not row["reasons"]
            rows.append(row)
        took = [r["seed"] for r in rows if r.get("qualifies")][:N_EP]
        entry = {"relation": rel, "family": fam, "relation_name": D.REL_NAMES.get(rel), "selection": sel,
                 "episodes": rows, "taken_seeds": took}
        out["considered"].append(entry)
        if len(took) < N_EP:
            out["skipped"].append({"relation": rel, "qualifying": took,
                                   "why": f"{len(took)} qualifying episodes < {N_EP}"})
        else:
            out["taken"].append({"relation": rel, "seeds": took})
    if len(out["taken"]) < N_REL:
        raise SystemExit(f"refused: only {len(out['taken'])} relations qualify")
    jobs = []
    for arm, flags in ARMS.items():
        for t in out["taken"]:
            cases = ",".join(CASE.format(rel=t["relation"], seed=s) for s in t["seeds"])
            rid = RUN_ID.format(rel=t["relation"], arm=arm)
            jobs.append({"run_id": rid, "arm": arm, "relation": t["relation"], "flags": flags, "cases": cases,
                         "job_args": ["--lam", "1", *flags, "--cases", cases],
                         "command": JOB.format(rid=rid, flags="".join(" " + f for f in flags), cases=cases)})
    out["jobs"] = jobs
    n_cases = sum(len(j["cases"].split(",")) for j in jobs)
    load = MEASURED["job_seconds_one_case"][1] - MEASURED["case_seconds"][0]
    taken = {(t["relation"], s) for t in out["taken"] for s in t["seeds"]}
    rows = [r for e in out["considered"] for r in e["episodes"] if (e["relation"], r["seed"]) in taken]
    out["estimate"] = {
        "jobs": len(jobs), "cases": n_cases, "episodes": len(rows),
        "dev_targets": sum(r["dev_targets"] for r in rows),
        "dev_nearby_controls": sum(r["dev_nearby"] for r in rows),
        "dev_nearby_original_correct_in_record": sum(r["dev_nearby_original_correct"] for r in rows),
        "measured": MEASURED,
        "job_minutes_from_measured": round((load + N_EP * MEASURED["case_seconds"][1]) / 60, 1),
        "gpu_hours_from_measured": round(len(jobs) * (load + N_EP * MEASURED["case_seconds"][1]) / 3600, 2),
        "gpu_hours_at_2_to_4_min_per_case": [round(n_cases * 2 / 60, 2), round(n_cases * 4 / 60, 2)],
        "peak_memory_gib_per_job": 31,
        "note": "one process per job; cases run one after another in the job, so the peak is one case's (~29 GiB "
                "measured, 31 GiB planned); the process cap is min(0.5, 48 GiB / card) = 48 GiB on a 96 GiB card"}
    txt = json.dumps(out, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
