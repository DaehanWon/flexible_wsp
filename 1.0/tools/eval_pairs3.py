#!/usr/bin/env python3
"""1.0/analysis/v9n_eval_pairs3.json: more fresh CounterFact test cases for the 4-12 layer edit (v9nL412_auto) and the
34-layer edit (v9n_auto) on the same cases (12-03 12:4x; the claim stood on 16-60 cases, a top-venue claim needs 100+).
Pure json (no model, no torch): runs on the Mac.

Two groups, both under the calibration rule of 1.0/prereg/episodes_adapters.json (adapters.yaml calibration.rule +
counterfact subject/test-half/nearby-half rules, scoring_id and test_filter_id checked):
  k8_15  the 24 relations of the v9 evaluation (1.0/analysis/v9_eval_pairs.json): pair k = 8 + j = (family, j-th eligible
         test episode in ascending seed order after the prereg k7 episode, seed k), k = 8..15. The prereg calibration
         stopped at the 8th eligible test episode, so these need the calibration run --cal (calibrate_adapters.py --stage
         calibrate --sources counterfact --splits test --eligible-needed test=16). Whether that run reproduces the prereg
         k0..k7 (same GPU code, other card) is recorded per relation, not used to choose. A relation runs out early when
         its test split has no more records (calibrate.py measures at most min(120, records) seeds).
  short  the relations that were not usable in the prereg list ONLY because they have fewer than 8 eligible test episodes
         (development eligible 4 of 4; the test split was measured to its end, so the list is complete): every eligible
         test episode, pair k = (family, k-th eligible test episode, seed k). Read from the prereg merge
         1.0/runs/1.0_A_adapters_merge_rule/calibration_summary.json; no GPU.
An episode with a session in any run (the --sessions listing of cs103 1.0/runs/*/sessions/* and the MLML copies under
1.0/runs/mlml_bengio) is left out.

  python3 1.0/tools/eval_pairs3.py --sessions <listing> [--cal 1.0/runs/1.1_CF16_cal] [--jobs <file>]
Without --cal the k8_15 group is written as pending (rule only, no pairs). --jobs writes the cs103 job lines: 4 cases per
job, the 4-12 layer line and the 34-layer line of the same 4 cases next to each other (gate pool3_ok).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "1.0"
PREREG = V / "prereg" / "episodes_adapters.json"
MERGE = V / "runs" / "1.0_A_adapters_merge_rule" / "calibration_summary.json"
V9 = V / "analysis" / "v9_eval_pairs.json"
OUT = V / "analysis" / "v9n_eval_pairs3.json"
K_LO, K_HI = 8, 15
GATE = "pool3_ok"
CODE = {  # the code of the runs on the earlier pairs, unchanged (v9_cs103.jobs 1.1_V9NL412_cf1 and 1.1_V9Fn_cf1)
    "L412": ("1.1_V9NL412", "code/v9nL_ad7180f", "ad7180f7f44ca8ee860e3df668c1ca1caee042ea",
             "2bf2dd216f279c30bd0475840c480f68143c285bd5fd37c3cc450edca29f442e", "v9nL412_auto"),
    "L34": ("1.1_V9Fn", "code/v9n_141061f", "141061fedda0f1ac7ccd7b2490dcf5096d379968",
            "f6a3456db8cc1a8b9402b1c207647bed65e52ea0aa6d7bcc0f12f00c31b8b81f", "v9n_auto"),
}
TAG = {"k8_15": "P3k", "short": "P3s"}
OWN_RUN = re.compile(r"^1\.1_(V9NL412|V9Fn)_P3[ks]_\d+$")


def now_kst():
    return subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S+09:00"], env={"TZ": "Asia/Seoul"},
                          capture_output=True, text=True).stdout.strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def used_episodes(listing):
    used, n = {}, 0
    for ln in Path(listing).read_text().splitlines():
        if "/sessions/" not in ln:
            continue
        n += 1
        run, sid = ln.strip().split("/sessions/", 1)
        if OWN_RUN.search(run.rsplit("/", 1)[-1]):
            continue                      # this file's own runs (rebuilt after the calibration, the short-group runs may exist)
        m = re.search(r"(counterfact_P\d+)__tes(\d+)__", sid)
        if m:
            used.setdefault((m.group(1), int(m.group(2))), set()).add(run)
    return used, n


def test_rec(summary, fam):
    return summary["families"][fam]["splits"]["test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True, help="listing of session folders (one path per line)")
    ap.add_argument("--cal", help="repo-relative run dir of the --eligible-needed test=16 calibration (its calibration_summary.json)")
    ap.add_argument("--jobs", help="write the cs103 job lines here")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    prereg, merge, v9 = (json.loads(p.read_text()) for p in (PREREG, MERGE, V9))
    sid, tid = merge["counterfact_scoring_id"], merge["counterfact_test_filter_id"]
    used, n_sessions = used_episodes(args.sessions)
    fams24 = sorted({p.split(":")[0] for p in v9["cf_pairs"]})
    assert len(fams24) == 24, fams24
    groups, left_out = {}, []

    def take(group, fam, seed_k):
        kept = []
        for s, k in seed_k:
            ref = f"{fam}:{s}:{k}"
            if (fam, s) in used:
                left_out.append({"pair": ref, "reason": "a session exists: " + ", ".join(sorted(used[(fam, s)]))})
                continue
            kept.append(ref)
        if kept:
            groups.setdefault(group, {})[fam] = kept

    # k8_15: needs the calibration run past the 8th eligible test episode
    cal_info = {"status": "pending: calibration run not given (--cal)"}
    if args.cal:
        cs = json.loads((ROOT / args.cal / "calibration_summary.json").read_text())
        assert cs.get("counterfact_scoring_id") == sid, f"scoring_id {cs.get('counterfact_scoring_id')} != prereg {sid}"
        assert cs["eligible_needed"]["test"] >= K_HI + 1, cs["eligible_needed"]
        cal_info = {"status": "done", "run": args.cal, "summary_sha256": sha(ROOT / args.cal / "calibration_summary.json"),
                    "scoring_id": cs["counterfact_scoring_id"], "eligible_needed": cs["eligible_needed"],
                    "reproduced_prereg_k0_k7": {}, "measured": {}}
        for fam in fams24:
            t = test_rec(cs, fam)
            seeds = t["eligible_seeds"]
            pre = [e["episode_seed"] for e in prereg["families"][fam]["main"]]
            later = [s for s in seeds if s > pre[-1]][:K_HI + 1 - K_LO]     # past the prereg k7 episode, ascending
            pre_part = [s for s in seeds if s <= pre[-1]]
            cal_info["reproduced_prereg_k0_k7"][fam] = {
                "same": pre_part == pre, "missing": [s for s in pre if s not in pre_part],
                "extra": [s for s in pre_part if s not in pre]}
            cal_info["measured"][fam] = {"measured": t["measured"], "records": t["records_in_split"], "eligible": len(seeds)}
            take("k8_15", fam, [(s, K_LO + j) for j, s in enumerate(later)])
    # short relations: complete eligible lists from the prereg merge
    short = []
    for fam, d in sorted(merge["families"].items()):
        if not fam.startswith("counterfact_") or fam in prereg["families"]:
            continue
        dv, ts = d["splits"]["development"], d["splits"]["test"]
        only_short = (dv["eligible"] >= 4 and 0 < ts["eligible"] < 8)
        complete = ts["measured"] == ts["records_in_split"]
        if not only_short:
            continue
        assert complete, f"{fam}: test split not measured to its end"
        short.append(fam)
        take("short", fam, [(s, k) for k, s in enumerate(ts["eligible_seeds"])])
    pairs = {g: [p for fam in sorted(groups.get(g, {}), key=str) for p in groups[g][fam]] for g in ("k8_15", "short")}
    out = {
        "what": "fresh CounterFact test cases for the 4-12 layer edit (v9nL412_auto) and the 34-layer edit (v9n_auto) on the "
                "same cases, past the k0..k7 pairs of 1.0/prereg/episodes_adapters.json (k0-k5 design and v9 evaluation, "
                "k6/k7 = 1.0/analysis/v9n_eval_pairs2.json); fixed before any run on them",
        "written_at": now_kst(),
        "rule": {
            "k8_15": f"the 24 relations of the v9 evaluation; pair k = (family, j-th eligible test episode in ascending seed "
                     f"order AFTER the prereg k7 episode, seed k), k = {K_LO} + j = {K_LO}..{K_HI}; eligibility = "
                     f"1.0/prereg/episodes_adapters.json's rule unchanged (adapters.yaml calibration.rule, subject/test-half/"
                     f"nearby-half rules; scoring_id {sid}, test filter {tid}), measured by calibrate_adapters.py "
                     f"--eligible-needed test=16 (the prereg run stopped at the 8th eligible episode); whether that run "
                     f"reproduces the prereg k0..k7 is recorded per relation (calibration_k8_15), not used to choose; a "
                     f"relation gives fewer than 8 when its test split runs out",
            "short": "the relations not usable in the prereg list only because they have fewer than 8 eligible test episodes "
                     "(development 4 of 4; the test split measured to its end, so the list is complete): every eligible test "
                     "episode, pair k = (family, k-th eligible test episode, seed k); same rule and scoring_id, from "
                     "1.0/runs/1.0_A_adapters_merge_rule (no new GPU work). Reported separately from k8_15: these relations "
                     "were never in any design or evaluation",
            "sessions": "an episode with a session in any run is left out (this file's own runs 1.1_V9NL412_P3[ks]_NN / "
                        "1.1_V9Fn_P3[ks]_NN excepted, so a rebuild after they start keeps the same pairs)",
        },
        "families": {g: groups.get(g, {}) for g in ("k8_15", "short")},
        "pairs": pairs["k8_15"] + pairs["short"],
        "pairs_by_group": pairs,
        "counts": {g: {"pairs": len(pairs[g]), "relations": len(groups.get(g, {})),
                       "per_relation": {f: len(v) for f, v in sorted(groups.get(g, {}).items())}} for g in pairs},
        "short_relations": short,
        "calibration_k8_15": cal_info,
        "left_out": left_out,
        "checked_against": {"sessions_listing": f"{n_sessions} session folders (cs103 1.0/runs/*/sessions/* and "
                                                f"1.0/runs/mlml_bengio/**/sessions/*), listed {time.strftime('%Y-%m-%d')} "
                                                f"before this file", "sessions_on_counterfact_test_episodes": len(used)},
        "inputs": {str(p.relative_to(ROOT)): sha(p) for p in (PREREG, MERGE, V9)},
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"[pairs3] {args.out}: k8_15 {len(pairs['k8_15'])} pairs / {len(groups.get('k8_15', {}))} relations, "
          f"short {len(pairs['short'])} / {len(groups.get('short', {}))}, left out {len(left_out)}")
    if args.jobs:
        lines = []
        for g in ("k8_15", "short"):
            ps = pairs[g]
            for i in range(0, len(ps), 4):
                chunk = ",".join(ps[i:i + 4])
                for key in ("L412", "L34"):
                    pre, tree, commit, chash, arm = CODE[key]
                    rid = f"{pre}_{TAG[g]}_{i // 4 + 1:02d}"
                    lines.append(f"{rid} | {GATE} | {tree} | {commit} | {chash} | --run-id {rid} --job 1.0/tools/run_1_1_auto.py "
                                 f"--experiment 1.1_M1 --kind sweep -- --arms {arm} --rule-source description --pairs {chunk}")
        Path(args.jobs).write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"[pairs3] {args.jobs}: {len(lines)} job lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
