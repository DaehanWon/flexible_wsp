# factmerge build (local, no model): fm_scan.jsonl (cs103 scan of the 36 registered cases in both materials) ->
# 1.1/prereg/factmerge.json + 1.1/prereg/factmerge_b{1,2,3}_{l412,l34}.json, in the form of 1.0/prereg/mergescale_pool.json.
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SCAN, REPO, NOW = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
SEED, SIZE = 20261205, 12
PREREG = ("records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, '5. 다음 수(받아들임, 우선순위 올림): 4~12층 사실 편집으로 "
          "합치기' (12-03 12:2x, results 0 when registered)")
MATS = {"l412": {"layers": "4-12", "arm": "v9nL412_auto", "runs": "1.1_V9NL412_F1..F9 (code/v9nL_ad7180f)"},
        "l34": {"layers": "0-33 (all 34)", "arm": "v9n_auto", "runs": "1.1_V9Fn_cf1..cf9 (code/v9n_141061f)"}}

rows = [json.loads(x) for x in SCAN.read_text().splitlines() if x.strip()]
by = collections.defaultdict(dict)
for r in rows:
    by[(r["task"], r["episode"], r["seed"])][r["material"]] = r
assert len(by) == 36 and all(len(v) == 2 for v in by.values()), "scan does not hold 36 cases x 2 materials"


def usable(r):
    """the registered rule: status ok and edits.npz present (one rank-1 stack entry; 9 layers 4-12 / 34 layers 0-33)"""
    if r.get("problem"):
        return r["problem"]
    if r.get("status") != "ok":
        return f"status {r.get('status')!r}"
    if not r.get("edits_npz"):
        return "no edits.npz"
    want = (9, "4-12") if r["material"] == "l412" else (34, "0-33")
    if (r.get("n_layers"), r.get("layers")) != want:
        return f"edits.npz layers {r.get('layers')} ({r.get('n_layers')}) != {want[1]}"
    return None


common, excluded = [], []
for key in sorted(by, key=lambda k: (k[0], k[1])):               # relation order = load_sessions' (str task, int episode)
    reasons = {m: usable(by[key][m]) for m in MATS}
    if any(reasons.values()):
        excluded.append({"task": key[0], "episode": key[1], "seed": key[2],
                         "reason": {m: v for m, v in reasons.items() if v}, "dropped_from": "both materials"})
    else:
        common.append(key)
perm = np.random.default_rng(SEED).permutation(len(common)).tolist()
shuffled = [common[i] for i in perm]
bundles = [shuffled[i:i + SIZE] for i in range(0, len(shuffled), SIZE)]

# subjects: no two cases of one bundle may edit the same subject (rule text "complete prompts about <subject> such as")
subj_clash = []
for b, keys in enumerate(bundles, 1):
    for m in MATS:
        c = collections.Counter(by[k][m].get("subject") for k in keys)
        subj_clash += [f"b{b} {m}: {s} x{n}" for s, n in c.items() if n > 1 or s is None]
assert not subj_clash, subj_clash
same_rule = sum(1 for k in common if by[k]["l412"]["rule_text_sha256"] == by[k]["l34"]["rule_text_sha256"])

pool_files = {}
for b, keys in enumerate(bundles, 1):
    for m, info in MATS.items():
        sess = []
        for k in keys:
            r = by[k][m]
            sess.append({"entry": r["entry"], "kind": "fact", "task": r["task"], "episode": r["episode"],
                         "episode_id": r["episode_id"], "seed": r["seed"], "arm": r["arm"], "commit": r["commit"],
                         "layers": r["layers"], "dev_reward_final": r["dev_reward_final"],
                         "recorded_test_reward": r["recorded_test_reward"], "subject": r["subject"],
                         "rule_text_sha256": r["rule_text_sha256"], "edits_npz_sha256": r["edits_npz_sha256"]})
        obj = {"what": f"1.1 fact merging bundle b{b}, material {m} (stored rank-1 fact edits on layers {info['layers']}, arm "
                       f"{info['arm']}); regmean_check.py --scale --pool <this> --scale-n {len(keys)} merges every session "
                       f"(all fact rules: draw_bundles takes the seed's permutation of all {len(keys)}); fixed before any "
                       f"merge result",
               "prereg": PREREG, "selection": "1.1/prereg/factmerge.json",
               "built_from": f"cs103 1.0/runs/{info['runs']} sessions/*: result.json, manifest.json, edits.npz key names "
                             f"(read {NOW} KST)",
               "bundle": f"b{b}", "material": m, "layer_set": info["layers"], "arm": info["arm"],
               "counts": {"fact": len(sess)}, "n": len(sess), "excluded": [], "sessions": sess}
        name = f"factmerge_b{b}_{m}.json"
        txt = json.dumps(obj, ensure_ascii=False, indent=1) + "\n"
        (REPO / "1.1/prereg" / name).write_text(txt)
        pool_files[name] = hashlib.sha256(txt.encode()).hexdigest()

sel = {"what": "1.1 fact merging on layers 4-12 vs 34 layers: the registered case list, the shuffle and the bundles (fixed "
               "before any merge result)",
       "prereg": PREREG, "created_at": NOW,
       "question": "Do stored 4-12-layer fact edits (which leak less to neighbours) keep more of their solo effect when "
                   "merged without training by RegMean than the 34-layer edits of the SAME cases?",
       "registered_cases": "the 36 --pairs of the 1.1_V9NL412_F1..F9 job lines (task:episode:seed), each also run as "
                           "1.1_V9Fn_cf1..cf9 (34 layers, the same pairs)",
       "materials": MATS,
       "inclusion": "a case is used only when BOTH materials have status ok and edits.npz (one rank-1 entry; l412 on layers "
                    "4-12, l34 on 0-33); otherwise it is dropped from both (the same cases are compared)",
       "order_and_shuffle": f"usable cases sorted by (task string, episode) = relation order as load_sessions sorts, then "
                            f"numpy.random.default_rng({SEED}).permutation(n_cases); consecutive blocks of {SIZE} = "
                            f"bundles b1, b2, b3 (a short last bundle if fewer than 36)",
       "seed": SEED, "n_registered": 36, "n_used": len(common), "sorted_cases": [f"{t}:{e}:{s}" for t, e, s in common],
       "permutation": perm,
       "bundles": {f"b{b}": [{"case": f"{k[0]}:{k[1]}:{k[2]}", "episode_id": by[k]["l412"]["episode_id"],
                              "subject": by[k]["l412"]["subject"],
                              "l412": by[k]["l412"]["entry"], "l34": by[k]["l34"]["entry"]} for k in keys]
                   for b, keys in enumerate(bundles, 1)},
       "excluded": excluded,
       "checks": {"subject_clash_within_bundle": subj_clash, "rule_text_same_in_both_materials": f"{same_rule}/{len(common)}",
                  "f9_last_case_state_at_build": {m: {"status": by[("counterfact_P106", 50, 7)][m].get("status"),
                                                      "run_state": by[("counterfact_P106", 50, 7)][m].get("run_state")}
                                                  for m in MATS}},
       "pool_files_sha256": pool_files,
       "runs": {"smoke": "1.1_FMERGE_smoke (gate fmerge_smoke_ok): l412 pool of one bundle, --smoke --scale-n 3",
                "main": [f"1.1_FMERGE_b{b}_{m} (gate fmerge_ok)" for b in range(1, len(bundles) + 1) for m in MATS],
                "tool": "1.0/tools/regmean_check.py --scale, cs103 code/mergescale_04533e6 (04533e6, code hash 407b3360...), "
                        "no code change; args of 1.1_MSCALE_N32a with --scale-n <bundle size> and --pool <this bundle's "
                        "file> (absolute path on cs103: /data/daehan/Flexible_WSP/1.1/prereg/...)"},
       "reading": {"metric": "fact retention = RegMean-merged test reward / the same session's recorded solo test reward "
                             "(regmean_check test_row retention_test; None when the solo test reward is 0)",
                   "paired": "per bundle, the cases whose retention is defined in BOTH materials (matched by episode_id); "
                             "difference d = retention(l412) - retention(l34)",
                   "verdict": "4-12-layer merging keeps more facts if (1) the mean of d over all paired cases of the 3 "
                              "bundles is >= +0.15 AND (2) in >= 2 of the 3 bundles a one-sided sign test of d > 0 "
                              "(zero differences dropped) has p < 0.05",
                   "reported_beside": "general controls kept (RegMean rows, general_kept) per material and bundle, the "
                                      "tool's own per-material retention means, test reward differences, TIES / Task "
                                      "arithmetic rows (context only)"}}
(REPO / "1.1/prereg/factmerge.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({"n_used": len(common), "excluded": excluded, "bundle_sizes": [len(b) for b in bundles],
                  "perm": perm, "same_rule": same_rule, "pool_files": pool_files}, ensure_ascii=False))
for b, keys in enumerate(bundles, 1):
    f9 = [f"{k[0]}:{k[1]}" for k in keys if by[k]["l412"]["job"] == "1.1_V9NL412_F9"]
    print(f"b{b}: " + ", ".join(f"{k[0].replace('counterfact_', '')}:{k[1]}" for k in keys) + f"  | F9 cases {f9}")
