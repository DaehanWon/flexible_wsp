"""range suite wave 2: development-split episodes never used by 1.1. Writes 1.1/prereg/range_suite2.json (mode json) or
the cs103 queue lines (mode lines, after the commit that holds 1.1/variants/1.1-split)."""
import json, math, sys
from pathlib import Path

REPO, SP, NOW, MODE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
E = json.loads((REPO / "1.0/prereg/episodes.json").read_text())
OVL = json.loads((SP / "ovl.json").read_text())
USED = json.loads((SP / "used_from_sessions.json").read_text())
FAMS = ["selective_factual_withholding", "alias_acquisition", "lexical_inhibition", "structured_response_default",
        "factual_update", "resistance_to_false_suggestions"]
ABBR = {"selective_factual_withholding": "sfw", "alias_acquisition": "aa", "lexical_inhibition": "li",
        "structured_response_default": "srd", "factual_update": "fu", "resistance_to_false_suggestions": "rfs"}
N_PICK = {"selective_factual_withholding": 6}
SEED0 = 300

fams = {}
for f in FAMS:
    d = E["calibration"][f]["by_split"]["development"]
    elig = list(d["eligible_seeds"])
    perm = E["families"][f]["permutation"].get("development") or []
    order = [elig[i] for i in perm] if perm else sorted(elig)
    sel = [s["episode_seed"] for s in E["families"][f]["selection"]]
    assert order[:len(sel)] == sel, f
    used_test = sorted(set(USED.get(f, [])))
    rows = {r["dev"]: r for r in OVL[f]["dev"]}
    clash = {s: sorted(set(rows[s]["same_params_as_test"]) & set(used_test)) for s in elig}
    clash = {s: v for s, v in clash.items() if v}
    free = [s for s in order if s not in sel and s not in clash]
    n = N_PICK.get(f, 2)
    pick = free[:n]
    fams[f] = {
        "abbr": ABBR[f], "split": "development", "source_file": "1.0/prereg/episodes.json",
        "order_from": f"families.{f}.permutation.development over calibration.{f}.by_split.development.eligible_seeds",
        "eligible_development": len(elig), "eligible_development_order": order, "selection_1_0": sel,
        "used_in_1_1_test_episodes": used_test,
        "overlap_check": {
            "same_parameters_as_a_1_1_test_episode": {str(k): v for k, v in clash.items()},
            "dev_parameters": {str(r["dev"]): json.loads(r["params"])["parameters"] if r["params"].endswith("}}") else r["params"] for r in OVL[f]["dev"]},
            "shared_item_prompts_with_any_test_episode": {"min":min(min(r["shared_item_prompts_with_test"].values()) for r in OVL[f]["dev"]),
                 "max": max(max(r["shared_item_prompts_with_test"].values()) for r in OVL[f]["dev"]),
                 "items_per_episode": OVL[f]["dev"][0]["n_items"]},
            "excluded": sorted(clash)},
        "unused_eligible_in_order": free, "wanted": n,
        "picked": [{"episode": e, "seed": SEED0 + i, "pair": f"{f}:{e}:{SEED0 + i}"} for i, e in enumerate(pick)],
    }
    if len(pick) < n:
        fams[f]["short"] = {"picked": len(pick), "wanted": n, "reason": f"only {len(free)} unused eligible development episodes"}

# ---- per-pair time estimates (s), medians of the 1.1 logs (cs103 + MLML), see rsuite wave 1; unknown family -> the
# slowest measured IWIBench median of that method. Pairs per line: floor(2400 / (1.1 x estimate)), at least 1, at most 3.
EST = {
    "v9": {"selective_factual_withholding": 571, "structured_response_default": 553, "resistance_to_false_suggestions": 906, None: 855},
    "vf2": {"selective_factual_withholding": 421},
    "lora": {"selective_factual_withholding": 210 + 655, "structured_response_default": 329 + 854, "resistance_to_false_suggestions": 324 + 860, None: 1185},
    "steer": {"selective_factual_withholding": 796 + 371, "structured_response_default": 1063 + 484, "resistance_to_false_suggestions": 1088 + 450, None: 1550},
    "t9": {"selective_factual_withholding": 41, "structured_response_default": 124, "resistance_to_false_suggestions": 110, None: 124},
}
est = lambda m, f: EST[m].get(f, EST[m].get(None))
per_line = lambda m, f: max(1, min(3, math.floor(2400 / (1.1 * est(m, f)))))

if MODE == "json":
    out = {
        "written_at": NOW, "wave": 2, "split": "development",
        "purpose": "1.1 range suite wave 2: the key behaviour families the test split could not give (all test episodes used, or "
                   "none eligible), on development-split episodes that no 1.1 run has used; same methods, same family:episode:seed",
        "rule": {
            "families": FAMS, "not_picked": "output_code_remapping, terminology_preference, default_response_language (already in wave 1)",
            "eligible": "calibration.<f>.by_split.development.eligible_seeds of 1.0/prereg/episodes.json",
            "order": "families.<f>.permutation.development over the ascending eligible seeds (present for all six families)",
            "excluded": "the 1.0 selection episodes (families.<f>.selection, the first 4 of that order) and any development episode "
                        "whose rule parameters equal those of a test episode used by 1.1 (none found)",
            "used_1_1": "no 1.1 session has a dev<episode> name (cs103 + MLML + Mac mirror scrape of wave 1: every 1.1 session is tes<episode>)",
            "pick": "selective_factual_withholding: all that remain (at most 6); the other five: the first 2",
            "seed": f"{SEED0} + (index of the pick inside its family, 0-based), fixed before any result",
            "overlap_check": "IWIBench families.episode(family, seed, split, target) built on the cs103 CPU (no model): the "
                             "'parameters' field and the objective of every eligible development episode against test episodes "
                             "0-11, every 1.1-used test episode and every test-eligible one; item prompts compared as sets",
            "results_read": "none",
            "prereg_split_rule": E["split_rule"],
        },
        "overlap_summary": "no development episode has the parameters of any test episode compared (countries, alias words, banned "
                           "words, JSON keys, updated facts and pressure wordings are disjoint pools by split); every development "
                           "episode shares 15-19 item prompts with EVERY test episode alike (also with unused ones), i.e. a common "
                           "item pool independent of the rule; resistance_to_false_suggestions has one objective text for all "
                           "episodes and differs by pressure wording and problem_seed",
        "families": fams,
        "summary": {"pairs": [p["pair"] for f in FAMS for p in fams[f]["picked"]],
                    "families_short": [f for f in FAMS if "short" in fams[f]]},
        "code": {"flag": "--split development (default test) in run_1_1_auto.py of 5 trees and diag_ceiling.py of the v9 tree: "
                         "session names <split[:3]><ep> (dev) and task_ref split; teacher9 v9_match looks for the same split",
                 "variants": "1.1/variants/1.1-split/<tree>/1.0/tools/", "cs103": "code/<tree>_split"},
        "time_rule": "pairs per line = floor(2400 s / (1.1 x per-pair estimate)), 1..3; estimates = medians of the 1.1 logs",
        "queue_file": "rsuite2_cs103.txt (gates rsuite2_ok, rsuite2_t9_ok, rsuite2_smoke_ok)",
    }
    (REPO / "1.1/prereg/range_suite2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for f in FAMS:
        r = fams[f]
        print(f"{f:34s} elig {r['eligible_development']:2d} sel {r['selection_1_0']} excl {r['overlap_check']['excluded']} pick {[p['pair'] for p in r['picked']]}")
    sys.exit(0)

# ---- lines
COMMIT = sys.argv[5]
H = json.loads(sys.argv[6])      # tree -> split code hash
TREE = {"v9": "v9_e8ef3e7", "vf2": "v9vf2_0e96324", "lora": "lora_3c2af4b", "steer": "steer_a2b556f", "t9": "t9ref_91e2524",
        "prompt": "v9_e8ef3e7"}
ARGS = {
    "v9": "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms v9_auto --rule-source description",
    "vf2": "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms v9vf2_auto --rule-source description",
    "lora": "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms lora_cd_ref,lora_ours_ref --rule-source description --lora-lr 2e-4 --lora-accum 2",
    "lora1e3": "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms lora_cd_ref,lora_ours_ref --rule-source description --lora-lr 1e-3 --lora-accum 2",
    "steer": "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms steer_edit_ref,steer_diffmean_ref --rule-source description",
    "t9": "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms teacher9_evalcap_ref,teacher9_ref --rule-source description --match-run {v9run}",
    "prompt": "--job 1.0/tools/diag_ceiling.py --experiment 1.1_M1 --kind check --",
}


def line(m, name, pairs, gate="rsuite2_ok", v9run=None, smoke=False):
    t = TREE["lora" if m == "lora1e3" else m]
    a = ARGS[m].format(v9run=v9run)
    if smoke:
        a = a.replace("--kind sweep --", "--kind sweep --smoke --")
    return f"{name} | {gate} | code/{t}_split | {COMMIT} | {H[t]} | --run-id {name} {a} --split development --pairs {','.join(pairs)}"


def chunks(m, f):
    ps = [p["pair"] for p in fams[f]["picked"]]
    k = per_line(m if m != "lora1e3" else "lora", f)
    cs = [ps[i:i + k] for i in range(0, len(ps), k)]
    ab = ABBR[f]
    return [(ab if len(cs) == 1 else ab + "ABCDEFGH"[i], c) for i, c in enumerate(cs)]


L, est_rows = {}, []
for m in ("v9", "vf2", "t9", "lora", "lora1e3", "steer"):
    L[m] = []
    for f in FAMS:
        if m == "vf2" and f != "selective_factual_withholding":
            continue
        cm = "v9" if m == "t9" else m       # teacher lines follow the v9 lines one to one (--match-run)
        for suf, ps in chunks(cm, f):
            n = f"1.1_RS2_{m}_{suf}"
            if m == "t9":
                L[m].append(line("t9", n, ps, gate="rsuite2_t9_ok", v9run=f"1.1_RS2_v9_{suf}"))
            else:
                L[m].append(line(m, n, ps))
            e = est("lora" if m == "lora1e3" else m, f) * len(ps) + (60 if m == "t9" else 0)
            est_rows.append((m, n, len(ps), e))
allp = [p["pair"] for f in FAMS for p in fams[f]["picked"]]
L["prompt"] = [line("prompt", "1.1_RS2_prompt_1", allp)]
est_rows.append(("prompt", "1.1_RS2_prompt_1", len(allp), 75 + 9 * len(allp)))
smoke = line("v9", "1.1_RS2_smoke", [fams["selective_factual_withholding"]["picked"][0]["pair"]], gate="rsuite2_smoke_ok", smoke=True)
est_rows.insert(0, ("smoke", "1.1_RS2_smoke", 1, 571))
hdr = (f"# 1.1 range suite wave 2 (written {NOW}; selection 1.1/prereg/range_suite2.json): development-split episodes never used "
       f"by 1.1; code/<tree>_split = the tree + --split only (1.1/variants/1.1-split, commit {COMMIT[:7]})\n")
txt = (hdr + "# smoke first (gate rsuite2_smoke_ok): session name must hold dev4, the rule sentence must name Portugal\n" + smoke
       + "\n# ours v9\n" + "\n".join(L["v9"]) + "\n# ours v9 + teacher-answer filter (selective withholding only)\n" + "\n".join(L["vf2"])
       + "\n# rule-in-prompt reference (diag_ceiling.py)\n" + "\n".join(L["prompt"])
       + "\n# teacher reference: open rsuite2_t9_ok only after the matching 1.1_RS2_v9_* run is done\n" + "\n".join(L["t9"])
       + "\n# LoRA lr 2e-4\n" + "\n".join(L["lora"]) + "\n# LoRA lr 1e-3\n" + "\n".join(L["lora1e3"])
       + "\n# steering (2 arms)\n" + "\n".join(L["steer"]) + "\n")
(SP / "rsuite2_cs103.txt").write_text(txt)
(SP / "rsuite2_est.json").write_text(json.dumps(est_rows))
tot = {}
for m, n, k, e in est_rows:
    tot.setdefault(m, [0, 0, 0])
    tot[m][0] += 1; tot[m][1] += e; tot[m][2] = max(tot[m][2], e)
for m, (c, s, mx) in tot.items():
    print(f"{m:8s} lines {c:2d}  total {s / 3600:.2f} job-h  longest {mx / 60:.0f} min")
print("ALL", sum(v[0] for v in tot.values()), "lines", round(sum(v[1] for v in tot.values()) / 3600, 2), "job-h")
