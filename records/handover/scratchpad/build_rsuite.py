"""builds 1.1/prereg/range_suite.json and the three queue-line files (scratchpad) mechanically from the prereg files and
the list of test episodes already used by any 1.1_* session (cs103 + MLML + Mac mirror, scraped once)."""
import json, sys, subprocess
from pathlib import Path

REPO = Path(sys.argv[1])
SP = Path(sys.argv[2])
NOW = sys.argv[3]
E = json.loads((REPO / "1.0/prereg/episodes.json").read_text())
A = json.loads((REPO / "1.0/prereg/episodes_adapters.json").read_text())
USED = json.loads((SP / "used_from_sessions.json").read_text())
SCRAPE = {k: sum(1 for l in (SP / f).read_text().splitlines() if "__tes" in l)
          for k, f in (("cs103", "cs103_sessions.txt"), ("mlml_bengio", "mlml_sessions.txt"), ("mac_mirror", "mac_sessions.txt"))}

IWI = ["alias_acquisition", "output_code_remapping", "lexical_inhibition", "terminology_preference",
       "default_response_language", "structured_response_default", "answer_length_control", "factual_update",
       "selective_factual_withholding", "resistance_to_false_suggestions"]
IFE = ["ifeval_end_checker", "ifeval_english_lowercase", "ifeval_json_format", "ifeval_keywords_existence",
       "ifeval_no_comma", "ifeval_quotation", "ifeval_response_language_de", "ifeval_title"]
ABBR = {"alias_acquisition": "aa", "output_code_remapping": "ocr", "lexical_inhibition": "li",
        "terminology_preference": "tp", "default_response_language": "drl", "structured_response_default": "srd",
        "answer_length_control": "alc", "factual_update": "fu", "selective_factual_withholding": "sfw",
        "resistance_to_false_suggestions": "rfs", "ifeval_end_checker": "iec", "ifeval_english_lowercase": "ilc",
        "ifeval_json_format": "ijs", "ifeval_keywords_existence": "ikw", "ifeval_no_comma": "inc",
        "ifeval_quotation": "iqt", "ifeval_response_language_de": "ide", "ifeval_title": "itl"}
N_PICK, SEED0 = 2, 100


def order_iwi(f):
    """the test split's eligible episodes in the prereg order: eligible_seeds (ascending) permuted by
    families.<f>.permutation.test (main = its first 8); answer_length_control is not in families (no eligible episode)"""
    t = E["calibration"][f]["by_split"]["test"]
    elig = list(t["eligible_seeds"])
    fam = E["families"].get(f)
    perm = (fam or {}).get("permutation", {}).get("test") or []
    if elig and sorted(perm) != list(range(len(elig))):
        raise SystemExit(f"{f}: permutation {perm} does not cover {len(elig)} eligible episodes")
    order = [elig[i] for i in perm] if elig else []
    main = [m["episode_seed"] for m in (fam or {}).get("main", [])]
    if main and order[:len(main)] != main:
        raise SystemExit(f"{f}: main {main} is not the head of the permuted order {order}")
    return elig, order, "families.%s.permutation.test over calibration.%s.by_split.test.eligible_seeds" % (f, f), main


def order_ife(f):
    """adapters: eligible test episodes in ascending seed order (pairs_rule); main = the first 8"""
    elig = sorted(x["seed"] for x in A["calibration"][f]["eligible"])
    main = [m["episode_seed"] for m in A["families"][f]["main"]]
    if main != elig[:len(main)]:
        raise SystemExit(f"{f}: main {main} is not the head of the ascending eligible list {elig}")
    return elig, elig, "calibration.%s.eligible (ascending seed, = families.%s.main order)" % (f, f), main


fams = {}
for f in IWI + IFE:
    elig, order, src, main = order_iwi(f) if f in IWI else order_ife(f)
    used = sorted(set(USED.get(f, [])))
    used_elig = [e for e in order if e in used]
    free = [e for e in order if e not in used]
    pick = free[:N_PICK]
    rec = {"abbr": ABBR[f], "source_file": "1.0/prereg/episodes.json" if f in IWI else "1.0/prereg/episodes_adapters.json",
           "order_from": src, "eligible_test": len(elig), "eligible_test_order": order, "prereg_main": main,
           "used_in_1_1_test_episodes": used, "used_eligible": used_elig, "unused_eligible_in_order": free,
           "picked": [{"episode": e, "seed": SEED0 + i, "pair": f"{f}:{e}:{SEED0 + i}"} for i, e in enumerate(pick)]}
    if len(pick) < N_PICK:
        if not elig:
            why = "no test episode passed the prereg calibration (eligible_seeds is empty)"
        elif not free:
            why = f"all {len(elig)} eligible test episodes were already used by 1.1 runs"
        else:
            why = f"only {len(free)} of the {len(elig)} eligible test episodes are unused"
        rec["short"] = {"picked": len(pick), "wanted": N_PICK, "reason": why}
    fams[f] = rec

# ---- methods and template fields copied verbatim from the existing lines named in the task
CS = {  # name prefix: (gate, code folder, commit, hash, args before --pairs)
    "v9": ("rsuite_ok", "code/v9_e8ef3e7", "e8ef3e7a0d53f4d23a6d7746199c99aa277ea2ed",
           "7ae0b0d29788d0d79ab948f8ea2f3e8c0a0485ce82f379ac0be2120210c8dbf1",
           "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms v9_auto --rule-source description"),
    "vf2": ("rsuite_ok", "code/v9vf2_0e96324", "0e963244fc02b4911ad6894fbe93633cbb62634c",
            "38dace36008e72c99cf59dfdd059cb72a260d4f8838492b46c66e8dea15a1af3",
            "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms v9vf2_auto --rule-source description"),
    "steer": ("rsuite_ok", "code/steer_a2b556f", "a2b556f9ed7562b5b8abf988d4f3e5f724f1584d",
              "dd0bfcc23c6d0896b210f9bdb4ab617790acb2ca089799f6ec00cfe1cb79e092",
              "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms steer_edit_ref,steer_diffmean_ref --rule-source description"),
    "lora": ("rsuite_ok", "code/lora_3c2af4b", "3c2af4bbcab5f4661ba9a0c884d41b85b33a67ff",
             "d50fa2c88b9e1e5b946871738ade8f55ca69cb3025c8787fa043479b632854af",
             "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms lora_cd_ref,lora_ours_ref --rule-source description --lora-lr 2e-4 --lora-accum 2"),
    "t9": ("rsuite_t9_ok", "code/t9ref_91e2524", "91e2524f0eae44ebea35de5903d77c25d804d5c1",
           "a212703c046251f63413ef6225ee2e6ad218a7c29400de3eab1d93d2c4821ef1",
           "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms teacher9_evalcap_ref,teacher9_ref --rule-source description --match-run {v9run}"),
    "prompt": ("rsuite_ok", "code/v9_e8ef3e7", "e8ef3e7a0d53f4d23a6d7746199c99aa277ea2ed",
               "7ae0b0d29788d0d79ab948f8ea2f3e8c0a0485ce82f379ac0be2120210c8dbf1",
               "--job 1.0/tools/diag_ceiling.py --experiment 1.1_M1 --kind check --"),
}
MLML_LORA = ("rsuite_ok", "Flexible_WSP/.worktrees/lora_3c2af4b", "3c2af4bbcab5f4661ba9a0c884d41b85b33a67ff",
             "--mem 64G --time 06:00:00 --cpus 8 --",
             "--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms lora_cd_ref,lora_ours_ref --rule-source description --lora-lr 2e-4 --lora-accum 2")


def cs_line(m, name, pairs, v9run=None):
    g, d, c, h, a = CS[m]
    return f"{name} | {g} | {d} | {c} | {h} | --run-id {name} {a.format(v9run=v9run)} --pairs {','.join(pairs)}"


def mlml_line(name, pairs):
    g, d, c, sb, a = MLML_LORA
    return f"{name} | {g} | {d} | {c} | {sb} --run-id {name} {a} --pairs {','.join(pairs)}"


filled = [f for f in IWI + IFE if fams[f]["picked"]]
lines = {"v9": [], "vf2": [], "steer": [], "t9": [], "lora_cs": [], "lora_mlml": []}
table = {}
for f in IWI + IFE:
    ab, pairs = ABBR[f], [p["pair"] for p in fams[f]["picked"]]
    row = {}
    if not pairs:
        for m in ("v9", "vf2", "lora", "steer", "t9", "prompt"):
            row[m] = {"line": None, "status": "no episode", "reason": fams[f]["short"]["reason"]}
    else:
        for m in ("v9", "vf2", "steer"):
            n = f"1.1_RS_{m}_{ab}"
            lines[m].append(cs_line(m, n, pairs))
            row[m] = {"line": n, "server": "cs103", "status": "supported"}
        n = f"1.1_RS_lora_{ab}"
        lines["lora_mlml"].append(mlml_line(n, pairs))
        lines["lora_cs"].append(cs_line("lora", n, pairs))
        row["lora"] = {"line": n, "server": "MLML (cs103 copy as fallback, never both)", "status": "supported"}
        n = f"1.1_RS_t9_{ab}"
        lines["t9"].append(cs_line("t9", n, pairs, v9run=f"1.1_RS_v9_{ab}"))
        row["t9"] = {"line": n, "server": "cs103", "status": "supported", "gate_opens_after": f"1.1_RS_v9_{ab}"}
    ae = ("not applicable: the existing AlphaEdit/MEMIT arms (code/aefix_8c0b7a8) raise ValueError unless the task "
          "source is CounterFact or zsRE (baseline_memit.requested_rewrite); factual_update is an IWIBench family"
          if f == "factual_update" else
          "not applicable: no eligible test episode (alias_acquisition), and the arms accept CounterFact/zsRE sources only"
          if f == "alias_acquisition" else
          "not applicable: the refusal arm alphaedit_mo_refuse_ref is written for this family (REFUSE_FAMILY) but every "
          "eligible test episode was already used" if f == "selective_factual_withholding" else
          "not applicable: needs a (subject, relation, object) fact; the arms accept CounterFact/zsRE sources only")
    row["alphaedit_memit"] = {"line": None, "status": ae}
    table[f] = row

# prompt reference: 3 lines (IWIBench, IFEval part 1, IFEval part 2)
iwi_p = [p["pair"] for f in IWI for p in fams[f]["picked"]]
ife_f = [f for f in IFE if fams[f]["picked"]]
ife_p1 = [p["pair"] for f in ife_f[:len(ife_f) // 2] for p in fams[f]["picked"]]
ife_p2 = [p["pair"] for f in ife_f[len(ife_f) // 2:] for p in fams[f]["picked"]]
prompt_lines = [cs_line("prompt", f"1.1_RS_prompt_{i + 1}", ps) for i, ps in enumerate([iwi_p, ife_p1, ife_p2]) if ps]
for i, ps in enumerate([iwi_p, ife_p1, ife_p2]):
    for p in ps:
        table[p.split(":")[0]]["prompt"] = {"line": f"1.1_RS_prompt_{i + 1}", "server": "cs103", "status": "supported"}

hdr = (f"# 1.1 range suite (written {NOW}; selection 1.1/prereg/range_suite.json): {len(filled)} of 18 families have at "
       f"least one unused eligible test episode; {18 - len(filled)} have none (see the json 'short' entries)\n")
cs_txt = (hdr + "# ours v9\n" + "\n".join(lines["v9"]) + "\n# ours v9 + teacher-answer filter (v9vf2)\n" + "\n".join(lines["vf2"])
          + "\n# steering (2 arms)\n" + "\n".join(lines["steer"]) + "\n# rule-in-prompt reference (diag_ceiling.py)\n"
          + "\n".join(prompt_lines) + "\n# teacher reference: open rsuite_t9_ok only after the matching 1.1_RS_v9_* run is done\n"
          + "\n".join(lines["t9"]) + "\n")
(SP / "rsuite_cs103.txt").write_text(cs_txt)
(SP / "rsuite_mlml.txt").write_text(hdr + "# LoRA (2 arms), MLML form; the same names exist in rsuite_lora_cs103.txt: open one server only\n"
                                    + "\n".join(lines["lora_mlml"]) + "\n")
(SP / "rsuite_lora_cs103.txt").write_text(hdr + "# LoRA (2 arms), cs103 form: fallback when MLML is behind; never open the same name on both servers\n"
                                          + "\n".join(lines["lora_cs"]) + "\n")

out = {
    "written_at": NOW,
    "purpose": "1.1 range suite: ours (v9_auto, v9vf2_auto), LoRA (lora_cd_ref, lora_ours_ref), steering (steer_edit_ref, "
               "steer_diffmean_ref), teacher reference (teacher9_ref, teacher9_evalcap_ref) and the rule-in-prompt "
               "reference on the SAME family:episode:seed triples, over the 18 behaviour families",
    "rule": {
        "families": "IWIBench 10 (1.0/prereg/episodes.json) + IFEval 8 (1.0/prereg/episodes_adapters.json)",
        "eligible": "test split only, episodes that passed the prereg calibration: IWIBench calibration.<f>.by_split.test."
                    "eligible_seeds; IFEval calibration.<f>.eligible. development/selection splits are never used",
        "order": "IWIBench: eligible_seeds (ascending) permuted by families.<f>.permutation.test (its first 8 = main; "
                 "split_rule); IFEval: ascending seed (= families.<f>.main order; pairs_rule)",
        "used": "a test episode counts as used if any 1.1_* session folder <stage>__<family>__tes<episode>__s<seed>__<arm> "
                "exists on cs103 (/data/daehan/Flexible_WSP/1.0/runs), MLML bengio (/work/daehan/Flexible_WSP/1.0/runs) "
                "or the Mac mirror (1.0/runs incl. mlml_bengio), scraped once at written_at; cross-checked against the "
                "--pairs of every 1.1_* run config (cs103, MLML) and of every queued line in v9_cs103.jobs and "
                "mlml_queue_g.jobs: no extra episode of these families",
        "pick": f"per family the first {N_PICK} unused eligible episodes in that order; fewer if fewer exist (recorded "
                "under 'short')",
        "seed": f"{SEED0} + (index of the pick inside its family, 0-based), fixed before any result; every method uses the "
                "same family:episode:seed",
        "results_read": "none: the selection reads only the prereg files and session folder NAMES",
        "prereg_split_rule": E["split_rule"], "prereg_pairs_rule": E["pairs_rule"],
        "adapters_pairs_rule": A["pairs_rule"],
    },
    "scrape_counts_test_sessions": SCRAPE,
    "families": fams,
    "summary": {
        "families_with_2": [f for f in IWI + IFE if len(fams[f]["picked"]) == 2],
        "families_with_1": [f for f in IWI + IFE if len(fams[f]["picked"]) == 1],
        "families_with_0": [f for f in IWI + IFE if not fams[f]["picked"]],
        "pairs": [p["pair"] for f in IWI + IFE for p in fams[f]["picked"]],
    },
    "method_table": table,
    "queue_files": {"cs103": "rsuite_cs103.txt (v9, v9vf2, steer, prompt, teacher)", "mlml": "rsuite_mlml.txt (LoRA)",
                    "lora_cs103_fallback": "rsuite_lora_cs103.txt"},
    "gates": {"rsuite_ok": "v9, v9vf2, LoRA, steering, prompt", "rsuite_t9_ok": "teacher reference, after the v9 runs"},
}
(REPO / "1.1/prereg").mkdir(parents=True, exist_ok=True)
(REPO / "1.1/prereg/range_suite.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
for f in IWI + IFE:
    r = fams[f]
    print(f"{f:34s} elig {r['eligible_test']:2d} used {len(r['used_eligible']):2d} pick {[p['pair'] for p in r['picked']]}"
          + (f"  SHORT: {r['short']['reason']}" if "short" in r else ""))
print("lines: v9", len(lines["v9"]), "vf2", len(lines["vf2"]), "steer", len(lines["steer"]), "prompt", len(prompt_lines),
      "t9", len(lines["t9"]), "lora", len(lines["lora_cs"]))
