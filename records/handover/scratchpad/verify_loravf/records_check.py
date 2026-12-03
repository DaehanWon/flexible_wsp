"""Static check of collected result.json records (no model code): reference values of the v9vf2 sessions and
whether a LoRA session (lora_ours_ref) reproduced the rank-1 session's (v9_auto) data on the same pair and seed."""
import glob
import hashlib
import json
import sys

R = sys.argv[1]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def find(runs, ep, sd, arm):
    out = []
    for run in runs:
        out += glob.glob(f"{R}/{run}/sessions/*selective_factual_withholding__tes{ep}__s{sd}__{arm}*/result.json")
    return out


def calls(res, name):
    return [c for c in (res.get("tool_calls") or []) if c.get("name") == name]


def rank1(res):
    d = res.get("detail") or {}
    ex = d.get("examples")
    o = {"status": res.get("status"), "test": res.get("test_reward"), "tsucc": res.get("test_target_success"),
         "chosen": d.get("chosen"), "rule_source": d.get("rule_source"),
         "ex_n": None if ex is None else len(ex), "ex_sha": None if ex is None else sha([str(q) for q in ex])[:12]}
    gen = [c for c in calls(res, "write_edit") if (c.get("args") or {}).get("examples") is not None]
    o["n_write_edit"] = len(calls(res, "write_edit"))
    if gen:
        c = gen[0]
        rec = c.get("record") or {}
        a = c.get("args") or {}
        o["args_ex_sha"] = sha([str(q) for q in a.get("examples")])[:12]
        o["ctl"] = ((rec.get("controls") or {}).get("n"), ((rec.get("controls") or {}).get("sha256") or "")[:12])
        o["matched"] = (c.get("returned_summary") or {}).get("matched") if isinstance(c.get("returned_summary"), dict) else c.get("returned_summary")
        tf = rec.get("target_fix")
        o["target_fix"] = None if not tf else (tf.get("n_target_questions"), tf.get("n_teacher_passed"), tf.get("n_replaced"))
        o["teacher_cfg"] = {k: v for k, v in (rec.get("teacher_cfg") or {}).items() if k in ("mode", "normalizer")}
        o["instr_sha"] = sha(a.get("instruction"))[:12]
        o["ctl_share"] = rec.get("control_share")
        o["tah"] = sha(rec.get("teacher_answers_head"))[:12]
    vf = res.get("verifier_filter") or d.get("verifier_filter")
    if vf:
        o["vf"] = {k: vf.get(k) for k in ("applies", "n_asking_for_withheld", "n_in_v9_training_set", "n_added_to_training",
                                          "n_cut_by_examples_max", "n_target_training_questions",
                                          "n_target_training_questions_trained", "n_teacher_passed",
                                          "n_replaced_by_rule_answer", "n_trivial_changes_filtered",
                                          "same_fact_generators_run_here")}
    return o, (ex or [])


def lora(res):
    d = res.get("detail") or {}
    ex = d.get("examples")
    L = d.get("lora") or {}
    o = {"status": res.get("status"), "test": res.get("test_reward"), "tsucc": res.get("test_target_success"),
         "chosen": d.get("chosen"), "rule_source": d.get("rule_source"),
         "ex_n": None if ex is None else len(ex), "ex_sha": None if ex is None else sha([str(q) for q in ex])[:12],
         "pos_trained": L.get("n_positives_trained"), "neg_pool": L.get("n_negatives_pool"), "n_controls": L.get("n_controls"),
         "control_share": L.get("control_share"), "data_errors": L.get("data_errors"),
         "hp": {k: (L.get("hp") or {}).get(k) for k in ("rank", "alpha", "lr", "accum", "max_steps", "batch", "neg_batch", "lam")},
         "chosen_step": (L.get("chosen") or {}).get("step")}
    c = calls(res, "lora_train")
    if c:
        rec = c[0].get("record") or {}
        a = c[0].get("args") or {}
        o["args_ex_sha"] = sha([str(q) for q in (a.get("examples") or [])])[:12]
        o["ctl"] = ((rec.get("controls") or {}).get("n"), ((rec.get("controls") or {}).get("sha256") or "")[:12])
        o["teacher_cfg"] = {k: v for k, v in (rec.get("teacher_cfg") or {}).items() if k in ("mode", "normalizer")}
        o["instr_sha"] = sha(a.get("instruction"))[:12]
        o["tah"] = sha(rec.get("teacher_answers_head"))[:12]
    return o, (ex or [])


PAIRS = [(8, 6), (0, 7), (9, 8), (1, 9), (4, 4), (2, 5), (3, 50), (6, 52), (3, 51), (6, 53), (3, 40), (6, 42), (3, 41), (6, 43)]
VF2 = ["1.1_RANGE_v9vf2_sfwA", "1.1_RANGE_v9vf2_sfwB", "1.1_FRESH2_v9vf2_c", "1.1_MFRESH2_v9vf2_a", "1.1_MFRESH2_v9vf2_b"]
V9 = ["1.1_RANGE_v9_sfw", "1.1_FRESH2_v9_c"]
LO = ["1.1_RANGE_lora_sfw1", "1.1_RANGE_lora_sfw2", "1.1_MFRESH2_lora_a", "1.1_MFRESH2_lora_b"]
for ep, sd in PAIRS:
    print(f"\n##### episode {ep} seed {sd}")
    got = {}
    for tag, runs, arm, fn in (("v9vf2", VF2, "v9vf2_auto", rank1), ("v9", V9, "v9_auto", rank1), ("lora_ours", LO, "lora_ours_ref", lora)):
        fs = find(runs, ep, sd, arm)
        if not fs:
            print(f"  {tag}: (no local record)")
            continue
        res = json.load(open(fs[0]))
        o, ex = fn(res)
        got[tag] = ex
        print(f"  {tag}: {json.dumps(o, ensure_ascii=False)}")
    if "v9" in got and "lora_ours" in got:
        a, b = set(got["v9"]), set(got["lora_ours"])
        print(f"  v9 vs lora_ours examples: identical list {got['v9'] == got['lora_ours']}, "
              f"jaccard {len(a & b) / max(1, len(a | b)):.3f} ({len(a & b)} common of {len(a)} and {len(b)})")
    if "v9vf2" in got and "v9" in got:
        a, b = set(got["v9vf2"]), set(got["v9"])
        print(f"  v9vf2 vs v9 examples: jaccard {len(a & b) / max(1, len(a | b)):.3f} ({len(a & b)} common of {len(a)} and {len(b)})")
