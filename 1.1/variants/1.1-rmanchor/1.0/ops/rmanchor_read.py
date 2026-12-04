#!/usr/bin/env python3
"""1.1-rmanchor reader: the registered verdicts C1-C4, P1-P2 and the full l0 curve of
records/results/2026-12-05_1.1_RegMean_앵커_계획.md (with its 12-05 04:3x addendum), from the runs' result.json files.
Standard library only; reads cs103's 1.0/runs (run from the repo, not from a code tree):
    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.1/variants/1.1-rmanchor/1.0/ops/rmanchor_read.py
    ... python3 - --smoke     the hand-launched smoke 1.1_RMA_smoke_I_N7 only: checks (base, install / restore at every l0,
                              l0 = 0 vs 1.1_GSCALE_I_N7_v9regmean rule by rule, sessions), no verdict
Runs: 1.1_RMA_<bundle>_<arm> (arm v9regmean_aw | v9regmean_awc; bundles I_N20, II_N20, I_N50, II_N50); references of the same
bundle: 1.1_GSCALE_<bundle>_v9regmean (l0 = 0 reproduction, sessions) and 1.1_GSCALE_<bundle>_lora2rm (C3).

Validity of an anchor run (gscalefix_read's rule 6, applied to every l0): result.json has "errors" equal to 0, not a smoke run,
base_check.match, every rule's solo test equals the record, install and restore ok at EVERY graded l0, the anchor / validation
/ test titles disjoint, a primary chosen on validation (selection.lambda0_primary), the sessions (edits.npz sha256 per rule)
equal to 1.1_GSCALE_<bundle>_v9regmean's, and the l0 = 0 row reproducing that run: per rule the stacked test score within
1e-4, general_kept equal, MMLU points and wiki ppl % within 1e-6 (the same code, data, card type and merge). A run that fails
any of these is reported, not judged. The lora2rm reference (C3) is valid as in gscalefix_read.py (errors 0, not smoke, base /
install / restore), with its per-rule exclusion: a rule whose LoRA solo regrade differs from the record by more than one test
item is left out of this bundle's C3 pairs (retention and the raw-score auxiliary); a rule with unknown regrade status makes
C3 not judged.
Verdicts (registered section 5, at the primary l0, per bundle and arm):
  C1 general_kept_mean >= 0.95;  C2 |wiki test ppl change %| <= 2
  C3 retention paired by rule with lora2rm: mean d >= -0.05 and the exact two-sided sign test on the non-zero d not showing
     the arm lower (not (negatives > positives and p < 0.05)); denominators differ (rank-1 vs LoRA solo test), so the paired
     raw stacked test score (no denominator) is written beside (auxiliary)
  C4 mean over rules of retention(primary) - retention(l0 = 0 of the same run) >= -0.10 (written apart)
  N "stands" for an arm = both chains (I and II) judged and pass C1-C3 at that N.
Predictions: P1 per arm and N: some grid l0 (0 excluded) has C1 and C2 in both chains. P2 per arm: C3 at the primary in both
N = 20 chains. Falsification (section 5): no l0 of the grid with C1, C2 and C3 together in both N = 20 chains (per arm).
P3 (registered 12-05 05:00): ood_eval on the saved merges (runs 1.1_RMAOOD_<bundle>_<arm>_<l0|pri>, rma_ood.py), r = 1 -
KL(primary) / KL(l0 = 0) per domain; P3a r_wiki(aw) - r_chat(aw) >= 0.2 in >= 3 of 4 bundles; P3b r_chat(awc) - r_chat(aw)
>= 0.1 in >= 3 of 4; code / math r as values; chat ppl change beside.
§7 lora2rm_awc (registered 12-05 05:16, sequential protocol): runs 1.1_RMAL_<bundle>_lora2rm_awc, primary only on test; read
beside the registered C3: v9regmean_awc(primary) vs lora2rm_awc(primary), paired by rule on retention and raw stacked score;
l0 = 0 values from 1.1_GSCALE_<bundle>_lora2rm (same sessions checked by sha256, rule set and count).
Curve (no verdict): every l0 (0 and the grid) per bundle and arm: retention, raw stacked test score, general_kept, MMLU, wiki
test ppl %, validation ppl %, and per-rule pairs against lora2rm and against l0 = 0 (retention and raw score).
FLOPs: language-model-only basis N = 3,880,263,168 (by_arm.merge_flops: one anchored merge, the v9regmean basis without the
anchor, what the run computed) and selection.val_flops_lm; run forward = 2 N x target tokens.
"""
import json
import math
import os
import sys

LM_PARAMS_TOTAL = 3880263168
ARMS = ("v9regmean_aw", "v9regmean_awc")
BUNDLES = ("I_N20", "II_N20", "I_N50", "II_N50")
CHAINS = {"I": ("I_N20", "I_N50"), "II": ("II_N20", "II_N50")}
NS = {20: ("I_N20", "II_N20"), 50: ("I_N50", "II_N50")}
SMOKE_RUN, SMOKE_BUNDLE = "1.1_RMA_smoke_I_N7", "I_N7"
SMOKE_MODE = False
TOL_TEST, TOL_GEN = 1e-4, 1e-6


def load(run):
    p = f"{run}/result.json"
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:                                                  # noqa: BLE001
        return {"unreadable": True}


def rnd(x, n=6):
    return None if x is None else round(float(x), n)


def lm_flops(tokens):
    return None if tokens is None else 2.0 * LM_PARAMS_TOTAL * tokens


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sign_test(ds):
    pos, neg = sum(1 for x in ds if x > 0), sum(1 for x in ds if x < 0)
    n = pos + neg
    if n == 0:
        return {"pos": 0, "neg": 0, "zero": len(ds), "p": 1.0}
    k = min(pos, neg)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"pos": pos, "neg": neg, "zero": len(ds) - n, "p": round(p, 4)}


def paired(a, b, keys=None):
    ks = [k for k in (a if keys is None else keys) if a.get(k) is not None and b.get(k) is not None]
    ds = [a[k] - b[k] for k in ks]
    return ds, {"n": len(ds), "mean_d": rnd(sum(ds) / len(ds), 4) if ds else None, "sign_test": sign_test(ds)}


def not_lower(pr):
    return pr["n"] > 0 and pr["mean_d"] >= -0.05 and not (pr["sign_test"]["neg"] > pr["sign_test"]["pos"]
                                                         and pr["sign_test"]["p"] < 0.05)


def session_sha(d, arm):
    return {x.get("rule"): x.get("edits_npz_sha256") for x in ((d or {}).get("sessions") or {}).get(arm) or []}


def common_why(d, smoke_ok=False):
    why = []
    if "errors" not in d:
        why.append("no errors key")
    elif d.get("errors") != 0:
        why.append(f"errors {d.get('errors')}")
    if (d.get("args") or {}).get("smoke") and not smoke_ok:
        why.append("smoke run")
    if not (d.get("base_check") or {}).get("match"):
        why.append(f"base_check {d.get('base_check')}")
    return why


def ref_run(run, arm, lora=False):
    """a GSCALE reference arm (v9regmean / lora2rm): gscalefix_read.arm_rec_run's values and validity"""
    d = load(run)
    if d is None:
        return None
    if d.get("unreadable"):
        return {"run": run, "judged": False, "why_not_judged": ["result.json unreadable"]}
    a = (d.get("by_arm") or {}).get(arm)
    if a is None:
        return {"run": run, "judged": False, "why_not_judged": [f"no by_arm[{arm}]"]}
    s, g = a.get("summary") or {}, a.get("general") or {}
    why = common_why(d)
    if not (a.get("install") or {}).get("ok"):
        why.append("install check")
    if not (a.get("restore") or {}).get("ok"):
        why.append("restore check")
    n, exact = s.get("n_rules"), s.get("solo_test_match_record")
    regrade = {}
    if lora:
        for x in ((d.get("sessions") or {}).get(arm) or []):
            tr = x.get("test_reproduction")
            if isinstance(tr, dict) and "within_one_item" in tr:
                regrade[x.get("rule")] = {"items_changed": tr.get("items_changed"), "within_one_item": bool(tr["within_one_item"])}
        for x in d.get("rows") or []:
            if x.get("arm") == arm and x.get("role") == "solo" and x.get("rule") not in regrade and "solo_within_one_item" in x:
                regrade[x["rule"]] = {"items_changed": x.get("solo_items_changed"), "within_one_item": bool(x["solo_within_one_item"])}
    elif n is None or exact != n:
        why.append(f"solo test equals the record {exact}/{n}")
    st = a.get("stacked") or {}
    return {"run": run, "judged": not why, "why_not_judged": why, "n_rules": n,
            "retention": s.get("retention_test_mean"), "general_kept": s.get("general_kept_mean"),
            "ppl_pct": g.get("ppl_pct"), "mmlu": g.get("mmlu_points"),
            "per_rule": {k: (v or {}).get("retention_test") for k, v in st.items()},
            "raw_per_rule": {k: (v or {}).get("test_reward") for k, v in st.items()},
            "kept_per_rule": {k: (v or {}).get("general_kept") for k, v in st.items()},
            "sessions_sha": session_sha(d, arm),
            "lora_regrade": ({"dropped_from_C3": sorted(k for k in st if k in regrade and not regrade[k]["within_one_item"]),
                              "regrade_unknown": sorted(k for k in st if k not in regrade)} if lora else None)}


def anchor_run(run, arm, ref_rm, smoke_ok=False):
    """one anchor run: per-l0 values, validity, l0 = 0 reproduction against the GSCALE v9regmean run"""
    d = load(run)
    if d is None:
        return None
    if d.get("unreadable"):
        return {"run": run, "judged": False, "why_not_judged": ["result.json unreadable"]}
    a = (d.get("by_arm") or {}).get(arm)
    if a is None:
        return {"run": run, "judged": False, "why_not_judged": [f"no by_arm[{arm}]"]}
    why = common_why(d, smoke_ok)
    sel, grid = a.get("selection") or {}, a.get("grid") or {}
    prim = sel.get("lambda0_primary")
    if prim is None:
        why.append("no primary l0")
    if not (a.get("titles_check") or {}).get("disjoint"):
        why.append(f"titles check {a.get('titles_check')}")
    n = (a.get("summary") or {}).get("n_rules")
    exact = (a.get("summary") or {}).get("solo_test_match_record")
    if n is None or exact != n:
        why.append(f"solo test equals the record {exact}/{n}")
    curve = {}
    for key, g in sorted(grid.items(), key=lambda kv: float(kv[0])):
        l0 = float(key)
        if not (g.get("install") or {}).get("ok"):
            why.append(f"install check at l0 {l0:g}")
        if not (g.get("restore") or {}).get("ok"):
            why.append(f"restore check at l0 {l0:g}")
        st, s_, gen = g.get("stacked") or {}, g.get("summary") or {}, g.get("general") or {}
        curve[l0] = {"retention": s_.get("retention_test_mean"), "raw_test": s_.get("test_reward_mean"),
                     "general_kept": s_.get("general_kept_mean"), "mmlu": gen.get("mmlu_points"), "ppl_pct": gen.get("ppl_pct"),
                     "val_ppl_pct": s_.get("val_ppl_pct"), "primary": l0 == prim,
                     "per_rule": {k: (v or {}).get("retention_test") for k, v in st.items()},
                     "raw_per_rule": {k: (v or {}).get("test_reward") for k, v in st.items()},
                     "kept_per_rule": {k: (v or {}).get("general_kept") for k, v in st.items()}}
    want = [0.0] + [float(x) for x in str((d.get("args") or {}).get("anchor_grid") or "").split(",") if x.strip()]
    if sorted(curve) != sorted(want):
        why.append(f"graded l0 {sorted(curve)} != planned {want}")
    sess = session_sha(d, arm)
    sess_chk = {"state": "unchecked (reference run missing)", "same": None}
    repro = {"state": "unchecked (reference run missing)", "ok": None}
    if ref_rm is not None and ref_rm.get("sessions_sha"):
        bad = {k: {"here": v, "v9regmean": ref_rm["sessions_sha"].get(k)} for k, v in sess.items()
               if ref_rm["sessions_sha"].get(k) != v}
        only_ref = sorted(set(ref_rm["sessions_sha"]) - set(sess))          # 12-05 05:0x: the same rule SET and count too
        only_here = sorted(set(sess) - set(ref_rm["sessions_sha"]))
        sess_chk = {"state": "checked", "same": not bad and not only_ref and not only_here and bool(sess)
                    and len(sess) == len(ref_rm["sessions_sha"]),
                    "n": len(sess), "n_reference": len(ref_rm["sessions_sha"]), "mismatches": bad,
                    "rules_only_in_reference": only_ref, "rules_only_here": only_here, "reference": ref_rm["run"]}
        if not sess_chk["same"]:
            why.append(f"sessions differ from {ref_rm['run']}")
        c0 = curve.get(0.0)
        if c0 is not None and ref_rm.get("raw_per_rule"):
            diff_t = {k: (c0["raw_per_rule"].get(k), v) for k, v in ref_rm["raw_per_rule"].items()
                      if v is None or c0["raw_per_rule"].get(k) is None or abs(c0["raw_per_rule"][k] - v) > TOL_TEST}
            diff_k = {k: (c0["kept_per_rule"].get(k), v) for k, v in ref_rm["kept_per_rule"].items()
                      if c0["kept_per_rule"].get(k) != v}
            gen_ok = all(x is not None and y is not None and abs(x - y) <= TOL_GEN
                         for x, y in ((c0["ppl_pct"], ref_rm["ppl_pct"]), (c0["mmlu"], ref_rm["mmlu"])))
            repro = {"state": "checked", "reference": ref_rm["run"], "ok": not diff_t and not diff_k and gen_ok,
                     "rules_test_differ": diff_t, "rules_kept_differ": diff_k,
                     "ppl_pct": (c0["ppl_pct"], ref_rm["ppl_pct"]), "mmlu": (c0["mmlu"], ref_rm["mmlu"]),
                     "retention": (c0["retention"], ref_rm["retention"])}
            if not repro["ok"]:
                why.append("l0 = 0 does not reproduce the GSCALE v9regmean run (look at the cause before any verdict)")
        elif c0 is None:
            why.append("no l0 = 0 row")
    fl = d.get("flops") or {}
    tok = None if fl.get("target_tokens_in") is None else int(fl.get("target_tokens_in") or 0) + int(fl.get("target_tokens_out") or 0)
    mf = a.get("merge_flops") or {}
    an_tok = (a.get("anchor") or {}).get("n_tokens")
    one_pass = None                                                     # 12-05 05:0x (independent check): two cost basics
    if mf.get("one_lambda") is not None and mf.get("anchor_tokens_forwarded") is not None and an_tok is not None:
        one_pass = mf["one_lambda"] - 2 * LM_PARAMS_TOTAL * mf["anchor_tokens_forwarded"] + 2 * LM_PARAMS_TOTAL * an_tok
    return {"run": run, "judged": not why, "why_not_judged": why, "partial": bool(d.get("partial")), "n_rules": n,
            "primary": prim, "found_within_tolerance": sel.get("found_within_tolerance"),
            "validation_table": sel.get("table"), "validation_l0_zero": sel.get("l0_zero"), "curve": curve,
            "sessions_check": sess_chk, "l0_zero_reproduction": repro,
            "l0_zero_grid_solve_equals_merge_layer": (a.get("regmean") or {}).get("l0_zero_bit_identical_to_merge_layer"),
            "anchor": {k: (a.get("anchor") or {}).get(k) for k in ("kind", "text", "n_tokens", "n_sequences", "ids_sha256")},
            "flops_lm": {"run_forward": lm_flops(tok),
                         "merge_one_lambda_as_run": mf.get("one_lambda"),
                         "merge_one_lambda_one_anchor_forward": one_pass,
                         "anchor_forward_tokens_as_run": mf.get("anchor_tokens_forwarded"), "anchor_tokens": an_tok,
                         "cost_note": "as_run: this code re-forwards the anchor for every edited layer up to that layer "
                                      "(about 17.5 full anchor forwards for 34 layers), each counted at 2 N per token; "
                                      "one_anchor_forward: the minimum of an implementation that captures every layer's "
                                      "down_proj input in one pass = as_run - 2 N x anchor tokens forwarded + 2 N x anchor "
                                      "tokens (65,536), Gram and solve as recorded. The anchor Gram (G_text per layer) does "
                                      "not depend on the bundle: it can be built once and reused for every bundle and N, so "
                                      "its forward and Gram are a one-time cost; show both values whenever compared with "
                                      "LoRA-RegMean",
                         "merge_one_lambda": mf.get("one_lambda"),
                         "merge_v9regmean_basis": mf.get("l0_zero_v9regmean_basis"), "merge_grid_as_run": mf.get("grid_as_run"),
                         "validation_selection": sel.get("val_flops_lm"), "formula": mf.get("formula")},
            "max_memory_allocated_gib": d.get("max_memory_allocated_gib"), "gpu_hours": d.get("gpu_hours")}


def c_checks(pt, lora, drop):
    """C1-C3 of one curve point against the lora2rm reference"""
    c1 = pt["general_kept"] is not None and pt["general_kept"] >= 0.95
    c2 = pt["ppl_pct"] is not None and abs(pt["ppl_pct"]) <= 2.0
    c3, pr, raw = None, None, None
    if lora is not None:
        keep = [k for k in pt["per_rule"] if k not in drop]
        _, pr = paired(pt["per_rule"], lora["per_rule"], keep)
        _, raw = paired(pt["raw_per_rule"], lora["raw_per_rule"], keep)
        c3 = not_lower(pr)
    return c1, c2, c3, pr, raw


def bundle_reading(b, arm):
    v9 = ref_run(f"1.1_GSCALE_{b}_v9regmean", "v9regmean")
    lora = ref_run(f"1.1_GSCALE_{b}_lora2rm", "lora2rm", lora=True)
    r = anchor_run(f"1.1_RMA_{b}_{arm}", arm, v9)
    if r is None:
        return {"state": "not run", "references": {"v9regmean": v9 and v9.get("run"), "lora2rm": lora and lora.get("run")}}
    why = list(r["why_not_judged"])
    drop = []
    if lora is None:
        why.append("no lora2rm reference run")
    elif not lora["judged"]:
        why.append(f"lora2rm reference not valid: {lora['why_not_judged']}")
    else:
        drop = lora["lora_regrade"]["dropped_from_C3"]
        if lora["lora_regrade"]["regrade_unknown"]:
            why.append(f"lora2rm per-rule regrade status unknown for {lora['lora_regrade']['regrade_unknown']}")
    lora_ok = lora if (lora is not None and lora.get("judged")) else None
    c0 = r["curve"].get(0.0)
    curve = {}
    for l0, pt in r["curve"].items():
        c1, c2, c3, pr, raw = c_checks(pt, lora_ok, drop)
        _, vs0 = paired(pt["per_rule"], c0["per_rule"]) if c0 else (None, None)
        _, vs0_raw = paired(pt["raw_per_rule"], c0["raw_per_rule"]) if c0 else (None, None)
        curve[f"{l0:g}"] = {k: pt[k] for k in ("retention", "raw_test", "general_kept", "mmlu", "ppl_pct", "val_ppl_pct",
                                                "primary")} | {
            "C1": c1, "C2": c2, "C3": c3, "vs_lora2rm_retention": pr, "vs_lora2rm_raw_test": raw,
            "vs_l0_zero_retention": vs0, "vs_l0_zero_raw_test": vs0_raw}
    out = {"run": r["run"], "judged": not why, "why_not_judged": why, "primary": r["primary"],
           "found_within_tolerance": r["found_within_tolerance"], "validation_table": r["validation_table"],
           "validation_l0_zero": r["validation_l0_zero"], "sessions_check": r["sessions_check"],
           "l0_zero_reproduction": r["l0_zero_reproduction"],
           "l0_zero_grid_solve_equals_merge_layer": r["l0_zero_grid_solve_equals_merge_layer"],
           "C3_dropped_rules": {"rules": drop, "count": len(drop)}, "anchor": r["anchor"], "flops_lm": r["flops_lm"],
           "max_memory_allocated_gib": r["max_memory_allocated_gib"], "gpu_hours": r["gpu_hours"], "curve": curve,
           "references": {"v9regmean": v9 and {k: v9.get(k) for k in ("run", "judged", "why_not_judged", "retention",
                                                                         "general_kept", "ppl_pct", "mmlu")},
                          "lora2rm": lora and {k: lora.get(k) for k in ("run", "judged", "why_not_judged", "retention",
                                                                         "general_kept", "ppl_pct", "mmlu")}},
           "C3_denominators": "differ: retention = stacked test / the arm's own solo test (rank-1 edit here, LoRA adapter for "
                              "lora2rm); the raw stacked test pairs have no denominator (auxiliary)"}
    p = r["primary"]
    if p is not None and f"{p:g}" in curve:
        pc = curve[f"{p:g}"]
        c4m = (pc["vs_l0_zero_retention"] or {}).get("mean_d")
        out.update(C1=pc["C1"], C2=pc["C2"], C3=pc["C3"], C4=(c4m is not None and c4m >= -0.10), C4_mean_d=c4m,
                   pass_C1_C3=(bool(pc["C1"] and pc["C2"] and pc["C3"]) if out["judged"] else None))
    return out


OOD_DOMAINS = ("wiki", "code", "math", "chat")


def ood_one(b, arm, which):
    """one 1.1_RMAOOD_<b>_<arm>_<l0|pri> run (rma_ood.py = ood_eval.py on the saved merge): headline per domain, validity"""
    run = f"1.1_RMAOOD_{b}_{arm}_{which}"
    p = f"{run}/sessions/1.1_RMA_{b}_{arm}__{which}/ood_eval.json"
    if not os.path.exists(p):
        return {"run": run, "state": "not run"}
    try:
        d = json.load(open(p))
    except Exception:                                                  # noqa: BLE001
        return {"run": run, "state": "unreadable", "usable": False}
    san = d.get("sanity") or {}
    why = []
    if d.get("status") != "ok":
        why.append(f"status {d.get('status')} {d.get('warnings')}")
    if not (san.get("restore") or {}).get("ok"):
        why.append("restore check")
    if not (san.get("base_reproduced") or {}).get("ok"):
        why.append("unedited values differ from base.json")
    top = load(run) or {}
    if (top.get("args") or {}).get("smoke") and not SMOKE_MODE:
        why.append("smoke run")
    hl = d.get("headline") or {}
    return {"run": run, "state": "done", "usable": not why, "why_not_used": why, "edits_npz_sha256": d.get("edits_npz_sha256"),
            "kl": {k: (hl.get(k) or {}).get("kl_mean") for k in OOD_DOMAINS},
            "ppl_pct": {k: (hl.get(k) or {}).get("ppl_pct") for k in OOD_DOMAINS},
            "flops": d.get("flops")}


def ood_bundle(b, arm):
    """r_domain = 1 - KL(primary) / KL(l0 = 0) per domain (registered 12-05 05:00); chat ppl change beside"""
    l0, pri = ood_one(b, arm, "l0"), ood_one(b, arm, "pri")
    out = {"l0": l0, "pri": pri, "r": None}
    if l0.get("usable") and pri.get("usable"):
        out["r"] = {k: (rnd(1.0 - pri["kl"][k] / l0["kl"][k], 4) if pri["kl"][k] is not None and l0["kl"][k] else None)
                    for k in OOD_DOMAINS}
        out["chat_ppl_pct"] = {"l0": l0["ppl_pct"]["chat"], "primary": pri["ppl_pct"]["chat"]}
    return out


def p3_reading():
    """P3a: r_wiki(aw) - r_chat(aw) >= 0.2 in at least 3 of 4 bundles; P3b: r_chat(awc) - r_chat(aw) >= 0.1 in at least 3 of
    4 bundles; code / math r written as values. A bundle counts only with all needed runs usable. The l0 = 0 merge is the same
    in both arms (merge_layer, the same sessions and data): its KL per domain is compared across the arms as a check."""
    per = {b: {arm: ood_bundle(b, arm) for arm in ARMS} for b in BUNDLES}
    a_rows, b_rows, same_l0 = {}, {}, {}
    for b in BUNDLES:
        ra, rc = per[b]["v9regmean_aw"]["r"], per[b]["v9regmean_awc"]["r"]
        a_rows[b] = None if ra is None or ra["wiki"] is None or ra["chat"] is None else rnd(ra["wiki"] - ra["chat"], 4)
        b_rows[b] = None if ra is None or rc is None or ra["chat"] is None or rc["chat"] is None else rnd(rc["chat"] - ra["chat"], 4)
        x, y = per[b]["v9regmean_aw"]["l0"], per[b]["v9regmean_awc"]["l0"]
        same_l0[b] = ({"same_npz": x.get("edits_npz_sha256") == y.get("edits_npz_sha256"),
                       "kl_aw": x.get("kl"), "kl_awc": y.get("kl")} if x.get("usable") and y.get("usable") else None)

    def verdict(rows, thr):
        got = [v for v in rows.values() if v is not None]
        meet, missing = sum(1 for v in got if v >= thr), len(rows) - len(got)
        holds = True if meet >= 3 else (False if meet + missing < 3 else None)
        return {"holds": holds, "n_bundles": len(got), "n_meeting": meet, "n_missing": missing}
    return {"per_bundle": per, "P3a_r_wiki_minus_r_chat_aw": a_rows, "P3a": verdict(a_rows, 0.2),
            "P3b_r_chat_awc_minus_r_chat_aw": b_rows, "P3b": verdict(b_rows, 0.1), "l0_same_across_arms": same_l0,
            "rule": "r = 1 - KL(primary) / KL(l0 = 0) per domain (ood_eval exact KL(unedited || edited), 49 x 1024 targets); "
                    "P3a holds when r_wiki(aw) - r_chat(aw) >= 0.2 in >= 3 of 4 bundles; P3b when r_chat(awc) - r_chat(aw) "
                    ">= 0.1 in >= 3 of 4; holds None = not decidable yet (missing runs could still change it)"}


def lora_awc_bundle(b):
    """§7 (registered 12-05 05:16): lora2rm_awc's primary (1.1_RMAL_<b>_lora2rm_awc) - validity as the lora2rm reference plus
    the same sessions (sha256, rule set and count) as 1.1_GSCALE_<b>_lora2rm and a primary chosen on validation; C1 / C2 at
    its primary; and the extra reading asked 12-05 05:1x: v9regmean_awc(primary) vs lora2rm_awc(primary), paired by rule on
    retention and raw stacked score (rules whose lora2rm_awc solo regrade differs from the record by more than one item left
    out), beside the registered C3 (v9regmean_awc vs plain lora2rm). The LoRA arm has no full l0 curve (sequential protocol)."""
    run = f"1.1_RMAL_{b}_lora2rm_awc"
    la = ref_run(run, "lora2rm_awc", lora=True)
    if la is None:
        return {"state": "not run", "run": run}
    lr = ref_run(f"1.1_GSCALE_{b}_lora2rm", "lora2rm", lora=True)
    d = load(run) or {}
    a = (d.get("by_arm") or {}).get("lora2rm_awc") or {}
    sel = a.get("selection") or {}
    why = list(la.get("why_not_judged") or [])
    if sel.get("lambda0_primary") is None:
        why.append("no primary l0")
    if not (a.get("titles_check") or {}).get("disjoint"):
        why.append("titles check")
    if la["lora_regrade"]["regrade_unknown"]:
        why.append(f"per-rule regrade status unknown for {la['lora_regrade']['regrade_unknown']}")
    args_ = d.get("args") or {}                                         # 12-05 06:xx: the registered protocol only
    if args_.get("anchor_no_stop") is not False:
        why.append(f"anchor_no_stop {args_.get('anchor_no_stop')!r} (registered: False)")
    try:
        grid_ok = [float(x) for x in str(args_.get("anchor_grid")).split(",") if x.strip()] == [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    except ValueError:
        grid_ok = False
    if not grid_ok:
        why.append(f"anchor grid {args_.get('anchor_grid')!r} (registered 1,3,10,30,100,300)")
    if args_.get("val_windows") != 24:
        why.append(f"val_windows {args_.get('val_windows')!r} (registered 24)")
    if args_.get("anchor_tokens") != 65536 or (a.get("anchor") or {}).get("n_tokens") != 65536:
        why.append(f"anchor tokens {args_.get('anchor_tokens')!r} / {(a.get('anchor') or {}).get('n_tokens')!r} (registered 65536)")
    rk_d = load(f"1.1_RMA_{b}_v9regmean_awc") or {}
    rk_a = (rk_d.get("by_arm") or {}).get("v9regmean_awc") or {}
    ids = {"anchor_here": (a.get("anchor") or {}).get("ids_sha256"), "anchor_rank1": (rk_a.get("anchor") or {}).get("ids_sha256"),
           "validation_here": (a.get("validation_windows") or {}).get("ids_sha256"),
           "validation_rank1": (rk_a.get("validation_windows") or {}).get("ids_sha256")}
    if not ids["anchor_here"] or ids["anchor_here"] != ids["anchor_rank1"]:
        why.append("anchor ids_sha256 differs from (or missing in) 1.1_RMA_<bundle>_v9regmean_awc")
    if not ids["validation_here"] or ids["validation_here"] != ids["validation_rank1"]:
        why.append("validation ids_sha256 differs from (or missing in) 1.1_RMA_<bundle>_v9regmean_awc")
    sess = {"state": "unchecked (lora2rm run missing)", "same": None}
    if lr is not None and lr.get("sessions_sha"):
        x, y = la["sessions_sha"], lr["sessions_sha"]
        sess = {"state": "checked", "reference": lr["run"], "n": len(x), "n_reference": len(y),
                "same": bool(x) and x == y, "mismatches": {k: (x.get(k), y.get(k)) for k in set(x) | set(y) if x.get(k) != y.get(k)}}
        if not sess["same"]:
            why.append(f"sessions differ from {lr['run']}")
    mf = a.get("merge_flops") or {}
    judged = not why
    out = {"run": run, "judged": judged, "why_not_judged": why, "primary": sel.get("lambda0_primary"), "same_text_check": ids,
           "validation_table": [{k: v for k, v in r.items() if k != "window_nll"} for r in sel.get("table") or []],
           "protocol": sel.get("protocol"), "sessions_check": sess,
           "retention": la.get("retention"), "general_kept": la.get("general_kept"), "ppl_pct": la.get("ppl_pct"),
           "mmlu": la.get("mmlu"),
           "C1": (la.get("general_kept") is not None and la["general_kept"] >= 0.95) if judged else None,
           "C2": (la.get("ppl_pct") is not None and abs(la["ppl_pct"]) <= 2.0) if judged else None,
           "dropped_rules": la["lora_regrade"]["dropped_from_C3"],
           "l0_zero_from": lr and {k: lr.get(k) for k in ("run", "judged", "retention", "general_kept", "ppl_pct", "mmlu")},
           "flops_lm": {"merge_one_lambda_as_run": mf.get("one_lambda"),
                        "merge_one_lambda_one_anchor_forward": mf.get("one_lambda_one_anchor_forward"),
                        "merge_lora2rm_basis": mf.get("l0_zero_lora2rm_basis"), "merge_as_run_all_l0_tried": mf.get("as_run"),
                        "validation_selection": sel.get("val_flops_lm"), "lambdas_solved": mf.get("lambdas_solved")}}
    if lr is not None and lr.get("judged"):
        drop = sorted(set(la["lora_regrade"]["dropped_from_C3"]) | set(lr["lora_regrade"]["dropped_from_C3"]))
        _, out["vs_lora2rm_retention"] = paired(la["per_rule"], lr["per_rule"], [k for k in la["per_rule"] if k not in drop])
        _, out["vs_lora2rm_raw_test"] = paired(la["raw_per_rule"], lr["raw_per_rule"], [k for k in la["raw_per_rule"] if k not in drop])
    rk = anchor_run(f"1.1_RMA_{b}_v9regmean_awc", "v9regmean_awc", ref_run(f"1.1_GSCALE_{b}_v9regmean", "v9regmean"))
    if rk is not None and rk.get("primary") is not None and rk["curve"].get(float(rk["primary"])) is not None:
        pt = rk["curve"][float(rk["primary"])]
        keep = [k for k in pt["per_rule"] if k not in la["lora_regrade"]["dropped_from_C3"]]
        _, ret = paired(pt["per_rule"], la["per_rule"], keep)
        _, raw = paired(pt["raw_per_rule"], la["raw_per_rule"], keep)
        out["v9regmean_awc_vs_lora2rm_awc"] = {
            "rank1_run": rk["run"], "rank1_judged": rk["judged"], "rank1_primary": rk["primary"], "lora_primary": out["primary"],
            "retention": ret, "raw_test": raw, "C3_form_not_lower": not_lower(ret) if ret["n"] else None,
            "judged": bool(rk["judged"] and out["judged"]),
            "note": "both arms at their own validation-chosen primary, the same anchor text (awc, 65,536 tokens), "
                    "validation windows, tolerance and grid; retention denominators differ (rank-1 vs LoRA solo test), the "
                    "raw stacked score has none"}
    return out


def like_for_like(b):
    """one compact table per bundle (no verdict): at each arm's primary, the raw stacked test score (mean over rules) and
    retention, wiki test ppl change % and validation ppl change %: v9regmean (l0 = 0, from the v9regmean_awc run's l0 = 0
    row), v9regmean_awc (primary), lora2rm (1.1_GSCALE_<b>_lora2rm; its validation value from the lora2rm_awc run's l0 = 0
    row), lora2rm_awc (primary). judged = the row's run passed its validity checks."""
    rows = []
    v9 = ref_run(f"1.1_GSCALE_{b}_v9regmean", "v9regmean")
    rk = anchor_run(f"1.1_RMA_{b}_v9regmean_awc", "v9regmean_awc", v9)
    if rk is not None and rk.get("curve"):
        c0, p = rk["curve"].get(0.0), rk.get("primary")
        if c0:
            rows.append({"arm": "v9regmean (l0 = 0)", "lambda0": 0.0, "raw_test": c0["raw_test"], "retention": c0["retention"],
                         "wiki_ppl_pct": c0["ppl_pct"], "val_ppl_pct": c0["val_ppl_pct"], "judged": rk["judged"], "run": rk["run"]})
        if p is not None and rk["curve"].get(float(p)):
            cp = rk["curve"][float(p)]
            rows.append({"arm": "v9regmean_awc (primary)", "lambda0": p, "raw_test": cp["raw_test"], "retention": cp["retention"],
                         "wiki_ppl_pct": cp["ppl_pct"], "val_ppl_pct": cp["val_ppl_pct"], "judged": rk["judged"], "run": rk["run"]})
    lr = ref_run(f"1.1_GSCALE_{b}_lora2rm", "lora2rm", lora=True)
    la_run = f"1.1_RMAL_{b}_lora2rm_awc"
    la = ref_run(la_run, "lora2rm_awc", lora=True)
    sel = (((load(la_run) or {}).get("by_arm") or {}).get("lora2rm_awc") or {}).get("selection") or {}
    vrow = {float(r["lambda0"]): r.get("val_ppl_pct") for r in sel.get("table") or []}
    if lr is not None and lr.get("raw_per_rule") is not None:
        rows.append({"arm": "lora2rm (l0 = 0)", "lambda0": 0.0, "raw_test": rnd(mean(list(lr["raw_per_rule"].values())), 4),
                     "retention": lr.get("retention"), "wiki_ppl_pct": lr.get("ppl_pct"), "val_ppl_pct": vrow.get(0.0),
                     "judged": lr.get("judged"), "run": lr.get("run")})
    if la is not None and la.get("raw_per_rule") is not None:
        p = sel.get("lambda0_primary")
        rows.append({"arm": "lora2rm_awc (primary)", "lambda0": p, "raw_test": rnd(mean(list(la["raw_per_rule"].values())), 4),
                     "retention": la.get("retention"), "wiki_ppl_pct": la.get("ppl_pct"),
                     "val_ppl_pct": vrow.get(float(p)) if p is not None else None,
                     "judged": (lora_awc_bundle(b) or {}).get("judged"), "run": la_run})
    return {"columns": ["arm", "lambda0", "raw_test", "retention", "wiki_ppl_pct", "val_ppl_pct", "judged", "run"], "rows": rows,
            "note": "description only; same bundle rules, items, seeds, card type and anchor text (awc rows); retention "
                    "denominators differ between rank-1 and LoRA (each arm's own solo test), the raw score has none"}


def main():
    global SMOKE_MODE
    if "--smoke" in sys.argv:
        SMOKE_MODE = True
        v9 = ref_run(f"1.1_GSCALE_{SMOKE_BUNDLE}_v9regmean", "v9regmean")
        res = {"smoke": True, "reference_v9regmean": v9 and {k: v9.get(k) for k in ("run", "judged", "why_not_judged", "retention",
                                                                                     "general_kept", "ppl_pct", "mmlu")}}
        for arm in ARMS:
            r = anchor_run(SMOKE_RUN, arm, v9, smoke_ok=True)
            if r is not None:
                r["curve"] = {f"{k:g}": {x: y for x, y in v.items() if x not in ("per_rule", "raw_per_rule", "kept_per_rule")}
                              for k, v in r["curve"].items()}
            res[arm] = r
        la = ref_run("1.1_RMAL_smoke_I_N7", "lora2rm_awc", lora=True)
        if la is not None:
            d = load("1.1_RMAL_smoke_I_N7") or {}
            a = (d.get("by_arm") or {}).get("lora2rm_awc") or {}
            lr = ref_run(f"1.1_GSCALE_{SMOKE_BUNDLE}_lora2rm", "lora2rm", lora=True)
            res["lora2rm_awc"] = {k: la.get(k) for k in ("judged", "why_not_judged", "retention", "general_kept", "ppl_pct",
                                                          "mmlu", "lora_regrade")} | {
                "selection": {k: v for k, v in (a.get("selection") or {}).items() if k not in ("val_base",)},
                "merge_flops": a.get("merge_flops"), "sessions_same_as_lora2rm": (lr or {}).get("sessions_sha") == la["sessions_sha"],
                "lora2rm_l0": lr and {k: lr.get(k) for k in ("run", "retention", "general_kept", "ppl_pct", "mmlu")},
                "max_memory_allocated_gib": d.get("max_memory_allocated_gib")}
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
        return 0
    res = {"tool": "rmanchor_read", "plan": "records/results/2026-12-05_1.1_RegMean_앵커_계획.md", "by_arm": {}}
    for arm in ARMS:
        br = {b: bundle_reading(b, arm) for b in BUNDLES}
        stands = {}
        for n, bs in NS.items():
            ok = [br[b].get("pass_C1_C3") for b in bs]
            stands[str(n)] = (all(x is True for x in ok) if all(x is not None for x in ok) else None)
        p1 = {}
        for n, bs in NS.items():
            if any(br[b].get("state") == "not run" or not br[b].get("judged") for b in bs):
                p1[str(n)] = None
                continue
            grid = [k for k in br[bs[0]]["curve"] if k != "0" and all(k in br[b]["curve"] for b in bs)]
            hits = [k for k in grid if all(br[b]["curve"][k]["C1"] and br[b]["curve"][k]["C2"] for b in bs)]
            p1[str(n)] = {"holds": bool(hits), "l0_with_C1_C2_both_chains": hits}
        b20 = NS[20]
        if all(br[b].get("judged") for b in b20):
            p2 = all(br[b].get("C3") for b in b20)
            grid = [k for k in br[b20[0]]["curve"] if k != "0" and all(k in br[b]["curve"] for b in b20)]
            all3 = [k for k in grid if all(br[b]["curve"][k]["C1"] and br[b]["curve"][k]["C2"] and br[b]["curve"][k]["C3"]
                                           for b in b20)]
            fals = {"falsified": not all3, "l0_with_C1_C2_C3_both_N20_chains": all3}
        else:
            p2, fals = None, None
        res["by_arm"][arm] = {"bundles": br, "stands_by_N": stands, "P1": p1, "P2_C3_at_primary_both_N20": p2,
                              "falsification_N20": fals}
    res["P3_off_wiki"] = p3_reading()
    res["lora2rm_awc"] = {b: lora_awc_bundle(b) for b in BUNDLES}                           # §7
    res["like_for_like"] = {b: like_for_like(b) for b in BUNDLES}
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
