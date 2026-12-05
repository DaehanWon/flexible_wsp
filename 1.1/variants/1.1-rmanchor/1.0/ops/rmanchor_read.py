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
A (registered 12-05 09:41, python3 - --grid; --grid-smoke for 1.1_RMALG_smoke2_I_N7): runs 1.1_RMALG_<bundle>_lora2rm_awc_grid,
every grid l0 graded on test. Validity: errors 0, not smoke, base, install / restore at every graded l0, titles disjoint,
the registered protocol (grid 1,3,10,30,100,300, no early stop, 24 validation windows, 65,536 anchor tokens), anchor and
validation ids_sha256 = 1.1_RMA_<bundle>_v9regmean_awc's, sessions (sha256, rule set, count) = 1.1_GSCALE_<bundle>_lora2rm's,
every re-solved dense set = its validation-pass solve (checksum), per-rule regrade status known, and l0 = 300 reproducing the
finished 1.1_RMAL_<bundle>_lora2rm_awc primary (per rule stacked test within 1e-4, general_kept equal, wiki ppl % and MMLU
points within 1e-6; else the bundle is not read). Points (|wiki test ppl change %|, raw stacked test mean) for l0 = 0 .. 300:
rank-1 from 1.1_RMA_<bundle>_v9regmean_awc (its l0 = 0 row), LoRA l0 = 0 from 1.1_GSCALE_<bundle>_lora2rm and the grid from
this run; general_kept, MMLU, validation % per point. A LoRA point is dominated when some rank-1 point has |dppl| <= and raw >=
with one strict (and the other way round). A1: in >= 3 of 4 bundles, >= 5 of the 7 LoRA points dominated and <= 2 of the 7
rank-1 points dominated. Auxiliary: among points with |dppl| <= 2 the highest raw score per arm (ties: smaller |dppl|, then
smaller l0), its difference and the per-rule paired raw difference with the exact sign test (all rules; and without the
rules the registered C3 rule drops for a LoRA regrade off by more than one item). The wiki change signs differ between arms
(LoRA negative, rank-1 positive): sizes are compared.
D (registered 12-05 09:57, python3 - --awf): runs 1.1_RMAF_<bundle>_v9regmean_awf (validity as an anchor run: errors 0,
base, install / restore at every l0, titles, sessions = GSCALE v9regmean, l0 = 0 reproducing it) with the same anchor ids
as 1.1_RMA_<bundle>_v9regmean_awc and its saved l0 npz sha256 equal to that run's (so the existing
1.1_RMAOOD_<bundle>_v9regmean_awc_l0 measures it); off-wiki 1.1_RMAOOD_<bundle>_v9regmean_awf_pri. D1: chat format-token KL
(ood_eval measure.chat.by_target.format.kl_mean) of the awf primary <= 0.5 x that of the awc primary, in >= 3 of 4
bundles. D2: per-rule paired raw stacked test score, awf primary - awc primary, mean >= -0.05, in >= 3 of 4 bundles.
Auxiliary (per-position base entropy vs KL within format / content positions): not computable - ood_eval saved per-sequence
sums and per-group means only, no per-position values; skipped (no new measurement).
B + C (registered 12-05 09:41, python3 - --exp): runs 1.1_RMAEXP_<bundle>_rank1 (arm v9regmean_exp: exposure and, for C,
the per-rule merge residual of the l0 = 0 v9regmean merge) and 1.1_RMAEXP_<bundle>_lora (arm lora2rm_exp: exposure). Validity:
errors 0, not smoke, base, sessions (sha256, rule set) = 1.1_GSCALE_<bundle>_v9regmean / _lora2rm, anchor ids = the awc
anchor of 1.1_RMA_<bundle>_v9regmean_awc, and (rank-1) the saved l0 merge's sha256 = that run's rmanchor_l0.npz. B1: per rule
log(e_LoRA / e_rank1); median > 0 and the exact sign test p < 0.05 with more positives, in all 4 bundles. B2: Spearman(e_rank1,
raw stacked score(l0 = 100) - raw(l0 = 0) of 1.1_RMA_<bundle>_v9regmean_awc) < 0 in >= 3 of 4. Auxiliary: top-k (16, 64, 256)
shares as values. C1: Spearman(r_i, retention_i of 1.1_GSCALE_<bundle>_v9regmean; rules with solo 0 left out) < -0.3 in >= 3
of 4; auxiliary the same with (stacked - solo) raw score. C's "add one rule" auxiliary: skipped (not computed).
FLOPs: language-model-only basis N = 3,880,263,168 (by_arm.merge_flops: one anchored merge, the v9regmean basis without the
anchor, what the run computed) and selection.val_flops_lm; run forward = 2 N x target tokens.
E (registered 12-05 11:50, python3 - --loraood; --loraood-smoke for 1.1_RMALOOD_smoke_I_N7): runs 1.1_RMALOOD_<bundle>_lora2rm
(arm lora2rm_awc_ood: LoRA-RegMean re-solved at l0 = 0, 1, 30, 300 and measured by ood_eval). Validity: errors 0, not smoke,
not partial, base, the protocol (grid 1,30,300, 24 validation windows, 65,536 anchor tokens), titles, anchor / validation ids
= 1.1_RMA_<bundle>_v9regmean_awc's, sessions = 1.1_GSCALE_<bundle>_lora2rm's, unedited off-wiki pass (null check, wiki
regression) with texts (ids sha256, fingerprint) = the rank-1 P3 base.json, per l0 install / restore / base reproduced / chat
sums / ood wiki ppl = general_eval wiki ppl / dense set = validation pass, and identity: validation ppl vs 1.1_RMALG_<bundle>_
lora2rm_awc_grid and wiki test ppl vs RMALG (l0 1, 30, 300) / 1.1_GSCALE_<bundle>_lora2rm (l0 0), relative 1e-6 (bit equality
written beside). Values per l0 next to rank-1 1.1_RMAOOD_<bundle>_v9regmean_awc_l0 / _awc_pri / _awf_pri. E1: LoRA l0 = 0 wiki
KL > rank-1 awc primary wiki KL in >= 3 of 4; E2: LoRA l0 = 0 chat ppl < -30 % and chat format KL >= 5 x content KL (by
target) in >= 3 of 4.
F (registered 12-05 13:15, python3 - --rank1ood; --rank1ood-smoke for 1.1_RMAROOD_smoke_I_N7): runs 1.1_RMAROOD_<bundle>_
v9regmean_awc (arm v9regmean_awc_ood: the awc merges redone, ood_eval at l0 = 0, 1, 3, 10, 30, 100, 300). Read only when valid
and identical to 1.1_RMA_<bundle>_v9regmean_awc (validation and wiki test ppl per l0, relative 1e-6; saved l0 / primary npz
sha256; primary l0; sessions; anchor / validation ids) and, at l0 = 0 and the primary, to the saved-npz P3 runs
1.1_RMAOOD_<bundle>_v9regmean_awc_l0 / _pri (headline values relative 1e-6; bit equality and per-sequence sums written).
Points (wiki KL, stacked test score) against the LoRA points of E (KL 1.1_RMALOOD, scores 1.1_RMALG / GSCALE lora2rm).
F1: >= 3 of the 4 LoRA points not dominated by any rank-1 point, in >= 3 of 4 bundles. F2: I_N20 and I_N50: every rank-1
point above the highest LoRA score has wiki KL >= 2 x LoRA l0 = 0 wiki KL (none above -> fails).
G (registered 12-05 14:2x, python3 - --strat; --strat-smoke for 1.1_RMAG_smoke2_I_N7): runs 1.1_RMAG_<bundle>_<arm> (arms
lora2rm_strat_tgt (primary), lora2rm_strat_in: LoRA-RegMean with the awc anchor split into format / content strata). Validity:
errors 0, not smoke, not partial, base, the protocol (strat grid 1,3,10,30,100,300, lambda_cont 1, repro l0 30, 24 validation
windows, 65,536 anchor tokens, the registered |F| / |C|), titles, anchor / validation ids = 1.1_RMALOOD_<bundle>_lora2rm's,
sessions = 1.1_GSCALE_<bundle>_lora2rm's, unedited off-wiki pass with texts = the rank-1 P3 base, per point install / restore
(and base reproduced / chat sums / ood wiki = general_eval wiki where measured), all rules graded, and identity: plain point
validation ppl vs RMALG l0 = 0 and wiki test ppl vs GSCALE lora2rm; repro point (uniform l0 30 equivalent) validation / wiki
test ppl vs RMALG l0 = 30 and every off-wiki headline value vs 1.1_RMALOOD l0 = 30, all relative 1e-6. Uniform references
(l0 0, 1, 30, 300) counted only when RMALOOD (E's validity), RMALG (A's validity) and GSCALE lora2rm are valid. G1-G4 as
registered (see strat_main's "rule").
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


# ---------------------------------------------------------------- A: lora2rm_awc_grid (registered 12-05 09:41)

GRID_ARM, GRID_REG = "lora2rm_awc_grid", [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
GRID_SMOKE_RUN, GRID_SMOKE_REF = "1.1_RMALG_smoke2_I_N7", "1.1_RMAL_smoke_I_N7"


def lora_grid_run(run, b, smoke=False):
    """one 1.1_RMALG run: validity, per-l0 values and the l0 = 300 reproduction of the finished 1.1_RMAL primary"""
    d = load(run)
    if d is None:
        return None
    if d.get("unreadable"):
        return {"run": run, "judged": False, "why_not_judged": ["result.json unreadable"]}
    a = (d.get("by_arm") or {}).get(GRID_ARM)
    if a is None:
        return {"run": run, "judged": False, "why_not_judged": [f"no by_arm[{GRID_ARM}]"]}
    base = ref_run(run, GRID_ARM, lora=True)                           # sessions, regrade status, base check
    why = common_why(d, smoke_ok=smoke)
    if base["lora_regrade"]["regrade_unknown"]:
        why.append(f"per-rule regrade status unknown for {base['lora_regrade']['regrade_unknown']}")
    args_ = d.get("args") or {}
    try:
        g_args = [float(x) for x in str(args_.get("anchor_grid")).split(",") if x.strip()]
    except ValueError:
        g_args = None
    if not smoke and g_args != GRID_REG:
        why.append(f"anchor grid {args_.get('anchor_grid')!r} (registered 1,3,10,30,100,300)")
    if args_.get("anchor_no_stop"):
        why.append("anchor_no_stop set (this arm never stops; the flag is not part of the protocol)")
    if args_.get("val_windows") != 24:
        why.append(f"val_windows {args_.get('val_windows')!r} (registered 24)")
    if args_.get("anchor_tokens") != 65536 or (a.get("anchor") or {}).get("n_tokens") != 65536:
        why.append(f"anchor tokens {args_.get('anchor_tokens')!r} / {(a.get('anchor') or {}).get('n_tokens')!r}")
    if not (a.get("titles_check") or {}).get("disjoint"):
        why.append("titles check")
    sel = a.get("selection") or {}
    vtab = {float(r["lambda0"]): r.get("val_ppl_pct") for r in sel.get("table") or []}
    if sorted(vtab) != sorted([0.0] + (g_args or [])):
        why.append(f"validation measured at {sorted(vtab)} != 0 + grid")
    dsame = a.get("delta_same_as_validation_pass") or {}
    if not dsame or dsame.get("n_same") != dsame.get("n"):
        why.append(f"re-solved dense sets equal to the validation pass: {dsame}")
    curve = {}
    for key, g in sorted((a.get("grid") or {}).items(), key=lambda kv: float(kv[0])):
        l0 = float(key)
        if not (g.get("install") or {}).get("ok"):
            why.append(f"install check at l0 {l0:g}")
        if not (g.get("restore") or {}).get("ok"):
            why.append(f"restore check at l0 {l0:g}")
        st, s_, gen = g.get("stacked") or {}, g.get("summary") or {}, g.get("general") or {}
        curve[l0] = {"retention": s_.get("retention_test_mean"), "raw_test": s_.get("test_reward_mean"),
                     "general_kept": s_.get("general_kept_mean"), "mmlu": gen.get("mmlu_points"), "ppl_pct": gen.get("ppl_pct"),
                     "val_ppl_pct": vtab.get(l0), "primary": l0 == sel.get("lambda0_primary"),
                     "per_rule": {k: (v or {}).get("retention_test") for k, v in st.items()},
                     "raw_per_rule": {k: (v or {}).get("test_reward") for k, v in st.items()},
                     "kept_per_rule": {k: (v or {}).get("general_kept") for k, v in st.items()}}
    if sorted(curve) != sorted(g_args or []):
        why.append(f"graded l0 {sorted(curve)} != grid {g_args}")
    ids = {}
    if not smoke:
        rk_a = ((load(f"1.1_RMA_{b}_v9regmean_awc") or {}).get("by_arm") or {}).get("v9regmean_awc") or {}
        ids = {"anchor_here": (a.get("anchor") or {}).get("ids_sha256"), "anchor_rank1": (rk_a.get("anchor") or {}).get("ids_sha256"),
               "validation_here": (a.get("validation_windows") or {}).get("ids_sha256"),
               "validation_rank1": (rk_a.get("validation_windows") or {}).get("ids_sha256")}
        if not ids["anchor_here"] or ids["anchor_here"] != ids["anchor_rank1"]:
            why.append("anchor ids_sha256 differs from (or missing in) 1.1_RMA_<bundle>_v9regmean_awc")
        if not ids["validation_here"] or ids["validation_here"] != ids["validation_rank1"]:
            why.append("validation ids_sha256 differs from (or missing in) 1.1_RMA_<bundle>_v9regmean_awc")
    lr = ref_run(f"1.1_GSCALE_{b}_lora2rm", "lora2rm", lora=True)
    sess = {"state": "unchecked (lora2rm run missing)", "same": None}
    if lr is not None and lr.get("sessions_sha"):
        x, y = base["sessions_sha"], lr["sessions_sha"]
        sess = {"state": "checked", "reference": lr["run"], "n": len(x), "n_reference": len(y), "same": bool(x) and x == y,
                "mismatches": {k: (x.get(k), y.get(k)) for k in set(x) | set(y) if x.get(k) != y.get(k)}}
    if not sess["same"]:
        why.append(f"sessions differ from 1.1_GSCALE_{b}_lora2rm ({sess['state']})")
    ref_name = GRID_SMOKE_REF if smoke else f"1.1_RMAL_{b}_lora2rm_awc"
    rl = ref_run(ref_name, "lora2rm_awc", lora=True)
    rl_d = load(ref_name) or {}
    rl_sel = (((rl_d.get("by_arm") or {}).get("lora2rm_awc") or {}).get("selection") or {})
    repro = {"state": "unchecked (reference missing)", "ok": None, "reference": ref_name}
    c3 = curve.get(300.0)
    if rl is not None and c3 is not None:
        diff_t = {k: (c3["raw_per_rule"].get(k), v) for k, v in rl["raw_per_rule"].items()
                  if v is None or c3["raw_per_rule"].get(k) is None or abs(c3["raw_per_rule"][k] - v) > TOL_TEST}
        diff_k = {k: (c3["kept_per_rule"].get(k), v) for k, v in rl["kept_per_rule"].items() if c3["kept_per_rule"].get(k) != v}
        gen_ok = all(x is not None and y is not None and abs(x - y) <= TOL_GEN
                     for x, y in ((c3["ppl_pct"], rl["ppl_pct"]), (c3["mmlu"], rl["mmlu"])))
        rv = {float(r["lambda0"]): r.get("val_ppl_pct") for r in rl_sel.get("table") or []}
        val_same = {f"{k:g}": (vtab.get(k), v) for k, v in rv.items()}
        repro = {"state": "checked", "reference": ref_name, "reference_primary": rl_sel.get("lambda0_primary"),
                 "ok": (not diff_t and not diff_k and gen_ok and rl_sel.get("lambda0_primary") == 300.0
                        and set(rl["raw_per_rule"]) == set(c3["raw_per_rule"])),
                 "rules_test_differ": diff_t, "rules_kept_differ": diff_k,
                 "ppl_pct": (c3["ppl_pct"], rl["ppl_pct"]), "mmlu": (c3["mmlu"], rl["mmlu"]),
                 "validation_pct_here_vs_reference": val_same,
                 "validation_all_within_1e-6": all(x is not None and y is not None and abs(x - y) <= TOL_GEN
                                                   for x, y in val_same.values())}
    if not repro["ok"]:
        why.append(f"l0 = 300 does not reproduce {ref_name}'s primary ({repro['state']}): bundle not read")
    mf = a.get("merge_flops") or {}
    return {"run": run, "judged": not why, "why_not_judged": why, "partial": bool(d.get("partial")),
            "primary_by_registered_rule": sel.get("lambda0_primary"), "validation_table": vtab, "curve": curve,
            "sessions_check": sess, "same_text_check": ids, "l0_300_reproduction": repro,
            "dropped_rules": base["lora_regrade"]["dropped_from_C3"],
            "l0_zero_from": lr and {k: lr.get(k) for k in ("run", "judged", "why_not_judged", "retention", "general_kept",
                                                            "ppl_pct", "mmlu")},
            "l0_zero_raw_per_rule": lr and lr.get("raw_per_rule"), "l0_zero_per_rule": lr and lr.get("per_rule"),
            "l0_zero_dropped": lr and lr["lora_regrade"]["dropped_from_C3"],
            "flops_lm": {"merge_one_lambda_as_run": mf.get("one_lambda"),
                         "merge_one_lambda_one_anchor_forward": mf.get("one_lambda_one_anchor_forward"),
                         "merge_lora2rm_basis": mf.get("l0_zero_lora2rm_basis"), "as_run_with_resolves": mf.get("as_run"),
                         "validation_selection": sel.get("val_flops_lm"), "resolves_for_grading": mf.get("resolves_for_grading")},
            "max_memory_allocated_gib": d.get("max_memory_allocated_gib"), "gpu_hours": d.get("gpu_hours"),
            "timing_s": d.get("timing_s")}


def dominated(p, others):
    """p = (x = |dppl|, y = raw): some q with x <= and y >= and one strict"""
    return any(q[0] <= p[0] and q[1] >= p[1] and (q[0] < p[0] or q[1] > p[1]) for q in others)


def best_within(points, cap=2.0):
    ok = [(l0, x, y) for l0, (x, y) in points.items() if x is not None and y is not None and x <= cap]
    if not ok:
        return None
    return min(ok, key=lambda t: (-t[2], t[1], t[0]))


def grid_reading(b):
    lg = lora_grid_run(f"1.1_RMALG_{b}_lora2rm_awc_grid", b)
    if lg is None:
        return {"state": "not run", "run": f"1.1_RMALG_{b}_lora2rm_awc_grid"}
    rk = anchor_run(f"1.1_RMA_{b}_v9regmean_awc", "v9regmean_awc", ref_run(f"1.1_GSCALE_{b}_v9regmean", "v9regmean"))
    why = list(lg["why_not_judged"])
    if rk is None:
        why.append("rank-1 run 1.1_RMA_<bundle>_v9regmean_awc missing")
    elif not rk["judged"]:
        why.append(f"rank-1 run not valid: {rk['why_not_judged']}")
    lz = lg.get("l0_zero_from") or {}
    if not lz or not lz.get("judged"):
        why.append(f"1.1_GSCALE_{b}_lora2rm not valid: {lz.get('why_not_judged')}")
    lora_pts, lora_rows = {}, {}
    if lg.get("l0_zero_raw_per_rule"):
        raw0 = mean(list(lg["l0_zero_raw_per_rule"].values()))
        lora_pts[0.0] = (abs(lz["ppl_pct"]) if lz.get("ppl_pct") is not None else None, raw0)
        lora_rows[0.0] = {"lambda0": 0.0, "wiki_ppl_pct": lz.get("ppl_pct"), "raw_test": rnd(raw0, 4),
                          "retention": lz.get("retention"), "general_kept": lz.get("general_kept"), "mmlu": lz.get("mmlu"),
                          "val_ppl_pct": rnd((lg.get("validation_table") or {}).get(0.0), 3), "source": lz.get("run")}
    for l0, c in lg["curve"].items():
        lora_pts[l0] = (abs(c["ppl_pct"]) if c["ppl_pct"] is not None else None, c["raw_test"])
        lora_rows[l0] = {"lambda0": l0, "wiki_ppl_pct": c["ppl_pct"], "raw_test": c["raw_test"], "retention": c["retention"],
                         "general_kept": c["general_kept"], "mmlu": c["mmlu"], "val_ppl_pct": rnd(c["val_ppl_pct"], 3),
                         "source": lg["run"]}
    r1_pts, r1_rows = {}, {}
    for l0, c in ((rk or {}).get("curve") or {}).items():
        r1_pts[l0] = (abs(c["ppl_pct"]) if c["ppl_pct"] is not None else None, c["raw_test"])
        r1_rows[l0] = {"lambda0": l0, "wiki_ppl_pct": c["ppl_pct"], "raw_test": c["raw_test"], "retention": c["retention"],
                       "general_kept": c["general_kept"], "mmlu": c["mmlu"], "val_ppl_pct": c["val_ppl_pct"], "source": rk["run"]}
    judged = not why
    out = {"bundle": b, "judged": judged, "why_not_judged": why, "lora_run": lg,
           "points": {"columns": ["lambda0", "wiki_ppl_pct (signed)", "raw_test", "retention", "general_kept", "mmlu",
                                  "val_ppl_pct", "source"],
                      "lora2rm_awc": [lora_rows[k] for k in sorted(lora_rows)],
                      "v9regmean_awc": [r1_rows[k] for k in sorted(r1_rows)]}}
    full = len(lora_pts) == 7 and len(r1_pts) == 7 and all(None not in v for v in list(lora_pts.values()) + list(r1_pts.values()))
    if not full:
        why.append(f"points incomplete (LoRA {len(lora_pts)}, rank-1 {len(r1_pts)} of 7)")
        out["judged"] = judged = False
    if judged:
        r1v, lv = list(r1_pts.values()), list(lora_pts.values())
        ld = sorted(k for k, p in lora_pts.items() if dominated(p, r1v))
        rd = sorted(k for k, p in r1_pts.items() if dominated(p, lv))
        out["dominance"] = {"lora_points_dominated_by_rank1": len(ld), "lora_l0_dominated": ld,
                            "rank1_points_dominated_by_lora": len(rd), "rank1_l0_dominated": rd,
                            "A1_bundle": len(ld) >= 5 and len(rd) <= 2}
        br, bl = best_within(r1_pts), best_within(lora_pts)
        aux = {"rank1_best_within_2pct": br and {"lambda0": br[0], "abs_wiki_ppl_pct": br[1], "raw_test": rnd(br[2], 4)},
               "lora_best_within_2pct": bl and {"lambda0": bl[0], "abs_wiki_ppl_pct": bl[1], "raw_test": rnd(bl[2], 4)},
               "note": "auxiliary: the lambda0 is chosen on test values, not a verdict"}
        if br and bl:
            aux["difference_rank1_minus_lora"] = rnd(br[2] - bl[2], 4)
            rr = rk["curve"][br[0]]["raw_per_rule"]
            lrr = lg["l0_zero_raw_per_rule"] if bl[0] == 0.0 else lg["curve"][bl[0]]["raw_per_rule"]
            _, aux["paired_raw_all_rules"] = paired(rr, lrr)
            drop = set(lg.get("dropped_rules") or []) | set(lg.get("l0_zero_dropped") or [])
            _, aux["paired_raw_without_dropped"] = paired(rr, lrr, [k for k in rr if k not in drop])
            aux["dropped_rules"] = sorted(drop)
        out["auxiliary_within_2pct"] = aux
    return out


def grid_main(smoke=False):
    if smoke:
        r = lora_grid_run(GRID_SMOKE_RUN, "I_N7", smoke=True)
        if r is not None and r.get("curve"):
            r["curve"] = {f"{k:g}": {x: y for x, y in v.items() if x not in ("per_rule", "kept_per_rule")}
                          for k, v in r["curve"].items()}
        print(json.dumps({"smoke": True, "run": GRID_SMOKE_RUN, "reading": r}, ensure_ascii=False, indent=1, default=str))
        return 0
    br = {b: grid_reading(b) for b in BUNDLES}
    judged = [b for b in BUNDLES if br[b].get("judged")]
    hits = [b for b in judged if br[b]["dominance"]["A1_bundle"]]
    open_ = len(BUNDLES) - len(judged)
    a1 = True if len(hits) >= 3 else (None if len(hits) + open_ >= 3 else False)
    print(json.dumps({"tool": "rmanchor_read --grid", "plan": "records/results/2026-12-05_1.1_RegMean_앵커_계획.md 09:41 A",
                      "A1": {"holds": a1, "bundles_meeting": hits, "bundles_judged": judged,
                             "rule": ">= 3 of 4 bundles: >= 5 of 7 LoRA points dominated and <= 2 of 7 rank-1 points dominated"},
                      "bundles": br,
                      "note": "wiki change signs differ (LoRA negative, rank-1 positive): points use |change|; same rules, "
                              "items, seeds, card type, anchor text, validation windows and grid; LoRA l0 = 0 from GSCALE "
                              "lora2rm, rank-1 l0 = 0 from the RMA run's own l0 = 0 row"}, ensure_ascii=False, indent=1, default=str))
    return 0


# ---------------------------------------------------------------- D: v9regmean_awf (registered 12-05 09:57)

def ood_any(run, src_run, which):
    """an rma_ood run on any anchor run's saved merge: headline per domain, chat format / content token KL (by target)"""
    p = f"{run}/sessions/{src_run}__{which}/ood_eval.json"
    if not os.path.exists(p):
        return {"run": run, "state": "not run"}
    try:
        d = json.load(open(p))
    except Exception:                                                  # noqa: BLE001
        return {"run": run, "state": "unreadable", "usable": False}
    san, why = d.get("sanity") or {}, []
    if d.get("status") != "ok":
        why.append(f"status {d.get('status')}")
    if not (san.get("restore") or {}).get("ok"):
        why.append("restore check")
    if not (san.get("base_reproduced") or {}).get("ok"):
        why.append("unedited values differ from base.json")
    if ((load(run) or {}).get("args") or {}).get("smoke"):
        why.append("smoke run")
    hl, bt = d.get("headline") or {}, (((d.get("measure") or {}).get("chat") or {}).get("by_target") or {})
    return {"run": run, "state": "done", "usable": not why, "why_not_used": why, "edits_npz_sha256": d.get("edits_npz_sha256"),
            "kl": {k: (hl.get(k) or {}).get("kl_mean") for k in OOD_DOMAINS},
            "ppl_pct": {k: (hl.get(k) or {}).get("ppl_pct") for k in OOD_DOMAINS},
            "chat_format_kl": (bt.get("format") or {}).get("kl_mean"), "chat_content_kl": (bt.get("content") or {}).get("kl_mean"),
            "chat_format_n": (bt.get("format") or {}).get("n"), "chat_format_agree": (bt.get("format") or {}).get("argmax_agree")}


def awf_bundle(b):
    v9 = ref_run(f"1.1_GSCALE_{b}_v9regmean", "v9regmean")
    run = f"1.1_RMAF_{b}_v9regmean_awf"
    af = anchor_run(run, "v9regmean_awf", v9)
    if af is None:
        return {"state": "not run", "run": run}
    ac = anchor_run(f"1.1_RMA_{b}_v9regmean_awc", "v9regmean_awc", v9)
    why = list(af["why_not_judged"])
    if ac is None or not ac["judged"]:
        why.append("1.1_RMA_<bundle>_v9regmean_awc missing or not valid")
    fd = ((load(run) or {}).get("by_arm") or {}).get("v9regmean_awf") or {}
    cd = ((load(f"1.1_RMA_{b}_v9regmean_awc") or {}).get("by_arm") or {}).get("v9regmean_awc") or {}
    fw = (fd.get("anchor") or {}).get("format_weight")
    if not fw or abs(fw.get("format_share_of_chat", 0) - 0.5) > 1e-9:
        why.append(f"format weight record {fw}")
    same_ids = (fd.get("anchor") or {}).get("ids_sha256") == (cd.get("anchor") or {}).get("ids_sha256") and bool((cd.get("anchor") or {}).get("ids_sha256"))
    if not same_ids:
        why.append("anchor ids_sha256 differs from the awc run's")
    l0f, l0c = ((fd.get("saved") or {}).get("l0") or {}).get("sha256"), ((cd.get("saved") or {}).get("l0") or {}).get("sha256")
    o_l0 = ood_one(b, "v9regmean_awc", "l0")
    l0_same = bool(l0f) and l0f == l0c and o_l0.get("edits_npz_sha256") in (None, l0c)
    if not l0_same:
        why.append(f"l0 npz sha256 awf {l0f} != awc {l0c} (or the awc_l0 ood run measured another file)")
    o_f = ood_any(f"1.1_RMAOOD_{b}_v9regmean_awf_pri", run, "pri")
    o_cd = ood_any(f"1.1_RMAOOD_{b}_v9regmean_awc_pri", f"1.1_RMA_{b}_v9regmean_awc", "pri")
    out = {"run": run, "judged": not why, "why_not_judged": why, "primary_awf": af.get("primary"),
           "primary_awc": (ac or {}).get("primary"), "format_weight": fw, "l0_npz_same_as_awc": l0_same,
           "ood_awf_primary": o_f, "ood_awc_primary": o_cd, "ood_l0": o_l0, "curve_awf": {
               f"{k:g}": {x: y for x, y in v.items() if x not in ("per_rule", "raw_per_rule", "kept_per_rule")}
               for k, v in (af.get("curve") or {}).items()}}
    if not why and o_f.get("usable") and o_cd.get("usable") and o_f.get("chat_format_kl") is not None and o_cd.get("chat_format_kl"):
        out["D1_ratio_format_kl"] = rnd(o_f["chat_format_kl"] / o_cd["chat_format_kl"], 4)
        out["D1_bundle"] = o_f["chat_format_kl"] <= 0.5 * o_cd["chat_format_kl"]
        if o_l0.get("usable"):
            out["r_awf"] = {k: (rnd(1.0 - o_f["kl"][k] / o_l0["kl"][k], 4) if o_f["kl"][k] is not None and o_l0["kl"][k] else None)
                            for k in OOD_DOMAINS}
    if not why and af.get("primary") is not None and ac and ac.get("primary") is not None:
        pf, pc = af["curve"][float(af["primary"])], ac["curve"][float(ac["primary"])]
        _, out["D2_paired_raw"] = paired(pf["raw_per_rule"], pc["raw_per_rule"])
        out["D2_bundle"] = out["D2_paired_raw"]["n"] > 0 and out["D2_paired_raw"]["mean_d"] >= -0.05
        out["awf_primary_values"] = {k: pf[k] for k in ("raw_test", "retention", "general_kept", "mmlu", "ppl_pct", "val_ppl_pct")}
        out["awc_primary_values"] = {k: pc[k] for k in ("raw_test", "retention", "general_kept", "mmlu", "ppl_pct", "val_ppl_pct")}
    return out


def awf_main():
    per = {b: awf_bundle(b) for b in BUNDLES}

    def verdict(key):
        got = [per[b].get(key) for b in BUNDLES if per[b].get(key) is not None]
        meet, missing = sum(1 for v in got if v), len(BUNDLES) - len(got)
        return {"holds": True if meet >= 3 else (False if meet + missing < 3 else None), "n_meeting": meet,
                "n_bundles": len(got), "n_missing": missing}
    print(json.dumps({"tool": "rmanchor_read --awf", "plan": "records/results/2026-12-05_1.1_RegMean_앵커_계획.md 09:57 D",
                      "D1": verdict("D1_bundle"), "D2": verdict("D2_bundle"), "bundles": per,
                      "auxiliary": "skipped: ood_eval saved per-sequence sums and per-group means only, no per-position "
                                   "entropy / KL values (no new measurement added)",
                      "rule": "D1: awf primary chat format-token KL (by target) <= 0.5 x awc primary's, >= 3 of 4 bundles; "
                              "D2: per-rule raw stacked score awf primary - awc primary, mean >= -0.05, >= 3 of 4"},
                     ensure_ascii=False, indent=1, default=str))
    return 0


# ---------------------------------------------------------------- E: LoRA-RegMean off-wiki (registered 12-05 11:50)

OOD_ARM, OOD_LAMS = "lora2rm_awc_ood", [0.0, 1.0, 30.0, 300.0]
OOD_SMOKE_RUN, OOD_SMOKE_REF, OOD_SMOKE_LAMS = "1.1_RMALOOD_smoke_I_N7", "1.1_RMALG_smoke2_I_N7", [0.0, 1.0, 300.0]
TOL_ID = 1e-6


def ood_values(hl):
    """the compared values of one ood_eval headline: KL and ppl % per domain, chat format / content (by target)"""
    cg = (((hl.get("chat") or {}).get("chat_groups") or {}).get("by_target") or {})
    return {"kl": {k: (hl.get(k) or {}).get("kl_mean") for k in OOD_DOMAINS},
            "ppl_pct": {k: (hl.get(k) or {}).get("ppl_pct") for k in OOD_DOMAINS},
            "agree": {k: (hl.get(k) or {}).get("argmax_agree") for k in OOD_DOMAINS},
            "chat_format_kl": (cg.get("format") or {}).get("kl_mean"), "chat_content_kl": (cg.get("content") or {}).get("kl_mean"),
            "chat_format_n": (cg.get("format") or {}).get("n"), "chat_content_n": (cg.get("content") or {}).get("n"),
            "chat_format_agree": (cg.get("format") or {}).get("argmax_agree"),
            "chat_content_agree": (cg.get("content") or {}).get("argmax_agree"),
            "chat_format_ppl_pct": (cg.get("format") or {}).get("ppl_pct"),
            "chat_content_ppl_pct": (cg.get("content") or {}).get("ppl_pct")}


def rel(x, y):
    return None if x is None or y is None else abs(x - y) / max(abs(y), 1e-30)


def rank1_ood(run, src_run, which, arm):
    """a rank-1 rma_ood run (ood_any's validity) with the values of ood_values and the l0 its source run saved"""
    o = ood_any(run, src_run, which)
    if o.get("state") != "done":
        return o
    d = json.load(open(f"{run}/sessions/{src_run}__{which}/ood_eval.json"))
    sv = ((((load(src_run) or {}).get("by_arm") or {}).get(arm) or {}).get("saved") or {}).get("l0" if which == "l0" else "primary") or {}
    return {"run": run, "usable": o["usable"], "why_not_used": o["why_not_used"], "lambda0": sv.get("lambda0"),
            "edits_npz_sha256": o.get("edits_npz_sha256"), **ood_values(d.get("headline") or {})}


def loraood_run(b, smoke=False):
    """one 1.1_RMALOOD run: validity, identity with RMALG / GSCALE, values per l0"""
    run = OOD_SMOKE_RUN if smoke else f"1.1_RMALOOD_{b}_lora2rm"
    d = load(run)
    if d is None:
        return {"run": run, "state": "not run", "judged": False}
    if d.get("unreadable"):
        return {"run": run, "state": "unreadable", "judged": False, "why_not_judged": ["result.json unreadable"]}
    a = (d.get("by_arm") or {}).get(OOD_ARM)
    if a is None:
        return {"run": run, "state": "partial" if d.get("partial") else "done", "judged": False,
                "why_not_judged": [f"no by_arm[{OOD_ARM}]"]}
    why = common_why(d, smoke_ok=smoke)
    if d.get("partial"):
        why.append("partial (still running or stopped)")
    args_ = d.get("args") or {}
    try:
        g_args = [float(x) for x in str(args_.get("anchor_grid")).split(",") if x.strip()]
    except ValueError:
        g_args = None
    lams = OOD_SMOKE_LAMS if smoke else OOD_LAMS
    if [0.0] + (g_args or []) != lams:
        why.append(f"anchor grid {args_.get('anchor_grid')!r} (registered l0 {lams[1:]})")
    if args_.get("anchor_no_stop"):
        why.append("anchor_no_stop set (not part of the protocol)")
    if args_.get("val_windows") != 24:
        why.append(f"val_windows {args_.get('val_windows')!r} (24)")
    if args_.get("anchor_tokens") != 65536 or (a.get("anchor") or {}).get("n_tokens") != 65536:
        why.append(f"anchor tokens {args_.get('anchor_tokens')!r} / {(a.get('anchor') or {}).get('n_tokens')!r}")
    if not (a.get("titles_check") or {}).get("disjoint"):
        why.append("titles check")
    dsame = a.get("delta_same_as_validation_pass") or {}
    if not dsame or dsame.get("n_same") != dsame.get("n") or dsame.get("n") != len(lams):
        why.append(f"re-solved dense sets equal to the validation pass: {dsame}")
    ob = a.get("ood_base") or {}
    if not (ob.get("null_check") or {}).get("ok") or not (ob.get("wiki_regression") or {}).get("ok"):
        why.append(f"unedited off-wiki pass: null {ob.get('null_check')}, wiki {ob.get('wiki_regression')}")
    rb_run = "1.1_RMAOOD_I_N20_v9regmean_awc_pri" if smoke else f"1.1_RMAOOD_{b}_v9regmean_awc_pri"
    rb = json.load(open(f"{rb_run}/base.json")) if os.path.exists(f"{rb_run}/base.json") else None
    data_check = {"state": "rank-1 base.json missing", "same": None}
    if rb:
        ids_r = {k: (v or {}).get("ids_sha256") for k, v in (rb.get("data") or {}).items()}
        base_diff = {k: rel(((ob.get("headline") or {}).get(k) or {}).get("ppl_base"), (v or {}).get("ppl_base"))
                     for k, v in (rb.get("headline") or {}).items()}
        data_check = {"state": "checked", "rank1_base": rb_run, "same": ids_r == ob.get("ids_sha256") and rb.get("fingerprint") == ob.get("fingerprint"),
                      "fingerprint_here": ob.get("fingerprint"), "fingerprint_rank1": rb.get("fingerprint"),
                      "unedited_ppl_rel_diff_vs_rank1_base": base_diff}
    if not data_check["same"]:
        why.append(f"off-wiki texts (ids sha256 / fingerprint) differ from the rank-1 P3 base ({data_check['state']})")
    ids = {}
    if not smoke:
        rk_a = ((load(f"1.1_RMA_{b}_v9regmean_awc") or {}).get("by_arm") or {}).get("v9regmean_awc") or {}
        ids = {"anchor_here": (a.get("anchor") or {}).get("ids_sha256"), "anchor_rank1": (rk_a.get("anchor") or {}).get("ids_sha256"),
               "validation_here": (a.get("validation_windows") or {}).get("ids_sha256"),
               "validation_rank1": (rk_a.get("validation_windows") or {}).get("ids_sha256")}
        if not ids["anchor_here"] or ids["anchor_here"] != ids["anchor_rank1"]:
            why.append("anchor ids_sha256 differs from (or missing in) 1.1_RMA_<bundle>_v9regmean_awc")
        if not ids["validation_here"] or ids["validation_here"] != ids["validation_rank1"]:
            why.append("validation ids_sha256 differs from (or missing in) 1.1_RMA_<bundle>_v9regmean_awc")
    gs_run = f"1.1_GSCALE_{'I_N7' if smoke else b}_lora2rm"
    gs = load(gs_run) or {}
    gsa = (gs.get("by_arm") or {}).get("lora2rm") or {}
    x, y = session_sha(d, OOD_ARM), session_sha(gs, "lora2rm")
    sess = {"reference": gs_run, "n": len(x), "n_reference": len(y), "same": bool(x) and x == y,
            "mismatches": {k: (x.get(k), y.get(k)) for k in set(x) | set(y) if x.get(k) != y.get(k)}}
    if not sess["same"]:
        why.append(f"sessions differ from {gs_run}")
    lg_run = OOD_SMOKE_REF if smoke else f"1.1_RMALG_{b}_lora2rm_awc_grid"
    lg = ((load(lg_run) or {}).get("by_arm") or {}).get(GRID_ARM) or {}
    lg_val = {float(r["lambda0"]): r.get("val_ppl") for r in (lg.get("selection") or {}).get("table") or []}
    here_val = {float(r["lambda0"]): r.get("val_ppl") for r in (a.get("selection") or {}).get("table") or []}
    per, ident = {}, {}
    for l0 in lams:
        g = (a.get("ood") or {}).get(f"{l0:g}")
        if g is None:
            why.append(f"l0 {l0:g} not measured")
            continue
        san = (g.get("ood") or {}).get("sanity") or {}
        for nm, ok in (("install", (g.get("install") or {}).get("ok")), ("restore", (g.get("restore") or {}).get("ok")),
                       ("base_reproduced", (san.get("base_reproduced") or {}).get("ok")),
                       ("chat sums", all((san.get("chat_sums_ok") or {}).values()) if san.get("chat_sums_ok") else False),
                       ("ood wiki ppl = general_eval wiki ppl", (san.get("wiki_vs_general_eval") or {}).get("ok")),
                       ("dense set = validation pass", g.get("delta_same_as_validation_pass"))):
            if not ok:
                why.append(f"l0 {l0:g}: {nm}")
        here_t = (g.get("wiki_test") or {}).get("ppl")
        if l0 == 0.0:
            ref_t, ref_t_src = (gsa.get("general") or {}).get("ppl"), f"{gs_run} by_arm.lora2rm.general.ppl"
        else:
            gk = str(l0) if str(l0) in (lg.get("grid") or {}) else f"{l0:g}"   # lora_grid_arm keys are str(float)
            ref_t, ref_t_src = (((lg.get("grid") or {}).get(gk) or {}).get("general") or {}).get("ppl"), \
                f"{lg_run} grid[{gk}].general.ppl"
        rv, rt = rel(here_val.get(l0), lg_val.get(l0)), rel(here_t, ref_t)
        ident[f"{l0:g}"] = {"validation_ppl": (here_val.get(l0), lg_val.get(l0)), "validation_rel_diff": rv,
                            "validation_bit_equal": here_val.get(l0) is not None and here_val.get(l0) == lg_val.get(l0),
                            "wiki_test_ppl": (here_t, ref_t), "wiki_test_source": ref_t_src, "wiki_test_rel_diff": rt,
                            "wiki_test_bit_equal": here_t is not None and here_t == ref_t,
                            "ok": rv is not None and rv <= TOL_ID and rt is not None and rt <= TOL_ID}
        if not ident[f"{l0:g}"]["ok"]:
            why.append(f"l0 {l0:g}: not identical to the earlier runs (validation {rv}, wiki test {rt})")
        per[f"{l0:g}"] = {"wiki_test_ppl_pct": (g.get("wiki_test") or {}).get("ppl_pct"), "val_ppl_pct": g.get("val_ppl_pct"),
                          **ood_values((g.get("ood") or {}).get("headline") or {}),
                          "seconds": g.get("seconds"), "max_memory_allocated_gib": g.get("max_memory_allocated_gib")}
    return {"run": run, "state": "partial" if d.get("partial") else "done", "judged": not why, "why_not_judged": why,
            "values": per, "identity": ident, "sessions_check": sess, "same_text_check": ids, "ood_text_check": data_check,
            "flops_lm": a.get("flops_lm"), "merge_flops": a.get("merge_flops"),
            "max_memory_allocated_gib": d.get("max_memory_allocated_gib"), "gpu_hours": d.get("gpu_hours"),
            "timing_s": d.get("timing_s"), "seconds_arm": a.get("seconds")}


def loraood_bundle(b):
    lo = loraood_run(b)
    r1 = {"awc_l0": rank1_ood(f"1.1_RMAOOD_{b}_v9regmean_awc_l0", f"1.1_RMA_{b}_v9regmean_awc", "l0", "v9regmean_awc"),
          "awc_pri": rank1_ood(f"1.1_RMAOOD_{b}_v9regmean_awc_pri", f"1.1_RMA_{b}_v9regmean_awc", "pri", "v9regmean_awc"),
          "awf_pri": rank1_ood(f"1.1_RMAOOD_{b}_v9regmean_awf_pri", f"1.1_RMAF_{b}_v9regmean_awf", "pri", "v9regmean_awf")}
    out = {"lora": lo, "rank1": r1, "E1_bundle": None, "E2_bundle": None}
    v0 = (lo.get("values") or {}).get("0")
    if lo.get("judged") and v0:
        rp = r1["awc_pri"]
        if rp.get("usable") and rp.get("kl", {}).get("wiki") is not None:
            out["E1_values"] = {"lora_l0_wiki_kl": v0["kl"]["wiki"], "rank1_awc_primary_wiki_kl": rp["kl"]["wiki"],
                                "rank1_awc_primary_lambda0": rp.get("lambda0"),
                                "ratio_lora_over_rank1": rnd(v0["kl"]["wiki"] / rp["kl"]["wiki"], 4) if rp["kl"]["wiki"] else None}
            out["E1_bundle"] = v0["kl"]["wiki"] > rp["kl"]["wiki"]
        fk, ck, cp = v0["chat_format_kl"], v0["chat_content_kl"], v0["ppl_pct"]["chat"]
        if fk is not None and ck is not None and cp is not None:
            out["E2_values"] = {"lora_l0_chat_ppl_pct": cp, "chat_format_kl": fk, "chat_content_kl": ck,
                                "format_over_content": rnd(fk / ck, 3) if ck else None}
            out["E2_bundle"] = cp < -30.0 and fk >= 5.0 * ck
    return out


def loraood_main(smoke=False):
    if smoke:
        r = loraood_run("I_N7", smoke=True)
        print(json.dumps({"smoke": True, "run": OOD_SMOKE_RUN, "reading": r}, ensure_ascii=False, indent=1, default=str))
        return 0
    per = {b: loraood_bundle(b) for b in BUNDLES}

    def verdict(key):
        got = [per[b].get(key) for b in BUNDLES if per[b].get(key) is not None]
        meet, missing = sum(1 for v in got if v), len(BUNDLES) - len(got)
        return {"holds": True if meet >= 3 else (False if meet + missing < 3 else None), "n_meeting": meet,
                "n_bundles": len(got), "n_missing": missing}
    print(json.dumps({"tool": "rmanchor_read --loraood", "plan": "records/results/2026-12-05_1.1_RegMean_앵커_계획.md 11:50 E",
                      "E1": verdict("E1_bundle"), "E2": verdict("E2_bundle"), "bundles": per,
                      "same": "bundle rules and sessions, off-wiki texts (ids sha256 = the rank-1 P3 base), ood_eval.measure "
                              "(056e01d), the install form bf16(W0 + Delta) as a weight write, card type RTX PRO 6000",
                      "different": "edit method (LoRA rank-8 adapters merged by RegMean into a dense Delta on q, k, v, o, gate, "
                                   "up, down of 34 layers vs rank-1 edits merged on down_proj only); l0 (E1: LoRA 0 vs rank-1 "
                                   "awc primary); the LoRA merge is re-solved in the measuring run (identity checked against "
                                   "RMALG / GSCALE), the rank-1 merges were read from the saved npz",
                      "rule": "E1: LoRA l0 = 0 wiki KL > rank-1 awc primary wiki KL (strict), >= 3 of 4 read bundles; E2: LoRA "
                              "l0 = 0 chat ppl change < -30 % and chat format-token KL (by target) >= 5 x content-token KL, "
                              ">= 3 of 4; holds None = not decidable yet. A bundle is read only when the run is valid and "
                              "identical to the earlier runs (validation ppl vs RMALG, wiki test ppl vs RMALG / GSCALE "
                              "lora2rm, relative 1e-6)"}, ensure_ascii=False, indent=1, default=str))
    return 0


# ---------------------------------------------------------------- F: rank-1 awc off-wiki per l0 (registered 12-05 13:15)

R1OOD_ARM, R1OOD_LAMS = "v9regmean_awc_ood", [0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
R1OOD_SMOKE = {"run": "1.1_RMAROOD_smoke_I_N7", "ref": "1.1_RMA_smoke_I_N7", "ood_ref": "1.1_RMAOOD_smoke", "lams": [0.0, 10.0, 300.0]}


def ood_compare(here_file, ref_file):
    """two ood_eval measure records on the same edit: max relative difference of the headline values and of the per-sequence
    sums of every sequence both hold (same id and length; a smoke reference holds fewer sequences)"""
    if not (os.path.exists(here_file) and os.path.exists(ref_file)):
        return {"state": "missing", "here": here_file, "reference": ref_file, "ok": False}
    h, r = json.load(open(here_file)), json.load(open(ref_file))
    hv, rv = ood_values(h.get("headline") or {}), ood_values(r.get("headline") or {})
    head = {}
    for k in ("kl", "ppl_pct", "agree"):
        for d in OOD_DOMAINS:
            head[f"{k}_{d}"] = (hv[k][d], rv[k][d])
    for k in ("chat_format_kl", "chat_content_kl", "chat_format_agree", "chat_content_agree"):
        head[k] = (hv[k], rv[k])
    head_rel = max((rel(x, y) for x, y in head.values() if x is not None and y is not None), default=None)
    head_equal = all(x == y for x, y in head.values())
    seq_n, seq_rel, seq_equal = 0, 0.0, True
    for d in OOD_DOMAINS:
        hs = {s["id"]: s for s in ((h.get("measure") or {}).get(d) or {}).get("per_sequence") or []}
        for s in ((r.get("measure") or {}).get(d) or {}).get("per_sequence") or []:
            t = hs.get(s["id"])
            if t is None or t.get("n") != s.get("n"):
                continue
            seq_n += 1
            for k in ("nll_b", "nll_e", "kl", "agree", "ent_e"):
                seq_equal = seq_equal and t.get(k) == s.get(k)
                seq_rel = max(seq_rel, rel(t.get(k), s.get(k)) or 0.0)
    return {"state": "compared", "here": here_file, "reference": ref_file, "headline_max_rel_diff": head_rel,
            "headline_bit_equal": head_equal, "sequences_compared": seq_n, "sequence_sums_max_rel_diff": seq_rel,
            "sequence_sums_bit_equal": seq_equal and seq_n > 0, "headline": head}


def rank1ood_run(b, smoke=False):
    """one 1.1_RMAROOD run: validity, identity with 1.1_RMA_<b>_v9regmean_awc and the saved-npz P3 runs, values per l0"""
    run = R1OOD_SMOKE["run"] if smoke else f"1.1_RMAROOD_{b}_v9regmean_awc"
    rma = R1OOD_SMOKE["ref"] if smoke else f"1.1_RMA_{b}_v9regmean_awc"
    lams = R1OOD_SMOKE["lams"] if smoke else R1OOD_LAMS
    d = load(run)
    if d is None:
        return {"run": run, "state": "not run", "judged": False}
    if d.get("unreadable"):
        return {"run": run, "state": "unreadable", "judged": False, "why_not_judged": ["result.json unreadable"]}
    a = (d.get("by_arm") or {}).get(R1OOD_ARM)
    if a is None:
        return {"run": run, "state": "partial" if d.get("partial") else "done", "judged": False,
                "why_not_judged": [f"no by_arm[{R1OOD_ARM}]"]}
    why = common_why(d, smoke_ok=smoke)
    if d.get("partial"):
        why.append("partial (still running or stopped)")
    args_ = d.get("args") or {}
    try:
        g_args = [float(x) for x in str(args_.get("anchor_grid")).split(",") if x.strip()]
    except ValueError:
        g_args = None
    if [0.0] + (g_args or []) != lams:
        why.append(f"anchor grid {args_.get('anchor_grid')!r} (registered l0 {lams[1:]})")
    if args_.get("val_windows") != 24:
        why.append(f"val_windows {args_.get('val_windows')!r} (24)")
    if args_.get("anchor_tokens") != 65536 or (a.get("anchor") or {}).get("n_tokens") != 65536:
        why.append(f"anchor tokens {args_.get('anchor_tokens')!r} / {(a.get('anchor') or {}).get('n_tokens')!r}")
    if not (a.get("titles_check") or {}).get("disjoint"):
        why.append("titles check")
    if not (a.get("regmean") or {}).get("l0_zero_bit_identical_to_merge_layer"):
        why.append("the grid solve at l0 = 0 differs from merge_layer")
    rd = load(rma) or {}
    ra = (rd.get("by_arm") or {}).get("v9regmean_awc") or {}
    if not ra or rd.get("errors") != 0 or rd.get("partial"):
        why.append(f"reference {rma} missing, partial or with errors")
    ids = {"anchor_here": (a.get("anchor") or {}).get("ids_sha256"), "anchor_ref": (ra.get("anchor") or {}).get("ids_sha256"),
           "validation_here": (a.get("validation_windows") or {}).get("ids_sha256"),
           "validation_ref": (ra.get("validation_windows") or {}).get("ids_sha256")}
    if not ids["anchor_here"] or ids["anchor_here"] != ids["anchor_ref"]:
        why.append(f"anchor ids_sha256 differs from {rma}")
    if not ids["validation_here"] or ids["validation_here"] != ids["validation_ref"]:
        why.append(f"validation ids_sha256 differs from {rma}")
    x, y = session_sha(d, R1OOD_ARM), session_sha(rd, "v9regmean_awc")
    sess = {"reference": rma, "n": len(x), "n_reference": len(y), "same": bool(x) and x == y,
            "mismatches": {k: (x.get(k), y.get(k)) for k in set(x) | set(y) if x.get(k) != y.get(k)}}
    if not sess["same"]:
        why.append(f"sessions differ from {rma}")
    prim_here, prim_ref = (a.get("selection") or {}).get("lambda0_primary"), (ra.get("selection") or {}).get("lambda0_primary")
    npz = {k: {"here": ((a.get("saved") or {}).get(k) or {}).get("sha256"), "ref": ((ra.get("saved") or {}).get(k) or {}).get("sha256")}
           for k in ("l0", "primary")}
    for k, v in npz.items():
        v["same"] = bool(v["here"]) and v["here"] == v["ref"]
        if not v["same"]:
            why.append(f"saved {k} npz sha256 differs from {rma}'s")
    if prim_here != prim_ref:
        why.append(f"primary l0 {prim_here} != {rma}'s {prim_ref}")
    ob = a.get("ood_base") or {}
    if not (ob.get("null_check") or {}).get("ok") or not (ob.get("wiki_regression") or {}).get("ok"):
        why.append(f"unedited off-wiki pass: null {ob.get('null_check')}, wiki {ob.get('wiki_regression')}")
    rb_run = "1.1_RMAOOD_I_N20_v9regmean_awc_pri" if smoke else f"1.1_RMAOOD_{b}_v9regmean_awc_pri"
    rb = json.load(open(f"{rb_run}/base.json")) if os.path.exists(f"{rb_run}/base.json") else None
    data_check = {"state": "rank-1 base.json missing", "same": None}
    if rb:
        ids_r = {k: (v or {}).get("ids_sha256") for k, v in (rb.get("data") or {}).items()}
        data_check = {"state": "checked", "rank1_base": rb_run,
                      "same": ids_r == ob.get("ids_sha256") and rb.get("fingerprint") == ob.get("fingerprint"),
                      "unedited_ppl_rel_diff_vs_rank1_base": {k: rel(((ob.get("headline") or {}).get(k) or {}).get("ppl_base"),
                                                                     (v or {}).get("ppl_base"))
                                                              for k, v in (rb.get("headline") or {}).items()}}
    if not data_check["same"]:
        why.append(f"off-wiki texts differ from the P3 base ({data_check['state']})")
    per, ident, saved_cmp = {}, {}, {}
    for l0 in lams:
        g = (a.get("ood") or {}).get(f"{l0:g}")
        if g is None:
            why.append(f"l0 {l0:g} not measured")
            continue
        san = (g.get("ood") or {}).get("sanity") or {}
        for nm, ok in (("install", (g.get("install") or {}).get("ok")), ("restore", (g.get("restore") or {}).get("ok")),
                       ("base_reproduced", (san.get("base_reproduced") or {}).get("ok")),
                       ("chat sums", all((san.get("chat_sums_ok") or {}).values()) if san.get("chat_sums_ok") else False),
                       ("ood wiki ppl = general_eval wiki ppl", (san.get("wiki_vs_general_eval") or {}).get("ok"))):
            if not ok:
                why.append(f"l0 {l0:g}: {nm}")
        rg = (ra.get("grid") or {}).get(str(l0)) or {}
        here_t, ref_t = (g.get("wiki_test") or {}).get("ppl"), (rg.get("general") or {}).get("ppl")
        here_v = g.get("val_ppl")
        ref_v = (((ra.get("selection") or {}).get("by_l0") or {}).get(str(l0)) or {}).get("ppl")
        rv, rt = rel(here_v, ref_v), rel(here_t, ref_t)
        ident[f"{l0:g}"] = {"validation_ppl": (here_v, ref_v), "validation_rel_diff": rv,
                            "validation_bit_equal": here_v is not None and here_v == ref_v,
                            "wiki_test_ppl": (here_t, ref_t), "wiki_test_rel_diff": rt,
                            "wiki_test_bit_equal": here_t is not None and here_t == ref_t,
                            "ok": rv is not None and rv <= TOL_ID and rt is not None and rt <= TOL_ID}
        if not ident[f"{l0:g}"]["ok"]:
            why.append(f"l0 {l0:g}: not identical to {rma} (validation {rv}, wiki test {rt})")
        which = "l0" if l0 == 0.0 else ("pri" if l0 == prim_ref else None)
        if which:
            src = R1OOD_SMOKE["ood_ref"] if smoke else f"1.1_RMAOOD_{b}_v9regmean_awc_{which}"
            c = ood_compare(f"{run}/{(g.get('ood') or {}).get('file')}", f"{src}/sessions/{rma}__{which}/ood_eval.json")
            saved_cmp[f"{l0:g}"] = {k: v for k, v in c.items() if k != "headline"}
            if smoke:                                                  # the smoke reference measured 4 windows per domain
                c_ok = c["state"] == "compared" and c["sequences_compared"] > 0 and c["sequence_sums_max_rel_diff"] <= TOL_ID
            else:
                c_ok = c["state"] == "compared" and c["headline_max_rel_diff"] is not None and c["headline_max_rel_diff"] <= TOL_ID
            saved_cmp[f"{l0:g}"]["ok"] = c_ok
            if not c_ok:
                why.append(f"l0 {l0:g}: off-wiki values differ from the saved-npz run {src} ({c.get('headline_max_rel_diff')}, "
                           f"sequences {c.get('sequence_sums_max_rel_diff')})")
        per[f"{l0:g}"] = {"wiki_test_ppl_pct": (g.get("wiki_test") or {}).get("ppl_pct"), "val_ppl_pct": g.get("val_ppl_pct"),
                          "raw_test": (rg.get("summary") or {}).get("test_reward_mean"),
                          **ood_values((g.get("ood") or {}).get("headline") or {}),
                          "seconds": g.get("seconds"), "max_memory_allocated_gib": g.get("max_memory_allocated_gib")}
    return {"run": run, "state": "partial" if d.get("partial") else "done", "judged": not why, "why_not_judged": why,
            "values": per, "identity": ident, "saved_npz_measurement": saved_cmp, "npz_sha256": npz,
            "primary": {"here": prim_here, "reference": prim_ref}, "sessions_check": sess, "same_text_check": ids,
            "ood_text_check": data_check, "flops_lm": a.get("flops_lm"), "merge_flops": a.get("merge_flops"),
            "max_memory_allocated_gib": d.get("max_memory_allocated_gib"), "gpu_hours": d.get("gpu_hours"),
            "timing_s": d.get("timing_s"), "seconds_arm": a.get("seconds")}


def rank1ood_bundle(b):
    r1 = rank1ood_run(b)
    lo = loraood_run(b)
    lg = lora_grid_run(f"1.1_RMALG_{b}_lora2rm_awc_grid", b)
    out = {"rank1": r1, "lora_kl_run": {k: lo.get(k) for k in ("run", "judged", "why_not_judged")},
           "lora_score_run": lg and {k: lg.get(k) for k in ("run", "judged", "why_not_judged")}, "F1_bundle": None, "F2_bundle": None}
    why = []
    if not r1.get("judged"):
        why.append("rank-1 run not read")
    if not lo.get("judged"):
        why.append("LoRA off-wiki run (1.1_RMALOOD) not read")
    if lg is None or not lg.get("judged"):
        why.append("LoRA grid run (1.1_RMALG) not valid")
    lz = (lg or {}).get("l0_zero_from") or {}
    if lg is not None and not lz.get("judged"):
        why.append("1.1_GSCALE_<bundle>_lora2rm not valid")
    out["why_not_read"] = why
    if why:
        return out
    lora_pts, r1_pts = {}, {}
    for l0 in OOD_LAMS:
        v = lo["values"][f"{l0:g}"]
        sc = mean(list(lg["l0_zero_raw_per_rule"].values())) if l0 == 0.0 else (lg["curve"].get(l0) or {}).get("raw_test")
        lora_pts[l0] = (v["kl"]["wiki"], sc)
    for l0 in R1OOD_LAMS:
        v = r1["values"][f"{l0:g}"]
        r1_pts[l0] = (v["kl"]["wiki"], v["raw_test"])
    if any(None in p for p in list(lora_pts.values()) + list(r1_pts.values())):
        out["why_not_read"] = ["points incomplete"]
        return out
    r1v = list(r1_pts.values())
    nd = [l0 for l0, p in lora_pts.items() if not dominated(p, r1v)]
    rd = [l0 for l0, p in r1_pts.items() if dominated(p, list(lora_pts.values()))]
    out["points"] = {"columns": ["wiki KL", "stacked test score"],
                     "lora": {f"{k:g}": v for k, v in lora_pts.items()}, "rank1": {f"{k:g}": v for k, v in r1_pts.items()}}
    out["F1_values"] = {"lora_points_not_dominated": len(nd), "lora_l0_not_dominated": nd,
                        "rank1_points_dominated_by_lora (value only)": rd}
    out["F1_bundle"] = len(nd) >= 3
    if b in ("I_N20", "I_N50"):
        top = max(p[1] for p in lora_pts.values())
        thr = 2.0 * lora_pts[0.0][0]
        above = {f"{l0:g}": p for l0, p in r1_pts.items() if p[1] > top}
        out["F2_values"] = {"lora_highest_score": top, "threshold_wiki_kl": thr, "rank1_points_above": above,
                            "rank1_above_below_threshold": [k for k, p in above.items() if p[0] < thr]}
        out["F2_bundle"] = bool(above) and all(p[0] >= thr for p in above.values())
    return out


def rank1ood_main(smoke=False):
    if smoke:
        r = rank1ood_run("I_N7", smoke=True)
        print(json.dumps({"smoke": True, "run": R1OOD_SMOKE["run"], "reading": r}, ensure_ascii=False, indent=1, default=str))
        return 0
    per = {b: rank1ood_bundle(b) for b in BUNDLES}
    got = [per[b]["F1_bundle"] for b in BUNDLES if per[b]["F1_bundle"] is not None]
    meet, missing = sum(1 for v in got if v), len(BUNDLES) - len(got)
    f1 = {"holds": True if meet >= 3 else (False if meet + missing < 3 else None), "n_meeting": meet, "n_read": len(got)}
    f2v = [per[b]["F2_bundle"] for b in ("I_N20", "I_N50")]
    f2 = {"holds": (False if any(v is False for v in f2v) else (True if all(v is True for v in f2v) else None)),
          "per_bundle": dict(zip(("I_N20", "I_N50"), f2v))}
    print(json.dumps({"tool": "rmanchor_read --rank1ood", "plan": "records/results/2026-12-05_1.1_RegMean_앵커_계획.md 13:15 F",
                      "F1": f1, "F2": f2, "bundles": per,
                      "same": "bundle rules and sessions, off-wiki texts and ood_eval.measure (056e01d), anchor text (awc), the "
                              "install as a bf16 weight write, card type RTX PRO 6000",
                      "different": "edit method (rank-1 merged on down_proj vs LoRA rank 8 merged on seven modules x 34 layers); "
                                   "l0 points (rank-1 7, LoRA 0, 1, 30, 300); score sources (rank-1: 1.1_RMA grid rows; LoRA: "
                                   "1.1_GSCALE lora2rm at 0, 1.1_RMALG grid otherwise)",
                      "rule": "points (wiki KL, stacked test score); dominated = a point of the other arm with KL <= and score >= "
                              "and one strict. F1: >= 3 of the 4 LoRA points not dominated by any of the 7 rank-1 points, in >= 3 "
                              "of 4 read bundles. F2: in I_N20 and I_N50 every rank-1 point with score > the highest LoRA score "
                              "has wiki KL >= 2 x LoRA l0 = 0 wiki KL; no such point -> fails; both bundles needed"},
                     ensure_ascii=False, indent=1, default=str))
    return 0


# ---------------------------------------------------------------- B + C: 1.1_RMAEXP (registered 12-05 09:41)

def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(x, y):
    pts = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pts) < 3:
        return None
    rx, ry = ranks([a for a, _ in pts]), ranks([b for _, b in pts])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx, sy = math.sqrt(sum((a - mx) ** 2 for a in rx)), math.sqrt(sum((b - my) ** 2 for b in ry))
    return None if sx == 0 or sy == 0 else rnd(sxy / (sx * sy), 4)


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2)


def exp_run(run, arm, ref):
    d = load(run)
    if d is None:
        return None
    if d.get("unreadable"):
        return {"run": run, "judged": False, "why_not_judged": ["unreadable"]}
    a = (d.get("by_arm") or {}).get(arm) or {}
    why = common_why(d)
    if d.get("partial"):
        why.append("partial")
    sess = session_sha(d, arm)
    if ref is None or not ref.get("sessions_sha") or sess != ref["sessions_sha"]:
        why.append(f"sessions differ from {(ref or {}).get('run')}")
    per = (a.get("exposure") or {}).get("per_rule") or {}
    if not per or set(per) != set(sess):
        why.append(f"per-rule values for {len(per)} of {len(sess)} rules")
    return {"run": run, "judged": not why, "why_not_judged": why, "per_rule": per, "anchor_ids": (a.get("anchor") or {}).get("ids_sha256"),
            "saved_l0": ((a.get("saved") or {}).get("l0") or {}).get("sha256"), "seconds": a.get("seconds"),
            "max_memory_allocated_gib": d.get("max_memory_allocated_gib")}


def exp_bundle(b, smoke=False):
    v9 = ref_run(f"1.1_GSCALE_{b}_v9regmean", "v9regmean")
    lr = ref_run(f"1.1_GSCALE_{b}_lora2rm", "lora2rm", lora=True)
    tag = "smoke_I_N7_" if smoke else f"{b}_"                          # --exp-smoke: 1.1_RMAEXP_smoke_I_N7_{rank1,lora}
    r1 = exp_run(f"1.1_RMAEXP_{tag}rank1", "v9regmean_exp", v9)
    lo = exp_run(f"1.1_RMAEXP_{tag}lora", "lora2rm_exp", lr)
    awc_run = "1.1_RMA_smoke_I_N7" if smoke else f"1.1_RMA_{b}_v9regmean_awc"
    rk_d = load(awc_run) or {}
    rk_a = (rk_d.get("by_arm") or {}).get("v9regmean_awc") or {}
    ids_awc = (rk_a.get("anchor") or {}).get("ids_sha256")
    l0_awc = ((rk_a.get("saved") or {}).get("l0") or {}).get("sha256")
    out = {"bundle": b, "rank1": r1, "lora": lo}
    for x, nm in ((r1, "rank1"), (lo, "lora")):
        if x is not None and x.get("judged") and (not ids_awc or x["anchor_ids"] != ids_awc):
            x["judged"] = False
            x["why_not_judged"].append("anchor ids differ from the awc anchor")
    if r1 is not None and r1.get("judged") and (not l0_awc or r1["saved_l0"] != l0_awc):
        r1["judged"] = False
        r1["why_not_judged"].append("the l0 = 0 merge's npz sha256 differs from 1.1_RMA_<bundle>_v9regmean_awc's rmanchor_l0.npz")
    if r1 and r1.get("judged") and lo and lo.get("judged"):
        ks = [k for k in r1["per_rule"] if (r1["per_rule"][k].get("exposure") or 0) > 0 and (lo["per_rule"].get(k) or {}).get("exposure")]
        lr_ = [math.log(lo["per_rule"][k]["exposure"] / r1["per_rule"][k]["exposure"]) for k in ks]
        st = sign_test(lr_)
        out["B1"] = {"n": len(ks), "median_log_ratio": rnd(median(lr_), 4), "sign_test": st,
                     "bundle_holds": bool(lr_) and median(lr_) > 0 and st["pos"] > st["neg"] and st["p"] < 0.05,
                     "per_rule_log_ratio": {k: rnd(v, 4) for k, v in zip(ks, lr_)},
                     "top_share_median": {"rank1": {q: rnd(median([r1["per_rule"][k]["top_share"][q] for k in ks
                                                                   if r1["per_rule"][k]["top_share"].get(q) is not None]), 4)
                                                   for q in ("16", "64", "256")},
                                          "lora": {q: rnd(median([lo["per_rule"][k]["top_share"][q] for k in ks
                                                                 if lo["per_rule"][k]["top_share"].get(q) is not None]), 4)
                                                  for q in ("16", "64", "256")}}}
    if r1 and r1.get("judged"):
        rk = anchor_run(awc_run, "v9regmean_awc", v9, smoke_ok=smoke)
        if rk and (rk.get("judged") or smoke) and rk["curve"].get(100.0) and rk["curve"].get(0.0):
            c0, c100 = rk["curve"][0.0]["raw_per_rule"], rk["curve"][100.0]["raw_per_rule"]
            ks = [k for k in r1["per_rule"] if c0.get(k) is not None and c100.get(k) is not None]
            rho = spearman([r1["per_rule"][k]["exposure"] for k in ks], [c100[k] - c0[k] for k in ks])
            out["B2"] = {"n": len(ks), "spearman": rho, "bundle_holds": rho is not None and rho < 0}
        else:
            out["B2"] = {"state": "the awc run is missing or not valid"}
        if v9 and v9.get("judged"):
            d = load(f"1.1_GSCALE_{b}_v9regmean") or {}
            solo = {x.get("rule"): x.get("test_reward") for x in d.get("rows") or []
                    if x.get("arm") == "v9regmean" and x.get("role") == "solo" and "error" not in x}
            ks = [k for k in r1["per_rule"] if v9["per_rule"].get(k) is not None]
            rho = spearman([r1["per_rule"][k]["residual"] for k in ks], [v9["per_rule"][k] for k in ks])
            ks2 = [k for k in r1["per_rule"] if v9["raw_per_rule"].get(k) is not None and solo.get(k) is not None]
            rho2 = spearman([r1["per_rule"][k]["residual"] for k in ks2], [v9["raw_per_rule"][k] - solo[k] for k in ks2])
            out["C1"] = {"n": len(ks), "spearman_residual_retention": rho, "bundle_holds": rho is not None and rho < -0.3,
                         "aux_spearman_residual_stacked_minus_solo": rho2, "aux_n": len(ks2),
                         "residual_median": rnd(median([r1["per_rule"][k]["residual"] for k in ks]), 4),
                         "left_out_solo_zero": sorted(k for k in r1["per_rule"] if v9["per_rule"].get(k) is None)}
    return out


def exp_main(smoke=False):
    if smoke:                                                          # the two I_N7 smokes: shows the reader runs, no verdict
        print(json.dumps({"tool": "rmanchor_read --exp-smoke", "bundle": "I_N7", "reading": exp_bundle("I_N7", smoke=True)},
                         ensure_ascii=False, indent=1, default=str))
        return 0
    per = {b: exp_bundle(b) for b in BUNDLES}

    def count(key, need, total=4):
        got = [(per[b].get(key) or {}).get("bundle_holds") for b in BUNDLES]
        have = [g for g in got if g is not None]
        meet, missing = sum(1 for g in have if g), total - len(have)
        return {"holds": True if meet >= need else (False if meet + missing < need else None), "n_meeting": meet,
                "n_missing": missing, "need": need}
    print(json.dumps({"tool": "rmanchor_read --exp", "plan": "records/results/2026-12-05_1.1_RegMean_앵커_계획.md 09:41 B, C",
                      "B1": count("B1", 4), "B2": count("B2", 3), "C1": count("C1", 3), "bundles": per,
                      "C_add_one_rule": "skipped (registered as optional when costly; not computed)"},
                     ensure_ascii=False, indent=1, default=str))
    return 0


# ---------------------------------------------------------------- G: LoRA-RegMean with a format / content stratified anchor (registered 12-05 14:2x)

STRAT_ARMS = ("lora2rm_strat_tgt", "lora2rm_strat_in")
STRAT_FGRID, STRAT_CONT, STRAT_REPRO, STRAT_ROWS = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0], 1.0, 30.0, 65536
STRAT_SIZES = {"lora2rm_strat_tgt": {"F": 873, "C": 64663}, "lora2rm_strat_in": {"F": 910, "C": 64626}}   # registration
# noise floor pinned before results (plan 12-05 15:4x "G: 독립 검증 조건부 통과 … 못박는 것"): two algebraically equal solve
# routes differed by 8-12 % in format KL and up to 0.018 in score at I_N7. G2' / G4' count only gaps beyond the floor.
STRAT_NOISE_KL, STRAT_NOISE_SCORE = 0.12, 0.02
STRAT_SMOKE = {"run": "1.1_RMAG_smoke2_I_N7", "bundle": "I_N7", "fgrid": [1.0, 300.0], "repro": 300.0,
               "lg": "1.1_RMALG_smoke2_I_N7", "lo": "1.1_RMALOOD_smoke_I_N7"}
STRAT_OOD_KEYS = ("kl", "ppl_pct", "agree", "chat_format_kl", "chat_content_kl", "chat_format_agree", "chat_content_agree",
                  "chat_format_ppl_pct", "chat_content_ppl_pct")


def ood_flat(v):
    """the compared off-wiki numbers of ood_values as one flat dict"""
    out = {}
    for k in STRAT_OOD_KEYS:
        x = v.get(k)
        if isinstance(x, dict):
            out.update({f"{k}.{d}": y for d, y in x.items()})
        else:
            out[k] = x
    return out


def strat_run(b, arm, smoke=False):
    """one 1.1_RMAG run (or the smoke run's arm): validity, identity checks, values per point"""
    run = STRAT_SMOKE["run"] if smoke else f"1.1_RMAG_{b}_{arm}"
    d = load(run)
    if d is None:
        return {"run": run, "arm": arm, "state": "not run", "judged": False}
    if d.get("unreadable"):
        return {"run": run, "arm": arm, "state": "unreadable", "judged": False, "why_not_judged": ["result.json unreadable"]}
    a = (d.get("by_arm") or {}).get(arm)
    if a is None:
        return {"run": run, "arm": arm, "state": "partial" if d.get("partial") else "done", "judged": False,
                "why_not_judged": [f"no by_arm[{arm}]"]}
    why = common_why(d, smoke_ok=smoke)
    if d.get("partial"):
        why.append("partial (still running or stopped)")
    args_ = d.get("args") or {}
    fgrid = STRAT_SMOKE["fgrid"] if smoke else STRAT_FGRID
    r0 = STRAT_SMOKE["repro"] if smoke else STRAT_REPRO
    try:
        g_args = [float(x) for x in str(args_.get("strat_grid")).split(",") if x.strip()]
    except ValueError:
        g_args = None
    if g_args != fgrid or args_.get("strat_cont") != STRAT_CONT or args_.get("strat_repro") != r0:
        why.append(f"strat args grid {args_.get('strat_grid')!r}, cont {args_.get('strat_cont')!r}, repro {args_.get('strat_repro')!r} "
                   f"(registered {fgrid}, {STRAT_CONT}, {r0})")
    if args_.get("val_windows") != 24:
        why.append(f"val_windows {args_.get('val_windows')!r} (24)")
    if args_.get("anchor_tokens") != STRAT_ROWS or (a.get("anchor") or {}).get("n_tokens") != STRAT_ROWS:
        why.append(f"anchor tokens {args_.get('anchor_tokens')!r} / {(a.get('anchor') or {}).get('n_tokens')!r}")
    if not (a.get("titles_check") or {}).get("disjoint"):
        why.append("titles check")
    sr = a.get("strata") or {}
    want = STRAT_SIZES[arm]
    if sr.get("kind") != ARMS_STRAT_KIND[arm] or sr.get("rows_F") != want["F"] or sr.get("rows_C") != want["C"]:
        why.append(f"strata {sr.get('kind')} |F| {sr.get('rows_F')} |C| {sr.get('rows_C')} (registered {want})")
    lo_run = STRAT_SMOKE["lo"] if smoke else f"1.1_RMALOOD_{b}_lora2rm"
    lg_run = STRAT_SMOKE["lg"] if smoke else f"1.1_RMALG_{b}_lora2rm_awc_grid"
    gs_run = f"1.1_GSCALE_{b}_lora2rm"
    lo_d, lg_d, gs = load(lo_run) or {}, load(lg_run) or {}, load(gs_run) or {}
    lo = (lo_d.get("by_arm") or {}).get(OOD_ARM) or {}
    lg = (lg_d.get("by_arm") or {}).get(GRID_ARM) or {}
    gsa = (gs.get("by_arm") or {}).get("lora2rm") or {}
    ids = {"anchor_here": (a.get("anchor") or {}).get("ids_sha256"), "anchor_uniform": (lo.get("anchor") or {}).get("ids_sha256"),
           "validation_here": (a.get("validation_windows") or {}).get("ids_sha256"),
           "validation_uniform": (lo.get("validation_windows") or {}).get("ids_sha256")}
    if not ids["anchor_here"] or ids["anchor_here"] != ids["anchor_uniform"]:
        why.append(f"anchor ids_sha256 differs from (or missing in) {lo_run}")
    if not ids["validation_here"] or ids["validation_here"] != ids["validation_uniform"]:
        why.append(f"validation ids_sha256 differs from (or missing in) {lo_run}")
    x, y = session_sha(d, arm), session_sha(gs, "lora2rm")
    sess = {"reference": gs_run, "n": len(x), "n_reference": len(y), "same": bool(x) and x == y,
            "mismatches": {k: (x.get(k), y.get(k)) for k in set(x) | set(y) if x.get(k) != y.get(k)}}
    if not sess["same"]:
        why.append(f"sessions differ from {gs_run}")
    ob = a.get("ood_base") or {}
    if not (ob.get("null_check") or {}).get("ok") or not (ob.get("wiki_regression") or {}).get("ok"):
        why.append(f"unedited off-wiki pass: null {ob.get('null_check')}, wiki {ob.get('wiki_regression')}")
    rb_run = "1.1_RMAOOD_I_N20_v9regmean_awc_pri" if smoke else f"1.1_RMAOOD_{b}_v9regmean_awc_pri"
    rb = json.load(open(f"{rb_run}/base.json")) if os.path.exists(f"{rb_run}/base.json") else None
    data_check = {"state": "rank-1 base.json missing", "same": None}
    if rb:
        ids_r = {k: (v or {}).get("ids_sha256") for k, v in (rb.get("data") or {}).items()}
        data_check = {"state": "checked", "rank1_base": rb_run,
                      "same": ids_r == ob.get("ids_sha256") and rb.get("fingerprint") == ob.get("fingerprint"),
                      "fingerprint_here": ob.get("fingerprint"), "fingerprint_rank1": rb.get("fingerprint"),
                      "unedited_ppl_rel_diff_vs_rank1_base": {k: rel(((ob.get("headline") or {}).get(k) or {}).get("ppl_base"),
                                                                     (v or {}).get("ppl_base"))
                                                              for k, v in (rb.get("headline") or {}).items()}}
    if not data_check["same"]:
        why.append(f"off-wiki texts (ids sha256 / fingerprint) differ from the rank-1 P3 base ({data_check['state']})")
    lg_val = {float(r["lambda0"]): r.get("val_ppl") for r in (lg.get("selection") or {}).get("table") or []}
    grid = a.get("grid") or {}
    want_pts = ["plain", "repro"] + [f"f{f:g}" for f in fgrid]
    if sorted(grid) != sorted(want_pts):
        why.append(f"points {sorted(grid)} != {want_pts}")
    per, ident = {}, {}
    for pn in want_pts:
        g = grid.get(pn)
        if g is None:
            continue
        chk = [("install", (g.get("install") or {}).get("ok")), ("restore", (g.get("restore") or {}).get("ok"))]
        if pn != "plain":
            san = (g.get("ood") or {}).get("sanity") or {}
            chk += [("base_reproduced", (san.get("base_reproduced") or {}).get("ok")),
                    ("chat sums", all((san.get("chat_sums_ok") or {}).values()) if san.get("chat_sums_ok") else False),
                    ("ood wiki ppl = general_eval wiki ppl", (san.get("wiki_vs_general_eval") or {}).get("ok"))]
        if pn.startswith("f"):
            s_ = g.get("summary") or {}
            chk.append(("all rules graded", s_.get("n_graded") == s_.get("n_rules")))
        for nm, ok in chk:
            if not ok:
                why.append(f"{pn}: {nm}")
        st = g.get("stacked") or {}
        raw = [v.get("test_reward") for v in st.values() if (v or {}).get("test_reward") is not None]
        s_, gen, val = g.get("summary") or {}, g.get("general") or {}, g.get("validation") or {}
        ov = ood_values((g.get("ood") or {}).get("headline") or {}) if g.get("ood") else None
        per[pn] = {"lambda_cont": g.get("lambda_cont"), "lambda_fmt": g.get("lambda_fmt"),
                   "score": s_.get("test_reward_mean"), "score_unrounded": mean(raw) if raw else None,
                   "retention": s_.get("retention_test_mean"), "general_kept": s_.get("general_kept_mean"),
                   "mmlu_points": gen.get("mmlu_points"), "wiki_test_ppl_pct": gen.get("ppl_pct"),
                   "val_ppl_pct": val.get("val_ppl_pct"), "inputs_with_jitter": g.get("inputs_with_jitter"),
                   "ood": ov, "seconds": g.get("seconds"), "max_memory_allocated_gib": g.get("max_memory_allocated_gib")}
    # identity: plain vs RMALG l0 = 0 validation and GSCALE lora2rm wiki test; repro vs RMALG / RMALOOD at the uniform l0
    if "plain" in grid:
        g = grid["plain"]
        hv, ht = (g.get("validation") or {}).get("val_ppl"), (g.get("general") or {}).get("ppl")
        rv, rt = lg_val.get(0.0), (gsa.get("general") or {}).get("ppl")
        ident["plain"] = {"validation_ppl": (hv, rv), "validation_rel_diff": rel(hv, rv), "validation_bit_equal": hv is not None and hv == rv,
                          "wiki_test_ppl": (ht, rt), "wiki_test_source": f"{gs_run} by_arm.lora2rm.general.ppl",
                          "wiki_test_rel_diff": rel(ht, rt), "wiki_test_bit_equal": ht is not None and ht == rt,
                          "mmlu_correct": ((g.get("general") or {}).get("mmlu_correct"), (gsa.get("general") or {}).get("mmlu_correct"))}
        ident["plain"]["ok"] = (ident["plain"]["validation_rel_diff"] is not None and ident["plain"]["validation_rel_diff"] <= TOL_ID
                                and ident["plain"]["wiki_test_rel_diff"] is not None and ident["plain"]["wiki_test_rel_diff"] <= TOL_ID)
        if not ident["plain"]["ok"]:
            why.append(f"plain point not identical to RMALG l0 = 0 / GSCALE lora2rm ({ident['plain']['validation_rel_diff']}, "
                       f"{ident['plain']['wiki_test_rel_diff']})")
    else:
        why.append("plain point missing")
    if "repro" in grid:
        g = grid["repro"]
        sr_lc, sr_lf = g.get("lambda_cont"), g.get("lambda_fmt")
        exp_lc, exp_lf = r0 * want["C"] / STRAT_ROWS, r0 * want["F"] / STRAT_ROWS
        gk = str(r0) if str(r0) in (lg.get("grid") or {}) else f"{r0:g}"
        hv, ht = (g.get("validation") or {}).get("val_ppl"), (g.get("general") or {}).get("ppl")
        rv = lg_val.get(r0)
        lgg = ((lg.get("grid") or {}).get(gk) or {}).get("general") or {}
        rt = lgg.get("ppl")
        lo_g = (lo.get("ood") or {}).get(f"{r0:g}") or {}
        here_o = ood_flat(ood_values((g.get("ood") or {}).get("headline") or {}))
        ref_o = ood_flat(ood_values((lo_g.get("ood") or {}).get("headline") or {}))
        o_rel = {k: rel(v, ref_o.get(k)) for k, v in here_o.items()}
        o_max = max([v for v in o_rel.values() if v is not None], default=None)
        o_ok = bool(ref_o) and all(v is not None for v in o_rel.values()) and o_max is not None and o_max <= TOL_ID
        ident["repro"] = {"uniform_lambda0": r0, "lambda_cont": sr_lc, "lambda_fmt": sr_lf, "expected": (exp_lc, exp_lf),
                          "validation_ppl": (hv, rv), "validation_rel_diff": rel(hv, rv),
                          "wiki_test_ppl": (ht, rt), "wiki_test_source": f"{lg_run} grid[{gk}].general.ppl",
                          "wiki_test_rel_diff": rel(ht, rt),
                          "mmlu_correct": ((g.get("general") or {}).get("mmlu_correct"), lgg.get("mmlu_correct")),
                          "ood_source": f"{lo_run} ood[{r0:g}]", "ood_max_rel_diff": o_max, "ood_rel_diff": o_rel,
                          "ood_bit_equal": bool(ref_o) and here_o == ref_o}
        ident["repro"]["ok"] = (sr_lc == exp_lc and sr_lf == exp_lf and ident["repro"]["validation_rel_diff"] is not None
                                and ident["repro"]["validation_rel_diff"] <= TOL_ID and ident["repro"]["wiki_test_rel_diff"] is not None
                                and ident["repro"]["wiki_test_rel_diff"] <= TOL_ID and o_ok)
        if not ident["repro"]["ok"]:
            why.append(f"repro point does not reproduce the uniform l0 {r0:g} (validation {ident['repro']['validation_rel_diff']}, "
                       f"wiki test {ident['repro']['wiki_test_rel_diff']}, off-wiki max {o_max})")
    else:
        why.append("repro point missing")
    return {"run": run, "arm": arm, "state": "partial" if d.get("partial") else "done", "judged": not why, "why_not_judged": why,
            "strata": {k: sr.get(k) for k in ("kind", "rows_C", "rows_F", "F_in", "F_tgt", "F_both", "F_in_only", "F_tgt_only",
                                              "chat_last_rows_without_next", "rows_chat", "rows_wiki", "trace_F_over_trace_C")},
            "points": per, "identity": ident, "sessions_check": sess, "same_text_check": ids, "ood_text_check": data_check,
            "flops_lm": a.get("flops_lm"), "merge_flops": a.get("merge_flops"),
            "max_memory_allocated_gib": d.get("max_memory_allocated_gib"), "gpu_hours": d.get("gpu_hours"),
            "timing_s": d.get("timing_s"), "seconds_arm": a.get("seconds")}


ARMS_STRAT_KIND = {"lora2rm_strat_tgt": "tgt", "lora2rm_strat_in": "in"}


def strat_uniform(b):
    """the uniform-anchor reference points of a bundle: (format KL, score) and the other values at l0 0, 1, 30, 300;
    valid only when 1.1_RMALOOD (E's reading) and 1.1_RMALG (A's reading) are both valid"""
    lo = loraood_run(b)
    lg = lora_grid_run(f"1.1_RMALG_{b}_lora2rm_awc_grid", b)
    gs = ref_run(f"1.1_GSCALE_{b}_lora2rm", "lora2rm", lora=True)
    why = []
    if not lo.get("judged"):
        why.append(f"1.1_RMALOOD_{b}_lora2rm not valid: {lo.get('why_not_judged')}")
    if lg is None or not lg.get("judged"):
        why.append(f"1.1_RMALG_{b}_lora2rm_awc_grid not valid: {(lg or {}).get('why_not_judged')}")
    if gs is None or not gs.get("judged"):
        why.append(f"1.1_GSCALE_{b}_lora2rm not valid: {(gs or {}).get('why_not_judged')}")
    pts = {}
    for l0 in (0.0, 1.0, 30.0, 300.0):
        v = (lo.get("values") or {}).get(f"{l0:g}") or {}
        if l0 == 0.0:
            raw = [x for x in ((gs or {}).get("raw_per_rule") or {}).values() if x is not None]
            sc, sc_u = (mean(raw) if raw else None), (mean(raw) if raw else None)
            src = f"1.1_GSCALE_{b}_lora2rm per-rule stacked test_reward mean (unrounded)"
        else:
            c = ((lg or {}).get("curve") or {}).get(l0) or {}
            sc = c.get("raw_test")
            rr = [x for x in (c.get("raw_per_rule") or {}).values() if x is not None]
            sc_u = mean(rr) if rr else None
            src = f"1.1_RMALG_{b}_lora2rm_awc_grid grid[{l0:g}].summary.test_reward_mean (4 decimals)"
        pts[f"{l0:g}"] = {"format_kl": v.get("chat_format_kl"), "score": sc, "score_unrounded": sc_u, "score_source": src,
                          "ood": {k: v.get(k) for k in ("kl", "ppl_pct", "agree", "chat_format_kl", "chat_content_kl",
                                                        "chat_format_agree", "chat_content_agree")} if v else None,
                          "wiki_test_ppl_pct": v.get("wiki_test_ppl_pct")}
    return {"valid": not why, "why_not_valid": why, "points": pts}


def strat_bundle(b):
    uni = strat_uniform(b)
    arms = {arm: strat_run(b, arm) for arm in STRAT_ARMS}
    out = {"uniform": uni, "arms": arms, "G1_bundle": None, "G2_bundle": None, "G3_bundle": None}
    try:
        awf = awf_bundle(b)
        out["rank1_awf_primary_reference"] = {"run": awf.get("run"), "valid": awf.get("judged"), "lambda0": awf.get("primary_awf"),
                                              "ood": awf.get("ood_awf_primary"), "values": awf.get("awf_primary_values")}
    except Exception as ex:                                            # noqa: BLE001
        out["rank1_awf_primary_reference"] = {"error": f"{type(ex).__name__}: {ex}"}
    t = arms["lora2rm_strat_tgt"]
    if uni["valid"] and t.get("judged"):
        p0, u30 = uni["points"]["0"], uni["points"]["30"]
        grid = {k: v for k, v in t["points"].items() if k.startswith("f")}

        def fk(v):
            return ((v.get("ood") or {}).get("chat_format_kl"))
        half = 0.5 * p0["format_kl"]
        g1 = [k for k, v in grid.items() if fk(v) is not None and v["score"] is not None
              and fk(v) <= half and v["score"] >= p0["score"] - 0.05]
        g2 = [k for k, v in grid.items() if fk(v) is not None and v["score"] is not None
              and fk(v) <= u30["format_kl"] and v["score"] >= u30["score"] and (fk(v) < u30["format_kl"] or v["score"] > u30["score"])]
        low = [k for k, v in grid.items() if fk(v) is not None and fk(v) <= half]
        g3 = all(grid[k]["score"] is not None and grid[k]["score"] <= p0["score"] - 0.10 for k in low)
        # G2' (beyond the noise floor): a registered-G2 point that is also <= 0.88 x the uniform point's format KL or more than
        # 0.02 above its score
        g2p = [k for k in g2 if fk(grid[k]) <= (1.0 - STRAT_NOISE_KL) * u30["format_kl"]
               or grid[k]["score"] > u30["score"] + STRAT_NOISE_SCORE]
        out["G2_prime_bundle"], out["G2_prime_points"] = bool(g2p), g2p
        out["margins"] = {k: {"format_kl": fk(v), "score": v["score"],
                              "format_kl_over_uniform30": (fk(v) / u30["format_kl"]) if fk(v) is not None else None,
                              "format_kl_over_plain": (fk(v) / p0["format_kl"]) if fk(v) is not None else None,
                              "score_minus_uniform30": (v["score"] - u30["score"]) if v["score"] is not None else None,
                              "score_minus_plain": (v["score"] - p0["score"]) if v["score"] is not None else None}
                          for k, v in grid.items()}
        out.update(G1_bundle=bool(g1), G1_points=g1, G2_bundle=bool(g2), G2_points=g2, G3_bundle=g3, G3_points_halving=low,
                   thresholds={"plain_format_kl": p0["format_kl"], "half": half, "plain_score": p0["score"],
                               "plain_minus_0.05": p0["score"] - 0.05, "plain_minus_0.10": p0["score"] - 0.10,
                               "uniform30_format_kl": u30["format_kl"], "uniform30_score": u30["score"]})
        # the same with unrounded scores (written beside; not the judgement)
        g1u = [k for k, v in grid.items() if fk(v) is not None and v["score_unrounded"] is not None
               and fk(v) <= half and v["score_unrounded"] >= p0["score_unrounded"] - 0.05]
        g2u = [k for k, v in grid.items() if fk(v) is not None and v["score_unrounded"] is not None and u30["score_unrounded"] is not None
               and fk(v) <= u30["format_kl"] and v["score_unrounded"] >= u30["score_unrounded"]
               and (fk(v) < u30["format_kl"] or v["score_unrounded"] > u30["score_unrounded"])]
        g3u = all(grid[k]["score_unrounded"] is not None and grid[k]["score_unrounded"] <= p0["score_unrounded"] - 0.10 for k in low)
        out["unrounded_reading"] = {"G1_points": g1u, "G2_points": g2u, "G3_bundle": g3u}
    i_ = arms["lora2rm_strat_in"]
    if t.get("judged") and i_.get("judged"):
        pairs_ = {}
        for f in STRAT_FGRID:
            k = f"f{f:g}"
            a_, b_ = ((t["points"].get(k) or {}).get("ood") or {}).get("chat_format_kl"), \
                ((i_["points"].get(k) or {}).get("ood") or {}).get("chat_format_kl")
            if a_ is not None and b_ is not None:
                pairs_[k] = {"tgt": a_, "in": b_, "tgt_lower": a_ < b_, "tgt_over_in": (a_ / b_) if b_ else None,
                             "tgt_lower_beyond_floor": a_ <= (1.0 - STRAT_NOISE_KL) * b_,
                             "in_lower_beyond_floor": b_ <= (1.0 - STRAT_NOISE_KL) * a_}
        out["G4_pairs"] = pairs_
    return out


def strat_main(smoke=False):
    if smoke:
        res = {"smoke": True, "run": STRAT_SMOKE["run"],
               "readings": {arm: strat_run(STRAT_SMOKE["bundle"], arm, smoke=True) for arm in STRAT_ARMS}}
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
        return 0
    per = {b: strat_bundle(b) for b in BUNDLES}

    def verdict(key):
        got = [per[b].get(key) for b in BUNDLES if per[b].get(key) is not None]
        meet, missing = sum(1 for v in got if v), len(BUNDLES) - len(got)
        return {"holds": True if meet >= 3 else (False if meet + missing < 3 else None), "n_meeting": meet,
                "n_bundles": len(got), "n_missing": missing}
    pr = [p for b in BUNDLES for p in (per[b].get("G4_pairs") or {}).values()]
    meet4, miss4 = sum(1 for p in pr if p["tgt_lower"]), 24 - len(pr)
    g4 = {"holds": True if meet4 >= 18 else (False if meet4 + miss4 < 18 else None), "n_tgt_lower": meet4, "n_pairs": len(pr),
          "n_missing": miss4}
    meet4p = sum(1 for p in pr if p["tgt_lower_beyond_floor"])
    g4p = {"holds": True if meet4p >= 18 else (False if meet4p + miss4 < 18 else None), "n_tgt_lower_beyond_floor": meet4p,
           "n_in_lower_beyond_floor": sum(1 for p in pr if p["in_lower_beyond_floor"]),
           "n_within_floor": sum(1 for p in pr if not p["tgt_lower_beyond_floor"] and not p["in_lower_beyond_floor"]),
           "n_pairs": len(pr), "n_missing": miss4}
    v = {"G1": verdict("G1_bundle"), "G2": verdict("G2_bundle"), "G2_prime": verdict("G2_prime_bundle"),
         "G3": verdict("G3_bundle"), "G4": g4, "G4_prime": g4p,
         "noise_floor": {"format_kl_relative": STRAT_NOISE_KL, "score": STRAT_NOISE_SCORE,
                         "note": "pinned before results (plan 12-05 15:4x): the claims 'better than the uniform anchor' and "
                                 "'the next-token definition is better' rest on G2_prime / G4_prime only; G2 / G4 alone = the "
                                 "difference is within the solve-route noise measured at I_N7"}}
    if v["G1"]["holds"] and v["G2"]["holds"]:
        reading = "G1 and G2 hold: the stratified anchor is a merge-stage fix that improves LoRA-RegMean"
    elif v["G1"]["holds"] and v["G2"]["holds"] is False:
        reading = "G1 holds, G2 fails: the improvement is the uniform anchor's, not the stratification's"
    elif v["G3"]["holds"]:
        reading = "G3 holds: post-hoc merging cannot remove the format shift without losing the rules (training-stage fix)"
    elif any(x["holds"] is None for x in (v["G1"], v["G2"], v["G3"])):
        reading = "not decidable yet"
    else:
        reading = "mixed: report per bundle"
    print(json.dumps({"tool": "rmanchor_read --strat", "plan": "records/results/2026-12-05_1.1_RegMean_앵커_계획.md 14:2x G",
                      **v, "reading_rule": reading, "bundles": per,
                      "same": "bundle rules and sessions (= GSCALE lora2rm), LoRA experts and RegMean data, G0 / rhs / ridge, the "
                              "awc anchor text and rows (ids sha256), install form (DENSE bf16(W0 + Delta)), grading, general eval, "
                              "off-wiki texts and code (ood_eval 056e01d; fingerprint = the P3 base), card type RTX PRO 6000",
                      "different": "only the anchor Gram: lambda_cont G_C + lambda_fmt G_F (each stratum divided by its rows) instead "
                                   "of one l0 G_text; the uniform points come from the finished GSCALE / RMALG / RMALOOD runs, tied by "
                                   "the plain and repro points (relative 1e-6); the rank-1 awf primary is another method (reference "
                                   "only)",
                      "rule": "format KL = headline chat.chat_groups.by_target.format.kl_mean (unrounded); score = grid point "
                              "summary.test_reward_mean (4 decimals; RMALG likewise), plain = GSCALE lora2rm per-rule mean "
                              "(unrounded). G1: a grid point with format KL <= 0.5 x plain and score >= plain - 0.05, >= 3 of 4 "
                              "read bundles (strat_tgt); G2: a grid point dominating uniform l0 = 30 (<=, >=, one strict), >= 3 of "
                              "4; G3: every grid point with format KL <= 0.5 x plain has score <= plain - 0.10 (none counts), >= 3 "
                              "of 4; G4: strat_tgt format KL < strat_in at the same lambda_fmt in >= 18 of 24 pairs. holds None "
                              "= not decidable yet"}, ensure_ascii=False, indent=1, default=str))
    return 0


def main():
    global SMOKE_MODE
    if "--strat" in sys.argv or "--strat-smoke" in sys.argv:          # 1.1-rmanchor G
        return strat_main(smoke="--strat-smoke" in sys.argv)
    if "--exp" in sys.argv or "--exp-smoke" in sys.argv:              # 1.1-rmanchor B, C
        return exp_main(smoke="--exp-smoke" in sys.argv)
    if "--rank1ood" in sys.argv or "--rank1ood-smoke" in sys.argv:    # 1.1-rmanchor F
        return rank1ood_main(smoke="--rank1ood-smoke" in sys.argv)
    if "--loraood" in sys.argv or "--loraood-smoke" in sys.argv:      # 1.1-rmanchor E
        return loraood_main(smoke="--loraood-smoke" in sys.argv)
    if "--awf" in sys.argv:                                            # 1.1-rmanchor D
        return awf_main()
    if "--grid" in sys.argv or "--grid-smoke" in sys.argv:            # 1.1-rmanchor A
        return grid_main(smoke="--grid-smoke" in sys.argv)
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
