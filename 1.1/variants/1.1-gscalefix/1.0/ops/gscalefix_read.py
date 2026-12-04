#!/usr/bin/env python3
"""1.1-gscalefix reader: the verdicts of records/results/2026-12-05_1.1_쌓기_고침_계획.md as pinned in its section
"12-05 03:07 독립 검증 결과와 판정 못박기" (commit e90025b), computed from the runs' result.json files. Standard library only;
reads cs103's 1.0/runs (it is run from the repo, not from a code tree):
    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.1/variants/1.1-gscalefix/1.0/ops/gscalefix_read.py
    ... python3 - --smoke     the hand-launched smoke runs only (1.1_GSCALE_gsfix_smoke[_cn], 1.1_GSLEAK_smoke[_cn|2]):
                              parses them through the same functions, prints the checks; no verdict
Runs: stacking 1.1_GSCALE_<bundle>_<arm> (gate_stack.py), leak 1.1_GSLEAK_<bundle>_<arm> (gscale_leak.py).

Validity (pinned rule 6). A stacking run is judged only when: result.json has an "errors" key equal to 0, it is not a smoke run,
base_check.match is true, the arm's install and restore checks are ok, and every rule's solo test equals the record
(summary.solo_test_match_record == n_rules). The new rank-1 arms (v9gatec_thr / topk1 / topk2) must also have read exactly the
sessions of the matching 1.1_GSCALE_<bundle>_v9gatec run (sessions[].edits_npz_sha256 per rule, plan section 4); a mismatch
is reported and the run is not judged; a missing v9gatec run is reported as unchecked. The C3 reference lora2rm (registered
12-05 03:11, plan commit 8854169) is valid at RUN level when errors == 0 (key present), not a smoke run, and base / install /
restore pass; per RULE, a rule whose LoRA solo regrade differs from the record by MORE than one test item is dropped from that
bundle's C3 pairs only (retention and the raw-score auxiliary), and the dropped rule names and count are written. The per-rule
regrade status is read from sessions["lora2rm"][].test_reproduction (items_changed, within_one_item: gate_stack.py writes them
there for every rule), else from the rows of role "solo" (solo_items_changed, solo_within_one_item); items_changed None means the
item counts or base successes differ, i.e. more than one item. A rule with neither record is "regrade unknown" and makes C3 not
judged (no guess). A leak run is used only when it exists, is not a smoke run and has no warning.
Verdicts per routed / v9gatecn arm and bundle (I_N20, II_N20, I_N50, II_N50; the v9gatecn arms N20 only). v9gatecn_thr /
v9gatecn_topk2 (12-05 03:3x) are judged with the same C1-C3 and validity rules; their session check compares against the
matching 1.1_GSCALE_<bundle>_v9gatecn run (the v9gatec_* routed arms against 1.1_GSCALE_<bundle>_v9gatec). Their N7 / N6 runs
are printed in the stacking table and session checks, not judged:
  C1 stacked general_kept_mean >= 0.95;  C2 |wiki ppl change %| <= 2
  C3 retention paired by rule with lora2rm of the same bundle (rules whose retention is defined in both): mean d >= -0.05,
     d = retention(arm) - retention(lora2rm), and the exact two-sided sign test on the non-zero d does not show the arm lower
     (not (negatives > positives and p < 0.05)). The two retentions have DIFFERENT denominators (each arm's own solo test:
     gated rank-1 edit vs LoRA adapter): written as C3_denominators. Auxiliary (no verdict): the paired per-rule difference of
     the raw stacked test score (no denominator), every rule with both values.
  An arm passes at N when both chains are judged and pass C1-C3.
Predictions:
  P1 (registered) probe-mode per-edit chat-format gate sum (sum_g / N) within a factor 1.5 across the chain's N. Auxiliary (no
     verdict, pinned rule 5): installed / probe gate sum per bundle and position type, and the summed-write norm by N.
  P2 (pinned rule 1) target bundles I_N20, II_N20, I_N50, II_N50 only; judged only when all four have a usable v9gatec leak run
     AND a judged v9gatec stacking run with the same sessions; per bundle Spearman(others_g at general_controls format positions,
     installed mode; stacked general_kept) over its rules; holds = negative in at least 3 of 4. N7 / N6 values are printed, not
     judged. The between-bundle ordering is a description only (pinned rule 2).
  P3 (pinned rule 3) v9gatecn's held-out chat-format per-edit gate mean (probe mode) minus v9gatec's, paired by rule over I_N7 and
     II_N6 with factual_update:0:100 counted once (the I_N7 copy): 12 independent pairs; holds = negatives > positives and the
     exact two-sided sign test p < 0.05.
FLOPs (pinned rule 7): language-model-only basis, N = 3,880,263,168: forward = 2 N x target tokens (in + out), dev selection =
2 N x selection.dev_tokens; merge build FLOPs as recorded (0 for the routed arms, arithmetic for RegMean); nothing else.
"""
import json
import math
import os
import sys

LM_PARAMS_TOTAL = 3880263168                     # 1.0/ops/model_params.json lm_params_total
BUNDLES = ("I_N7", "II_N6", "I_N20", "II_N20", "I_N50", "II_N50")
TARGET_BUNDLES = ("I_N20", "II_N20", "I_N50", "II_N50")
ROUTED = ("v9gatec_thr", "v9gatec_topk1", "v9gatec_topk2")
GCN_ROUTED = ("v9gatecn_thr", "v9gatecn_topk2")                  # 12-05 03:3x: the routes on the v9gatecn sessions
NEW_ARMS = ROUTED + ("v9gatecn",) + GCN_ROUTED
SESSION_REF = {**{a: "v9gatec" for a in ROUTED}, **{a: "v9gatecn" for a in GCN_ROUTED}}
REF_ARMS = ("v9gatec", "v9gatec_ta", "lora2rm", "lora2")
CHAINS = {"I": (("I_N7", 7), ("I_N20", 20), ("I_N50", 50)), "II": (("II_N6", 6), ("II_N20", 20), ("II_N50", 50))}
P3_BUNDLES = ("I_N7", "II_N6")
SMOKE = {"stack": {"1.1_GSCALE_gsfix_smoke": ("I_N7", ("v9gatec_thr", "v9gatec_topk2")),
                   "1.1_GSCALE_gsfix_smoke_cn": ("I_N7", ("v9gatecn", "v9gatec"))},
         "leak": {"1.1_GSLEAK_smoke": ("I_N20", "v9gatec"), "1.1_GSLEAK_smoke_cn": ("I_N7", "v9gatecn"),
                  "1.1_GSLEAK_smoke2": ("I_N7", "v9gatec")}}
SMOKE_MODE = False
LEAK_SETS = {"chat": ("all", "format", "content", "user_format", "user_content", "assistant_format", "assistant_content"),
             "wiki": ("all",)}
RULE_SETS = ("format", "content", "gen")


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


def session_sha(d, arm):
    return {x.get("rule"): x.get("edits_npz_sha256") for x in ((d or {}).get("sessions") or {}).get(arm) or []}


def arm_rec_run(run, arm, lora=False):
    """one arm of a stacking run: values, validity (pinned rule 6), LM-basis FLOPs; None when the run has no result.json"""
    d = load(run)
    if d is None:
        return None
    if d.get("unreadable"):
        return {"run": run, "judged": False, "why_not_judged": ["result.json unreadable"]}
    a = (d.get("by_arm") or {}).get(arm)
    if a is None:
        return {"run": run, "judged": False, "why_not_judged": [f"no by_arm[{arm}]"]}
    s, g, sel = a.get("summary") or {}, a.get("general") or {}, a.get("selection") or {}
    fl = d.get("flops") or {}
    tok = None if fl.get("target_tokens_in") is None else int(fl.get("target_tokens_in") or 0) + int(fl.get("target_tokens_out") or 0)
    n = s.get("n_rules")
    why = []
    if "errors" not in d:
        why.append("no errors key")
    elif d.get("errors") != 0:
        why.append(f"errors {d.get('errors')}")
    if (d.get("args") or {}).get("smoke") and not SMOKE_MODE:
        why.append("smoke run")
    if not (d.get("base_check") or {}).get("match") and not (SMOKE_MODE and (d.get("base_check") or {}).get("skipped")):
        why.append(f"base_check {d.get('base_check')}")
    if not (a.get("install") or {}).get("ok"):
        why.append("install check")
    if not (a.get("restore") or {}).get("ok"):
        why.append("restore check")
    exact, within = s.get("solo_test_match_record"), s.get("solo_test_within_one_item")
    regrade = {}
    if lora:                                                           # per-rule regrade status (rule-level exclusion in C3)
        for x in ((d.get("sessions") or {}).get(arm) or []):
            tr = x.get("test_reproduction")
            if isinstance(tr, dict) and "within_one_item" in tr:
                regrade[x.get("rule")] = {"items_changed": tr.get("items_changed"), "within_one_item": bool(tr["within_one_item"]),
                                          "match": tr.get("match"), "source": "sessions[].test_reproduction"}
        for x in d.get("rows") or []:
            if x.get("arm") == arm and x.get("role") == "solo" and x.get("rule") not in regrade and "solo_within_one_item" in x:
                regrade[x["rule"]] = {"items_changed": x.get("solo_items_changed"), "within_one_item": bool(x["solo_within_one_item"]),
                                      "match": None, "source": "rows (role solo)"}
    elif n is None or exact != n:
        why.append(f"solo test equals the record {exact}/{n}")
    st = a.get("stacked") or {}
    rules_all = list(st)
    dropped = sorted(k for k in rules_all if k in regrade and not regrade[k]["within_one_item"])
    unknown = sorted(k for k in rules_all if lora and k not in regrade)
    return {"run": run, "judged": not why, "why_not_judged": why, "partial": bool(d.get("partial")),
            "n_rules": n, "solo_test_match_record": exact, "solo_test_within_one_item": within,
            "retention": s.get("retention_test_mean"), "general_kept": s.get("general_kept_mean"), "ppl_pct": g.get("ppl_pct"),
            "mmlu": g.get("mmlu_points"), "chosen": sel.get("chosen"), "route": sel.get("route_of_chosen"),
            "pick_setting_choice": sel.get("pick_setting_choice"),
            "per_rule": {k: (v or {}).get("retention_test") for k, v in st.items()},
            "stacked_test_per_rule": {k: (v or {}).get("test_reward") for k, v in st.items()},
            "kept_per_rule": {k: (v or {}).get("general_kept") for k, v in st.items()},
            "sessions_sha": session_sha(d, arm),
            "lora_regrade": ({"per_rule": regrade, "dropped_from_C3": dropped, "n_dropped": len(dropped),
                              "regrade_unknown": unknown,
                              "rule": "dropped = LoRA solo regrade differs from the record by more than one test item "
                                      "(items_changed > 1 or None)"} if lora else None),
            "flops_lm": {"target_tokens": tok, "forward": lm_flops(tok), "dev_tokens": sel.get("dev_tokens"),
                         "dev_selection": lm_flops(sel.get("dev_tokens")),
                         "merge_build": (a.get("merge_flops") or {}).get("build", fl.get("build")),
                         "basis": "2 x 3,880,263,168 x tokens (language model only); merge build as recorded"},
            "gpu_hours": d.get("gpu_hours")}


def same_sessions(rec, ref):
    """the arm's sessions vs the reference run's, rule by rule (edits.npz sha256)"""
    if rec is None or not rec.get("sessions_sha"):
        return {"state": "no sessions"}
    if ref is None or not ref.get("sessions_sha"):
        return {"state": "unchecked (reference run missing)", "same": None}
    bad = {k: {"arm": v, "reference": ref["sessions_sha"].get(k)} for k, v in rec["sessions_sha"].items()
           if ref["sessions_sha"].get(k) != v}
    return {"state": "checked", "same": not bad, "n": len(rec["sessions_sha"]), "mismatches": bad,
            "reference": ref.get("run")}


def spearman(a, b):
    pr = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pr) < 3:
        return None

    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r, i = [0.0] * len(v), 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2.0
            i = j + 1
        return r
    ra, rb = ranks([x for x, _ in pr]), ranks([y for _, y in pr])
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return None if den == 0 else num / den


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


def verdict(r, ref, sess_check):
    if r is None:
        return {"state": "not run"}
    why = list(r.get("why_not_judged") or [])
    if sess_check is not None and sess_check.get("same") is False:
        why.append(f"sessions differ from {sess_check.get('reference')}")
    drop = []
    if ref is None:
        why.append("no lora2rm reference run")
    elif not ref.get("judged"):
        why.append(f"lora2rm reference not valid: {ref.get('why_not_judged')}")
    else:
        lr = ref.get("lora_regrade") or {}
        drop = list(lr.get("dropped_from_C3") or [])
        if lr.get("regrade_unknown"):
            why.append(f"lora2rm per-rule regrade status unknown for {lr['regrade_unknown']}")
    out = {"judged": not why, "why_not_judged": why, "same_sessions_as_reference": sess_check,
           "values": {k: r.get(k) for k in ("retention", "general_kept", "ppl_pct", "mmlu", "chosen", "route",
                                            "pick_setting_choice", "flops_lm", "gpu_hours")}}
    c1 = r.get("general_kept") is not None and r["general_kept"] >= 0.95
    c2 = r.get("ppl_pct") is not None and abs(r["ppl_pct"]) <= 2.0
    c3 = None
    if ref is not None:
        keep = [k for k in r["per_rule"] if k not in drop]
        ds, pr = paired(r["per_rule"], ref["per_rule"], keep)
        c3 = pr["n"] > 0 and pr["mean_d"] >= -0.05 and not (pr["sign_test"]["neg"] > pr["sign_test"]["pos"]
                                                            and pr["sign_test"]["p"] < 0.05)
        _, raw = paired(r["stacked_test_per_rule"], ref["stacked_test_per_rule"],
                        [k for k in r["stacked_test_per_rule"] if k not in drop])
        out["C3_dropped_rules"] = {"rules": drop, "count": len(drop),
                                   "rule": "lora2rm rules whose LoRA solo regrade differs from the record by more than one "
                                           "test item: left out of this bundle's C3 pairs (retention and raw-score auxiliary)"}
        out["C3_paired_retention"] = pr
        out["C3_aux_raw_stacked_test_paired"] = dict(raw, note="auxiliary, no verdict: stacked test score(arm) - stacked test "
                                                               "score(lora2rm) per rule, no denominator")
    out["C3_denominators"] = ("differ: retention = stacked test / the arm's OWN solo test (the gated rank-1 edit's for this arm, "
                              "the LoRA adapter's for lora2rm); C3 pairs ratios with different denominators")
    out.update(C1_general_kept=c1, C2_wiki=c2, C3_retention_vs_lora2rm=c3,
               pass_=bool(out["judged"] and c1 and c2 and c3) if out["judged"] else None)
    out["pass"] = out.pop("pass_")
    return out


def leak_run(run):
    d = load(run)
    if d is None:
        return None
    if d.get("unreadable"):
        return {"run": run, "usable": False, "why_not_used": ["result.json unreadable"]}
    why = []
    if d.get("smoke") and not SMOKE_MODE:
        why.append("smoke run")
    if d.get("warnings"):
        why.append(f"warnings {d.get('warnings')}")
    out = {"run": run, "usable": not why, "why_not_used": why, "n": (d.get("bundle") or {}).get("n"),
           "notes": d.get("notes"), "relation": d.get("relation"),
           "sessions_sha": {k: (v or {}).get("edits_npz_sha256") for k, v in (d.get("sessions") or {}).items()},
           "chat_heldout_overlap": ((d.get("checks") or {}).get("chat_heldout_overlap") or {}).get("total")}
    fl = d.get("flops") or {}
    tok = None if fl.get("tokens_in") is None else int(fl.get("tokens_in") or 0) + int(fl.get("tokens_out") or 0)
    out["flops_lm"] = {"tokens": tok, "forward": lm_flops(tok), "basis": "2 x 3,880,263,168 x tokens"}
    res = d.get("results") or {}
    for mode, r in res.items():
        m = {}
        for dom, sets in LEAK_SETS.items():
            for s_ in sets:
                v = (r.get(dom) or {}).get(s_) or {}
                m[f"{dom}_{s_}"] = {"sum_g": v.get("sum_g"), "sum_g_over_n": v.get("sum_g_over_n"), "write": v.get("write"),
                                    "per_edit": v.get("per_edit_gate_mean")}
        for grp in ("general_controls", "targets"):
            pooled = (((r.get("rule_prompts") or {}).get(grp) or {}).get("pooled") or {})
            for s_ in RULE_SETS:
                v = pooled.get(s_) or {}
                m[f"{grp}_{s_}"] = {"sum_g": v.get("sum_g"), "others_g": v.get("others_g"), "write": v.get("write"),
                                    "write_others": v.get("write_others")}
        pr = (((r.get("rule_prompts") or {}).get("general_controls") or {}).get("per_rule") or {})
        m["gc_format_others_by_rule"] = {k: ((v or {}).get("format") or {}).get("others_g") for k, v in pr.items()}
        out[mode] = m
    aux = {}
    if "installed" in res and "probe" in res:                          # pinned rule 5: installed / probe (no verdict)
        for key, v in out["installed"].items():
            if key == "gc_format_others_by_rule":
                continue
            a_, b_ = (v or {}).get("sum_g"), ((out["probe"].get(key) or {}).get("sum_g"))
            aux[key] = rnd(a_ / b_, 4) if a_ is not None and b_ else None
    out["installed_over_probe_sum_g"] = aux
    return out


def p2_bundle(lk, st):
    """Spearman of one bundle: the leak run's own relation when it linked the stacking run, else recomputed here from the
    leak run's per-rule others_g and the stacking run's per-rule general_kept after checking the sessions"""
    if lk is None or st is None:
        return {"r": None, "why": "leak or stacking run missing"}
    ss = {k: v for k, v in (st.get("sessions_sha") or {}).items()}
    diff = [k for k, v in (lk.get("sessions_sha") or {}).items() if ss.get(k) != v]
    if diff:
        return {"r": None, "why": f"leak and stacking sessions differ: {diff[:5]}"}
    r = (((lk.get("relation") or {}).get("installed") or {}).get("format") or {}).get("spearman_others_g_vs_general_kept")
    src = "leak run relation"
    if r is None:
        xs = (lk.get("installed") or {}).get("gc_format_others_by_rule") or {}
        kept = st.get("kept_per_rule") or {}
        ks = [k for k in xs if k in kept]
        r = spearman([xs[k] for k in ks], [kept[k] for k in ks])
        src = "recomputed here (leak per-rule others_g, stacking per-rule general_kept)"
    return {"r": rnd(r, 4), "source": src}


def smoke_main():
    out = {"mode": "smoke", "note": "hand-launched smoke runs (2-3 rules): parsed through the main functions; no verdict",
           "stack": {}, "leak": {}}
    for run, (b, arms) in SMOKE["stack"].items():
        ref_d = arm_rec_run(f"1.1_GSCALE_{b}_v9gatec", "v9gatec")
        refs = {"run": ref_d.get("run"), "sessions_sha": (ref_d or {}).get("sessions_sha")} if ref_d else None
        for a in arms:
            r = arm_rec_run(run, a, lora=a.startswith("lora"))
            sc = same_sessions(r, refs) if a in ROUTED or a == "v9gatec" else None   # smoke runs: v9gatec reference only
            v = verdict(r, None, sc)
            out["stack"][f"{run}/{a}"] = {"valid_in_smoke_mode": r.get("judged") if r else None, "why": (r or {}).get("why_not_judged"),
                                          "same_sessions_as_v9gatec": sc, "verdict_fields": sorted(v),
                                          "values": v.get("values")}
    for run, (b, a) in SMOKE["leak"].items():
        lk = leak_run(run)
        st = arm_rec_run(f"1.1_GSCALE_{b}_{a}", a)
        stx = {"sessions_sha": (st or {}).get("sessions_sha"), "kept_per_rule": {}} if st else None
        out["leak"][run] = {"usable_in_smoke_mode": lk.get("usable") if lk else None, "why": (lk or {}).get("why_not_used"),
                            "chat_heldout_overlap": (lk or {}).get("chat_heldout_overlap"),
                            "installed_over_probe_sum_g": (lk or {}).get("installed_over_probe_sum_g"),
                            "flops_lm": (lk or {}).get("flops_lm"),
                            "session_check_vs_stacking": (p2_bundle(lk, stx).get("why") or "same sessions") if lk and stx
                            else "no stacking run"}
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


def main():
    global SMOKE_MODE
    if "--smoke" in sys.argv[1:]:
        SMOKE_MODE = True
        return smoke_main()
    out = {"basis": {"same": "model Gemma 3 4B IT, GPU cs103 RTX PRO 6000, bundles and rule order, test items and graders, "
                             "general eval (MMLU 500, WikiText 49 x 1024); routed arms: the v9gatec sessions (sha256 checked)",
                     "different": "routed arms: the gate values at stacking time; v9gatecn: the edits themselves (trained with "
                                  "chat negatives); lora2rm: LoRA adapters merged by RegMean"},
           "stacking": {}, "session_checks": {}, "verdicts": {}, "leak": {}, "predictions": {}}
    for b in BUNDLES:
        out["stacking"][b] = {a: arm_rec_run(f"1.1_GSCALE_{b}_{a}", a, lora=a.startswith("lora")) for a in NEW_ARMS + REF_ARMS}
        out["leak"][b] = {a: leak_run(f"1.1_GSLEAK_{b}_{a}") for a in ("v9gatec", "v9gatecn")}
        out["session_checks"][b] = {a: same_sessions(out["stacking"][b][a], out["stacking"][b][SESSION_REF[a]])
                                    for a in SESSION_REF if out["stacking"][b][a] is not None}
    for b in TARGET_BUNDLES:
        ref = out["stacking"][b].get("lora2rm")
        out["verdicts"][b] = {a: verdict(out["stacking"][b].get(a), ref, out["session_checks"][b].get(a))
                              for a in NEW_ARMS if not (a.startswith("v9gatecn") and b.endswith("N50"))}
    for a in NEW_ARMS:
        for N in (("N20",) if a.startswith("v9gatecn") else ("N20", "N50")):
            vs = [out["verdicts"].get(f"{c}_{N}", {}).get(a) or {} for c in ("I", "II")]
            judged = all(v.get("judged") for v in vs)
            out["verdicts"][f"{a}@{N}"] = {"judged_both_chains": judged,
                                           "pass_both_chains": all(v.get("pass") for v in vs) if judged else None}
    # P1 (registered) + auxiliaries (pinned rule 5, no verdict)
    p1 = {}
    for chain, bns in CHAINS.items():
        xs = []
        for b, n in bns:
            lk = out["leak"][b].get("v9gatec")
            if lk and lk.get("usable"):
                xs.append((n, ((lk.get("probe") or {}).get("chat_format") or {}).get("sum_g_over_n")))
        xs = [(n, v) for n, v in xs if v]
        mm = round(max(v for _, v in xs) / min(v for _, v in xs), 3) if len(xs) >= 2 else None
        p1[chain] = {"per_edit_by_N": xs, "max_over_min": mm, "holds": None if mm is None else mm <= 1.5,
                     "aux_no_verdict": {
                         "installed_over_probe_sum_g": {b: ((out["leak"][b].get("v9gatec") or {}).get("installed_over_probe_sum_g"))
                                                        for b, _ in bns},
                         "write_norm_by_N": {n: {mode: {k: (((out["leak"][b].get("v9gatec") or {}).get(mode) or {}).get(k) or {}).get("write")
                                                        for k in ("chat_format", "chat_content", "wiki_all", "general_controls_format",
                                                                  "general_controls_gen")}
                                                 for mode in ("installed", "probe")} for b, n in bns}}}
    out["predictions"]["P1_linear_in_N"] = p1
    # P2 (pinned rules 1, 2)
    per_b = {}
    for b in BUNDLES:
        lk, st = out["leak"][b].get("v9gatec"), out["stacking"][b].get("v9gatec")
        res = p2_bundle(lk if (lk and lk.get("usable")) else None, st if (st and st.get("judged")) else None)
        res["leak_usable"] = bool(lk and lk.get("usable"))
        res["stacking_judged"] = bool(st and st.get("judged"))
        per_b[b] = res
    ready = all(per_b[b]["leak_usable"] and per_b[b]["stacking_judged"] and per_b[b]["r"] is not None for b in TARGET_BUNDLES)
    neg = sum(1 for b in TARGET_BUNDLES if (per_b[b]["r"] or 0) < 0)
    out["predictions"]["P2_rule_level"] = {
        "target_bundles": list(TARGET_BUNDLES), "by_bundle": {b: per_b[b] for b in TARGET_BUNDLES},
        "reported_not_judged": {b: per_b[b] for b in BUNDLES if b not in TARGET_BUNDLES},
        "judged": ready, "n_negative": neg if ready else None, "holds": (neg >= 3) if ready else None,
        "rule": "negative Spearman in at least 3 of the 4 target bundles; judged only when all four are readable"}
    order = []
    for b in BUNDLES:
        lk, st = out["leak"][b].get("v9gatec") or {}, out["stacking"][b].get("v9gatec") or {}
        order.append({"bundle": b, "chat_format_sum_g_installed": ((lk.get("installed") or {}).get("chat_format") or {}).get("sum_g"),
                      "general_kept_mean": st.get("general_kept")})
    out["predictions"]["P2_between_bundles_description_only"] = sorted(
        order, key=lambda x: (x["chat_format_sum_g_installed"] is None, x["chat_format_sum_g_installed"] or 0))
    # P3 (pinned rule 3): factual_update:0:100 once (the I_N7 copy)
    seen, pairs, skipped = set(), [], []
    for b in P3_BUNDLES:
        c, n = out["leak"][b].get("v9gatec"), out["leak"][b].get("v9gatecn")
        if not (c and c.get("usable") and n and n.get("usable")):
            skipped.append(f"{b}: leak run missing or not usable")
            continue
        cp = ((c.get("probe") or {}).get("chat_format") or {}).get("per_edit") or {}
        np_ = ((n.get("probe") or {}).get("chat_format") or {}).get("per_edit") or {}
        for k in cp:
            if k in seen:
                skipped.append(f"{b}/{k}: counted once (already paired in an earlier bundle)")
                continue
            if cp.get(k) is not None and np_.get(k) is not None:
                seen.add(k)
                pairs.append({"bundle": b, "rule": k, "v9gatec": cp[k], "v9gatecn": np_[k], "d": np_[k] - cp[k]})
    ds = [x["d"] for x in pairs]
    st = sign_test(ds)
    out["predictions"]["P3_v9gatecn_chat_gate_lower"] = {
        "n_pairs": len(ds), "expected_pairs": 12, "mean_d": rnd(sum(ds) / len(ds)) if ds else None, "sign_test": st,
        "judged": len(ds) == 12, "holds": (st["neg"] > st["pos"] and st["p"] < 0.05) if len(ds) == 12 else None,
        "pairs": pairs, "skipped": skipped}
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
