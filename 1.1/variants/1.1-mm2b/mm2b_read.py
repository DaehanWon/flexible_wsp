#!/usr/bin/env python3
"""1.1-mm2b reader (registration H, records/results/2026-12-05_1.1_둘째_모델_계획.md): the values of every point of the
second-target bundle beside plain's and uniform-30's, the identity / validity checks, the generation table. No verdict
(the orchestrator computes H1-H5 from the registration). Standard library only; reads cs103's 1.0/runs:
    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.1/variants/1.1-mm2b/mm2b_read.py
    ... python3 - --smoke      the 2-rule smoke runs 1.1_MM2B_smoke_{st1,st2,kld} (checks only)
Points and their sources (same rules, sessions, anchor text, measurement texts and card type in every run):
  plain  score + general: 1.1_MM2B_I_N20_lora2rm (by_arm.lora2rm); off-wiki: 1.1_MM2B_I_N20_kld_L (measurements.l_full);
         general also in each strat run's "plain" point (identity)
  u30    score + general: 1.1_MM2B_I_N20_lora2rm_awc_grid grid[30]; off-wiki: 1.1_MM2B_I_N20_lora2rm_awc_ood ood[30], and the
         strat runs' "repro" point (the same operation; identity)
  f30 / f300  score, general, off-wiki: 1.1_MM2B_I_N20_lora2rm_strat_tgt_f30 / _f300 grid[f<lf>] (lambda_cont 1)
  gen    1.1_MM2B_I_N20_kld_L q2_generation (B = unedited, L0 = plain) and q2_teacher_forced
"score" = summary.test_reward_mean as stored (4 decimals) and the unrounded mean of stacked[rule].test_reward."""
import json
import os
import sys

SMOKE = "--smoke" in sys.argv
B = "smoke2" if SMOKE else "I_N20"
P = "1.1_MM2B_smoke_" if SMOKE else "1.1_MM2B_I_N20_"
RUNS = ({"rm": "1.1_MM2B_smoke_st1", "grid": "1.1_MM2B_smoke_st1", "ood": "1.1_MM2B_smoke_st2",
         "f30": "1.1_MM2B_smoke_st2", "f300": None, "kld": "1.1_MM2B_smoke_kld"} if SMOKE else
        {"rm": P + "lora2rm", "grid": P + "lora2rm_awc_grid", "ood": P + "lora2rm_awc_ood",
         "f30": P + "lora2rm_strat_tgt_f30", "f300": P + "lora2rm_strat_tgt_f300", "kld": P + "kld_L"})
BASE = {"ppl": 13.097277460454196, "mmlu_correct": 320, "mmlu_n": 500}      # 1.1_MM2_smoke_ge (cs103 RTX PRO 6000)
FP = "e8a38f5bc5e698899c91e012c0abeba9b0cf4ead5bcdae40fefe8d387f7b8ac6"
DOMS = ("wiki", "code", "math", "chat")
TOL = 1e-6


def load(run):
    if not run or not os.path.exists(f"{run}/result.json"):
        return None
    try:
        return json.load(open(f"{run}/result.json"))
    except Exception:                                                  # noqa: BLE001
        return {"unreadable": True}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rel(x, y):
    return None if x is None or y is None else abs(x - y) / max(abs(y), 1e-30)


def ood_values(hl):
    cg = (((hl.get("chat") or {}).get("chat_groups") or {}).get("by_target") or {})
    out = {f"kl_{k}": (hl.get(k) or {}).get("kl_mean") for k in DOMS}
    out.update({f"ppl_pct_{k}": (hl.get(k) or {}).get("ppl_pct") for k in DOMS})
    out.update({f"agree_{k}": (hl.get(k) or {}).get("argmax_agree") for k in DOMS})
    for g in ("format", "content"):
        x = cg.get(g) or {}
        out.update({f"chat_{g}_kl": x.get("kl_mean"), f"chat_{g}_n": x.get("n"), f"chat_{g}_agree": x.get("argmax_agree"),
                    f"chat_{g}_ppl_pct": x.get("ppl_pct")})
    return out


def run_checks(d, arm, smoke_ok):
    why = []
    if d is None:
        return ["not run"]
    if d.get("unreadable"):
        return ["result.json unreadable"]
    if d.get("partial"):
        why.append("partial (running or stopped)")
    if d.get("errors") != 0:
        why.append(f"errors {d.get('errors')!r}")
    if (d.get("args") or {}).get("smoke") and not smoke_ok:
        why.append("smoke run")
    bc = d.get("base_check") or {}
    if not bc.get("match"):
        why.append(f"unedited model does not reproduce the base {BASE}: {bc}")
    if arm not in (d.get("by_arm") or {}):
        why.append(f"no by_arm[{arm}]")
    return why


def sessions(d, arm):
    return {x.get("rule"): (x.get("session_id"), x.get("edits_npz_sha256"), x.get("run_id"))
            for x in ((d or {}).get("sessions") or {}).get(arm) or []}


def graded(g):
    st, s_, gen = g.get("stacked") or {}, g.get("summary") or {}, g.get("general") or {}
    raw = [v.get("test_reward") for v in st.values() if (v or {}).get("test_reward") is not None]
    sc = s_.get("test_reward_mean")                                    # lora2rm's summary has no test_reward_mean:
    src = "summary.test_reward_mean (as stored)" if sc is not None else "mean of stacked test_reward rounded to 4 places (no stored value)"
    if sc is None and raw:
        sc = round(mean(raw), 4)
    return {"score": sc, "score_source": src, "score_unrounded": mean(raw), "n_rules": s_.get("n_rules"),
            "n_graded": s_.get("n_graded", len(raw)), "general_kept": s_.get("general_kept_mean"),
            "retention": s_.get("retention_test_mean"), "mmlu_points": gen.get("mmlu_points"),
            "mmlu_correct": gen.get("mmlu_correct"), "wiki_ppl": gen.get("ppl"), "wiki_ppl_pct": gen.get("ppl_pct"),
            "per_rule": {k: (v or {}).get("test_reward") for k, v in st.items()}}


def ood_ok(g, why, tag):
    san = (g.get("ood") or {}).get("sanity") or {}
    for nm, ok in (("base_reproduced", (san.get("base_reproduced") or {}).get("ok")),
                   ("chat sums", all((san.get("chat_sums_ok") or {}).values()) if san.get("chat_sums_ok") else False),
                   ("ood wiki ppl = general_eval wiki ppl", (san.get("wiki_vs_general_eval") or {}).get("ok"))):
        if not ok:
            why.append(f"{tag}: {nm}")


def main():
    out = {"bundle": B, "runs": RUNS, "checks": {}, "points": {}, "identity": {}, "generation": None}
    D = {k: load(v) for k, v in RUNS.items()}
    ref_sess = None
    # plain: lora2rm
    d = D["rm"]
    w = run_checks(d, "lora2rm", SMOKE)
    if d and not d.get("unreadable") and "lora2rm" in (d.get("by_arm") or {}):
        a = d["by_arm"]["lora2rm"]
        for nm in ("install", "restore"):
            if not (a.get(nm) or {}).get("ok"):
                w.append(f"lora2rm {nm} check")
        out["points"]["plain"] = graded(a)
        ref_sess = sessions(d, "lora2rm")
    out["checks"]["rm"] = w
    # uniform 30: awc_grid
    d = D["grid"]
    w = run_checks(d, "lora2rm_awc_grid", SMOKE)
    if d and not d.get("unreadable") and "lora2rm_awc_grid" in (d.get("by_arm") or {}):
        a = d["by_arm"]["lora2rm_awc_grid"]
        gr = a.get("grid") or {}
        for key, g in sorted(gr.items(), key=lambda kv: float(kv[0])):
            for nm in ("install", "restore"):
                if not (g.get(nm) or {}).get("ok"):
                    w.append(f"grid {key}: {nm}")
            out["points"][f"u{float(key):g}"] = graded(g)
        if not (a.get("titles_check") or {}).get("disjoint"):
            w.append("titles check")
        out["anchor"] = {k: (a.get("anchor") or {}).get(k) for k in ("n_tokens", "ids_sha256")}
        s = sessions(d, "lora2rm_awc_grid")
        if ref_sess is not None and s != ref_sess:
            w.append("sessions differ from the lora2rm run")
        ref_sess = ref_sess or s
    out["checks"]["grid"] = w
    # uniform off-wiki: awc_ood
    d = D["ood"]
    w = run_checks(d, "lora2rm_awc_ood", SMOKE)
    uood = {}
    if d and not d.get("unreadable") and "lora2rm_awc_ood" in (d.get("by_arm") or {}):
        a = d["by_arm"]["lora2rm_awc_ood"]
        ob = a.get("ood_base") or {}
        if ob.get("fingerprint") not in (None, FP):
            w.append(f"off-wiki fingerprint {ob.get('fingerprint')}")
        if not (ob.get("null_check") or {}).get("ok") or not (ob.get("wiki_regression") or {}).get("ok"):
            w.append(f"unedited off-wiki pass: {ob.get('null_check')}, {ob.get('wiki_regression')}")
        for key, g in (a.get("ood") or {}).items():
            for nm in ("install", "restore"):
                if not (g.get(nm) or {}).get("ok"):
                    w.append(f"ood {key}: {nm}")
            ood_ok(g, w, f"ood {key}")
            uood[f"{float(key):g}"] = ood_values((g.get("ood") or {}).get("headline") or {})
        s = sessions(d, "lora2rm_awc_ood")
        if ref_sess is not None and s != ref_sess:
            w.append("sessions differ")
    out["checks"]["ood"] = w
    for k, v in uood.items():
        out["points"].setdefault("u" + k if k != "0" else "plain_ood_from_awc_ood", {})["ood"] = v
    # strat runs
    for tag in ("f30", "f300"):
        d = D[tag]
        if RUNS[tag] is None:
            continue
        w = run_checks(d, "lora2rm_strat_tgt", SMOKE)
        if d and not d.get("unreadable") and "lora2rm_strat_tgt" in (d.get("by_arm") or {}):
            a = d["by_arm"]["lora2rm_strat_tgt"]
            out.setdefault("strata", {})[tag] = {k: (a.get("strata") or {}).get(k) for k in (
                "kind", "rows_total", "rows_C", "rows_F", "rows_chat", "rows_wiki", "F_in", "F_tgt", "F_both",
                "chat_last_rows_without_next", "repro_lambda_cont", "repro_lambda_fmt")}
            for pn, g in (a.get("grid") or {}).items():
                for nm in ("install", "restore"):
                    if not (g.get(nm) or {}).get("ok"):
                        w.append(f"{pn}: {nm}")
                if pn != "plain":
                    ood_ok(g, w, pn)
                v = graded(g) if pn.startswith("f") else {
                    "mmlu_points": (g.get("general") or {}).get("mmlu_points"), "wiki_ppl": (g.get("general") or {}).get("ppl"),
                    "wiki_ppl_pct": (g.get("general") or {}).get("ppl_pct"), "mmlu_correct": (g.get("general") or {}).get("mmlu_correct")}
                v.update(lambda_cont=g.get("lambda_cont"), lambda_fmt=g.get("lambda_fmt"))
                if g.get("ood"):
                    v["ood"] = ood_values((g["ood"].get("headline") or {}))
                if pn.startswith("f"):
                    out["points"][pn] = v
                else:
                    out["identity"].setdefault(f"{tag}_{pn}", v)
            s = sessions(d, "lora2rm_strat_tgt")
            if ref_sess is not None and s != ref_sess:
                w.append("sessions differ")
        out["checks"][tag] = w
    # kld L: plain off-wiki + generation
    d = D["kld"]
    w = run_checks(d, "lora2rm_kld", SMOKE)
    if d and not d.get("unreadable") and "lora2rm_kld" in (d.get("by_arm") or {}):
        a = d["by_arm"]["lora2rm_kld"]
        if not (a.get("restore") or {}).get("ok"):
            w.append("restore check")
        if not (a.get("install") or {}).get("ok"):
            w.append("install check")
        ob = a.get("ood_base") or {}
        if ob.get("fingerprint") != FP:
            w.append(f"off-wiki fingerprint {ob.get('fingerprint')}")
        lf = (a.get("measurements") or {}).get("l_full") or {}
        if not lf.get("base_reproduced") or not lf.get("chat_sums_ok"):
            w.append(f"l_full: base_reproduced {lf.get('base_reproduced')}, chat sums {lf.get('chat_sums_ok')}")
        out["points"].setdefault("plain", {})["ood"] = ood_values(lf.get("headline") or {})
        out["identity"]["kld_wiki_ppl"] = (a.get("identity_ppl") or {}).get("ppl")
        q = a.get("q2_generation") or {}
        bm = q.get("by_model") or {}
        out["generation"] = {
            "prompts": (q.get("prompts") or {}).get("n"), "budget": q.get("budget"), "stop_ids": q.get("stop_ids"),
            "turn_markers": a.get("turn_markers"),
            "by_model": {m: {k: v.get(k) for k in ("n", "ended_share", "median_len", "mean_len", "malformed_share",
                                                     "identical_to_base_share", "stop_kinds")} | {"paired_vs_base": v.get("paired_vs_base")}
                         for m, v in bm.items()},
            "base_rerun_identical_share": (q.get("base_rerun_noise") or {}).get("identical_to_base_share"),
            "teacher_forced": {m: {"boundary_T1_T2_T3_share_dnll": v.get("boundary_T1_T2_T3_share_dnll"),
                                   "by_class_kl": {c: (x or {}).get("kl_mean") for c, x in (v.get("by_class") or {}).items()},
                                   "assistant_content": v.get("assistant_content")}
                               for m, v in ((a.get("q2_teacher_forced") or {}).get("by_model") or {}).items()}}
        s = sessions(d, "lora2rm_kld")
        if ref_sess is not None and s != ref_sess:
            w.append("sessions differ")
    out["checks"]["kld"] = w
    out["sessions"] = {k: v[0] for k, v in (ref_sess or {}).items()}
    out["sessions_runs"] = sorted({v[2] for v in (ref_sess or {}).values()})
    # identities: plain general in lora2rm vs strat plain vs kld; repro vs awc_ood[30] and awc_grid[30]
    pl = out["points"].get("plain") or {}
    for k, v in list(out["identity"].items()):
        if k.endswith("_plain"):
            v["wiki_ppl_rel_diff_vs_lora2rm"] = rel(v.get("wiki_ppl"), pl.get("wiki_ppl"))
        if k.endswith("_repro"):
            u = out["points"].get("u30") or {}
            v["wiki_ppl_rel_diff_vs_awc_grid_30"] = rel(v.get("wiki_ppl"), u.get("wiki_ppl"))
            if v.get("ood") and u.get("ood"):
                v["ood_max_rel_diff_vs_awc_ood_30"] = max((rel(x, u["ood"].get(kk)) or 0.0) for kk, x in v["ood"].items()
                                                         if isinstance(x, float))
    if out["identity"].get("kld_wiki_ppl") is not None:
        out["identity"]["kld_wiki_ppl_rel_diff_vs_lora2rm"] = rel(out["identity"]["kld_wiki_ppl"], pl.get("wiki_ppl"))
    # beside plain and u30
    ref = {"plain": out["points"].get("plain") or {}, "u30": out["points"].get("u30") or {}}
    for pn, v in out["points"].items():
        o = v.get("ood") or {}
        for rn, r in ref.items():
            ro = r.get("ood") or {}
            if o.get("chat_format_kl") is not None and ro.get("chat_format_kl"):
                v[f"format_kl_ratio_vs_{rn}"] = o["chat_format_kl"] / ro["chat_format_kl"]
            if o.get("chat_content_kl") is not None and ro.get("chat_content_kl"):
                v[f"content_kl_ratio_vs_{rn}"] = o["chat_content_kl"] / ro["chat_content_kl"]
            if v.get("score") is not None and r.get("score") is not None:
                v[f"score_minus_{rn}"] = v["score"] - r["score"]
                v[f"score_unrounded_minus_{rn}"] = v["score_unrounded"] - r["score_unrounded"]
        if o.get("chat_format_kl") is not None and o.get("chat_content_kl"):
            v["format_over_content_kl"] = o["chat_format_kl"] / o["chat_content_kl"]
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
