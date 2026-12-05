#!/usr/bin/env python3
"""1.1-kldiag: reads the 1.1_KLD runs and computes the predictions registered 12-05 14:4x (records/results/
2026-12-05_1.1_병합_KL_진단.md, "2단계 사전 등록", commit 14fc4e8). Standard library only.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.1/variants/1.1-kldiag/1.0/ops/kld_read.py
    ... python3 - --smoke|--smoke2 < ...      (the I_N7 smoke runs: checks and values only, no verdict)

A run is read only when it is final (result.json, partial false, errors 0), its off-wiki fingerprint is the P3 one, every
measurement reproduced the base exactly with chat sums ok, and its restore check passed; M / L also need their identity
(l0 = 0 headline within 1e-6 of the 1.1_RMAOOD / 1.1_RMALOOD record; L also the wiki ppl of GSCALE lora2rm).
"""
import json
import os
import statistics as st
import sys

FP = "906c00296e63933544f2703806f7e12a923f9bdbd8b234da92538e10e4b5896d"
BUNDLES = ("I_N20", "II_N20", "I_N50", "II_N50")
D4 = ("wiki", "code", "math", "chat")
BANDS = ("L0-8", "L9-16", "L17-25", "L26-33")
SMOKE = "--smoke" in sys.argv or "--smoke2" in sys.argv
SP = "1.1_KLD_smoke2_" if "--smoke2" in sys.argv else "1.1_KLD_smoke_"     # the second smoke (code/kldiag_19d5fdb)


def load(run):
    p = f"{run}/result.json"
    if not os.path.exists(p):
        return None, "not finished"
    d = json.load(open(p))
    a = next(iter(d["by_arm"].values()))
    why = []
    if d.get("partial") or d.get("errors") != 0:
        why.append(f"errors {d.get('errors')}")
    if (a.get("ood_base") or {}).get("fingerprint") != FP:
        why.append("fingerprint")
    if not ((a.get("ood_base") or {}).get("null_check") or {}).get("ok"):
        why.append("null check")
    bad = [t for t, m in (a.get("measurements") or {}).items() if not (m.get("base_reproduced") and m.get("chat_sums_ok"))]
    if bad:
        why.append(f"base / sums {bad[:3]}")
    if not (a.get("restore") or {}).get("ok"):
        why.append("restore")
    return {"d": d, "a": a, "why": why}, None


def kl(m, dom="wiki"):
    return m["headline"][dom]["kl_mean"]


def singles(tag, bundles):
    """{rule: {domain: KL}} from the S runs of arm tag (r1 / lo); per rule the run of its own bundle first"""
    out, hooks, notes, dup = {}, {}, [], {}
    for b in bundles:
        for p in ("p1", "p2"):
            run = f"1.1_KLD_S_{tag}_{b}_{p}"
            r, why = load(run)
            if r is None or r["why"]:
                notes.append(f"{run}: {why or r['why']}")
                continue
            if tag == "lo" and not (r["a"].get("fastlora_vs_dense_install") or {}).get("bit_equal"):
                notes.append(f"{run}: FastLora not bit-equal to Dense.install")
                continue
            for t, m in r["a"]["measurements"].items():
                if not t.startswith("single_"):
                    continue
                row = {d: kl(m, d) for d in D4}
                row["chat_ppl"] = m["headline"]["chat"]["ppl_pct"]
                row["session"] = m.get("session")
                tgt = hooks if t.endswith("_hooks") else out
                k = m["rule"]
                if k in tgt and tgt is out:
                    dup.setdefault(k, []).append((tgt[k]["wiki"], row["wiki"]))
                    continue
                tgt[k] = row
    return out, hooks, notes, dup


def l_hard_checks(la, b, args):
    """L run reading conditions added after the independent check (12-05 15:1x): install ok, the teacher-forced base NLL
    sum equal to ood_base's (1e-9), and for L0 / R0 / R100 the teacher-forced mean chat KL equal to the reference
    measurement (1e-6 relative): L0 = this run's l_full, R0 = 1.1_RMAROOD_<b>_v9regmean_awc/ood_l0.json, R100 = its
    ood_l<primary>.json; the primary must be l0 = 100 in the main runs (the smoke's saved primary is 300: --smoke reads
    ood_l300.json of the smoke's own rank-1 run instead)"""
    why = []
    if not (la.get("install") or {}).get("ok"):
        why.append("install not ok")
    tfq = la.get("q2_teacher_forced") or {}
    chk = tfq.get("base_nll_sum_check") or {}
    if not chk or max(chk.values()) > 1e-9:
        why.append(f"teacher-forced base NLL sum check {chk}")
    rm = la.get("rank1_merges") or {}
    lp = (rm.get("primary") or {}).get("lambda0")
    if not SMOKE and lp != 100:
        why.append(f"rank-1 primary lambda0 {lp} != 100")
    refrun = (args or {}).get("kld_rank1_run") if SMOKE else f"1.1_RMAROOD_{b}_v9regmean_awc"
    refs = {"L0": ("self", None)}
    try:
        refs["L0"] = ("l_full", la["measurements"]["l_full"]["headline"]["chat"]["kl_mean"])
        refs["R0"] = (f"{refrun}/ood_l0.json", json.load(open(f"{refrun}/ood_l0.json"))["headline"]["chat"]["kl_mean"])
        f100 = f"{refrun}/ood_l{lp:g}.json"
        refs["R100"] = (f100, json.load(open(f100))["headline"]["chat"]["kl_mean"])
    except Exception as ex:                                           # noqa: BLE001
        why.append(f"reference chat KL unreadable: {type(ex).__name__}: {ex}")
        return why
    out = {}
    for m, (src, ref) in refs.items():
        bc = (((tfq.get("by_model") or {}).get(m) or {}).get("by_class") or {})
        n = sum(x["n"] for x in bc.values())
        v = sum(x["kl"] for x in bc.values()) / n if n else None
        r = abs(v - ref) / ref if (v is not None and ref) else None
        out[m] = {"tf_chat_kl": v, "ref": ref, "ref_src": src, "rel_diff": r}
        if r is None or r > 1e-6:
            why.append(f"{m}: teacher-forced chat KL {v} vs {src} {ref}")
    la["_tf_identity"] = out
    return why


def med(xs):
    return st.median(xs) if xs else None


def main():
    res = {"notes": []}
    bset = ("I_N7",) if SMOKE else BUNDLES
    srcb = ("I_N7",) if SMOKE else ("I_N50", "II_N50")
    if SMOKE:
        s1, h1, n1, d1 = {}, {}, [], {}
        sl, hl_, nl, dl = {}, {}, [], {}
        for tag, tgt, hk, nn in (("r1", s1, h1, n1), ("lo", sl, hl_, nl)):
            r, why = load(f"{SP}S_{tag}_I_N7")
            if r is None or r["why"]:
                nn.append(f"smoke S {tag}: {why or r['why']}")
                continue
            for t, m in r["a"]["measurements"].items():
                (hk if t.endswith("_hooks") else tgt)[m["rule"]] = dict({d: kl(m, d) for d in D4}, session=m.get("session"))
            res[f"smoke_S_{tag}"] = {"fastlora": r["a"].get("fastlora_vs_dense_install"), "seconds": r["a"].get("seconds"),
                                     "max_mem": r["a"].get("max_memory_allocated_gib"), "flops_lm": r["a"].get("flops_lm", {}).get("total"),
                                     "per_measurement_s": [m["seconds"] for m in r["a"]["measurements"].values()]}
    else:
        s1, h1, n1, d1 = singles("r1", srcb)
        sl, hl_, nl, dl = singles("lo", srcb)
    res["notes"] += n1 + nl
    res["single_r1"], res["single_lo"], res["single_lo_hooks"] = s1, sl, hl_
    res["duplicate_rules_wiki"] = {"r1": d1, "lo": dl}
    per = {}
    for b in bset:
        M, why = load(f"{SP}M_{b}" if SMOKE else f"1.1_KLD_M_{b}")
        L, whyl = load(f"{SP}L_{b}" if SMOKE else f"1.1_KLD_L_{b}")
        row = {"M": why or (M["why"] if M else None), "L": whyl or (L["why"] if L else None)}
        if M and not M["why"] and not (M["a"].get("identity_l0") or {}).get("ok"):
            row["M"] = ["identity"]
        if L and not L["why"] and not ((L["a"].get("identity_l0") or {}).get("ok") and (L["a"].get("identity_ppl") or {}).get("ok")):
            row["L"] = ["identity"]
        if L and not row["L"]:                                         # verifier 12-05 15:1x: hard reading conditions
            row["L"] = l_hard_checks(L["a"], b, L["d"].get("args"))
        rules = (M or L)["d"]["bundle"]["rules"] if (M or L) else []
        row["n_rules"] = len(rules)
        if M and not row["M"]:
            mm = M["a"]["measurements"]
            M1 = {d: kl(mm["m_full"], d) for d in D4}
            row["M1"] = M1
            row["family_only"] = {t[7:]: kl(v) for t, v in mm.items() if t.startswith("m_only_")}
            row["family_minus"] = {t[8:]: kl(v) for t, v in mm.items() if t.startswith("m_minus_")}
            row["bands_r1"] = {t[7:]: kl(v) for t, v in mm.items() if t.startswith("m_band_")}
            ri = sorted(((kl(v), v["rule"]) for t, v in mm.items() if t.startswith("m_rule_")), reverse=True)
            row["rule_items_top5"] = ri[:5]
            row["rule_items_top3_share"] = (sum(x for x, _ in ri[:3]) / sum(x for x, _ in ri)) if ri else None
            row["resid_r1"] = {k: v["rel"] for k, v in (M["a"].get("resid") or {}).items()}
            row["identity_M"] = M["a"].get("identity_l0")
        if L and not row["L"]:
            la = L["a"]
            row["ML"] = {d: kl(la["measurements"]["l_full"], d) for d in D4}
            row["bands_lo"] = {t[7:]: kl(v) for t, v in la["measurements"].items() if t.startswith("l_band_")}
            row["resid_lo"] = (la.get("resid") or {}).get("l0", {}).get("rel")
            g = la.get("q2_generation") or {}
            row["q2"] = {m: {k: v[k] for k in ("median_len", "mean_len", "ended_share", "malformed_share",
                                                 "identical_to_base_share", "median_first_divergence", "mean_unigram_f1_vs_base",
                                                 "stop_kinds", "paired_vs_base")} for m, v in (g.get("by_model") or {}).items()}
            row["q2_ratio_len"] = g.get("ratio_median_len_vs_base")
            row["q2_noise"] = {k: (g.get("base_rerun_noise") or {}).get(k) for k in ("identical_to_base_share", "median_first_divergence")}
            tf = (la.get("q2_teacher_forced") or {}).get("by_model") or {}
            row["q2_tf"] = {m: {"boundary_share": v["boundary_T1_T2_T3_share_dnll"],
                                "by_class": {c: {k: x[k] for k in ("n", "share_positions", "share_dnll", "kl_mean", "nll_b_mean",
                                                                   "nll_e_mean", "argmax_agree", "entropy_change")}
                                             for c, x in v["by_class"].items()},
                                "assistant_content": v["assistant_content"], "eot_targets": v["eot_targets"]}
                            for m, v in tf.items()}
            row["identity_L"] = {"l0": la.get("identity_l0"), "ppl": la.get("identity_ppl"), "tf_chat_kl": la.get("_tf_identity")}
            row["L_seconds"], row["L_max_mem"], row["L_flops_lm"] = la.get("seconds"), la.get("max_memory_allocated_gib"), (la.get("flops_lm") or {}).get("total")
        if M:
            row["M_seconds"], row["M_max_mem"], row["M_flops_lm"] = M["a"].get("seconds"), M["a"].get("max_memory_allocated_gib"), (M["a"].get("flops_lm") or {}).get("total")
        cov = [k for k in rules if k in s1 and k in sl]
        row["singles_covered"] = f"{len(cov)} / {len(rules)}"
        # the single values must come from the same sessions this bundle merged (rule key AND session id)
        sess_r1 = {x["rule"]: x["session_id"] for x in ((M["d"].get("sessions") or {}).get("v9_kld_merged") or [])} if M else {}
        sess_lo = {x["rule"]: x["session_id"] for x in ((L["d"].get("sessions") or {}).get("lora2rm_kld") or [])} if L else {}
        bad_s = [k for k in cov if (k not in sess_r1 or s1[k].get("session") != sess_r1[k])
                 or (k not in sess_lo or sl[k].get("session") != sess_lo[k])]
        row["singles_session_mismatch"] = bad_s
        if bad_s:
            row["singles_not_read"] = f"session differs or bundle session list missing for {len(bad_s)} rules (M / L run needed)"
        if rules and len(cov) == len(rules) and not bad_s:
            for d in D4:
                a_ = [s1[k][d] for k in rules]
                b_ = [sl[k][d] for k in rules]
                row.setdefault("singles", {})[d] = {"mean_r1": st.mean(a_), "mean_lo": st.mean(b_), "sum_r1": sum(a_), "sum_lo": sum(b_),
                                                    "median_r1": med(a_), "median_lo": med(b_), "max_r1": max(a_), "max_lo": max(b_),
                                                    "rho_single": st.mean(a_) / st.mean(b_)}
                if "M1" in row and "ML" in row:
                    x = row["singles"][d]
                    x["rho_merged"] = row["M1"][d] / row["ML"][d]
                    x["alpha"] = x["rho_merged"] / x["rho_single"]
                    x["M1_over_sum_r1"] = row["M1"][d] / x["sum_r1"]
                    x["ML_over_sum_lo"] = row["ML"][d] / x["sum_lo"]
                    x["M1_over_mean_r1"] = row["M1"][d] / x["mean_r1"]
                    x["ML_over_mean_lo"] = row["ML"][d] / x["mean_lo"]
            fs = {}
            for F in ("iwi", "rfs", "cf"):
                ks = [k for k in rules if (("cf" if k.startswith("counterfact") else "rfs" if k.startswith("resistance") else "iwi") == F)]
                if ks:
                    fs[F] = {"n": len(ks), "share_sum_r1": sum(s1[k]["wiki"] for k in ks) / sum(s1[k]["wiki"] for k in rules),
                             "share_sum_lo": sum(sl[k]["wiki"] for k in ks) / sum(sl[k]["wiki"] for k in rules),
                             "mean_r1": st.mean(s1[k]["wiki"] for k in ks), "mean_lo": st.mean(sl[k]["wiki"] for k in ks)}
            row["singles_by_family_wiki"] = fs
            top = sorted((s1[k]["wiki"] for k in rules), reverse=True)
            row["singles_r1_top3_share_wiki"] = sum(top[:3]) / sum(top)
        per[b] = row
    res["by_bundle"] = per
    if SMOKE:
        print(json.dumps(res, indent=1, default=str))
        return
    # ---- registered predictions
    V = {}
    ok_b = [b for b in BUNDLES if "singles" in per[b] and "alpha" in per[b]["singles"]["wiki"]]
    if len(ok_b) == 4:
        sw = {b: per[b]["singles"]["wiki"] for b in BUNDLES}
        holds = all(sw[b]["rho_single"] <= 3 and sw[b]["alpha"] >= 2 for b in BUNDLES)
        inh = sum(1 for b in BUNDLES if sw[b]["alpha"] <= 1.25)
        V["K-A1"] = {"rho_single": {b: sw[b]["rho_single"] for b in BUNDLES}, "alpha": {b: sw[b]["alpha"] for b in BUNDLES},
                     "verdict": "선다" if holds else "서지 않는다",
                     "reading": "가(물려받음)" if inh >= 3 else ("둘 다" if not holds else "가가 주된 까닭이 아니다")}
        V["K-B2"] = {"M1_over_sum_r1": {b: sw[b]["M1_over_sum_r1"] for b in BUNDLES},
                     "ML_over_sum_lo": {b: sw[b]["ML_over_sum_lo"] for b in BUNDLES},
                     "verdict": "선다" if all(sw[b]["M1_over_sum_r1"] <= 1 and sw[b]["ML_over_sum_lo"] <= 1 for b in BUNDLES) else "서지 않는다"}
    else:
        V["K-A1"] = V["K-B2"] = {"verdict": "판정 안 됨", "bundles_ready": ok_b}
    n50 = [b for b in ("I_N50", "II_N50") if "singles" in per[b]]
    if len(n50) == 2:
        r = {b: per[b]["singles"]["wiki"]["median_r1"] / per[b]["singles"]["wiki"]["median_lo"] for b in n50}
        V["K-A2"] = {"median_ratio": r, "verdict": "선다" if all(0.5 <= x <= 2 for x in r.values()) else "서지 않는다"}
    else:
        V["K-A2"] = {"verdict": "판정 안 됨"}
    mb = [b for b in BUNDLES if "M1" in per[b]]
    if len(mb) == 4:
        c1, c1n, c2, d1, d1n = 0, 0, 0, 0, 0
        det = {}
        for b in BUNDLES:
            x = per[b]
            m1 = x["M1"]["wiki"]
            mins = {F: v / m1 for F, v in x["family_minus"].items()}
            c1 += int(any(v <= 0.5 for v in mins.values()))
            c1n += int(all(v > 0.75 for v in mins.values()))
            c2 += int((x["rule_items_top3_share"] or 0) >= 0.5)
            bd = {k: v / m1 for k, v in x["bands_r1"].items()}
            d1 += int(bd.get("L26-33", 0) >= 0.5 and max(bd, key=bd.get) == "L26-33")
            d1n += int(bd.get("L26-33", 1) <= 0.25)
            det[b] = {"minus_over_M1": mins, "top3_share": x["rule_items_top3_share"], "bands_over_M1": bd}
        V["K-C1"] = {"n": c1, "n_opposite": c1n, "verdict": "선다" if c1 >= 3 else ("반대(몰려 있지 않다)" if c1n >= 3 else "서지 않는다")}
        V["K-C2"] = {"n": c2, "verdict": "선다" if c2 >= 3 else "서지 않는다"}
        V["K-D1"] = {"n": d1, "n_opposite": d1n, "verdict": "선다" if d1 >= 3 else ("반대(뒤쪽 층이 아니다)" if d1n >= 3 else "서지 않는다")}
        V["C_D_detail"] = det
    else:
        V["K-C1"] = V["K-C2"] = V["K-D1"] = {"verdict": "판정 안 됨", "bundles_ready": mb}
    lb = [b for b in BUNDLES if "q2" in per[b]]
    if len(lb) == 4:
        q = {}
        for m in ("L0", "R0"):
            r = {b: per[b]["q2"][m]["paired_vs_base"]["p_short"] for b in BUNDLES}   # amendment 12-05 14:5x
            e = {b: per[b]["q2"][m]["ended_share"] - per[b]["q2"]["B"]["ended_share"] for b in BUNDLES}
            bs = {b: per[b]["q2_tf"][m]["boundary_share"] for b in BUNDLES}
            q[m] = {"ratio": r, "n_in": sum(1 for x in r.values() if x is not None and 0.35 <= x <= 0.65),
                    "n_short": sum(1 for x in r.values() if x is not None and x > 0.65),
                    "n_long": sum(1 for x in r.values() if x is not None and x < 0.35),
                    "median_len_ratio": {b: per[b]["q2_ratio_len"][m] for b in BUNDLES},
                    "ended_diff": e, "n_ended_ok": sum(1 for x in e.values() if abs(x) <= 0.05),
                    "boundary_share": bs, "n_bs_le_04": sum(1 for x in bs.values() if x <= 0.4),
                    "n_bs_ge_06": sum(1 for x in bs.values() if x >= 0.6)}
        # per model (L0, R0 separately; registration "L0와 R0 각각"); the registered verdict holds only if both hold
        def v1(x):
            return "선다" if x["n_in"] >= 3 else ("반대(일찍 끝냄)" if x["n_short"] >= 3 else
                                                ("반대(길게 씀)" if x["n_long"] >= 3 else "서지 않는다"))

        def v4(x):
            return "선다" if x["n_bs_le_04"] >= 3 else ("반대(차례 경계에 몰림)" if x["n_bs_ge_06"] >= 3 else "서지 않는다")
        pm1 = {m: v1(q[m]) for m in q}
        pm2 = {m: ("선다" if q[m]["n_ended_ok"] >= 3 else "서지 않는다") for m in q}
        pm4 = {m: v4(q[m]) for m in q}

        def overall(pm):
            return "선다" if all(x == "선다" for x in pm.values()) else "서지 않는다"
        V["Q2-1"] = {"metric": "p_short = shorter / (shorter + longer), censoring-aware pairs with the base (budget 1024)",
                     "by_model": {m: dict({k: q[m][k] for k in ("ratio", "n_in", "n_short", "n_long", "median_len_ratio")},
                                          verdict=pm1[m]) for m in q},
                     "verdict": overall(pm1)}
        V["Q2-2"] = {"by_model": {m: dict({k: q[m][k] for k in ("ended_diff", "n_ended_ok")}, verdict=pm2[m]) for m in q},
                     "verdict": overall(pm2)}
        f = {b: {m: per[b]["q2"][m]["malformed_share"] for m in per[b]["q2"]} for b in BUNDLES}
        worst = [m for m in ("L0", "R0", "R100") if sum(1 for b in BUNDLES if f[b][m] > 0.05) >= 2]
        V["Q2-3"] = {"malformed": f, "verdict": "선다" if all(v <= 0.02 for b in BUNDLES for v in f[b].values()) else
                     ("반대(구조가 깨진다: " + ", ".join(worst) + ")" if worst else "서지 않는다")}
        V["Q2-4"] = {"by_model": {m: dict({k: q[m][k] for k in ("boundary_share", "n_bs_le_04", "n_bs_ge_06")}, verdict=pm4[m])
                                  for m in q}, "verdict": overall(pm4)}
    else:
        for k in ("Q2-1", "Q2-2", "Q2-3", "Q2-4"):
            V[k] = {"verdict": "판정 안 됨", "bundles_ready": lb}
        for k in ("Q2-1", "Q2-2", "Q2-4"):
            V[k]["by_model"] = {"L0": {"verdict": "판정 안 됨"}, "R0": {"verdict": "판정 안 됨"}}
    res["verdicts"] = V
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
