#!/usr/bin/env python3
"""1.1-gscalefix reader (12-05 02:5x): the pre-registered verdicts of records/results/2026-12-05_1.1_쌓기_고침_계획.md from the
runs' result.json files. Standard library only; reads cs103's 1.0/runs:
    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.1/variants/1.1-gscalefix/1.0/ops/gscalefix_read.py
Stacking runs 1.1_GSCALE_<bundle>_<arm> (gate_stack.py, the same fields gscale_read.py reads), leak runs
1.1_GSLEAK_<bundle>_<arm> (gscale_leak.py).
Verdict per routed / v9gatecn arm and bundle (I_N20, II_N20, I_N50, II_N50; v9gatecn: N20 only):
  C1 general_kept_mean (stacked) >= 0.95
  C2 |wiki ppl change %| <= 2
  C3 retention paired by rule with lora2rm of the same bundle (rules whose retention is defined in both): mean d >= -0.05,
     d = retention(arm) - retention(lora2rm), and the exact two-sided sign test on the non-zero d does not show the arm lower
     (not (negatives > positives and p < 0.05))
  valid only when base_check.match, install ok, restore ok, errors 0. An arm passes at N when both chains pass C1-C3.
Leak predictions: P1 per-edit chat-format leak sum_g / N (probe mode) within a factor 1.5 across the chain's N (linear
growth); P2 within a bundle Spearman(others_g at general_controls format, stacked general_kept) < 0 (installed mode), in the
majority of the bundles read; P3 v9gatecn's held-out chat-format per-edit gate mean below v9gatec's on the same core rules
(probe mode, paired by rule, sign test, I_N7 + II_N6).
"""
import json
import math
import os

BUNDLES = ("I_N7", "II_N6", "I_N20", "II_N20", "I_N50", "II_N50")
NEW_ARMS = ("v9gatec_thr", "v9gatec_topk1", "v9gatec_topk2", "v9gatecn")
REF_ARMS = ("v9gatec", "v9gatec_ta", "lora2rm", "lora2")
CHAINS = {"I": (("I_N7", 7), ("I_N20", 20), ("I_N50", 50)), "II": (("II_N6", 6), ("II_N20", 20), ("II_N50", 50))}


def load(run):
    p = f"{run}/result.json"
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:                                                  # noqa: BLE001
        return {"unreadable": True}


def arm_rec(bundle, arm):
    d = load(f"1.1_GSCALE_{bundle}_{arm}")
    if d is None or d.get("unreadable"):
        return d
    a = (d.get("by_arm") or {}).get(arm) or {}
    s, g = a.get("summary") or {}, a.get("general") or {}
    return {"retention": s.get("retention_test_mean"), "general_kept": s.get("general_kept_mean"), "ppl_pct": g.get("ppl_pct"),
            "mmlu": g.get("mmlu_points"), "base": (d.get("base_check") or {}).get("match"), "errors": d.get("errors"),
            "install": (a.get("install") or {}).get("ok"), "restore": (a.get("restore") or {}).get("ok"),
            "chosen": (a.get("selection") or {}).get("chosen"), "route": (a.get("selection") or {}).get("route_of_chosen"),
            "dev_tokens": (a.get("selection") or {}).get("dev_tokens"), "dev_flops": (a.get("selection") or {}).get("dev_flops"),
            "per_rule": {k: (v or {}).get("retention_test") for k, v in (a.get("stacked") or {}).items()},
            "kept_per_rule": {k: (v or {}).get("general_kept") for k, v in (a.get("stacked") or {}).items()},
            "flops_total": (d.get("flops") or {}).get("total"), "gpu_hours": d.get("gpu_hours")}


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
        return {"pos": 0, "neg": 0, "p": 1.0}
    k = min(pos, neg)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"pos": pos, "neg": neg, "p": round(p, 4)}


def verdict(r, ref):
    if r is None:
        return {"state": "not run"}
    valid = bool(r.get("base") and r.get("install") and r.get("restore") and not r.get("errors"))
    c1 = r["general_kept"] is not None and r["general_kept"] >= 0.95
    c2 = r["ppl_pct"] is not None and abs(r["ppl_pct"]) <= 2.0
    c3, paired = None, None
    if ref is not None:
        ds = [r["per_rule"][k] - ref["per_rule"][k] for k in r["per_rule"]
              if r["per_rule"].get(k) is not None and ref["per_rule"].get(k) is not None]
        st = sign_test(ds)
        md = sum(ds) / len(ds) if ds else None
        c3 = md is not None and md >= -0.05 and not (st["neg"] > st["pos"] and st["p"] < 0.05)
        paired = {"n": len(ds), "mean_d": None if md is None else round(md, 4), "sign_test": st}
    return {"valid": valid, "C1_general_kept": c1, "C2_wiki": c2, "C3_retention_vs_lora2rm": c3, "paired": paired,
            "pass": bool(valid and c1 and c2 and c3), "values": {k: r.get(k) for k in ("retention", "general_kept", "ppl_pct",
                                                                                         "mmlu", "chosen", "route", "dev_tokens",
                                                                                         "dev_flops", "flops_total", "gpu_hours")}}


def leak(bundle, arm):
    d = load(f"1.1_GSLEAK_{bundle}_{arm}")
    if d is None or d.get("unreadable"):
        return None
    out = {"n": (d.get("bundle") or {}).get("n"), "warnings": d.get("warnings"), "relation": d.get("relation"),
           "gc_format_others_by_rule": {k: (((v or {}).get("format") or {}).get("others_g"))
                                        for k, v in ((((d.get("results") or {}).get("installed") or {}).get("rule_prompts") or {})
                                                     .get("general_controls") or {}).get("per_rule", {}).items()}}
    for mode, res in (d.get("results") or {}).items():
        ch = (res.get("chat") or {})
        gc = ((res.get("rule_prompts") or {}).get("general_controls") or {}).get("pooled") or {}
        out[mode] = {"chat_format_sum_g": (ch.get("format") or {}).get("sum_g"),
                     "chat_format_sum_g_over_n": (ch.get("format") or {}).get("sum_g_over_n"),
                     "chat_content_sum_g": (ch.get("content") or {}).get("sum_g"),
                     "wiki_sum_g": ((res.get("wiki") or {}).get("all") or {}).get("sum_g"),
                     "gc_format_others_g": (gc.get("format") or {}).get("others_g"),
                     "gc_gen_others_g": (gc.get("gen") or {}).get("others_g"),
                     "chat_format_per_edit": (ch.get("format") or {}).get("per_edit_gate_mean")}
    return out


def main():
    out = {"stacking": {}, "verdicts": {}, "leak": {}, "predictions": {}}
    for b in BUNDLES:
        out["stacking"][b] = {a: arm_rec(b, a) for a in NEW_ARMS + REF_ARMS}
        out["leak"][b] = {a: leak(b, a) for a in ("v9gatec", "v9gatecn")}
    for b in ("I_N20", "II_N20", "I_N50", "II_N50"):
        ref = out["stacking"][b].get("lora2rm")
        out["verdicts"][b] = {a: verdict(out["stacking"][b].get(a), ref) for a in NEW_ARMS
                              if not (a == "v9gatecn" and b.endswith("N50"))}
    for a in NEW_ARMS:
        for N in (("N20",) if a == "v9gatecn" else ("N20", "N50")):
            vs = [out["verdicts"].get(f"{c}_{N}", {}).get(a) or {} for c in ("I", "II")]
            out["verdicts"][f"{a}@{N}"] = {"pass_both_chains": all(v.get("pass") for v in vs),
                                           "read": all("valid" in v for v in vs)}
    p1 = {}
    for chain, bns in CHAINS.items():
        xs = [(n, ((out["leak"][b].get("v9gatec") or {}).get("probe") or {}).get("chat_format_sum_g_over_n")) for b, n in bns]
        xs = [(n, v) for n, v in xs if v]
        p1[chain] = {"per_edit_by_N": xs, "max_over_min": round(max(v for _, v in xs) / min(v for _, v in xs), 3) if len(xs) >= 2 else None}
        p1[chain]["holds"] = None if p1[chain]["max_over_min"] is None else p1[chain]["max_over_min"] <= 1.5
    out["predictions"]["P1_linear_in_N"] = p1
    rel = []
    for b in BUNDLES:
        lk = out["leak"][b].get("v9gatec") or {}
        r = (((lk.get("relation") or {}).get("installed") or {}).get("format") or {}).get("spearman_others_g_vs_general_kept")
        if r is None and lk.get("gc_format_others_by_rule") and out["stacking"][b].get("v9gatec"):
            kept = out["stacking"][b]["v9gatec"].get("kept_per_rule") or {}     # the leak run finished before the stacking run
            ks = [k for k in lk["gc_format_others_by_rule"] if k in kept]
            r = spearman([lk["gc_format_others_by_rule"][k] for k in ks], [kept[k] for k in ks])
        if r is not None:
            rel.append((b, round(r, 4)))
    out["predictions"]["P2_rule_level"] = {"by_bundle": rel, "n_negative": sum(1 for _, r in rel if r < 0),
                                           "holds": (sum(1 for _, r in rel if r < 0) > len(rel) / 2) if rel else None}
    ds = []
    for b in ("I_N7", "II_N6"):
        c = (((out["leak"][b].get("v9gatec") or {}).get("probe") or {}).get("chat_format_per_edit") or {})
        n = (((out["leak"][b].get("v9gatecn") or {}).get("probe") or {}).get("chat_format_per_edit") or {})
        ds += [n[k] - c[k] for k in c if k in n and c[k] is not None and n[k] is not None]
    st = sign_test(ds)
    out["predictions"]["P3_v9gatecn_chat_gate_lower"] = {"n": len(ds), "mean_d": round(sum(ds) / len(ds), 6) if ds else None,
                                                         "sign_test": st, "holds": (st["neg"] > st["pos"] and st["p"] < 0.05) if ds else None}
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
