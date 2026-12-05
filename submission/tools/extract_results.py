#!/usr/bin/env python3
"""Build the compact data block embedded in reproduce_results.ipynb from the result readers' JSON output.

Usage: python3 extract_results.py <reader_json_dir> <out.json>
The reader JSON files are produced by running the readers against the per-run result.json files
(gscale.json, rma_grid.json, rma_loraood.json, rma_rank1ood.json, rma_strat.json, kld.json, mm2b.json).
Only values are copied (no recomputation of verdicts); the notebook computes every table and ratio from them.
Standard library only.
"""
import json
import os
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
PREREG = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prereg")


def load(name):
    p = os.path.join(SRC, name)
    return json.load(open(p)) if os.path.exists(p) else None


BUNDLES = ["I_N20", "II_N20", "I_N50", "II_N50"]
METHOD_ID = {"v9": "rank1_sum", "v9regmean": "rank1_regmean", "v9gatec": "gated_rank1_sum", "v9gatec_ta": "gated_rank1_scaled_sum",
             "lora2": "lora_sum", "lora2ta": "lora_task_arithmetic", "lora2ties": "lora_ties", "lora2rm": "lora_regmean"}


def cn(bundle):
    chain, n = bundle.split("_N")
    return {"chain": chain, "N": int(n)}
DOMS = ["wiki", "code", "math", "chat"]


def r(x, n=6):
    return None if x is None else round(float(x), n)


def ood_fields(o):
    o = o or {}
    kl, pp = o.get("kl") or {}, o.get("ppl_pct") or {}
    if not kl and any(k.startswith("kl_") for k in o):                 # flat keys (second-model reader)
        kl = {d: o.get(f"kl_{d}") for d in DOMS}
        pp = {d: o.get(f"ppl_pct_{d}") for d in DOMS}
    out = {f"kl_{d}": r(kl.get(d)) for d in DOMS}
    out.update({f"ppl_change_pct_{d}": r(pp.get(d), 4) for d in DOMS})
    out["format_kl"] = r(o.get("chat_format_kl"))
    out["content_kl"] = r(o.get("chat_content_kl"))
    return out


data = {"stacking": [], "anchor_points": [], "generation": [], "stratified": [], "noise_floor": None,
        "second_model": None, "missing": []}

# ---- (1) stacking scale-up: every merge method x chain x N (wiki ppl, general questions kept, rule retention, merge FLOPs)
g = load("gscale.json")
for arm, per in (g or {}).get("curve", {}).items():
    for bundle, v in per.items():
        chain, n = bundle.split("_N")
        mo = ((g.get("merge_overhead") or {}).get(arm) or {}).get(bundle) or {}
        mf = mo.get("merge_flops")
        sel = 2 * 3880263168 * mo["dev_select_tokens"] if mo.get("dev_select_tokens") else 0
        data["stacking"].append({"method_id": METHOD_ID[arm], "chain": chain, "N": int(n), "wiki_ppl_change_pct": r(v.get("ppl_pct"), 4),
                                 "general_kept": r(v.get("general_kept"), 4), "rule_retention": r(v.get("retention"), 4),
                                 "mmlu_change_points": r(v.get("mmlu"), 2), "merge_flops": mf, "selection_flops": sel, "valid": bool(v.get("base"))
                                 and v.get("errors") == 0})

# ---- (2) anchored RegMean points: rank-1 (7 anchor weights) and LoRA (7 weights; KL measured at 0, 1, 30, 300)
r1, lo, gr = load("rma_rank1ood.json"), load("rma_loraood.json"), load("rma_grid.json")
for b in BUNDLES:
    rb = ((r1 or {}).get("bundles") or {}).get(b) or {}
    if rb.get("rank1", {}).get("judged"):
        for l0, v in sorted(rb["rank1"]["values"].items(), key=lambda kv: float(kv[0])):
            row = {**cn(b), "method_id": "rank1_regmean", "anchor_weight": float(l0),
                   "wiki_test_ppl_change_pct": r(v.get("wiki_test_ppl_pct"), 4), "score": r(v.get("raw_test"), 4)}
            row.update(ood_fields(v))
            data["anchor_points"].append(row)
    else:
        data["missing"].append(f"rank-1 anchor curve {b}")
    lb = ((lo or {}).get("bundles") or {}).get(b) or {}
    kl_by_l0 = {float(k): v for k, v in ((lb.get("lora") or {}).get("values") or {}).items()} if (lb.get("lora") or {}).get("judged") else {}
    gb = ((gr or {}).get("bundles") or {}).get(b) or {}
    if gb.get("judged"):
        for p in (gb.get("points") or {}).get("lora2rm_awc") or []:
            l0 = float(p["lambda0"])
            row = {**cn(b), "method_id": "lora_regmean", "anchor_weight": l0, "general_kept": r(p.get("general_kept"), 4),
                   "wiki_test_ppl_change_pct": r(p.get("wiki_ppl_pct"), 4), "score": r(p.get("raw_test"), 4)}
            row.update(ood_fields(kl_by_l0.get(l0)) if l0 in kl_by_l0 else {k: None for k in ood_fields({})})
            data["anchor_points"].append(row)
        gk = {float(p["lambda0"]): p.get("general_kept") for p in (gb.get("points") or {}).get("v9regmean_awc") or []}
        for row in data["anchor_points"]:
            if row["chain"] == cn(b)["chain"] and row["N"] == cn(b)["N"] and row["method_id"] == "rank1_regmean":
                row["general_kept"] = r(gk.get(row["anchor_weight"]), 4)
    else:
        data["missing"].append(f"LoRA anchor curve {b}")

# ---- (3) generation diagnostics (greedy decoding, 200 chat prompts, up to 1,024 new tokens)
k = load("kld.json")
MODEL = {"B": "original", "L0": "lora_regmean", "R0": "rank1_regmean", "R100": "rank1_regmean_anchor100"}
for b in BUNDLES:
    q = (((k or {}).get("by_bundle") or {}).get(b) or {}).get("q2") or {}
    if not q:
        data["missing"].append(f"generation {b}")
    for m, name in MODEL.items():
        v = q.get(m)
        if not v:
            continue
        pv = v.get("paired_vs_base") or {}
        data["generation"].append({**cn(b), "model_id": name, "median_len": v.get("median_len"), "mean_len": v.get("mean_len"),
                                   "ended_share": v.get("ended_share"), "n_shorter": pv.get("n_shorter"),
                                   "n_longer": pv.get("n_longer"), "n_tie": pv.get("n_tie"), "n_prompts": 200})

# ---- (4) stratified anchor (LoRA-RegMean; uniform references and both stratum definitions)
s = load("rma_strat.json")
if s:
    data["noise_floor"] = {"format_kl_relative": s["noise_floor"]["format_kl_relative"], "score": s["noise_floor"]["score"]}
for b in BUNDLES:
    sb = ((s or {}).get("bundles") or {}).get(b) or {}
    un = sb.get("uniform") or {}
    if un.get("valid"):
        for l0, p in sorted((un.get("points") or {}).items(), key=lambda kv: float(kv[0])):
            row = {**cn(b), "anchor_id": "none" if float(l0) == 0 else "uniform", "weight": float(l0),
                   "score": r(p.get("score"), 4), "wiki_test_ppl_change_pct": r(p.get("wiki_test_ppl_pct"), 4)}
            row.update(ood_fields(p.get("ood")))
            row["format_kl"] = r(p.get("format_kl"))
            data["stratified"].append(row)
    for arm, aid in (("lora2rm_strat_tgt", "stratified_next_token"), ("lora2rm_strat_in", "stratified_input_token")):
        a = (sb.get("arms") or {}).get(arm) or {}
        if a.get("state") != "done" or not a.get("judged"):
            data["missing"].append(f"stratified {aid} {b}")
            continue
        for pn, p in (a.get("points") or {}).items():
            if not pn.startswith("f"):
                continue
            row = {**cn(b), "anchor_id": aid, "weight": float(p["lambda_fmt"]), "score": r(p.get("score"), 4),
                   "wiki_test_ppl_change_pct": r(p.get("wiki_test_ppl_pct"), 4)}
            row.update(ood_fields(p.get("ood")))
            row["format_rows"] = (a.get("strata") or {}).get("rows_F")
            row["anchor_rows"] = ((a.get("strata") or {}).get("rows_F") or 0) + ((a.get("strata") or {}).get("rows_C") or 0)
            data["stratified"].append(row)

# ---- (5) second model (Qwen2.5-3B-Instruct, one N=20 bundle); kept None until its runs exist
m = load("mm2b.json")
if m and m.get("points"):
    pts = {}
    for pn, v in m["points"].items():
        if pn not in ("plain", "u30", "f30", "f300"):
            continue
        row = {"point": pn, "score": r(v.get("score"), 4), "wiki_test_ppl_change_pct": r(v.get("wiki_ppl_pct"), 4)}
        row.update(ood_fields(v.get("ood")))
        pts[pn] = row
    gen = []
    for k, name in (("B", "original"), ("L0", "lora_regmean")):
        v = ((m.get("generation") or {}).get("by_model") or {}).get(k)
        if v:
            pv = v.get("paired_vs_base") or {}
            gen.append({"model_id": name, "median_len": v.get("median_len"), "ended_share": v.get("ended_share"),
                        "n_shorter": pv.get("n_shorter"), "n_longer": pv.get("n_longer"), "n_prompts": v.get("n")})
    data["second_model"] = {"points": pts, "generation": gen}
else:
    data["missing"].append("second model (Qwen2.5-3B-Instruct, N=20)")

lk = []
gf = load("gsfix.json")
for b in ("I_N7", "I_N20", "I_N50", "II_N6", "II_N20", "II_N50"):
    v = (((gf or {}).get("leak") or {}).get(b) or {}).get("v9gatec") or {}
    if not v.get("usable"):
        data["missing"].append(f"leak diagnosis {b}")
        continue
    lk.append({**cn(b), "gate_per_edit_chat_format": r(v["probe"]["chat_format"]["sum_g_over_n"], 4),
               "summed_write_chat_format": r(v["installed"]["chat_format"]["write"], 4),
               "summed_write_wiki": r(v["installed"]["wiki_all"]["write"], 4),
               "gate_per_edit_wiki": r(v["probe"]["wiki_all"]["sum_g_over_n"], 4)})
data["leak"] = lk

bundles = {}
for name, f in [(f"Chain {c}, N={n}", f"gstack_scale_{c}_N{n}.json") for c, n in (("I", 7), ("I", 20), ("I", 50), ("II", 6), ("II", 20), ("II", 50))] + [("Qwen bundle, N=20", "mm2/gstack_mm2b_I_N20.json")]:
    fp = os.path.join(PREREG, f)
    if os.path.exists(fp):
        bundles[name] = [x["key"] if isinstance(x, dict) else x for x in json.load(open(fp)).get("rules", [])]
data["bundles"] = bundles

tb = []
for b in BUNDLES:
    q = ((((load("kld.json") or {}).get("by_bundle") or {}).get(b) or {}).get("q2_tf") or {})
    for m, name in (("L0", "lora_regmean"), ("R0", "rank1_regmean"), ("R100", "rank1_regmean_anchor100")):
        v = q.get(m)
        if not v:
            continue
        c = v.get("by_class") or {}
        tb.append({**cn(b), "model_id": name, "boundary_share_of_drop": r(v.get("boundary_share"), 4),
                   "boundary_share_of_positions": r(sum((c.get(t) or {}).get("share_positions") or 0 for t in ("T1", "T2", "T3")), 4)})
data["turn_boundary"] = tb

diag = []
for b in BUNDLES:
    d = (((load("kld.json") or {}).get("by_bundle") or {}).get(b) or {})
    sw = (d.get("singles") or {}).get("wiki") or {}
    if not d.get("M1") or not d.get("ML") or not sw:
        data["missing"].append(f"diagnosis 3 {b}")
        continue
    row = {**cn(b), "merged_kl_wiki_rank1": r(d["M1"]["wiki"]), "merged_kl_wiki_lora": r(d["ML"]["wiki"]),
           "single_mean_rank1": r(sw.get("mean_r1")), "single_mean_lora": r(sw.get("mean_lo")),
           "single_median_rank1": r(sw.get("median_r1")), "single_median_lora": r(sw.get("median_lo")),
           "single_top3_share_rank1": r(d.get("singles_r1_top3_share_wiki"), 4),
           "merged_rule_items_top3_share": r(d.get("rule_items_top3_share"), 4)}
    for g, v in (d.get("bands_r1") or {}).items():
        row[f"layers_{g}_kl_wiki_rank1"] = r(v)
    diag.append(row)
data["diagnosis3"] = diag

sd = load("seed2.json")
if sd and sd.get("seeds"):
    rows = []
    for key, v in sd["seeds"].items():
        if not v.get("valid"):
            data["missing"].append(f"seed replication {key}")
            continue
        for pt, q in (v.get("points") or {}).items():
            if pt == "repro":
                continue
            kl, pp = q.get("kl") or {}, q.get("ppl_pct") or {}
            rows.append({"seed": v.get("session_seed"), "point": pt, "score": r(q.get("score"), 4), "format_kl": r(q.get("format_kl")),
                         "content_kl": r(q.get("content_kl")), "kl_wiki": r(kl.get("wiki")), "ppl_change_pct_chat": r(pp.get("chat"), 4)})
    data["seed_replication"] = rows
else:
    data["seed_replication"] = []
    data["missing"].append("seed replication")

json.dump(data, open(OUT, "w"), separators=(",", ":"))
print(f"wrote {OUT}: " + ", ".join(f"{k} {len(v) if isinstance(v, list) else ('set' if v else 'none')}" for k, v in data.items()))
print("missing:", data["missing"])
