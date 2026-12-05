# 1.1 seed replicate S (RegMean anchor plan, "시드 재현 S", registered 12-05 19:30 KST and the 19:36 addendum).
# Appended to rmanchor_read.py (its helpers load / ood_values / mean / rel / common_why / session_sha are used as they are):
#   (sed 's/^if __name__ == "__main__":/if False:/' rmanchor_read.py; cat seed2_read.py) | ssh cs103 'cd <runs> && python3 -I -'
# Reads the six runs 1.1_SEED2_I_N7_{s1,s2}_{strat,unif,score}; prints one JSON. CPU only, writes nothing.
# Sources of each value (registration): plain format KL = unif run l0 0; plain score = score run arm lora2rm;
# uniform-30 format KL = unif run l0 30; uniform-30 score = score run arm lora2rm_awc_grid at 30; stratified points = strat run.
S2_NOISE_KL, S2_NOISE_SCORE = 0.12, 0.02
S2_B = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("I_N7", "II_N6") else "I_N7"   # bundle (II_N6: 12-05 21:5x addendum)
S2_N = {"I_N7": 7, "II_N6": 6}[S2_B]
S2_SEEDS = {"I_N7": {"s1": (100,), "s2": (200,)}, "II_N6": {"s1": (100, 101), "s2": (200, 201)}}[S2_B]
S2_FPTS = ("f1", "f3", "f10", "f30", "f100", "f300")


def s2_ood(g):
    return ood_values(((g or {}).get("ood") or {}).get("headline") or {}) if (g or {}).get("ood") else None


def s2_raw(st):
    xs = [(v or {}).get("test_reward") for v in (st or {}).values()]
    xs = [x for x in xs if x is not None]
    return (mean(xs) if xs else None), len(xs)


def s2_point(score, n, ov, extra=None):
    ov = ov or {}
    out = {"score": score, "n_rules_graded": n, "format_kl": ov.get("chat_format_kl"), "content_kl": ov.get("chat_content_kl"),
           "kl": ov.get("kl"), "ppl_pct": ov.get("ppl_pct"), "format_n": ov.get("chat_format_n")}
    out.update(extra or {})
    return out


def s2_seed(s):
    runs = {k: f"1.1_SEED2_{S2_B}_{s}_{k}" for k in ("strat", "unif", "score")}
    ds = {k: load(r) for k, r in runs.items()}
    why, info = [], {}
    for k, d in ds.items():
        if d is None:
            why.append(f"{runs[k]}: no result.json yet")
        elif d.get("unreadable"):
            why.append(f"{runs[k]}: result.json unreadable")
        else:
            why += [f"{runs[k]}: {w}" for w in common_why(d)]
            if d.get("partial"):
                why.append(f"{runs[k]}: partial")
            info[k] = {"gpu_hours": d.get("gpu_hours"), "max_memory_allocated_gib": d.get("max_memory_allocated_gib"),
                       "flops_total": (d.get("flops") or {}).get("total") if isinstance(d.get("flops"), dict) else d.get("flops"),
                       "device": d.get("device"), "created_at": d.get("created_at"),
                       "bundle": (d.get("bundle") or {}).get("name") if isinstance(d.get("bundle"), dict) else d.get("bundle")}
    ds = {k: (d if isinstance(d, dict) and not d.get("unreadable") else {}) for k, d in ds.items()}
    arms = {"strat": ["lora2rm_strat_tgt"], "unif": ["lora2rm_awc_ood"], "score": ["lora2rm", "lora2rm_awc_grid"]}
    shas = {f"{k}/{a}": session_sha(ds[k], a) for k in arms for a in arms[k]}
    first = next((v for v in shas.values() if v), {})
    same = bool(first) and all(v == first for v in shas.values())
    if not same:
        why.append("the expert sessions (edits.npz sha256 per rule) differ between the runs of this seed, or are missing")
    want_seed = S2_SEEDS[s]
    keys_ok = bool(first) and all(any(str(k).endswith(f":{w}") for w in want_seed) for k in first)
    if not keys_ok:
        why.append(f"rule keys are not all seed {want_seed}: {sorted(first)}")
    ba = lambda k, a: (ds[k].get("by_arm") or {}).get(a) or {}
    st_a, un_a, pl_a, gr_a = ba("strat", "lora2rm_strat_tgt"), ba("unif", "lora2rm_awc_ood"), ba("score", "lora2rm"), ba("score", "lora2rm_awc_grid")
    # anchor and validation text identity between the anchor-using runs of this seed
    ids = {"anchor": [(x.get("anchor") or {}).get("ids_sha256") for x in (st_a, un_a, gr_a)],
           "validation": [(x.get("validation_windows") or {}).get("ids_sha256") for x in (st_a, un_a, gr_a)]}
    for nm, v in ids.items():
        if not v[0] or len(set(v)) != 1:
            why.append(f"{nm} ids_sha256 not one value across strat / unif / score runs: {v}")
    pts = {}
    sc0, n0 = s2_raw(pl_a.get("stacked"))
    pts["plain"] = s2_point(sc0, n0, s2_ood((un_a.get("ood") or {}).get("0")),
                            {"score_source": "score run, arm lora2rm", "kl_source": "unif run, l0 0",
                             "wiki_test_ppl_pct": (pl_a.get("general") or {}).get("ppl_pct")})
    g30 = (gr_a.get("grid") or {}).get("30") or (gr_a.get("grid") or {}).get("30.0") or {}
    sc30, n30 = s2_raw(g30.get("stacked"))
    pts["uniform30"] = s2_point(sc30, n30, s2_ood((un_a.get("ood") or {}).get("30")),
                                {"score_source": "score run, arm lora2rm_awc_grid at 30", "kl_source": "unif run, l0 30",
                                 "wiki_test_ppl_pct": (g30.get("general") or {}).get("ppl_pct")})
    grid = st_a.get("grid") or {}
    for pn in ("repro",) + S2_FPTS:
        g = grid.get(pn)
        if g is None:
            continue
        sc, n = s2_raw(g.get("stacked"))
        pts[pn] = s2_point(sc, n, s2_ood(g), {"lambda_cont": g.get("lambda_cont"), "lambda_fmt": g.get("lambda_fmt"),
                                               "wiki_test_ppl_pct": (g.get("general") or {}).get("ppl_pct"),
                                               "install_ok": (g.get("install") or {}).get("ok"), "restore_ok": (g.get("restore") or {}).get("ok")})
        if not (g.get("install") or {}).get("ok") or not (g.get("restore") or {}).get("ok"):
            why.append(f"strat {pn}: install / restore check")
    for pn in ("plain", "uniform30", "f30", "f300"):
        p = pts.get(pn) or {}
        if p.get("score") is None or p.get("format_kl") is None:
            why.append(f"{pn}: score or format KL missing")
        elif p.get("n_rules_graded") != S2_N:
            why.append(f"{pn}: {p.get('n_rules_graded')} rules graded ({S2_N})")
    # two routes to the uniform-30 point of the same seed (awc route vs the stratified route's repro point): route noise here
    rp, u30 = pts.get("repro") or {}, pts.get("uniform30") or {}
    route = {"format_kl": (rp.get("format_kl"), u30.get("format_kl")), "format_kl_rel_diff": rel(rp.get("format_kl"), u30.get("format_kl")),
             "wiki_kl": ((rp.get("kl") or {}).get("wiki"), (u30.get("kl") or {}).get("wiki")),
             "wiki_kl_rel_diff": rel((rp.get("kl") or {}).get("wiki"), (u30.get("kl") or {}).get("wiki")),
             "note": "repro point of the strat run vs l0 30 of the unif run; the repro point has no score"}
    out = {"seed_set": s, "session_seed": want_seed, "runs": runs, "valid": not why, "why_not_valid": why, "run_info": info,
           "sessions_same_across_runs": same, "rule_keys": sorted(first), "points": pts, "uniform30_two_routes": route}
    pl = pts.get("plain") or {}
    if not why:
        s1pts = [k for k in ("f30", "f300") if pts[k]["format_kl"] <= 0.5 * pl["format_kl"] and pts[k]["score"] >= pl["score"] - 0.05]
        out["S1"] = {"holds": bool(s1pts), "points": s1pts,
                     "margins": {k: {"format_kl_over_plain": pts[k]["format_kl"] / pl["format_kl"], "score_minus_plain": pts[k]["score"] - pl["score"]}
                                 for k in ("f30", "f300")}}
        f30 = pts["f30"]
        kl_ok = f30["format_kl"] <= (1.0 - S2_NOISE_KL) * u30["format_kl"]
        sc_ok = f30["score"] > u30["score"] + S2_NOISE_SCORE
        out["S2"] = {"holds": bool(kl_ok or sc_ok), "by_format_kl": bool(kl_ok), "by_score": bool(sc_ok),
                     "format_kl_over_uniform30": f30["format_kl"] / u30["format_kl"], "score_minus_uniform30": f30["score"] - u30["score"]}
    return out


def s2_main():
    seeds = {s: s2_seed(s) for s in ("s1", "s2")}
    out = {"reading": f"seed replicate S ({S2_B}, expert session seeds {S2_SEEDS})", "noise_floor": {"format_kl_rel": S2_NOISE_KL, "score": S2_NOISE_SCORE},
           "seeds": seeds}
    a, b = seeds["s1"], seeds["s2"]
    # the two seeds must share the measurement texts (anchor, validation) and differ in every expert session
    sa, sb = a.get("rule_keys") or [], b.get("rule_keys") or []
    out["same_rules_other_seed"] = bool(sa) and [k.rsplit(":", 1)[0] for k in sa] == [k.rsplit(":", 1)[0] for k in sb] and sa != sb
    s3 = {}
    for pn in ("plain", "uniform30", "repro") + S2_FPTS:
        pa, pb = (a.get("points") or {}).get(pn), (b.get("points") or {}).get(pn)
        if not pa or not pb:
            continue
        row = {"format_kl": (pa.get("format_kl"), pb.get("format_kl")), "format_kl_rel_diff_s2_vs_s1": rel(pb.get("format_kl"), pa.get("format_kl")),
               "score": (pa.get("score"), pb.get("score")),
               "score_diff_s2_minus_s1": (pb["score"] - pa["score"]) if pa.get("score") is not None and pb.get("score") is not None else None,
               "wiki_kl": ((pa.get("kl") or {}).get("wiki"), (pb.get("kl") or {}).get("wiki")),
               "wiki_kl_rel_diff_s2_vs_s1": rel((pb.get("kl") or {}).get("wiki"), (pa.get("kl") or {}).get("wiki")),
               "chat_ppl_pct": ((pa.get("ppl_pct") or {}).get("chat"), (pb.get("ppl_pct") or {}).get("chat"))}
        if pn not in ("plain",):
            fa, fb = (a["points"].get("plain") or {}).get("format_kl"), (b["points"].get("plain") or {}).get("format_kl")
            if fa and fb and pa.get("format_kl") is not None and pb.get("format_kl") is not None:
                row["format_kl_over_plain"] = (pa["format_kl"] / fa, pb["format_kl"] / fb)
        s3[pn] = row
    out["S3"] = s3
    out["S1"] = (b.get("S1") or {"holds": None, "why": "s2 not valid yet"})
    out["S2"] = (b.get("S2") or {"holds": None, "why": "s2 not valid yet"})
    out["S1_first_seed_same_rule"] = a.get("S1")
    out["S2_first_seed_same_rule"] = a.get("S2")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


sys.exit(s2_main())
