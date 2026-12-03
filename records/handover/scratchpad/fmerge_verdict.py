# 1.1 fact merging (4-12 layers vs 34 layers): the registered verdict, computed from the six runs' result.json.
# Run on cs103:  cd /data/daehan/Flexible_WSP/1.0/runs && python3 - < fmerge_verdict.py
# (or scripts/cs103.sh run "cd /data/daehan/Flexible_WSP/1.0/runs && python3 - <<'EOF' ... EOF")
# Reads only JSON. Registered (records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, "5. 다음 수: 4~12층 사실 편집으로
# 합치기", 12-03 12:2x; details fixed in 1.1/prereg/factmerge.json before any merge result):
#   retention = RegMean-merged test reward / the session's recorded solo test reward (regmean_check test_row retention_test)
#   d = retention(l412) - retention(l34) on the same case (episode_id), cases with retention defined in both materials
#   PASS if mean d over all paired cases of the 3 bundles >= +0.15 AND >= 2 of 3 bundles have a one-sided sign test
#   (d > 0, zero differences dropped) with p < 0.05.
import hashlib
import json
import math
import os

BUNDLES = ("b1", "b2", "b3")
MATS = ("l412", "l34")
DELTA, P, NEED = 0.15, 0.05, 2
PREREG_DIR = "../../1.1/prereg"


def load(rid):
    for f in ("result.json", "mscale.json"):
        p = os.path.join(rid, f)
        if os.path.exists(p):
            return json.load(open(p)), f
    return None, None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def r4(x):
    return None if x is None else round(x, 4)


def sign_test(ds):
    w = sum(1 for d in ds if d > 1e-12)
    l = sum(1 for d in ds if d < -1e-12)
    n = w + l
    p = sum(math.comb(n, j) for j in range(w, n + 1)) / 2 ** n if n else None
    return {"n": len(ds), "wins": w, "losses": l, "ties": len(ds) - n, "p_one_sided": None if p is None else round(p, 6)}


sel = None
sp = os.path.join(PREREG_DIR, "factmerge.json")
if os.path.exists(sp):
    sel = json.load(open(sp))
out, complete, all_d = {}, True, []
for b in BUNDLES:
    rows, info = {}, {}
    for m in MATS:
        rid = f"1.1_FMERGE_{b}_{m}"
        j, src = load(rid)
        if j is None:
            info[m] = {"run": rid, "state": "no result.json / mscale.json"}
            complete = False
            continue
        final = src == "result.json" and not j.get("partial")
        complete &= final
        bs = j.get("bundles") or []
        tr = (bs[0].get("test_rows") or {}) if bs else {}
        rm = [x for x in tr.get("regmean", []) if "error" not in x]
        rows[m] = {x["episode_id"]: x for x in rm}
        pool = os.path.join(PREREG_DIR, f"factmerge_{b}_{m}.json")
        pool_sha = hashlib.sha256(open(pool, "rb").read()).hexdigest() if os.path.exists(pool) else None
        ts = (bs[0].get("test_summary") or {}) if bs else {}
        info[m] = {"run": rid, "source": src, "final": final, "errors": j.get("errors"),
                   "n_warnings": len(j.get("warnings") or []), "warnings_head": [w[:160] for w in (j.get("warnings") or [])[:4]],
                   "pool_sha256_matches": (pool_sha == (j.get("args") or {}).get("pool_sha256")) if pool_sha else "pool file not found",
                   "n_regmean_rows": len(rm), "n_regmean_errors": sum(1 for x in tr.get("regmean", []) if "error" in x),
                   "tool_retention_mean": {r: (ts.get(r) or {}).get("retention_test_mean") for r in ("regmean", "ties", "ta", "prompt")},
                   "general_kept_mean": {r: (ts.get(r) or {}).get("general_kept_mean") for r in ("solo", "regmean", "ties", "ta", "prompt")},
                   "max_memory_gib": j.get("max_memory_allocated_gib"), "gpu_hours": j.get("gpu_hours")}
    rec = {"runs": info}
    if sel is not None:
        want = {x["episode_id"] for x in sel["bundles"].get(b, [])}
        rec["case_set_matches_selection"] = {m: (set(rows[m]) == want) if m in rows else None for m in MATS}
    if all(m in rows for m in MATS):
        common = sorted(set(rows["l412"]) & set(rows["l34"]))
        pairs = [(e, rows["l412"][e]["retention_test"], rows["l34"][e]["retention_test"]) for e in common]
        ds = [a - c for _, a, c in pairs if a is not None and c is not None]
        all_d += ds
        st = sign_test(ds)
        gk = {m: mean([rows[m][e].get("general_kept") for e in common]) for m in MATS}
        td = [rows["l412"][e]["test_reward"] - rows["l34"][e]["test_reward"] for e in common
              if rows["l412"][e].get("test_reward") is not None and rows["l34"][e].get("test_reward") is not None]
        rec.update(n_cases_both=len(common), n_paired=len(ds),
                   unpaired_reason={e: {"l412_solo_test": rows["l412"][e]["solo"]["test_reward"],
                                        "l34_solo_test": rows["l34"][e]["solo"]["test_reward"]}
                                    for e, a, c in pairs if a is None or c is None},
                   retention_l412_mean=r4(mean([a for _, a, c in pairs if a is not None and c is not None])),
                   retention_l34_mean=r4(mean([c for _, a, c in pairs if a is not None and c is not None])),
                   d_mean=r4(mean(ds)), sign_test=st,
                   sign_test_pass=st["p_one_sided"] is not None and st["p_one_sided"] < P,
                   general_kept_regmean=dict({m: r4(v) for m, v in gk.items()},
                                             l412_minus_l34=r4(None if None in gk.values() else gk["l412"] - gk["l34"])),
                   test_reward_d_mean=r4(mean(td)),
                   per_case={e: {"l412": r4(a), "l34": r4(c)} for e, a, c in pairs})
    out[b] = rec

nb = sum(1 for b in BUNDLES if out[b].get("sign_test_pass"))
dm = mean(all_d)
verdict = ("not decided: runs missing or partial" if not complete else
           "PASS: 4-12-layer fact edits merge better" if dm is not None and dm >= DELTA and nb >= NEED else
           "FAIL: not shown")
summary = {"complete": complete, "d_mean_all_paired": r4(dm), "n_paired_all": len(all_d), "need_d": DELTA,
           "bundles_sign_p_below_0.05": nb, "need_bundles": NEED, "verdict": verdict,
           "selection_file": sp if sel is not None else "not found (run from 1.0/runs on cs103)"}
print(json.dumps({"summary": summary, "by_bundle": out}, ensure_ascii=False, indent=1))
print("\nbundle | paired | ret l412 | ret l34 | d mean | sign W/L/T p | general kept l412 / l34")
for b in BUNDLES:
    r = out[b]
    if "sign_test" in r:
        s = r["sign_test"]
        g = r["general_kept_regmean"]
        print(f"{b}     | {r['n_paired']:6d} | {r['retention_l412_mean']} | {r['retention_l34_mean']} | {r['d_mean']} | "
              f"{s['wins']}/{s['losses']}/{s['ties']} {s['p_one_sided']} | {g['l412']} / {g['l34']}")
    else:
        print(f"{b}     | runs: {json.dumps({m: v.get('state', v.get('source')) for m, v in r['runs'].items()})}")
print(f"VERDICT: {verdict} (d mean {r4(dm)} over {len(all_d)} paired cases, need >= {DELTA}; bundles with p < {P}: {nb}/3, need {NEED})")
