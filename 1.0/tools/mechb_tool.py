#!/usr/bin/env python3
"""1.1 MECHB: measurement and aggregation of experiment B (plan section "12-04 00:0x 사전 등록(결과 0개): 같은 basis에서
편집자 대 참조선의 분포 변화 (실험 B)").

Measure (GPU): for every new reference session of the runs given by --ref-runs (mechb_ref.py, 1.1_MECHB_ref_<k>), the
mechanism-dissection stage 1 exactly as for the editors (mech_tool.process: reinstall the stored stack and re-grade with
write_tool.Session.grade_test (gate ±0.05 against the session's own record), S_gen, the instruction-vector cosine, and when
the gate passes and G >= 0.3 the operations C1-C4 and the registered classification; the residual auxiliary readings are
not run: --aux-modes ""). A session that installed no edit is listed as such (no S_gen, no class). Δppl% is the one
mechb_ref.py measured next to the session (ppl.json; mech_tool2.wiki_ppl).
  run.py --run-id 1.1_MECHB_meas_<k> --job 1.0/tools/mechb_tool.py --experiment 1.1_MECHB --kind check -- \\
         --ref-runs 1.1_MECHB_ref_1,... --group k/N

Aggregate (--aggregate, CPU): per pair (1.0_B session key) and arm, d = Δppl%(reference) - Δppl%(editor); the editor's Δppl%
is mech_tool2's (runs --editor-runs, default 1.1_MECHT2_1..4; same code, card type and windows).
  pairing     (12-04 02:5x) the unit is a distinct (task, episode, seed) of the 51 editor sessions (45 pairs); one reference
              session per pair and arm; the editor's Δppl% is the mean over the pair's editor sessions (all have test >= 0.5).
  primary     pairs where both test rewards >= 0.5; per arm tool_only and random_search a one-sided Wilcoxon signed-rank test
              of d > 0 (scipy.stats.wilcoxon, alternative "greater", zero_method "wilcox"); Holm over the two (m = 2); an
              arm passes ("편집자가 고른 설정이 분포를 덜 바꾼다") when its Holm-adjusted p < 0.05.
  secondary   every pair whatever the rewards; position_oracle the same way; per-pair test-reward differences; the stage-1
              classes and S_gen of the reference sessions next to the editors'. The older 1.0_A_sel_iwb reference values
              are another basis and are not used.
  v9 check    from --v9-run (mech_tool2 --list v9 --v9-ppl on cs103): Spearman ρ(S_gen, Δppl%) (two-sided and one-sided
              ρ < 0) and the per-edit difference to penguin's GENEVAL Δppl% (--geneval-dir).
  mechb_tool.py --aggregate --run-dir <out> --ref-runs ... --meas-runs ... [--v9-run ... --geneval-dir ...]
"""
import argparse
import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_tool as M                                                          # noqa: E402
import wsp_core as C                                                           # noqa: E402

TOOL = "mechb_tool"
EDITOR_RUNS = ("1.1_MECHT2_1", "1.1_MECHT2_2", "1.1_MECHT2_3", "1.1_MECHT2_4")
PRIMARY_ARMS = ("tool_only", "random_search")
log, rnd = M.log, M.rnd


def ref_rows(ref_runs):
    """the reference sessions of these runs, one per (task, episode, seed, arm): a session met again in a later run (the
    first tool_only / position_oracle jobs split the 51 editor sessions, so a shared pair could run twice) is left out"""
    rows, seen = [], set()
    for run in ref_runs:
        for d in sorted((C.V / "runs" / run / "sessions").glob("main__*")):
            r = C.read_json(d / "result.json")
            if not r:
                continue
            k = (r.get("task"), int(r["episode"]), int(r["seed"]), r.get("arm"))
            if k in seen:
                continue
            seen.add(k)
            rows.append({"key": f"{run}__{d.name}", "list": "mechb", "dir": f"1.0/runs/{run}/sessions/{d.name}",
                         "who": r.get("arm"), "arm": r.get("arm"), "task": r.get("task"), "source": r.get("task_source"),
                         "split": r.get("split"), "episode": int(r["episode"]), "seed": int(r["seed"]),
                         "recorded_test_reward": r.get("test_reward"), "session_commit": r.get("git_commit"),
                         "status": r.get("status"), "has_edit": (d / "edits.npz").exists() and bool(r.get("edits"))})
    return rows


def measure(args):
    rows = ref_rows([x for x in args.ref_runs.split(",") if x])
    if args.group:
        k, n = (int(x) for x in args.group.split("/"))
        rows = [x for i, x in enumerate(rows) if i % n == k - 1]
    if args.dry_run:
        print(json.dumps({"dry_run": True, "n": len(rows), "with_edit": sum(x["has_edit"] for x in rows),
                          "by_arm": dict(Counter(x["arm"] for x in rows)), "keys": [x["key"] for x in rows]}, indent=1))
        return 0
    out_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    import tasks as T
    import write_tool as W
    GradeOnly = M.grade_only_class(W)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out_dir / "progress.json")
    M.memory_guard()
    prog.update(stage="load", n=len(rows), k=0, errors=0, last_progress_at=C.now_kst())
    torch.set_grad_enabled(False)
    ctx = M.Ctx(prog, tcfg, args.smoke, True, (), ())
    ctx.wiki_clean_pass()
    errors, out = 0, []
    for i, s in enumerate(rows):
        prog.update(stage=s["key"], k=i, last_progress_at=C.now_kst())
        sdir = out_dir / "sessions" / s["key"]
        if not s["has_edit"]:
            C.write_json(sdir / "result.json", {"tool": TOOL, "session": s, "status": "no_edit",
                                                "note": "the session installed no edit: no S_gen, no class"})
            out.append({"key": s["key"], "status": "no_edit"})
            continue
        try:
            r = M.process(ctx, W, T, GradeOnly, s, sdir)
            out.append({"key": s["key"], "status": "ok", "gate": r["gate"]["passed"], "class": r["classification"]["class"],
                        "S_gen_sum": r["selectivity"]["S_gen_sum"], "seconds": r["seconds"]["total"],
                        "max_memory_allocated_gib": r["max_memory_allocated_gib"]})
        except Exception as e:                         # noqa: BLE001
            errors += 1
            C.write_json(sdir / "error.json", {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-6000:]})
            log(f"{s['key']} FAILED: {type(e).__name__}: {e}")
            out.append({"key": s["key"], "status": "error"})
            if ctx.changed_layers():
                ctx.ev.set_stack([])
        prog.update(k=i + 1, errors=errors, last_progress_at=C.now_kst())
    C.write_json(out_dir / "result.json", {"tool": TOOL, "n": len(rows), "errors": errors, "rows": out,
                                           "by_status": dict(Counter(x["status"] for x in out)),
                                           "progress_peak": {k: prog.state.get(k) for k in ("max_memory_allocated_gib",
                                                                                           "max_memory_reserved_gib")},
                                           "finished_at": C.now_kst()})
    prog.update(stage="done", k=len(rows), errors=errors, last_progress_at=C.now_kst())
    return 1 if errors else 0


MIN_PAIRS = 6                     # registration amended 12-04 00:5x: fewer usable pairs -> 판정 불가(짝 수 부족)


def holm(ps, m=2):
    """Holm step-down adjusted p values for a dict name -> p (None kept as None), m fixed at the registered 2"""
    items = sorted(((p, k) for k, p in ps.items() if p is not None))
    adj, run = {k: None for k in ps}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    return adj


def wilcoxon_greater(d):
    from scipy.stats import wilcoxon
    d = [x for x in d if x is not None]
    if len(d) < 1 or all(x == 0 for x in d):
        return {"n": len(d), "statistic": None, "p": None, "note": "no non-zero differences"}
    r = wilcoxon(d, alternative="greater", zero_method="wilcox")
    return {"n": len(d), "n_nonzero": sum(x != 0 for x in d), "statistic": float(r.statistic), "p": float(r.pvalue),
            "median_d": float(np.median(d)), "mean_d": float(np.mean(d)), "share_d_gt_0": sum(x > 0 for x in d) / len(d)}


def aggregate(args):
    from scipy.stats import spearmanr
    out_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # editor side, by pair (registration 12-04 02:5x): the editor sessions of a (task, episode, seed); Δppl% = their mean
    pairs = {}
    for b in M.list_b():
        er = C.read_json(C.ROOT / b["dir"] / "result.json")
        e2 = None
        for run in (args.editor_runs or ",".join(EDITOR_RUNS)).split(","):
            f = C.V / "runs" / run / "sessions" / b["key"] / "result.json"
            if f.exists():
                e2 = C.read_json(f)
                break
        s1 = None
        for run in ("1.1_MECHT_1", "1.1_MECHT_2", "1.1_MECHT_3", "1.1_MECHT_4"):
            f = C.V / "runs" / run / "sessions" / b["key"] / "result.json"
            if f.exists():
                s1 = C.read_json(f)
                break
        k = (er["task"], int(er["episode"]), int(er["seed"]))
        pairs.setdefault(k, []).append({"key": b["key"], "editor": b["who"], "test_reward": er["test_reward"],
                                        "dppl": (e2 or {}).get("ppl", {}).get("delta_pct"),
                                        "class": (s1 or {}).get("classification", {}).get("class"),
                                        "S_gen": (s1 or {}).get("selectivity", {}).get("S_gen_sum")})
    meas = {}
    for run in [x for x in (args.meas_runs or "").split(",") if x]:
        for f in (C.V / "runs" / run / "sessions").glob("*/result.json"):
            r = C.read_json(f)
            if r:
                meas[f.parent.name] = r
    refs, seen, dup = [], set(), 0
    for run in [x for x in args.ref_runs.split(",") if x]:
        for d in sorted((C.V / "runs" / run / "sessions").glob("main__*")):
            r, p = C.read_json(d / "result.json"), C.read_json(d / "ppl.json")
            if not r or not p:
                continue
            k = (r["task"], int(r["episode"]), int(r["seed"]))
            if (k, r["arm"]) in seen:                  # one reference session per pair and arm: the first in --ref-runs order
                dup += 1
                continue
            seen.add((k, r["arm"]))
            es = pairs.get(k) or []
            edp = [e["dppl"] for e in es]
            e_dppl = float(np.mean(edp)) if es and all(v is not None for v in edp) else None
            m1 = meas.get(f"{run}__{d.name}") or {}
            refs.append({"pair": "/".join(map(str, k)), "arm": r["arm"], "sid": d.name, "run": run, "status": r.get("status"),
                         "ref_test": r.get("test_reward"), "editor_test": float(np.mean([e["test_reward"] for e in es])) if es else None,
                         "editor_success": bool(es) and all(e["test_reward"] >= 0.5 for e in es),
                         "ref_dppl": p.get("delta_pct"), "editor_dppl": e_dppl,
                         "d": (p["delta_pct"] - e_dppl) if (e_dppl is not None and p.get("delta_pct") is not None) else None,
                         "editor_sessions": [{"key": e["key"], "editor": e["editor"], "dppl": e["dppl"], "test": e["test_reward"]}
                                             for e in es],
                         "n_edits": len(r.get("edits") or []),
                         "ref_class": (m1.get("classification") or {}).get("class") or m1.get("status"),
                         "ref_S_gen": (m1.get("selectivity") or {}).get("S_gen_sum"),
                         "ref_gate": (m1.get("gate") or {}).get("passed"),
                         "editor_classes": [e["class"] for e in es], "editor_S_gen": [e["S_gen"] for e in es]})
    arms = sorted(set(PRIMARY_ARMS) | {x["arm"] for x in refs})    # both primary arms always reported (partial or no runs)
    prim, sec = {}, {}
    for a in arms:
        xs = [x for x in refs if x["arm"] == a and x["status"] in ("ok", "smoke")]
        both = [x for x in xs if (x["ref_test"] or 0) >= 0.5 and x["editor_success"]]
        if a in PRIMARY_ARMS:
            prim[a] = dict(wilcoxon_greater([x["d"] for x in both]), pairs=[x["pair"] for x in both])
        sec[a] = {"n_runs_with_sessions": len({x["run"] for x in xs}), "all_pairs": wilcoxon_greater([x["d"] for x in xs]),
                  "both_success": wilcoxon_greater([x["d"] for x in both]) if a not in PRIMARY_ARMS else "see primary",
                  "n_pairs": len(xs), "n_ref_success": sum((x["ref_test"] or 0) >= 0.5 for x in xs),
                  "test_reward_diff_median": rnd(float(np.median([x["ref_test"] - x["editor_test"] for x in xs
                                                                  if x["ref_test"] is not None]))) if xs else None,
                  "median_ref_dppl": rnd(float(np.median([x["ref_dppl"] for x in xs if x["ref_dppl"] is not None]))) if xs else None,
                  "ref_class_counts": dict(Counter(x["ref_class"] for x in xs)),
                  "ref_S_gen_median": rnd(float(np.median([x["ref_S_gen"] for x in xs if x["ref_S_gen"] is not None])))
                  if any(x["ref_S_gen"] is not None for x in xs) else None}
    adj = holm({a: prim[a].get("p") for a in prim})
    for a in prim:
        prim[a]["p_holm"] = adj[a]
        if prim[a]["n"] < MIN_PAIRS:
            prim[a]["passed"], prim[a]["verdict"] = None, f"판정 불가(짝 수 부족): {prim[a]['n']} < {MIN_PAIRS}"
        else:
            prim[a]["passed"] = adj[a] is not None and adj[a] < 0.05
            prim[a]["verdict"] = "통과" if prim[a]["passed"] else "통과하지 못함"
    for a in sec:
        xs = [x for x in refs if x["arm"] == a and x["status"] in ("ok", "smoke")]
        sec[a]["ref_success_rate"] = rnd(sum((x["ref_test"] or 0) >= 0.5 for x in xs) / len(xs)) if xs else None
        sec[a]["usable_pairs_both_success"] = sum((x["ref_test"] or 0) >= 0.5 and x["editor_success"] for x in xs)
        by_ed = {}
        for x in xs:                                   # secondary: per editor (its own sessions of the pair, mean Δppl%)
            for ed in sorted({e["editor"] for e in x["editor_sessions"]}):
                v = [e["dppl"] for e in x["editor_sessions"] if e["editor"] == ed]
                if all(t is not None for t in v) and x["ref_dppl"] is not None:
                    by_ed.setdefault(ed, []).append({"d": x["ref_dppl"] - float(np.mean(v)),
                                                     "both": (x["ref_test"] or 0) >= 0.5})
        sec[a]["per_editor"] = {ed: {"all_pairs": wilcoxon_greater([y["d"] for y in v]),
                                     "both_success": wilcoxon_greater([y["d"] for y in v if y["both"]])}
                                for ed, v in sorted(by_ed.items())}
    summ = {"tool": TOOL, "n_reference_sessions": len(refs), "by_arm": dict(Counter(x["arm"] for x in refs)),
            "primary": prim, "primary_rule": "pairs with both test rewards >= 0.5; d = Δppl%(reference) - Δppl%(editor); "
                                             "one-sided Wilcoxon signed-rank d > 0 per arm, Holm m = 2, pass if adjusted p < 0.05; "
                                             f"an arm with fewer than {MIN_PAIRS} such pairs: 판정 불가(짝 수 부족) (amended 12-04 00:5x)",
            "secondary": sec, "n_pairs_registered": len(pairs), "duplicate_reference_sessions_left_out": dup,
            "pairing": "unit = distinct (task, episode, seed) of the 51 editor sessions (45); one reference session per pair and "
                       "arm (the first in --ref-runs order); editor Δppl% = mean over the pair's editor sessions (12-04 02:5x)",
            "editor_median_dppl": rnd(float(np.median([e["dppl"] for es in pairs.values() for e in es if e["dppl"] is not None]))),
            "editor_class_counts": dict(Counter(e["class"] for es in pairs.values() for e in es)), "rows": refs}
    if args.v9_run:
        v = []
        for f in sorted((C.V / "runs" / args.v9_run / "sessions").glob("*/result.json")) if not Path(args.v9_run).is_absolute() \
                else sorted((Path(args.v9_run) / "sessions").glob("*/result.json")):
            r = C.read_json(f)
            if not r or r.get("status") != "ok":
                continue
            g = C.read_json(Path(args.geneval_dir) / r["session"]["key"] / "general_eval.json") if args.geneval_dir else None
            ge = (g or {}).get("diff_vs_base", {}).get("ppl_pct")
            cs = (r.get("ppl") or {}).get("delta_pct")
            v.append({"key": r["session"]["key"], "S_gen": r["selectivity"]["S_gen_sum"], "dppl_cs103": cs, "dppl_geneval": ge,
                      "diff": (cs - ge) if (cs is not None and ge is not None) else None})
        ok = [x for x in v if x["dppl_cs103"] is not None]
        if len(ok) > 2:
            r2 = spearmanr([x["S_gen"] for x in ok], [x["dppl_cs103"] for x in ok])
            r1 = spearmanr([x["S_gen"] for x in ok], [x["dppl_cs103"] for x in ok], alternative="less")
        else:
            r2 = r1 = None
        diffs = [x["diff"] for x in v if x["diff"] is not None]
        summ["v9_check"] = {"n": len(v), "spearman_rho_cs103": rnd(r2.statistic) if r2 else None,
                            "p_two_sided": rnd(r2.pvalue, 8) if r2 else None, "p_one_sided_less": rnd(r1.pvalue, 8) if r1 else None,
                            "diff_cs103_minus_geneval": {"mean": rnd(float(np.mean(diffs))) if diffs else None,
                                                         "max_abs": rnd(float(np.max(np.abs(diffs)))) if diffs else None},
                            "note": "GENEVAL Δppl% was measured on penguin GB10 against its own base 19.011; cs103 against 19.024",
                            "rows": v}
    C.write_json(out_dir / "aggregate.json", summ)
    log(f"aggregate: primary {({a: (prim[a].get('n'), rnd(prim[a].get('p')), rnd(prim[a].get('p_holm')), prim[a]['verdict']) for a in prim})}; "
        f"success rates {({a: (sec[a]['ref_success_rate'], sec[a]['usable_pairs_both_success']) for a in sec})}"
        + (f"; v9 ρ {summ['v9_check']['spearman_rho_cs103']}" if args.v9_run else ""))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--ref-runs", required=True)
    ap.add_argument("--group", default=None)
    ap.add_argument("--meas-runs", default=None)
    ap.add_argument("--editor-runs", default=None)
    ap.add_argument("--v9-run", default=None)
    ap.add_argument("--geneval-dir", default=None)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args([a for a in sys.argv[1:] if a != "--"])
    args.smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    return aggregate(args) if args.aggregate else measure(args)


if __name__ == "__main__":
    sys.exit(main())
