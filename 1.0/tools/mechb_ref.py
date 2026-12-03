#!/usr/bin/env python3
"""1.1 MECHB: new 1.0 reference sessions on the 51 1.0_B pairs (experiment B, plan section "12-04 00:0x 사전 등록(결과 0개):
같은 basis에서 편집자 대 참조선의 분포 변화 (실험 B)").

What runs. The 51 1.0_B editor sessions with test reward >= 0.5 (mech_tool.list_b: the same 51 as the mechanism dissection)
use 45 distinct (task, episode, seed) pairs (registration 12-04 02:5x: the unit is the pair; one reference session per pair
and arm; --group k/N splits the 45). Each pair gets new reference sessions of the 1.0
harness, run by run_1_0_A.run_session itself (the function every 1.0_A session ran, e.g. 1.0_A_main_cf6_D under
1.0_A_sel_iwb/sessions): arms
  tool_only        default sentence, position "답의 1번째 토큰", strength by dev, no stacking (configs/1_0_A.yaml tool_only)
  random_search    random positions until the stack is full or the budget ends (configs/1_0_A.yaml random_search)
  position_oracle  secondary: the §8.2 KL procedure, max_rounds of configs/1_0_A.yaml position_oracle
with configs/1_0_A.yaml and configs/tool.yaml as they are (budget: tool.yaml budget, 24 tool calls, 6,000,000 target tokens,
the same for the editors and the random search; the full budget also in a smoke), write_tool.Models (float32 build model
+ bfloat16 evaluation target) loaded once per job, models.cache cleared when the episode changes (run_1_0_A.worker).
Each session: <run dir>/sessions/main__<task>__tes<ep>__s<seed>__<arm>/{result.json, transcript.jsonl, edits.npz}
(run_session's record) plus ppl.json: the WikiText-103 test perplexity of the evaluation target with the session's stored
stack installed (mech_tool2.wiki_ppl: general_eval.py's 49 x 1024 windows), against the original model's value measured
once per job (checked against cs103's GENEVAL base 19.02406484812612); Δppl% = 100 (edited / original - 1); a session
that installed nothing has Δppl% 0 (the model is unchanged) and says so.
Code identity: run_1_0_A.py, write_tool.py, wsp_core.py, tasks.py, configs/1_0_A.yaml and configs/tool.yaml are
byte-identical to 21e93f2 (the commit of 1.0_A_main_cf6_D; git diff 21e93f2 HEAD over these files is empty, checked 12-04).
Memory: one worker of the 1.0_A runs peaked at 29.97 GiB allocated / 30.1 GiB reserved (1.0_A_main_cf*, workers/*.progress;
the 1.0_B editor sessions, which may add training examples, 31.4 GiB on CounterFact and 32.9 GiB on IFEval short). This
process is capped by WSP_GPU_FRAC (--gpu-frac, default 0.34 = 32.3 GiB of the 95 GiB card; write_tool's opt guard then uses
the same fraction, wsp_core.apply_opt_memory_guard), so it holds at most about 33 GiB on its card with the CUDA context:
under launcher m (30 GiB estimate, summed estimates <= 86 GiB per card) two such jobs and a 16 GiB job stay <= 86 GiB.
A session that needed more fails with an out-of-memory record (run_session requeues it once) instead of filling the card.

Run (cs103, through run.py):
  run.py --run-id 1.1_MECHB_ref_<k> --job 1.0/tools/mechb_ref.py --experiment 1.1_MECHB --kind check -- --group k/N
  run.py ... --smoke -- --pairs <B session key>,<B session key> --arms tool_only,random_search
  mechb_ref.py --dry-run [--group k/N | --pairs ...] : the specs, the tasks rebuilt (test items = the editor session's)
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_tool as M                                                          # noqa: E402
import mech_tool2 as M2                                                        # noqa: E402
import pairlist as PL                                                          # noqa: E402
import run_1_0_A as A                                                          # noqa: E402
import wsp_core as C                                                           # noqa: E402

TOOL = "mechb_ref"
ARMS = ("tool_only", "random_search", "position_oracle")
log = M.log


def pair_key(r):
    return (r["task"], int(r["episode"]), int(r["seed"]))


def distinct_pairs(rows):
    """the 51 editor sessions -> their distinct (task, episode, seed) pairs (45; registration 12-04 02:5x), in the order of
    the first editor session of each pair; each pair keeps the list of its editor sessions"""
    out = {}
    for x in rows:
        r = C.read_json(C.ROOT / x["dir"] / "result.json")
        k = pair_key(r)
        if k not in out:
            out[k] = dict(x, pair=list(k), editor_keys=[], editors=[])
        out[k]["editor_keys"].append(x["key"])
        out[k]["editors"].append(x["who"])
    return list(out.values())


def pair_specs(rows, arms, acfg):
    specs = []
    for s in rows:
        r = C.read_json(C.ROOT / s["dir"] / "result.json")
        ref = {"source": r["source"], "family": r["task"], "split": r["split"], "episode_seed": int(r["episode"])}
        for arm in arms:
            specs.append({"sid": A.session_id("main", arm, r["task"], ref["split"], ref["episode_seed"], int(r["seed"])),
                          "stage": "main", "arm": arm, "task": r["task"], "task_ref": ref,
                          "episode_seed": ref["episode_seed"], "episode_id": r["episode_id"], "seed": int(r["seed"]),
                          "pair_k": r.get("pair_k"), "max_rounds": acfg["position_oracle"]["max_rounds"], "grade_test": True,
                          "editor_key": s["key"], "editor": s["who"], "editor_test_reward": r["test_reward"],
                          "pair": s["pair"], "editor_keys": s["editor_keys"], "editors": s["editors"]})
    return specs


def select(args):
    rows = distinct_pairs(M.list_b())                        # the 51 editor sessions (refused if the counts differ) -> 45 pairs
    if args.pairs:
        keys = [k.strip() for k in args.pairs.split(",") if k.strip()]
        by = {k: x for x in rows for k in x["editor_keys"]}
        missing = [k for k in keys if k not in by]
        if missing:
            raise SystemExit(f"refused: unknown 1.0_B keys {missing}")
        out = []
        for k in keys:
            if by[k] not in out:
                out.append(by[k])
        return out
    if args.group:
        k, n = (int(x) for x in args.group.split("/"))
        rows = [x for i, x in enumerate(rows) if i % n == k - 1]
    return rows


def measure_ppl(models, spec, ppl_ids, bos, ppl_o, prog):
    sdir = A.sess(spec["sid"])
    r = C.read_json(sdir / "result.json")
    out = {"session_id": spec["sid"], "arm": spec["arm"], "pair": spec["pair"], "editor_keys": spec["editor_keys"],
           "editors": spec["editors"], "original": ppl_o,
           "rule": "mech_tool2.wiki_ppl: general_eval.py windowing, 49 x 1024 WikiText-103 test tokens, BOS + window",
           "test_reward": r.get("test_reward") if r else None, "status": r.get("status") if r else None}
    if not r:
        out["note"] = "no result.json"
    elif not (sdir / "edits.npz").exists():
        out.update(edited=ppl_o, delta_pct=0.0, note="no edit installed: the model is the original one")
    else:
        with np.load(sdir / "edits.npz") as z:
            pairs, info = M.rank1_stack(z)
        models.ev.set_stack(pairs)
        try:
            pe = M2.wiki_ppl(models.ev.nt, ppl_ids, bos, lambda n: prog.tokens(n, 0))
        finally:
            models.ev.set_stack([])
        out.update(edited=pe["ppl"], delta_pct=100.0 * (pe["ppl"] / ppl_o - 1.0), edited_detail=pe,
                   install={"n_stack": info["n_stack"], "scales": info["scales"]})
    C.write_json(sdir / "ppl.json", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; the 1.0 configs are read from 1.0/configs
    ap.add_argument("--group", default=None, help="k/N of the 51 pairs (sorted by key, round robin)")
    ap.add_argument("--pairs", default=None, help="comma-separated 1.0_B session keys")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--gpu-frac", type=float, default=0.34)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args([a for a in sys.argv[1:] if a != "--"])
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    arms = [a for a in args.arms.split(",") if a]
    if set(arms) - set(ARMS):
        ap.error(f"--arms from {ARMS}")
    acfg = C.load_yaml(C.V / "configs" / "1_0_A.yaml")
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    rows = select(args)
    specs = pair_specs(rows, arms, acfg)
    blocked = PL.blocked_sources({x["task_ref"]["source"] for x in specs}, acfg["source_hosts"])
    if args.dry_run:
        import tasks as T
        chk = []
        for x in specs:
            if x["arm"] != arms[0]:
                continue
            task = T.make_task(x["task_ref"], tcfg["items"])
            er = C.read_json(C.ROOT / f"1.0/runs/{x['editor_key']}/result.json")
            nrec = sum(v["count"] for v in er["test_detail"]["by_group"].values())
            chk.append({"editor_key": x["editor_key"], "n_test": len(task.test_ids), "n_test_editor": nrec,
                        "same": len(task.test_ids) == nrec, "episode_id": task.task_id == x["episode_id"]})
        print(json.dumps({"dry_run": True, "pairs": len(rows), "sessions": len(specs), "by_arm": dict(Counter(x["arm"] for x in specs)),
                          "by_source": dict(Counter(x["task_ref"]["source"] for x in specs if x["arm"] == arms[0])),
                          "host": PL.this_host(), "blocked_sources_on_this_host": blocked, "budget": tcfg["budget"],
                          "position_oracle": acfg["position_oracle"], "tool_only": acfg["tool_only"],
                          "random_search": acfg["random_search"], "gpu_frac": args.gpu_frac,
                          "checks_bad": [c for c in chk if not (c["same"] and c["episode_id"])], "n_checked": len(chk),
                          "sids": [x["sid"] for x in specs]}, ensure_ascii=False, indent=1))
        return 1 if blocked or any(not (c["same"] and c["episode_id"]) for c in chk) else 0
    if blocked:
        sys.exit(f"refused: host {PL.this_host()} may not run {blocked} (configs/1_0_A.yaml source_hosts)")
    run_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    A.SESSIONS = run_dir / "sessions"
    A.GIT_COMMIT = (C.read_json(run_dir / "manifest.json", {}) or {}).get("git_commit")
    A.SESSIONS.mkdir(parents=True, exist_ok=True)
    os.environ["WSP_GPU_FRAC"] = str(args.gpu_frac)        # apply_gpu_cap now; write_tool's opt guard reads the same value
    import write_tool as W
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else run_dir / "progress.json")
    C.apply_gpu_cap(log)
    prog.update(stage="load", n=len(specs), k=0, errors=0, last_progress_at=C.now_kst())
    params = C.read_json(C.V / "ops" / "model_params.json", {}) or {}
    budget = dict(tcfg["budget"])                            # the full budget, also in a smoke
    models = W.Models(progress=prog)
    ppl_ids, ppl_prov = M.wiki_tokens(models.ev.nt.tokenizer, M2.PPL_WINDOWS * M2.PPL_LEN)
    bos = models.ev.nt.tokenizer.bos_token_id
    t0 = time.time()
    ppl0 = M2.wiki_ppl(models.ev.nt, ppl_ids, bos, lambda n: prog.tokens(n, 0))
    ppl0.update(matches_geneval_cs103=ppl0["ppl"] == M2.GENEVAL_CS103_BASE_PPL, data=ppl_prov,
                seconds=round(time.time() - t0, 1))
    C.write_json(run_dir / "ppl_original.json", ppl0)
    log(f"{len(rows)} pairs, {len(specs)} sessions ({dict(Counter(x['arm'] for x in specs))}); original ppl {ppl0['ppl']!r} "
        f"(GENEVAL cs103 base equal {ppl0['matches_geneval_cs103']})")
    rows_out, errors = [], 0
    for i, spec in enumerate(specs):
        prog.update(stage=spec["sid"], k=i, last_progress_at=C.now_kst())
        st = A.run_session(spec, models, W, tcfg, acfg, budget, run_dir, smoke, params)
        if st == "requeue":                                  # §4.5: an infrastructure failure before any install, once more
            st = A.run_session(spec, models, W, tcfg, acfg, budget, run_dir, smoke, params)
        try:
            pr = measure_ppl(models, spec, ppl_ids, bos, ppl0["ppl"], prog)
        except Exception as e:                               # noqa: BLE001
            errors += 1
            pr = {"error": f"{type(e).__name__}: {e}"}
            log(f"{spec['sid']}: ppl FAILED {pr['error']}")
        r = C.read_json(A.sess(spec["sid"]) / "result.json") or {}
        rows_out.append({"sid": spec["sid"], "arm": spec["arm"], "pair": spec["pair"], "editor_keys": spec["editor_keys"],
                         "status": r.get("status"), "test_reward": r.get("test_reward"),
                         "editor_test_reward": spec["editor_test_reward"], "n_edits": len(r.get("edits") or []),
                         "delta_pct": pr.get("delta_pct"), "wall_clock_s": (r.get("cost") or {}).get("wall_clock_s"),
                         "tool_calls": (r.get("budget_used") or {}).get("tool_calls")})
        log(f"{spec['sid']}: status {r.get('status')}, test {r.get('test_reward')}, Δppl% {pr.get('delta_pct')}, "
            f"{(r.get('cost') or {}).get('wall_clock_s')} s, peak {prog.state.get('max_memory_allocated_gib')} GiB")
        errors += r.get("status") not in ("ok", "smoke")
        prog.update(k=i + 1, errors=errors, last_progress_at=C.now_kst())
        nxt = specs[i + 1] if i + 1 < len(specs) else None
        if nxt is not None and nxt["episode_id"] != spec["episode_id"]:
            models.cache.clear()                             # run_1_0_A.worker: the per-episode caches
    C.write_json(run_dir / "result.json", {
        "tool": TOOL, "experiment": "1.1_MECHB", "smoke": smoke, "pairs": [x["key"] for x in rows], "arms": arms,
        "n_sessions": len(specs), "errors": errors, "rows": rows_out, "ppl_original": {k: v for k, v in ppl0.items() if k != "window_nll"},
        "by_arm_status": {a: dict(Counter(x["status"] for x in rows_out if x["arm"] == a)) for a in arms},
        "progress_peak": {k: prog.state.get(k) for k in ("max_memory_allocated_gib", "max_memory_reserved_gib", "max_host_rss_gib")},
        "gpu_frac": args.gpu_frac, "git_commit": A.GIT_COMMIT, "finished_at": C.now_kst()})
    prog.update(stage="done", k=len(specs), errors=errors, last_progress_at=C.now_kst())
    log(f"done: {len(specs)} sessions, errors {errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
