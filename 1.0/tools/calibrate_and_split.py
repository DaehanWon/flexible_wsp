#!/usr/bin/env python3
"""1.0_A step 1 (directive v2 §9.1, §13 step 5; configs/episodes.yaml): calibrate every IWIBench family on Gemma 3 4B IT
with IWIBench's own scripts/calibrate.py (unchanged), then split each family's eligible episodes into the selection set and
the main-run set and write the (task, episode, seed) pair list.

How:
  - One child process per family runs data/ext/iwibench/scripts/calibrate.py through runpy with the arguments from
    configs/episodes.yaml (--model google/gemma-3-4b-it --seeds 120 --eligible-per-family 12 --families <one>), after the
    two transformers 5.22 shims of wsp_core.iwibench(). calibrate.py keeps the first 12 eligible distinct parameter sets in
    ascending seed order and raises when a family has fewer; such a family is recorded as short (episodes.yaml:
    not a candidate for the second task; JSON short -> theo is told).
  - Children are spread over the GPUs this job was given (CUDA_VISIBLE_DEVICES), `per_gpu` at a time per card.
  - Split, per family (episodes.yaml `split.rule`): numpy default_rng(20261205).permutation of the 12 eligible episodes
    (ascending seed order), first 4 = selection, next 8 = main.
  - Pairs (episodes.yaml `pairs.rule`): main pair k = (task, k-th main episode, seed k), k = 0..7, for every family with
    12 eligible episodes; marks for 1.0_C (k in 0..3) and 1.0_D (k in 0..7).
Output: <run dir>/episodes.json (copied to 1.0/prereg/episodes.json and committed by hand, sha256 printed) and the full
calibration records in <run dir>/calibration/<family>.json (private items: never shown to an editor).

  run.py --job 1.0/tools/calibrate_and_split.py --config 1.0/configs/episodes.yaml [--smoke] [-- --split test]
        --split test calibrates IWIBench's held-out (test) split the same way (see child(): the only change)
  smoke: two families, 4 candidate seeds, 1 eligible each -> episodes.smoke.json (not a result)
  run.py --job 1.0/tools/calibrate_and_split.py --config 1.0/configs/episodes.yaml --gpus none -- --split-only <calibration dir>
        redo only the split and the pairs from finished calibration records (no GPU), e.g. after a per-family rule changes.

Optional per-family rule (episodes.yaml, under `split`; no family has one unless theo sets it):
  per_family:
    <family>: {eligible: E, selection: S, main: M, seeds_per_episode: R}
  The family needs E eligible episodes (default eligible_per_family) instead of 12; the shuffled list gives S selection
  episodes and M main episodes; main pair k (k = 0 .. M*R-1) = (task, main episode k // R, seed k), so each main episode
  carries R pairs with different seeds. Marks for 1.0_C / 1.0_D stay by k as in `pairs`.
"""
import argparse
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402

import numpy as np                                                              # noqa: E402

PER_GPU = 4                      # bf16 Gemma 3 4B + batch-8 generation measured at ~10 GiB per child (see gpu_plan.md)


def child(family, out, seeds, eligible, max_new, split_name):
    """Run IWIBench calibrate.py for one family, unchanged, with the shims. calibrate.py has no split argument and always
    builds development episodes; for split_name="test" the one change is that iwibench.families.episode is wrapped so
    that it builds the same family's test-split (held-out) episode instead. Everything else (seeds, eligibility, the
    first-eligible-distinct rule, generation) is calibrate.py's own. calibrate.py still writes "split": "development" in
    its header; the sidecar <family>.split.json and the episode ids (".../test/<seed>") record the real split."""
    C.iwibench()                                                               # sys.path + shims
    if split_name != "development":
        import iwibench.families as F
        orig = F.episode

        def episode_in_split(family, seed, split="development", model_id=F.MODEL_IDS[0]):
            return orig(family, seed, split_name, model_id)
        F.episode = episode_in_split
        C.write_json(Path(str(out).replace(".json", ".split.json")),
                     {"split": split_name, "note": "calibrate.py run with iwibench.families.episode wrapped to build "
                      f"{split_name}-split episodes (the only change); its header field 'split' still says development"})
    sys.argv = [str(C.IWB_DIR / "scripts" / "calibrate.py"), "--model", C.TARGET_ID, "--output", str(out),
                "--seeds", str(seeds), "--max-new-tokens", str(max_new), "--families", family]
    if eligible:
        sys.argv += ["--eligible-per-family", str(eligible)]
    import torch
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        if torch.cuda.is_available():
            print(json.dumps({"max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}), flush=True)


def eligible_list(cal_dir, fam):
    f = cal_dir / f"{fam}.json"
    rec = C.read_json(f, {}) or {}
    eps = rec.get("episodes", [])
    elig = [e for e in eps if e.get("eligible_for_edit_attempt")]
    side = C.read_json(cal_dir / f"{fam}.split.json", {}) or {}
    info = {"file": str(f.relative_to(C.ROOT)) if str(f).startswith(str(C.ROOT)) else str(f),
            "sha256": C.sha256_file(f) if f.exists() else None, "split": side.get("split", "development"),
            "complete": bool(rec.get("selection", {}).get("complete")), "candidates_measured": len(eps),
            "eligible_seeds": [e["episode"]["seed"] for e in elig],
            "eligible": [{"seed": e["episode"]["seed"], "episode_id": e["episode"]["id"],
                          "target_success_base": e["target_success_base"],
                          "calibration_correct": e["calibration"]["correct_count"],
                          "calibration_count": e["calibration"]["calibration_count"]} for e in elig],
            "forward_tokens": sum(e.get("forward_tokens", 0) for e in eps)}
    return elig, info


def split(cfg, cal_dirs, families, eligible_n, smoke):
    """cal_dirs: {split name: calibration folder}. Without `split.sources` in episodes.yaml, the selection and main sets
    both come from one split's eligible list (the rule in episodes.yaml). With
      split.sources: {selection: development, main: test}
    the selection set comes from the development-split eligible list and the main set from the test-split eligible list
    (each shuffled with default_rng(shuffle_seed)); the two splits are generated separately, so no episode is in both."""
    sp, pr = cfg["split"], cfg["pairs"]
    src = sp.get("sources") or {"selection": next(iter(cal_dirs)), "main": next(iter(cal_dirs))}
    out = {"written_at": C.now_kst(), "smoke": smoke, "target": C.TARGET_ID, "revision": C.TARGET_REVISION,
           "episodes_yaml_sha256": C.sha256_file(C.V / "configs" / "episodes.yaml"),
           "split_rule": sp["rule"], "pairs_rule": pr["rule"], "shuffle_seed": sp["shuffle_seed"], "sources": src,
           "calibration": {}, "families": {}, "short_families": [], "pairs": []}
    for fam in families:
        lists, infos = {}, {}
        for name in sorted(set(src.values())):
            lists[name], infos[name] = eligible_list(cal_dirs[name], fam)
        pf = (sp.get("per_family") or {}).get(fam, {}) if not smoke else {}
        rule = {"eligible": pf.get("eligible", eligible_n), "selection": pf.get("selection", sp["selection_per_family"]),
                "main": pf.get("main", sp["main_per_family"]), "seeds_per_episode": pf.get("seeds_per_episode", 1),
                "per_family_override": bool(pf)}
        if smoke:
            rule.update(selection=0, main=rule["eligible"])
        out["calibration"][fam] = {"by_split": infos, "rule_used": rule}
        if src["selection"] == src["main"]:
            elig = lists[src["main"]]
            need = rule["eligible"] if not pf else pf.get("eligible", rule["selection"] + rule["main"])
            if len(elig) < need:
                out["short_families"].append(fam)
                continue
            elig = elig[:need]                                                # ascending seed order, as calibrate.py keeps them
            order = np.random.default_rng(sp["shuffle_seed"]).permutation(len(elig)).tolist()
            shuffled = [elig[i] for i in order]
            sel, main = shuffled[:rule["selection"]], shuffled[rule["selection"]:rule["selection"] + rule["main"]]
            perm = {src["main"]: order}
        else:
            perm, parts = {}, {}
            for role in ("selection", "main"):
                elig = lists[src[role]]
                order = np.random.default_rng(sp["shuffle_seed"]).permutation(len(elig)).tolist()
                perm[src[role]] = order
                parts[role] = [elig[i] for i in order][:rule[role]]
            if not parts["selection"]:                                       # up to `selection` episodes; none -> no selection set
                out["short_families"].append(fam)
                continue
            sel, main = parts["selection"], parts["main"]
            if len(main) < rule["main"]:                                      # selection set usable, no main pairs
                out.setdefault("short_main_families", []).append(fam)
                main = []
        ent = lambda e: {"episode_seed": e["episode"]["seed"], "episode_id": e["episode"]["id"], "split": e["episode"]["split"],
                         "source": "iwibench"}
        spe = rule["seeds_per_episode"]
        out["families"][fam] = {"selection": [ent(e) for e in sel], "main": [ent(e) for e in main],
                                "permutation": perm, "seeds_per_episode": spe}
        for k in range(len(main) * spe):
            e = main[k // spe]
            out["pairs"].append({"task": fam, "k": k, **ent(e), "seed": k,
                                 "marked_1_0_C": k in pr["marked_1_0_C"], "marked_1_0_D": k in pr["marked_1_0_D"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--_child", nargs=6, metavar=("FAMILY", "OUT", "SEEDS", "ELIGIBLE", "MAX_NEW", "SPLIT"))
    ap.add_argument("--split", default="development", choices=["development", "test"],
                    help="IWIBench split to calibrate (test: calibrate.py with episode() wrapped, see child())")
    ap.add_argument("--sources", metavar="selection=SPLIT,main=SPLIT",
                    help="with --split-only: take the selection set and the main set from these splits (overrides "
                         "episodes.yaml split.sources; the output is then provisional until the rule is committed)")
    ap.add_argument("--split-only", metavar="SPLIT=CAL_DIR[,SPLIT=CAL_DIR]",
                    help="redo the split from finished calibration folders (repo-relative), e.g. "
                         "development=1.0/runs/1.0_A_calibrate/calibration,test=1.0/runs/1.0_A_calibrate_test/calibration")
    args = ap.parse_args()
    if args._child:
        fam, out, seeds, elig, mx, spl = args._child
        child(fam, out, int(seeds), int(elig), int(mx), spl)
        return 0
    run_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    cfg = C.load_yaml(args.config)
    prog = C.Progress()
    families_mod, _, _ = C.iwibench()
    families = list(families_mod.AVAILABLE_FAMILIES)
    seeds, eligible_n, max_new = cfg["calibration"]["candidate_seeds"], cfg["calibration"]["eligible_per_family"], 256
    if args.split_only:
        cal_dirs = {}
        for part in args.split_only.split(","):
            name, _, d = part.partition("=") if "=" in part else ("development", "", part)
            cal_dirs[name] = C.ROOT / d
        prog.update(stage="split", k=0, n=1, last_progress_at=C.now_kst())
        cfg2 = cfg
        if args.sources:
            srcs = dict(x.split("=") for x in args.sources.split(","))
            cfg2 = dict(cfg, split=dict(cfg["split"], sources=srcs))
        out = split(cfg2, cal_dirs, families, eligible_n, False)
        out["split_only_from"] = args.split_only
        out["sources_from_cli"] = args.sources
        out["provisional"] = bool(args.sources)
        run_dir.mkdir(parents=True, exist_ok=True)
        C.write_json(run_dir / "episodes.json", out)
        print(f"[split] wrote {run_dir / 'episodes.json'} sha256 {C.sha256_file(run_dir / 'episodes.json')}", flush=True)
        print(f"[split] short families: {out['short_families']}; pairs: {len(out['pairs'])}", flush=True)
        prog.update(stage="done", k=1, n=1, last_progress_at=C.now_kst())
        return 0
    if args.smoke:
        families, seeds, eligible_n = families[:2], 4, 1
    if args.dry_run:
        print(json.dumps({"families": families, "seeds": seeds, "eligible": eligible_n}, indent=1))
        return 0
    cal_dir = run_dir / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
    assert gpus, "calibration needs at least one GPU"
    todo = []
    for fam in families:
        f = cal_dir / f"{fam}.json"
        rec = C.read_json(f, None)
        if rec and rec.get("selection", {}).get("complete"):
            print(f"[calibrate] {fam}: complete already, kept", flush=True)
            continue
        if f.exists():                                                    # calibrate.py refuses an existing output
            f.rename(f.with_name(f"{fam}.json.partial.{int(time.time())}"))
        todo.append(fam)
    slots = [g for g in gpus for _ in range(PER_GPU)]
    running, done, fails = {}, 0, {}
    prog.update(stage="calibrate", k=0, n=len(families), last_progress_at=C.now_kst())
    while todo or running:
        while todo and len(running) < len(slots):
            fam = todo.pop(0)
            busy = [r["gpu"] for r in running.values()]
            gpu = next(g for g in slots if busy.count(g) < slots.count(g))
            log = open(cal_dir / f"{fam}.log", "a")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            p = subprocess.Popen([sys.executable, __file__, "--_child", fam, str(cal_dir / f"{fam}.json"), str(seeds),
                                  str(eligible_n), str(max_new), args.split], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(C.ROOT))
            running[fam] = {"p": p, "gpu": gpu, "log": log}
            print(f"[calibrate] {fam}: started on {gpu[:12]} pid {p.pid}", flush=True)
        time.sleep(20)
        for fam in list(running):
            r = running[fam]
            if r["p"].poll() is None:
                continue
            r["log"].close()
            rc = r["p"].returncode
            tail = (cal_dir / f"{fam}.log").read_text(errors="replace")[-600:]
            if rc != 0:
                fails[fam] = tail.strip().splitlines()[-1] if tail.strip() else f"exit {rc}"
            print(f"[calibrate] {fam}: exit {rc}" + (f" ({fails[fam]})" if rc else ""), flush=True)
            del running[fam]
            done += 1
        # progress: count measured episodes and tokens from the partial outputs (calibrate.py saves after each episode)
        tin = tout = 0
        for fam in families:
            rec = C.read_json(cal_dir / f"{fam}.json", {}) or {}
            for e in rec.get("episodes", []):
                tin += e.get("input_tokens", 0)
                tout += e.get("output_tokens", 0)
        if tin + tout > prog.state["target_tokens_in"] + prog.state["target_tokens_out"]:
            prog.state["last_progress_at"] = C.now_kst()
        prog.update(stage="calibrate", k=done, n=len(families), target_tokens_in=tin, target_tokens_out=tout)
    # peak memory of the children (each child prints it last)
    peaks = []
    for fam in families:
        lg = cal_dir / f"{fam}.log"
        if lg.exists():
            for ln in lg.read_text(errors="replace").splitlines():
                if ln.startswith('{"max_memory_allocated_gib"'):
                    peaks.append(json.loads(ln)["max_memory_allocated_gib"])
    if peaks:
        prog.update(max_memory_allocated_gib=max(peaks))
    one = dict(cfg, split={k: v for k, v in cfg["split"].items() if k != "sources"})   # this run has one split only
    out = split(one, {args.split: cal_dir}, families, eligible_n, args.smoke)
    out["calibrated_split"] = args.split
    out["child_failures"] = fails
    out["max_memory_allocated_gib_per_child"] = max(peaks) if peaks else None
    name = "episodes.smoke.json" if args.smoke else "episodes.json"
    C.write_json(run_dir / name, out)
    print(f"[calibrate] wrote {run_dir / name} sha256 {C.sha256_file(run_dir / name)}", flush=True)
    print(f"[calibrate] short families: {out['short_families']}; pairs: {len(out['pairs'])}", flush=True)
    prog.update(stage="done", k=len(families), n=len(families), last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
