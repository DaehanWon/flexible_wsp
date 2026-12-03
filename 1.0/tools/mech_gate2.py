#!/usr/bin/env python3
"""1.1 MECHG2: method G repeated with two more training seeds, and a cheap gate (general text 1/8 per step).

Registration: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, section
"12-04 04:1x 사전 등록(결과 0개): 방법 G 반복(시드 둘 더)과 싼 게이트(일반 글 1/8)". Everything else is method G's
(mech_gate.py, commit 1f955ae, registration "12-04 03:0x", supplement 03:4x) and baseline 1's (mech_train.py rank-1,
experiment S): Qwen2.5-0.5B fp32, the six tasks and split, grid lr {1e-3, 3e-4} x steps {50, 100, 200}, dev selection,
one test measurement, the same dissection (mech_patch.main_run, stage 1 + 2), wording test and WikiText-2 perplexity.
This file changes neither tool: it calls mech_train.run_task (method rank1) and mech_gate.run_task (arm gate, or the
new arm cheap) as they are.

  --seed S   the training seed: mech_train.SEED, which seeds the adapter initialisation of both tools (mech_train.Adapters:
             A = v Kaiming-uniform from torch.Generator().manual_seed(SEED); mech_gate.Gated: v the same, u = 0, k = 0,
             b = 0). Nothing else in training is random (teacher answers greedy, full batch of 16). The dissection keeps
             its own measurement seed (mech_patch, 20261205) for every training seed. Default 20261205 = the original runs
             (a smoke with it must reproduce 1.1_MECHS_<task>_rank1 / 1.1_MECHG_<task>_gate).
  --method rank1 | gate | cheap
    rank1    baseline 1, mech_train.run_task(methods = rank1).
    gate     method G, mech_gate.run_task(arms = gate): lambda_g in {0.3, 1.0}, the 8 x 512 general tokens every step.
    cheap    (registration (나)) method G with lambda_g fixed at 1.0 (no lambda grid: 6 candidates, as baseline 1) and ONE
             general sequence of 512 tokens per step instead of all 8 (4,096): step s uses row (s - 1) mod 8 of the same
             8 x 512 general text (WikiText-2 train, mech_gate.general_text_ids), so over the 200 steps every row is used
             25 times; the gate mean of the loss is over that row's 512 positions. Everything else is mech_gate's gate arm
             (initialisation, CE, Adam, snapshots at 50/100/200, selection ties, installation, gate means, dissection).
             Training FLOPs = 4 x 494,032,768 x (task tokens + 512) per step.
  Run ids: 1.1_MECHG2_<task>_<rank1|gate>_s<seed> (seeds 20261206, 20261207), 1.1_MECHG2_<task>_cheap (seed 20261205).
  After the run, result.json gets "experiment" 1.1_MECHG2, "train_seed", the registration and (cheap) the general-text rule.

Aggregate (--agg, through run.py only; inputs: seed 20261205 = 1.1_MECHS_<task>_rank1 and 1.1_MECHG_<task>_gate, the
other seeds and cheap = the runs above):
  (가) 3 seeds x 6 tasks = 18 pairs: (a) one-sided sign test of #{Δppl% gate < rank-1} over the 18 pairs, p < 0.05; (b) mean
       test accuracy difference (gate - rank-1) >= -0.05; (c) mean wording ratio(gate) >= 0.8 x mean wording ratio(rank-1).
       Pass = all three with all 18 pairs present.
  (나) cheap vs gate (seed 20261205, 6 tasks), non-inferiority: (a) mean(Δppl% cheap - gate) <= +0.5 points; (b) mean test
       accuracy difference (cheap - gate) >= -0.02; (c) median training FLOPs (by_arm.*.flops.train) of cheap <= 1/4 of
       gate's. Pass = all three with all 6 tasks. Also cheap vs rank-1 in the main-judgment form of 03:0x (6/6, -0.05, 0.8x).
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_patch as MP  # noqa: E402
import mech_train as MT  # noqa: E402
import mech_gate as MG  # noqa: E402

CHEAP = "cheap"
CHEAP_LAMBDA_G = 1.0
SEED0 = 20261205
SEEDS_NEW = (20261206, 20261207)
REGISTRATION = {"file": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md",
                "section": "12-04 04:1x 사전 등록(결과 0개): 방법 G 반복(시드 둘 더)과 싼 게이트(일반 글 1/8)"}
CHEAP_RULE = ("lambda_g fixed 1.0 (no lambda grid; 6 candidates); one 512-token general sequence per step: step s uses row "
              "(s - 1) mod 8 of mech_gate's 8 x 512 WikiText-2 train tokens; training FLOPs 4 x N x (task + 512) per step")


def train_cheap(lab, tok, plan, gen_ids, log, guard):
    """mech_gate.train_arm for a gated adapter with lambda_g = 1.0 only and one general row per step"""
    torch = lab.torch
    train, dev = plan["train"], plan["dev"]
    info = {"arm": CHEAP, "general_rule": CHEAP_RULE}
    a0 = MP.COUNT.tokens
    targets, ttexts = MT.teacher_targets(lab, plan, tok)
    info["teacher_correct"] = sum(MP.is_correct(t, ys) for t, (_, ys) in zip(ttexts, train))
    ids, am, lb, ntok = MT.batch_tensors(lab, tok, [MP.make_prompt(x) for x, _ in train], targets)
    gx = gen_ids.to(lab.device)
    n_rows, seq = int(gx.shape[0]), int(gx.shape[1])
    info["train_tokens_per_step"] = {"task": ntok, "general": seq}
    dev_p = [MP.make_prompt(x) for x, _ in dev]
    lam = {"g": CHEAP_LAMBDA_G, "kl": 0.0}
    grid, snaps, curves = [], {}, {}
    ad, steps_done, t0 = None, 0, time.time()
    try:
        for lr in MT.LRS:
            guard.check(f"train {CHEAP} lr {lr}")
            if ad is not None:
                ad.remove()
            ad = MG.Gated(lab, gated=True)
            info["adapter_params"] = ad.n_params()
            opt = torch.optim.Adam(ad.params(), lr=lr)
            ad.on = True
            key = f"g{lam['g']}_kl{lam['kl']}_lr{lr}"
            curves[key] = []
            for step in range(1, max(MT.STEPS) + 1):
                row = (step - 1) % n_rows
                with torch.enable_grad():
                    opt.zero_grad(set_to_none=True)
                    ce = lab.model(input_ids=ids, attention_mask=am, labels=lb, use_cache=False).loss
                    ad.collect = []
                    out = lab.model.model(input_ids=gx[row:row + 1], use_cache=False)
                    gm = torch.stack([g.mean() for g in ad.collect]).mean()
                    ad.collect = None
                    del out
                    loss = ce + lam["g"] * gm
                    parts = {"ce": float(ce), "gate_mean_general": float(gm)}
                    loss.backward()
                    opt.step()
                steps_done += 1
                curves[key].append({k: MP.fnum(v, 5) for k, v in parts.items()})
                if step in MT.STEPS:
                    snaps[(lam["g"], lam["kl"], lr, step)] = ad.snapshot()
                    g = lab.generate(dev_p, plan["max_new"])
                    acc, _ = MP.score(g, dev)
                    grid.append({"lambda_g": lam["g"], "lambda_kl": lam["kl"], "lr": lr, "steps": step,
                                 "dev_acc": MP.fnum(acc), **{k: MP.fnum(v, 5) for k, v in parts.items()}})
                    log(f"{CHEAP} {key} step {step}: {parts}, dev {acc:.4f}")
            ad.on = False
        best = sorted(grid, key=lambda r: (-r["dev_acc"], -(r["lambda_g"] + r["lambda_kl"]), -r["lambda_g"],
                                           r["steps"], r["lr"]))[0]
        info.update(grid=grid, chosen=best, curves=curves, train_seconds=round(time.time() - t0, 1),
                    train_steps_total=steps_done, train_flops=4 * MP.N_PARAMS * (ntok + seq) * steps_done,
                    eval_flops_teacher_dev_kl=2 * MP.N_PARAMS * (MP.COUNT.tokens - a0),
                    selection_rule="max dev accuracy; ties: fewer steps, then smaller lr (lambda_g fixed 1.0)")
        snap = snaps[(best["lambda_g"], best["lambda_kl"], best["lr"], best["steps"])]
        ad.load(snap)
        ad.on = True
        g = lab.generate(dev_p, plan["max_new"])
        info["dev_acc_adapter"] = MP.fnum(MP.score(g, dev)[0])
        ad.on = False
        return ad.edit(snap), info
    finally:
        if ad is not None:
            ad.remove()


_ORIG_TRAIN_ARM = MG.train_arm


def train_arm(lab, tok, plan, arm, gen_ids, log, guard):
    if arm == CHEAP:
        return train_cheap(lab, tok, plan, gen_ids, log, guard)
    return _ORIG_TRAIN_ARM(lab, tok, plan, arm, gen_ids, log, guard)


def run_one(args):
    MT.SEED = int(args.seed)                     # read by mech_train.Adapters and mech_gate.Gated when they are built
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or ".")
    if args.method == "rank1":
        ns = argparse.Namespace(task=args.task, methods="rank1", run_dir=str(run_dir), config=None, smoke=args.smoke,
                                resume=False, dry_run=False, mem_limit_gib=args.mem_limit_gib, agg=False)
        rc = MT.run_task(ns)
    else:
        if CHEAP not in MG.ARMS:
            MG.ARMS = tuple(MG.ARMS) + (CHEAP,)
        MG.train_arm = train_arm                 # mech_gate.run_task looks train_arm up at call time; other arms unchanged
        ns = argparse.Namespace(task=args.task, arms=args.method, run_dir=str(run_dir), config=None, smoke=args.smoke,
                                resume=False, dry_run=False, agg=False)
        rc = MG.run_task(ns)
    p = run_dir / "result.json"
    r = json.loads(p.read_text())
    r["experiment_base"] = r.get("experiment")
    r["experiment"] = "1.1_MECHG2"
    r["train_seed"] = int(args.seed)
    r["method_mechg2"] = args.method
    r["registration_mechg2"] = REGISTRATION
    if args.method == CHEAP:
        r["cheap_rule"] = CHEAP_RULE
    MP.write_json(p, r)
    MT.log(f"MECHG2 {args.task} {args.method} seed {args.seed}: done")
    return rc


def arm_row(run, key, missing):
    p = MT.RUNS_DIR / run / "result.json"
    if not p.exists():
        missing.append(str(p))
        return None
    r = json.loads(p.read_text())
    b = r["by_method"][key] if "by_method" in r else r["by_arm"][key]
    return {"run": run, "test_acc": b["test_acc"], "dppl_pct": 100 * b["perplexity"]["rel_change"],
            "wording_ratio": b["wording_ratio"], "S_gen_roles": b.get("S_gen_roles"), "chosen": b["chosen"],
            "class": b["classification"]["label"], "flops_train": b["flops"]["train"],
            "train_seed": r.get("train_seed", SEED0), "gate_means": (b.get("gate_means") or {}).get("general_train")}


def mean(v):
    return sum(v) / len(v) if v and all(x is not None for x in v) else None


def run_agg(args):
    if not os.environ.get("RUN_ID") or not MT.RUNS_DIR.is_symlink():
        raise SystemExit("stop: the aggregate runs only through run.py from a code snapshot")
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or ".")
    run_dir.mkdir(parents=True, exist_ok=True)
    missing = []
    rows = {}
    for t in MT.TASKS:
        rows[t] = {}
        for s in (SEED0,) + SEEDS_NEW:
            r1 = f"1.1_MECHS_{t}_rank1" if s == SEED0 else f"1.1_MECHG2_{t}_rank1_s{s}"
            rg = f"1.1_MECHG_{t}_gate" if s == SEED0 else f"1.1_MECHG2_{t}_gate_s{s}"
            rows[t][str(s)] = {"rank1": arm_row(r1, "rank1", missing), "gate": arm_row(rg, "gate", missing)}
        rows[t]["cheap"] = arm_row(f"1.1_MECHG2_{t}_cheap", CHEAP, missing)
    # (가) 18 pairs
    pairs = [(t, s) for t in MT.TASKS for s in map(str, (SEED0,) + SEEDS_NEW)
             if rows[t][s]["rank1"] and rows[t][s]["gate"]]
    n_lower = sum(rows[t][s]["gate"]["dppl_pct"] < rows[t][s]["rank1"]["dppl_pct"] for t, s in pairs)
    p_sign = MT.sign_p(n_lower, n=len(pairs)) if pairs else None
    dacc = [rows[t][s]["gate"]["test_acc"] - rows[t][s]["rank1"]["test_acc"] for t, s in pairs]
    wg = mean([rows[t][s]["gate"]["wording_ratio"] for t, s in pairs])
    wr = mean([rows[t][s]["rank1"]["wording_ratio"] for t, s in pairs])
    a = len(pairs) == 18 and p_sign is not None and p_sign < 0.05
    b = mean(dacc) is not None and mean(dacc) >= -0.05
    c = wg is not None and wr is not None and wg >= 0.8 * wr
    seeds_judgment = {"pairs": [f"{t}/s{s}" for t, s in pairs], "n_pairs": len(pairs),
                      "a_dppl_gate_lower": n_lower, "a_sign_test_p_one_sided": p_sign, "a_pass": a,
                      "b_mean_test_acc_diff": mean(dacc), "b_pass": b, "c_mean_wording_ratio_gate_rank1": [wg, wr],
                      "c_threshold": None if wr is None else 0.8 * wr, "c_pass": c, "pass": a and b and c,
                      "per_seed_dppl_lower": {s: sum(rows[t][s]["gate"]["dppl_pct"] < rows[t][s]["rank1"]["dppl_pct"]
                                                     for t in MT.TASKS if rows[t][s]["rank1"] and rows[t][s]["gate"])
                                              for s in map(str, (SEED0,) + SEEDS_NEW)}}
    # (나) cheap vs gate, seed 20261205
    ok = [t for t in MT.TASKS if rows[t]["cheap"] and rows[t][str(SEED0)]["gate"]]
    dd = [rows[t]["cheap"]["dppl_pct"] - rows[t][str(SEED0)]["gate"]["dppl_pct"] for t in ok]
    da = [rows[t]["cheap"]["test_acc"] - rows[t][str(SEED0)]["gate"]["test_acc"] for t in ok]
    fc = [rows[t]["cheap"]["flops_train"] for t in ok]
    fg = [rows[t][str(SEED0)]["gate"]["flops_train"] for t in ok]
    med_c, med_g = (statistics.median(fc) if fc else None), (statistics.median(fg) if fg else None)
    ca = mean(dd) is not None and mean(dd) <= 0.5
    cb = mean(da) is not None and mean(da) >= -0.02
    cc = med_c is not None and med_g is not None and med_c <= 0.25 * med_g
    cheap_judgment = {"tasks": ok, "a_mean_dppl_diff_points": mean(dd), "a_pass": ca, "b_mean_test_acc_diff": mean(da),
                      "b_pass": cb, "c_median_train_flops_cheap_gate": [med_c, med_g],
                      "c_ratio": (med_c / med_g) if med_c and med_g else None, "c_pass": cc,
                      "pass": len(ok) == 6 and ca and cb and cc}
    # cheap vs rank-1 (seed 20261205), the 03:0x main-judgment form
    okr = [t for t in MT.TASKS if rows[t]["cheap"] and rows[t][str(SEED0)]["rank1"]]
    nl = sum(rows[t]["cheap"]["dppl_pct"] < rows[t][str(SEED0)]["rank1"]["dppl_pct"] for t in okr)
    dar = [rows[t]["cheap"]["test_acc"] - rows[t][str(SEED0)]["rank1"]["test_acc"] for t in okr]
    wc = mean([rows[t]["cheap"]["wording_ratio"] for t in okr])
    w1 = mean([rows[t][str(SEED0)]["rank1"]["wording_ratio"] for t in okr])
    cheap_vs_rank1 = {"tasks": okr, "a_dppl_lower": nl, "a_sign_test_p": MT.sign_p(nl) if okr else None,
                      "a_pass": nl == 6 and len(okr) == 6, "b_mean_test_acc_diff": mean(dar),
                      "b_pass": mean(dar) is not None and mean(dar) >= -0.05, "c_mean_wording_ratio": [wc, w1],
                      "c_pass": wc is not None and w1 is not None and wc >= 0.8 * w1}
    cheap_vs_rank1["pass"] = cheap_vs_rank1["a_pass"] and cheap_vs_rank1["b_pass"] and cheap_vs_rank1["c_pass"]
    res = {"run_id": os.environ.get("RUN_ID"), "experiment": "1.1_MECHG2", "kind": "aggregate", "registration": REGISTRATION,
           "rows": rows, "missing_inputs": missing, "judgment_seeds": seeds_judgment, "judgment_cheap_vs_gate": cheap_judgment,
           "secondary_cheap_vs_rank1": cheap_vs_rank1,
           "rules": {"seeds": "18 pairs (3 seeds x 6 tasks): (a) one-sided sign test of Δppl% gate < rank-1, p < 0.05; (b) mean "
                              "test acc diff >= -0.05; (c) mean wording ratio gate >= 0.8 x rank-1's; all three",
                     "cheap": "seed 20261205, 6 tasks: (a) mean Δppl% diff (cheap - gate) <= +0.5 points; (b) mean test acc "
                              "diff >= -0.02; (c) median train FLOPs cheap <= 1/4 of gate's; all three"},
           "finished_at": MP.now_kst()}
    MP.write_json(run_dir / "result.json", res)
    MT.log(f"MECHG2 aggregate: seeds pass {seeds_judgment['pass']} ({n_lower}/{len(pairs)}, p {p_sign}), cheap pass "
           f"{cheap_judgment['pass']}; missing {len(missing)}")
    return 0 if not missing else 2


def dry_run(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MP.MODEL_ID)
    out = {"dry_run": True, "task": args.task, "method": args.method, "seed": args.seed, "tasks": {}}
    for t in ([args.task] if args.task else MT.TASKS):
        plan = MP.build_plan(MT.TASK_RUNS[t][0], tok)
        gtr = MG.general_text_ids(tok, "train")
        gold = [tok(" " + ys[0] + "\n\n", add_special_tokens=False)["input_ids"] for _, ys in plan["train"]]
        ntok = sum(len(tok(MP.make_prompt(x))["input_ids"]) + len(g) for (x, _), g in zip(plan["train"], gold))
        steps_g = len(MG.lambda_grid("gate")) * len(MT.LRS) * max(MT.STEPS)
        steps_c = len(MT.LRS) * max(MT.STEPS)
        out["tasks"][t] = {"general_shape": list(gtr.shape), "demos_equal_editor":
                           [tuple(d) for d in plan["demos"]] == MP.editor_demos(MT.TASK_RUNS[t][0]),
                           "task_tokens_per_step_gold_estimate": ntok,
                           "train_flops_estimate_gate": 4 * MP.N_PARAMS * (ntok + int(gtr.numel())) * steps_g,
                           "train_flops_estimate_cheap": 4 * MP.N_PARAMS * (ntok + int(gtr.shape[1])) * steps_c,
                           "candidates_cheap": len(MT.LRS) * len(MT.STEPS), "candidates_gate": len(MG.lambda_grid("gate")) * len(MT.LRS) * len(MT.STEPS)}
        e = out["tasks"][t]
        e["flops_ratio_cheap_over_gate"] = e["train_flops_estimate_cheap"] / e["train_flops_estimate_gate"]
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=MT.TASKS)
    ap.add_argument("--method", choices=("rank1", "gate", CHEAP))
    ap.add_argument("--seed", type=int, default=SEED0)
    ap.add_argument("--mem-limit-gib", type=int, default=24)
    ap.add_argument("--agg", action="store_true")
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.agg:
        return run_agg(args)
    if args.dry_run:
        return dry_run(args)
    if not args.task or not args.method:
        ap.error("--task and --method are required (or --agg)")
    if args.method == CHEAP and args.seed != SEED0:
        ap.error("the cheap gate is registered for seed 20261205 only")
    return run_one(args)


if __name__ == "__main__":
    sys.exit(main())
