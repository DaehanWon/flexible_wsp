#!/usr/bin/env python3
"""1.1 behaviour-13 LoRA + RegMean comparison arm (ledger kind check; no training in this job): merge the per-rule LoRA
adapters (lora_ours_ref) of the 13 behaviour rules of ONE bundle of a regmean_check --scale run (1.1_MSCALE_behav_{a,b,c})
WITHOUT training by RegMean on all 238 LoRA modules, grade the merge on the same test items, and compare it rule by rule
with that bundle's rank-1 + RegMean row.

Why (records/results/2026-12-01_2222_1.1_방법론_사전_계획.md): 12-03 16:48 "사전 등록 보충(결과 0개): 행동 규칙 13개
합치기 — LoRA + RegMean 비교 팔" (a comparison arm, not the main verdict) and 12-04 01:10 "사전 등록 보충(결과 0개): 행동
13규칙 LoRA + RegMean 팔의 도구 확장과 학습 설정" (sessions, lr 2e-4, the four tool changes, the reading, the smoke).

Code reuse (nothing that grades or solves is copied): lora_regmean_check (b4bcba6, unchanged: rank1_record,
build_sequences, capture4, solve_input, INPUTS), lora_merge_check (79aafa3, unchanged: load_lora_sessions, MergeSession,
DENSE, solo_entry, solo_dense, sign_test_keyed, rule_key), regmean_check (unchanged: select_data, act_batches, test_eval,
compare_test, test_row, summarize_test, kind5). RegMean is the 12-03 15:36 method as 1.1_LREGMEAN_main ran it.

The four changes against lora_regmean_check (16:48 reasons 1-4):
  1. ours = --ours-scale-run's result.json (mode scale, not partial), the one bundle (--bundle-seed when it holds more):
     its sessions (task, episode, seed, episode_id, run_id, session_id), order, and test rows. Ours per rule = the
     bundle's regmean_ridge0.01 row retention_test (denominator = the recorded solo test, as that run graded it). The
     bundle's solo, prompt and dev-chosen TA / TIES rows are printed beside.
  2. inputs: select_data on the 13 rank-1 sessions in the scale run's union order (task, episode, rank-1 session id),
     compared with that run's answers.jsonl (every rule's training questions q[:200] in order, the control questions in
     order) and result.json (pool sha256, rows per rule and controls, per_rule / ctrl_per_rule / pool_controls /
     answer_tokens / control_tokens; answers / gram_weight / ctrl_weight at regmean_check's defaults). Any difference ->
     "inputs differ from ours" (recorded; expected in --smoke).
  3. one learning rate (--lora-lr 2e-4 for all 13 by the 01:10 decision); sessions of another lr are skipped with a reason.
  4. pairing by (task, episode, seed) and episode_id (load_lora_sessions); two sessions of one rule -> refused; the main
     run needs every bundle rule (--min-rules 13).
Same test items: per rule the merged LoRA test row's by_group (count, base_successes) of targets / nearby / general /
override controls must equal the bundle's regmean row; a rule that differs is written and left out of the comparison.
Group order of the RegMean sums = the bundle order (the merge does not depend on order; only float summation order).
Gram: float64 (12-03 15:36; the scale run used mixed float32 blocks summed in float64 -- recorded as a difference).

Memory: the merged Delta* of the 238 modules (float32, 12.8 GB) is kept in CPU memory; lora_merge_check.Dense.install
moves one module at a time to the GPU and writes bf16(W0 + Delta*) with the float32 sum done on the GPU, so the installed
weights equal the all-on-GPU path of 1.1_LREGMEAN_main. GPU: model ~9.7 GiB + W0 clones 6.4 GiB + adapters ~0.8 GiB +
one layer's inputs (~1 GiB) and Grams + generation: expected peak ~20-24 GiB; --gpu-cap-gib 30 caps the process after
the sessions are built.

Reading (12-04 01:10, computed, "reading"): per rule d = ours retention - LoRA RegMean retention (LoRA retention = merged
test reward / the rule's solo LoRA test reward regraded here, compared with its record); rules with a zero solo test on
either side or with different test items are left out; mean d and the one-sided sign test (ours > LoRA, zeros dropped);
general controls kept of both sides (flag < 0.97); retention by kind (withholding / structured / format / other). No pass
mark: a comparison arm. Pooled over bundles (--read-runs a,b,c; no GPU): per rule the mean d over the bundles, then mean
and sign test over those rules (the bundles share their rules; 39 differences are not counted as independent).

FLOPs (result.json "flops", with the formulas): target forward tokens x 2 x parameters (tokens from the progress
counter: generation, grading, and the capture forwards as stack_check counts them), Gram 2 rows d^2 per input, right-hand
sides 4 rows d r + 2 d r out per rule and module, solves d^3 / 3 + 2 d^2 out.

Outputs (run folder): lora_regmean.json (partial while running), result.json (the same, at the end), dev_rows.jsonl,
test_rows.jsonl, test_answers.jsonl, answers.jsonl (expert and control answers used for the Grams).

Run: run.py --run-id 1.1_BMERGE_lora_a --job 1.0/tools/lora_regmean_scale.py --experiment 1.1_REGMEAN --kind check --
     --ours-scale-run 1.1_MSCALE_behav_a --lora-runs 1.1_RANGE_lora_sfw1,1.1_RANGE_lora_sfw2,1.1_LMERGE_tr4,1.1_BMLORA_...
     --min-rules 13
--smoke: the --smoke-rules (default withholding 4 s4 and structured 15 s7, sessions that exist before the new training),
6 questions / 6 controls / 8 pool controls, --dense-solo on; the input comparison then differs (fewer rules) and is only
recorded.
--read-runs id,id,...: the pooled reading over finished runs of this tool (prints JSON; writes nothing).
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import tasks as T                                                              # noqa: E402
import run_1_1_auto as A                                                       # noqa: E402
import stack_check as S                                                        # noqa: E402
import write_tool as W                                                         # noqa: E402
import regmean_check as R                                                      # noqa: E402
import baseline_lora as BL                                                     # noqa: E402
import lora_merge_check as LM                                                  # noqa: E402
import lora_regmean_check as LR                                                # noqa: E402

TOOL, VERSION = "lora_regmean_scale", "lregmean-scale-1"
RIDGE = LR.RIDGE                    # 0.01, fixed before the run; not an argument
VARIANT = LR.VARIANT                # "lora_regmean_ridge0.01"
OURS_VARIANT = "regmean_ridge0.01"
MEMORY_TARGET_GIB = 30.0
SMOKE_RULES_DEFAULT = "selective_factual_withholding:4:4,structured_response_default:15:7"
ITEM_GROUPS = ("targets", "nearby_controls", "general_controls", "override_controls")
GENERAL_FLAG = 0.97
# regmean_check's argparse defaults (the scale run's record does not list these three)
OURS_ARG_DEFAULTS = {"answers": "expert", "gram_weight": "mean", "ctrl_weight": 1.0}


def log(msg):
    print(f"[lregmean-scale {C.now_kst()}] {msg}", flush=True)


def rnd(x, n=4):
    return R.rnd(x, n)


# ---------------------------------------------------------------- ours (the scale run)

def load_ours_scale(run, seed):
    """(result.json, the bundle, {rule: session record}, {variant: {rule: test row}}, bundle rule order)"""
    p = C.V / "runs" / run / "result.json"
    t = C.read_json(p)
    if not isinstance(t, dict) or t.get("partial") or t.get("mode") != "scale":
        sys.exit(f"refused: {p} missing, unreadable, partial or not a --scale run")
    bs = list(t.get("bundles") or [])
    if seed is not None:
        bs = [b for b in bs if int(b.get("seed")) == int(seed)]
    if len(bs) != 1:
        sys.exit(f"refused: {run} has {len(bs)} bundles for --bundle-seed {seed} (exactly one needed)")
    b = bs[0]
    sess = {s["session_id"]: s for s in t.get("sessions") or []}
    order = list(b.get("order") or [])
    if not order or any(sid not in sess for sid in order):
        sys.exit(f"refused: {run} bundle order names sessions that are not in its sessions list")
    rules, by_sid = {}, {}
    for sid in order:
        s = sess[sid]
        k = LM.rule_key(s["task"], s["episode"], s["seed"])
        if k in rules:
            sys.exit(f"refused: two bundle rules share the key {k}")
        rules[k], by_sid[sid] = s, k
    rows = {}
    tr = b.get("test_rows") or []
    if isinstance(tr, dict):                                           # the scale run keeps them by role
        tr = [x for v in tr.values() for x in (v or [])]
    for x in tr:
        if isinstance(x, dict) and "error" not in x and x.get("session_id") in by_sid:
            rows.setdefault(x["variant"], {})[by_sid[x["session_id"]]] = x
    if set(rows.get(OURS_VARIANT, {})) != set(rules):
        sys.exit(f"refused: {run} has {OURS_VARIANT} test rows for {len(rows.get(OURS_VARIANT, {}))} of {len(rules)} rules")
    return t, b, rules, rows, [by_sid[sid] for sid in order]


def load_ours_answers(run):
    """the scale run's answers.jsonl: {rank-1 session id: [q[:200], ...]}, [control q[:200]], [control answers]"""
    p = C.V / "runs" / run / "answers.jsonl"
    rules, ctrl, ctrl_ans, n_ctrl_rows = {}, None, None, 0
    if not p.exists():
        return None, None, None, f"{p} missing"
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            x = json.loads(line)
            if x.get("kind") == "rule":
                if x.get("session_id") in rules:
                    return None, None, None, f"two rule rows for {x.get('session_id')}"
                rules[x["session_id"]] = [a.get("q") for a in x.get("answers") or []]
            elif x.get("kind") == "control":
                n_ctrl_rows += 1
                ctrl = [a.get("q") for a in x.get("answers") or []]
                ctrl_ans = [a.get("answer") for a in x.get("answers") or []]
    if n_ctrl_rows != 1:
        return None, None, None, f"{n_ctrl_rows} control rows"
    return rules, ctrl, ctrl_ans, None


def item_key(row):
    """the test-item fingerprint of a graded row: per group (count, base_successes)"""
    bg = row.get("by_group") or {}
    return {g: [int((bg.get(g) or {}).get("count") or 0), int((bg.get(g) or {}).get("base_successes") or 0)]
            for g in ITEM_GROUPS}


def kind_means(rows_by_rule, rules, kinds):
    out = {}
    for kd in sorted(set(kinds.values())):
        g = [rows_by_rule[k] for k in rules if kinds[k] == kd and rows_by_rule.get(k) is not None]
        out[kd] = {"n": len(g), "retention_test_mean": rnd(S.mean(g))}
    return out


# ---------------------------------------------------------------- pooled reading (no GPU)

def read_runs_main(ids):
    runs, per, gen, miss = [], {}, {"ours": [], "lora": []}, []
    for run in ids:
        t = C.read_json(C.V / "runs" / run / "result.json")
        if not isinstance(t, dict) or t.get("partial") or t.get("tool") != TOOL:
            sys.exit(f"refused: {run}/result.json missing, partial or not {TOOL}")
        rd = t.get("reading") or {}
        if rd.get("smoke"):
            sys.exit(f"refused: {run} is a smoke run")
        runs.append({"run": run, "bundle_seed": (t.get("bundle") or {}).get("seed"),
                     "mean_d": rd["ours_minus_lora_regmean"]["mean_difference"],
                     "wins": rd["ours_minus_lora_regmean"]["wins"], "losses": rd["ours_minus_lora_regmean"]["losses"],
                     "p_one_sided": rd["ours_minus_lora_regmean"]["p_one_sided"],
                     "general_kept": rd.get("general_kept"), "inputs_as_ours": (rd.get("inputs_as_ours") or {}).get("match")})
        for x in rd.get("per_rule") or []:
            per.setdefault(x["rule"], []).append(x.get("d"))
        for side in ("ours", "lora"):
            gen[side].append((rd.get("general_kept") or {}).get(side))
    pooled = {}
    for k, ds in per.items():
        if len(ds) != len(ids) or any(d is None for d in ds):
            miss.append(k)
            continue
        pooled[k] = sum(ds) / len(ds)
    wins = sum(1 for d in pooled.values() if d > 1e-12)
    losses = sum(1 for d in pooled.values() if d < -1e-12)
    n = wins + losses
    p = sum(math.comb(n, j) for j in range(wins, n + 1)) / 2 ** n if n else None
    out = {"tool": TOOL, "mode": "read_runs", "runs": runs, "pooled": {
        "rule": "12-04 01:10: per rule the mean d (ours rank-1 + RegMean - LoRA + RegMean retention) over the bundles; "
                "mean and one-sided sign test (ours > LoRA) over those rules, zeros dropped; a rule left out of any "
                "bundle is left out here",
        "n_rules": len(pooled), "wins": wins, "losses": losses, "ties": len(pooled) - n, "p_one_sided": rnd(p, 6),
        "mean_difference": rnd(S.mean(list(pooled.values()))), "per_rule_mean_d": {k: rnd(v) for k, v in sorted(pooled.items())},
        "rules_left_out": sorted(miss),
        "general_kept_mean_over_bundles": {s: rnd(S.mean([g for g in v if g is not None])) for s, v in gen.items()}}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir")
    ap.add_argument("--config")                                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--read-runs", default="", help="pooled reading over these finished runs of this tool (no GPU)")
    ap.add_argument("--ours-scale-run", default="", help="the regmean_check --scale run (one bundle) compared with")
    ap.add_argument("--bundle-seed", type=int, default=None, help="the bundle of --ours-scale-run when it holds several")
    ap.add_argument("--lora-runs", default="", help="comma-separated run ids whose lora_ours_ref sessions are the adapters")
    ap.add_argument("--expect-commits", default="3c2af4b", help="commit prefixes of the LoRA runs (code/lora_3c2af4b)")
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--lora-accum", type=int, default=2)
    ap.add_argument("--min-rules", type=int, default=13)
    ap.add_argument("--smoke-rules", default=SMOKE_RULES_DEFAULT, help="--smoke: task:episode:seed rule keys")
    ap.add_argument("--per-rule", type=int, default=24)
    ap.add_argument("--answer-tokens", type=int, default=48)
    ap.add_argument("--control-tokens", type=int, default=None, help="default opt.neg_answer_tokens (the scale run: 32)")
    ap.add_argument("--ctrl-per-rule", type=int, default=32)
    ap.add_argument("--pool-controls", type=int, default=64)
    ap.add_argument("--act-batch-tokens", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--max-cache-gib", type=float, default=8.0, help="refuse when one layer's four cached inputs exceed this")
    ap.add_argument("--dense-solo", action="store_true", help="dev check of the dense write path on each solo adapter")
    ap.add_argument("--gpu-cap-gib", type=float, default=30.0, help="per-process CUDA cap after the sessions are built")
    args = ap.parse_args([x for x in sys.argv[1:] if x != "--"])
    if args.read_runs:
        return read_runs_main([r.strip() for r in args.read_runs.split(",") if r.strip()])
    if not args.run_dir or not args.ours_scale_run or not args.lora_runs:
        sys.exit("refused: --run-dir, --ours-scale-run and --lora-runs are required")
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    out = S.project_path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "lora_regmean.json").exists() and not resume:
        sys.exit(f"refused: {out}/lora_regmean.json exists; use --resume or a new run folder")
    if smoke:
        args.per_rule, args.ctrl_per_rule, args.pool_controls = min(args.per_rule, 6), min(args.ctrl_per_rule, 6), min(args.pool_controls, 8)
        args.dense_solo = True
    expect = [c.strip() for c in args.expect_commits.split(",") if c.strip()]
    ours_json, bundle, ours_rules, ours_rows, bundle_order = load_ours_scale(args.ours_scale_run, args.bundle_seed)
    ours_args = ours_json.get("args") or {}
    o_rules_q, o_ctrl_q, o_ctrl_ans, o_ans_err = load_ours_answers(args.ours_scale_run)
    sel, skipped = LM.load_lora_sessions([r.strip() for r in args.lora_runs.split(",") if r.strip()], ours_rules,
                                         args.lora_lr, args.lora_accum, expect)
    missing = sorted(set(ours_rules) - {s["rule"] for s in sel})
    if smoke:
        want = [k.strip() for k in args.smoke_rules.split(",") if k.strip()]
        bad = [k for k in want if k not in ours_rules]
        if bad:
            sys.exit(f"refused: --smoke-rules {bad} are not rules of the bundle")
        sel = [s for s in sel if s["rule"] in want]
        if len(sel) != len(want):
            sys.exit(f"refused: --smoke-rules without a usable adapter: {sorted(set(want) - {s['rule'] for s in sel})}")
    if not sel or (not smoke and len(sel) < args.min_rules):
        sys.exit(f"refused: {len(sel)} usable adapters (--min-rules {args.min_rules}); missing rules {missing}; skipped "
                 f"{json.dumps([(x['entry'], x['reason']) for x in skipped], ensure_ascii=False)[:2000]}")
    for s in sel:                                                      # the rank-1 session of the same rule (data source)
        r1 = ours_rules[s["rule"]]
        p, r = LR.rank1_record(r1)
        if (r.get("task"), int(r.get("episode")), int(r.get("seed")), r.get("episode_id")) != \
                (s["task"], int(s["episode"]), int(s["seed"]), s["episode_id"]):
            sys.exit(f"refused: rank-1 session {p} is not rule {s['rule']}")
        s.update(r1_session_id=r1["session_id"], r1_path=str(p), r1_result=r, r1_arm=r1.get("arm"))
    # the scale run's union order (task, episode, rank-1 session id): the data draws and the pool follow it
    sel.sort(key=lambda s: (str(s["task"]), int(s["episode"]), s["r1_session_id"]))
    n = len(sel)
    log(f"{n} adapters ({'smoke' if smoke else 'main'}); ours {args.ours_scale_run} bundle seed {bundle.get('seed')} "
        f"(N {bundle.get('N')}); missing rules {missing}; RegMean ridge {RIDGE} on the 238 LoRA modules")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget, oc = dict(tcfg["budget"]), tcfg["opt"]
    control_tokens = args.control_tokens or int(oc["neg_answer_tokens"])
    here_args = {"per_rule": args.per_rule, "ctrl_per_rule": args.ctrl_per_rule, "pool_controls": args.pool_controls,
                 "answer_tokens": args.answer_tokens, "control_tokens": control_tokens, "answers": "expert",
                 "gram_weight": "mean", "ctrl_weight": 1.0}
    arg_diff = {k: {"here": v, "ours": ours_args.get(k, OURS_ARG_DEFAULTS.get(k))} for k, v in here_args.items()
                if ours_args.get(k, OURS_ARG_DEFAULTS.get(k)) != v}
    planned = 2 * n + n * (2 + int(args.dense_solo)) + 1 + 34 + n
    prog.update(stage="load", n=planned, k=0, errors=0, last_progress_at=C.now_kst())
    models = S.EvalModels(prog, W)
    ev = models.ev
    LM.DENSE.bind(ev)
    dev = ev.nt.device
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    for s in sel:
        s["weights"] = {k: (a.to(dev), b.to(dev)) for k, (a, b) in s["weights"].items()}
    memory = {"after_load": R.mem_now()}
    n_params = int(sum(p.numel() for p in ev.nt.model.parameters()))
    log(f"evaluation target on {device} ({n_params} parameters); adapters on the GPU; max_memory_allocated "
        f"{memory['after_load']} GiB")
    k_done, errors, warnings = 0, 0, []
    if o_ans_err:
        warnings.append(f"{args.ours_scale_run}/answers.jsonl: {o_ans_err} (the question comparison cannot be made)")

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    dev_path, test_path, ans_path, gans_path = (out / "dev_rows.jsonl", out / "test_rows.jsonl", out / "test_answers.jsonl",
                                                out / "answers.jsonl")
    for p in (dev_path, test_path, ans_path, gans_path):
        p.unlink(missing_ok=True)

    # ---- per rule: the session, the solo dev evaluation (reproduction of dev_reward_final) -- as lora_regmean_check
    usable = []
    for s in sel:
        tag = s["session_id"]
        try:
            fam = s["task"]
            ref = {"source": A.source_of(fam), "family": fam, "split": s["split"], "episode_seed": int(s["episode"])}
            t0 = time.time()
            task = T.make_task(ref, tcfg["items"])
            if task.task_id != s["episode_id"]:
                raise RuntimeError(f"rebuilt task_id {task.task_id} != recorded episode_id {s['episode_id']}")
            sess = LM.MergeSession(models, tcfg, task, int(s["seed"]), budget, log=lambda m, tag=tag: log(f"[{tag}] {m}"))
            s["seconds_base"] = round(time.time() - t0, 2)
            tick(f"base {tag}")
            t1 = time.time()
            solo_out, r = sess.dev_eval(LM.solo_entry(s))
            s["seconds_solo"] = round(time.time() - t1, 2)
            s.update(sess=sess, task_ref=ref, solo_out=solo_out, solo=S.metrics(r),
                     reproduction=S.compare_recorded(s["result"], r))
            rep = s["reproduction"]
            log(f"{tag}: solo dev {S.rnd(r['reward'])} (recorded {S.rnd(s['dev_reward_final'])}"
                f"{'' if rep['match'] else ', differs: ' + ','.join(rep['differences'])})")
            if not rep["match"]:
                warnings.append(f"{tag}: solo dev differs from the record ({sorted(rep['differences'])}; edits.npz is float16)")
            usable.append(s)
            tick(f"solo {tag}")
        except Exception as ex:                                        # noqa: BLE001
            errors += 1
            tb = traceback.format_exc()
            log(f"{tag} FAILED: {type(ex).__name__}: {ex}\n{tb[-1500:]}")
            skipped.append({"entry": s["entry"], "session_id": tag, "reason": f"rebuild/solo failed: {type(ex).__name__}: {ex}",
                            "traceback": tb[-3000:]})
            models.cache.clear()
    if len(usable) < n:
        sys.exit(f"refused after the rebuild: {n - len(usable)} rules failed ({[x.get('session_id') for x in skipped]})")
    inc = list(usable)
    adapters = {s["rule"]: {"weights": s["weights"], "scale": s["scale"]} for s in inc}
    rank = int(next(iter(inc[0]["weights"].values()))[0].shape[0])
    if args.gpu_cap_gib and torch.cuda.is_available():
        frac = min(0.5, args.gpu_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(frac, 0)          # after the sessions (as regmean_check --scale)
        log(f"[gpu cap] --gpu-cap-gib {args.gpu_cap_gib}: per-process fraction {frac:.3f}")
    memory["after_solo"] = R.mem_now()

    rows_dev, rows_test, gram_rec, data_rec, same_input, items_check = [], [], {}, {}, {}, {}
    t_dev = t_data = t_gram = t_test = 0.0
    seq_rec, n_rows, pool_rec, cache_gib, ctrl_rec, flops_rec = {}, 0, {}, None, {}, {}
    kinds = {s["rule"]: R.kind5(s["task"]) for s in inc}
    b_seq = ((bundle.get("regmean") or {}).get("sequences") or {}).get("by_group") or {}
    b_pool = ((bundle.get("regmean") or {}).get("pool_controls") or {}).get("sha256")

    def sess_record(s):
        keep = ("entry", "path", "session_id", "run_id", "git_commit", "source_gpu_type", "rule", "task", "task_source",
                "split", "episode", "seed", "episode_id", "dev_reward_final", "test_reward", "test_target_success",
                "test_control_kept", "scale", "step", "k", "lr", "accum", "edits_npz_sha256", "cost", "task_ref",
                "reproduction", "test_reproduction", "seconds_base", "seconds_solo", "seconds_solo_test", "r1_session_id",
                "r1_path", "r1_arm")
        d = {k: s.get(k) for k in keep}
        d["kind"] = kinds[s["rule"]]
        d["solo_dev"] = {k: (S.rnd(v) if k != "by_group" else v) for k, v in (s.get("solo") or {}).items()}
        d["data"] = data_rec.get(s["rule"])
        d["sequences"] = seq_rec.get(s["rule"])
        d["test_items"] = items_check.get(s["rule"])
        return d

    def dev_summaries():
        names = []
        for x in rows_dev:
            if x["variant"] not in names:
                names.append(x["variant"])
        return {v: S.summarize_rows([x for x in rows_dev if x["variant"] == v and "error" not in x]) for v in names
                if any(x["variant"] == v and "error" not in x for x in rows_dev)}

    def test_summaries():
        names = []
        for x in rows_test:
            if x["variant"] not in names:
                names.append(x["variant"])
        return {v: R.summarize_test([x for x in rows_test if x["variant"] == v and "error" not in x]) for v in names
                if any(x["variant"] == v and "error" not in x for x in rows_test)}

    def data_match():
        bad_q = [r for r, d in data_rec.items() if not d.get("questions_as_ours")]
        bad_n = [r for r, d in data_rec.items() if not d.get("rows_as_ours")]
        pool_ok = pool_rec.get("sha256") is not None and pool_rec.get("sha256") == b_pool
        ctrl_ok = bool(ctrl_rec.get("questions_as_ours")) and bool(ctrl_rec.get("rows_as_ours"))
        ok = bool(data_rec) and not bad_q and not bad_n and pool_ok and ctrl_ok and not arg_diff and not o_ans_err
        return {"rules_questions_differ": bad_q, "rules_rows_differ": bad_n, "pool_match": pool_ok, "controls": ctrl_rec,
                "args_differ": arg_diff, "answers_file_error": o_ans_err, "gram": "float64 here; the scale run used "
                f"{(bundle.get('regmean') or {}).get('gram_mode')} (float32 blocks summed in float64)", "match": ok}

    def reading():
        mine = {x["rule"]: x for x in rows_test if x["variant"] == VARIANT and "error" not in x}
        if not mine:
            return None
        rules_here = [k for k in bundle_order if k in {s["rule"] for s in inc}]
        o_map = ours_rows.get(OURS_VARIANT, {})
        left_items = [k for k in rules_here if not (items_check.get(k) or {}).get("match")]
        cmp_rules = [k for k in rules_here if k not in left_items]
        ours = {k: (o_map.get(k) or {}).get("retention_test") for k in cmp_rules}
        lora = {k: (mine.get(k) or {}).get("retention_test") for k in cmp_rules if k in mine}
        st = LM.sign_test_keyed(ours, lora)
        per_rule = []
        for k in rules_here:
            o, m = o_map.get(k) or {}, mine.get(k) or {}
            d = None
            if k in cmp_rules and o.get("retention_test") is not None and m.get("retention_test") is not None:
                d = o["retention_test"] - m["retention_test"]
            per_rule.append({"rule": k, "kind": kinds[k], "ours_session_id": ours_rules[k]["session_id"],
                             "ours_arm": ours_rules[k].get("arm"), "ours_retention": o.get("retention_test"),
                             "lora_retention": m.get("retention_test"), "d": rnd(d),
                             "ours_test": o.get("test_reward"), "ours_solo_test_recorded": (o.get("solo") or {}).get("test_reward"),
                             "lora_test": m.get("test_reward"), "lora_solo_test": (m.get("solo") or {}).get("test_reward"),
                             "ours_general_kept": o.get("general_kept"), "lora_general_kept": m.get("general_kept"),
                             "test_items_match": (items_check.get(k) or {}).get("match"),
                             "left_out": None if d is not None else ("test items differ" if k in left_items else
                                                                     "solo test 0 (retention undefined) or not graded")})
        gk = {"ours": rnd(S.mean([(o_map.get(k) or {}).get("general_kept") for k in rules_here])),
              "lora": rnd(S.mean([(mine.get(k) or {}).get("general_kept") for k in rules_here if k in mine]))}
        side = {}
        sl = bundle.get("selection") or {}
        lora_rm = {k: (mine.get(k) or {}).get("retention_test") for k in cmp_rules if k in mine}
        for role, nm in (("solo", "solo"), ("prompt", "prompt"), ("ta_chosen", sl.get("ta")), ("ties_chosen", sl.get("ties"))):
            m = ours_rows.get(nm) or {} if nm else {}
            if not m:
                continue
            other = {k: (m.get(k) or {}).get("retention_test") for k in cmp_rules if k in m}
            side[role] = {"variant": nm, "retention_test_mean": rnd(S.mean([(m.get(k) or {}).get("retention_test")
                                                                            for k in rules_here if k in m])),
                          "general_kept_mean": rnd(S.mean([(m.get(k) or {}).get("general_kept") for k in rules_here if k in m])),
                          "lora_regmean_minus_this": LM.sign_test_keyed(lora_rm, other)}
        dm = data_match()
        return {"variant": VARIANT, "ours_variant": OURS_VARIANT, "bundle_seed": bundle.get("seed"),
                "n_rules": len(rules_here), "n_compared": st["n_rules_compared"],
                "ours_minus_lora_regmean": st, "per_rule": per_rule,
                "retention_test_mean": {"ours": rnd(S.mean([(o_map.get(k) or {}).get("retention_test") for k in rules_here])),
                                        "lora": rnd(S.mean([(mine.get(k) or {}).get("retention_test") for k in rules_here
                                                            if k in mine]))},
                "by_kind": {"ours": kind_means({k: (o_map.get(k) or {}).get("retention_test") for k in rules_here},
                                               rules_here, kinds),
                            "lora": kind_means({k: (mine.get(k) or {}).get("retention_test") for k in rules_here},
                                               rules_here, kinds)},
                "general_kept": gk, "general_kept_below_0.97": {s: (v is not None and v < GENERAL_FLAG) for s, v in gk.items()},
                "rules_left_out_test_items": left_items, "inputs_as_ours": dm, "side_by_side_ours_bundle": side,
                "rule": "12-04 01:10 registration: d = ours (the bundle's regmean_ridge0.01 retention_test, recorded solo "
                        "denominator) - LoRA RegMean retention_test (solo LoRA test regraded here) per rule; rules with a "
                        "zero solo test on either side or with different test items left out; mean and one-sided sign test "
                        "(ours > LoRA), zeros dropped. A comparison arm: no pass mark. Pooled over bundles: --read-runs.",
                "smoke": smoke}

    def write_out(partial):
        mem = R.mem_now()
        w = list(warnings)
        if mem is not None and mem > MEMORY_TARGET_GIB:
            w.append(f"max_memory_allocated {mem} GiB > {MEMORY_TARGET_GIB}")
        total = time.time() - t_start
        st = prog.state
        tok = int(st.get("target_tokens_in") or 0) + int(st.get("target_tokens_out") or 0)
        fl = dict(flops_rec)
        fl.update(target_params=n_params, target_tokens_in=int(st.get("target_tokens_in") or 0),
                  target_tokens_out=int(st.get("target_tokens_out") or 0), target_forward_flops=2 * n_params * tok)
        fl["total"] = fl["target_forward_flops"] + int(fl.get("gram_flops") or 0) + int(fl.get("rhs_flops") or 0) + \
            int(fl.get("solve_flops") or 0)
        fl["formula"] = ("target_forward = 2 x parameters x (target tokens in + out; the progress counter, capture forwards "
                         "counted as stack_check does); gram = sum over 34 layers x 4 inputs of 2 rows d^2; rhs = per "
                         "layer, module and rule 4 rows_rule d_in r + 2 d_in r d_out; solve = per input d^3/3 (Cholesky) "
                         "+ per module 2 d_in^2 d_out (cholesky_solve)")
        rec = {"tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "partial": partial, "device": device,
               "script_sha256": C.sha256_file(Path(__file__).resolve()),
               "args": {k: getattr(args, k) for k in vars(args)} | {"smoke": smoke, "resume": resume, "ridge": RIDGE,
                                                                    "control_tokens_used": control_tokens},
               "design": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md 12-03 16:48 (LoRA + RegMean 비교 팔) and "
                         "12-04 01:10 (도구 확장과 학습 설정); RegMean as 12-03 15:36",
               "method": "per LoRA module (238 = 34 layers x q/k/v/o/gate/up/down): G = sum_g w_g X_g^T X_g (float64, w_g = "
                         "1/rows, one group per rule in the bundle order + 1 control group with Delta 0; X = the module input "
                         "of the original model, teacher-forced on question + answer, every position); Delta*^T = (G + 0.01 "
                         "tr(G)/d_in I)^-1 sum_i w_i X_i^T X_i (s B_i A_i)^T (float64 Cholesky); Delta* kept in CPU memory "
                         "(float32) and installed as W = bf16(W0 + Delta*) one module at a time. Questions: regmean_check."
                         "select_data on the rank-1 sessions in the scale run's union order; answers: rule i's LoRA expert, "
                         "controls the original model.",
               "ours_scale_run": args.ours_scale_run,
               "bundle": {"seed": bundle.get("seed"), "N": bundle.get("N"), "order_rules": bundle_order,
                          "order_session_ids": list(bundle.get("order") or []), "kinds": bundle.get("kinds")},
               "n_rules": len(inc), "rules": [s["rule"] for s in inc], "missing_rules": missing,
               "sessions": [sess_record(s) for s in inc], "skipped": [{k: v for k, v in x.items() if k != "result"} for x in skipped],
               "training_cost_gpu_hours": {"sum_gpu_hours_target": rnd(sum((s["cost"].get("gpu_hours_target") or 0.0) for s in inc), 4),
                                           "sum_gpu_hours_arm": rnd(sum((s["cost"].get("gpu_hours_arm") or 0.0) for s in inc), 4)},
               "reproduction": {"dev_n_match": sum(1 for s in inc if (s.get("reproduction") or {}).get("match")),
                                "test_n_match": sum(1 for s in inc if (s.get("test_reproduction") or {}).get("match")),
                                "note": "edits.npz stores A, B in float16; the sessions graded float32 adapters"},
               "inputs_as_ours": data_match(), "pool_controls": pool_rec,
               "sequences": {"by_group": seq_rec, "rows_total": n_rows, "cache_gib_per_layer": cache_gib},
               "test_items_as_ours": {"all_match": bool(items_check) and all(x.get("match") for x in items_check.values()),
                                      "by_rule": items_check},
               "same_input_check": same_input, "gram_by_layer": gram_rec,
               "dev_summary_by_variant": dev_summaries(), "test_summary_by_variant": test_summaries(), "reading": reading(),
               "not_done": ["MMLU / WikiText general ability", "RegMean answers by the rank-1 expert (the LoRA expert answers here)",
                            "LoRA on v9vf2 / v9g40 data for the 6 rules whose rank-1 session is not v9_auto"],
               "dev_rows": rows_dev, "test_rows": rows_test, "errors": errors, "warnings": w, "flops": fl,
               "max_memory_allocated_gib": mem, "memory_by_phase_gib": memory,
               "timing_s": {"dev_grading": round(t_dev, 1), "data_and_answers": round(t_data, 1),
                            "capture_grams_solves": round(t_gram, 1), "test_grading": round(t_test, 1), "total": round(total, 1)},
               "gpu_hours": round(total / 3600, 4)}
        C.write_json(out / "lora_regmean.json", rec)
        if not partial:
            C.write_json(out / "result.json", rec)

    write_out(True)

    def grade_dev(variant, stack_of):
        nonlocal errors
        for pos, s in enumerate(inc):
            t1 = time.time()
            try:
                o, r = s["sess"].dev_eval(stack_of(s))
                row = {"variant": variant, "rule": s["rule"],
                       **S.make_row(0, n, pos, s, S.metrics(r), s["solo"], s["solo_out"], o, time.time() - t1,
                                    s["dev_reward_final"])}
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                row = {"variant": variant, "rule": s["rule"], "position": pos, "session_id": s["session_id"],
                       "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                log(f"dev {variant} {s['session_id']} FAILED: {row['error']}")
            rows_dev.append(row)
            S.append_jsonl(dev_path, row)
            tick(f"dev {variant} {s['task']}:{s['episode']}")
        rs = [x for x in rows_dev if x["variant"] == variant and "error" not in x]
        if rs:
            sm = S.summarize_rows(rs)
            log(f"dev {variant}: retention {sm['retention_dev_mean']} (min {sm['retention_dev_min']}), dev {sm['dev_mean']} vs "
                f"solo {sm['solo_dev_mean']}, general kept {sm['general_kept_mean']}; {R.mem_now()} GiB")

    # ---- the dense write path on each solo adapter (one dense at a time; s B A formed on the GPU as
    # lora_merge_check.solo_dense, then kept in CPU memory like the merge, so the check uses the same install path)
    if args.dense_solo:
        t0 = time.time()
        held = {}

        @torch.no_grad()
        def solo_dense_cpu(s):
            return {key: (s["scale"] * (Bm.to(dev, torch.float32) @ Am.to(dev, torch.float32))).to("cpu")
                    for key, (Am, Bm) in s["weights"].items()}

        def ds_stack(s):
            held.clear()
            held["d"] = solo_dense_cpu(s)
            return [{"edit_id": f"{s['session_id']}#dense", "k": None, "dense": held["d"], "scale": 1.0}]
        grade_dev("lora_solo_dense", ds_stack)
        held.clear()
        LM.DENSE.clear()
        torch.cuda.empty_cache()
        t_dev += time.time() - t0
        write_out(True)

    # ---- data (the scale run's questions) and the answers; compared with its answers.jsonl and result.json
    t0 = time.time()
    proxies = [{"session_id": s["r1_session_id"], "result": s["r1_result"], "sess": s["sess"]} for s in inc]
    key, pool_q, pool_rec = R.select_data(proxies, args, oc)
    for s, px in zip(inc, proxies):
        d = dict(px["data"])
        here_q = [q[:200] for q in px["train_q"]]
        ours_q = (o_rules_q or {}).get(s["r1_session_id"])
        ours_n = (b_seq.get(s["r1_session_id"]) or {}).get("n")
        d.update(questions_as_ours=(ours_q is not None and ours_q == here_q), n_ours=len(ours_q) if ours_q is not None else None,
                 rows_as_ours=(ours_n == len(px["train_q"])), n_rows_ours_record=ours_n)
        data_rec[s["rule"]] = d
    cq = R.K.dedupe([q for px in proxies for q in px["ctrl_q"]] + pool_q, key)
    ours_cn = (b_seq.get("controls") or {}).get("n")
    ctrl_rec = {"n_here": len(cq), "n_ours": len(o_ctrl_q) if o_ctrl_q is not None else None, "n_ours_record": ours_cn,
                "questions_as_ours": o_ctrl_q is not None and o_ctrl_q == [q[:200] for q in cq],
                "rows_as_ours": ours_cn == len(cq), "sha256_here": W.controls_sha256(cq)}
    seqs, seq_rec, n_rows = LR.build_sequences(ev, inc, proxies, pool_q, key, args, control_tokens, tcfg["eval"]["dev_batch"],
                                               gans_path)
    if o_ctrl_ans is not None and ctrl_rec["questions_as_ours"]:      # informational: the original model's control answers
        here_ans = None
        with open(gans_path) as f:
            for line in f:
                x = json.loads(line)
                if x.get("kind") == "control":
                    here_ans = [a.get("answer") for a in x.get("answers") or []]
        if here_ans is not None:
            ctrl_rec["control_answers_same_as_ours"] = sum(1 for a, b in zip(here_ans, o_ctrl_ans) if a == b)
    t_data = time.time() - t0
    dm = data_match()
    log(f"data: {n_rows} rows; as {args.ours_scale_run}: questions differ for {dm['rules_questions_differ']}, rows differ for "
        f"{dm['rules_rows_differ']}, pool {'match' if dm['pool_match'] else 'differs'}, controls "
        f"{'match' if ctrl_rec['questions_as_ours'] else 'differ'} ({ctrl_rec.get('control_answers_same_as_ours')} of "
        f"{len(cq)} control answers equal), args {'same' if not arg_diff else arg_diff}")
    if not dm["match"] and not smoke:
        warnings.append(f"inputs differ from {args.ours_scale_run}: {json.dumps(dm, ensure_ascii=False)[:800]}")
    tick("answers")
    memory["after_answers"] = R.mem_now()
    write_out(True)

    # ---- per layer: capture the four inputs once, Gram per input, solve its modules; Delta* moved to CPU memory
    widths = {"attn_in": int(ev.layers[0].self_attn.q_proj.weight.shape[1]),
              "o_in": int(ev.layers[0].self_attn.o_proj.weight.shape[1]),
              "mlp_in": int(ev.layers[0].mlp.gate_proj.weight.shape[1]),
              "down_in": int(ev.layers[0].mlp.down_proj.weight.shape[1])}
    cache_gib = round(n_rows * sum(widths.values()) * 2 / 2**30, 3)
    if cache_gib > args.max_cache_gib:
        errors += 1
        warnings.append(f"one layer's cached inputs need {cache_gib:.2f} GiB > --max-cache-gib {args.max_cache_gib}: refused")
        log(warnings[-1])
        write_out(False)
        return 1
    mods = {(name, l): mod for name, l, mod in BL.lora_modules(ev.layers)}
    n_layers = len(ev.layers)
    pad = ev.nt.tokenizer.pad_token_id
    pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
    batches = R.act_batches(seqs, args.act_batch_tokens)
    by_rule = {s["rule"] for s in inc}

    def rows_of(xs):
        return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
            torch.zeros(0, dtype=torch.long, device=dev)

    groups = []
    for k in [k for k in bundle_order if k in by_rule]:                # the bundle's order
        r = rows_of([x for x in seqs if x["group"] == k])
        groups.append({"name": k, "rule": k, "rows": r, "w": 1.0 / max(1, r.numel())})
    cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (by_rule | {"pool"})])
    groups.append({"name": "controls", "rule": None, "rows": cr, "w": 1.0 / max(1, cr.numel())})
    gram_rec["group_order"] = [g["name"] for g in groups]
    gram_rec["rows_by_group"] = {g["name"]: int(g["rows"].numel()) for g in groups}
    gram_rec["by_layer"] = {}
    rows_all = sum(int(g["rows"].numel()) for g in groups)
    rows_rule = sum(int(g["rows"].numel()) for g in groups if g["rule"] is not None)
    D = {}
    t0 = time.time()
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
    Hs = None
    try:
        inc[0]["sess"]._ev_weights([])                                 # original weights, no hook
        if BL._HOOKS["ev"] or LM.DENSE.on is not None:
            raise RuntimeError("the evaluation target is not at its original weights before the capture")
        torch.backends.cuda.matmul.allow_tf32 = False                  # the Gram and the solve (528cbc1's), restored after
        torch.set_float32_matmul_precision("highest")
        Hs = {name: torch.empty(n_rows, widths[name], dtype=torch.bfloat16, device=dev) for name, _, _ in LR.INPUTS}
        for l in range(n_layers):
            tl = time.time()
            ntok, same = LR.capture4(ev, {nm: mods[(nm, l)] for nm in BL.TARGETS}, seqs, batches, Hs, pad)
            models._count(int(round(ntok * (l + 1) / n_layers)), 0)
            same_input[str(l)] = same
            lrec = {}
            for name, _, ms in LR.INPUTS:
                Dl, rec = LR.solve_input(Hs[name], groups, ms, l, adapters, args.chunk)
                for kk, v in Dl.items():
                    D[kk] = v.to("cpu")
                lrec[name] = rec
                del Dl
            gram_rec["by_layer"][str(l)] = lrec
            torch.cuda.empty_cache()
            if l in (0, n_layers - 1) or l % 8 == 0:
                log(f"layer {l}: {time.time() - tl:.1f} s; " + "; ".join(
                    f"{nm} tr/d {r['trace_over_d']} jitter {r['jitter']:.2e}" for nm, r in lrec.items()) +
                    f"; inputs {same}; max_memory_allocated {R.mem_now()} GiB")
            tick(f"layer {l}")
    except Exception as ex:                                            # noqa: BLE001  (recorded; nothing is graded)
        errors += 1
        warnings.append(f"capture / Gram / solve failed: {type(ex).__name__}: {ex}")
        log(f"capture / Gram / solve FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-2000:]}")
        t_gram = time.time() - t0
        write_out(False)
        return 1
    finally:
        del Hs
        torch.backends.cuda.matmul.allow_tf32 = tf32[0]
        torch.set_float32_matmul_precision(tf32[1])
        torch.cuda.empty_cache()
    t_gram = time.time() - t0
    jit = [r["jitter"] for lr in gram_rec["by_layer"].values() for r in lr.values()]
    gram_rec["n_modules_solved"] = len(D)
    gram_rec["n_inputs_with_jitter"] = sum(1 for j in jit if j > 0)
    if len(D) != len(mods):
        errors += 1
        warnings.append(f"{len(D)} merged modules != {len(mods)} LoRA modules")
    out_dim = {nm: int(mods[(nm, 0)].weight.shape[0]) for nm in BL.TARGETS}
    in_dim = {nm: int(mods[(nm, 0)].weight.shape[1]) for nm in BL.TARGETS}
    n_rule_groups = sum(1 for g in groups if g["rule"] is not None)
    flops_rec.update(
        gram_flops=n_layers * sum(2 * rows_all * widths[name] ** 2 for name, _, _ in LR.INPUTS),
        rhs_flops=n_layers * sum(4 * rows_rule * in_dim[m] * rank + n_rule_groups * 2 * in_dim[m] * rank * out_dim[m]
                                 for m in BL.TARGETS),
        solve_flops=n_layers * (sum(widths[name] ** 3 // 3 for name, _, _ in LR.INPUTS) +
                                sum(2 * in_dim[m] ** 2 * out_dim[m] for m in BL.TARGETS)),
        rows_all=rows_all, rows_rule=rows_rule, lora_rank=rank)
    memory["after_grams"] = R.mem_now()
    log(f"RegMean: {len(D)} modules solved in {t_gram:.0f} s, {gram_rec['n_inputs_with_jitter']} inputs needed jitter; "
        f"Delta* in CPU memory; max_memory_allocated {memory['after_grams']} GiB")
    write_out(True)

    stack = [{"edit_id": f"{VARIANT}:N{n}", "k": None, "dense": D, "scale": 1.0}]
    t0 = time.time()
    grade_dev(VARIANT, lambda s: stack)
    t_dev += time.time() - t0
    memory["after_dev"] = R.mem_now()
    write_out(True)

    # ---- test phase: solo (denominator; compared with the record), then the merge; test items compared with ours
    t0 = time.time()
    dev_by = {(x["variant"], x["session_id"]): x for x in rows_dev if "error" not in x}
    o_map = ours_rows.get(OURS_VARIANT, {})
    for variant in ("lora_solo", VARIANT):
        for pos, s in enumerate(inc):
            t1 = time.time()
            try:
                if variant == "lora_solo":
                    t = R.test_eval(s["sess"], LM.solo_entry(s))
                    s["solo_test_m"] = R.test_metrics(t)
                    s["seconds_solo_test"] = round(time.time() - t1, 2)
                    s["test_reproduction"] = R.compare_test(s["result"], t)
                    rep = s["test_reproduction"]
                    log(f"{s['session_id']}: solo test {S.rnd(t['test_reward'])} (recorded {S.rnd(s.get('test_reward'))}"
                        f"{'' if rep['match'] else ', differs: ' + ','.join(rep['differences'])})")
                    if not rep["match"]:
                        warnings.append(f"{s['session_id']}: solo test differs from the record ({sorted(rep['differences'])})")
                    row = R.test_row("lora_solo", pos, s, t, time.time() - t1,
                                     {"dev_reward": s["solo"]["dev_reward"], "retention_dev": 1.0})
                else:
                    if s.get("solo_test_m") is None:
                        raise RuntimeError("no solo test grading for this rule")
                    t = R.test_eval(s["sess"], stack)
                    row = R.test_row(variant, pos, s, t, time.time() - t1, dev_by.get((variant, s["session_id"])))
                    here_k, ours_k = item_key(row), item_key(o_map.get(s["rule"]) or {})
                    items_check[s["rule"]] = {"match": here_k == ours_k, "here": here_k, "ours": ours_k}
                    if here_k != ours_k:
                        warnings.append(f"{s['rule']}: test items differ from the bundle's ({here_k} vs {ours_k})")
                row["rule"] = s["rule"]
                S.append_jsonl(ans_path, {"variant": variant, "session_id": s["session_id"], "rule": s["rule"],
                                          "example_outputs": t.get("example_outputs"),
                                          "test_target_outputs": t.get("test_target_outputs")})
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                row = {"variant": variant, "rule": s["rule"], "position": pos, "session_id": s["session_id"],
                       "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                log(f"test {variant} {s['session_id']} FAILED: {row['error']}")
            rows_test.append(row)
            S.append_jsonl(test_path, row)
            tick(f"test {variant} {s['task']}:{s['episode']}")
        rs = [x for x in rows_test if x["variant"] == variant and "error" not in x]
        if rs:
            sm = R.summarize_test(rs)
            log(f"test {variant}: retention {sm['retention_test_mean']} (by kind "
                f"{json.dumps({k: v['retention_test_mean'] for k, v in sm['retention_by_kind'].items()})}), test "
                f"{sm['test_mean']} vs solo {sm['solo_test_mean']}, general kept {sm['general_kept_mean']} "
                f"(solo {sm['solo_general_kept_mean']}), KL {sm['control_next_token_kl_mean']}")
        t_test = time.time() - t0
        write_out(True)

    for s in inc:
        s["sess"]._ev_weights([])
    restored = LM.DENSE.restored() and all(torch.equal(m.weight.data, w0) for m, w0 in zip(ev.down, ev.W0)) \
        and not BL._HOOKS["ev"]
    if not restored:
        warnings.append("restore check failed: weights differ from the original or LoRA hooks remain")
    memory["end"] = R.mem_now()
    write_out(False)
    rd = reading()
    if rd:
        st = rd["ours_minus_lora_regmean"]
        log(f"reading (bundle seed {rd['bundle_seed']}): retention ours {rd['retention_test_mean']['ours']} vs LoRA RegMean "
            f"{rd['retention_test_mean']['lora']}; ours - lora mean {st['mean_difference']} ({st['wins']}:{st['losses']}, "
            f"p {st['p_one_sided']}, {st['n_rules_compared']} rules); general kept {rd['general_kept']}; inputs as ours "
            f"{rd['inputs_as_ours']['match']}; left out (items) {rd['rules_left_out_test_items']}")
        for x in rd["per_rule"]:
            log(f"  {x['rule']} ({x['kind']}): ours {x['ours_retention']} lora {x['lora_retention']} d {x['d']}"
                f"{' left out: ' + x['left_out'] if x['left_out'] else ''}")
    log(f"done: {len(rows_dev)} dev rows, {len(rows_test)} test rows, {errors} errors, restored {restored}, "
        f"max_memory_allocated {R.mem_now()} GiB, {time.time() - t_start:.0f} s")
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_target=round((time.time() - t_start) / 3600, 6))
    return 0 if errors == 0 and restored else 1


if __name__ == "__main__":
    sys.exit(main())
