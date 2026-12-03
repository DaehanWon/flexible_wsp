#!/usr/bin/env python3
"""1.1 LoRA + RegMean merge baseline (ledger kind check; no training in this job): merge the per-rule LoRA adapters of the
16 rules of 1.1_REGMEAN_test16 WITHOUT training by RegMean on every one of the 238 LoRA modules (34 layers x q/k/v/o/gate/
up/down), and grade the merge exactly as lora_merge_check graded its Task arithmetic / TIES merges.

Why (records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, 12-03 15:36 "사전 등록(결과 0개): LoRA에 RegMean을 쓴 합치기
기준선"). On the same 16 rules: rank-1 + RegMean 0.783 test retention, LoRA + Task arithmetic 0.393, LoRA + TIES 0.654.
Task arithmetic gives both edit shapes about the same (0.416 vs 0.393), so the rank-1 advantage may come from RegMean, not
from the edit shape. This job measures LoRA + RegMean with OUR RegMean (1.1_REGMEAN_check16, code 528cbc1) carried over
module by module; nothing is chosen on any item.

Code reuse (nothing copied that grades): lora_merge_check (loramerge_79aafa3, unchanged) for the adapters
(load_lora_sessions, load_ours), the session (MergeSession: hooks for an adapter, DENSE for a dense merge written in place as
bf16(W0 + D), restore check) and the reading helpers; regmean_check (unchanged) for the data selection (select_data, the
same draws as check16), act_batches, cholesky (the same jitter ladder), test_eval / test_row / summarize_test.

RegMean per module m (y = W x, W [out, in]; LoRA Delta_i = s B_i A_i, s = 2):
  data     regmean_check.select_data run on proxies of the RANK-1 sessions of the same rules (their result.json: the
           installed edit's training questions; the draw seeds use the rank-1 session id): --per-rule training questions per
           rule, --ctrl-per-rule recorded controls per rule, --pool-controls pool questions, dev/test copies dropped. The
           per-rule train / controls sha256 and the pool sha256 are compared with --check-run's record (1.1_REGMEAN_check16);
           any difference is written as "inputs differ from ours" and the pre-registered conclusion is then not written.
  answers  rule i's training questions answered greedily (cap --answer-tokens) by expert i = the original model with ONLY
           rule i's LoRA (hooks, MergeSession._ev_weights([solo])); the controls by the original model (cap --control-tokens).
  inputs   the original model (no hook, no dense write) teacher-forced on prompt + answer; every position. One forward per
           layer l captures the four distinct module inputs: attention input (q/k/v; k and v must receive the same tensor
           as q), o input, MLP input (gate/up; up must receive gate's tensor), down input; the forward stops at down_proj.
  Gram     per input and group g: w_g X_g^T X_g summed in float64 (TF32 off; 528cbc1's float64 mode), w_g = 1 / rows(g)
           (16 rule groups and one control group, the controls' Delta = 0).
  solve    Delta*^T = (G + lam I)^-1 sum_i G_i Delta_i^T, lam = 0.01 tr(G) / d_in (our ridge 0.01 form), float64
           Cholesky (regmean_check.cholesky: jitter ladder, recorded); sum_i G_i Delta_i^T = sum_i w_i (X_i^T (X_i A_i^T))
           (s B_i^T) (float32, no per-rule Gram is held).
  install  the 238 merged Delta* (float32 on the GPU) as one dense stack entry: W = bf16(W0 + Delta*) (lora_merge_check.Dense).

Variants graded: lora_solo (dev and test, the retention denominators, compared with the record), lora_solo_dense (dev only,
--dense-solo; on in --smoke: the dense write path on each solo adapter), lora_regmean_ridge0.01 (dev for reference, test).

Reading (pre-registered, computed, "reading"): per rule d = ours (--ours-run's --ours-variant retention_test) - LoRA RegMean
retention_test (rules without a solo test reward on either side dropped). One-sided sign test (ours > LoRA), zeros dropped.
  mean d >= +0.05 and p < 0.05        -> "rank1_merges_better" (같은 합치기에서도 rank-1 편집 꼴이 더 잘 합쳐진다)
  else mean d <= +0.05                -> "regmean_explains" (합치기 우위는 RegMean 덕이며 편집 꼴의 기여는 보이지 않는다)
  else                                -> "not_distinguished" (구별되지 않는다)
Beside it: the LoRA TA / TIES rows of --lmerge-runs (their dev-chosen variants) and ours' TA / TIES (--ours-run's selection),
each with its sign test against ours and against LoRA RegMean; absolute test scores; general controls kept.

Memory (Gemma 3 4B: hidden 2560, MLP 10240, q out 2048, k / v out 1024): one layer at a time. Cached inputs rows x 17,408
bfloat16 (~1.5 GB at check16's ~44k rows); float64 Gram + factor of the down input 2 x 0.84 GB; the merged Delta of all 238
modules in float32 on the GPU, 12.8 GB (the size of one LoRA TIES merge); W0 clones (bf16, 6.4 GB) at the first dense write.
Expected peak 31-34 GiB (1.1_LMERGE_main: 31.6 GiB with a TIES merge of the same size); MEMORY_TARGET_GIB 40.

Outputs (run folder): lora_regmean.json (partial while running), result.json (the same, at the end), dev_rows.jsonl,
test_rows.jsonl, test_answers.jsonl, answers.jsonl (expert and control answers used for the Grams).

Run: run.py --run-id 1.1_LREGMEAN_main --job 1.0/tools/lora_regmean_check.py --experiment 1.1_REGMEAN --kind check --
     --lora-runs 1.1_LORA_lr2e4,1.1_RANGE_lora_sfw1,1.1_RANGE_lora_sfw2,1.1_LMERGE_tr1,1.1_LMERGE_tr2,1.1_LMERGE_tr3,
     1.1_LMERGE_tr4 --ours-run 1.1_REGMEAN_test16 --check-run 1.1_REGMEAN_check16 --lmerge-runs 1.1_LMERGE_main --min-rules 16
--smoke: lora_merge_check's 2 rules (stack_check.smoke_pick), 6 questions / 6 controls / 8 pool controls per regmean_check's
smoke, --dense-solo on; the sha256 comparison is then expected to differ (fewer rules = other draws) and is only recorded.
"""
import argparse
import json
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

TOOL, VERSION = "lora_regmean_check", "lregmean-1"
RIDGE = 0.01                        # fixed before the run (our RegMean's primary); not an argument
VARIANT = "lora_regmean_ridge0.01"
MEMORY_TARGET_GIB = 40.0
CHECK_RUN_DEFAULT = "1.1_REGMEAN_check16"
LMERGE_RUNS_DEFAULT = "1.1_LMERGE_main"
READ_P, READ_MARGIN = 0.05, 0.05
SMOKE_RULES = 2
# the four distinct inputs of a decoder layer: (name, the module whose input is kept, the modules that read it)
INPUTS = (("attn_in", "q_proj", ("q_proj", "k_proj", "v_proj")), ("o_in", "o_proj", ("o_proj",)),
          ("mlp_in", "gate_proj", ("gate_proj", "up_proj")), ("down_in", "down_proj", ("down_proj",)))
SAME_INPUT = (("k_proj", "q_proj"), ("v_proj", "q_proj"), ("up_proj", "gate_proj"))


def log(msg):
    print(f"[lregmean {C.now_kst()}] {msg}", flush=True)


def rank1_record(r1):
    """the rank-1 session folder of a --ours-run session record and its result.json"""
    cands = []
    if r1.get("run_id") and r1.get("session_id"):
        cands.append(C.V / "runs" / r1["run_id"] / "sessions" / r1["session_id"])
    if r1.get("path"):
        cands.append(Path(r1["path"]))
    for p in cands:
        r = C.read_json(p / "result.json")
        if isinstance(r, dict):
            return p, r
    raise RuntimeError(f"rank-1 session {r1.get('session_id')}: no readable result.json in {[str(c) for c in cands]}")


def build_sequences(ev, inc, proxies, pool_q, key, a, control_tokens, batch, ans_path):
    """regmean_check.build_sequences with expert i = the original model + rule i's LoRA (hooks); controls by the original
    model. Groups are the LoRA rules' keys; control owners are the rules whose recorded controls hold the question."""
    tok = ev.nt.tokenizer

    def answer(s, qs, cap):
        sess = s["sess"] if s is not None else inc[0]["sess"]
        sess._ev_weights(LM.solo_entry(s) if s is not None else [])
        try:
            order = sorted(range(len(qs)), key=lambda i: len(qs[i]))
            texts = ev.generate([qs[i] for i in order], cap, batch) if qs else []
        finally:
            sess._ev_weights([])
        out = [""] * len(qs)
        for i, t in zip(order, texts):
            out[i] = t
        return out

    def seq(q, text, cap, group, owners):
        p = [int(t) for t in ev.nt._prompt_ids(q)]
        ans = list(tok(text, add_special_tokens=False)["input_ids"])[:cap]
        return {"group": group, "owners": set(owners), "q": q, "n_prompt": len(p), "n_answer": len(ans), "ids": p + ans}

    seqs, rec = [], {}
    for s, px in zip(inc, proxies):
        texts = answer(s, px["train_q"], a.answer_tokens)
        rows = [seq(q, t, a.answer_tokens, s["rule"], [s["rule"]]) for q, t in zip(px["train_q"], texts)]
        seqs += rows
        rec[s["rule"]] = {"n": len(rows), "answer_tokens_mean": S.rnd(S.mean([x["n_answer"] for x in rows]), 2),
                          "n_empty_answer": sum(1 for x in rows if not x["n_answer"]),
                          "n_at_cap": sum(1 for x in rows if x["n_answer"] >= a.answer_tokens),
                          "tokens": sum(len(x["ids"]) for x in rows)}
        S.append_jsonl(ans_path, {"kind": "rule", "answers_by": "lora_expert", "rule": s["rule"], "session_id": s["session_id"],
                                  "answers": [{"q": q[:200], "answer": t[:S.ANSWER_CHARS]} for q, t in zip(px["train_q"], texts)]})
    owners = {}
    cq = R.K.dedupe([q for px in proxies for q in px["ctrl_q"]] + pool_q, key)
    for s, px in zip(inc, proxies):
        for q in px["ctrl_q"]:
            owners.setdefault(key(q), set()).add(s["rule"])
    for q in pool_q:
        owners.setdefault(key(q), set()).add("pool")
    texts = answer(None, cq, control_tokens)
    crow = [seq(q, t, control_tokens, "controls", owners[key(q)]) for q, t in zip(cq, texts)]
    seqs += crow
    rec["controls"] = {"n": len(crow), "answer_tokens_mean": S.rnd(S.mean([x["n_answer"] for x in crow]), 2),
                       "n_empty_answer": sum(1 for x in crow if not x["n_answer"]), "tokens": sum(len(x["ids"]) for x in crow)}
    S.append_jsonl(ans_path, {"kind": "control", "answers": [{"q": q[:200], "answer": t[:S.ANSWER_CHARS]} for q, t in zip(cq, texts)]})
    off = 0
    for x in seqs:
        x["off"], x["n"] = off, len(x["ids"])
        off += x["n"]
    return seqs, rec, off


@torch.no_grad()
def capture4(ev, mods_l, seqs, batches, Hs, pad):
    """Hs[name][rows] = the input of the module INPUTS names at every position (original weights, right padding); one
    forward per batch, stopped at down_proj; k / v must see q's tensor and up gate's (checked per batch)"""
    box = {}

    def keep(nm):
        def pre(mod, args):
            box[nm] = args[0]
            if nm == "down_proj":
                raise R._Stop
        return pre

    hks = [mods_l[nm].register_forward_pre_hook(keep(nm)) for nm in BL.TARGETS]
    ntok, same = 0, {f"{a}=={b}": "same tensor" for a, b in SAME_INPUT}
    dev = next(iter(Hs.values())).device
    try:
        for b in batches:
            Tm = max(seqs[i]["n"] for i in b)
            x = torch.full((len(b), Tm), pad, dtype=torch.long, device=dev)
            for r, i in enumerate(b):
                x[r, :seqs[i]["n"]] = torch.tensor(seqs[i]["ids"], dtype=torch.long, device=dev)
            box.clear()
            try:
                ev.nt.model(input_ids=x, use_cache=False, logits_to_keep=1)
                raise RuntimeError("the capture hook on down_proj did not fire")
            except R._Stop:
                pass
            for a_, b_ in SAME_INPUT:
                if box[a_] is box[b_]:
                    continue
                if box[a_].shape == box[b_].shape and torch.equal(box[a_], box[b_]):
                    same[f"{a_}=={b_}"] = "equal values"
                    continue
                raise RuntimeError(f"{a_} does not receive {b_}'s input: the shared-input Gram would be wrong")
            for name, src, _ in INPUTS:
                h, H = box[src], Hs[name]
                for r, i in enumerate(b):
                    H[seqs[i]["off"]:seqs[i]["off"] + seqs[i]["n"]] = h[r, :seqs[i]["n"]]
            ntok += sum(seqs[i]["n"] for i in b)
            box.clear()
            del x
    finally:
        for h in hks:
            h.remove()
    return ntok, same


@torch.no_grad()
def solve_input(H, groups, mods, l, adapters, chunk):
    """one input of layer l: G (float64) and the right-hand sides of its modules, then the ridge solve; returns
    ({(module, l): Delta* [out, in] float32 on H's device}, record)"""
    dev, d = H.device, H.shape[1]
    G = torch.zeros(d, d, device=dev, dtype=torch.float64)
    rhs = {}
    for g in groups:
        if g["w"] <= 0 or g["rows"].numel() == 0:
            continue
        ad = adapters.get(g["rule"]) if g["rule"] is not None else None
        P = {m: None for m in mods} if ad is not None else {}
        for c in g["rows"].split(chunk):
            X = H.index_select(0, c).float()
            Xd = X.double()
            G.addmm_(Xd.T, Xd, alpha=g["w"])
            del Xd
            for m in P:
                Am = ad["weights"][(m, l)][0]                                   # [r, in] float32
                p = X.T @ (X @ Am.T)                                           # [in, r]
                P[m] = p if P[m] is None else P[m] + p
            del X
        for m, p in P.items():
            Bm = ad["weights"][(m, l)][1]                                       # [out, r]
            r = (p @ Bm.T) * (g["w"] * ad["scale"])                            # [in, out] float32
            rhs[m] = r if m not in rhs else rhs[m] + r
            del r
    tr = float(G.diagonal().sum())
    scale = tr / d
    lam = RIDGE * scale
    G.diagonal().add_(lam)                                                     # A = G + lam I (G is not needed after)
    L, jit = R.cholesky(G, scale)
    del G
    out, rec = {}, {"d_in": d, "trace_over_d": S.rnd(scale, 6), "lambda": lam, "jitter": jit, "modules": {}}
    for m in mods:
        b = rhs.pop(m, None)
        if b is None:
            raise RuntimeError(f"layer {l} {m}: no rule group reached the right-hand side")
        x = torch.cholesky_solve(b.double(), L).float()                       # Delta*^T [in, out]
        D = x.T.contiguous()
        del x, b
        out[(m, l)] = D
        rec["modules"][m] = {"fro": S.rnd(float(D.norm()), 6)}
    del L
    return out, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config")                                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lora-runs", required=True, help="comma-separated run ids whose lora_ours_ref sessions are the adapters")
    ap.add_argument("--expect-commits", default="3c2af4b", help="commit prefixes of the LoRA runs (code/lora_3c2af4b)")
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--lora-accum", type=int, default=2)
    ap.add_argument("--ours-run", default=LM.OURS_RUN_DEFAULT)
    ap.add_argument("--ours-variant", default=LM.OURS_VARIANT_DEFAULT)
    ap.add_argument("--check-run", default=CHECK_RUN_DEFAULT, help="our RegMean's dev-only run: data sha256 and args compared")
    ap.add_argument("--lmerge-runs", default=LMERGE_RUNS_DEFAULT, help="LoRA TA / TIES runs read for the side-by-side table")
    ap.add_argument("--min-rules", type=int, default=16)
    ap.add_argument("--per-rule", type=int, default=24)
    ap.add_argument("--answer-tokens", type=int, default=48)
    ap.add_argument("--control-tokens", type=int, default=None, help="default opt.neg_answer_tokens (check16: 32)")
    ap.add_argument("--ctrl-per-rule", type=int, default=32)
    ap.add_argument("--pool-controls", type=int, default=64)
    ap.add_argument("--act-batch-tokens", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--max-cache-gib", type=float, default=8.0, help="refuse when one layer's four cached inputs exceed this")
    ap.add_argument("--dense-solo", action="store_true", help="dev check of the dense write path on each solo adapter")
    args = ap.parse_args()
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
    ours_rules, ours_rows, ours_json = LM.load_ours(args.ours_run, args.ours_variant)
    sel, skipped = LM.load_lora_sessions([r.strip() for r in args.lora_runs.split(",") if r.strip()], ours_rules,
                                         args.lora_lr, args.lora_accum, expect)
    missing = sorted(set(ours_rules) - {s["rule"] for s in sel})
    if smoke:
        sel = S.smoke_pick(sel, SMOKE_RULES)
    if not sel or (not smoke and len(sel) < args.min_rules):
        sys.exit(f"refused: {len(sel)} usable adapters (--min-rules {args.min_rules}); missing rules {missing}; skipped "
                 f"{json.dumps([(x['entry'], x['reason']) for x in skipped], ensure_ascii=False)[:2000]}")
    for s in sel:                                                      # the rank-1 session of the same rule (data source)
        r1 = ours_rules[s["rule"]]
        p, r = rank1_record(r1)
        if (r.get("task"), int(r.get("episode")), int(r.get("seed")), r.get("episode_id")) != \
                (s["task"], int(s["episode"]), int(s["seed"]), s["episode_id"]):
            sys.exit(f"refused: rank-1 session {p} is not rule {s['rule']}")
        s.update(r1_session_id=r1["session_id"], r1_path=str(p), r1_result=r)
    chk = C.read_json(C.V / "runs" / args.check_run / "regmean_check.json")
    if not isinstance(chk, dict) or chk.get("partial"):
        sys.exit(f"refused: {args.check_run}/regmean_check.json missing, unreadable or partial")
    chk_data = {x["session_id"]: (x.get("data") or {}) for x in chk.get("sessions") or []}
    chk_args = chk.get("args") or {}
    n = len(sel)
    log(f"{n} adapters ({'smoke' if smoke else 'main'}); missing rules {missing}; RegMean ridge {RIDGE} on the 238 LoRA modules; "
        f"ours {args.ours_run}:{args.ours_variant}; data as {args.check_run}")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget, oc = dict(tcfg["budget"]), tcfg["opt"]
    control_tokens = args.control_tokens or int(oc["neg_answer_tokens"])
    arg_diff = {k: {"here": v, "check_run": chk_args.get(k)} for k, v in
                (("per_rule", args.per_rule), ("answer_tokens", args.answer_tokens), ("control_tokens", control_tokens),
                 ("ctrl_per_rule", args.ctrl_per_rule), ("pool_controls", args.pool_controls), ("answers", "expert"),
                 ("gram_weight", "mean"), ("ctrl_weight", 1.0), ("primary", "ridge:0.01")) if chk_args.get(k) != v}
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
    log(f"evaluation target on {device}; adapters on the GPU; max_memory_allocated {memory['after_load']} GiB")
    k_done, errors, warnings = 0, 0, []

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    dev_path, test_path, ans_path, gans_path = (out / "dev_rows.jsonl", out / "test_rows.jsonl", out / "test_answers.jsonl",
                                                out / "answers.jsonl")
    for p in (dev_path, test_path, ans_path, gans_path):
        p.unlink(missing_ok=True)

    # ---- per rule: the session, the solo dev evaluation (reproduction of dev_reward_final) -- lora_merge_check's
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

    rows_dev, rows_test, gram_rec, data_rec, same_input = [], [], {}, {}, {}
    t_dev = t_data = t_gram = t_test = 0.0
    seq_rec, n_rows, pool_rec, cache_gib = {}, 0, {}, None

    def sess_record(s):
        keep = ("entry", "path", "session_id", "run_id", "git_commit", "source_gpu_type", "rule", "task", "task_source",
                "split", "episode", "seed", "episode_id", "dev_reward_final", "test_reward", "test_target_success",
                "test_control_kept", "scale", "step", "k", "lr", "accum", "edits_npz_sha256", "cost", "task_ref",
                "reproduction", "test_reproduction", "seconds_base", "seconds_solo", "seconds_solo_test", "r1_session_id",
                "r1_path")
        d = {k: s.get(k) for k in keep}
        d["kind"] = R.kind_of(s["task"])
        d["solo_dev"] = {k: (S.rnd(v) if k != "by_group" else v) for k, v in (s.get("solo") or {}).items()}
        d["data"] = data_rec.get(s["rule"])
        d["sequences"] = seq_rec.get(s["rule"])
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
        bad = [r for r, d in data_rec.items() if not d.get("match_check_run")]
        pool_ok = pool_rec.get("sha256") == (chk.get("pool_controls") or {}).get("sha256")
        return {"all_rules_match": not bad and bool(data_rec), "rules_differ": bad, "pool_match": pool_ok,
                "args_differ": arg_diff, "match": (not bad) and bool(data_rec) and pool_ok and not arg_diff}

    def lmerge_rows():
        """{label: (variant, {rule: row})} from --lmerge-runs (their dev-chosen TA / TIES) and ours' TA / TIES"""
        outv = {}
        for run in [r.strip() for r in args.lmerge_runs.split(",") if r.strip()]:
            t = C.read_json(C.V / "runs" / run / "result.json")
            if not isinstance(t, dict) or t.get("partial"):
                warnings.append(f"--lmerge-runs {run}: result.json missing or partial (left out of the table)")
                continue
            sl = t.get("selection") or {}
            for fam in ("ta", "ties"):
                nm = sl.get(fam)
                rs = {x["rule"]: x for x in t.get("test_rows") or [] if x.get("variant") == nm and "error" not in x}
                if nm and rs:
                    outv[f"{run}:lora_{fam}_chosen"] = (nm, rs)
        sel_ours = ours_json.get("selection") or {}
        for fam in ("ta", "ties"):
            nm = sel_ours.get(fam)
            m = (ours_rows.get(nm) or {}) if nm else {}
            if m:
                outv[f"{args.ours_run}:rank1_{fam}_chosen"] = (nm, m)
        return outv

    def reading():
        ts = test_summaries()
        mine = [x for x in rows_test if x["variant"] == VARIANT and "error" not in x]
        if not mine:
            return None
        rules_here = [s["rule"] for s in inc]
        ours_map = ours_rows.get(args.ours_variant, {})
        ours = {k: (ours_map.get(k) or {}).get("retention_test") for k in rules_here}
        lora_rm = {x["rule"]: x["retention_test"] for x in mine}
        st = LM.sign_test_keyed(ours, lora_rm)
        md, p = st["mean_difference"], st["p_one_sided"]
        if md is None:
            concl = None
        elif md >= READ_MARGIN and p is not None and p < READ_P:
            concl = "rank1_merges_better"
        elif md <= READ_MARGIN:
            concl = "regmean_explains"
        else:
            concl = "not_distinguished"
        text = {"rank1_merges_better": "같은 합치기에서도 rank-1 편집 꼴이 더 잘 합쳐진다",
                "regmean_explains": "합치기 우위는 RegMean 덕이며 편집 꼴의 기여는 보이지 않는다",
                "not_distinguished": "구별되지 않는다", None: None}[concl]
        dm = data_match()
        side = {}
        for label, (nm, m) in lmerge_rows().items():
            rs = [m[k] for k in rules_here if k in m]
            if not rs:
                continue
            other = {k: m[k].get("retention_test") for k in rules_here if k in m}
            side[label] = dict(variant=nm, summary=LM.summary_of(rs),
                               ours_regmean_minus_this=LM.sign_test_keyed(ours, other),
                               lora_regmean_minus_this=LM.sign_test_keyed(lora_rm, other))
        ours_rs = [ours_map[k] for k in rules_here if k in ours_map]
        return {"variant": VARIANT, "summary": LM.summary_of(mine), "test_summary": ts.get(VARIANT),
                "ours_regmean": {"variant": args.ours_variant, "summary": LM.summary_of(ours_rs) if ours_rs else None},
                "ours_minus_lora_regmean": st, "conclusion": concl if (dm["match"] or smoke) else None,
                "conclusion_text": text if (dm["match"] or smoke) else None,
                "conclusion_if_inputs_ignored": concl, "inputs_as_ours": dm, "side_by_side": side,
                "general_kept_below_0.97": (LM.summary_of(mine)["general_kept_mean"] or 1.0) < 0.97,
                "rule": "12-03 15:36 registration: d = ours RegMean retention_test - LoRA RegMean retention_test per rule "
                        "(rules without a solo test reward on either side dropped); one-sided sign test, zeros dropped. "
                        "mean d >= 0.05 and p < 0.05 -> rank1_merges_better; else mean d <= 0.05 -> regmean_explains; else "
                        "not_distinguished. One bundle (K = 16), one seed: 'in this bundle' only. Written only when the "
                        "inputs equal ours (data sha256, pool sha256, args).",
                "smoke": smoke}

    def write_out(partial):
        mem = R.mem_now()
        w = list(warnings)
        if mem is not None and mem > MEMORY_TARGET_GIB:
            w.append(f"max_memory_allocated {mem} GiB > {MEMORY_TARGET_GIB}")
        total = time.time() - t_start
        rec = {"tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "partial": partial, "device": device,
               "script_sha256": C.sha256_file(Path(__file__).resolve()),
               "args": {k: getattr(args, k) for k in vars(args)} | {"smoke": smoke, "resume": resume, "ridge": RIDGE,
                                                                    "control_tokens_used": control_tokens},
               "design": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md 12-03 15:36 (LoRA에 RegMean을 쓴 합치기 "
                         "기준선); one bundle K = 16 (the rules of 1.1_REGMEAN_test16)",
               "method": "per LoRA module (238 = 34 layers x q/k/v/o/gate/up/down): G = sum_g w_g X_g^T X_g (float64, w_g = "
                         "1/rows, 16 rule groups + 1 control group with Delta 0; X = the module input of the original model, "
                         "teacher-forced on question + answer, every position); Delta*^T = (G + 0.01 tr(G)/d_in I)^-1 "
                         "sum_i w_i X_i^T X_i (s B_i A_i)^T (float64 Cholesky); installed as W = bf16(W0 + Delta*). "
                         "Questions: regmean_check.select_data on the rank-1 sessions (check16's draws); answers: rule i's "
                         "LoRA expert, controls the original model.",
               "n_rules": n, "rules": [s["rule"] for s in inc], "missing_rules": missing,
               "sessions": [sess_record(s) for s in inc], "skipped": [{k: v for k, v in x.items() if k != "result"} for x in skipped],
               "reproduction": {"dev_n_match": sum(1 for s in inc if (s.get("reproduction") or {}).get("match")),
                                "test_n_match": sum(1 for s in inc if (s.get("test_reproduction") or {}).get("match")),
                                "note": "edits.npz stores A, B in float16; the sessions graded float32 adapters"},
               "inputs_as_ours": data_match(), "pool_controls": pool_rec,
               "sequences": {"by_group": seq_rec, "rows_total": n_rows, "cache_gib_per_layer": cache_gib},
               "same_input_check": same_input, "gram_by_layer": gram_rec,
               "dev_summary_by_variant": dev_summaries(), "test_summary_by_variant": test_summaries(), "reading": reading(),
               "not_done": ["K = 4 / 8 bundles and 3 bundle seeds", "MMLU / WikiText general ability",
                            "RegMean answers by the rank-1 expert (the LoRA expert answers here)"],
               "dev_rows": rows_dev, "test_rows": rows_test, "errors": errors, "warnings": w,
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

    # ---- the dense write path on each solo adapter (before the merge is built: one 12.8 GB dense at a time)
    if args.dense_solo:
        t0 = time.time()
        held = {}

        def ds_stack(s):
            held.clear()
            held["d"] = LM.solo_dense(s, dev)
            return [{"edit_id": f"{s['session_id']}#dense", "k": None, "dense": held["d"], "scale": 1.0}]
        grade_dev("lora_solo_dense", ds_stack)
        held.clear()
        LM.DENSE.clear()
        torch.cuda.empty_cache()
        t_dev += time.time() - t0
        write_out(True)

    # ---- data (our RegMean's questions) and the answers
    t0 = time.time()
    proxies = [{"session_id": s["r1_session_id"], "result": s["r1_result"], "sess": s["sess"]} for s in inc]
    key, pool_q, pool_rec = R.select_data(proxies, args, oc)
    for s, px in zip(inc, proxies):
        d = dict(px["data"])
        ref = chk_data.get(s["r1_session_id"]) or {}
        d["check_run_train_sha256"], d["check_run_controls_sha256"] = ref.get("train_sha256"), ref.get("controls_sha256")
        d["match_check_run"] = (d.get("train_sha256") == ref.get("train_sha256") and
                                d.get("controls_sha256") == ref.get("controls_sha256"))
        data_rec[s["rule"]] = d
    seqs, seq_rec, n_rows = build_sequences(ev, inc, proxies, pool_q, key, args, control_tokens, tcfg["eval"]["dev_batch"],
                                            gans_path)
    t_data = time.time() - t0
    dm = data_match()
    log(f"data: {n_rows} rows; as {args.check_run}: rules {'all match' if dm['all_rules_match'] else 'DIFFER ' + str(dm['rules_differ'])}"
        f", pool {'match' if dm['pool_match'] else 'differs'}, args {'same' if not arg_diff else arg_diff}")
    if not dm["match"] and not smoke:
        warnings.append(f"inputs differ from {args.check_run}: {json.dumps(dm, ensure_ascii=False)[:600]}; the conclusion is not written")
    tick("answers")
    memory["after_answers"] = R.mem_now()
    write_out(True)

    # ---- per layer: capture the four inputs once, Gram per input, solve its modules; Delta* kept on the GPU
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
    for s in inc:
        r = rows_of([x for x in seqs if x["group"] == s["rule"]])
        groups.append({"name": s["rule"], "rule": s["rule"], "rows": r, "w": 1.0 / max(1, r.numel())})
    cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (by_rule | {"pool"})])
    groups.append({"name": "controls", "rule": None, "rows": cr, "w": 1.0 / max(1, cr.numel())})
    gram_rec["rows_by_group"] = {g["name"]: int(g["rows"].numel()) for g in groups}
    gram_rec["by_layer"] = {}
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
        Hs = {name: torch.empty(n_rows, widths[name], dtype=torch.bfloat16, device=dev) for name, _, _ in INPUTS}
        for l in range(n_layers):
            tl = time.time()
            ntok, same = capture4(ev, {nm: mods[(nm, l)] for nm in BL.TARGETS}, seqs, batches, Hs, pad)
            models._count(int(round(ntok * (l + 1) / n_layers)), 0)
            same_input[str(l)] = same
            lrec = {}
            for name, _, ms in INPUTS:
                Dl, rec = solve_input(Hs[name], groups, ms, l, adapters, args.chunk)
                D.update(Dl)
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
    memory["after_grams"] = R.mem_now()
    log(f"RegMean: {len(D)} modules solved in {t_gram:.0f} s, {gram_rec['n_inputs_with_jitter']} inputs needed jitter; "
        f"max_memory_allocated {memory['after_grams']} GiB")
    write_out(True)

    stack = [{"edit_id": f"{VARIANT}:N{n}", "k": None, "dense": D, "scale": 1.0}]
    t0 = time.time()
    grade_dev(VARIANT, lambda s: stack)
    t_dev += time.time() - t0
    memory["after_dev"] = R.mem_now()
    write_out(True)

    # ---- test phase: solo (denominator; compared with the record), then the merge -- lora_merge_check's
    t0 = time.time()
    dev_by = {(x["variant"], x["session_id"]): x for x in rows_dev if "error" not in x}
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
        log(f"reading: LoRA RegMean retention {rd['summary']['retention_test_mean']} by kind "
            f"{json.dumps({k: x['retention_test_mean'] for k, x in rd['summary']['by_kind'].items()})} general "
            f"{rd['summary']['general_kept_mean']}; ours {(rd['ours_regmean']['summary'] or {}).get('retention_test_mean')}; "
            f"ours - lora mean {st['mean_difference']} ({st['wins']}:{st['losses']}, p {st['p_one_sided']}); conclusion "
            f"{rd['conclusion']} (inputs as ours: {rd['inputs_as_ours']['match']})")
        log("side by side: " + "; ".join(f"{k} {v['variant']} {v['summary']['retention_test_mean']}"
                                          for k, v in rd["side_by_side"].items()))
    log(f"done: {len(rows_dev)} dev rows, {len(rows_test)} test rows, {errors} errors, restored {restored}, "
        f"max_memory_allocated {R.mem_now()} GiB, {time.time() - t_start:.0f} s")
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_target=round((time.time() - t_start) / 3600, 6))
    return 0 if errors == 0 and restored else 1


if __name__ == "__main__":
    sys.exit(main())
