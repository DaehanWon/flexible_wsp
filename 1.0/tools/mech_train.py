#!/usr/bin/env python3
"""1.1 MECHS: experiment S - the same model and tasks as track P, only the editing method changes.

Registration: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, section
"12-04 00:0x 사전 등록(결과 0개): 같은 모델·같은 과제에서 편집 방식만 바꾼 해부 (실험 S)" (commit 4b37c73).

Methods (Qwen/Qwen2.5-0.5B fp32, penguin GB10; the six study tasks with the study's split, prompt and scorer):
  rank1  rank-1 distillation: every layer's down_proj gets dW = u v^T (24 pairs, u in R^896, v in R^4864). Teacher = the
         same (original) model with the 16-shot prompt (the 16 examples the editor got, split order); student = the
         zero-shot prompt with the adapter. For each of the 16 example inputs the teacher's greedy answer tokens are the
         CE targets (cut after the first token that contains a newline, or eos, at most max_new_tokens).
  lora   LoRA rank 8 on every linear layer of the 24 blocks (q, k, v, o, gate, up, down); lm_head is left out (it is
         tied to the embedding; PEFT's all-linear convention). alpha = 8 (scale 1), A Kaiming-uniform(a = sqrt 5),
         B = 0 (PEFT defaults), no dropout. CE on the 16 examples' gold answers: " " + y + "\\n\\n" (the demonstration
         format's continuation, so the model also learns to end the answer).
  Both: frozen fp32 model, adapters in fp32 added to the module outputs by forward hooks; Adam (torch defaults), full
  batch of the 16 examples, seed 20261205 (adapter init), constant learning rate. Grid lr {1e-3, 3e-4} x steps
  {50, 100, 200}: one 200-step run per learning rate with the adapter saved at steps 50, 100 and 200 (constant learning
  rate and full batch, so this equals separate runs of 50, 100, 200 steps). Choice by accuracy on the split's 30 dev
  items (ties: fewer steps, then the smaller learning rate). The test items are measured once, after the choice, by the
  dissection's "full" evaluation (the merged edit W + dW).
  raw    the study's raw patches of the task (past_tense: both), for the wording test only. Their dissection for the S
         table is the cs103 re-run 1.1_MECHS_raw_<run> (mech_patch.py --patch <run> --stage2; same GPU type as the S runs;
         the penguin 1.1_MECHP / 1.1_MECHP2 values stay as the earlier record and are compared in the aggregate).
The chosen edit is saved as delta.pt in mech_patch.py's format (low-rank entries {"lr_b": scale*B, "lr_a": A}, expanded
to dense on load) and dissected by mech_patch.main_run exactly as the raw patches (stage 1 + stage 2: C1-C7, both
classifications, S_gen, S_fmt, perplexity), with --step-dw nocache (per-step direct writes recomputed without a KV cache,
needed for patched attention blocks; the same definition as the in-generation capture, compared where both apply).
Wording test (study section 4): "Question: {x}\\nAnswer:" on the same test items, same scorer and max new tokens, on
the edited model and on the original model; ratio = wording accuracy / original-format test accuracy.
FLOPs: training = 4 x 494,032,768 x tokens (frozen base + adapter, registered); every evaluation 2 x 494,032,768 x tokens.

Aggregate (--agg): registered judgments over the 6 tasks (past_tense raw = mean of its two raw patches):
  main 1: number of tasks with S_gen_roles(raw) > S_gen_roles(rank1) (amendment 12-04 01:xx: numerator over the C1
          positions, 0 denominator with numerator > 0 = +inf; boundary-only S_gen is a secondary judgment);
          amended (12-04 00:5x): pass only with all 6 tasks (one-sided
          sign test p = 1/64), Holm over rank1 and LoRA (m = 2); 5/6 is "통과하지 못함(5/6, p 0.109)".
  main 2: number of tasks with wording ratio(raw) < wording ratio(method), same rule.
  An undefined value (e.g. S_gen = 0/0) is not counted as a success and is listed.

Outputs: <run dir>/result.json; per method <run dir>/<method>/{delta.pt, train.json, dissect/result.json}.
Run through 1.0/tools/run.py (1.0/tools/mech_train_launch.sh); run ids 1.1_MECHS_<task>_<method>, 1.1_MECHS_agg,
smoke 1.1_MECHS_smoke. Dry run: mech_train.py --dry-run --task <task> --methods rank1,lora,raw
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_patch as MP  # noqa: E402  (our own code)

TASK_RUNS = {"add_7": ["add_7_astra_s0"], "times_2": ["times_2_opus_s0"], "antonym": ["antonym_gemini150_s0"],
             "capital": ["capital_fable_s2"], "past_tense": ["past_tense_astra_s0", "past_tense_fable_p50"],
             "en_fr": ["en_fr_opus_s0"]}
TASKS = list(TASK_RUNS)
METHODS = ("rank1", "lora", "raw")
LRS, STEPS = (1e-3, 3e-4), (50, 100, 200)
SEED = 20261205
LORA_R, LORA_ALPHA = 8, 8
WORDING = "Question: {x}\nAnswer:"
RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"          # a code snapshot links 1.0/runs to the shared runs
PENGUIN_MECHP2 = Path(__file__).resolve().parents[2] / "data" / "mechp2_penguin"   # copies of the penguin 1.1_MECHP2 results


def wording_prompt(x):
    return WORDING.format(x=x)


class Adapters:
    """Low-rank adapters added to Linear outputs by forward hooks: out += scale * (x A^T) B^T. rank1 = r 1 on every
    down_proj with scale 1; lora = r 8 on q, k, v, o, gate, up, down with scale alpha / r."""
    def __init__(self, lab, method):
        torch = lab.torch
        self.torch, self.on, self.items, self.handles = torch, False, [], []
        gen = torch.Generator().manual_seed(SEED)
        r, scale = (1, 1.0) if method == "rank1" else (LORA_R, LORA_ALPHA / LORA_R)
        for l, layer in enumerate(lab.layers):
            mods = [("mlp.down_proj", layer.mlp.down_proj)] if method == "rank1" else \
                [(f"self_attn.{x}_proj", getattr(layer.self_attn, f"{x}_proj")) for x in "qkvo"] + \
                [(f"mlp.{x}_proj", getattr(layer.mlp, f"{x}_proj")) for x in ("gate", "up", "down")]
            for nm, mod in mods:
                out_f, in_f = mod.weight.shape
                A = torch.empty(r, in_f, dtype=torch.float32)
                torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=gen)
                B = torch.zeros(out_f, r, dtype=torch.float32)
                it = {"name": f"model.layers.{l}.{nm}.weight", "A": A.to(lab.device).requires_grad_(True),
                      "B": B.to(lab.device).requires_grad_(True), "scale": scale}
                self.items.append(it)
                self.handles.append(mod.register_forward_hook(self._hook(it)))

    def _hook(self, it):
        def hook(module, args, output):
            if not self.on:
                return None
            return output + ((args[0] @ it["A"].t()) @ it["B"].t()) * it["scale"]
        return hook

    def params(self):
        return [p for it in self.items for p in (it["A"], it["B"])]

    def snapshot(self):
        return [(it["A"].detach().clone(), it["B"].detach().clone()) for it in self.items]

    def load(self, snap):
        with self.torch.no_grad():
            for it, (A, B) in zip(self.items, snap):
                it["A"].copy_(A)
                it["B"].copy_(B)

    def delta(self, snap):
        return {it["name"]: {"lr_b": (B * it["scale"]).float().cpu(), "lr_a": A.float().cpu()}
                for it, (A, B) in zip(self.items, snap)}

    def n_params(self):
        return sum(p.numel() for p in self.params())

    def remove(self):
        for h in self.handles:
            h.remove()


def teacher_targets(lab, plan, tok):
    """Greedy answer tokens of the original model with the 16-shot prompt, for the 16 example inputs."""
    kept = []
    texts = lab.generate([MP.make_prompt(x, plan["demos"]) for x, _ in plan["train"]], plan["max_new"], keep=kept)
    eos = set(lab.eos_ids)
    out = []
    for _, _, gen in kept:
        for row in gen.tolist():
            t = []
            for tid in row:
                t.append(tid)
                if tid in eos or "\n" in tok.decode([tid]):
                    break
            out.append(t)
    return out, texts


def batch_tensors(lab, tok, prompts, targets):
    """Right-padded input ids, attention mask and labels (-100 outside the target tokens)."""
    torch = lab.torch
    seqs, labs = [], []
    for p, t in zip(prompts, targets):
        pid = tok(p)["input_ids"]
        seqs.append(pid + list(t))
        labs.append([-100] * len(pid) + list(t))
    T = max(len(s) for s in seqs)
    pad = lab.pad_id
    ids = torch.tensor([s + [pad] * (T - len(s)) for s in seqs], device=lab.device)
    am = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs], device=lab.device)
    lb = torch.tensor([s + [-100] * (T - len(s)) for s in labs], device=lab.device)
    return ids, am, lb, int(am.sum())


def train_method(lab, tok, plan, method, log, guard):
    torch = lab.torch
    train, dev = plan["train"], plan["dev"]
    prompts = [MP.make_prompt(x) for x, _ in train]
    info = {"method": method}
    a0 = MP.COUNT.tokens
    if method == "rank1":
        targets, ttexts = teacher_targets(lab, plan, tok)
        info["teacher_answers"] = [{"x": x, "teacher": t, "gold": ys[0], "target_tokens": tg}
                                   for (x, ys), t, tg in zip(train, ttexts, targets)]
        info["teacher_correct"] = sum(MP.is_correct(t, ys) for t, (_, ys) in zip(ttexts, train))
    else:
        targets = [tok(" " + ys[0] + "\n\n", add_special_tokens=False)["input_ids"] for _, ys in train]
    ids, am, lb, ntok = batch_tensors(lab, tok, prompts, targets)
    info["train_tokens_per_step"] = ntok
    ad = None
    grid, snaps = [], {}
    dev_p = [MP.make_prompt(x) for x, _ in dev]
    t0 = time.time()
    steps_done = 0
    try:
        for lr in LRS:
            guard.check(f"train {method} lr {lr}")
            if ad is not None:
                ad.remove()
            ad = Adapters(lab, method)                   # same seed: the same initial values for every lr
            info["adapter_params"] = ad.n_params()
            opt = torch.optim.Adam(ad.params(), lr=lr)
            ad.on = True
            losses = []
            for step in range(1, max(STEPS) + 1):
                with torch.enable_grad():
                    opt.zero_grad(set_to_none=True)
                    loss = lab.model(input_ids=ids, attention_mask=am, labels=lb, use_cache=False).loss
                    loss.backward()
                    opt.step()
                steps_done += 1
                losses.append(float(loss))
                if step in STEPS:
                    snaps[(lr, step)] = ad.snapshot()
                    g = lab.generate(dev_p, plan["max_new"])
                    acc, _ = MP.score(g, dev)
                    grid.append({"lr": lr, "steps": step, "dev_acc": MP.fnum(acc), "loss": MP.fnum(losses[-1])})
                    log(f"{method} lr {lr} step {step}: loss {losses[-1]:.4f}, dev {acc:.4f}")
            ad.on = False
            info.setdefault("loss_curves", {})[str(lr)] = [MP.fnum(x, 5) for x in losses]
        best = sorted(grid, key=lambda r: (-r["dev_acc"], r["steps"], r["lr"]))[0]
        info.update(grid=grid, chosen=best, train_seconds=round(time.time() - t0, 1), train_steps_total=steps_done,
                    train_flops=4 * MP.N_PARAMS * ntok * steps_done,
                    eval_flops_teacher_and_dev=2 * MP.N_PARAMS * (MP.COUNT.tokens - a0),
                    selection_rule="max dev accuracy; ties: fewer steps, then smaller lr")
        snap = snaps[(best["lr"], best["steps"])]
        ad.load(snap)
        ad.on = True
        g = lab.generate(dev_p, plan["max_new"])               # the chosen adapter on dev (merge check below)
        info["dev_acc_adapter"] = MP.fnum(MP.score(g, dev)[0])
        ad.on = False
        return ad.delta(snap), info
    finally:
        if ad is not None:
            ad.remove()


def edited_wording(lab, plan, delta, label):
    """Wording accuracy (and the original-format accuracy) of the edit merged in place; restored afterwards."""
    test = plan["test"]
    saved = lab.apply_inplace(delta)
    try:
        g = lab.generate([wording_prompt(x) for x, _ in test], plan["max_new"])
        acc_w, corr = MP.score(g, test)
        out = {"wording_acc": MP.fnum(acc_w), "generations": [{"x": x, "gen": gg, "correct": c}
                                                                for (x, _), gg, c in zip(test, g, corr)]}
    finally:
        ok = lab.restore(delta, saved)
    if not ok:
        raise SystemExit(f"stop: restore failed after the wording test of {label}")
    return out


def run_task(args):
    import torch
    t_start = time.time()
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or ".")
    run_dir.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.smoke or os.environ.get("RUN_SMOKE") == "1")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods or any(m not in METHODS for m in methods):
        raise SystemExit(f"stop: --methods must be from {METHODS}")
    task = args.task
    ref = TASK_RUNS[task][0]
    guard = MP.Guard()
    if not torch.cuda.is_available():
        raise SystemExit("stop: no GPU visible")
    device = torch.device("cuda:0")
    prog_path = Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else run_dir / "progress.json"

    def progress(stage):
        MP.write_json(prog_path, {"stage": stage, "last_progress_at": MP.now_kst(), "errors": 0,
                                  "target_tokens_in": MP.COUNT.prompt_tokens, "target_tokens_out": MP.COUNT.decode_tokens,
                                  "editor_tokens_in": 0, "editor_tokens_out": 0, "api_usd": 0,
                                  "max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)})
    guard.check("load")
    lab = MP.Lab(device)
    tok = lab.tok
    plan = MP.build_plan(ref, tok)
    if [tuple(d) for d in plan["demos"]] != MP.editor_demos(ref):
        raise SystemExit("stop: the split's 16 examples differ from the editor's train_examples")
    result = {"run_id": os.environ.get("RUN_ID"), "experiment": "1.1_MECHS", "task": task, "split_seed": plan["seed"],
              "methods": methods, "smoke": smoke, "started_at": MP.now_kst(),
              "registration": {"file": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md",
                               "section": "12-04 00:0x 사전 등록(결과 0개): 같은 모델·같은 과제에서 편집 방식만 바꾼 해부 "
                                          "(실험 S)", "commit": "4b37c73"},
              "wording_template": WORDING, "n_test": len(plan["test"]), "n_dev": len(plan["dev"]),
              "max_new_tokens": plan["max_new"], "by_method": {}, "warnings": []}
    a0 = MP.COUNT.tokens
    g = lab.generate([wording_prompt(x) for x, _ in plan["test"]], plan["max_new"])
    result["base_wording_acc"] = MP.fnum(MP.score(g, plan["test"])[0])
    result["base_wording_flops"] = 2 * MP.N_PARAMS * (MP.COUNT.tokens - a0)
    progress("base wording")
    trained = {}
    for method in methods:
        mdir = run_dir / method
        mdir.mkdir(parents=True, exist_ok=True)
        if method == "raw":
            rows = {}
            for rr in TASK_RUNS[task]:
                d = MP.load_delta(rr)
                a1 = MP.COUNT.tokens
                saved = lab.apply_inplace(d)
                try:
                    gf = lab.generate(plan["zs_prompts"], plan["max_new"])
                    gw = lab.generate([wording_prompt(x) for x, _ in plan["test"]], plan["max_new"])
                finally:
                    ok = lab.restore(d, saved)
                if not ok:
                    raise SystemExit(f"stop: restore failed after {rr}")
                fa, wa = MP.score(gf, plan["test"])[0], MP.score(gw, plan["test"])[0]
                rows[rr] = {"full_acc": MP.fnum(fa), "wording_acc": MP.fnum(wa),
                            "wording_ratio": MP.fnum(wa / fa) if fa > 0 else None,
                            "flops": 2 * MP.N_PARAMS * (MP.COUNT.tokens - a1)}
                log(f"raw {rr}: full {fa:.4f}, wording {wa:.4f}")
            result["by_method"]["raw"] = {"runs": rows}
            progress("raw wording")
            continue
        guard.check(f"train {method}")
        delta_lr, info = train_method(lab, tok, plan, method, log, guard)
        dpath = mdir / "delta.pt"
        torch.save({"lm": MP.MODEL_ID, "method": method, "task": task, "chosen": info["chosen"], "delta": delta_lr},
                   dpath)
        dense = MP.load_delta(path=dpath)
        # merge check on dev: the merged W + dW must give the adapter's dev accuracy
        saved = lab.apply_inplace(dense)
        try:
            gd = lab.generate([MP.make_prompt(x) for x, _ in plan["dev"]], plan["max_new"])
        finally:
            ok = lab.restore(dense, saved)
        if not ok:
            raise SystemExit("stop: restore failed after the merge check")
        info["dev_acc_merged"] = MP.fnum(MP.score(gd, plan["dev"])[0])
        if info["dev_acc_merged"] != info["dev_acc_adapter"]:
            result["warnings"].append(f"{method}: merged dev accuracy {info['dev_acc_merged']} differs from the "
                                      f"adapter's {info['dev_acc_adapter']}")
        a1 = MP.COUNT.tokens
        info["wording"] = edited_wording(lab, plan, dense, method)
        info["wording_flops"] = 2 * MP.N_PARAMS * (MP.COUNT.tokens - a1)
        MP.write_json(mdir / "train.json", info)
        trained[method] = (dpath, info)
        log(f"{method}: chosen {info['chosen']}, wording {info['wording']['wording_acc']}")
        progress(f"trained {method}")
        del dense
    lab_tied = lab.tied
    del lab
    torch.cuda.empty_cache()
    for method, (dpath, info) in trained.items():
        ns = argparse.Namespace(patch=None, delta_file=str(dpath), ref_run=ref, label=f"{task}_{method}",
                                run_dir=str(run_dir / method / "dissect"), smoke=smoke, resume=False, dry_run=False,
                                stage2=True, secondary_modes="set,add_increment,add_cumulative", step_dw="nocache",
                                mem_limit_gib=args.mem_limit_gib, config=None)
        MP.main_run(ns)
        torch.cuda.empty_cache()
        d = json.loads((run_dir / method / "dissect" / "result.json").read_text())
        full = d["scores"]["full"]
        wa = info["wording"]["wording_acc"]
        result["by_method"][method] = {
            "chosen": info["chosen"], "grid": info["grid"], "dev_acc_adapter": info["dev_acc_adapter"],
            "dev_acc_merged": info["dev_acc_merged"], "adapter_params": info["adapter_params"],
            "teacher_correct_of_16": info.get("teacher_correct"),
            "test_acc": full, "base": d["scores"]["base"], "G": d["scores"]["G"],
            "R": d["R"], "R_secondary": d["R_secondary"], "stage2": d["stage2"],
            "classification": d["classification"], "controls_run": d["controls_run"],
            "S_gen": d["selectivity"]["S_gen"]["summed"], "S_fmt": d["selectivity"]["S_fmt"]["summed"],
            "S_gen_roles": sgen_roles_of(d)["value"],
            "perplexity": {"base": d["perplexity"]["base"], "edited": d["perplexity"]["edited"],
                           "rel_change": d["perplexity"]["rel_change"]},
            "icl_cos_max": d["icl_task_vector"]["max"],
            "wording_acc": wa, "wording_ratio": MP.fnum(wa / full) if full else None,
            "flops": {"train": info["train_flops"], "teacher_and_dev_eval": info["eval_flops_teacher_and_dev"],
                      "wording": info["wording_flops"], "dissection": d["cost"]["total_flops"]},
            "train_seconds": info["train_seconds"], "dissection_seconds": d["cost"]["total_seconds"],
            "dissection_warnings": d["warnings"], "checks": {k: d["checks"].get(k) for k in
                                                              ("step_dw_nocache_vs_ingen", "direct_write_zero_on_original",
                                                               "restore_exact")}}
        c3c = dict(d["checks"].get("c3_machinery_all_equals_full") or {})
        c3c["hooked_modules"] = len(c3c.get("hooked_modules") or [])
        result["by_method"][method]["checks"]["c3_machinery_all_equals_full"] = c3c
        progress(f"dissected {method}")
    result.update(tied_embeddings=lab_tied, total_seconds=round(time.time() - t_start, 1), finished_at=MP.now_kst(),
                  guard={"hottest_c_seen": guard.max_temp, "pauses": guard.events},
                  max_memory_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    MP.write_json(run_dir / "result.json", result)
    progress("done")
    log(f"done in {result['total_seconds']} s")
    return 0


def sgen_roles_of(result):
    """S_gen_roles (amendment 12-04 01:xx) from a dissection result.json (raw patch or trained edit): the same formula
    for every method, from the stored per-role per-block mean direct-write norms and the WikiText denominators."""
    dw = result["direct_write"]
    if "mean_of_norms_per_role_and_block" not in dw:
        return {"value": None, "numerator": None, "denominator": None,
                "note": "older dissection without per-position norms (before the 12-04 review fix): not usable"}
    v, num, den = MP.s_gen_roles(dw["mean_of_norms_per_role_and_block"],
                                 result["selectivity"]["S_gen"]["denominator_wikitext_mean_norm"])
    return {"value": v, "numerator": num, "denominator": den}


def as_num(v):
    return math.inf if v == "+inf" else v


def sign_p(k, n=6):
    """One-sided sign test: P(X >= k), X ~ Binomial(n, 1/2)."""
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def holm(ps):
    """Holm-adjusted p-values for a dict {name: p}."""
    order = sorted(ps, key=ps.get)
    m, out, run = len(ps), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def run_agg(args):
    if not os.environ.get("RUN_ID") or not RUNS_DIR.is_symlink():
        raise SystemExit("stop: the aggregate runs only through run.py from a code snapshot (1.0/runs must be the link "
                         "to the shared run folder)")
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or ".")
    run_dir.mkdir(parents=True, exist_ok=True)
    rows, missing = {}, []
    for t in TASKS:
        raw_sgen, raw_sgr, raw_ratio, raw_cls = [], [], [], []
        for rr in TASK_RUNS[t]:
            p2 = RUNS_DIR / f"1.1_MECHS_raw_{rr}" / "result.json"     # the cs103 re-dissection (same GPU type as S)
            if not p2.exists():
                missing.append(str(p2))
                continue
            d = json.loads(p2.read_text())
            raw_sgen.append(d["selectivity"]["S_gen"]["summed"])
            raw_sgr.append(sgen_roles_of(d)["value"])
            cl = {"run": rr, "stage1": d["classification"]["label"],
                  "stage2": ((d.get("stage2") or {}).get("classification") or {}).get("label"),
                  "R": d["R"], "R_stage2": (d.get("stage2") or {}).get("R"), "device": d["model"]["device"]}
            old = PENGUIN_MECHP2 / f"{rr}.json"                           # the earlier penguin record (GB10)
            if old.exists():
                o = json.loads(old.read_text())
                cl["penguin_record"] = {"stage1": o["classification"]["label"],
                                        "stage2": ((o.get("stage2") or {}).get("classification") or {}).get("label"),
                                        "R": o["R"], "R_stage2": (o.get("stage2") or {}).get("R"),
                                        "S_gen_boundary": o["selectivity"]["S_gen"]["summed"], "device": o["model"]["device"],
                                        "same_class": o["classification"]["label"] == cl["stage1"]}
            raw_cls.append(cl)
        pr = RUNS_DIR / f"1.1_MECHS_{t}_raw" / "result.json"
        if pr.exists():
            dr = json.loads(pr.read_text())["by_method"]["raw"]["runs"]
            raw_ratio = [dr[rr]["wording_ratio"] for rr in TASK_RUNS[t] if rr in dr]
        else:
            missing.append(str(pr))

        def mean_or_none(v):
            v = [as_num(x) for x in v]
            if not v or any(x is None for x in v):
                return None
            mu = sum(v) / len(v)
            return "+inf" if mu == math.inf else mu
        row = {"raw": {"S_gen": mean_or_none(raw_sgen), "S_gen_runs": raw_sgen,
                       "S_gen_roles": mean_or_none(raw_sgr), "S_gen_roles_runs": raw_sgr,
                       "wording_ratio": mean_or_none(raw_ratio),
                       "wording_ratio_runs": raw_ratio, "classes": raw_cls}}
        for m in ("rank1", "lora"):
            pm = RUNS_DIR / f"1.1_MECHS_{t}_{m}" / "result.json"
            if not pm.exists():
                missing.append(str(pm))
                row[m] = None
                continue
            bm = json.loads(pm.read_text())["by_method"][m]
            dd = json.loads((RUNS_DIR / f"1.1_MECHS_{t}_{m}" / m / "dissect" / "result.json").read_text())
            row[m] = {"S_gen": bm["S_gen"], "S_gen_roles": sgen_roles_of(dd)["value"],
                      "wording_ratio": bm["wording_ratio"], "test_acc": bm["test_acc"],
                      "stage1": bm["classification"]["label"],
                      "stage2": ((bm.get("stage2") or {}).get("classification") or {}).get("label"),
                      "ppl_rel_change": bm["perplexity"]["rel_change"]}
        rows[t] = row

    def judge(key, better):
        out, ps = {}, {}
        for m in ("rank1", "lora"):
            succ, undefined = [], []
            for t in TASKS:
                a = as_num(rows[t]["raw"][key])
                b = as_num(rows[t][m][key]) if rows[t][m] else None
                if a is None or b is None:
                    undefined.append(t)
                elif better(a, b):
                    succ.append(t)
            p = sign_p(len(succ))
            ps[m] = p
            out[m] = {"successes": succ, "count": len(succ), "undefined": undefined, "sign_test_p": p}
        adj = holm(ps)
        for m in out:
            c = out[m]["count"]
            out[m]["holm_p"] = adj[m]
            out[m]["pass"] = c == 6 and adj[m] < 0.05
            out[m]["verdict"] = (f"통과(6/6, p {ps[m]:.4f}, Holm {adj[m]:.3f})" if out[m]["pass"] else
                                 f"통과하지 못함({c}/6, p {ps[m]:.3f}, Holm {adj[m]:.3f})")
        return out
    res = {"run_id": os.environ.get("RUN_ID"), "experiment": "1.1_MECHS", "kind": "aggregate", "rows": rows,
           "missing_inputs": missing,
           "judgment_1_S_gen_roles_raw_gt_method": judge("S_gen_roles", lambda a, b: a > b),
           "secondary_boundary_S_gen_raw_gt_method": judge("S_gen", lambda a, b: a > b),
           "judgment_2_wording_ratio_raw_lt_method": judge("wording_ratio", lambda a, b: a < b),
           "rule": "amended 12-04 00:5x: pass = all 6 tasks (one-sided sign test p = 1/64 = 0.0156) and Holm-adjusted "
                   "(m = 2: rank1, lora) p < 0.05; 5/6 is reported as not passed (p 0.109); count and exact p are "
                   "recorded either way; an undefined value is not a success and is listed",
           "past_tense_raw": "mean of past_tense_astra_s0 and past_tense_fable_p50", "finished_at": MP.now_kst()}
    MP.write_json(run_dir / "result.json", res)
    log(f"aggregate written; missing inputs {len(missing)}")
    return 0 if not missing else 2


def dry_run(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MP.MODEL_ID)
    tasks = TASKS if args.task is None else [args.task]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    out = {"dry_run": True, "methods": methods, "tasks": {}}
    for t in tasks:
        plan = MP.build_plan(TASK_RUNS[t][0], tok)
        prompts = [MP.make_prompt(x) for x, _ in plan["train"]]
        gold = [tok(" " + ys[0] + "\n\n", add_special_tokens=False)["input_ids"] for _, ys in plan["train"]]
        ntok = sum(len(tok(p)["input_ids"]) + len(g) for p, g in zip(prompts, gold))
        n_steps = len(LRS) * max(STEPS)
        wt = sum(len(tok(wording_prompt(x))["input_ids"]) for x, _ in plan["test"])
        out["tasks"][t] = {"split_seed": plan["seed"], "n_train": len(plan["train"]), "n_dev": len(plan["dev"]),
                           "n_test": len(plan["test"]), "max_new": plan["max_new"],
                           "demos_equal_editor": [tuple(d) for d in plan["demos"]] == MP.editor_demos(TASK_RUNS[t][0]),
                           "train_tokens_per_step_gold_targets": ntok, "train_steps_total": n_steps,
                           "train_flops_estimate": 4 * MP.N_PARAMS * ntok * n_steps,
                           "wording_prompt_tokens": wt,
                           "dev_evals": len(LRS) * len(STEPS) + 2}
    out["adapter_params"] = {"rank1": MP.N_LAYERS * (896 + 4864),
                             "lora": MP.N_LAYERS * LORA_R * ((896 + 896) * 2 + (896 + 128) * 2 + (896 + 4864) * 3)}
    gib = 2 ** 30
    lora_dense = MP.N_LAYERS * (896 * 896 * 2 + 128 * 896 * 2 + 4864 * 896 * 3)
    out["memory_plan"] = {"training_phase_gib": round((MP.N_PARAMS * 4 + 3 * 4 * out["adapter_params"]["lora"]) / gib
                                                      + 1.0, 2),
                          "dissection_lora_dense_copies_gib": round(3 * lora_dense * 4 / gib, 2),
                          "dissection_peak_estimate_gib": round((MP.N_PARAMS * 4 + 3 * lora_dense * 4) / gib + 3.0, 2),
                          "scope_limit_gib": args.mem_limit_gib}
    out["runs"] = {"smoke": "1.1_MECHS_smoke (antonym, rank1,lora,raw)",
                   "main": [f"1.1_MECHS_{t}_{m}" for t in TASKS for m in METHODS] + ["1.1_MECHS_agg"]}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def log(msg):
    MP.log(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--methods", default="rank1,lora,raw", help="comma-separated: rank1, lora, raw")
    ap.add_argument("--agg", action="store_true")
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mem-limit-gib", type=int, default=24)
    args = ap.parse_args()
    if args.dry_run:
        return dry_run(args)
    if args.agg:
        return run_agg(args)
    if not args.task:
        ap.error("--task is required (or --agg)")
    return run_task(args)


if __name__ == "__main__":
    sys.exit(main())
