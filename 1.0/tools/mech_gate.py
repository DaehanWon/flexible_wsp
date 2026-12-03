#!/usr/bin/env python3
"""1.1 MECHG: method G - a selective rank-1 edit that learns WHEN to write (a gate) vs general-text KL.

Registration: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, section
"12-04 03:0x 사전 등록(결과 0개): 방법 G — 쓰는 조건을 학습하는 선택적 rank-1 편집(게이트) 대 일반 글 KL".
Same as experiment S's rank-1 distillation (mech_train.py; Qwen2.5-0.5B fp32, the study's six tasks and split, teacher =
16-shot original model, student = zero-shot, every layer's down_proj, the same 16 example inputs and the teacher's greedy
answer tokens as CE targets, Adam, full batch of 16, seed 20261205, lr {1e-3, 3e-4} x steps {50, 100, 200}, dev
selection, one test measurement, the same dissection and measurements). Arms (baseline 1 = experiment S's rank-1 runs,
1.1_MECHS_<task>_rank1, not re-run):
  kl      baseline 2: rank-1 (dW = u v^T) + lambda_kl * KL(original || edited) on the general text; lambda_kl in {0.3, 1.0}.
  gate    method G: down_proj(x) + g_l(x) u_l (v_l . x), g_l(x) = sigmoid(k_l . x + b_l) on the down_proj input x
          (k_l in R^4864, b_l scalar, per layer); loss = task CE + lambda_g * mean g on the general text (mean over
          layers and positions); lambda_g in {0.3, 1.0}.
  gatekl  both; lambda_g, lambda_kl in {0.3, 1.0}^2.
General text: the first 4,096 tokens of WikiText-2 TRAIN (Salesforce/wikitext wikitext-2-raw-v1 train, non-empty rows
joined with "\\n\\n"), 8 sequences of 512 tokens, one batched forward per step; disjoint from the test text of the
perplexity (WikiText-2 test). KL(original || edited) = mean over the 4,096 positions of sum_v p_o (log p_o - log p_e),
the original log-probabilities computed once (adapters off).
Initialisation: v Kaiming-uniform(a = sqrt 5) and u = 0 (as experiment S's rank-1), k = 0 and b = 0 (g = 0.5 at the
start; not stated in the registration). Selection: max dev accuracy; ties: the larger lambda (for gatekl the larger
lambda_g + lambda_kl, then the larger lambda_g), then fewer steps, then the smaller lr; one 200-step run per (lambda,
lr) with the adapter saved at 50, 100, 200 (constant lr, full batch: equal to separate runs).
Gate means of the chosen edit (installed): at the boundary (last token) of the zero-shot test prompts, over the general
training text, and over the first 4,096 tokens of WikiText-2 TEST (held out); per layer and the mean over layers.
The chosen edit: delta.pt ("gated": {layer: u, v, k, b} for gate / gatekl; low-rank "lr_b"/"lr_a" for kl), dissected by
mech_patch.main_run (stage 1 + 2, --step-dw nocache, a GatedEdit installed with forward hooks), wording test
("Question: {x}\\nAnswer:"), WikiText-2 test perplexity.
FLOPs: training = 4 x 494,032,768 x (task tokens + general tokens) per step (registered); the original distribution on the
general text and every evaluation 2 x 494,032,768 x tokens.
Aggregate (--agg, through run.py only): (a) number of tasks with Δppl%(gate) < Δppl%(baseline 1), 6/6 = pass (one-sided
sign test p = 1/64); (b) mean test accuracy difference (gate - baseline 1) >= -0.05; (c) mean wording ratio(gate) >= 0.8 x
mean wording ratio(baseline 1); pass = (a) and (b) and (c). Secondary: gate vs kl (baseline 2), gatekl vs baseline 1.
Run ids 1.1_MECHG_<task>_<arm>, smoke 1.1_MECHG_smoke_<arm> (antonym), aggregate 1.1_MECHG_agg.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_patch as MP  # noqa: E402
import mech_train as MT  # noqa: E402

ARMS = ("kl", "gate", "gatekl")
LAMBDAS = (0.3, 1.0)
GEN_TOKENS, GEN_SEQ = 4096, 512


def general_text_ids(tok, split):
    from datasets import load_dataset
    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
    text = "\n\n".join(t for t in rows if t.strip())
    ids = tok(text[:200_000], return_tensors="pt")["input_ids"][0][:GEN_TOKENS]
    if ids.numel() < GEN_TOKENS:
        raise SystemExit(f"stop: WikiText-2 {split} gave {ids.numel()} tokens")
    return ids.view(GEN_TOKENS // GEN_SEQ, GEN_SEQ)


class Gated:
    """rank-1 adapters on every down_proj, optionally gated: out += [g_l(x)] * u (v . x)"""
    def __init__(self, lab, gated):
        torch = lab.torch
        self.torch, self.on, self.gated, self.collect, self.items, self.handles = torch, False, gated, None, [], []
        gen = torch.Generator().manual_seed(MT.SEED)
        for l, layer in enumerate(lab.layers):
            mod = layer.mlp.down_proj
            out_f, in_f = mod.weight.shape
            A = torch.empty(1, in_f, dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=gen)
            it = {"layer": l, "v": A[0].to(lab.device).requires_grad_(True),
                  "u": torch.zeros(out_f, dtype=torch.float32, device=lab.device).requires_grad_(True)}
            if gated:
                it["k"] = torch.zeros(in_f, dtype=torch.float32, device=lab.device).requires_grad_(True)
                it["b"] = torch.zeros((), dtype=torch.float32, device=lab.device).requires_grad_(True)
            self.items.append(it)
            self.handles.append(mod.register_forward_hook(self._hook(it)))

    def _hook(self, it):
        def hook(module, args, output):
            if not self.on:
                return None
            x = args[0]
            w = (x @ it["v"])[..., None] * it["u"]
            if self.gated:
                g = self.torch.sigmoid(x @ it["k"] + it["b"])
                if self.collect is not None:
                    self.collect.append(g)
                w = g[..., None] * w
            return output + w
        return hook

    def params(self):
        return [t for it in self.items for k, t in it.items() if k != "layer"]

    def n_params(self):
        return sum(t.numel() for t in self.params())

    def snapshot(self):
        return [{k: (t.detach().clone() if k != "layer" else t) for k, t in it.items()} for it in self.items]

    def load(self, snap):
        with self.torch.no_grad():
            for it, sp in zip(self.items, snap):
                for k in it:
                    if k != "layer":
                        it[k].copy_(sp[k])

    def edit(self, snap):
        """the saved form: gated -> {"gated": {layer: u, v, k, b}}; plain rank-1 -> {"delta": {name: lr_b, lr_a}}"""
        if self.gated:
            return {"gated": {str(sp["layer"]): {k: sp[k].float().cpu() for k in ("u", "v", "k", "b")} for sp in snap}}
        return {"delta": {f"model.layers.{sp['layer']}.mlp.down_proj.weight":
                          {"lr_b": sp["u"].float().cpu()[:, None], "lr_a": sp["v"].float().cpu()[None, :]} for sp in snap}}

    def remove(self):
        for h in self.handles:
            h.remove()


def lambda_grid(arm):
    if arm == "kl":
        return [{"kl": a, "g": 0.0} for a in LAMBDAS]
    if arm == "gate":
        return [{"kl": 0.0, "g": a} for a in LAMBDAS]
    return [{"kl": a, "g": b} for b in LAMBDAS for a in LAMBDAS]


def train_arm(lab, tok, plan, arm, gen_ids, log, guard):
    torch = lab.torch
    F = torch.nn.functional
    train, dev = plan["train"], plan["dev"]
    info = {"arm": arm}
    a0 = MP.COUNT.tokens
    targets, ttexts = MT.teacher_targets(lab, plan, tok)
    info["teacher_correct"] = sum(MP.is_correct(t, ys) for t, (_, ys) in zip(ttexts, train))
    ids, am, lb, ntok = MT.batch_tensors(lab, tok, [MP.make_prompt(x) for x, _ in train], targets)
    gx = gen_ids.to(lab.device)
    gtok = int(gx.numel())
    info["train_tokens_per_step"] = {"task": ntok, "general": gtok}
    need_kl = arm in ("kl", "gatekl")
    logp_o = None
    if need_kl:                                             # the original distribution on the general text, once
        logp_o = torch.log_softmax(lab.model(input_ids=gx, use_cache=False).logits.float(), -1)
        MP.COUNT.tokens += gtok
    dev_p = [MP.make_prompt(x) for x, _ in dev]
    grid, snaps, curves = [], {}, {}
    ad, steps_done, t0 = None, 0, time.time()
    try:
        for lam in lambda_grid(arm):
            for lr in MT.LRS:
                guard.check(f"train {arm} {lam} lr {lr}")
                if ad is not None:
                    ad.remove()
                ad = Gated(lab, gated=arm in ("gate", "gatekl"))
                info["adapter_params"] = ad.n_params()
                opt = torch.optim.Adam(ad.params(), lr=lr)
                ad.on = True
                key = f"g{lam['g']}_kl{lam['kl']}_lr{lr}"
                curves[key] = []
                for step in range(1, max(MT.STEPS) + 1):
                    with torch.enable_grad():
                        opt.zero_grad(set_to_none=True)
                        ce = lab.model(input_ids=ids, attention_mask=am, labels=lb, use_cache=False).loss
                        loss, parts = ce, {"ce": float(ce)}
                        if lam["kl"] > 0 or lam["g"] > 0:
                            ad.collect = [] if lam["g"] > 0 else None
                            if lam["kl"] > 0:                 # one batched forward of the 8 x 512 general tokens
                                out = lab.model(input_ids=gx, use_cache=False)
                                lpe = torch.log_softmax(out.logits.float(), -1).view(-1, logp_o.shape[-1])
                                kl = F.kl_div(lpe, logp_o.view(-1, logp_o.shape[-1]), log_target=True,
                                              reduction="sum") / lpe.shape[0]
                                loss = loss + lam["kl"] * kl
                                parts["kl"] = float(kl)
                                del lpe
                            else:                              # gate only: no output layer needed
                                out = lab.model.model(input_ids=gx, use_cache=False)
                            if lam["g"] > 0:
                                gm = torch.stack([g.mean() for g in ad.collect]).mean()
                                loss = loss + lam["g"] * gm
                                parts["gate_mean_general"] = float(gm)
                            ad.collect = None
                            del out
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
                        log(f"{arm} {key} step {step}: {parts}, dev {acc:.4f}")
                ad.on = False
        best = sorted(grid, key=lambda r: (-r["dev_acc"], -(r["lambda_g"] + r["lambda_kl"]), -r["lambda_g"],
                                           r["steps"], r["lr"]))[0]
        gen_steps_tokens = (ntok + (gtok if arm != "rank1" else 0)) * steps_done
        info.update(grid=grid, chosen=best, curves=curves, train_seconds=round(time.time() - t0, 1),
                    train_steps_total=steps_done, train_flops=4 * MP.N_PARAMS * gen_steps_tokens,
                    eval_flops_teacher_dev_kl=2 * MP.N_PARAMS * (MP.COUNT.tokens - a0),
                    selection_rule="max dev accuracy; ties: larger lambda (gatekl: larger lambda_g + lambda_kl, then "
                                   "larger lambda_g), then fewer steps, then smaller lr")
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
        del logp_o


def gate_means(lab, plan, edit, gen_train, gen_test):
    """mean g_l with the chosen gated edit installed: boundary of the zero-shot test prompts, general training text,
    WikiText-2 test (held out); per layer and the mean over layers"""
    torch = lab.torch
    ge = edit
    rec = {L: [] for L in ge.layers}
    hs = []
    for L, p0 in ge.layers.items():
        p = {k: v.to(lab.device) for k, v in p0.items()}

        def pre(module, args, L=L, p=p):
            rec[L].append(torch.sigmoid(args[0] @ p["k"] + p["b"]).detach())
        hs.append(lab.layers[L].mlp.down_proj.register_forward_pre_hook(pre))
    saved = lab.apply_inplace(ge)
    out = {}
    try:
        def run(name, fn):
            for L in rec:
                rec[L] = []
            fn()
            per = {L: float(torch.cat([r.reshape(-1) for r in rec[L]]).mean()) for L in rec} if name != "boundary" else \
                {L: float(torch.cat([r[:, -1] for r in rec[L]]).mean()) for L in rec}
            out[name] = {"per_layer": {str(L): MP.fnum(v, 5) for L, v in sorted(per.items())},
                         "mean": MP.fnum(sum(per.values()) / len(per), 5)}
        prompts = plan["zs_prompts"]
        with torch.inference_mode():
            run("boundary", lambda: [lab.model.model(**{k: v.to(lab.device) for k, v in lab.tok(prompts[i:i + MP.BATCH],
                return_tensors="pt", padding=True).items()}, use_cache=False) for i in range(0, len(prompts), MP.BATCH)])
            run("general_train", lambda: lab.model.model(input_ids=gen_train.to(lab.device), use_cache=False))
            run("wikitext2_test", lambda: lab.model.model(input_ids=gen_test.to(lab.device), use_cache=False))
    finally:
        lab.restore(ge, saved)
        for h in hs:
            h.remove()
    return out


def run_task(args):
    import torch
    t_start = time.time()
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or ".")
    run_dir.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.smoke or os.environ.get("RUN_SMOKE") == "1")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ARMS for a in arms):
        raise SystemExit(f"stop: --arms must be from {ARMS}")
    task, ref = args.task, MT.TASK_RUNS[args.task][0]
    guard = MP.Guard()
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
    gen_train, gen_test = general_text_ids(tok, "train"), general_text_ids(tok, "test")
    result = {"run_id": os.environ.get("RUN_ID"), "experiment": "1.1_MECHG", "task": task, "split_seed": plan["seed"],
              "arms": arms, "smoke": smoke, "started_at": MP.now_kst(),
              "registration": {"file": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md",
                               "section": "12-04 03:0x 사전 등록(결과 0개): 방법 G"},
              "general_text": {"source": "Salesforce/wikitext wikitext-2-raw-v1 train, non-empty rows joined with \\n\\n",
                               "tokens": GEN_TOKENS, "shape": list(gen_train.shape)},
              "n_test": len(plan["test"]), "max_new_tokens": plan["max_new"], "by_arm": {}, "warnings": []}
    trained = {}
    for arm in arms:
        adir = run_dir / arm
        adir.mkdir(parents=True, exist_ok=True)
        edit_obj, info = train_arm(lab, tok, plan, arm, gen_train, MT.log, guard)
        dpath = adir / "delta.pt"
        torch.save({"lm": MP.MODEL_ID, "arm": arm, "task": task, "chosen": info["chosen"], **edit_obj}, dpath)
        edit = MP.load_delta(path=dpath)
        saved = lab.apply_inplace(edit)
        try:
            gd = lab.generate([MP.make_prompt(x) for x, _ in plan["dev"]], plan["max_new"])
        finally:
            ok = lab.restore(edit, saved)
        if not ok:
            raise SystemExit("stop: restore failed after the merge check")
        info["dev_acc_installed"] = MP.fnum(MP.score(gd, plan["dev"])[0])
        if info["dev_acc_installed"] != info["dev_acc_adapter"]:
            result["warnings"].append(f"{arm}: installed dev accuracy {info['dev_acc_installed']} differs from the "
                                      f"adapter's {info['dev_acc_adapter']}")
        a1 = MP.COUNT.tokens
        info["wording"] = MT.edited_wording(lab, plan, edit, arm)
        info["wording_flops"] = 2 * MP.N_PARAMS * (MP.COUNT.tokens - a1)
        if isinstance(edit, MP.GatedEdit):
            info["gate_means"] = gate_means(lab, plan, edit, gen_train, gen_test)
        MP.write_json(adir / "train.json", info)
        trained[arm] = (dpath, info)
        MT.log(f"{arm}: chosen {info['chosen']}, wording {info['wording']['wording_acc']}, gate {info.get('gate_means')}")
        progress(f"trained {arm}")
        del edit
    del lab
    torch.cuda.empty_cache()
    for arm, (dpath, info) in trained.items():
        ns = argparse.Namespace(patch=None, delta_file=str(dpath), ref_run=ref, label=f"{task}_{arm}",
                                run_dir=str(run_dir / arm / "dissect"), smoke=smoke, resume=False, dry_run=False,
                                stage2=True, secondary_modes="set,add_increment,add_cumulative", step_dw="nocache",
                                mem_limit_gib=30, config=None)
        MP.main_run(ns)
        torch.cuda.empty_cache()
        d = json.loads((run_dir / arm / "dissect" / "result.json").read_text())
        full, wa = d["scores"]["full"], info["wording"]["wording_acc"]
        result["by_arm"][arm] = {
            "chosen": info["chosen"], "grid": info["grid"], "dev_acc_adapter": info["dev_acc_adapter"],
            "dev_acc_installed": info["dev_acc_installed"], "adapter_params": info["adapter_params"],
            "teacher_correct_of_16": info["teacher_correct"], "test_acc": full, "base": d["scores"]["base"],
            "G": d["scores"]["G"], "R": d["R"], "R_secondary": d["R_secondary"], "stage2": d["stage2"],
            "classification": d["classification"], "controls_run": d["controls_run"],
            "S_gen": d["selectivity"]["S_gen"]["summed"], "S_gen_roles": MT.sgen_roles_of(d)["value"],
            "S_fmt": d["selectivity"]["S_fmt"]["summed"],
            "perplexity": {"base": d["perplexity"]["base"], "edited": d["perplexity"]["edited"],
                           "rel_change": d["perplexity"]["rel_change"],
                           "dppl_pct": MP.fnum(100 * d["perplexity"]["rel_change"], 4)},
            "wording_acc": wa, "wording_ratio": MP.fnum(wa / full) if full else None,
            "gate_means": info.get("gate_means"),
            "flops": {"train": info["train_flops"], "teacher_dev_kl_eval": info["eval_flops_teacher_dev_kl"],
                      "wording": info["wording_flops"], "dissection": d["cost"]["total_flops"]},
            "train_seconds": info["train_seconds"], "dissection_seconds": d["cost"]["total_seconds"],
            "dissection_warnings": d["warnings"]}
        progress(f"dissected {arm}")
    result.update(total_seconds=round(time.time() - t_start, 1), finished_at=MP.now_kst(),
                  max_memory_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                  guard={"hottest_c_seen": guard.max_temp, "pauses": guard.events})
    MP.write_json(run_dir / "result.json", result)
    progress("done")
    MT.log(f"done in {result['total_seconds']} s")
    return 0


def run_agg(args):
    if not os.environ.get("RUN_ID") or not MT.RUNS_DIR.is_symlink():
        raise SystemExit("stop: the aggregate runs only through run.py from a code snapshot")
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or ".")
    run_dir.mkdir(parents=True, exist_ok=True)
    rows, missing = {}, []

    def arm_row(run, key):
        p = MT.RUNS_DIR / run / "result.json"
        if not p.exists():
            missing.append(str(p))
            return None
        r = json.loads(p.read_text())
        b = r["by_method"][key] if "by_method" in r else r["by_arm"][key]
        ppl = b["perplexity"]
        return {"test_acc": b["test_acc"], "dppl_pct": 100 * ppl["rel_change"], "wording_ratio": b["wording_ratio"],
                "S_gen_roles": b.get("S_gen_roles"), "class": b["classification"]["label"],
                "gate_means": b.get("gate_means"), "chosen": b["chosen"]}
    for t in MT.TASKS:
        rows[t] = {"rank1": arm_row(f"1.1_MECHS_{t}_rank1", "rank1")}
        for a in ARMS:
            rows[t][a] = arm_row(f"1.1_MECHG_{t}_{a}", a)

    def compare(x, y):
        ok = [t for t in MT.TASKS if rows[t][x] and rows[t][y]]
        n_lower = sum(rows[t][x]["dppl_pct"] < rows[t][y]["dppl_pct"] for t in ok)
        dacc = [rows[t][x]["test_acc"] - rows[t][y]["test_acc"] for t in ok]
        wx = [rows[t][x]["wording_ratio"] for t in ok]
        wy = [rows[t][y]["wording_ratio"] for t in ok]
        mean = (lambda v: sum(v) / len(v) if v and all(z is not None for z in v) else None)
        mwx, mwy = mean(wx), mean(wy)
        a = n_lower == 6 and len(ok) == 6
        b = mean(dacc) is not None and mean(dacc) >= -0.05
        c = mwx is not None and mwy is not None and mwx >= 0.8 * mwy
        return {"tasks": ok, "a_dppl_lower_count": n_lower, "a_sign_test_p": MT.sign_p(n_lower), "a_pass": a,
                "b_mean_test_acc_diff": mean(dacc), "b_pass": b, "c_mean_wording_ratio": [mwx, mwy],
                "c_threshold": None if mwy is None else 0.8 * mwy, "c_pass": c, "pass": a and b and c}
    res = {"run_id": os.environ.get("RUN_ID"), "experiment": "1.1_MECHG", "kind": "aggregate", "rows": rows,
           "missing_inputs": missing, "main_gate_vs_rank1": compare("gate", "rank1"),
           "secondary_gate_vs_kl": compare("gate", "kl"), "secondary_gatekl_vs_rank1": compare("gatekl", "rank1"),
           "secondary_kl_vs_rank1": compare("kl", "rank1"),
           "rule": "main: (a) Δppl% gate < rank-1 in 6/6 tasks (p = 1/64), (b) mean(test acc gate - rank-1) >= -0.05, "
                   "(c) mean wording ratio gate >= 0.8 x rank-1's; pass = all three", "finished_at": MP.now_kst()}
    MP.write_json(run_dir / "result.json", res)
    MT.log(f"aggregate written; missing {len(missing)}")
    return 0 if not missing else 2


def dry_run(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MP.MODEL_ID)
    plan = MP.build_plan(MT.TASK_RUNS[args.task][0], tok)
    gtr, gte = general_text_ids(tok, "train"), general_text_ids(tok, "test")
    gold = [tok(" " + ys[0] + "\n\n", add_special_tokens=False)["input_ids"] for _, ys in plan["train"]]
    ntok = sum(len(tok(MP.make_prompt(x))["input_ids"]) + len(g) for (x, _), g in zip(plan["train"], gold))
    out = {"dry_run": True, "task": args.task, "arms": {}, "general_train_first_tokens": tok.decode(gtr[0, :24]),
           "general_test_first_tokens": tok.decode(gte[0, :24]), "general_shape": list(gtr.shape),
           "train_test_text_disjoint_first_window": not bool((gtr[0] == gte[0]).all())}
    for a in ARMS:
        n_runs = len(lambda_grid(a)) * len(MT.LRS)
        steps = n_runs * max(MT.STEPS)
        out["arms"][a] = {"lambda_grid": lambda_grid(a), "runs": n_runs, "steps_total": steps,
                          "train_flops_estimate": 4 * MP.N_PARAMS * (ntok + GEN_TOKENS) * steps,
                          "params": MP.N_LAYERS * (896 + 4864 + (4864 + 1 if a != "kl" else 0))}
    gib = 2 ** 30
    out["memory_plan_gib"] = {"weights": round(MP.N_PARAMS * 4 / gib, 2),
                              "general_logits_and_logsoftmax_fp32": round(3 * GEN_TOKENS * 151936 * 4 / gib, 2),
                              "original_logprobs_fp32": round(GEN_TOKENS * 151936 * 4 / gib, 2),
                              "activations_general_backprop_estimate": 6.0, "limit_by_launcher": 30}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=MT.TASKS)
    ap.add_argument("--arms", default="kl,gate,gatekl")
    ap.add_argument("--agg", action="store_true")
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.agg:
        return run_agg(args)
    if not args.task:
        ap.error("--task is required (or --agg)")
    if args.dry_run:
        return dry_run(args)
    return run_task(args)


if __name__ == "__main__":
    sys.exit(main())
