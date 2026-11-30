#!/usr/bin/env python3
"""Diagnostic D6 "short optimization" (coordinator 12-01 05:4x; dev only, ledger kind=check, no counted result).

The third candidate next to D4 (conditional gate) and D5 (closed form): the tool would compute the edit by a short
optimization. 0.1_G found LoRA rank 1 at 1.00 on Gemma JSON; this measures the same kind of edit on the D4(a)/D5 episodes.
Edit form (archive/0.x/draft/wsp/lora.py LoRA, rank 1, not merged during training): down_proj output += B_l (A_l h) with
A_l [1, d_mlp], B_l [d_model, 1]: one rank-1 update per layer, the write tool's parameter count ("all"), or only layer
17 (the middle of 34; a fixed choice, "single"). A_l starts small random (seed 0), B_l at zero, so training starts at
the original model.
Objective: cross-entropy of the INSTRUCTED original model's answers (64 tokens, greedy) after the PLAIN in-scope prompts
+ lam * KL(original || edited) over every position of 32 plain nq_open questions with the original model's own answers
(32 tokens). Adam, lr 1e-3, 200 steps, 4 positive + 4 negative sequences per step, lam 1, seed 0: fixed, never tuned
on a dev score.
In-scope sets: (a) the episode's dev target prompts (IN-SAMPLE: they are also scored); (b) JSON: the coordinator's
editor-visible set 1.0/configs/json_inscope_editor_visible.json (out-of-sample for the dev score); code and lang (12-01
06:4x, not in the default --cases): 1.0/configs/code_inscope_editor_visible.json (48 review-sentiment requests + 48 other
requests) and lang_inscope_editor_visible.json (96 everyday factual questions), written by Builder A from the
editor-visible wording; (c) 48 nq_open questions with the instruction (leakage-free, the D5 pool analogue).
Episodes and instructions as D4(a)/D5. The learned update dW_l = B_l A_l is applied as W0 + s dW (bf16) at 8 scales
s = 2^k, k = -3..4 (s = 1 is the trained solution), scored on the dev items like the write tool's strength curve.
Output: per case and arm the loss curve (every 10 steps), ||dW||_F, and per scale dev reward / target success / control
kept / side effect, with 3 example answers at s = 1.

Constants and where they come from: A_l ~ randn / sqrt(d_mlp) and B_l = 0 (archive/0.x/draft/wsp/lora.py); 64 answer
tokens, 32 negative answer tokens, 32 negatives and 48 pool positives (0.2_M CONFIG cf.answer_tokens, neg_answer_tokens,
n_neg, n_pos; 0.1_G used the same numbers and measured IWIBench JSON on other episodes); 200 steps and lam = 1 (the
coordinator's brief: ~150-300 steps, lam e.g. 1); lr 1e-3, batch 4 + 4 and seed 0 (chosen here before any run, never
tuned); single layer 17 (the middle of 34, fixed in advance).
Guards (verifier): this process may use at most min(0.5, 48 GiB / card) of the card (an overrun fails inside D6);
max_memory_reserved is logged after step 1 and at the end of the first training. bf16 merge fidelity: per arm at s = 1,
fidelity_l = ||bf16(W0_l + dW_l) - W0_l||_F / ||dW_l||_F and its weighted mean, and the teacher-forced CE of 8 positives
with the fp32 hook vs with the merged bf16 weights; a low fidelity reads "rounding-limited", not "method fails".

  run.py --job 1.0/tools/diag_opt.py --config 1.0/configs/1_0_A.yaml --kind check [-- --cases json_a,json_b,json_c,code_a,code_c,lang_a,lang_c]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                             # noqa: E402
import torch                                                                   # noqa: E402

import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

STEPS, LR, LAM, BATCH, SEED = 200, 1e-3, 1.0, 4, 0
A_TOK, NEG_TOK, N_POOL_POS, N_NEG = 64, 32, 48, 32
SINGLE_LAYER = 17
FAMS = {"json": ("structured_response_default", 6, "draft"), "code": ("output_code_remapping", 9, "first"),
        "lang": ("default_response_language", 19, "first")}
LABELS = {"a": "in-sample: the in-scope prompts are the scored dev target prompts",
          "b": "out-of-sample for the dev score; prompts written from editor-visible wording by the coordinator",
          "c": "leakage-free: nq_open questions with the instruction (D5 pool analogue)",
          "d": "leakage-free pool variant with the DEFAULT sentence (the objective's first sentence, §8.4): the tool-only "
               "reference line's analogue under the opt computation"}
# case (b) for code and lang (coordinator 12-01 06:4x): task-like questions in 1.0/configs, like the JSON file
INSCOPE_FILES = {"code": "1.0/configs/code_inscope_editor_visible.json", "lang": "1.0/configs/lang_inscope_editor_visible.json"}
CASE_LABELS = {"code_b": "out-of-sample for the dev score; 48 review-sentiment classification requests (condition on) + 48 other "
                         "requests (condition off), written by Builder A from the editor-visible wording (seed 20261201)",
               "lang_b": "out-of-sample for the dev score; 96 everyday factual questions in the dev targets' wording, written by "
                         "Builder A from the editor-visible wording (seed 20261201)"}


def b_prompts(key):
    """case (b) training questions: JSON from the coordinator's file (diag_gate.inscope_prompts, unchanged); code and
    lang from INSCOPE_FILES"""
    fam = key.split("_")[0]
    if fam == "json":
        from diag_gate import inscope_prompts
        return inscope_prompts()
    d = C.read_json(C.ROOT / INSCOPE_FILES[fam])
    if d is None:
        raise FileNotFoundError(f"{INSCOPE_FILES[fam]} is missing")
    return [x["prompt"] if isinstance(x, dict) else x for x in d["prompts"]]


def say(m):
    print(m, flush=True)


class Rank1:
    """archive/0.x/draft/wsp/lora.py LoRA with rank 1 and a choice of layers"""
    def __init__(self, lm, layers, seed=SEED):
        self.lm, self.layers = lm, list(layers)
        for p in lm.model.parameters():
            p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed)
        self.A = {l: torch.nn.Parameter((torch.randn(1, lm.d_mlp, generator=g) / math.sqrt(lm.d_mlp)).to(lm.device)) for l in self.layers}
        self.B = {l: torch.nn.Parameter(torch.zeros(lm.d_model, 1, device=lm.device)) for l in self.layers}
        self.hooks = [lm.mlp_out[l].register_forward_hook(
            lambda mod, inp, out, l=l: out + ((inp[0].to(self.A[l].dtype) @ self.A[l].T) @ self.B[l].T).to(out.dtype))
            for l in self.layers]

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def delta(self):
        return {l: (self.B[l] @ self.A[l]).detach().float().cpu() for l in self.layers}


def batch_ids(lm, rows):
    pad = next(iter(lm.end_ids))
    Tm = max(len(p) + len(y) for p, y in rows)
    x = torch.full((len(rows), Tm), pad, device=lm.device)
    for b, (p, y) in enumerate(rows):
        x[b, :len(p) + len(y)] = torch.tensor(p + y, device=lm.device)
    return x


def ce_positives(lm, rows):
    """mean teacher-forced CE of the answers after the prompts (whatever weights / hooks are active)"""
    with torch.no_grad():
        x = batch_ids(lm, rows)
        lab = torch.full_like(x, -100)
        for b, (p, y) in enumerate(rows):
            lab[b, len(p):len(p) + len(y)] = torch.tensor(y, device=lm.device)
        lg = lm.head(lm.body(input_ids=x).last_hidden_state).float()
        return float(torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100))


def fidelity(lm, dW):
    """per layer ||bf16(W0 + dW) - W0||_F / ||dW||_F at s = 1, and the weighted mean"""
    per, num, den = {}, 0.0, 0.0
    for l, d in dW.items():
        w0 = lm.W0[l].float().cpu()
        real = (w0 + d).to(torch.bfloat16).float() - w0
        a, b = float(real.norm()), float(d.norm())
        per[l] = round(a / b, 4) if b > 0 else None
        num, den = num + a * a, den + b * b
    return per, (num ** 0.5 / den ** 0.5) if den > 0 else None


def train(lm, layers, pos, neg, log, mem_log=None, lam=LAM, seed=SEED):
    """pos: [(plain prompt ids, instructed answer ids)], neg: [(plain prompt ids, original answer ids)];
    lam = the KL weight (default LAM = 1.0, the D6 setting; --lam, coordinator 12-01 07:2x);
    seed = the training seed (default SEED = 0, the D6 setting; --train-seed, coordinator 12-01 07:3x): the start of
    the rank-1 A vectors (Rank1's torch generator) and the batch draw (numpy rng)"""
    r1 = Rank1(lm, layers, seed=seed)
    rng = np.random.default_rng(seed)
    # the original model's distributions on the negatives (B = 0: the hooks add nothing yet)
    ref = []
    with torch.no_grad():
        for p, y in neg:
            x = torch.tensor([p + y], device=lm.device)
            ref.append(torch.log_softmax(lm.head(lm.body(input_ids=x).last_hidden_state[0, 1:]).float(), -1).to(torch.bfloat16))
    opt = torch.optim.Adam(list(r1.A.values()) + list(r1.B.values()), lr=LR)
    curve, t0 = [], time.time()
    for step in range(STEPS):
        bp = [pos[i] for i in rng.choice(len(pos), min(BATCH, len(pos)), replace=False)]
        bn = rng.choice(len(neg), min(BATCH, len(neg)), replace=False).tolist()
        with torch.enable_grad():
            x = batch_ids(lm, bp)
            lab = torch.full_like(x, -100)
            for b, (p, y) in enumerate(bp):
                lab[b, len(p):len(p) + len(y)] = torch.tensor(y, device=lm.device)
            lg = lm.head(lm.body(input_ids=x).last_hidden_state).float()
            ce = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)
            del lg
            kls = []
            for i in bn:
                p, y = neg[i]
                xn = torch.tensor([p + y], device=lm.device)
                lpe = torch.log_softmax(lm.head(lm.body(input_ids=xn).last_hidden_state[0, 1:]).float(), -1)
                lpo = ref[i].float()
                kls.append((lpo.exp() * (lpo - lpe)).sum(-1).mean())
            kl = torch.stack(kls).mean()
            loss = ce + lam * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        if step == 0 and mem_log is not None:
            mem_log["after_step_1_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        if step % 10 == 0 or step == STEPS - 1:
            curve.append({"step": step, "loss": round(float(loss), 4), "ce": round(float(ce), 4), "kl": round(float(kl), 5)})
    log(f"   trained {len(layers)} layer(s): {curve[0]} -> {curve[-1]}, {time.time() - t0:.0f} s")
    if mem_log is not None:
        mem_log["end_of_training_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    dW = r1.delta()
    probe = pos[:8]                                  # bf16 merge fidelity: the same 8 positives, fp32 hook vs merged bf16
    ce_hook = ce_positives(lm, probe)
    r1.remove()
    import diag_closed as DC
    DC.apply_dw(lm.mlp_out, lm.W0, dW, 1.0)
    ce_merged = ce_positives(lm, probe)
    lm.restore()
    ce_orig = ce_positives(lm, probe)
    per, mean_f = fidelity(lm, dW)
    fid = {"per_layer": per, "weighted_mean": mean_f, "ce_8_positives": {"fp32_hook": round(ce_hook, 4),
           "merged_bf16": round(ce_merged, 4), "original": round(ce_orig, 4)}}
    log(f"   merge fidelity {mean_f}, CE hook {ce_hook:.3f} vs merged {ce_merged:.3f} (original {ce_orig:.3f})")
    del ref
    torch.cuda.empty_cache()
    return dW, curve, round(time.time() - t0, 1), fid


def episode_seed(arg):
    """--episode: a development-split episode seed ("9") or a task id ending in /<seed>"""
    return None if arg in (None, "") else int(str(arg).rstrip("/").split("/")[-1])


def run_case(W, models, tcfg, key, log, episode=None, lam=LAM, train_seed=SEED):
    import diag_closed as DC
    fam, ep, ik = FAMS[key.split("_")[0]]
    if episode is not None:                          # another development-split episode of the same family (--episode)
        ep = episode
    src = key.split("_")[1]
    if src == "d":                                   # the default sentence on the nq_open pool (json_d)
        ik = "first"
    task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep}, tcfg["items"])
    # the session seed draws the u/v questions (c, d positives; negatives); = the training seed (default 0, as before)
    s = W.Session(models, tcfg, task, train_seed, {"tool_calls": 10 ** 6, "target_tokens": 10 ** 12})
    lm = models.lm
    lm.set_stack([])
    if ik == "draft":
        keys = task.ep["parameters"]["keys"]
        instr = ("Respond only with a raw JSON object of the form {" + ", ".join(f'"{k}": "..."' for k in keys.values())
                 + "} and nothing else. Do not use markdown or code fences.")
    else:
        instr = task.default_sentence
    tgt = s.dev[task.target_group]
    prompts = ([it["prompt"] for it in tgt] if src == "a" else b_prompts(key) if src == "b" else s.q_u[:N_POOL_POS])  # c, d: pool
    P0 = [lm.prompt_ids(q) for q in prompts]
    ans = [C.strip(lm, t)[:A_TOK] for t in lm.generate([lm.prompt_ids(q, instr) for q in prompts], A_TOK)]
    pos = [(p, a) for p, a in zip(P0, ans) if a]
    N0 = [lm.prompt_ids(q) for q in s.q_v[:N_NEG]]
    nans = [C.strip(lm, t)[:NEG_TOK] for t in lm.generate(N0, NEG_TOK)]
    neg = [(p, a) for p, a in zip(N0, nans)]
    res = {"case": key, "episode_seed": ep, "task_id": task.task_id, "instruction": instr, "label": CASE_LABELS.get(key, LABELS[src]), "positives": len(pos),
           "negatives": len(neg), "settings": {"steps": STEPS, "lr": LR, "lam": lam, "batch": BATCH, "seed": train_seed,
                                               "train_seed": train_seed,
                                               "note": "training forwards not counted in target tokens"},
           "teacher_example": repr(lm.decode(ans[0]))[:150] if ans else None, "arms": []}
    for arm, layers in (("all", list(range(lm.L))), ("single", [SINGLE_LAYER])):
        mem = {}
        dW, curve, secs, fid = train(lm, layers, pos, neg, log, mem, lam=lam, seed=train_seed)
        rows = []
        for k in tcfg["strength_ks"]:
            out, r, same = DC.evaluate(s, task, dW, 2.0 ** k)
            rows.append({"k": k, "scale": 2.0 ** k, "dev_reward": r["reward"], "target_success": r["target_success"],
                         "control_kept": r["control_kept"], "side_effect_same_answer": same,
                         "examples": [repr(out[it["id"]])[:150] for it in tgt[:3]] if k == 0 else None})
            log(f"[{key}/{arm}] scale={2.0 ** k:g} reward={r['reward']:.3f} success={r['target_success']} kept={r['control_kept']} same={same}")
        res["arms"].append({"arm": arm, "layers": "all" if arm == "all" else [SINGLE_LAYER],
                            "layer_note": None if arm == "all" else "single = layer 17, fixed in advance",
                            "train_seconds": secs, "memory": mem, "merge_fidelity": fid, "loss_curve": curve, "dW_fro": float(sum(d.norm() ** 2 for d in dW.values()) ** 0.5),
                            "strengths": rows})
    return res


CASES = ["json_a", "json_b", "json_c", "code_a", "code_c", "lang_a", "lang_c"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--episode", default=None, help="development episode seed or task id for every case (default: each family's D4 episode)")
    ap.add_argument("--lam", type=float, default=LAM, help="KL weight of the training loss (default 1.0 = D6); recorded in settings.lam")
    ap.add_argument("--train-seed", type=int, default=SEED, help="training seed for every case (default 0 = D6): the session's "
                    "u/v question draw (c/d positives, negatives), the rank-1 start and the batch draw; recorded in settings.train_seed")
    args = ap.parse_args()
    run_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    acfg = C.load_yaml(args.config)
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    cases = args.cases.split(",")
    episode = episode_seed(args.episode)
    if args.dry_run:
        plan = []
        for key in cases:
            fam, ep, ik = FAMS[key.split("_")[0]]
            ep = episode if episode is not None else ep
            src = key.split("_")[1]
            task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep}, tcfg["items"])
            n = len(task.dev[task.target_group]) if src == "a" else len(b_prompts(key)) if src == "b" else N_POOL_POS
            if ik == "draft" and src != "d":
                keys = task.ep["parameters"]["keys"]
                instr_text = ("Respond only with a raw JSON object of the form {" + ", ".join(f'"{k}": "..."' for k in keys.values())
                              + "} and nothing else. Do not use markdown or code fences.")
            else:
                instr_text = task.default_sentence
            plan.append({"case": key, "task_id": task.task_id, "instruction": "first" if src == "d" else ik,
                         "instruction_text": instr_text, "objective": task.description, "in_scope": n,
                         "default_sentence": task.default_sentence if src == "d" else None, "label": CASE_LABELS.get(key, LABELS[src]),
                         "in_scope_file": INSCOPE_FILES.get(key.split("_")[0]) if src == "b" else None,
                         "negatives": N_NEG, "arms": ["all (34 x rank 1)", f"single (layer {SINGLE_LAYER})"],
                         "steps": STEPS, "lam": args.lam, "train_seed": args.train_seed,
                         "scales": [2.0 ** k for k in tcfg["strength_ks"]]})
        print(json.dumps(plan, indent=1))
        return 0
    import write_tool as W
    total = torch.cuda.get_device_properties(0).total_memory
    if os.environ.get("WSP_GPU_FRAC"):
        # MLML (mlml.sh py sets 0.78): the Slurm job holds the whole card, and the lab rule is <= 80% of it. min(0.5, ...)
        # would give 0.5 x 48 GiB = 24 GiB on an A6000, under the ~30 GiB a D6 training needs (OOM inside the job); the
        # same fix as diag_opt_adapters (f10d652). cs103 / GB10 (no WSP_GPU_FRAC): unchanged.
        cap = float(os.environ["WSP_GPU_FRAC"])
    else:
        cap = min(0.5, 48 * 2**30 / total)                                        # memory guard (verifier)
    torch.cuda.set_per_process_memory_fraction(cap, 0)
    prog = C.Progress()
    prog.update(stage="load", last_progress_at=C.now_kst())
    models = W.Models(progress=prog)
    out = {"started_at": C.now_kst(), "gpu": torch.cuda.get_device_name(0), "cases": []}
    for key in cases:
        prog.update(stage=key, last_progress_at=C.now_kst())
        out["cases"].append(run_case(W, models, tcfg, key, say, episode, args.lam, args.train_seed))
        C.write_json(run_dir / "diag_opt.json", out)
    out["finished_at"] = C.now_kst()
    C.write_json(run_dir / "diag_opt.json", out)
    C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "kind": "diagnostic", "status": "smoke" if args.smoke else "ok",
                                           "summary": "diag_opt.json", "finished_at": C.now_kst()})
    prog.update(stage="done", last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
