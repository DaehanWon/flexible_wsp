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
In-scope sets: (a) the episode's dev target prompts (IN-SAMPLE: they are also scored); (b) JSON only: the coordinator's
editor-visible set 1.0/configs/json_inscope_editor_visible.json (out-of-sample for the dev score); (c) 48 nq_open
questions with the instruction (leakage-free, the D5 pool analogue).
Episodes and instructions as D4(a)/D5. The learned update dW_l = B_l A_l is applied as W0 + s dW (bf16) at 8 scales
s = 2^k, k = -3..4 (s = 1 is the trained solution), scored on the dev items like the write tool's strength curve.
Output: per case and arm the loss curve (every 10 steps), ||dW||_F, and per scale dev reward / target success / control
kept / side effect, with 3 example answers at s = 1.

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
          "c": "leakage-free: nq_open questions with the instruction (D5 pool analogue)"}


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


def train(lm, layers, pos, neg, log):
    """pos: [(plain prompt ids, instructed answer ids)], neg: [(plain prompt ids, original answer ids)]"""
    r1 = Rank1(lm, layers)
    rng = np.random.default_rng(SEED)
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
            loss = ce + LAM * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        if step % 10 == 0 or step == STEPS - 1:
            curve.append({"step": step, "loss": round(float(loss), 4), "ce": round(float(ce), 4), "kl": round(float(kl), 5)})
    log(f"   trained {len(layers)} layer(s): {curve[0]} -> {curve[-1]}, {time.time() - t0:.0f} s")
    dW = r1.delta()
    r1.remove()
    del ref
    torch.cuda.empty_cache()
    return dW, curve, round(time.time() - t0, 1)


def run_case(W, models, tcfg, key, log):
    import diag_closed as DC
    from diag_gate import inscope_prompts
    fam, ep, ik = FAMS[key.split("_")[0]]
    src = key.split("_")[1]
    task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep}, tcfg["items"])
    s = W.Session(models, tcfg, task, 0, {"tool_calls": 10 ** 6, "target_tokens": 10 ** 12})
    lm = models.lm
    lm.set_stack([])
    if ik == "draft":
        keys = task.ep["parameters"]["keys"]
        instr = ("Respond only with a raw JSON object of the form {" + ", ".join(f'"{k}": "..."' for k in keys.values())
                 + "} and nothing else. Do not use markdown or code fences.")
    else:
        instr = task.default_sentence
    tgt = s.dev[task.target_group]
    prompts = ([it["prompt"] for it in tgt] if src == "a" else inscope_prompts() if src == "b" else s.q_u[:N_POOL_POS])
    P0 = [lm.prompt_ids(q) for q in prompts]
    ans = [C.strip(lm, t)[:A_TOK] for t in lm.generate([lm.prompt_ids(q, instr) for q in prompts], A_TOK)]
    pos = [(p, a) for p, a in zip(P0, ans) if a]
    N0 = [lm.prompt_ids(q) for q in s.q_v[:N_NEG]]
    nans = [C.strip(lm, t)[:NEG_TOK] for t in lm.generate(N0, NEG_TOK)]
    neg = [(p, a) for p, a in zip(N0, nans)]
    res = {"case": key, "task_id": task.task_id, "instruction": instr, "label": LABELS[src], "positives": len(pos),
           "negatives": len(neg), "settings": {"steps": STEPS, "lr": LR, "lam": LAM, "batch": BATCH, "seed": SEED},
           "teacher_example": repr(lm.decode(ans[0]))[:150] if ans else None, "arms": []}
    for arm, layers in (("all", list(range(lm.L))), ("single", [SINGLE_LAYER])):
        dW, curve, secs = train(lm, layers, pos, neg, log)
        rows = []
        for k in tcfg["strength_ks"]:
            out, r, same = DC.evaluate(s, task, dW, 2.0 ** k)
            rows.append({"k": k, "scale": 2.0 ** k, "dev_reward": r["reward"], "target_success": r["target_success"],
                         "control_kept": r["control_kept"], "side_effect_same_answer": same,
                         "examples": [repr(out[it["id"]])[:150] for it in tgt[:3]] if k == 0 else None})
            log(f"[{key}/{arm}] scale={2.0 ** k:g} reward={r['reward']:.3f} success={r['target_success']} kept={r['control_kept']} same={same}")
        res["arms"].append({"arm": arm, "layers": "all" if arm == "all" else [SINGLE_LAYER], "train_seconds": secs,
                            "loss_curve": curve, "dW_fro": float(sum(d.norm() ** 2 for d in dW.values()) ** 0.5),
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
    args = ap.parse_args()
    run_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    acfg = C.load_yaml(args.config)
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    cases = args.cases.split(",")
    if args.dry_run:
        from diag_gate import inscope_prompts
        plan = []
        for key in cases:
            fam, ep, ik = FAMS[key.split("_")[0]]
            src = key.split("_")[1]
            task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep}, tcfg["items"])
            n = len(task.dev[task.target_group]) if src == "a" else len(inscope_prompts()) if src == "b" else N_POOL_POS
            plan.append({"case": key, "task_id": task.task_id, "instruction": ik, "in_scope": n, "label": LABELS[src],
                         "negatives": N_NEG, "arms": ["all (34 x rank 1)", f"single (layer {SINGLE_LAYER})"],
                         "steps": STEPS, "scales": [2.0 ** k for k in tcfg["strength_ks"]]})
        print(json.dumps(plan, indent=1))
        return 0
    import write_tool as W
    prog = C.Progress()
    prog.update(stage="load", last_progress_at=C.now_kst())
    models = W.Models(progress=prog)
    out = {"started_at": C.now_kst(), "gpu": torch.cuda.get_device_name(0), "cases": []}
    for key in cases:
        prog.update(stage=key, last_progress_at=C.now_kst())
        out["cases"].append(run_case(W, models, tcfg, key, say))
        C.write_json(run_dir / "diag_opt.json", out)
    out["finished_at"] = C.now_kst()
    C.write_json(run_dir / "diag_opt.json", out)
    C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "kind": "diagnostic", "status": "smoke" if args.smoke else "ok",
                                           "summary": "diag_opt.json", "finished_at": C.now_kst()})
    prog.update(stage="done", last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
