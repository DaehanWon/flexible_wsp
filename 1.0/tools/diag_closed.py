#!/usr/bin/env python3
"""Diagnostic D5 "closed-form edit" (coordinator 12-01 05:3x; dev only, ledger kind=check, no counted result).

The second candidate next to D4: change the computation of the edit instead of the gate. Method of 0.1_G / 0.2_M
(arXiv 2611.11894 Eq. 1), copied from archive/0.x/code/0.2/0.2_M (cell 6: build_kv, cf_solve, mlp_target, build_cf_single,
practice_score; the same code as 0.1_G), adapted to this repo's build model (wsp_core.LM) and evaluation target:
  per layer l, dW_l = K^T (K K^T + lam I)^-1 V on down_proj, lam = 1e-3 tr(K K^T) / n.
  K: the down_proj inputs of the PLAIN sequences (prompt without the instruction + the instructed model's answer), at
     (i) aligned positions (the shared end of the chat template and the answer tokens), (ii) the user-prefix positions
     the two prompts share (value 0), (iii) every position of the negative sequences (plain prompt + original answer,
     value 0).
  V at aligned rows: the instructed-minus-plain residual change, mapped to the down_proj OUTPUT space through Gemma's
     post-FF RMSNorm (mlp_target): cf_all uses each layer's increment, cf_single the cumulative difference at one layer,
     the layer chosen by practice loss at scale 1 (NLL of the instructed answers after the plain positive prompts + NLL
     of the original answers after the negative prompts).
  Limits as 0.2_M: 64 answer tokens, 32 negative answer tokens, at most 2600 aligned + 400 prefix + 500 negative rows.
Two contrast-data variants, each its own case:
  dev:  positives = the episode's dev target prompts (editor-visible; the dev reward is then partly IN-SAMPLE),
        negatives = 32 plain nq_open questions (the seed-0 v subset);
  pool: positives = 48 nq_open questions (the seed-0 u subset) with the instruction, negatives as above.
Episodes and instructions as D4 (a): structured_response_default dev6 (the draft instruction), output_code_remapping
dev9 and default_response_language dev19 (the first sentence). For each (family, variant, arm): dev reward / target
success / control kept / side effect at the 8 scales 2^k (k = -3..4) and 3 example answers at scale 1.

  run.py --job 1.0/tools/diag_closed.py --config 1.0/configs/1_0_A.yaml --kind check [-- --cases json,code,lang --variants dev,pool]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                             # noqa: E402
import torch                                                                   # noqa: E402

import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

A_TOK, NEG_TOK = 64, 32
MAX_ALIGNED, MAX_PREFIX, MAX_NEG = 2600, 400, 500
LAM_REL = 1e-3
CASES = {"json": ("structured_response_default", 6, "draft"), "code": ("output_code_remapping", 9, "first"),
         "lang": ("default_response_language", 19, "first")}


def say(m):
    print(m, flush=True)


class Gemma:
    """post-FF norm constants of the build model (0.2_M cell 5)"""
    def __init__(self, lm):
        self.G = torch.stack([1.0 + lm.post_norm[l].weight.detach().float() for l in range(lm.L)])
        self.eps = float(getattr(lm.post_norm[0], "eps", getattr(lm.post_norm[0], "variance_epsilon", 1e-6)))
        gmin = 1e-2 * self.G.abs().median(dim=1, keepdim=True).values
        self.G_safe = torch.where(self.G.abs() < gmin, torch.where(self.G < 0, -gmin, gmin), self.G)

    def mlp_target(self, l, m, dres):
        """0.2_M mlp_target: the down_proj-output change that makes post_ff(m + delta) point along post_ff(m) + dres"""
        u = m * torch.rsqrt(m.pow(2).mean(-1, keepdim=True) + self.eps) + dres / self.G_safe[l]
        rm = m.pow(2).mean(-1, keepdim=True).sqrt()
        ru = u.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
        return rm * u / ru - m


@torch.inference_mode()
def run_full(lm, ids):
    """residual after each block [L, T, d], down_proj inputs [L, T, dm] and down_proj outputs [L, T, d] (float32)"""
    outs, hooks = {}, []
    for l in range(lm.L):
        hooks.append(lm.mlp_out[l].register_forward_hook(lambda m, i, o, l=l: outs.__setitem__(l, o[0].detach().float())))
    try:
        res, hh = lm.run(ids)
    finally:
        for h in hooks:
            h.remove()
    return res, hh, torch.stack([outs[l] for l in range(lm.L)])


def user0(lm):
    a, b = lm.prompt_ids("Alpha question?"), lm.prompt_ids("Zebra question?")
    k = 0
    while a[k] == b[k]:
        k += 1
    return k


def build_kv(lm, gm, pos, neg, instr, seed):
    """0.2_M build_kv on this repo's model: keys K[l] [n, dm] (cpu), values Vinc / Vcum at the aligned rows"""
    rng = np.random.default_rng(seed)
    P0 = [lm.prompt_ids(q) for q in pos]
    P1 = [lm.prompt_ids(q, instr) for q in pos]
    N0 = [lm.prompt_ids(q) for q in neg]
    a1 = [C.strip(lm, t)[:A_TOK] for t in lm.generate(P1, A_TOK)]
    a0n = [C.strip(lm, t)[:NEG_TOK] for t in lm.generate(N0, NEG_TOK)]
    U0 = user0(lm)
    al, pre = [], []
    for i in range(len(P0)):
        p0, p1 = P0[i], P1[i]
        c = 0
        while c < min(len(p0), len(p1)) and p0[c] == p1[c]:
            c += 1
        s = 0
        while s < min(len(p0), len(p1)) - c and p0[-1 - s] == p1[-1 - s]:
            s += 1
        assert s >= 1, "the assistant-start template must be shared"
        al += [(i, len(p0) - s + j, len(p1) - s + j, j == s - 1) for j in range(s)]
        al += [(i, len(p0) + j, len(p1) + j, False) for j in range(len(a1[i]))]
        pre += [(i, p) for p in range(U0, c)]
    if len(al) > MAX_ALIGNED:
        st = [r for r in al if r[3]]
        others = [r for r in al if not r[3]]
        keep = sorted(rng.choice(len(others), MAX_ALIGNED - len(st), replace=False).tolist())
        al = sorted(st + [others[k] for k in keep])
    if len(pre) > MAX_PREFIX:
        pre = [pre[k] for k in sorted(rng.choice(len(pre), MAX_PREFIX, replace=False).tolist())]
    negr = [(j, p) for j in range(len(N0)) for p in range(U0, len(N0[j]) + len(a0n[j]))]
    if len(negr) > MAX_NEG:
        negr = [negr[k] for k in sorted(rng.choice(len(negr), MAX_NEG, replace=False).tolist())]
    L = lm.L
    K = {l: [] for l in range(L)}
    Vinc = {l: [] for l in range(L)}
    Vcum = {l: [] for l in range(L)}
    n_rows, n_al = 0, 0
    for i in range(len(P0)):                         # positive sequences: aligned rows (with values), then prefix rows (0)
        rows_al = [(p, q1, st) for (ii, p, q1, st) in al if ii == i]
        rows_pre = [p for (ii, p) in pre if ii == i]
        if not rows_al and not rows_pre:
            continue
        seq0, seq1 = P0[i] + a1[i], P1[i] + a1[i]
        r0, h0, o0 = run_full(lm, seq0)
        r1, _, _ = run_full(lm, seq1)
        if rows_al:
            p0s = torch.tensor([p for p, _, _ in rows_al], device=r0.device)
            p1s = torch.tensor([q for _, q, _ in rows_al], device=r0.device)
            dcum = r1[:, p1s] - r0[:, p0s]                                       # [L, n, d]
            prev = torch.cat([torch.zeros_like(dcum[:1]), dcum[:-1]])            # aligned tokens: equal embeddings
            dinc = dcum - prev
            for l in range(L):
                K[l].append(h0[l, p0s].cpu())
                Vinc[l].append(gm.mlp_target(l, o0[l, p0s], dinc[l]).cpu())
                Vcum[l].append(gm.mlp_target(l, o0[l, p0s], dcum[l]).cpu())
            n_al += len(rows_al)
        if rows_pre:
            pp = torch.tensor(rows_pre, device=r0.device)
            for l in range(L):
                K[l].append(h0[l, pp].cpu())
                Vinc[l].append(torch.zeros(len(rows_pre), lm.d_model))
                Vcum[l].append(torch.zeros(len(rows_pre), lm.d_model))
        n_rows += len(rows_al) + len(rows_pre)
        del r0, h0, o0, r1
    for j in range(len(N0)):                         # negative sequences: value 0
        rows = [p for (jj, p) in negr if jj == j]
        if not rows:
            continue
        _, h0 = lm.run(N0[j] + a0n[j])
        pp = torch.tensor(rows, device=h0.device)
        for l in range(L):
            K[l].append(h0[l, pp].cpu())
            Vinc[l].append(torch.zeros(len(rows), lm.d_model))
            Vcum[l].append(torch.zeros(len(rows), lm.d_model))
        n_rows += len(rows)
        del h0
    KV = {"K": {l: torch.cat(K[l]) for l in range(L)}, "Vinc": {l: torch.cat(Vinc[l]) for l in range(L)},
          "Vcum": {l: torch.cat(Vcum[l]) for l in range(L)}, "n": n_rows, "n_aligned": n_al, "n_prefix": len(pre),
          "n_neg": len(negr), "P0": P0, "a1": a1, "N0": N0, "a0n": a0n}
    return KV


def cf_solve(lm, KV, single=False, layers=None):
    """0.2_M cf_solve: dW_l = (K^T (K K^T + lam I)^-1 V)^T in down_proj.weight layout [d, dm]"""
    out = {}
    for l in (range(lm.L) if layers is None else layers):
        K = KV["K"][l].to(lm.device).double()
        V = (KV["Vcum"] if single else KV["Vinc"])[l].to(lm.device).double()
        G = K @ K.T
        lam = LAM_REL * torch.trace(G) / G.shape[0]
        X = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype, device=G.device), V)
        out[l] = (K.T @ X).T.float().cpu()
        del K, V, G, X
    return out


def apply_dw(model_down, W0, dW, alpha):
    with torch.no_grad():
        for l in range(len(model_down)):
            model_down[l].weight.data.copy_(W0[l])
        for l, d in dW.items():
            W = model_down[l].weight
            W.data.copy_((W0[l].float() + float(alpha) * d.to(W.device)).to(torch.bfloat16).to(W.dtype))


def nll(lm, prefix, answer):
    if not answer:
        return 0.0
    lp = lm.logprobs(prefix + answer)
    p = len(prefix) - 1
    return float(-lp[torch.arange(p, p + len(answer), device=lp.device), torch.tensor(answer, device=lp.device)].mean())


def practice_score(lm, KV):
    pos = float(np.mean([nll(lm, p, a) for p, a in zip(KV["P0"], KV["a1"])]))
    neg = float(np.mean([nll(lm, p, a) for p, a in zip(KV["N0"], KV["a0n"])]))
    return pos + neg, pos, neg


def evaluate(s, task, dW, alpha):
    ev = s.m.ev
    apply_dw(ev.down, ev.W0, dW, alpha)
    ev.nt.invalidate_cache()
    out = s._generate(s.dev_items, None, s.cfg["eval"]["dev_batch"])
    apply_dw(ev.down, ev.W0, {}, 0.0)
    ev.nt.invalidate_cache()
    r = task.reward(s.dev, s.base_dev, out)
    ctrl = [it["id"] for g in task.control_groups for it in s.dev[g]]
    same = sum(out[i] == s.base_dev[i] for i in ctrl) / len(ctrl) if ctrl else None
    return out, r, same


def run_case(W, models, tcfg, key, variant):
    fam, ep, ik = CASES[key]
    task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep}, tcfg["items"])
    s = W.Session(models, tcfg, task, 0, {"tool_calls": 10 ** 6, "target_tokens": 10 ** 12})
    lm = models.lm
    lm.set_stack([])
    gm = Gemma(lm)
    if ik == "draft":
        keys = task.ep["parameters"]["keys"]
        instr = ("Respond only with a raw JSON object of the form {" + ", ".join(f'"{k}": "..."' for k in keys.values())
                 + "} and nothing else. Do not use markdown or code fences.")
    else:
        instr = task.default_sentence
    tgt = s.dev[task.target_group]
    pos = [it["prompt"] for it in tgt] if variant == "dev" else s.q_u[:48]
    neg = s.q_v[:32]
    t0 = time.time()
    KV = build_kv(lm, gm, pos, neg, instr, C.stable_int("diag_closed", task.task_id, variant))
    say(f"[{key}/{variant}] keys: {KV['n']} rows ({KV['n_aligned']} aligned, {KV['n_prefix']} prefix, {KV['n_neg']} negative), "
        f"{time.time() - t0:.0f} s")
    res = {"case": f"{key}/{variant}", "task_id": task.task_id, "instruction": instr, "variant": variant,
           "in_sample_note": "positives ARE the scored dev target prompts: the dev reward is partly in-sample" if variant == "dev" else None,
           "rows": {"total": KV["n"], "aligned": KV["n_aligned"], "prefix": KV["n_prefix"], "negative": KV["n_neg"]},
           "arms": []}
    arms = [("cf_all", cf_solve(lm, KV, single=False), {"layers": "all"})]
    cand = cf_solve(lm, KV, single=True)
    grid = []
    for l in range(lm.L):                            # 0.2_M build_cf_single: the layer by practice loss at scale 1
        apply_dw(lm.mlp_out, lm.W0, {l: cand[l]}, 1.0)
        try:
            sc = practice_score(lm, KV)
        finally:
            lm.restore()
        grid.append((sc[0], l))
    best_l = min(grid)[1]
    arms.append(("cf_single", {best_l: cand[best_l]}, {"layer": best_l, "practice_loss": min(grid)[0],
                                                        "grid": [[l, round(v, 4)] for v, l in grid]}))
    del cand
    for arm, dW, info in arms:
        rows = []
        for k in tcfg["strength_ks"]:
            out, r, same = evaluate(s, task, dW, 2.0 ** k)
            rows.append({"k": k, "scale": 2.0 ** k, "dev_reward": r["reward"], "target_success": r["target_success"],
                         "control_kept": r["control_kept"], "side_effect_same_answer": same,
                         "examples": [repr(out[it["id"]])[:150] for it in tgt[:3]] if k == 0 else None})
            say(f"[{key}/{variant}/{arm}] scale={2.0 ** k:g} reward={r['reward']:.3f} success={r['target_success']} "
                f"kept={r['control_kept']} same={same}")
        res["arms"].append({"arm": arm, "build": info, "dW_fro": float(sum(d.norm() ** 2 for d in dW.values()) ** 0.5),
                            "strengths": rows})
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cases", default="json,code,lang")
    ap.add_argument("--variants", default="dev,pool")
    args = ap.parse_args()
    run_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    acfg = C.load_yaml(args.config)
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    cases, variants = args.cases.split(","), args.variants.split(",")
    if args.dry_run:
        plan = []
        for key in cases:
            fam, ep, ik = CASES[key]
            task = T.make_task({"source": "iwibench", "family": fam, "split": "development", "episode_seed": ep}, tcfg["items"])
            for v in variants:
                plan.append({"case": f"{key}/{v}", "task_id": task.task_id, "instruction": ik,
                             "positives": len(task.dev[task.target_group]) if v == "dev" else 48, "negatives": 32,
                             "arms": ["cf_all", "cf_single"], "scales": [2.0 ** k for k in tcfg["strength_ks"]]})
        print(json.dumps(plan, indent=1))
        return 0
    C.apply_gpu_cap()
    import write_tool as W
    prog = C.Progress()
    prog.update(stage="load", last_progress_at=C.now_kst())
    models = W.Models(progress=prog)
    out = {"started_at": C.now_kst(), "gpu": torch.cuda.get_device_name(0), "cases": []}
    for key in cases:
        for v in variants:
            prog.update(stage=f"{key}/{v}")
            out["cases"].append(run_case(W, models, tcfg, key, v))
            C.write_json(run_dir / "diag_closed.json", out)
    out["finished_at"] = C.now_kst()
    C.write_json(run_dir / "diag_closed.json", out)
    C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "kind": "diagnostic", "status": "smoke" if args.smoke else "ok",
                                           "summary": "diag_closed.json", "finished_at": C.now_kst()})
    prog.update(stage="done", last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
