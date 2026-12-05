#!/usr/bin/env python3
"""1.1-rmanchor §7: the general-text anchor term in the LoRA RegMean merge (arm lora2rm_awc of gate_stack.py).
Registered in records/results/2026-12-05_1.1_RegMean_앵커_계획.md, section "12-05 05:16 §7 ... 돌리는 꼴을 정함".

lora_regmean_check.solve_input (loraregmean_b4bcba6, unchanged) solves, per layer and per module INPUT (attn_in for q/k/v,
o_in, mlp_in for gate/up, down_in): Delta*^T = (G + lam I)^-1 sum_i G_i Delta_i^T, G = sum_g w_g X_g^T X_g (float64), lam =
0.01 tr(G)/d. Here the same G0 and right-hand sides are built ONCE with solve_input's own arithmetic (gram_and_rhs, a copy of
its first half), kept in CPU memory, and solved per l0:
    A(l0) = G0 + l0 G_text + lam I,  lam = 0.01 tr(G0)/d   (the ridge of G0, as in the rank-1 anchor arms)
    G_text = X_text^T X_text / rows_text, X_text = that input on the anchor text (the original model, every position)
solve(.., l0 = 0) = solve_input's solution bit for bit (self-test). G0 is kept in float64, G_text in float32 on the CPU (it is
only ever multiplied by l0 >= 1 and added to G0 in float64; the rounding is ~1e-7 relative, far under the ridge).
1.1-rmanchor G (registered 12-05 14:2x): strata() splits the anchor rows into a format stratum F and a content stratum C;
rows_gram() is anchor_gram on a row subset; solve_strat() solves A = G0 + lc G_C + lf G_F + lam I (G_F rebuilt in float64 from
the stored bf16 F rows; lc = lf = 0 is solve(l0 = 0) operation for operation; the uniform l0 is lc = l0 |C| / n,
lf = l0 |F| / n).
--selftest (CPU): python rm_anchor_lora.py --selftest (needs the code tree's lora_regmean_check importable).
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

RIDGE = 0.01


@torch.no_grad()
def gram_and_rhs(H, groups, mods, l, adapters, chunk):
    """lora_regmean_check.solve_input's G (float64) and right-hand sides {module: [in, out] float32}, the same operations
    in the same order; nothing is solved"""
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
                Am = ad["weights"][(m, l)][0]
                p = X.T @ (X @ Am.T)
                P[m] = p if P[m] is None else P[m] + p
            del X
        for m, p in P.items():
            Bm = ad["weights"][(m, l)][1]
            r = (p @ Bm.T) * (g["w"] * ad["scale"])
            rhs[m] = r if m not in rhs else rhs[m] + r
            del r
    return G, rhs


@torch.no_grad()
def anchor_gram(H, n_rows, chunk):
    """X^T X / rows over the first n_rows rows of H, float64 sums of float64 blocks (solve_input's arithmetic)"""
    d = H.shape[1]
    G = torch.zeros(d, d, device=H.device, dtype=torch.float64)
    for a in range(0, n_rows, chunk):
        Xd = H[a:min(n_rows, a + chunk)].double()
        G.addmm_(Xd.T, Xd)
        del Xd
    G.div_(float(n_rows))
    return G


@torch.no_grad()
def solve(G0, Gt, rhs, mods, l, l0, cholesky, dev):
    """({(module, l): Delta* [out, in] float32 on the CPU}, record) for one input at one l0; G0 float64, Gt float32 (CPU or
    GPU), rhs {module: [in, out]}"""
    A = G0.to(dev, torch.float64).clone()
    d = A.shape[0]
    tr = float(A.diagonal().sum())
    scale = tr / d
    lam = RIDGE * scale
    if l0:
        A.add_(Gt.to(dev, torch.float64), alpha=float(l0))
    A.diagonal().add_(lam)
    L, jit = cholesky(A, scale)
    del A
    out, rec = {}, {"d_in": d, "trace_over_d_G0": scale, "lambda": lam, "jitter": jit, "modules": {}}
    for m in mods:
        b = rhs.get(m)
        if b is None:
            raise RuntimeError(f"layer {l} {m}: no right-hand side")
        x = torch.cholesky_solve(b.to(dev).double(), L).float()
        D = x.T.contiguous()
        del x
        out[(m, l)] = D.to("cpu")
        rec["modules"][m] = {"fro": round(float(D.norm()), 6)}
        del D
    del L
    return out, rec


STRATA = ("tgt", "in")                  # 1.1-rmanchor G: which chat rows form the format stratum F


def strata(aseqs, kind):
    """1.1-rmanchor G: split the anchor rows (aseqs with "off", "n", and "codes" on the chat sequences = ood_eval.chat_sequence's
    cell codes of each token) into a format stratum F and a content stratum C (every other row, wiki included).
      kind "tgt": chat row p is in F when the NEXT token's code % 3 == 0 (format; ood_eval's by_target grouping: row p is
                  grouped by codes[p + 1]); the last row of a chat sequence has no next token in the anchor -> C.
      kind "in":  chat row p is in F when its OWN (input) token's code % 3 == 0 (1.1-rmanchor D's definition).
    Returns (rows_C, rows_F, record); rows are global anchor row indices (ascending). The record holds both definitions'
    counts and their overlap, whatever kind is used."""
    if kind not in STRATA:
        raise ValueError(f"stratum {kind!r} ({STRATA})")
    f_in, f_tg, n_chat, n_last, n_bnd, n_seq = set(), set(), 0, 0, 0, 0
    total = 0
    for x in aseqs:
        total += x["n"]
        c = x.get("codes")
        if c is None:
            continue
        if len(c) != x["n"] or len(x["ids"]) != x["n"]:
            raise RuntimeError(f"strata: {len(c)} codes for a chat sequence of {x['n']} rows")
        n_seq += 1
        for p in range(x["n"]):
            n_chat += 1
            n_bnd += int(c[p] % 3 == 2)
            if c[p] % 3 == 0:
                f_in.add(x["off"] + p)
            if p + 1 < x["n"]:
                if c[p + 1] % 3 == 0:
                    f_tg.add(x["off"] + p)
            else:
                n_last += 1
    F = sorted(f_tg if kind == "tgt" else f_in)
    if not F:
        raise RuntimeError("strata: empty format stratum")
    fs = set(F)
    C = [i for i in range(total) if i not in fs]
    rec = {"kind": kind, "rows_total": total, "rows_C": len(C), "rows_F": len(F), "rows_chat": n_chat, "chat_sequences": n_seq,
           "rows_wiki": total - n_chat, "F_in": len(f_in), "F_tgt": len(f_tg), "F_both": len(f_in & f_tg),
           "F_in_only": len(f_in - f_tg), "F_tgt_only": len(f_tg - f_in), "chat_last_rows_without_next": n_last,
           "boundary_rows_input": n_bnd,
           "rule": ("format = ood_eval.chat_sequence code % 3 == 0; tgt: of the NEXT token (by_target; the last row of each chat "
                    "sequence -> C), in: of the row's own token (by_input, D's rule); C = every other anchor row, wiki included"),
           "F_rows_sha256": AN_sha(json.dumps(F))}
    return C, F, rec


def AN_sha(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()


@torch.no_grad()
def rows_gram(H, rows, chunk):
    """1.1-rmanchor G: sum over the given rows (a long tensor on H's device) of x x^T / len(rows), float64 sums of float64 blocks
    (anchor_gram's arithmetic on a row subset)"""
    d = H.shape[1]
    G = torch.zeros(d, d, device=H.device, dtype=torch.float64)
    for c in rows.split(chunk):
        Xd = H.index_select(0, c).double()
        G.addmm_(Xd.T, Xd)
        del Xd
    G.div_(float(rows.numel()))
    return G


@torch.no_grad()
def solve_strat(G0, Gc, XF, rhs, mods, l, lc, lf, cholesky, dev):
    """1.1-rmanchor G: ({(module, l): Delta* [out, in] float32 on the CPU}, record) for one input at (lambda_cont, lambda_fmt):
        A = G0 + lc Gc + lf G_F + lam I,  G_F = X_F^T X_F / |F| (float64 from the stored bf16 rows X_F, on dev),
        lam = 0.01 tr(G0)/d (the ridge of G0, as solve). lc = lf = 0 is solve(.., l0 = 0) operation for operation."""
    A = G0.to(dev, torch.float64).clone()
    d = A.shape[0]
    tr = float(A.diagonal().sum())
    scale = tr / d
    lam = RIDGE * scale
    if lc:
        A.add_(Gc.to(dev, torch.float64), alpha=float(lc))
    if lf:
        Xd = XF.to(dev).double()
        GF = Xd.T @ Xd
        del Xd
        GF.div_(float(XF.shape[0]))
        A.add_(GF, alpha=float(lf))
        del GF
    A.diagonal().add_(lam)
    L, jit = cholesky(A, scale)
    del A
    out, rec = {}, {"d_in": d, "trace_over_d_G0": scale, "lambda": lam, "jitter": jit, "modules": {}}
    for m in mods:
        b = rhs.get(m)
        if b is None:
            raise RuntimeError(f"layer {l} {m}: no right-hand side")
        x = torch.cholesky_solve(b.to(dev).double(), L).float()
        D = x.T.contiguous()
        del x
        out[(m, l)] = D.to("cpu")
        rec["modules"][m] = {"fro": round(float(D.norm()), 6)}
        del D
    del L
    return out, rec


def delta_checksum(D):
    """1.1-rmanchor A: sum over modules of the float64 sum of squares of a dense set (equal iff re-solved identically,
    up to the vanishing chance of a collision); used to check a grid l0's re-solve against its validation-pass solve"""
    return float(sum(float(v.double().pow(2).sum()) for _, v in sorted(D.items(), key=lambda kv: (kv[0][1], kv[0][0]))))


def selftest():
    import regmean_check as R
    import lora_regmean_check as LR
    torch.manual_seed(0)
    res, ok_all = [], True

    def check(name, cond, detail=None):
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        res.append({"check": name, "ok": bool(cond), "detail": detail})

    d, r_, out_d, l = 40, 3, 24, 5
    mods = ("m1", "m2")
    nr, nc = 50, 70
    H = (torch.randn(2 * nr + nc, d) * torch.linspace(0.3, 2.5, d)).to(torch.bfloat16)
    H[0, 2] = 30.0
    groups = [{"name": "a", "rule": "a", "rows": torch.arange(0, nr), "w": 1.0 / nr},
              {"name": "b", "rule": "b", "rows": torch.arange(nr, 2 * nr), "w": 1.0 / nr},
              {"name": "controls", "rule": None, "rows": torch.arange(2 * nr, 2 * nr + nc), "w": 1.0 / nc}]
    adapters = {k: {"scale": 2.0, "weights": {(m, l): (torch.randn(r_, d) * 0.3, torch.randn(out_d, r_) * 0.3) for m in mods}}
                for k in ("a", "b")}
    ref, _ = LR.solve_input(H, groups, mods, l, adapters, 16)
    G0, rhs = gram_and_rhs(H, groups, mods, l, adapters, 16)
    B = torch.randn(5, d)
    Xt = (torch.randn(160, 5) @ B).to(torch.bfloat16)
    Gt = anchor_gram(Xt, Xt.shape[0], 16).float()
    s0, _ = solve(G0, Gt, rhs, mods, l, 0.0, R.cholesky, "cpu")
    check("l0 = 0 equals lora_regmean_check.solve_input bit for bit",
          all(torch.equal(s0[(m, l)], ref[(m, l)].cpu()) for m in mods),
          max(float((s0[(m, l)] - ref[(m, l)].cpu()).abs().max()) for m in mods))

    def anchor_out(D):
        return sum(float((Xt.float() @ D[(m, l)].T).norm()) for m in mods)

    base = anchor_out(s0)
    rel = {}
    for l0 in (1.0, 1e3, 1e8):
        sl, _ = solve(G0, Gt, rhs, mods, l, l0, R.cholesky, "cpu")
        rel[l0] = anchor_out(sl) / base
    s1a, _ = solve(G0, Gt, rhs, mods, l, 1.0, R.cholesky, "cpu")
    s1b, _ = solve(G0, Gt, rhs, mods, l, 1.0, R.cholesky, "cpu")
    check("1.1-rmanchor A: a re-solve at the same l0 is bit-identical (delta_checksum equal, tensors equal)",
          delta_checksum(s1a) == delta_checksum(s1b) and all(torch.equal(s1a[(m, l)], s1b[(m, l)]) for m in mods),
          delta_checksum(s1a))
    check("1.1-rmanchor A: delta_checksum separates l0 = 0 from l0 = 1", delta_checksum(s0) != delta_checksum(s1a),
          [delta_checksum(s0), delta_checksum(s1a)])
    check("anchor output falls as l0 grows", rel[1.0] > rel[1e3] > rel[1e8], rel)
    check("a very large l0 drives Delta to 0 on the anchor inputs", rel[1e8] < 1e-4, rel[1e8])
    s3, _ = solve(G0, Gt, rhs, mods, l, 1e3, R.cholesky, "cpu")
    X0 = H[:nr].float()
    keep = sum(float((X0 @ s3[(m, l)].T).norm()) for m in mods) / sum(float((X0 @ s0[(m, l)].T).norm()) for m in mods)
    check("l0 = 1e3: rule a's rows keep > 50 % of their l0 = 0 output", keep > 0.5, keep)
    # 1.1-rmanchor G: strata and the stratified solve
    seqs_ = [{"ids": [0] * 6, "n": 6, "off": 0}, {"ids": [0] * 5, "n": 5, "off": 6, "codes": [0, 3, 4, 4, 3]},
             {"ids": [0] * 4, "n": 4, "off": 11, "codes": [0, 6, 7, 6]}]
    cT, fT, rT = strata(seqs_, "tgt")
    cI, fI, rI = strata(seqs_, "in")
    check("G: strata by target / by input (toy codes)",
          fT == [6, 9, 11, 13] and fI == [6, 7, 10, 11, 12, 14] and len(cT) + len(fT) == 15 and rT["F_both"] == 2
          and rT["chat_last_rows_without_next"] == 2 and cI == [i for i in range(15) if i not in fI], [fT, fI, rT])
    Xa = (torch.randn(120, d) * 3).to(torch.bfloat16)
    Xa[:4] *= 20.0
    rows_all = torch.arange(120)
    rF = torch.tensor([0, 1, 2, 3, 17, 40, 41, 99])
    rC = torch.tensor([i for i in range(120) if i not in set(rF.tolist())])
    Gt64 = anchor_gram(Xa, 120, 16)
    Gc64 = rows_gram(Xa, rC, 16)
    GF64 = rows_gram(Xa, rF, 16)
    XF = Xa.index_select(0, rF)
    check("G: rows_gram over all rows = anchor_gram (to 1e-12)", float((rows_gram(Xa, rows_all, 16) - Gt64).abs().max())
          <= 1e-12 * float(Gt64.abs().max()), None)
    check("G: |C| Gc + |F| GF = n Gt (to 1e-12)", float((rC.numel() * Gc64 + rF.numel() * GF64 - 120 * Gt64).abs().max())
          <= 1e-12 * 120 * float(Gt64.abs().max()), None)
    z, _ = solve_strat(G0, Gc64.float(), XF, rhs, mods, l, 0.0, 0.0, R.cholesky, "cpu")
    check("G: lc = lf = 0 equals solve(l0 = 0) bit for bit", all(torch.equal(z[(m, l)], s0[(m, l)]) for m in mods), None)
    l0_ = 30.0
    u, _ = solve(G0, Gt64, rhs, mods, l, l0_, R.cholesky, "cpu")
    v, _ = solve_strat(G0, Gc64, XF, rhs, mods, l, l0_ * rC.numel() / 120, l0_ * rF.numel() / 120, R.cholesky, "cpu")
    dmax = max(float((u[(m, l)] - v[(m, l)]).abs().max() / u[(m, l)].abs().max()) for m in mods)
    check("G: the uniform-equivalent (lc, lf) reproduces the uniform l0 = 30 solve (float64 Grams, rel 1e-5)", dmax < 1e-5, dmax)
    Xf_, Xc_ = Xa.index_select(0, rF).float(), Xa.index_select(0, rC).float()

    def outn(D_, X_):
        return sum(float((X_ @ D_[(m, l)].T).norm()) for m in mods)
    w1, _ = solve_strat(G0, Gc64, XF, rhs, mods, l, 1.0, 1.0, R.cholesky, "cpu")
    w3, _ = solve_strat(G0, Gc64, XF, rhs, mods, l, 1.0, 1e3, R.cholesky, "cpu")
    rf_, rc_ = outn(w3, Xf_) / outn(w1, Xf_), outn(w3, Xc_) / outn(w1, Xc_)
    check("G: raising lf shrinks the output on F rows more than on C rows", rf_ < rc_ and rf_ < 0.5, [rf_, rc_])
    print(json.dumps({"tool": "rm_anchor_lora", "selftest": res, "ok": ok_all}, indent=1, default=str))
    return 0 if ok_all else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    print(__doc__)
