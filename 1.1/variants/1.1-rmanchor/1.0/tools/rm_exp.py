#!/usr/bin/env python3
"""1.1-rmanchor B and C (registered 12-05 09:41 in records/results/2026-12-05_1.1_RegMean_앵커_계획.md): the math of the
anchor-exposure diagnostic (1.1_RMAEXP) and the per-rule merge residual (1.1_RMACONF), from Grams and edits only.

Every edit is written in one form: Delta = sum_j c_j w_j^T, c_j in the OUTPUT space, w_j in the INPUT space; the quadratic
form tr(Delta G Delta^T) = sum_jk (c_j . c_k) (w_j^T G w_k) = sum(C^T C * W^T G W).
  rank-1 (v9 edits on down_proj): one term per stored entry e of the rule at layer l, c = s_e u_e, w = v_e
  LoRA (B [out, r], A [r, in], scale): c_j = scale B[:, j], w_j = A[j, :]
B  exposure e_i = sum_{layers, modules} tr(Delta G_text Delta^T) / sum_{layers, modules} tr(Delta G_i Delta^T),
   G_text = the anchor rows' X^T X / rows (the merge runs' G_text), G_i = rule i's own rows' X^T X / rows (its RegMean group)
   auxiliary: the share of the input-side energy ||Delta Q_k||_F^2 / ||Delta||_F^2 in the top-k eigenvectors Q_k of G_text
C  residual r_i = sum_l tr((Delta* - Delta_i) G_i (Delta* - Delta_i)^T) / sum_l tr(Delta_i G_i Delta_i^T), Delta* the merged
   change of the layer (every merged entry: c = s_e u_e, w = vt_e), Delta_i rule i's own stored change; = regmean_check's
   "objective" rule_rel_residual (diagnose num / den), self-tested against regmean_check.diagnose
--selftest (CPU): python rm_exp.py --selftest (needs regmean_check importable for the diagnose comparison)
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
TOPK = (16, 64, 256)


@torch.no_grad()
def proj_gram(H, rows, W, chunk):
    """W^T (X^T X / n) W over the rows `rows` of H (float32 products X W, summed in float64), n = len(rows)"""
    k = W.shape[1]
    M = torch.zeros(k, k, dtype=torch.float64, device=W.device)
    n = int(rows.numel())
    if n == 0:
        return M, 0
    for c in rows.split(chunk):
        P = H.index_select(0, c).float() @ W
        Pd = P.double()
        M.addmm_(Pd.T, Pd)
        del P, Pd
    return M / n, n


@torch.no_grad()
def proj_gram_all(H, n_rows, W, chunk):
    """the same over the first n_rows rows of H"""
    k = W.shape[1]
    M = torch.zeros(k, k, dtype=torch.float64, device=W.device)
    for a in range(0, n_rows, chunk):
        Pd = (H[a:min(n_rows, a + chunk)].float() @ W).double()
        M.addmm_(Pd.T, Pd)
        del Pd
    return M / max(1, n_rows)


def quad(M, C):
    """sum(C^T C * M): tr(Delta G Delta^T) for Delta = C W^T and M = W^T G W"""
    Cd = C.double()
    return float(((Cd.T @ Cd) * M).sum())


def eig_top(G, ks=TOPK):
    """{k: Q_k [d, k]} top-k eigenvectors of a symmetric G (float64 eigh)"""
    ev, V = torch.linalg.eigh(G.double())
    order = torch.argsort(ev, descending=True)
    return {k: V[:, order[:min(k, V.shape[1])]].contiguous() for k in ks}


def sub_share_terms(C, W, Qs):
    """({k: ||Delta Q_k||^2}, ||Delta||_F^2) for Delta = C W^T"""
    tot = quad((W.double().T @ W.double()), C)
    out = {}
    for k, Q in Qs.items():
        P = W.double().T @ Q.to(W.device)
        out[k] = quad(P @ P.T, C)
    return out, tot


def selftest():
    import regmean_check as R
    torch.manual_seed(0)
    res, ok_all = [], True

    def check(name, cond, detail=None):
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        res.append({"check": name, "ok": bool(cond), "detail": detail})

    # B: exposure on a toy with a known G (hand value)
    d, do = 6, 4
    u, v = torch.randn(do), torch.randn(d)
    Gt = torch.diag(torch.tensor([4.0, 1.0, 0.5, 0.0, 2.0, 3.0], dtype=torch.float64))
    Gi = torch.diag(torch.tensor([1.0, 2.0, 3.0, 1.0, 1.0, 0.5], dtype=torch.float64))
    s = 1.7
    C, W = (s * u)[:, None], v[:, None]
    e = quad(W.double().T @ Gt @ W.double(), C) / quad(W.double().T @ Gi @ W.double(), C)
    hand = float((v.double() ** 2 * Gt.diagonal()).sum() / (v.double() ** 2 * Gi.diagonal()).sum())
    Dl = (s * torch.outer(u, v)).double()
    dense = float(torch.trace(Dl @ Gt @ Dl.T) / torch.trace(Dl @ Gi @ Dl.T))
    check("B: rank-1 exposure = v^T G_text v / v^T G_i v (hand) = dense tr ratio", abs(e - hand) < 1e-12 and abs(e / dense - 1) < 1e-6,
          {"e": e, "hand": hand, "dense": dense})
    # LoRA form: Delta = scale B A
    r = 3
    A, B = torch.randn(r, d), torch.randn(do, r)
    sc = 2.0
    Dl = (sc * B @ A).double()
    C, W = sc * B, A.T
    Xt, Xi = torch.randn(50, d), torch.randn(30, d)
    Mt = proj_gram_all(Xt, 50, W, 7)
    Mi, n = proj_gram(Xi, torch.arange(30), W, 7)
    e = quad(Mt, C) / quad(Mi, C)
    Gtx, Gix = Xt.double().T @ Xt.double() / 50, Xi.double().T @ Xi.double() / 30
    dense = float(torch.trace(Dl @ Gtx @ Dl.T) / torch.trace(Dl @ Gix @ Dl.T))
    check("B: LoRA exposure from row projections = dense tr(Delta G Delta^T) ratio", abs(e / dense - 1) < 1e-5 and n == 30,
          {"e": e, "dense": dense})
    # eigen share: Delta whose input side lies in the top eigenvector has share 1 at k >= 1
    Gd = torch.diag(torch.tensor([9.0, 1.0, 1e-3, 1e-3, 1e-3, 1e-3], dtype=torch.float64))
    Qs = eig_top(Gd, (1, 2))
    w0 = torch.zeros(d)
    w0[0] = 1.0
    sh, tot = sub_share_terms(torch.randn(do, 1), w0[:, None], Qs)
    w1 = torch.zeros(d)
    w1[3] = 1.0
    sh1, tot1 = sub_share_terms(torch.randn(do, 1), w1[:, None], Qs)
    check("B: top-k share is 1 inside the top eigenvector and 0 outside", abs(sh[1] / tot - 1) < 1e-12 and sh1[2] / tot1 < 1e-12,
          {"in": sh[1] / tot, "out": sh1[2] / tot1})
    # C: residual = regmean_check.diagnose's num / den, and 0 when one rule is merged alone without controls (ridge -> 0)
    d, m = 24, 3
    H = (torch.randn(160, d) * torch.linspace(0.3, 2.0, d)).to(torch.bfloat16)
    groups = [{"name": "a", "rule": "a", "rows": torch.arange(0, 60), "w": 1 / 60},
              {"name": "b", "rule": "b", "rows": torch.arange(60, 120), "w": 1 / 60},
              {"name": "controls", "rule": None, "rows": torch.arange(120, 160), "w": 1 / 40}]
    ents = [{"rule": "a" if j < 2 else "b", "i": j, "u": torch.randn(8), "v": torch.randn(d), "s": 1.0 + j} for j in range(m)]
    prim = R.parse_variants("ridge:0.01")[0]
    pos0 = torch.zeros(160, dtype=torch.bool)
    V, vt, _, _ = R.merge_layer(H, groups, ents, [prim], pos0, 32, gram="mixed")
    diag, _ = R.diagnose(H, groups, ents, V, vt, 32)
    U = torch.stack([e["u"] for e in ents], 1)
    sv = torch.tensor([float(e["s"]) for e in ents])
    VT = vt[prim["name"]]
    ok_c, det = True, {}
    for g in groups[:2]:
        own = [j for j, e in enumerate(ents) if e["rule"] == g["rule"]]
        Wc = torch.cat([VT, V[:, own]], 1)
        Cc = torch.cat([U * sv, -(U[:, own] * sv[own])], 1)
        Mi, _ = proj_gram(H, g["rows"], Wc, 32)
        Mo, _ = proj_gram(H, g["rows"], V[:, own], 32)
        rr = quad(Mi, Cc) / quad(Mo, U[:, own] * sv[own])
        ref = diag[prim["name"]]["num"][g["name"]] / diag[prim["name"]]["den"][g["name"]]
        det[g["name"]] = {"here": rr, "diagnose": ref}
        ok_c = ok_c and abs(rr / ref - 1) < 1e-4
    check("C: residual = regmean_check.diagnose num / den (the objective's rule_rel_residual)", ok_c, det)
    g1 = [{"name": "a", "rule": "a", "rows": torch.arange(0, 60), "w": 1 / 60}]
    e1 = [e for e in ents if e["rule"] == "a"]
    tiny = R.parse_variants("ridge:1e-9")[0]
    V1, vt1, _, _ = R.merge_layer(H, g1, e1, [tiny], pos0, 32, gram="float64")
    W1 = torch.cat([vt1[tiny["name"]], V1], 1)
    U1 = torch.stack([e["u"] for e in e1], 1)
    s1 = torch.tensor([float(e["s"]) for e in e1])
    C1 = torch.cat([U1 * s1, -(U1 * s1)], 1)
    M1, _ = proj_gram(H, g1[0]["rows"], W1, 32)
    Mo, _ = proj_gram(H, g1[0]["rows"], V1, 32)
    r1 = quad(M1, C1) / quad(Mo, U1 * s1)
    check("C: a single rule merged alone (no controls, ridge 1e-9) has residual ~0", r1 < 1e-6, r1)
    print(json.dumps({"tool": "rm_exp", "selftest": res, "ok": ok_all}, indent=1, default=str))
    return 0 if ok_all else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    print(__doc__)
