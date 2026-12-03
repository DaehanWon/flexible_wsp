# CPU-only static/unit check of the v9nLns overlay (no model, no GPU): run from the staged 1.0/tools with
# CUDA_VISIBLE_DEVICES empty. argv[1] = path of v9nL's write_tool.py (reference), argv[2] = "eigh" to also build P for layer 4
# from the real C cache (CPU eigh).
import importlib.util
import sys
import types

import numpy as np
import torch

assert not torch.cuda.is_available(), "this check must not see a GPU"
torch.manual_seed(0)
import write_tool as W

spec = importlib.util.spec_from_file_location("write_tool_v9nL", sys.argv[1])
W0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W0)


class Body(torch.nn.Module):
    def __init__(s, V, dm, dmlp, L):
        super().__init__()
        s.emb = torch.nn.Embedding(V, dm)
        s.up = torch.nn.ModuleList([torch.nn.Linear(dm, dmlp, bias=False) for _ in range(L)])
        s.down = torch.nn.ModuleList([torch.nn.Linear(dmlp, dm, bias=False) for _ in range(L)])

    def forward(s, input_ids):
        h = s.emb(input_ids)
        for u, d in zip(s.up, s.down):
            h = h + d(torch.nn.functional.gelu(u(h)))
        return types.SimpleNamespace(last_hidden_state=h)


class LM:
    def __init__(s):
        V, dm, dmlp, L = 50, 16, 32, 6
        s.body = Body(V, dm, dmlp, L)
        s.headm = torch.nn.Linear(dm, V, bias=False)
        s.model = torch.nn.ModuleList([s.body, s.headm])
        s.L, s.d_mlp, s.d_model, s.device = L, dmlp, dm, "cpu"
        s.mlp_out = list(s.body.down)
        s.end_ids = {1}

    def head(s, h):
        return s.headm(h)


lm = LM()
rows = [([2, 3, 4, 5], [6, 7, 1], 0), ([2, 8, 9], [10, 11, 1], 1), ([3, 4, 12], [13, 1], 0), ([5, 6], [14, 15, 1], 0)]
neg = [[2, 3, 4, 20, 21], [5, 6, 7, 22], [8, 9, 23, 24, 25], [30, 31, 32]]
ref = []
with torch.no_grad():
    for n in neg:
        lp = torch.log_softmax(lm.head(lm.body(input_ids=torch.tensor([n])).last_hidden_state[0]).float(), -1)
        ref.append(lp[W.kl_rows(len(n), True)])
Ls = [2, 3, 4]
oc = {"steps": 30, "batch": 2, "neg_batch": 2, "lr": 0.05, "lam": 1.0, "keep_end": True, "_layers": Ls}

# 1. no projection: bit-identical to v9nL's train_rank1
e_new, c_new, n_new = W.train_rank1(lm, rows, neg, ref, dict(oc), 1234)
e_old, c_old, n_old = W0.train_rank1(lm, rows, neg, ref, dict(oc), 1234)
same = all(torch.equal(a["u"], b["u"]) and torch.equal(a["v"], b["v"]) and a["layer"] == b["layer"] for a, b in zip(e_new, e_old))
assert same and c_new == c_old and n_new == n_old and len(e_new) == len(e_old) == 3, "no-projection path differs from v9nL"
assert all(set(e) == {"layer", "u", "v"} for e in e_new)
print("1 ok: without _proj the edits, curve and tokens equal v9nL's exactly")

# 2. train mode: v = P w, keys outside the null space untouched
g = torch.Generator().manual_seed(7)
P = {}
for l in Ls:
    Q, _ = torch.linalg.qr(torch.randn(32, 32, generator=g))
    Us = Q[:, :20]
    P[l] = (Us @ Us.T).float()
e_ns, c_ns, _ = W.train_rank1(lm, rows, neg, ref, dict(oc, _proj=P), 1234)
for e in e_ns:
    v, Pl = e["v"], P[e["layer"]]
    assert torch.allclose(Pl @ v, v, atol=1e-5), "v is not in the range of P"
    k = (torch.eye(32) - Pl) @ torch.randn(32, generator=g)
    assert abs(float(v @ k)) < 1e-4 * float(v.norm() * k.norm()) + 1e-6, "v . k != 0 for a kept key"
    assert 0 < e["proj_ratio"] <= 1 + 1e-6 and e["v_norm_before"] > 0
    assert float(e["u"].norm()) > 0, "u did not train"
print(f"2 ok: train mode v in range(P), v.k = 0 off the null space; loss {c_ns[0]['loss']} -> {c_ns[-1]['loss']}; "
      f"ratios {[round(e['proj_ratio'], 3) for e in e_ns]}")
# the same draw: with P = I the projected path equals the plain one up to float rounding
e_id, _, _ = W.train_rank1(lm, rows, neg, ref, dict(oc, _proj={l: torch.eye(32) for l in Ls}), 1234)
dv = max(float((a["v"] - b["v"]).abs().max()) for a, b in zip(e_id, e_new))
assert dv < 1e-4, f"P = I differs from the plain path by {dv}"
print(f"2b ok: P = I gives the plain edit (max |dv| {dv:.2e})")

# 3. post mode
e_p = [W.ns_project(e, P[e["layer"]]) for e in e_new]
for a, b in zip(e_p, e_new):
    assert torch.allclose(a["v"], P[a["layer"]] @ b["v"]) and torch.equal(a["u"], b["u"])
    assert abs(a["proj_ratio"] - float((P[a["layer"]] @ b["v"]).norm() / b["v"].norm())) < 1e-6
print(f"3 ok: post mode v <- P v; ratios {[round(e['proj_ratio'], 3) for e in e_p]}")

# 4. edits.npz keys
fake = types.SimpleNamespace(stack=[{"edits": e_p, "scale": 2.0}])
z = W.Session.edits_tensors(fake)
want = {f"s0_{t}_L{l}" for l in Ls for t in ("u", "v", "projratio")} | {"s0_scale"}
assert set(z) == want and z["s0_projratio_L2"].shape == (), sorted(z)
import re
RU, RV, RS = re.compile(r"^s(\d+)_u_L(\d+)$"), re.compile(r"^s(\d+)_v_L(\d+)$"), re.compile(r"^s(\d+)_scale$")
LK = re.compile(r"^(?:s(\d+)_)?([AB])_([a-z_]+)_L(\d+)$")
assert not any(RU.match(k) or RV.match(k) or RS.match(k) or LK.match(k) for k in z if "projratio" in k)
z_old = W.Session.edits_tensors(types.SimpleNamespace(stack=[{"edits": e_new, "scale": 2.0}]))
assert set(z_old) == want - {f"s0_projratio_L{l}" for l in Ls}
print("4 ok: edits.npz keys", sorted(z))

# 5. run_1_1_auto registration
import run_1_1_auto as R
assert R.version_of("v9nLns_auto") == "v9nLns" and R.version_of("v9nLnsp_auto") == "v9nLnsp"
assert R.V9NL_LAYERS["v9nLns"] == R.V9NL_LAYERS["v9nLnsp"] == R.V9NL_LAYERS["v9nL412"] == list(range(4, 13))
assert R.V9NLNS_MODE == {"v9nLns": "train", "v9nLnsp": "post"} and R.V9NL_LAYERS["v9nL48"] == list(range(4, 9))
assert W.NS_THRESHOLD == 2e-2 and set(W.NS_MODES) == {"train", "post"}
import baseline_memit as BM
assert BM.HP_ALPHA["nullspace_threshold"] == W.NS_THRESHOLD
print("5 ok: arms registered, threshold", W.NS_THRESHOLD)

# 6. the real C cache -> P for layer 4 (CPU eigh), as ns_projections makes it
if len(sys.argv) > 2 and sys.argv[2] == "eigh":
    import time
    t = time.time()
    Pm, rec = W.ns_projections(None, [4], print)
    P4 = Pm[4]
    err = float((P4 @ P4 - P4).abs().max())
    print(f"6 ok: layer 4 null_dim {rec['layers']['4']['null_dim']} (port record 7068), |P^2 - P|max {err:.2e}, "
          f"trace {float(P4.trace()):.1f}, {time.time() - t:.0f} s, made_now {rec['made_now']}, C kept in BM: "
          f"{sorted(BM._PROC['C'])}")
    Pm2, rec2 = W.ns_projections(None, [4], print)
    assert Pm2[4] is P4 and rec2["made_now"] == []
    print("6b ok: second call reuses P (no C read)")
print("ALL OK")
