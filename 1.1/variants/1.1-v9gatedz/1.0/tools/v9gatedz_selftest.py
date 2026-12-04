"""v9gatedz / v9gatecr CPU self-test (variants 1.1-v9gatedz, 1.1-v9gatecr, 12-05): no model, no GPU.
  1 content_mask on Gemma-like ids: single-turn chat, left padding, plain text (+ pad), multi-turn, empty user message.
  2 install through make_gate_aware on a toy causal LM with a KV-cache-like decode: the content-read gate of a prompt pass
    + decode steps equals one full forward of the same tokens; dead-zone gate with z <= 0 everywhere leaves the output
    bit-identical; "sig" mode equals v9gate's sigmoid hook formula; restore removes every hook and the tracker.
  3 pooling (12-05 03:1x): pool_lme = tau log mean exp(z / tau) per user turn (checked against a direct loop), reset at each
    user turn's <start_of_turn> (gate 0 there until the new turn's first content token), frozen over the model turn, between
    the mean and the max, one stray high token moves it by at most tau log(1 + (e^(dz/tau) - 1) / n); token_roles.
  4 gradients: dead-zone hinges give k and b a gradient at the start (k = 0, b = 0.5) where a gate-value penalty on clamp
    would not once z < 0; content-read gradient reaches k only through content positions and is finite (no NaN from the
    masked entries).
Run: python3 v9gatedz_selftest.py (prints one line per check, exits 1 on a failure)."""
import sys

import torch

import v9gate_install as G

MODEL = 4368
CID = {"bos": 2, "pad": 0, "sot": 105, "eot": 106, "user": 2364, "nl": 107, "model": MODEL}
FAIL = []


def check(name, ok, extra=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name} {extra}")
    if not ok:
        FAIL.append(name)


def mask_tests():
    chat = [2, 105, 2364, 107, 10, 11, 12, 106, 107, 105, MODEL, 107]
    m = G.content_mask(torch.tensor([chat]), CID)[0].tolist()
    check("chat content = user message only", [i for i, x in enumerate(m) if x] == [4, 5, 6], str(m))
    m = G.content_mask(torch.tensor([[0, 0] + chat]), CID)[0].tolist()
    check("left padding shifts content", [i for i, x in enumerate(m) if x] == [6, 7, 8])
    m = G.content_mask(torch.tensor([[2, 10, 11, 12], [0, 2, 10, 11]]), CID).tolist()
    check("plain text = every non-bos non-pad token", m == [[False, True, True, True], [False, False, True, True]], str(m))
    multi = chat + [20, 21, 106, 107, 105, 2364, 107, 30, 106, 107, 105, MODEL, 107]
    m = G.content_mask(torch.tensor([multi]), CID)[0].tolist()
    check("multi-turn: both user messages, model turn not", [i for i, x in enumerate(m) if x] == [4, 5, 6, 19], str(
        [i for i, x in enumerate(m) if x]))
    empty = [2, 105, 2364, 107, 106, 107, 105, MODEL, 107]
    m = G.content_mask(torch.tensor([empty]), CID)[0].tolist()
    check("empty user message: no content", not any(m))


class Tok:
    unk_token_id = 3
    names = {"<bos>": 2, "<pad>": 0, "<start_of_turn>": 105, "<end_of_turn>": 106, "user": 2364, "\n": 107, "model": MODEL}

    def convert_tokens_to_ids(self, t):
        return self.names.get(t, self.unk_token_id)

    def convert_ids_to_tokens(self, i):
        return {v: k for k, v in self.names.items()}.get(i, "<unk>")


class ToyLM(torch.nn.Module):
    """embedding -> per layer: h = x + cumulative mean over the past (causal; the cache = the past sums) -> down_proj"""

    def __init__(self, V=5000, d=8, dm=16, L=3):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.embed_tokens = torch.nn.Embedding(V, d)
        self.embed_tokens.weight.data = torch.randn(V, d, generator=g)
        self.up = torch.nn.ModuleList([torch.nn.Linear(d, dm, bias=False) for _ in range(L)])
        self.down = torch.nn.ModuleList([torch.nn.Linear(dm, d, bias=False) for _ in range(L)])
        for m in list(self.up) + list(self.down):
            m.weight.data = torch.randn(m.weight.shape, generator=g) * 0.3

    def forward(self, ids, cache=None):
        x = self.embed_tokens(ids)
        new = []
        for l, (u, dn) in enumerate(zip(self.up, self.down)):
            s0, n0 = (cache[l] if cache else (torch.zeros(x.shape[0], x.shape[2]), 0))
            cs = s0[:, None] + torch.cumsum(x, 1)
            cnt = n0 + torch.arange(1, x.shape[1] + 1)[None, :, None]
            new.append((cs[:, -1], n0 + x.shape[1]))
            x = x + dn(torch.tanh(u(cs / cnt)))
        return x, new


class Obj:
    def __init__(self, lm):
        self.body, self.tok, self.mlp_out = lm, Tok(), list(lm.down)
        self.calls = 0

    def set_stack(self, stack):
        self.calls += 1

    def restore(self):
        pass


def install_tests():
    torch.manual_seed(1)
    lm = ToyLM()
    obj = G.make_gate_aware(Obj(lm), list(lm.down), "lm")
    dm = 16
    mk = lambda gm, b: [{"layer": l, "u": torch.randn(8), "v": torch.randn(dm), "k": torch.randn(dm), "b": torch.tensor(b),
                         "gm": gm, **({"gtau": 1.0} if gm in G.CONTENT_MODES else {})} for l in range(3)]
    chat = torch.tensor([[0, 2, 105, 2364, 107, 10, 11, 12, 106, 107, 105, MODEL, 107, 40, 41, 42],
                         [2, 105, 2364, 107, 13, 14, 15, 16, 106, 107, 105, MODEL, 107, 43, 44, 45]])
    P = 13
    with torch.no_grad():
        base, _ = lm(chat)
        for gm in ("csig", "chard"):
            obj.set_stack([(mk(gm, 0.3), 2.0)])
            full, _ = lm(chat)
            out, cache = lm(chat[:, :P])
            steps = [out]
            for t in range(P, chat.shape[1]):
                o, cache2 = lm(chat[:, t:t + 1], cache)
                cache = [(s, n) for s, n in cache2]
                steps.append(o)
            inc = torch.cat(steps, 1)
            check(f"{gm}: prompt pass + decode steps (frozen pool) == full forward", torch.allclose(inc, full, atol=1e-5),
                  f"max diff {float((inc - full).abs().max()):.2e}")
            check(f"{gm}: before content exactly the base output", torch.equal(full[0, :5], base[0, :5]))
            check(f"{gm}: tracker counted prompt / decode forwards",
                  obj._gate_tracker.n_prompt >= 2 and obj._gate_tracker.n_decode == chat.shape[1] - P)
        e = mk("hard", -1.0e3)
        for x in e:
            x["k"] = torch.zeros(dm)
        obj.set_stack([(e, 2.0)])
        out, _ = lm(chat)
        check("hard: z <= 0 everywhere -> output bit-identical (exact zero gate)", torch.equal(out, base))
        e = mk("sig", 0.1)
        obj.set_stack([(e, 1.5)])
        out, _ = lm(chat)
        obj.set_stack([([{k: v for k, v in x.items() if k != "gm"} for x in e], 1.5)])
        out2, _ = lm(chat)
        check("sig with gm == v9gate edit without gm", torch.equal(out, out2))
        h0 = G.gated_hook([(1.5, e[0]["u"], e[0]["v"], e[0]["k"], e[0]["b"])])
        xx = torch.randn(2, 4, dm)
        ref = torch.zeros(2, 4, 8) + 1.5 * torch.sigmoid(xx @ e[0]["k"] + e[0]["b"])[..., None] * ((xx @ e[0]["v"])[..., None] * e[0]["u"])
        check("sig hook formula = v9gate's", torch.allclose(h0(None, (xx,), torch.zeros(2, 4, 8)), ref, atol=1e-6))
        obj.set_stack([(mk("chard", 0.2), 1.0)])
        obj.set_stack([])
        hooks = sum(len(m._forward_hooks) for m in lm.down) + len(lm.embed_tokens._forward_pre_hooks)
        check("restore: no hook, no tracker", hooks == 0 and obj._gate_tracker is None and not obj._gate_layers)
        out, _ = lm(chat)
        check("restore: output == base", torch.equal(out, base))


def pool_tests():
    torch.manual_seed(3)
    multi = [2, 105, 2364, 107, 10, 11, 12, 106, 107, 105, MODEL, 107, 20, 21, 106, 107, 105, 2364, 107, 30, 31, 106, 107,
             105, MODEL, 107, 40]
    ids = torch.tensor([multi])
    cm, seg = G.chat_structure(ids, CID)
    z = torch.randn(1, len(multi)) * 2
    tau = 0.7
    r = G.pool_lme(z, cm, seg, tau)
    ref = torch.full_like(z, G.NEG)
    pool = []
    for t, tok in enumerate(multi):
        if t + 2 < len(multi) and tok == 105 and multi[t + 1] == 2364:
            pool = []                                    # new user turn
        if bool(cm[0, t]):
            pool.append(float(z[0, t]))
        if pool:
            ref[0, t] = tau * (torch.logsumexp(torch.tensor(pool) / tau, 0) - torch.log(torch.tensor(float(len(pool)))))
    check("pool_lme == direct per-turn log-mean-exp", torch.allclose(r, ref, atol=1e-5),
          f"max diff {float((r - ref).abs().max()):.2e}")
    check("reset: second user turn's template tokens have gate 0",
          bool((G.gate_nl(r[0, 16:19], "chard") == 0).all()) and float(r[0, 16]) == G.NEG)
    check("frozen over the model turn (positions 7..15 equal the turn-1 pool)", bool((r[0, 7:16] == r[0, 6]).all()))
    zc = z[0, 4:7]
    check("pool between mean and max of the turn", float(zc.mean()) - 1e-5 <= float(r[0, 6]) <= float(zc.max()) + 1e-5)
    roles = G.token_roles(ids, CID)[0].tolist()
    check("token_roles: bos 0, format 1, user 2, model 3",
          roles[0] == 0 and roles[1:4] == [1, 1, 1] and roles[4:7] == [2, 2, 2] and roles[12:14] == [3, 3]
          and roles[10] == 1 and roles[26] == 3, str(roles))
    plain = torch.tensor([[2, 50, 51, 52, 53]])
    cm2, sg2 = G.chat_structure(plain, CID)
    check("plain text: one segment, every non-bos token content", bool(cm2[0, 1:].all()) and not bool(cm2[0, 0])
          and int(sg2.max()) == 0)
    n = 200
    zz = torch.zeros(1, n)
    zz[0, 100] = 5.0
    mm = torch.ones(1, n, dtype=torch.bool)
    rr = G.pool_lme(zz, mm, torch.zeros(1, n, dtype=torch.long), 1.0)
    check("one stray high token in 200 barely moves the pool (raw max would be 5.0)", float(rr[0, -1]) < 1.0,
          f"pool {float(rr[0, -1]):.3f}")


def grad_tests():
    torch.manual_seed(2)
    h_t, h_n = torch.randn(6, 16) + 1.0, torch.randn(6, 16) - 1.0
    k = torch.zeros(16, requires_grad=True)
    b = torch.tensor(0.5, requires_grad=True)
    m = 0.5
    zt, zn = h_t @ k + b, h_n @ k + b
    loss = torch.relu(1 + m - zt).mean() + torch.relu(zn + m).mean()
    loss.backward()
    check("hinges: k gets a gradient at the start", float(k.grad.norm()) > 0, f"|grad k| {float(k.grad.norm()):.3f}")
    k2 = torch.zeros(16, requires_grad=True)
    b2 = torch.tensor(-0.1, requires_grad=True)
    pen = torch.clamp(h_n @ k2 + b2, 0, 1).mean()
    pen.backward()
    check("clamp gate-value penalty is dead once z < 0 (why hinges)", float(k2.grad.norm()) == 0 and float(b2.grad) == 0)
    ids = torch.tensor([[2, 105, 2364, 107, 10, 11, 106, 107, 105, MODEL, 107]])
    cm, sg = G.chat_structure(ids, CID)
    h = torch.randn(1, ids.shape[1], 16)
    k3 = torch.zeros(16, requires_grad=True)
    r = G.pool_lme(h @ k3 + 0.1, cm, sg, 1.0)
    G.gate_nl(r, "csig").sum().backward()
    hk = h[0, cm[0]]
    check("content-read: gradient only through content positions", torch.isfinite(k3.grad).all().item()
          and float(k3.grad.norm()) > 0 and torch.allclose(k3.grad, (k3.grad @ torch.linalg.pinv(hk)) @ hk, atol=1e-4))


if __name__ == "__main__":
    mask_tests()
    install_tests()
    pool_tests()
    grad_tests()
    print("FAILED: " + ", ".join(FAIL) if FAIL else "all checks passed")
    sys.exit(1 if FAIL else 0)
