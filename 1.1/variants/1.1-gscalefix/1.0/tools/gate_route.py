"""1.1-gscalefix (12-05 02:4x): TRAINING-FREE routing of a stack of GATED rank-1 edits (no new parameter, no training).

A gated edit of layer l writes scale * g(x) * u (v . x), g(x) = sigmoid(z), z = k . x + b (1.1-v9gate). Stacked (GSCALE
v9gatec), every edit's write is added: out + sum_i scale_i g_i(x) u_i (v_i . x). Two post-hoc changes of g_i, per layer and
per position, the stored u, v, k, b, scale unchanged:
  thr   dead zone: g' = max(0, (g - t) / (1 - t)), t in (0, 1)   (g = 1 stays 1; g <= t writes nothing)
  topk  null-slot routing: z_i compared with a null slot of logit tau; only edits with z_i > tau are candidates, and of them
        only the top-k by z_i at that position write, with their own g_i; every other edit's gate is 0 there
The route travels WITH the stack: every gated edit dict of a routed stack carries "route" = {"mode": "thr", "t": t} or
{"mode": "topk", "tau": tau, "k": k} (all the same; checked). make_route_aware(obj, modules) wraps the gate-aware set_stack
of v9gate_install (unchanged, applied first): a stack without "route" goes to it as it is (bit-identical to v9gatec); a
routed stack installs its plain entries through it (weights, hooks dropped) and its gated entries as ONE vectorised forward
hook per layer (float32; the result cast once), registered in obj._gate_handles / obj._gate_layers and counted in
obj._gate_calls, so v9gate_install's drop_hooks, gate_stack's install / restore checks and the hook-call counts see them.
"""
import math

import torch

import v9gate_install as G

MODES = ("thr", "topk")


def check_route(r):
    """a route dict -> its normalised copy (refused when malformed)"""
    if not isinstance(r, dict) or r.get("mode") not in MODES:
        raise ValueError(f"route {r!r}: mode must be one of {MODES}")
    if r["mode"] == "thr":
        t = float(r["t"])
        if not (0.0 < t < 1.0):
            raise ValueError(f"route thr t {t} not in (0, 1)")
        return {"mode": "thr", "t": t}
    tau, k = float(r["tau"]), int(r["k"])
    if not (math.isfinite(tau) and k >= 1):
        raise ValueError(f"route topk tau {tau} / k {k}")
    return {"mode": "topk", "tau": tau, "k": k}


def route_of_stack(stack):
    """the one route of a [(edits, scale)] stack's gated edits, or None (no gated edit carries a route); refused when only
    some carry one or they differ"""
    rs = [e.get("route") for edits, _ in stack for e in edits if "k" in e]
    if not rs or all(r is None for r in rs):
        return None
    if any(r is None for r in rs):
        raise ValueError("a routed stack: every gated edit must carry the route")
    first = check_route(rs[0])
    if any(check_route(r) != first for r in rs[1:]):
        raise ValueError("a routed stack: the gated edits carry different routes")
    return first


def gate_values(z, route):
    """[..., n] logits -> [..., n] gates under the route (None = sigmoid(z), v9gate's)"""
    g = torch.sigmoid(z)
    if route is None:
        return g
    if route["mode"] == "thr":
        t = route["t"]
        return torch.clamp((g - t) / (1.0 - t), min=0.0)
    keep = z > route["tau"]
    n = z.shape[-1]
    if route["k"] < n:
        kth = torch.topk(z, route["k"], dim=-1).values[..., -1:]
        keep = keep & (z >= kth)
    return g * keep.to(g.dtype)


def pack(lst, dev):
    """[(scale, edit)] -> float32 tensors on dev: S [n], U [n, d_out], V [n, d_in], K [n, d_in], B [n]"""
    t = (lambda a: torch.as_tensor(a).float().to(dev))
    S = torch.tensor([float(sc) for sc, _ in lst], dtype=torch.float32, device=dev)
    U = torch.stack([t(e["u"]) for _, e in lst])
    V = torch.stack([t(e["v"]) for _, e in lst])
    K = torch.stack([t(e["k"]) for _, e in lst])
    B = torch.stack([t(e["b"]).reshape(()) for _, e in lst])
    return S, U, V, K, B


def routed_write(x, S, U, V, K, B, route):
    """x [..., d_in] float32 -> the summed write [..., d_out] (float32) and the gates [..., n]"""
    z = x @ K.T + B
    g = gate_values(z, route)
    coef = g * S * (x @ V.T)
    return coef @ U, g


def routed_hook(S, U, V, K, B, route):
    def hook(mod, args, out):
        w, _ = routed_write(args[0].float(), S, U, V, K, B, route)
        return out + w.to(out.dtype)
    return hook


def make_route_aware(obj, modules, kind="ev"):
    """v9gate_install.make_gate_aware(obj) first (idempotent), then obj.set_stack wrapped as the module doc says;
    idempotent (obj._route_aware)"""
    G.make_gate_aware(obj, modules, kind)
    if getattr(obj, "_route_aware", False):
        return obj
    gate_set_stack = obj.set_stack

    def set_stack(stack):
        stack = list(stack)
        route = route_of_stack(stack)
        if route is None:
            obj._route_now = None
            return gate_set_stack(stack)                 # v9gatec / plain: exactly v9gate_install's path
        plain = [([e for e in edits if "k" not in e], sc) for edits, sc in stack]
        gate_set_stack([(ed, sc) for ed, sc in plain if ed])  # weights + hooks dropped by v9gate_install
        _, gated = G.split_stack(stack)
        for l, lst in sorted(gated.items()):
            S, U, V, K, B = pack(lst, modules[l].weight.device)
            h = routed_hook(S, U, V, K, B, route)

            def counted(mod, args, out, h=h):
                obj._gate_calls[0] += 1
                return h(mod, args, out)
            obj._gate_handles.append(modules[l].register_forward_hook(counted))
            obj._gate_layers.add(l)
        obj._route_now = route
        if kind != "lm":
            obj.nt.invalidate_cache()
    obj.set_stack = set_stack
    obj._route_aware = True
    obj._route_now = None
    return obj


def routed_entries(ents, route, tag):
    """gate_stack stack entries (edit_id, k, edits, scale) -> copies whose gated edits carry the route; edit ids prefixed by
    tag (the Session dev cache keys on edit ids)"""
    route = check_route(route)
    return [dict(e, edit_id=f"{tag}:{e['edit_id']}", edits=[dict(x, route=dict(route)) if "k" in x else x for x in e["edits"]])
            for e in ents]


def logit(p):
    return math.log(p / (1.0 - p))
