"""v9gate (variant 1.1-v9gate, registration 12-04 04:1x): installing a GATED rank-1 edit.

A gated edit of layer l is dict(layer, u, v, k, b): down_proj(x) + scale * g(x) * u (v . x), g(x) = sigmoid(k . x + b),
x = the down_proj input. It is not a weight change, so it is installed with one forward hook per layer (float32
arithmetic, the result cast to the module's dtype); a plain rank-1 edit (no "k") keeps its weight write. One function
makes an object's set_stack (and LM's restore) gate-aware: wsp_core.LM (the build model, write_tool) and
wsp_core.EvalTarget (grading, general_eval). Without a gated edit in the stack it does exactly what the original
set_stack does (the same weight writes, no hook).
"""
import torch


def gated_hook(entries):
    """entries: [(scale, u, v, k, b)] float32 tensors on the module's device"""
    def hook(mod, args, out):
        x = args[0].float()
        acc = None
        for scale, u, v, k, b in entries:
            w = scale * torch.sigmoid(x @ k + b)[..., None] * ((x @ v)[..., None] * u)
            acc = w if acc is None else acc + w
        return out + acc.to(out.dtype)
    return hook


def split_stack(stack):
    """(plain stack for the weight path, {layer: [(scale, edit)]} of gated edits)"""
    plain, gated = [], {}
    for edits, scale in stack:
        pe = [e for e in edits if "k" not in e]
        if pe:
            plain.append((pe, scale))
        for e in edits:
            if "k" in e:
                gated.setdefault(int(e["layer"]), []).append((float(scale), e))
    return plain, gated


def make_gate_aware(obj, modules, kind):
    """patch obj.set_stack (and obj.restore for the build LM) on this instance; idempotent. obj._gate_layers = the layers
    with a gate hook now; obj._gate_calls counts hook calls (install check)."""
    if getattr(obj, "_gate_aware", False):
        return obj
    base_set_stack = obj.set_stack                       # the class method, bound (weights only)
    base_restore = getattr(obj, "restore", None)
    obj._gate_handles, obj._gate_layers, obj._gate_calls = [], set(), [0]

    def drop_hooks():
        for h in obj._gate_handles:
            h.remove()
        obj._gate_handles, obj._gate_layers = [], set()

    def set_stack(stack):
        stack = list(stack)
        drop_hooks()
        plain, gated = split_stack(stack)
        base_set_stack(plain)                            # LM: restore() (patched: weights + hooks) then the plain writes
        for l, lst in sorted(gated.items()):
            dev = modules[l].weight.device
            t = lambda a: torch.as_tensor(a).float().to(dev)
            entries = [(sc, t(e["u"]), t(e["v"]), t(e["k"]), t(e["b"])) for sc, e in lst]
            h = gated_hook(entries)

            def counted(mod, args, out, h=h):
                obj._gate_calls[0] += 1
                return h(mod, args, out)
            obj._gate_handles.append(modules[l].register_forward_hook(counted))
            obj._gate_layers.add(l)
        if kind == "lm":
            obj._stack = stack                           # LM.original() rebuilds from the whole stack
        else:
            obj.nt.invalidate_cache()                    # EvalTarget: answers cached for the old weights are stale
    obj.set_stack = set_stack
    if kind == "lm" and base_restore is not None:
        def restore():
            drop_hooks()
            base_restore()
        obj.restore = restore
    obj._gate_aware = True
    return obj


def make_models_gate_aware(m):
    """write_tool.Models: the build LM (mlp_out = down_proj) and the evaluation target (down)"""
    make_gate_aware(m.lm, m.lm.mlp_out, "lm")
    make_gate_aware(m.ev, m.ev.down, "ev")
    return m
