"""v9gate (variant 1.1-v9gate, registration 12-04 04:1x): installing a GATED rank-1 edit.

A gated edit of layer l is dict(layer, u, v, k, b): down_proj(x) + scale * g(x) * u (v . x), g(x) = sigmoid(k . x + b),
x = the down_proj input. It is not a weight change, so it is installed with one forward hook per layer (float32
arithmetic, the result cast to the module's dtype); a plain rank-1 edit (no "k") keeps its weight write. One function
makes an object's set_stack (and LM's restore) gate-aware: wsp_core.LM (the build model, write_tool) and
wsp_core.EvalTarget (grading, general_eval). Without a gated edit in the stack it does exactly what the original
set_stack does (the same weight writes, no hook).

v9gatedz / v9gatecr (variants 1.1-v9gatedz, 1.1-v9gatecr, 12-05 02:xx; content pooling changed 03:1x on the user's design
requirements): a gated edit may also carry e["gm"], the gate mode (absent = "sig", the v9gate gate above, unchanged), and
for the content modes e["gtau"], the pooling temperature tau:
  "sig"   g = sigmoid(z),            z = k . x + b at the same position (v9gate)
  "hard"  g = clamp(z, 0, 1)         dead-zone gate: exactly 0 wherever z <= 0 (1.1-v9gatedz)
  "csig"  g = sigmoid(r), "chard" g = clamp(r, 0, 1): CONTENT-READ gate (1.1-v9gatecr). r_t = tau * log(mean over S_t of
          exp(z_s / tau)) (a length-normalised LogSumExp: between the mean (tau -> inf) and the max (tau -> 0) of z over S_t,
          so one stray token does not decide it and a long message does not raise it the way a sum or a raw max would);
          S_t = the CONTENT positions s <= t of the CURRENT USER TURN (the turn whose <start_of_turn> user is the last one at
          or before t). r = NEG (gate exactly 0) while S_t is empty, i.e. before the first content token of each user turn
          (the pool is reset at every new user turn's <start_of_turn>).
Content positions and turns (chat_structure, from the token ids only, the same at training and at every evaluation path):
  chat row (the row has a <start_of_turn> token): content = the tokens of a USER message, after "<start_of_turn> user \n"
    and before the next <end_of_turn> / <start_of_turn> (= ood_eval's "content x user" rows; POSMASK's content positions of
    a single-turn prompt: everything between the 4 prefix and the 5 suffix template tokens). Model-turn tokens (answers in
    the prompt, generated tokens) are never content: their gate is the FROZEN pool of the user turn before them.
  plain row (no <start_of_turn>, e.g. WikiText, MMLU, code): every token except <bos> and <pad> is content, one segment (the
    whole text read as one user message), so a content-read gate is still measured, not switched off, on plain text.
KV cache: a ContentTracker (forward pre-hook on the input embedding) computes the structure of every forward from its input
ids; a forward of ONE token per row of the same batch right after another forward, whose token is not <bos>, is a decode
step: generated tokens never update the pool, so the hook reuses each row's pooled value at the last position of the
previous forward (frozen at the end of the prompt; state per layer and stack entry). Any other forward starts new sequences
(state cleared).
"""
import torch

GATE_MODES = {"sig": 0, "hard": 1, "csig": 2, "chard": 3}       # edits.npz s{i}_gmode code
GATE_MODE_OF = {v: k for k, v in GATE_MODES.items()}
CONTENT_MODES = ("csig", "chard")
NEG = -1.0e4                                                    # "no content yet": sigmoid(NEG) == clamp(NEG) == 0.0 exactly
NEG_X = -1.0e4                                                  # masked entries inside logcumsumexp (finite: no NaN gradient)


def gate_nl(z, mode):
    """the gate nonlinearity of a mode on its pre-activation (z, or the running max r for the content modes)"""
    if mode in ("hard", "chard"):
        return torch.clamp(z, 0.0, 1.0)
    if mode in ("sig", "csig"):
        return torch.sigmoid(z)
    raise ValueError(f"unknown gate mode {mode!r}")


def chat_token_ids(tok):
    """the Gemma chat-template token ids the content mask needs, each checked to be one token"""
    names = {"bos": "<bos>", "pad": "<pad>", "sot": "<start_of_turn>", "eot": "<end_of_turn>", "user": "user", "nl": "\n",
             "model": "model"}
    out = {}
    for k, t in names.items():
        i = tok.convert_tokens_to_ids(t)
        if i is None or (tok.unk_token_id is not None and i == tok.unk_token_id) or tok.convert_ids_to_tokens(i) != t:
            raise RuntimeError(f"chat token {t!r} is not one token of this tokenizer (got {i})")
        out[k] = int(i)
    return out


def content_mask(ids, cid):
    """[B, T] bool content positions of input ids [B, T] (module docstring)"""
    ids = torch.as_tensor(ids)
    if ids.dim() == 1:
        ids = ids[None]
    B, T = ids.shape
    dev = ids.device
    sot = ids == cid["sot"]
    start = torch.zeros(B, T, dtype=torch.bool, device=dev)
    if T >= 4:
        start[:, 3:] = sot[:, :-3] & (ids[:, 1:-2] == cid["user"]) & (ids[:, 2:-1] == cid["nl"])
    stop = sot | (ids == cid["eot"])
    marker = torch.where(stop, 2, torch.where(start, 1, 0))
    pos = torch.arange(T, device=dev).expand(B, T)
    last = torch.cummax(torch.where(marker > 0, pos, torch.full_like(pos, -1)), dim=1).values
    typ = marker.gather(1, last.clamp(min=0))
    in_user = (last >= 0) & (typ == 1)
    chat = sot.any(dim=1, keepdim=True)
    plain = (ids != cid["pad"]) & (ids != cid["bos"])
    return torch.where(chat, in_user, plain)


def chat_structure(ids, cid):
    """(content [B, T] bool, seg [B, T] long) of input ids [B, T]: content = content_mask; seg = the index of the user turn
    whose pool applies at each position (chat rows: +1 at every <start_of_turn> user \n, so 0 before the first user turn;
    plain rows: 0 everywhere, one segment)"""
    ids = torch.as_tensor(ids)
    if ids.dim() == 1:
        ids = ids[None]
    B, T = ids.shape
    sot = ids == cid["sot"]
    us = torch.zeros(B, T, dtype=torch.bool, device=ids.device)
    if T >= 3:
        us[:, :-2] = sot[:, :-2] & (ids[:, 1:-1] == cid["user"]) & (ids[:, 2:] == cid["nl"])
    chat = sot.any(dim=1, keepdim=True)
    seg = torch.where(chat, torch.cumsum(us.long(), dim=1), torch.zeros(B, T, dtype=torch.long, device=ids.device))
    return content_mask(ids, cid), seg


def token_roles(ids, cid):
    """[B, T] codes for the false-positive report: 0 <bos> / <pad>, 1 chat format (template tokens), 2 user content,
    3 model-turn content (after <start_of_turn> model \n, before <end_of_turn>), 4 plain-text token"""
    ids = torch.as_tensor(ids)
    if ids.dim() == 1:
        ids = ids[None]
    B, T = ids.shape
    dev = ids.device
    sot = ids == cid["sot"]
    ms = torch.zeros(B, T, dtype=torch.bool, device=dev)
    if T >= 4:
        ms[:, 3:] = sot[:, :-3] & (ids[:, 1:-2] == cid["model"]) & (ids[:, 2:-1] == cid["nl"])
    stop = sot | (ids == cid["eot"])
    marker = torch.where(stop, 2, torch.where(ms, 1, 0))
    pos = torch.arange(T, device=dev).expand(B, T)
    last = torch.cummax(torch.where(marker > 0, pos, torch.full_like(pos, -1)), dim=1).values
    in_model = (last >= 0) & (marker.gather(1, last.clamp(min=0)) == 1)
    special = (ids == cid["bos"]) | (ids == cid["pad"])
    chat = sot.any(dim=1, keepdim=True)
    user = content_mask(ids, cid)
    codes = torch.where(user, 2, torch.where(in_model, 3, 1))
    codes = torch.where(chat, codes, torch.full_like(codes, 4))
    return torch.where(special, torch.zeros_like(codes), codes)


def pool_lme(z, mask, seg, tau):
    """r_t = tau * log(mean_{s <= t, mask_s, seg_s == seg_t} exp(z_s / tau)) along the last dim (mask, seg broadcast to z);
    NEG where that set is empty. One logcumsumexp per segment present (user turns; plain text = one)."""
    mask = mask.expand_as(z)
    seg = seg.expand_as(z)
    r = torch.full_like(z, NEG)
    for k in torch.unique(seg[mask]).tolist() if bool(mask.any()) else []:
        mk = mask & (seg == k)
        lc = torch.logcumsumexp(torch.where(mk, z / tau, torch.full_like(z, NEG_X)), dim=-1)
        n = torch.cumsum(mk.to(z.dtype), dim=-1)
        rk = tau * (lc - torch.log(n.clamp(min=1.0)))
        r = torch.where((seg == k) & (n > 0), rk, r)
    return r


class ContentTracker:
    """the content mask of the current forward (pre-hook on the input embedding) and the running-max state of the decode
    steps (module docstring). n_prompt / n_decode count the forwards seen (install check)."""

    def __init__(self, embed, cid):
        self.cid, self.mask, self.seg, self.decode, self.state = cid, None, None, False, {}
        self.n_prompt, self.n_decode = 0, 0
        self.handle = embed.register_forward_pre_hook(self._pre, with_kwargs=True)

    def _pre(self, mod, args, kwargs):
        ids = args[0] if args else kwargs.get("input")
        if ids is None or ids.dim() != 2:
            raise RuntimeError("content-read gate: the embedding was called without [B, T] input ids")
        B, T = ids.shape
        if T == 1 and self.mask is not None and self.mask.shape[0] == B and not bool((ids == self.cid["bos"]).any()):
            self.mask = torch.zeros(B, 1, dtype=torch.bool, device=ids.device)     # decode step: never content,
            self.decode = True                                                   # the pool stays frozen
            self.n_decode += 1
        else:
            self.state, self.decode = {}, False
            self.mask, self.seg = chat_structure(ids, self.cid)
            self.n_prompt += 1
        return None

    def remove(self):
        self.handle.remove()
        self.mask, self.seg, self.state = None, None, {}


def gated_hook(entries, layer=None, tracker=None):
    """entries: [(scale, u, v, k, b[, gm])] float32 tensors on the module's device; gm absent = "sig" (v9gate exactly)"""
    def hook(mod, args, out):
        x = args[0].float()
        acc = None
        for j, ent in enumerate(entries):
            scale, u, v, k, b = ent[:5]
            gm = ent[5] if len(ent) > 5 else "sig"
            z = x @ k + b
            if gm in CONTENT_MODES:
                tau = ent[6]
                m = None if tracker is None else tracker.mask
                if m is None or z.dim() != 2 or tuple(m.shape) != tuple(z.shape):
                    raise RuntimeError(f"content-read gate at layer {layer}: mask {None if m is None else tuple(m.shape)} "
                                       f"vs positions {tuple(z.shape)}")
                if tracker.decode:                       # generated token: the pool frozen at the end of the prompt
                    prev = tracker.state.get((layer, j))
                    if prev is None:
                        raise RuntimeError(f"content-read gate at layer {layer}: decode step without a prompt pass")
                    r = prev[:, None].expand_as(z)
                else:
                    r = pool_lme(z, m, tracker.seg, tau)
                    tracker.state[(layer, j)] = r[:, -1].detach()
                g = gate_nl(r, gm)
            else:
                g = torch.sigmoid(z) if gm == "sig" else gate_nl(z, gm)
            w = scale * g[..., None] * ((x @ v)[..., None] * u)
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


def _tau(e):
    """the pooling temperature of a content-read edit (required there), None otherwise"""
    if e.get("gm", "sig") not in CONTENT_MODES:
        return None
    if e.get("gtau") is None or not float(e["gtau"]) > 0:
        raise ValueError(f"content-read edit at layer {e.get('layer')} without a positive gtau")
    return float(e["gtau"])


def _embed_and_tok(obj, kind):
    if kind == "lm":
        return obj.body.embed_tokens, obj.tok
    return obj.nt.model.get_input_embeddings(), obj.nt.tokenizer


def make_gate_aware(obj, modules, kind):
    """patch obj.set_stack (and obj.restore for the build LM) on this instance; idempotent. obj._gate_layers = the layers
    with a gate hook now; obj._gate_calls counts hook calls (install check); obj._gate_tracker = the ContentTracker while a
    content-read edit is installed (None otherwise); obj._gate_modes = the gate modes installed now."""
    if getattr(obj, "_gate_aware", False):
        return obj
    base_set_stack = obj.set_stack                       # the class method, bound (weights only)
    base_restore = getattr(obj, "restore", None)
    obj._gate_handles, obj._gate_layers, obj._gate_calls = [], set(), [0]
    obj._gate_tracker, obj._gate_modes = None, set()

    def drop_hooks():
        for h in obj._gate_handles:
            h.remove()
        obj._gate_handles, obj._gate_layers = [], set()
        if obj._gate_tracker is not None:
            obj._gate_tracker.remove()
            obj._gate_tracker = None
        obj._gate_modes = set()

    def set_stack(stack):
        stack = list(stack)
        drop_hooks()
        plain, gated = split_stack(stack)
        base_set_stack(plain)                            # LM: restore() (patched: weights + hooks) then the plain writes
        modes = {e.get("gm", "sig") for lst in gated.values() for _, e in lst}
        bad = modes - set(GATE_MODES)
        if bad:
            raise ValueError(f"unknown gate modes {sorted(bad)}")
        if modes & set(CONTENT_MODES):
            embed, tok = _embed_and_tok(obj, kind)
            obj._gate_tracker = ContentTracker(embed, chat_token_ids(tok))
        obj._gate_modes = modes
        for l, lst in sorted(gated.items()):
            dev = modules[l].weight.device
            t = lambda a: torch.as_tensor(a).float().to(dev)
            entries = [(sc, t(e["u"]), t(e["v"]), t(e["k"]), t(e["b"]), e.get("gm", "sig"), _tau(e)) for sc, e in lst]
            h = gated_hook(entries, l, obj._gate_tracker)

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
