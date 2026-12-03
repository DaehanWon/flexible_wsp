"""Shared code for the 1.0 write tool, the 1.0_A reference lines and the episode calibration (directive v2 §7.3, §8).

Nothing here is new method. The pieces come from the class draft, frozen at archive/0.x/draft/ (minjunjee/wsp-poc commit
b86c9f4), and from the official IWIBench clone. Every copied function names its source:
  - LM ......................... archive/0.x/draft/wsp/lm.py, class LM (prompt_ids, decode, run, mlp_stats, to_pre_norm,
                                 logprobs, generate, add_rank1, apply, restore, original). Changes: the model path comes
                                 from HF_HOME (google/gemma-3-4b-it @ the IWIBench revision) and every forward counts its
                                 tokens (target token budget, directive §3.1, §7.3). Weight changes go through set_stack.
  - writes, shared_fraction, fit_read_vector, _gram, _solve, collect, fit_gates
                                 archive/0.x/draft/wsp/edit.py, unchanged.
  - strip, aligned, gate_values, kl, candidate_groups
                                 archive/0.x/draft/wsp/onpolicy.py, unchanged.
  - build_conditional_edit ..... archive/0.x/draft/wsp/onpolicy.py, _build (each=False path; Gemma's post-FF norm path
                                 with to_pre_norm). Change: the member positions come from the caller (the write tool's
                                 position grammar, §7.3) instead of the KL groups, and the u questions and the v questions
                                 are two disjoint subsets of the question pool (configs/tool.yaml).
  - IWIBench ................... data/ext/iwibench/src (official clone on cs103, unchanged). Two shims, as in the 0.x
                                 notebooks (archive/0.x/code/0.2/0.2_J cell 5): transformers 5.22 dropped
                                 generate(use_model_defaults=...) (IWIBench passes False with an explicit greedy config, so
                                 dropping it cannot change the output), and apply_chat_template(tokenize=True) may return a
                                 mapping in transformers 5 (NativeTarget._prompt_ids takes input_ids from it).
"""
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False                                  # float32 products stay float32 (see _gram)
ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "1.0"
KST = dt.timezone(dt.timedelta(hours=9))
IWB_DIR = ROOT / "data" / "ext" / "iwibench"
TARGET_ID = "google/gemma-3-4b-it"
TARGET_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
# 1.1-t2 (12-02, a second target model): TARGET_ID / TARGET_REVISION stay what they were, the model the 1.0 tasks were built
# for. IWIBench's families.episode() takes it (it seeds the item order and the general controls and names the episode id) and
# the pair lists, the calibrations and the episode ids all assume it, so every pair keeps exactly its items on any target.
# The model actually LOADED as the build model (LM) and the evaluation target (EvalTarget) is LOADED below; select_target()
# switches it before write_tool.Models() is built. Left alone, LOADED is Gemma 3 4B IT at the IWIBench revision and every
# line below runs as before.
#   chat_template_kwargs: extra arguments of apply_chat_template for every target prompt (LM.prompt_ids and the evaluation
#     target's _prompt_ids_v5). Qwen3.5-4B: enable_thinking False, i.e. the template's empty "<think>\n\n</think>\n\n" block:
#     the method's position is "answer token 1" and its teacher answers are 24-64 tokens, the graders read the whole output
#     under a 16-256 token cap, and Gemma 3 has no thinking mode, so both targets answer directly. (CLAUDE.md 8 "Qwen3.5
#     thinking on" is about Qwen3.5 as an EDITOR in the 1.0 sessions; here it is the edited model.)
#   tag: added to the session ids of a non-default target, so its sessions never share an id with Gemma's.
TARGETS = {
    TARGET_ID: {"revision": TARGET_REVISION, "chat_template_kwargs": {}, "tag": ""},
    # 32 layers (24 Gated DeltaNet + 8 full attention, full_attention_interval 4), d_model 2560, d_mlp 9216, dense SwiGLU MLP
    # (layer.mlp.down_proj), no post-feedforward norm, tied embeddings, no BOS, turn end <|im_end|>; the snapshot cached on
    # cs103 (refs/main = this commit, = 1.0/ops/model_params.json) has no generation_config.json (see EvalTarget).
    "Qwen/Qwen3.5-4B": {"revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "chat_template_kwargs": {"enable_thinking": False},
                        "tag": "qwen3.5-4b"},
    # 1.1-t3 (12-03, a third, smaller target, run on penguin): the same Qwen3.5 image-text-to-text class as the 4B, so every
    # line above for Qwen3.5-4B holds unchanged (module paths, no post-feedforward norm, tied embeddings, no BOS, turn end
    # <|im_end|>, thinking off). Revision = 1.0/ops/model_params.json and model_hashes.json (pinned in 1.0 as an editor;
    # = Hugging Face main on 12-03). 24 layers (18 Gated DeltaNet + 6 full attention, full_attention_interval 4), d_model 2048,
    # d_mlp 6144, vocab 248320 (1.94B language-model parameters vs Gemma's 3.88B); no generation_config.json, like the 4B.
    "Qwen/Qwen3.5-2B": {"revision": "15852e8c16360a2fea060d615a32b45270f8a8fc", "chat_template_kwargs": {"enable_thinking": False},
                        "tag": "qwen3.5-2b"},
}
LOADED = {"id": TARGET_ID, **TARGETS[TARGET_ID]}


def select_target(model_id):
    """1.1-t2: the model the build model and the evaluation target load (a TARGETS key). Call before write_tool.Models()."""
    if model_id not in TARGETS:
        raise ValueError(f"unknown target {model_id!r}; supported: {sorted(TARGETS)}")
    LOADED.clear()
    LOADED.update(id=model_id, **TARGETS[model_id])
    return dict(LOADED)


def target_record():
    """the loaded target for result.json (1.1-t2): id, revision, chat template arguments, and the model the tasks were built for;
    on another target also method_constants (set on Gemma 3 4B IT, not re-tuned)"""
    rec = {"id": LOADED["id"], "revision": LOADED["revision"], "chat_template_kwargs": dict(LOADED["chat_template_kwargs"]),
           "task_model_id": TARGET_ID, "is_task_model": LOADED["id"] == TARGET_ID}
    if not rec["is_task_model"]:                                # another target: the method's constants come from Gemma
        rec["method_constants"] = {"set_on": TARGET_ID, "retuned_for_this_target": False,
                                   "note": "lr, steps, lam, strength_ks and the token caps are the values set on Gemma 3 4B IT; "
                                           "not re-tuned for this target"}
    return rec


def now_kst():
    return dt.datetime.now(KST).isoformat(timespec="seconds")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    raise TypeError(type(o))


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def stable_int(*parts):
    """a 64-bit integer from text parts (numpy seeds that do not depend on Python's hash randomisation)"""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)


# ---------------------------------------------------------------- GPU memory cap (MLML: memory per GPU <= 80%)

def apply_gpu_cap(log=print):
    """if WSP_GPU_FRAC is set (scripts/mlml.sh py sets 0.78), cap this process's CUDA memory to that share of the card;
    call it at the top of every job main, before any CUDA tensor. Returns the fraction or None."""
    frac = os.environ.get("WSP_GPU_FRAC")
    if not frac or not torch.cuda.is_available():
        return None
    f = float(frac)
    assert 0.0 < f <= 0.8, f"WSP_GPU_FRAC must be in (0, 0.8], got {f}"
    for i in range(torch.cuda.device_count()):
        torch.cuda.set_per_process_memory_fraction(f, i)
    log(f"[gpu cap] per-process CUDA memory fraction {f}")
    return f


def apply_opt_memory_guard(log=print):
    """computation "opt" trains with gradients: cap this process so an overrun fails inside the job (diagnostic D6's
    guard). cs103 / GB10 (no WSP_GPU_FRAC): min(0.5 of the card, 48 GiB), room for an editor server on the same card.
    MLML (scripts/mlml.sh py sets WSP_GPU_FRAC = 0.78): the Slurm job holds the whole card and the lab rule is <= 80%, so
    the cap is WSP_GPU_FRAC itself; min(0.5, ...) gave 0.5 x 47.4 = 23.7 GiB on an A6000, under the ~25-31 GiB an opt
    training needs (OOM of 1.0_A_diag_opt_k16_codeb0_m, 12-01 10:39); the same rule as diag_opt 0e09567 and
    diag_opt_adapters f10d652, which this guard (called from write_tool.Session when computation is opt) overrode."""
    if not torch.cuda.is_available():
        return None
    total = torch.cuda.get_device_properties(0).total_memory
    if os.environ.get("WSP_GPU_FRAC"):
        cap = float(os.environ["WSP_GPU_FRAC"])
        assert 0.0 < cap <= 0.8, f"WSP_GPU_FRAC must be in (0, 0.8], got {cap}"
    else:
        cap = min(0.5, 48 * 2**30 / total)
    torch.cuda.set_per_process_memory_fraction(cap, 0)
    log(f"[gpu cap] opt computation: per-process CUDA memory fraction {cap:.3f}")
    return cap


# ---------------------------------------------------------------- progress file (run.py JOB CONTRACT)

class Progress:
    """Writes $RUN_PROGRESS atomically (run.py JOB CONTRACT). Token totals are this process's target and editor tokens."""

    def __init__(self, path=None, base=None):
        self.path = Path(path or os.environ.get("RUN_PROGRESS") or "progress.json")
        self.state = {"stage": "start", "k": 0, "n": None, "errors": 0, "target_tokens_in": 0, "target_tokens_out": 0,
                      "editor_tokens_in": 0, "editor_tokens_out": 0, "api_usd": 0, "last_progress_at": None,
                      "last_tool_call_at": None, "max_memory_allocated_gib": None}
        if base:
            self.state.update(base)

    def update(self, **kw):
        self.state.update(kw)
        if torch.cuda.is_available():
            try:
                n = range(torch.cuda.device_count())
                m = max(torch.cuda.max_memory_allocated(i) for i in n) / 2**30
                r = max(torch.cuda.max_memory_reserved(i) for i in n) / 2**30
                self.state["max_memory_allocated_gib"] = round(max(m, self.state.get("max_memory_allocated_gib") or 0), 3)
                # reserved (what the card loses besides the CUDA context; verifier re-gate) - peak and now
                self.state["max_memory_reserved_gib"] = round(max(r, self.state.get("max_memory_reserved_gib") or 0), 3)
                self.state["memory_reserved_gib_now"] = round(max(torch.cuda.memory_reserved(i) for i in n) / 2**30, 3)
            except RuntimeError:
                pass
        try:                                  # host peak RSS of this process (Linux ru_maxrss is in KiB)
            import resource
            self.state["max_host_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)
        except (ImportError, OSError):
            pass
        write_json(self.path, self.state)

    def tokens(self, tin, tout):
        self.state["target_tokens_in"] += int(tin)
        self.state["target_tokens_out"] += int(tout)
        self.state["last_progress_at"] = now_kst()
        import time as _t
        if _t.time() - getattr(self, "_last_write", 0) > 30:          # the heartbeat sees token progress inside long tool calls
            self._last_write = _t.time()
            self.update()


# ---------------------------------------------------------------- IWIBench, in process, with the two shims

_IWB = {}


def iwibench():
    """(families, scoring, runtime) modules of the official clone, with the transformers 5.22 shims installed."""
    if _IWB:
        return _IWB["families"], _IWB["scoring"], _IWB["runtime"]
    src = str(IWB_DIR / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    install_generate_shim()
    from iwibench import families, scoring, runtime                      # noqa: E402
    runtime.NativeTarget._prompt_ids = _prompt_ids_v5
    _IWB.update(families=families, scoring=scoring, runtime=runtime)
    return families, scoring, runtime


def install_generate_shim():
    import transformers.generation.utils as tgu
    if getattr(tgu.GenerationMixin.generate, "_wsp_compat", False):
        return
    orig = tgu.GenerationMixin.generate

    def generate_compat(self, *args, use_model_defaults=None, **kwargs):
        # transformers 5.22 removed `use_model_defaults`. IWIBench's NativeTarget.generate passes False together with an
        # explicit generation_config, greedy decoding and every sampling field set, so dropping it cannot change the output.
        if use_model_defaults not in (None, False):
            raise ValueError("use_model_defaults=True is not supported by this compatibility shim")
        return orig(self, *args, **kwargs)
    generate_compat._wsp_compat = True
    tgu.GenerationMixin.generate = generate_compat


def _prompt_ids_v5(self, prompt):
    """IWIBench NativeTarget._prompt_ids, robust to transformers 5 (apply_chat_template may return a mapping)."""
    if not isinstance(prompt, str):
        raise TypeError("prompts must contain text strings")
    # 1.1-t2: wsp_chat_kwargs is set only on an evaluation target bound by _native_target_bound (another target than IWIBench's
    # pinned Gemma); IWIBench's own NativeTarget has none, so its call is the one above, unchanged
    ids = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
                                             **getattr(self, "wsp_chat_kwargs", {}))
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    ids = list(ids)
    if ids and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [int(t) for t in ids]


def target_snapshot():
    """the loaded target's local snapshot (LOADED; Gemma 3 4B IT at the IWIBench revision unless select_target changed it)"""
    from huggingface_hub import snapshot_download
    return snapshot_download(LOADED["id"], revision=LOADED["revision"], local_files_only=True)


# ---------------------------------------------------------------- the build model (draft LM, float32)

END_TOKENS = ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|end|>", "<eos>")


class LM:
    """archive/0.x/draft/wsp/lm.py LM, for Gemma 3 4B IT only. Loaded as float32 (the same bfloat16 values): the draft's
    reason, greedy bfloat16 output changed with the batch size. Edited weights are rounded to bfloat16 values.
    1.1-t2: the loaded target is LOADED (select_target). The module paths below are the same for every TARGETS entry
    (1.1-t3: Qwen3.5-2B is the 4B's class; image-text-to-text wrapper: model.model.language_model.layers[l].mlp.down_proj, model.lm_head); Gemma has a
    post-feedforward norm, Qwen3.5 has none (has_post_norm False; only the closed computation's to_pre_norm reads it, and
    tool.yaml uses opt). Batched generation here never pads (prompts are grouped by length), so Qwen3.5's linear-attention
    layers see no padding; the training batch pads on the right, which a causal model's earlier positions never see."""

    def __init__(self, device="cuda", dtype=torch.float32, counter=None):
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        path = target_snapshot()
        self.device, self.template, self.counter = device, dict(LOADED["chat_template_kwargs"]), counter
        self.tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype).eval()
        if hasattr(model.model, "visual"):
            model.model.visual = None
        if getattr(model.model, "vision_tower", None) is not None:        # text only: the image encoder is never called
            model.model.vision_tower = None
        self.body = model.model.language_model
        self.model = model.to(device)
        self.head = model.lm_head
        self.layers = list(self.body.layers)
        self.L = len(self.layers)
        if not all(hasattr(getattr(layer, "mlp", None), "down_proj") for layer in self.layers):   # 1.1-t2: a dense MLP per layer
            raise RuntimeError(f"{LOADED['id']}: not every layer has mlp.down_proj (the edit's module); unsupported target")
        self.mlp_out = [layer.mlp.down_proj for layer in self.layers]
        self.post_norm = [getattr(layer, "post_feedforward_layernorm", None) for layer in self.layers]
        self.has_post_norm = self.post_norm[0] is not None
        self.d_model, self.d_mlp = self.mlp_out[0].weight.shape
        self.W0 = [m.weight.detach().to(torch.bfloat16).clone() for m in self.mlp_out]   # exact: the released values are bf16
        vocab = self.tok.get_vocab()
        self.end_ids = {vocab[t] for t in END_TOKENS if t in vocab} | {self.tok.eos_token_id}
        self.cap_h, self.cap_res, self.adds, self.phase, self.cap_last = None, None, [], None, False
        for l in range(self.L):
            self.mlp_out[l].register_forward_hook(self._mlp_hook(l))
            self.layers[l].register_forward_hook(self._block_hook(l))

    def _count(self, tin, tout):
        if self.counter is not None:
            self.counter(tin, tout)

    def _mlp_hook(self, l):
        def hook(mod, inp, out):
            if self.cap_h is not None:
                self.cap_h[l] = inp[0][:, -1:].detach() if self.cap_last else inp[0].detach()
            todo = [a for a in self.adds if a[0] == l]
            if not todo:
                return None
            out = out.clone()
            for _, where, vec in todo:
                vec = vec.to(out.dtype).to(out.device)
                if where == "all":
                    out += vec if vec.dim() == 1 else vec[:, None, :]
                elif where == "start":
                    if self.phase == "prompt":
                        out[:, -1] += vec
                else:
                    out[:, where] += vec
            return out
        return hook

    def _block_hook(self, l):
        def hook(mod, inp, out):
            if self.cap_res is not None:
                x = out[0] if isinstance(out, tuple) else out
                self.cap_res[l] = x[:, -1:].detach() if self.cap_last else x.detach()
        return hook

    def prompt_ids(self, question, instruction=None, **template):
        text = question if instruction is None else question + " " + instruction
        kw = dict(self.template)
        kw.update(template)
        s = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, **kw)
        return self.tok(s, add_special_tokens=False).input_ids

    def decode(self, tokens):
        return self.tok.decode([t for t in tokens if t not in self.end_ids]).strip()

    @torch.inference_mode()
    def run(self, ids, adds=(), logits=False, last_only=False):
        self.cap_h, self.cap_res, self.adds, self.phase, self.cap_last = {}, {}, list(adds), None, last_only
        try:
            out = self.body(input_ids=torch.tensor([ids], device=self.device))
            self._count(len(ids), 0)
            res = torch.stack([self.cap_res[l][0].float() for l in range(self.L)])
            hh = torch.stack([self.cap_h[l][0].float() for l in range(self.L)])
            if logits:
                return res, hh, self.head(out.last_hidden_state[0]).float()
            return res, hh
        finally:
            self.cap_h, self.cap_res, self.adds, self.cap_last = None, None, [], False

    @torch.inference_mode()
    def mlp_stats(self, ids, position):
        post, pre, hooks = {}, {}, []
        for l in range(self.L):
            hooks.append(self.post_norm[l].register_forward_hook(lambda m, i, o, l=l: post.__setitem__(l, o[0, position].detach().float())))
            hooks.append(self.mlp_out[l].register_forward_hook(lambda m, i, o, l=l: pre.__setitem__(l, o[0, position].detach().float().norm())))
        try:
            self.body(input_ids=torch.tensor([ids], device=self.device))
            self._count(len(ids), 0)
        finally:
            for h in hooks:
                h.remove()
        return torch.stack([post[l] for l in range(self.L)]), torch.stack([pre[l] for l in range(self.L)])

    def to_pre_norm(self, l, u, ybar, mnorm, strength):
        """draft lm.py to_pre_norm; `strength` is passed explicitly (the draft's default is 2 = configs/tool.yaml base_strength)"""
        g = 1.0 + self.post_norm[l].weight.detach().float()
        g = torch.where(g.abs() < 0.05, 0.05 * torch.where(g < 0, -torch.ones_like(g), torch.ones_like(g)), g)
        z = (ybar.to(g.device) + u.to(g.device)) / g
        return strength * mnorm.to(g.device) * z / z.norm()

    @torch.inference_mode()
    def logprobs(self, ids, adds=()):
        self.adds, self.phase = list(adds), None
        try:
            out = self.body(input_ids=torch.tensor([ids], device=self.device))
            self._count(len(ids), 0)
            return torch.log_softmax(self.head(out.last_hidden_state[0]).float(), -1)
        finally:
            self.adds = []

    @torch.inference_mode()
    def generate(self, prompts, max_new=40, adds=(), batch=64):
        out = [None] * len(prompts)
        by_len = {}
        for i, p in enumerate(prompts):
            by_len.setdefault(len(p), []).append(i)
        self.adds = list(adds)
        try:
            for idx_all in by_len.values():
                for s in range(0, len(idx_all), batch):
                    idx = idx_all[s:s + batch]
                    ids = torch.tensor([prompts[i] for i in idx], device=self.device)
                    self.phase = "prompt"
                    o = self.body(input_ids=ids, use_cache=True)
                    self.phase = "gen"
                    toks = [[] for _ in idx]
                    done = [False] * len(idx)
                    for _ in range(max_new):
                        nxt = self.head(o.last_hidden_state[:, -1]).float().argmax(-1)
                        for b, t in enumerate(nxt.tolist()):
                            if not done[b]:
                                toks[b].append(t)
                                done[b] = t in self.end_ids
                        if all(done):
                            break
                        o = self.body(input_ids=nxt[:, None], past_key_values=o.past_key_values, use_cache=True)
                    for b, i in enumerate(idx):
                        out[i] = toks[b]
                    self._count(sum(len(prompts[i]) for i in idx), sum(len(t) for t in toks))
        finally:
            self.adds, self.phase = [], None
        return out

    # ---- weights: the stack of installed edits, applied in order on top of the original weights
    def add_rank1(self, l, u, v, scale=1.0):
        W = self.mlp_out[l].weight
        new = W.data.float() + scale * torch.outer(u.float().to(W.device), v.float().to(W.device))
        W.data.copy_(new.to(torch.bfloat16).to(W.dtype))

    def restore(self):
        for m, w0 in zip(self.mlp_out, self.W0):
            m.weight.data.copy_(w0)

    def set_stack(self, stack):
        """stack: list of (edits, scale); edits = [dict(layer, u, v)] (draft lm.apply, applied one after another)"""
        self.restore()
        for edits, scale in stack:
            for e in edits:
                self.add_rank1(e["layer"], torch.as_tensor(e["u"]), torch.as_tensor(e["v"]), scale)
        self._stack = list(stack)

    @contextlib.contextmanager
    def original(self):
        """draft lm.original: the original weights inside the block, the current edits afterwards. Memory change only: the
        current weights are rebuilt from the stack (the same deterministic operations) instead of kept as a full copy."""
        stack = list(getattr(self, "_stack", []))
        if not stack:
            yield
            return
        self.restore()
        try:
            yield
        finally:
            self.set_stack(stack)


# ---------------------------------------------------------------- the evaluation target (IWIBench NativeTarget, bfloat16)

def _native_target_bound(runtime):
    """1.1-t2: IWIBench's NativeTarget accepts only its pinned Gemma 3 targets (runtime.MODEL_CLASSES). For another target
    the model is loaded as NativeTarget.__init__ loads one (local files only, bfloat16, eager attention, no remote code, the
    whole checkpoint) and bound with NativeTarget._bind, so generate (greedy, left padding, a fresh dynamic cache per call),
    next-token log-probabilities and inspect stay IWIBench's own code. Two things the Gemma snapshot supplies are set here:
      - the end of a turn: the Qwen3.5-4B snapshot has no generation_config.json, so the eos ids are the chat template's
        end tokens, END_TOKENS found in the vocabulary plus the tokenizer's eos (the same set as LM.end_ids;
        Qwen3.5: <|im_end|>, <|endoftext|>); NativeTarget.generate cuts each completion at the first of them;
      - the chat template arguments (LOADED, thinking off), read by _prompt_ids_v5.
    Left padding meets Qwen3.5's Gated DeltaNet layers as transformers handles it: padded positions are zeroed before the
    layer (apply_mask_to_padding_states), and the mrope positions come from the attention mask."""
    import transformers
    path = target_snapshot()
    tok = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=False).to("cuda")
    nt = runtime.NativeTarget.__new__(runtime.NativeTarget)
    nt._bind(model, tok, LOADED["id"], LOADED["revision"])
    vocab = tok.get_vocab()
    nt.generation_config.eos_token_id = sorted({vocab[t] for t in END_TOKENS if t in vocab} | {tok.eos_token_id})
    if nt.generation_config.pad_token_id is None:            # _bind took the tokenizer's pad; its eos if there is none
        nt.generation_config.pad_token_id = tok.eos_token_id
    nt.wsp_chat_kwargs = dict(LOADED["chat_template_kwargs"])
    return nt


class EvalTarget:  # noqa: E302
    """The official IWIBench NativeTarget (bfloat16, eager attention, greedy, left padding) bound to its own model copy.
    Dev and test answers come from here, so the reward is IWIBench's (directive §7.1). The same stack of edits as the
    build model is installed (same bfloat16 values)."""

    def __init__(self, counter=None):
        _, _, runtime = iwibench()
        if LOADED["id"] in runtime.MODEL_CLASSES:              # IWIBench's pinned Gemma (the default): its own constructor
            self.nt = runtime.NativeTarget(LOADED["id"], LOADED["revision"])
        else:                                                  # 1.1-t2: another target, bound to the same class
            self.nt = _native_target_bound(runtime)
        self.counter = counter
        self.layers = self.nt._layers()
        self.down = [layer.mlp.down_proj for layer in self.layers]
        self.W0 = [m.weight.detach().clone() for m in self.down]

    def set_stack(self, stack):
        with torch.no_grad():
            for m, w0 in zip(self.down, self.W0):
                m.weight.data.copy_(w0)
            for edits, scale in stack:
                for e in edits:
                    W = self.down[e["layer"]].weight
                    new = W.data.float() + scale * torch.outer(torch.as_tensor(e["u"]).float().to(W.device),
                                                               torch.as_tensor(e["v"]).float().to(W.device))
                    W.data.copy_(new.to(torch.bfloat16))
        self.nt.invalidate_cache()

    def generate(self, prompts, max_new, batch):
        """IWIBench NativeTarget.generate in batches of `batch` (prompt order kept). Returns texts."""
        out = []
        for s in range(0, len(prompts), batch):
            chunk = prompts[s:s + batch]
            res = self.nt.generate(chunk, max_new, [s + i for i in range(len(chunk))])
            if self.counter is not None:
                self.counter(sum(r["input_tokens"] for r in res), sum(r["output_tokens"] for r in res))
            out += [r["text"] for r in res]
        return out

    @torch.inference_mode()
    def next_token_logprobs(self, prompts):
        """log-probabilities of the first answer token for each prompt [n, V] (cpu, float32)"""
        out = []
        for p in prompts:
            ids = self.nt._prompt_ids(p)
            o = self.nt.model(input_ids=torch.tensor([ids], device=self.nt.device), use_cache=False, logits_to_keep=1)
            if self.counter is not None:
                self.counter(len(ids), 0)
            out.append(torch.log_softmax(o.logits[0, -1].float(), -1).cpu())
        return torch.stack(out)


# ---------------------------------------------------------------- archive/0.x/draft/wsp/edit.py (unchanged)

def shared_fraction(diffs):
    return float(diffs.mean(0).pow(2).sum() / diffs.pow(2).sum(1).mean())


def writes(d, S):
    u, prev = {}, None
    for l in S:
        u[l] = d[l] - (d[prev] if prev is not None else 0)
        prev = l
    return u


def fit_read_vector(H, y, lam):
    H, y = H.double(), y.double()
    reg = lam * H.pow(2).sum(1).mean()
    if H.shape[0] <= H.shape[1]:
        G = H @ H.T
        return (H.T @ torch.linalg.solve(G + reg * torch.eye(len(G), dtype=G.dtype, device=G.device), y)).float()
    C = H.T @ H
    return torch.linalg.solve(C + reg * torch.eye(len(C), dtype=C.dtype, device=C.device), H.T @ y).float()


def _gram(H, y, chunk=2048):
    """(H^T H, H^T y, mean squared row norm) in float64, as the draft. Speed change only (not the method): the products
    are formed in float32 blocks of `chunk` rows (TF32 off) and summed in float64; the draft formed them in float64,
    which this GPU runs at 1/64 of the float32 rate."""
    d = H.shape[1]
    C = torch.zeros(d, d, dtype=torch.float64, device=H.device)
    b = torch.zeros(d, dtype=torch.float64, device=H.device)
    for s in range(0, H.shape[0], chunk):
        h = H[s:s + chunk].float()
        C += (h.T @ h).double()
        b += (h.T @ y[s:s + chunk].float()).double()
    return C, b, H.double().pow(2).sum(1).mean()


def _gram_add(g1, g2, scale):
    return g1[0] + g2[0], g1[1] + g2[1], scale


def _solve(gram, lam):
    """the ridge solution of the draft (C + lam*scale*I)^-1 b; C + reg I is symmetric positive definite, so a Cholesky
    solve gives the same solution as the draft's LU solve at half the cost"""
    C, b, scale = gram
    A = C + lam * scale * torch.eye(len(C), dtype=C.dtype, device=C.device)
    L, info = torch.linalg.cholesky_ex(A)
    if int(info) != 0:
        return torch.linalg.solve(A, b).float()
    return torch.cholesky_solve(b[:, None], L)[:, 0].float()


def collect(lm, seqs, layers):
    H, y, q = {l: [] for l in layers}, [], []
    for s in seqs:
        _, hh = lm.run(s["ids"], adds=s.get("adds", ()))
        keep = torch.ones(len(s["ids"]), dtype=torch.bool, device=hh.device)
        keep[list(set(s.get("ignore", ())) - set(s["targets"]))] = False
        for l in layers:
            H[l].append(hh[l][keep].cpu())
        lab = torch.zeros(len(s["ids"]), device=hh.device)
        lab[list(s["targets"])] = 1.0
        y.append(lab[keep])
        q.append(torch.full((int(keep.sum()),), s["q"], device=hh.device))
    for l in layers:                    # memory only (verifier): one layer's list is freed as its tensor is built, so the
        H[l] = torch.cat(H[l])          # host peak is ~1x instead of ~2x; the same values in the same order
    return H, torch.cat(y), torch.cat(q)


def fit_gates(H, y, q, lams=(1e-3, 1e-2, 1e-1), held_fraction=0.25):
    with_target = set(q[y == 1].tolist())
    held, step = set(), max(1, round(1 / held_fraction))
    for group in (sorted(with_target), sorted(set(q.tolist()) - with_target)):
        held |= set(group[step - 1::step])
    tr = torch.tensor([int(i) not in held for i in q.tolist()], device=y.device)
    V, stats = {}, []
    for l, Hl in H.items():
        Hl = Hl.to(y.device)
        best = None
        primal = int(tr.sum()) > Hl.shape[1]
        gram_tr = _gram(Hl[tr], y[tr]) if primal else None
        gram_full = _gram_add(gram_tr, _gram(Hl[~tr], y[~tr]), Hl.double().pow(2).sum(1).mean()) if primal else None
        for lam in lams:
            g = Hl[~tr] @ (_solve(gram_tr, lam) if primal else fit_read_vector(Hl[tr], y[tr], lam))
            pos, neg = g[y[~tr] == 1], g[y[~tr] == 0]
            if len(pos) == 0 or len(neg) == 0:
                best = dict(layer=l, lam=lams[len(lams) // 2], target_mean=float("nan"), target_min=float("nan"),
                            other_max_abs=float("nan"), other_p99_abs=float("nan"), margin=float("nan"))
                break
            r = dict(layer=l, lam=lam, target_mean=float(pos.mean()), target_min=float(pos.min()),
                     other_max_abs=float(neg.abs().max()), other_p99_abs=float(neg.abs().quantile(0.99)),
                     margin=float(pos.min() - neg.abs().max()))
            if best is None or r["margin"] > best["margin"]:
                best = r
        del gram_tr
        V[l] = _solve(gram_full if primal else _gram(Hl, y), best["lam"]) if Hl.shape[0] > Hl.shape[1] \
            else fit_read_vector(Hl, y, best["lam"])
        del gram_full
        stats.append(best)
        del Hl
        torch.cuda.empty_cache()
    return V, stats


# ---------------------------------------------------------------- archive/0.x/draft/wsp/onpolicy.py (unchanged pieces)

def strip(lm, toks):
    return [t for t in toks if t not in lm.end_ids]


def aligned(lm, ids, answer, adds=(), original=False, gates=()):
    with (lm.original() if original else contextlib.nullcontext()):
        res, hh, logits = lm.run(ids + answer, adds=adds, logits=True)
    p, n = len(ids) - 1, len(answer) + 1
    out = (torch.log_softmax(logits[p:p + n], -1), res[:, p:p + n].clone())
    if gates:
        out += (torch.stack([gate_values(e, hh[:, p:p + n]) for e in gates]),)
    return out


def gate_values(edits, hh):
    return torch.stack([hh[e["layer"]] @ e["v"].to(hh.device) for e in edits]).mean(0)


def kl(lp1, lp0):
    return (lp1.exp() * (lp1 - lp0)).sum(-1)


def candidate_groups(lm, info, pts, cos_dist=0.5):
    """onpolicy.candidate_groups; info[qi] needs r1/r0 (last layer at least), kl, top_instr, top_cur"""
    from scipy.cluster.hierarchy import fcluster, linkage
    if not pts:
        return []
    X = torch.stack([info[qi]["r1"][-1, j] - info[qi]["r0"][-1, j] for qi, j in pts])
    kls = np.array([float(info[qi]["kl"][j]) for qi, j in pts])
    want = np.array([info[qi]["top_instr"][j] for qi, j in pts])
    parts = [("same next token for the instructed model", [np.flatnonzero(want == t) for t in np.unique(want)])]
    if len(pts) > 1:
        lab = fcluster(linkage(X.cpu().numpy(), "average", "cosine"), cos_dist, "distance")
        parts.append(("similar direction of the hidden-state difference", [np.flatnonzero(lab == c) for c in np.unique(lab)]))
    out = []
    for kind, groups in parts:
        for idx in groups:
            toks, cnt = np.unique(want[idx], return_counts=True)
            hist = sorted(([lm.tok.decode([int(t)]), int(n)] for t, n in zip(toks, cnt)), key=lambda x: -x[1])[:6]
            out.append(dict(kind=kind, size=len(idx), kl_sum=float(kls[idx].sum()), kl_mean=float(kls[idx].mean()),
                            median_position=float(np.median([pts[i][1] for i in idx])),
                            shared_fraction=shared_fraction(X[torch.as_tensor(idx, device=X.device)]),
                            instructed_next_tokens=hist, members=[pts[i] for i in idx]))
    out.sort(key=lambda g: -g["kl_sum"])
    return out


def measure(lm, Q, max_new, applied=(), keep_layers="last"):
    """onpolicy.measure: roll out the current model on each prompt (no instruction), feed its own answer to the instructed
    original model and to the current model, KL(instructed || current) at every answer position. applied: the edits
    already in the weights (a list of edit lists); a position where one of their read vectors is above 0.5 is marked
    taken (draft rule, restored on the verifier's request B1-2). keep_layers="all" keeps r1, r0 for every layer (cpu)."""
    own = [strip(lm, t) for t in lm.generate([q["ids0"] for q in Q], max_new)]
    info = []
    for q, o in zip(Q, own):
        lp1, r1 = aligned(lm, q["ids1"], o, original=True)
        cur = aligned(lm, q["ids0"], o, gates=list(applied))
        lp0, r0 = cur[0], cur[1]
        taken = (cur[2] > 0.5).any(0).cpu() if applied else torch.zeros(len(o) + 1, dtype=torch.bool)
        sl = slice(None) if keep_layers == "all" else slice(-1, None)
        info.append(dict(own=o, kl=kl(lp1, lp0).cpu(), r1=r1[sl].cpu(), r0=r0[sl].cpu(), taken=taken,
                         top_instr=lp1.argmax(-1).tolist(), top_cur=lp0.argmax(-1).tolist()))
        del lp1, lp0, r1, r0, cur
    return info


# ---------------------------------------------------------------- the conditional edit for given member positions

BUILD_TIMING = {}


def build_conditional_edit(lm, Qu, Qv, members_u, members_v, S, max_new, kl_min, base_strength, lams=(1e-3, 1e-2, 1e-1)):
    """onpolicy._build (each=False), split over two question sets.
    Qu/Qv: dicts with ids0, ids1, own (the current model's own answer, no end token), kl (cpu tensor over aligned
    positions, Qv only), and for Qu the residual difference at the member position (diff [L, d]).
    members_u: {qi: j} in Qu, members_v: {qi: j} in Qv (j = aligned answer position, 0 = last prompt token).
    u: mean over Qu members of (instructed - current) residual difference, split over the layers (edit.writes), turned
       into the vector added before Gemma's post-FF norm (lm.to_pre_norm at base_strength).
    v: ridge read vector per layer fitted on Qv: for a member question, its own answer up to the member position followed
       by what the instructed original model writes from there, with u switched on at the member position (label 1 there);
       for every question, its own answer as it is (label 1 at its member position, if any). Positions where the two
       models still disagree (KL > kl_min), other than the targets, are left out of the fit.
    Returns (edits [dict(layer, u, v)], fit stats); timing per part in BUILD_TIMING."""
    import time as _t
    t0 = _t.time()
    d = torch.stack([Qu[qi]["diff"] for qi in members_u]).mean(0).to(lm.device)
    u = writes(d, S)
    if lm.has_post_norm:
        st = [lm.mlp_stats(Qu[qi]["ids0"] + Qu[qi]["own"], len(Qu[qi]["ids0"]) - 1 + j) for qi, j in members_u.items()]
        ybar, mnorm = torch.stack([a for a, _ in st]).mean(0), torch.stack([b for _, b in st]).mean(0)
        u = {l: lm.to_pre_norm(l, u[l], ybar[l], mnorm[l], base_strength) for l in S}
    BUILD_TIMING["u"] = round(_t.time() - t0, 1)
    t0 = _t.time()
    order = list(members_v)
    with lm.original():
        conts = lm.generate([Qv[qi]["ids1"] + Qv[qi]["own"][:members_v[qi]] for qi in order], max_new) if order else []
    at = {qi: (members_v[qi], strip(lm, c)) for qi, c in zip(order, conts)}
    seqs, lp_instr = [], {}
    with lm.original():                                   # instructed original model on each member path (one weight swap)
        for qi, (j, cont) in at.items():
            ans = Qv[qi]["own"][:j] + cont
            lp_instr[qi] = aligned(lm, Qv[qi]["ids1"], ans)[0]
    for qi, q in enumerate(Qv):
        o, p0 = q["own"], len(q["ids0"]) - 1
        if qi in at:
            j, cont = at[qi]
            ans = o[:j] + cont
            adds = [(l, p0 + j, u[l]) for l in S]
            k = kl(lp_instr[qi], aligned(lm, q["ids0"], ans, adds=adds)[0])
            seqs.append(dict(q=qi, ids=q["ids0"] + ans, adds=adds, targets=[p0 + j],
                             ignore=[p0 + i for i in range(len(k)) if i != j and float(k[i]) > kl_min]))
        k = q["kl"]
        skip = [p0 + i for i in range(len(k)) if float(k[i]) > kl_min]
        seqs.append(dict(q=qi, ids=q["ids0"] + o, targets=[p0 + at[qi][0]] if qi in at else [], ignore=skip))
    del lp_instr
    BUILD_TIMING["continuations_and_kl"] = round(_t.time() - t0, 1)
    t0 = _t.time()
    H, y, qidx = collect(lm, seqs, S)
    BUILD_TIMING["collect"] = round(_t.time() - t0, 1)
    BUILD_TIMING["positions"] = int(y.numel())
    t0 = _t.time()
    V, stats = fit_gates(H, y, qidx, lams)
    BUILD_TIMING["fit"] = round(_t.time() - t0, 1)
    del H
    return [dict(layer=l, u=u[l].float().cpu(), v=V[l].cpu()) for l in S], stats
