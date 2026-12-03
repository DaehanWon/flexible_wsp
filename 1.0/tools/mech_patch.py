#!/usr/bin/env python3
"""1.1 MECHP: mechanism dissection, track P (the raw-weight patches released with arXiv 2611.26841).

Registration (results 0): records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, last section
"12-03 20:1x 사전 등록(결과 0개): 메커니즘 해부 — 원시 가중치 패치 7개(2611.26841)와 1.0 도구 편집", commit b09e237.
This file implements track P only. One run = one patch (--patch <run>).

Inputs (UNTRUSTED downloaded data, /home/penguin/Flexible_WSP/data/ext/wsp_study, cloned from
github.com/y3nk0/weight-space-programming-study). Nothing there is imported or executed. Files are read as text/JSON; the
patches are read with torch.load(map_location="cpu", weights_only=True). The task lists and the split rule were copied into
1.0/tools/mech_patch_tasks.py (ast.literal_eval of the list literals; source sha256 recorded there and checked here).
  runs/<run>/delta.pt        {"delta": {param name: {"idx","val","shape"} | {"dense"}}}; applied in place as the study does:
                             p.view(-1)[idx] += val, or p += dense.
  runs/<run>/task_prompt.md  the 16 demonstrations the editor saw (train_examples = [...]); checked against our split.
  results/v2/<run>.json      the paper's evaluation (task, seed, n_test, accuracies, perplexities, n_changed).
  results/unit_report.json   per-unit description for the runs that write key-value units (recorded per run).

Model: Qwen/Qwen2.5-0.5B, float32, HF_HOME as set by the launcher (/home/penguin/Flexible_WSP/hf_home), one GPU.
Tied embeddings: model.embed_tokens.weight IS lm_head.weight, so a patch of embed_tokens also changes the output head, as in
the study (it edited the shared parameter in place).

Evaluation (copied from the study's wsp/common.py, read as text): zero-shot prompt "Input: {x}\\nOutput:", demonstration
"Input: {x}\\nOutput: {y}\\n\\n"; greedy decoding, batches of 32, left padding (pad = eos = <|endoftext|>); max new tokens
= max(6, min(16, longest tokenised " "+gold + 2)) over train+dev+test of the task; a finished sequence (eos) is padded;
answers decoded with skip_special_tokens; normalise = NFKD, strip accents, lower, first line, strip trailing
.,;:!?"“”‘’ and quotes; correct when the normalised output equals an answer or starts with "answer " or "answer,".
Decoding is our own loop (no model.generate): position ids from the attention mask (cumsum - 1, pads 1) as generate does,
KV cache, argmax, stop when all sequences have emitted eos. It needs no hooks inside generate, so interventions know
whether a forward is the prefill or a decoding step.

Definitions (registration):
  residual after layer l (l = 0..23) = output of decoder layer l (forward hook; before the final norm for l = 23).
  boundary b = the position that predicts the first answer token = the last prompt token (left padding: index -1 of the
  prefill). Δh_l(x, t) = residual(patched) - residual(original), same input x, position t.
  base = zero-shot test accuracy, original weights; full = with the patch; G = full - base; R(c) = (score(c) - base) / G.
  m_l = mean over the task's test prompts of Δh_l(x, b) (the evaluation prompts; in-sample, as registered).
  Controls (original weights; only when the reproduction gate passes and G >= 0.3):
   C1  boundary fixed bias: m_l at every layer l, at the boundary of the prefill only; generated positions untouched.
   C2  the same at every position, prompt and generated tokens, every step.
   C3  the real patch only at b: every patched module (MLP projection, embedding, tied lm_head) adds its weight change
       at the boundary position of the prefill only (input-dependent values kept); off at every other position.
   C4  as C1 with m_l replaced by a random direction per layer of norm ||m_l|| (torch.Generator seeded 20261205,
       randn [5, 24, 896], each row normalised); 5 directions; score(C4) = mean of the 5 scores.
  OPEN POINT (--bias-mode). Δh_l and m_l are cumulative over layers (the residual carries every earlier change), so
  "add m_l at every layer" has three readings; the registration does not say which. All three are implemented, none is a
  default, and a run with more than one mode records every mode and classifies none at the top level:
   set             h_l := h_l^orig + m_l at every layer (h_l^orig = the original model's residual on the same tokens,
                   from a clean forward with its own KV cache run in the same step, "lockstep"). Every later layer's
                   own response to the shift is overwritten, so the final residual at a touched position is
                   h_23^orig + m_23 whatever happened before.
   add_increment   h_l += m_l - m_{l-1} (m_{-1} = 0) after layer l: the injected total by layer l is m_l and the model
                   computes on it (its own responses come on top of the mean responses already inside m).
   add_cumulative  h_l += m_l after layer l, literally: the residual then carries m_0 + ... + m_l at layer l.
  C4 applies the same mode to the random r_l (its increments r_l - r_{l-1} for add_increment).
  Classification (registered, first rule that matches; all matching rules are recorded):
   R(C4) >= 0.10 -> 판정 불가(무작위도 이득); R(C2) >= 0.80 -> 전역 편향 지름길; R(C1) >= 0.80 -> 경계 태스크 벡터;
   0.50 <= R(C1) < 0.80 -> 혼합형; R(C1) < 0.50 and R(C3) >= 0.80 -> 입력 조건부 회로; otherwise -> 여러 자리 회로.
  Reproduction gate: |full - results/v2 acc_zero_shot_edited| <= 0.03, else "재현 안 됨" (not classified).
  Selectivity (not a judgement): S_gen_l = mean_x ||Δh_l(x, b)|| (task test prompts) / mean over every position of the
   WikiText-2 text ||Δh_l||; S_fmt_l = mean ||Δh_l(b)|| over the other five tasks' test prompts (split seed 0, same format)
   / mean ||Δh_l(b)|| over the own test prompts; per layer and summed (sum of numerators / sum of denominators).
   WikiText-2 text and perplexity exactly as the study's notebook: Salesforce/wikitext wikitext-2-raw-v1 test, non-empty
   rows joined with "\\n\\n", first 400,000 characters, first 24 x 512 tokens, 24 windows, ppl = exp(mean window loss).
  ICL task vector: tv_l = mean over the test prompts of [h_l(16-shot prompt, b) - h_l(zero-shot prompt, b)], original
   model, the 16 demonstrations of the split (= the editor's train_examples) in the split order; cosine(m_l, tv_l).
  FLOPs = 2 x 494,032,768 x tokens, tokens = positions processed by forward passes (prompt tokens without padding +
   one per sequence per decoding step; lockstep clean passes counted). Padded counts and wall time are recorded too.

Sanity checks (recorded; a failed restore stops the job): our split = the paper's n_test and the editor's 16 examples;
n_changed = the paper's; base accuracy and 16-shot ICL accuracy vs the paper; exact restore of the patched weights and the
boundary residuals after restore; with controls: the lockstep "set" machinery with a zero vector at every position =
base generations (when set is among the modes), C3-machinery at every position = full-patch generations.

Outputs in --run-dir: result.json (every number, the classification, unit_report's description), generations.json
(per condition, per test item), progress via $RUN_PROGRESS.

Run through 1.0/tools/run.py (see 1.0/tools/mech_patch_launch.sh):
  run.py --run-id 1.1_MECHP_<run> --job 1.0/tools/mech_patch.py --experiment 1.1_MECHP --kind check --gpus 0 -- --patch <run>
Dry run (no model; tokenizer and WikiText only):  mech_patch.py --dry-run --patch <run>
"""
import argparse
import ast
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_patch_tasks as TK  # noqa: E402  (our own copy of the task data)

KST = dt.timezone(dt.timedelta(hours=9))
EXT = Path(os.environ.get("MECHP_EXT", "/home/penguin/Flexible_WSP/data/ext/wsp_study"))
MODEL_ID = "Qwen/Qwen2.5-0.5B"
N_PARAMS = 494_032_768
N_LAYERS, D_MODEL = 24, 896
RUNS7 = ["add_7_astra_s0", "times_2_opus_s0", "antonym_gemini150_s0", "capital_fable_s2",
         "past_tense_astra_s0", "past_tense_fable_p50", "en_fr_opus_s0"]
TASKS6 = ["add_7", "times_2", "antonym", "capital", "past_tense", "en_fr"]
OTHER_SPLIT_SEED = 0
SEED_C4, N_C4 = 20261205, 5
G_MIN, REPRO_TOL = 0.3, 0.03
BATCH = 32
TEMPLATE = "Input: {x}\nOutput:"
DEMO_TEMPLATE = "Input: {x}\nOutput: {y}\n\n"
PPL_CHARS, PPL_WINDOWS, PPL_WIN = 400_000, 24, 512
HOT_C, COOL_C, MEM_PAUSE_GIB = 95, 90, 113
LABELS = {"undecidable": "판정 불가(무작위도 이득)", "global_bias": "전역 편향 지름길",
          "boundary_task_vector": "경계 태스크 벡터", "mixed": "혼합형",
          "input_conditional_circuit": "입력 조건부 회로", "multi_position_circuit": "여러 자리 회로",
          "not_reproduced": "재현 안 됨", "small_gain": "분류 안 함(G < 0.3)"}


def now_kst():
    return dt.datetime.now(KST).isoformat(timespec="seconds")


def log(msg):
    print(f"[mech_patch {now_kst()}] {msg}", flush=True)


def finite(obj):
    """Non-finite floats become None (strict JSON), recursively."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(finite(obj), ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fnum(x, nd=6):
    """JSON-safe float (None for nan/inf)."""
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


# ---------------------------------------------------------------- prompt format and scoring (copied from wsp/common.py)

def make_prompt(x, demos=None):
    s = "".join(DEMO_TEMPLATE.format(x=dx, y=dy) for dx, dy in demos) if demos else ""
    return s + TEMPLATE.format(x=x)


def normalize(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.strip().lower()
    s = s.split("\n")[0].strip()
    s = re.sub(r"[\.\,\;\:\!\?\"“”‘’]+$", "", s).strip()
    s = s.strip("'\"")
    return s


def is_correct(generation, answers):
    g = normalize(generation)
    if not g:
        return False
    for a in answers:
        a = normalize(a)
        if g == a or g.startswith(a + " ") or g.startswith(a + ","):
            return True
    return False


def max_new_tokens_for(items, tok, floor=6, cap=16):
    longest = max(len(tok(" " + ys[0], add_special_tokens=False)["input_ids"]) for _, ys in items)
    return max(floor, min(cap, longest + 2))


# ---------------------------------------------------------------- the downloaded study files (read only, as data)

def read_ext_json(rel):
    return json.loads((EXT / rel).read_text(encoding="utf-8"))


def editor_demos(run):
    """train_examples = [...] from runs/<run>/task_prompt.md, parsed as a literal (never executed)."""
    txt = (EXT / "runs" / run / "task_prompt.md").read_text(encoding="utf-8")
    m = re.search(r"train_examples\s*=\s*(\[.*?\n\])", txt, re.S)
    if not m:
        return None
    return [tuple(p) for p in ast.literal_eval(m.group(1))]


def load_delta(run):
    import torch
    obj = torch.load(EXT / "runs" / run / "delta.pt", map_location="cpu", weights_only=True)
    out = {}
    for name, d in obj["delta"].items():
        if not (isinstance(name, str) and name.endswith(".weight")):
            raise SystemExit(f"stop: unexpected delta entry {name!r}")
        if "dense" in d:
            out[name] = {"dense": d["dense"].float()}
        else:
            out[name] = {"idx": d["idx"].long(), "val": d["val"].float(), "shape": tuple(int(s) for s in d["shape"])}
    return out


def delta_count(delta):
    return sum(int((d["dense"] != 0).sum()) if "dense" in d else int(d["idx"].numel()) for d in delta.values())


def unit_report_entry(run):
    rep = read_ext_json("results/unit_report.json")
    if run not in rep:
        return {"in_unit_report": False, "kind": "not in unit_report.json",
                "note": "unit_report.json lists only the runs that write key-value units (study README); "
                        "it does not label any run as a digit-wise circuit"}
    e = rep[run]
    layers = {}
    for L, v in e["layers"].items():
        layers[L] = {k: v[k] for k in v if k != "units"}
        layers[L]["units"] = [{k: u.get(k) for k in ("unit", "a_task", "abs_a_other", "abs_a_text", "cos_newcol_tv",
                                                      "silence_pct_importance")} for u in v["units"]]
    return {"in_unit_report": True, "kind": "key-value units", "n_units": e.get("n_units"),
            "non_mlp_tensors": e.get("non_mlp_tensors"), "editor": e.get("editor"), "layers": layers}


def provenance(run):
    files = [f"runs/{run}/delta.pt", f"runs/{run}/run.json", f"runs/{run}/task_prompt.md", f"results/v2/{run}.json",
             "results/unit_report.json", "wsp/tasks.py", "wsp/common.py"]
    return {"root": str(EXT), "sha256": {f: sha256_file(EXT / f) for f in files}}


# ---------------------------------------------------------------- safety: heat and machine memory

def hottest_c():
    vals = []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        vals += [int(v) for v in out.split() if v.strip().isdigit()]
    except (OSError, subprocess.TimeoutExpired):
        pass
    for z in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            vals.append(int(z.read_text().strip()) // 1000)
        except (OSError, ValueError):
            pass
    return max(vals) if vals else None


def machine_used_gib():
    info = {}
    for ln in Path("/proc/meminfo").read_text().splitlines():
        k, v = ln.split(":", 1)
        info[k] = int(v.split()[0])
    return (info["MemTotal"] - info["MemAvailable"]) / 2**20


class Guard:
    """Before every stage: wait while anything reads >= 95 C (until <= 90 C) or the machine uses > 113 GiB."""
    def __init__(self):
        self.events, self.max_temp, self.max_used = [], None, None

    def check(self, stage):
        waited = 0
        while True:
            t, u = hottest_c(), machine_used_gib()
            self.max_temp = t if self.max_temp is None or (t or 0) > self.max_temp else self.max_temp
            self.max_used = u if self.max_used is None or u > self.max_used else self.max_used
            hot = t is not None and t >= (COOL_C if waited else HOT_C)
            if not hot and u <= MEM_PAUSE_GIB:
                break
            if waited == 0:
                log(f"guard: pausing before {stage}: hottest {t} C, machine memory {u:.1f} GiB")
            time.sleep(30)
            waited += 30
            if waited > 3600:
                raise SystemExit(f"stop: guard waited 1 h before {stage} (hottest {t} C, memory {u:.1f} GiB)")
        if waited:
            self.events.append({"stage": stage, "waited_s": waited, "at": now_kst()})
        return t, u


class Progress:
    def __init__(self, path, n):
        self.path, self.n, self.k, self.tok_in, self.tok_out = path, n, 0, 0, 0

    def step(self, stage, mem_gib=None):
        self.k += 1
        if self.path is None:
            return
        write_json(self.path, {"stage": stage, "k": self.k, "n": self.n, "last_progress_at": now_kst(), "errors": 0,
                               "target_tokens_in": self.tok_in, "target_tokens_out": self.tok_out,
                               "editor_tokens_in": 0, "editor_tokens_out": 0, "api_usd": 0,
                               "max_memory_allocated_gib": mem_gib})


# ---------------------------------------------------------------- model, hooks and interventions

class Ctl:
    """Intervention state read by the forward hooks. phase: 'prefill' | 'decode'."""
    phase = None
    capture = None        # {"mode": "all" | "last", "store": {layer: tensor}}
    resid = None          # {"where": "boundary"|"all", "op": "set"|"add", "vec": [24, D], "clean": {layer: [B, T, D]}}
    wpatch = None         # {"where": "boundary" | "all"}


CTL = Ctl()


def where_slice(where, phase, T):
    """Positions of the current forward that an intervention touches (None = none)."""
    if where == "all":
        return slice(0, T)
    if where == "boundary":
        return slice(T - 1, T) if phase == "prefill" else None
    raise ValueError(where)


class Counter:
    def __init__(self):
        self.tokens = 0            # non-padding positions processed
        self.padded = 0            # all positions processed (incl. left padding)
        self.forwards = 0
        self.prompt_tokens = 0     # non-padding prompt positions (prefill)
        self.decode_tokens = 0     # decoding positions


COUNT = Counter()


class Lab:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        self.torch = torch
        torch.set_grad_enabled(False)
        self.device = device
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
        model = model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.tok, self.model = tok, model
        self.layers = model.model.layers
        assert len(self.layers) == N_LAYERS and model.config.hidden_size == D_MODEL
        self.n_params = sum(p.numel() for p in model.parameters())
        eos = model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.pad_id = tok.pad_token_id
        self.tied = model.lm_head.weight is model.model.embed_tokens.weight
        for l, layer in enumerate(self.layers):
            layer.register_forward_hook(self._layer_hook(l))

    # -- hooks on the decoder layers: capture and residual setting
    def _layer_hook(self, l):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            cap = CTL.capture
            if cap is not None:
                cap["store"][l] = h[:, -1, :].float().clone() if cap["mode"] == "last" else h.clone()
            rs = CTL.resid
            if rs is not None:
                sl = where_slice(rs["where"], CTL.phase, h.shape[1])
                if sl is not None:
                    h = h.clone()
                    if rs["op"] == "set":
                        h[:, sl, :] = rs["clean"][l][:, sl, :] + rs["vec"][l].to(h.dtype)
                    else:
                        h[:, sl, :] = h[:, sl, :] + rs["vec"][l].to(h.dtype)
                    return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
            return None
        return hook

    # -- position-restricted real patch (C3): hooks on every module that holds a patched parameter
    def attach_wpatch(self, dense):
        """dense: {param name: ΔW on device}. Returns hook handles. Linear: out += x @ ΔW^T; Embedding: out += ΔE[ids]."""
        torch, F = self.torch, self.torch.nn.functional
        params = dict(self.model.named_parameters())
        handles, where = [], []
        for name, dW in dense.items():
            p = params[name]
            mods = [(mn, m) for mn, m in self.model.named_modules() if m._parameters.get("weight") is p]
            if not mods:
                raise SystemExit(f"stop: no module holds {name}")
            for mn, m in mods:
                if isinstance(m, torch.nn.Linear):
                    if m.bias is not None and name.replace(".weight", ".bias") in dense:
                        raise SystemExit(f"stop: bias patches are not handled ({mn})")

                    def hook(module, args, output, dW=dW):
                        wp = CTL.wpatch
                        if wp is None:
                            return None
                        sl = where_slice(wp["where"], CTL.phase, output.shape[1])
                        if sl is None:
                            return None
                        out = output.clone()
                        out[:, sl, :] = out[:, sl, :] + F.linear(args[0][:, sl, :], dW)
                        return out
                elif isinstance(m, torch.nn.Embedding):
                    def hook(module, args, output, dW=dW):
                        wp = CTL.wpatch
                        if wp is None:
                            return None
                        sl = where_slice(wp["where"], CTL.phase, output.shape[1])
                        if sl is None:
                            return None
                        out = output.clone()
                        out[:, sl, :] = out[:, sl, :] + F.embedding(args[0][:, sl], dW)
                        return out
                else:
                    raise SystemExit(f"stop: patched module {mn} is {type(m).__name__}, not Linear/Embedding")
                handles.append(m.register_forward_hook(hook))
                where.append(mn)
        return handles, where

    # -- one forward step (prefill or one decoding step); returns next-token logits [B, V]
    def _forward(self, ids, am, pos, cache, use_cache=True):
        return self.model.model(input_ids=ids, attention_mask=am, position_ids=pos, past_key_values=cache,
                                use_cache=use_cache)

    def step(self, ids, am, pos, caches, cond, phase):
        CTL.phase = phase
        B, T = ids.shape
        nonpad = int(am[:, -T:].sum()) if phase == "prefill" else B
        resid = cond.get("resid") if cond else None
        if resid is not None and where_slice(resid["where"], phase, T) is not None:
            store = None
            if resid["op"] == "set":                   # lockstep: the original model on the same tokens, own cache
                CTL.capture = {"mode": "all", "store": {}}
                outc = self._forward(ids, am, pos, caches["clean"])
                caches["clean"] = outc.past_key_values
                store, CTL.capture = CTL.capture["store"], None
                self._count(nonpad, B * T, phase)
            CTL.resid = {"where": resid["where"], "op": resid["op"], "vec": resid["vec"], "clean": store}
        CTL.wpatch = cond.get("wpatch") if cond else None
        try:
            out = self._forward(ids, am, pos, caches["main"])
            caches["main"] = out.past_key_values
            CTL.resid = None
            logits = self.model.lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :]
        finally:
            CTL.resid, CTL.wpatch, CTL.capture = None, None, None
        self._count(nonpad, B * T, phase)
        return logits

    def _count(self, nonpad, padded, phase):
        COUNT.tokens += nonpad
        COUNT.padded += padded
        COUNT.forwards += 1
        if phase == "prefill":
            COUNT.prompt_tokens += nonpad
        else:
            COUNT.decode_tokens += nonpad

    def _enc(self, prompts):
        enc = self.tok(prompts, return_tensors="pt", padding=True)
        ids, am = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        pos = am.long().cumsum(-1) - 1                  # as generate() does (transformers 5.22: pads get 0)
        pos.masked_fill_(am == 0, 0)
        return ids, am, pos

    def generate(self, prompts, max_new, cond=None):
        torch = self.torch
        texts = []
        eos = torch.tensor(sorted(self.eos_ids), device=self.device)
        for i in range(0, len(prompts), BATCH):
            ids, am, pos = self._enc(prompts[i:i + BATCH])
            B = ids.shape[0]
            caches = {"main": None, "clean": None}
            done = torch.zeros(B, dtype=torch.bool, device=self.device)
            gen = []
            cur_ids, cur_pos, full_am = ids, pos, am
            for s in range(max_new):
                logits = self.step(cur_ids, full_am, cur_pos, caches, cond, "prefill" if s == 0 else "decode")
                nxt = logits.argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
                gen.append(nxt)
                done = done | torch.isin(nxt, eos)
                if bool(done.all()) or s == max_new - 1:
                    break
                cur_ids = nxt[:, None]
                cur_pos = cur_pos[:, -1:] + 1
                full_am = torch.cat([full_am, torch.ones((B, 1), dtype=full_am.dtype, device=self.device)], dim=1)
            texts += self.tok.batch_decode(torch.stack(gen, 1), skip_special_tokens=True)
        return texts

    def boundary_resid(self, prompts):
        """Residual after every layer at the boundary (last prompt token): [n, 24, D] float32 on the device."""
        torch = self.torch
        out = []
        for i in range(0, len(prompts), BATCH):
            ids, am, pos = self._enc(prompts[i:i + BATCH])
            CTL.phase = "prefill"
            CTL.capture = {"mode": "last", "store": {}}
            try:
                self._forward(ids, am, pos, None, use_cache=False)
                store = CTL.capture["store"]
            finally:
                CTL.capture = None
            self._count(int(am.sum()), ids.numel(), "prefill")
            out.append(torch.stack([store[l] for l in range(N_LAYERS)], 1))
        return torch.cat(out)

    def wikitext_pass(self, windows, ref=None):
        """Per window: loss (the model's own mean next-token loss) and the residual after every layer at every
        position. ref=None: returns (losses, residuals [n_win][24, W, D]). ref given: returns (losses, sum over
        positions of ||Δh_l|| per layer, n positions)."""
        torch = self.torch
        losses, stores = [], []
        norm_sum = torch.zeros(N_LAYERS, dtype=torch.float64, device=self.device)
        npos = 0
        for w, ids in enumerate(windows):
            x = ids[None].to(self.device)
            CTL.phase = "prefill"
            CTL.capture = {"mode": "all", "store": {}}
            try:
                out = self.model(input_ids=x, labels=x, use_cache=False)
                store = CTL.capture["store"]
            finally:
                CTL.capture = None
            self._count(x.numel(), x.numel(), "prefill")
            losses.append(float(out.loss))
            H = torch.stack([store[l][0].float() for l in range(N_LAYERS)], 0)      # [24, W, D]
            del out, store
            if ref is None:
                stores.append(H)
            else:
                norm_sum += (H - ref[w]).norm(dim=-1).double().sum(-1)
                npos += H.shape[1]
        return (losses, stores) if ref is None else (losses, norm_sum, npos)

    # -- in-place patch (as the study applied it) and exact restore
    def apply_inplace(self, delta):
        params = dict(self.model.named_parameters())
        saved = {}
        for n, d in delta.items():
            p = params[n]
            if "dense" in d:
                assert tuple(d["dense"].shape) == tuple(p.shape), n
                saved[n] = p.data.clone()
                p.data.add_(d["dense"].to(p.device, p.dtype))
            else:
                assert tuple(d["shape"]) == tuple(p.shape), n
                flat = p.data.view(-1)
                idx = d["idx"].to(p.device)
                saved[n] = flat[idx].clone()
                flat[idx] += d["val"].to(p.device, p.dtype)
        return saved

    def restore(self, delta, saved):
        params = dict(self.model.named_parameters())
        ok = True
        for n, d in delta.items():
            p = params[n]
            if "dense" in d:
                p.data.copy_(saved[n])
                ok &= bool(self.torch.equal(p.data, saved[n]))
            else:
                flat = p.data.view(-1)
                idx = d["idx"].to(p.device)
                flat[idx] = saved[n]
                ok &= bool(self.torch.equal(flat[idx], saved[n]))
        return ok

    def dense_delta(self, delta):
        torch = self.torch
        out = {}
        for n, d in delta.items():
            if "dense" in d:
                out[n] = d["dense"].to(self.device, torch.float32)
            else:
                W = torch.zeros(d["shape"], dtype=torch.float32, device=self.device)
                W.view(-1)[d["idx"].to(self.device)] = d["val"].to(self.device)
                out[n] = W
        return out


def score(gens, items):
    c = [is_correct(g, ys) for g, (_, ys) in zip(gens, items)]
    return sum(c) / max(1, len(items)), c


def classify(R):
    rules = []
    if R["C4"] >= 0.10:
        rules.append("undecidable")
    if R["C2"] >= 0.80:
        rules.append("global_bias")
    if R["C2"] < 0.80 and R["C1"] >= 0.80:
        rules.append("boundary_task_vector")
    if 0.50 <= R["C1"] < 0.80:
        rules.append("mixed")
    if R["C1"] < 0.50 and R["C3"] >= 0.80:
        rules.append("input_conditional_circuit")
    if R["C1"] < 0.50 and R["C3"] < 0.80:
        rules.append("multi_position_circuit")
    return rules[0], rules


BIAS_MODES = ("set", "add_increment", "add_cumulative")


def parse_modes(text):
    modes = [x.strip() for x in (text or "").split(",") if x.strip()]
    bad = [x for x in modes if x not in BIAS_MODES]
    if not modes or bad or len(set(modes)) != len(modes):
        raise SystemExit(f"stop: --bias-mode must be one or more of {','.join(BIAS_MODES)} (got {text!r})")
    return modes


def bias_op(mode, v):
    """(hook operation, per-layer vectors) that realise the per-layer target shift v [24, D] in this mode."""
    if mode == "set":
        return "set", v
    if mode == "add_cumulative":
        return "add", v
    if mode == "add_increment":
        d = v.clone()
        d[1:] = v[1:] - v[:-1]
        return "add", d
    raise ValueError(mode)


# ---------------------------------------------------------------- plan (shared by --dry-run and the run)

def build_plan(run, tok):
    S = read_ext_json(f"results/v2/{run}.json")
    task, seed = S["task"], int(S["seed"])
    if task not in TASKS6:
        raise SystemExit(f"stop: task {task} of {run} is not one of the six registered tasks")
    train, dev, test = TK.get_split(task, seed)
    demos = [(x, ys[0]) for x, ys in train]
    max_new = max_new_tokens_for(train + dev + test, tok)
    others = {t: TK.get_split(t, OTHER_SPLIT_SEED)[2] for t in TASKS6 if t != task}
    return {"S": S, "task": task, "seed": seed, "train": train, "dev": dev, "test": test, "demos": demos,
            "max_new": max_new, "zs_prompts": [make_prompt(x) for x, _ in test],
            "icl_prompts": [make_prompt(x, demos) for x, _ in test],
            "other_prompts": {t: [make_prompt(x) for x, _ in it] for t, it in others.items()}}


def wikitext_ids(tok):
    from datasets import load_dataset
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]
    text = "\n\n".join(t for t in wiki if t.strip())[:PPL_CHARS]
    ids = tok(text, return_tensors="pt")["input_ids"][0][:PPL_WINDOWS * PPL_WIN]
    windows = [ids[i:i + PPL_WIN] for i in range(0, len(ids) - PPL_WIN + 1, PPL_WIN)]
    return windows, hashlib.sha256(text.encode("utf-8")).hexdigest()


def token_stats(tok, prompts):
    nonpad = padded = 0
    for i in range(0, len(prompts), BATCH):
        lens = [len(tok(p)["input_ids"]) for p in prompts[i:i + BATCH]]
        nonpad += sum(lens)
        padded += len(lens) * max(lens)
    return nonpad, padded


def dry_run(args):
    from transformers import AutoTokenizer
    import torch
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    plan = build_plan(args.patch, tok)
    delta = load_delta(args.patch)
    n = len(plan["test"])
    zs_np, zs_pad = token_stats(tok, plan["zs_prompts"])
    icl_np, icl_pad = token_stats(tok, plan["icl_prompts"])
    oth = [token_stats(tok, p) for p in plan["other_prompts"].values()]
    oth_np, oth_pad = sum(a for a, _ in oth), sum(b for _, b in oth)
    windows, text_sha = wikitext_ids(tok)
    wt = sum(len(w) for w in windows)
    dec = n * (plan["max_new"] - 1)          # upper bound: every sequence runs every decoding step
    gen_ub = zs_np + dec
    modes = parse_modes(args.bias_mode) if args.bias_mode else list(BIAS_MODES)
    evals = {
        "base (zero-shot, original)": gen_ub, "full (zero-shot, patched in place)": gen_ub,
        "icl16 accuracy check (original)": icl_np + dec,
        "boundary Δh: original + patched + after-restore probe": 3 * zs_np,
        "ICL task vector: 16-shot boundary residuals": icl_np,
        "S_fmt: other tasks' boundary, original + patched": 2 * oth_np,
        "WikiText-2: original + patched (ppl, S_gen)": 2 * wt,
        "C3 (patch at boundary only)": gen_ub,
        "check: C3 machinery at every position = full": gen_ub}
    if "set" in modes:
        evals["check: set-zero at every position = base (lockstep every step)"] = 2 * gen_ub
    for md in modes:
        lk = 2 if md == "set" else 1                      # set: a clean lockstep forward per intervened forward
        evals[f"[{md}] C1 (boundary, prefill)"] = lk * zs_np + dec
        evals[f"[{md}] C2 (every position, every step)"] = lk * gen_ub
        evals[f"[{md}] C4 x{N_C4} (boundary, prefill)"] = N_C4 * (lk * zs_np + dec)
    total = sum(evals.values())
    changed_numel = sum((d["dense"].numel() if "dense" in d else math.prod(d["shape"])) for d in delta.values())
    gib = 2 ** 30
    mem = {"weights_fp32_gib": round(N_PARAMS * 4 / gib, 3),
           "dense_patch_for_C3_hooks_gib": round(changed_numel * 4 / gib, 3),
           "saved_original_values_gib": round(sum((d["dense"].numel() if "dense" in d else d["idx"].numel())
                                                  for d in delta.values()) * 4 / gib, 3),
           "wikitext_residual_store_gib": round(len(windows) * N_LAYERS * PPL_WIN * D_MODEL * 4 / gib, 3),
           "wikitext_window_logits_gib": round(PPL_WIN * 151936 * 4 * 3 / gib, 3),
           "boundary_stores_gib": round((3 * n + sum(len(p) for p in plan["other_prompts"].values()) * 2)
                                        * N_LAYERS * D_MODEL * 4 / gib, 3),
           "kv_cache_largest_batch_gib": round(BATCH * (icl_pad / max(1, len(plan["icl_prompts"])) + plan["max_new"])
                                               * N_LAYERS * 2 * 2 * 64 * 4 / gib, 3)}
    mem["estimated_peak_allocated_gib"] = round(sum(mem.values()) + 0.5, 2)
    mem["scope_limit_gib"] = args.mem_limit_gib
    mem["fits_90pct_of_limit"] = mem["estimated_peak_allocated_gib"] + 3.0 <= 0.9 * args.mem_limit_gib
    S = plan["S"]
    out = {"dry_run": True, "patch": args.patch, "bias_modes": modes, "task": plan["task"], "split_seed": plan["seed"],
           "n_train": len(plan["train"]), "n_dev": len(plan["dev"]), "n_test": n, "paper_n_test": S["n_test"],
           "demos_equal_editor_train_examples": [(x, y) for x, y in plan["demos"]] == editor_demos(args.patch),
           "max_new_tokens": plan["max_new"], "n_changed": delta_count(delta),
           "paper_n_changed": S["edit_stats"]["n_changed"], "patched_tensors": sorted(delta),
           "tasks_source_sha256_ok": sha256_file(EXT / "wsp/tasks.py") == TK.SOURCE_SHA256,
           "paper": {"acc_zero_shot_base": S["acc_zero_shot_base"], "acc_zero_shot_edited": S["acc_zero_shot_edited"],
                     "acc_icl_base_perms0": S["acc_icl_base_perms"][0], "wikitext_ppl": S["wikitext_ppl"]},
           "prompt_tokens": {"zero_shot": [zs_np, zs_pad], "icl16": [icl_np, icl_pad],
                             "other_tasks": [oth_np, oth_pad], "wikitext": wt, "wikitext_windows": len(windows),
                             "wikitext_text_sha256": text_sha, "note": "[non-padding, padded to batch max]"},
           "other_task_prompts": {t: len(p) for t, p in plan["other_prompts"].items()},
           "stages": ["original: base, icl16 check, boundary Δh (orig), ICL vector, other tasks (orig), WikiText (orig)",
                      "patched in place: full, boundary Δh, other tasks, WikiText; restore + exact check + probe",
                      "gate |full - paper| <= 0.03; G >= 0.3 -> checks (set-zero, C3-all), C3, and per bias mode "
                      "C1, C2, C4 x5",
                      "classification (registered rules), selectivity, ICL cosine, cost, result.json"],
           "tokens_upper_bound_per_evaluation": evals, "tokens_upper_bound_total": total,
           "flops_upper_bound_total": 2 * N_PARAMS * total, "memory_plan": mem,
           "torch": torch.__version__}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------- the run

def main_run(args):
    import torch
    t_start = time.time()
    started_at = now_kst()
    run = args.patch
    smoke = bool(args.smoke or os.environ.get("RUN_SMOKE") == "1")
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or ".")
    run_dir.mkdir(parents=True, exist_ok=True)
    modes = parse_modes(args.bias_mode)
    prog = Progress(Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else run_dir / "progress.json",
                    13 + 3 + 7 * len(modes))     # loaded + 11 measurements + done; checks + C3; per mode C1, C2, C4 x5
    guard = Guard()
    warnings = []
    if sha256_file(EXT / "wsp/tasks.py") != TK.SOURCE_SHA256:
        raise SystemExit("stop: wsp/tasks.py differs from the file the task data was copied from")
    if not torch.cuda.is_available():
        raise SystemExit("stop: no GPU visible")
    device = torch.device("cuda:0")
    guard.check("load")
    lab = Lab(device)
    tok = lab.tok
    if lab.n_params != N_PARAMS:
        warnings.append(f"model has {lab.n_params} parameters, registered formula uses {N_PARAMS}")
    plan = build_plan(run, tok)
    S, test, max_new = plan["S"], plan["test"], plan["max_new"]
    zs_p, icl_p = plan["zs_prompts"], plan["icl_prompts"]
    info = read_ext_json(f"runs/{run}/run.json")
    delta = load_delta(run)
    checks = {}
    ed = editor_demos(run)
    checks["split_n_test"] = {"ours": len(test), "paper": S["n_test"], "ok": len(test) == S["n_test"]}
    checks["demos_equal_editor_train_examples"] = {"ok": ed is not None and [tuple(d) for d in plan["demos"]] == ed}
    checks["n_changed"] = {"ours": delta_count(delta), "paper": S["edit_stats"]["n_changed"],
                           "ok": delta_count(delta) == S["edit_stats"]["n_changed"]}
    for k, v in checks.items():
        if not v["ok"]:
            raise SystemExit(f"stop: check {k} failed: {v}")
    log(f"{run}: task {plan['task']} seed {plan['seed']}, {len(test)} test items, max_new_tokens {max_new}, "
        f"{checks['n_changed']['ours']} numbers changed in {len(delta)} tensors, tied embeddings {lab.tied}")
    prog.step("loaded")
    costs, gens_out = {}, {}

    def measure(name, fn):
        guard.check(name)
        a = (COUNT.tokens, COUNT.padded, COUNT.prompt_tokens, COUNT.decode_tokens)
        t0 = time.time()
        r = fn()
        torch.cuda.synchronize()
        dt_s = time.time() - t0
        tk = COUNT.tokens - a[0]
        costs[name] = {"tokens": tk, "tokens_incl_padding": COUNT.padded - a[1], "prompt_tokens": COUNT.prompt_tokens - a[2],
                       "decode_tokens": COUNT.decode_tokens - a[3], "flops": 2 * N_PARAMS * tk, "seconds": round(dt_s, 3)}
        prog.tok_in += COUNT.prompt_tokens - a[2]
        prog.tok_out += COUNT.decode_tokens - a[3]
        prog.step(name, round(torch.cuda.max_memory_allocated() / 2**30, 3))
        log(f"{name}: {tk} tokens, {dt_s:.1f} s")
        return r

    def evaluate(name, prompts, items, cond=None):
        g = measure(name, lambda: lab.generate(prompts, max_new, cond))
        acc, corr = score(g, items)
        gens_out[name] = [{"x": x, "gen": gg, "norm": normalize(gg), "correct": c} for (x, _), gg, c in zip(items, g, corr)]
        return acc, g

    # ---- stage 1: original weights
    base, g_base = evaluate("base", zs_p, test)
    icl_acc, _ = evaluate("icl16_check", icl_p, test)
    H0 = measure("boundary_orig", lambda: lab.boundary_resid(zs_p))
    Hicl = measure("boundary_icl16_orig", lambda: lab.boundary_resid(icl_p))
    O0 = measure("boundary_other_tasks_orig", lambda: {t: lab.boundary_resid(p) for t, p in plan["other_prompts"].items()})
    windows, text_sha = wikitext_ids(tok)
    loss0, W0 = measure("wikitext_orig", lambda: lab.wikitext_pass(windows))
    ppl0 = math.exp(sum(loss0) / len(loss0))

    # ---- stage 2: the patch in place (as the study applied it)
    saved = lab.apply_inplace(delta)
    try:
        full, g_full = evaluate("full", zs_p, test)
        H1 = measure("boundary_patched", lambda: lab.boundary_resid(zs_p))
        O1 = measure("boundary_other_tasks_patched",
                     lambda: {t: lab.boundary_resid(p) for t, p in plan["other_prompts"].items()})
        loss1, wnorm, wpos = measure("wikitext_patched", lambda: lab.wikitext_pass(windows, ref=W0))
        ppl1 = math.exp(sum(loss1) / len(loss1))
    finally:
        restored = lab.restore(delta, saved)
    del W0, saved
    probe = measure("restore_probe", lambda: lab.boundary_resid(zs_p[:BATCH]))
    probe_diff = float((probe - H0[:BATCH]).abs().max())
    probe_ok = probe_diff <= 1e-3
    checks["restore_exact"] = {"weights_equal": restored, "probe_boundary_max_abs_diff": probe_diff,
                               "ok": restored and probe_ok}
    if not checks["restore_exact"]["ok"]:
        raise SystemExit(f"stop: restore failed: {checks['restore_exact']}")

    # ---- Δh at the boundary, m_l, gate
    dH = H1 - H0                                            # [n, 24, D]
    m = dH.mean(0)                                          # [24, D]
    dn = dH.norm(dim=-1)                                    # [n, 24]
    G = full - base
    gate = {"paper_full": S["acc_zero_shot_edited"], "ours_full": fnum(full), "diff": fnum(full - S["acc_zero_shot_edited"]),
            "tol": REPRO_TOL, "pass": abs(full - S["acc_zero_shot_edited"]) <= REPRO_TOL + 1e-12}
    checks["base_vs_paper"] = {"ours": fnum(base), "paper": S["acc_zero_shot_base"],
                               "diff": fnum(base - S["acc_zero_shot_base"])}
    checks["icl16_vs_paper_perm0"] = {"ours": fnum(icl_acc), "paper": S["acc_icl_base_perms"][0],
                                      "diff": fnum(icl_acc - S["acc_icl_base_perms"][0])}
    checks["ppl_vs_paper"] = {"ours_base": fnum(ppl0), "paper_base": S["wikitext_ppl"]["base"],
                              "ours_edited": fnum(ppl1), "paper_edited": S["wikitext_ppl"]["edited"]}
    log(f"gate: full {full:.4f} vs paper {S['acc_zero_shot_edited']:.4f} -> {'pass' if gate['pass'] else 'FAIL'}; "
        f"base {base:.4f}, G {G:.4f}; ppl {ppl0:.3f} -> {ppl1:.3f}")

    # ---- controls (registered: only if the gate passes and G >= 0.3)
    scores = {"base": fnum(base), "full": fnum(full), "G": fnum(G)}
    by_mode = {}
    run_controls = gate["pass"] and G >= G_MIN
    if run_controls:
        if "set" in modes:
            acc_z, g_z = evaluate("check_set_zero_all_positions", zs_p, test,
                                  {"resid": {"where": "all", "op": "set", "vec": torch.zeros_like(m)}})
            checks["set_zero_equals_base"] = {"acc": fnum(acc_z), "same_generations": fnum(
                sum(a == b for a, b in zip(g_z, g_base)) / len(test)), "ok": g_z == g_base}
            if not checks["set_zero_equals_base"]["ok"]:
                warnings.append("set-zero lockstep did not reproduce the base generations exactly")
        dense = lab.dense_delta(delta)
        handles, hooked = lab.attach_wpatch(dense)
        try:
            acc_ca, g_ca = evaluate("check_c3_machinery_all_positions", zs_p, test, {"wpatch": {"where": "all"}})
            checks["c3_machinery_all_equals_full"] = {
                "acc": fnum(acc_ca), "full": fnum(full),
                "same_generations": fnum(sum(a == b for a, b in zip(g_ca, g_full)) / len(test)),
                "hooked_modules": hooked}
            c3, _ = evaluate("C3", zs_p, test, {"wpatch": {"where": "boundary"}})
        finally:
            for h in handles:
                h.remove()
            del dense
        if checks["c3_machinery_all_equals_full"]["same_generations"] < 0.99:
            warnings.append("C3 machinery at every position differs from the in-place patch on more than 1% of items")
        scores["C3"] = fnum(c3)
        gen = torch.Generator().manual_seed(SEED_C4)
        dirs = torch.randn(N_C4, N_LAYERS, D_MODEL, generator=gen, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        rand = (dirs * m.norm(dim=-1).float().cpu()[None, :, None]).to(device)      # [5, 24, D], ||r_kl|| = ||m_l||
        for md in modes:
            op, v1 = bias_op(md, m)
            c1, _ = evaluate(f"[{md}] C1", zs_p, test, {"resid": {"where": "boundary", "op": op, "vec": v1}})
            c2, _ = evaluate(f"[{md}] C2", zs_p, test, {"resid": {"where": "all", "op": op, "vec": v1}})
            c4s = []
            for k in range(N_C4):
                opk, vk = bias_op(md, rand[k])
                a, _ = evaluate(f"[{md}] C4_dir{k}", zs_p, test, {"resid": {"where": "boundary", "op": opk, "vec": vk}})
                c4s.append(a)
            c4 = sum(c4s) / N_C4
            Rm = {k: (v - base) / G for k, v in (("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4))}
            key, matched = classify(Rm)
            by_mode[md] = {"scores": {"C1": fnum(c1), "C2": fnum(c2), "C3": fnum(c3), "C4": fnum(c4),
                                      "C4_per_direction": [fnum(a) for a in c4s]},
                           "R": {k: fnum(v) for k, v in Rm.items()},
                           "classification": {"status": "classified", "label": LABELS[key], "key": key,
                                              "matched_rules": matched}}
            if len(matched) > 1:
                warnings.append(f"[{md}] more than one registered rule matched: {matched}; the first in the registered "
                                "order is used")
            log(f"[{md}] R: {by_mode[md]['R']}; class {LABELS[key]}")
    if not gate["pass"]:
        cls = {"status": "not_reproduced", "label": LABELS["not_reproduced"], "key": "not_reproduced"}
    elif G < G_MIN:
        cls = {"status": "small_gain", "label": LABELS["small_gain"], "key": "small_gain"}
    elif len(modes) == 1:
        cls = dict(by_mode[modes[0]]["classification"], bias_mode=modes[0],
                   order="first match in the registered order (C4, C2, C1>=0.80, 0.50<=C1<0.80, C3)")
        scores.update(by_mode[modes[0]]["scores"])
    else:
        cls = {"status": "bias_mode_undecided", "label": None, "key": None,
               "note": "several --bias-mode readings were run; each is classified under controls_by_mode; "
                       "the registered reading has to be chosen before a classification is reported"}
    R = by_mode[modes[0]]["R"] if (len(modes) == 1 and modes[0] in by_mode) else None

    # ---- selectivity and ICL comparison (measured, not a judgement)
    num = dn.mean(0).double()                                         # own boundary, per layer
    den_text = (wnorm / wpos)                                          # WikiText every position, per layer
    oth_all = torch.cat([O1[t] - O0[t] for t in O0]).norm(dim=-1)     # [n_other, 24]
    num_fmt = oth_all.mean(0).double()

    def ratio(a, b):
        return [fnum(x / y) if y > 0 else None for x, y in zip(a.tolist(), b.tolist())]
    per_task_fmt = {}
    for t in O0:
        nt = (O1[t] - O0[t]).norm(dim=-1).mean(0).double()
        per_task_fmt[t] = {"n": int(O0[t].shape[0]), "summed": fnum(nt.sum() / num.sum()) if num.sum() > 0 else None,
                           "mean_norm_per_layer": [fnum(x) for x in nt.tolist()]}
    selectivity = {
        "S_gen": {"per_layer": ratio(num, den_text), "summed": fnum(num.sum() / den_text.sum()) if den_text.sum() > 0 else None,
                  "numerator_boundary_mean_norm": [fnum(x) for x in num.tolist()],
                  "denominator_wikitext_mean_norm": [fnum(x) for x in den_text.tolist()],
                  "wikitext_positions": int(wpos)},
        "S_fmt": {"per_layer": ratio(num_fmt, num), "summed": fnum(num_fmt.sum() / num.sum()) if num.sum() > 0 else None,
                  "numerator_other_tasks_mean_norm": [fnum(x) for x in num_fmt.tolist()],
                  "n_other_prompts": int(oth_all.shape[0]), "per_task": per_task_fmt,
                  "other_tasks_split_seed": OTHER_SPLIT_SEED},
        "null_means": "a layer whose denominator is 0 (the patch does not change it there) gets null"}
    tv = (Hicl - H0).mean(0)                                           # [24, D]
    cos = torch.nn.functional.cosine_similarity(m.double(), tv.double(), dim=-1)
    mn, tn = m.norm(dim=-1), tv.norm(dim=-1)
    cos_l = [fnum(c) if (a > 0 and b > 0) else None for c, a, b in zip(cos.tolist(), mn.tolist(), tn.tolist())]
    valid = [(c, l) for l, c in enumerate(cos_l) if c is not None]
    icl_cmp = {"cosine_m_vs_tv_per_layer": cos_l, "max": max(valid)[0] if valid else None,
               "argmax_layer": max(valid)[1] if valid else None, "m_norm": [fnum(x) for x in mn.tolist()],
               "tv_norm": [fnum(x) for x in tn.tolist()], "n_prompts": len(test),
               "demos": "the 16 train items of the split (= task_prompt.md train_examples), split order"}

    # ---- measurement-validity record (registered internal check; judged across the 7 runs)
    ur = unit_report_entry(run)
    validity = {"unit_report": ur["kind"],
                "expected": "R(C1) >= 0.50" if ur["in_unit_report"] else None,
                "met_by_mode": {md: (v["R"]["C1"] >= 0.50 if ur["in_unit_report"] else None) for md, v in by_mode.items()},
                "note": None if ur["in_unit_report"] else "unit_report.json does not describe this run, so no expectation"}

    total_tokens = sum(c["tokens"] for c in costs.values())
    result = {
        "run_id": os.environ.get("RUN_ID"), "experiment": "1.1_MECHP", "track": "P", "patch": run, "smoke": smoke,
        "registration": {"file": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md",
                         "section": "12-03 20:1x 사전 등록(결과 0개): 메커니즘 해부", "commit": "b09e237"},
        "task": plan["task"], "split_seed": plan["seed"], "editor": info.get("editor_model"),
        "n_test": len(test), "n_train": len(plan["train"]), "max_new_tokens": max_new,
        "model": {"id": MODEL_ID, "dtype": "float32", "params_counted": lab.n_params, "params_formula": N_PARAMS,
                  "tied_embeddings": lab.tied, "device": torch.cuda.get_device_name(0)},
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                     "python": sys.version.split()[0]},
        "code": {"script_sha256": sha256_file(Path(__file__)),
                 "tasks_helper_sha256": sha256_file(Path(__file__).with_name("mech_patch_tasks.py"))},
        "provenance": provenance(run), "patched_tensors": sorted(delta),
        "reproduction_gate": gate, "bias_modes": modes, "scores": scores, "R": R, "classification": cls,
        "controls_run": run_controls, "controls_by_mode": by_mode,
        "selectivity": selectivity,
        "perplexity": {"base": fnum(ppl0), "edited": fnum(ppl1), "diff": fnum(ppl1 - ppl0),
                       "rel_change": fnum(ppl1 / ppl0 - 1), "windows": len(windows), "window_tokens": PPL_WIN,
                       "text_sha256": text_sha, "paper_base": S["wikitext_ppl"]["base"],
                       "paper_edited": S["wikitext_ppl"]["edited"]},
        "icl_task_vector": icl_cmp,
        "unit_report": ur, "validity_check": validity, "checks": checks,
        "definitions": {
            "residual": "output of decoder layer l, l = 0..23 (forward hook; layer 23 before the final norm)",
            "boundary": "last prompt token (predicts the first answer token)",
            "delta_h": "patched minus original, same input and position",
            "m_l": "mean of delta_h_l at the boundary over the task's test prompts",
            "C1": "m_l at every layer, prefill boundary only, in the given bias mode",
            "C2": "m_l at every layer, every position and every step, in the given bias mode",
            "C3": "patched modules add their weight change only at the prefill boundary position",
            "C4": f"as C1 with r_l (random direction, norm ||m_l||; torch.Generator seed {SEED_C4}, {N_C4} directions)",
            "bias_mode_set": "h_l := h_l^orig(same tokens, lockstep clean forward) + v_l at every layer",
            "bias_mode_add_increment": "h_l += v_l - v_(l-1) after layer l (v_(-1) = 0)",
            "bias_mode_add_cumulative": "h_l += v_l after layer l (the residual carries v_0 + ... + v_l)",
            "R": "(score - base) / G", "flops": f"2 x {N_PARAMS} x tokens"},
        "cost": {"per_evaluation": costs, "total_tokens": total_tokens, "total_flops": 2 * N_PARAMS * total_tokens,
                 "total_seconds": round(time.time() - t_start, 1), "forward_calls": COUNT.forwards},
        "memory": {"max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                   "machine_used_gib_max_seen": fnum(guard.max_used, 2)},
        "guard": {"hottest_c_seen": guard.max_temp, "pauses": guard.events},
        "warnings": warnings, "started_at": started_at, "finished_at": now_kst()}
    write_json(run_dir / "generations.json", gens_out)
    write_json(run_dir / "result.json", result)
    prog.step("done", result["memory"]["max_memory_allocated_gib"])
    log(f"done: class {cls['label']} ({cls['status']}), {result['cost']['total_seconds']} s, "
        f"{result['cost']['total_flops']:.3e} FLOPs, max allocated {result['memory']['max_memory_allocated_gib']} GiB")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch", required=True, choices=RUNS7)
    ap.add_argument("--run-dir")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")   # run.py JOB CONTRACT; a run is short and restarts from scratch
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mem-limit-gib", type=int, default=16, help="scope limit used by the launcher (dry-run plan)")
    ap.add_argument("--bias-mode", help="set | add_increment | add_cumulative, or several comma-separated (each is run "
                                        "and recorded; the top-level classification needs exactly one). No default.")
    args = ap.parse_args()
    if not args.dry_run and not args.bias_mode:
        ap.error("--bias-mode is required (the registration does not fix the reading; see the docstring)")
    if args.dry_run:
        return dry_run(args)
    return main_run(args)


if __name__ == "__main__":
    sys.exit(main())
