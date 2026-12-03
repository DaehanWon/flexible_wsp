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
  Controls (original weights; only when the reproduction gate passes and G >= 0.3). Amended registration
  "12-03 20:5x 사전 등록 고침" (a9af167): the primary controls use the block direct write.
   blocks k: the embedding, and per layer the attention block output and the MLP block output (before the residual add).
   d^k(x, t) = patched block k output - original block k output on the same input, measured in the patched forward
   (blocks without a patched parameter: d = 0 by construction; patched MLP blocks are recomputed with the exact
   original weights; patched embedding likewise). dbar^k = mean over the test prompts of d^k(x, b).
   Amendment 2 ("12-03 21:0x 사전 등록 고침 2", 6c41346): positions have roles: the boundary, the fixed template tokens
   (tokens identical in every prompt of the format and part of the template text: 'Input' ':' [' ' before digits]
   '\n' 'Output'; found by role from the token prefix/suffix, not by absolute index) and the input-word positions.
   dbar^k_r = mean over the test prompts of d^k at role r.
   C1  dbar^k_r added to the ORIGINAL model's block k output at role r's position in the prefill, for the boundary and
       every template role; nothing at input-word positions; later layers compute normally. Secondary C1b = the
       amendment-1 C1 (boundary only); secondary 2-fold cross C1 (means of one half of the test items scored on the
       other half, both ways, the two scores averaged).
   C2  C1 plus the boundary mean added at every generated position (every decoding step).
   Tied lm_head: the output-layer share of an embedding-row patch stays on in C1, C2, C4 and the cross C1 (every
   logits computation); off in C1b. An operation that adds nothing anywhere logs a warning.
   C3  the real patch only at b: every patched module (MLP projection, embedding, tied lm_head) adds its weight change
       at the boundary position of the prefill only (input-dependent values kept); off at every other position.
   C4  at every (role, block) where C1 adds, a random direction of norm ||dbar^k_r|| (torch.Generator seeded
       20261205, randn [5, roles, 49, 896], rows normalised); 5 directions; score(C4) = mean of the 5 scores.
  Secondary, not judged (--secondary-modes): the three readings of the original wording on the cumulative residual Δh_l
  (m_l = mean Δh_l at b): set h_l := h_l^orig + m_l at every layer (lockstep clean forward); add_increment
  h_l += m_l - m_{l-1}; add_cumulative h_l += m_l. Their C1/C2/C4 (C4 with random r_l of norm ||m_l||) are recorded.
  Classification (registered, first rule that matches; all matching rules are recorded):
   R(C4) >= 0.10 -> 판정 불가(무작위도 이득); R(C2) >= 0.80 -> 전역 편향 지름길; R(C1) >= 0.80 -> 경계 태스크 벡터;
   0.50 <= R(C1) < 0.80 -> 혼합형; R(C1) < 0.50 and R(C3) >= 0.80 -> 입력 조건부 회로; otherwise -> 여러 자리 회로.
  Reproduction gate: |full - results/v2 acc_zero_shot_edited| <= 0.03, else "재현 안 됨" (not classified).
  Stage 2 (--stage2; registration "12-03 22:5x 사전 등록(결과 0개): 메커니즘 해부 2단계", c938d76). Generation step
   k >= 1 = the position where the patched model predicts answer token k+1 (decoding step k; k = 0 is the boundary).
   C5  C1 plus, at decoding step k of the original model, the mean direct write per block of step k measured during the
       patched model's own greedy generation (mean over the items that reach step k: no eos among tokens 1..k).
   C6  the real patch on at the boundary, the template positions and every generated position; off only at the
       input-word positions (C3's hooks with another position set; tied lm_head included).
   C7  at every C5 position a random direction with the same norm per block (seed 20261205, 5 directions).
   Extended classification, only for stage-1 "여러 자리 회로", first match: R(C7) >= 0.10 판정 불가; R(C5) >= 0.80
   다중 스텝 고정 편향; 0.50 <= R(C5) < 0.80 다중 스텝 혼합형; R(C5) < 0.50 and R(C6) >= 0.80 생성 자리 입력 조건부
   회로; otherwise 입력 낱말 자리까지 쓰는 회로. Other patches: C5-C7 recorded, class unchanged.
  Selectivity (not a judgement; amended: on ||d^k||): S_gen_k = mean_x ||d^k(x, b)|| (task test prompts) / mean over
   every position of the WikiText-2 text ||d^k||; S_fmt_k = mean ||d^k(b)|| over the other five tasks' test prompts
   (split seed 0, same format) / mean ||d^k(b)|| over the own test prompts; per block and summed over blocks (sum of
   numerators / sum of denominators). The same on cumulative ||Δh_l|| is kept as a secondary record.
   WikiText-2 text and perplexity exactly as the study's notebook: Salesforce/wikitext wikitext-2-raw-v1 test, non-empty
   rows joined with "\\n\\n", first 400,000 characters, first 24 x 512 tokens, 24 windows, ppl = exp(mean window loss).
  ICL task vector: tv_l = mean over the test prompts of [h_l(16-shot prompt, b) - h_l(zero-shot prompt, b)], original
   model, the 16 demonstrations of the split (= the editor's train_examples) in the split order; cosine(m_l, tv_l)
   (cumulative residual differences on both sides, as registered).
  Measurement check (amended): key-value runs per unit_report (antonym_gemini150_s0, capital_fable_s2,
   past_tense_fable_p50, times_2_opus_s0) are expected to give R(C1) >= 0.50; no expectation for the other three.
  FLOPs = 2 x 494,032,768 x tokens, tokens = positions processed by forward passes (prompt tokens without padding +
   one per sequence per decoding step; lockstep clean passes counted). Padded counts and wall time are recorded too.

Sanity checks (recorded; a failed restore stops the job): our split = the paper's n_test and the editor's 16 examples;
n_changed = the paper's; base accuracy and 16-shot ICL accuracy vs the paper; exact restore of the patched weights and the
boundary residuals after restore; the direct-write recomputation gives d = 0 on the original weights; with controls:
C3-machinery at every position = full-patch generations, and (secondary) lockstep set with a zero vector = base.

Outputs in --run-dir: result.json (every number, the classification, unit_report's description), generations.json
(per condition, per test item), progress via $RUN_PROGRESS.

Run through 1.0/tools/run.py (see 1.0/tools/mech_patch_launch.sh):
  run.py --run-id 1.1_MECHP_<run> --job 1.0/tools/mech_patch.py --experiment 1.1_MECHP --kind check --gpus 0 -- --patch <run>
  (primary always; --secondary-modes defaults to all three readings)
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
import socket
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_patch_tasks as TK  # noqa: E402  (our own copy of the task data)

KST = dt.timezone(dt.timedelta(hours=9))
# the downloaded study data: $MECHP_EXT, else <code tree>/data/ext/wsp_study (penguin and cs103 code snapshots link
# data/ to the project's data folder), else the penguin project folder
_TREE_EXT = Path(__file__).resolve().parents[2] / "data" / "ext" / "wsp_study"
EXT = Path(os.environ.get("MECHP_EXT") or (_TREE_EXT if _TREE_EXT.is_dir() else "/home/penguin/Flexible_WSP/data/ext/wsp_study"))
ON_PENGUIN = socket.gethostname().startswith("penguin")       # unified-memory machine: thermal zones and 115 GiB cap
MODEL_ID = "Qwen/Qwen2.5-0.5B"
N_PARAMS = 494_032_768
N_LAYERS, D_MODEL = 24, 896
K_BLOCKS = 1 + 2 * N_LAYERS            # block k: 0 = embedding, 1 + 2l = attention of layer l, 2 + 2l = MLP of layer l
BLOCK_NAMES = ["embed"] + [f"{kind}.{l}" for l in range(N_LAYERS) for kind in ("attn", "mlp")]
KV_RUNS = ("antonym_gemini150_s0", "capital_fable_s2", "past_tense_fable_p50", "times_2_opus_s0")   # unit_report kv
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
LABELS2 = {"undecidable": "판정 불가", "multi_step_fixed_bias": "다중 스텝 고정 편향",
           "multi_step_mixed": "다중 스텝 혼합형", "generated_position_conditional_circuit": "생성 자리 입력 조건부 회로",
           "input_word_circuit": "입력 낱말 자리까지 쓰는 회로"}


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


class GatedEdit:
    """Method G (registration 12-04 03:0x): a gated rank-1 write on down_proj, not a weight change:
    down_proj(x) + g_l(x) * u_l (v_l . x), g_l(x) = sigmoid(k_l . x + b_l), x = the down_proj input.
    Iterating gives the down_proj weight names it acts on (so the dissection's block bookkeeping is unchanged);
    Lab.apply_inplace / restore / attach_wpatch install it with forward hooks (weights are never changed)."""
    def __init__(self, layers):
        self.layers = {int(L): {k: v.float() for k, v in p.items()} for L, p in layers.items()}

    def names(self):
        return [f"model.layers.{L}.mlp.down_proj.weight" for L in sorted(self.layers)]

    def __iter__(self):
        return iter(self.names())

    def __contains__(self, name):
        return name in self.names()

    def __len__(self):
        return len(self.layers)

    def n_params(self):
        return sum(int(t.numel()) for p in self.layers.values() for t in p.values())


def gated_write(x, p):
    import torch
    g = torch.sigmoid(x @ p["k"] + p["b"])
    return g[..., None] * ((x @ p["v"])[..., None] * p["u"])


def load_delta(run=None, path=None):
    """The study's runs/<run>/delta.pt, or a delta file of ours (path) in the same format; a low-rank entry
    {"lr_b": [out, r], "lr_a": [r, in]} (our trained edits, experiment S) is expanded to dense lr_b @ lr_a; a file
    with "gated" (method G) gives a GatedEdit."""
    import torch
    obj = torch.load(path if path else EXT / "runs" / run / "delta.pt", map_location="cpu", weights_only=True)
    if "gated" in obj:
        return GatedEdit(obj["gated"])
    out = {}
    for name, d in obj["delta"].items():
        if not (isinstance(name, str) and name.endswith(".weight")):
            raise SystemExit(f"stop: unexpected delta entry {name!r}")
        if "lr_b" in d:
            out[name] = {"dense": (d["lr_b"].double() @ d["lr_a"].double()).float()}
        elif "dense" in d:
            out[name] = {"dense": d["dense"].float()}
        else:
            out[name] = {"idx": d["idx"].long(), "val": d["val"].float(), "shape": tuple(int(s) for s in d["shape"])}
    return out


def delta_count(delta):
    if isinstance(delta, GatedEdit):
        return delta.n_params()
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
    """The job's own GPU only (nvidia-smi --id=<CUDA_VISIBLE_DEVICES>; never a query of every card, so cs103's GPU0 is
    never read); on penguin also every thermal zone."""
    vals = []
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        try:
            out = subprocess.run(["nvidia-smi", f"--id={vis}", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=15).stdout
            vals += [int(v) for v in out.split() if v.strip().isdigit()]
        except (OSError, subprocess.TimeoutExpired):
            pass
    for z in (Path("/sys/class/thermal").glob("thermal_zone*/temp") if ON_PENGUIN else []):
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
            if not hot and (u <= MEM_PAUSE_GIB or not ON_PENGUIN):      # the 115 GiB cap is penguin's (unified memory)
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
    bb = None             # primary C1/C2/C4: {"roles": {role i: [K, D]}, "gen": [K, D] | None, "nz": set of blocks}
    dw = None             # direct-write capture (patched forward): {"mode": "last"|"roles"|"normsum", "store": {k: ..}}
    roles = None          # prefill of the current batch: [(rows, cols)] per template role (last = boundary)
    in_dw = False         # inside the original-weights recomputation of an attention block
    step = None           # generation step of the current forward: 0 = prefill (boundary), k >= 1 = decoding step k


CTL = Ctl()


def where_slice(where, phase, T):
    """Positions of the current forward that an intervention touches (None = none)."""
    if where == "all":
        return slice(0, T)
    if where == "boundary":
        return slice(T - 1, T) if phase == "prefill" else None
    raise ValueError(where)


def wp_targets(where, phase, T):
    """Index tuples a real-patch hook touches in the current forward: "boundary"/"all" as where_slice; "c6" = the
    template roles and the boundary in the prefill (CTL.roles; T == 1 is the lm_head call on the boundary) and every
    position in decoding steps, i.e. everything except the input-word (and padding) positions."""
    if where == "c6":
        if phase != "prefill" or T == 1:
            return [(slice(None), slice(0, T))]
        return list(CTL.roles)
    sl = where_slice(where, phase, T)
    return [] if sl is None else [(slice(None), sl)]


class Counter:
    def __init__(self):
        self.tokens = 0            # non-padding positions processed
        self.padded = 0            # all positions processed (incl. left padding)
        self.forwards = 0
        self.prompt_tokens = 0     # non-padding prompt positions (prefill)
        self.decode_tokens = 0     # decoding positions
        self.hook_flops = 0        # extra FLOPs of measurement hooks: direct-write recomputation and C3/C6 weight-change
                                   # products (2 x parameters of the recomputed block or ΔW x positions, padding incl.)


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
        self.tpl = None
        for l, layer in enumerate(self.layers):
            layer.register_forward_hook(self._layer_hook(l))
        model.model.embed_tokens.register_forward_hook(self._block_hook(0))
        for l, layer in enumerate(self.layers):
            layer.self_attn.register_forward_hook(self._block_hook(1 + 2 * l))
            layer.mlp.register_forward_hook(self._block_hook(2 + 2 * l))

    # -- primary controls: add a fixed vector to a block's output (embedding, attention, MLP) at chosen positions
    def _block_hook(self, k):
        """Adds fixed vectors to block k's output: in the prefill at the template-role positions of the batch
        (CTL.roles, one (rows, cols) per role), in decoding steps (C2 only) at the new generated position."""
        def hook(module, args, output):
            bb = CTL.bb
            if bb is None or k not in bb["nz"]:
                return None
            o = output[0] if isinstance(output, tuple) else output
            o = o.clone()
            if CTL.phase == "prefill":
                for r, vec in bb["roles"].items():
                    rows, cols = CTL.roles[r]
                    o[rows, cols, :] = o[rows, cols, :] + vec[k].to(o.dtype)
            elif bb.get("gen_steps") is not None:                 # C5/C7: a vector per generation step
                if CTL.step >= bb["gen_steps"].shape[0]:
                    return None
                o[:, -1, :] = o[:, -1, :] + bb["gen_steps"][CTL.step][k].to(o.dtype)
            elif bb.get("gen") is not None:                       # C2: the boundary mean at every generated step
                o[:, -1, :] = o[:, -1, :] + bb["gen"][k].to(o.dtype)
            else:
                return None
            return (o,) + tuple(output[1:]) if isinstance(output, tuple) else o
        return hook

    def set_template(self, lp, ls):
        self.tpl = (lp, ls)

    def role_index(self, am):
        """[(rows, cols)] for the template roles of a left-padded batch: lp prefix roles (after the padding), then ls
        suffix roles (aligned at the end); the last suffix role is the boundary."""
        torch = self.torch
        B, T = am.shape
        rows = torch.arange(B, device=am.device)
        pad = T - am.long().sum(1)
        lp, ls = self.tpl
        return [(rows, pad + j) for j in range(lp)] + [(rows, torch.full_like(pad, T - ls + j)) for j in range(ls)]

    # -- direct write d^k = patched block output - original block output on the same input (patched forward)
    def attach_dw(self, orig):
        """orig: {param name: ORIGINAL dense weight on the device}. Hooks on every block that holds a patched parameter;
        blocks without one have d = 0 by construction (same weights, same input). Returns (handles, blocks)."""
        F = self.torch.nn.functional
        blocks = {}
        for n in orig:
            if n == "model.embed_tokens.weight":
                blocks[0] = ("embed", None)
                continue
            mm = re.fullmatch(r"model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight", n)
            ma = re.fullmatch(r"model\.layers\.(\d+)\.self_attn\.(q|k|v|o)_proj\.weight", n)
            if mm:
                blocks[2 + 2 * int(mm.group(1))] = ("mlp", int(mm.group(1)))
            elif ma:
                blocks[1 + 2 * int(ma.group(1))] = ("attn", int(ma.group(1)))
            else:
                raise SystemExit(f"stop: the direct write of a patch on {n} is not implemented")
        handles = []
        for k, (kind, L) in sorted(blocks.items()):
            if kind == "embed":
                def hook(module, args, output, k=k, E0=orig["model.embed_tokens.weight"]):
                    if CTL.dw is not None:
                        self._dw_record(k, output - F.embedding(args[0], E0))      # a lookup: no FLOPs counted
                    return None
                handles.append(self.model.model.embed_tokens.register_forward_hook(hook))
            elif kind == "attn":
                att = self.layers[L].self_attn
                pre = f"model.layers.{L}.self_attn."
                p0 = {f"{x}_proj.weight": orig[pre + f"{x}_proj.weight"] for x in "qkvo" if pre + f"{x}_proj.weight" in orig}

                def ahook(module, args, kwargs, output, k=k, p0=p0):
                    # original attention block on the same input: the same call with the original projection weights
                    # (needs a no-cache forward: the original keys/values of earlier positions are not cached)
                    if CTL.dw is None or CTL.in_dw:
                        return None
                    if kwargs.get("past_key_values") is not None:
                        raise SystemExit("stop: attention direct write needs a no-cache forward")
                    CTL.in_dw = True
                    hs = kwargs.get("hidden_states", args[0] if args else None)
                    COUNT.hook_flops += 2 * sum(p.numel() for p in module.parameters()) * int(hs.shape[0] * hs.shape[1])
                    try:
                        o0 = self.torch.func.functional_call(module, p0, args, kwargs)[0]
                    finally:
                        CTL.in_dw = False
                    self._dw_record(k, output[0] - o0)
                    return None
                handles.append(att.register_forward_hook(ahook, with_kwargs=True))
            else:
                mlp = self.layers[L].mlp
                pre = f"model.layers.{L}.mlp."
                g = orig.get(pre + "gate_proj.weight", mlp.gate_proj.weight)
                u = orig.get(pre + "up_proj.weight", mlp.up_proj.weight)
                dn = orig.get(pre + "down_proj.weight", mlp.down_proj.weight)

                def hook(module, args, output, k=k, g=g, u=u, dn=dn):
                    if CTL.dw is not None:
                        x = args[0]
                        COUNT.hook_flops += 2 * (g.numel() + u.numel() + dn.numel()) * int(x.shape[0] * x.shape[1])
                        self._dw_record(k, output - F.linear(module.act_fn(F.linear(x, g)) * F.linear(x, u), dn))
                    return None
                handles.append(mlp.register_forward_hook(hook))
        return handles, sorted(blocks)

    def _dw_record(self, k, d):
        cap = CTL.dw
        if cap["mode"] == "last":
            cap["store"][k] = d[:, -1, :].float().clone()
        elif cap["mode"] == "roles":
            cap["store"][k] = self.torch.stack([d[rows, cols, :].float() for rows, cols in CTL.roles], 1)   # [B, R, D]
        else:
            cap["store"][k] = cap["store"].get(k, 0.0) + d.float().norm(dim=-1).double().sum()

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
    def attach_gated(self, ge, positional):
        """Hooks that add the gated write of a GatedEdit to down_proj's output: at every position (positional False:
        the edited model), or only at the positions of CTL.wpatch (C3, C6 and the all-positions check)."""
        handles = []
        for L, p0 in ge.layers.items():
            p = {k: v.to(self.device) for k, v in p0.items()}

            def hook(module, args, output, p=p):
                x = args[0]
                if not positional:
                    return output + gated_write(x, p).to(output.dtype)
                wp = CTL.wpatch
                if wp is None:
                    return None
                tg = wp_targets(wp["where"], CTL.phase, output.shape[1])
                if not tg:
                    return None
                out = output.clone()
                for idx in tg:
                    xi = x[idx]
                    COUNT.hook_flops += 2 * (2 * p["v"].numel() + p["u"].numel()) * (xi.numel() // xi.shape[-1])
                    out[idx] = out[idx] + gated_write(xi, p).to(out.dtype)
                return out
            handles.append(self.layers[L].mlp.down_proj.register_forward_hook(hook))
        return handles

    def attach_wpatch(self, dense):
        """dense: {param name: ΔW on device}. Returns hook handles. Linear: out += x @ ΔW^T; Embedding: out += ΔE[ids].
        A GatedEdit: its gated write at the selected positions."""
        if isinstance(dense, GatedEdit):
            return self.attach_gated(dense, positional=True), [f"model.layers.{L}.mlp.down_proj (gated)"
                                                                 for L in sorted(dense.layers)]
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
                        tg = wp_targets(wp["where"], CTL.phase, output.shape[1])
                        if not tg:
                            return None
                        out = output.clone()
                        for idx in tg:
                            xi = args[0][idx]
                            COUNT.hook_flops += 2 * dW.numel() * (xi.numel() // xi.shape[-1])
                            out[idx] = out[idx] + F.linear(xi, dW)
                        return out
                elif isinstance(m, torch.nn.Embedding):
                    def hook(module, args, output, dW=dW):
                        wp = CTL.wpatch
                        if wp is None:
                            return None
                        tg = wp_targets(wp["where"], CTL.phase, output.shape[1])
                        if not tg:
                            return None
                        out = output.clone()
                        for idx in tg:
                            out[idx] = out[idx] + F.embedding(args[0][idx], dW)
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
        CTL.bb = cond.get("bb") if cond else None
        try:
            out = self._forward(ids, am, pos, caches["main"])
            caches["main"] = out.past_key_values
            CTL.resid = None
            hl = out.last_hidden_state[:, -1:, :]
            logits = self.model.lm_head(hl)[:, -1, :]
            if cond and cond.get("head") is not None:     # tied lm_head share of an embedding-row patch, kept on
                logits = logits + self.torch.nn.functional.linear(hl, cond["head"])[:, -1, :]
        finally:
            CTL.resid, CTL.wpatch, CTL.capture, CTL.bb = None, None, None, None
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

    def generate(self, prompts, max_new, cond=None, keep=None):
        """keep: a list that receives (ids, attention mask, generated tokens [B, steps]) per batch."""
        torch = self.torch
        texts = []
        eos = torch.tensor(sorted(self.eos_ids), device=self.device)
        for i in range(0, len(prompts), BATCH):
            ids, am, pos = self._enc(prompts[i:i + BATCH])
            B = ids.shape[0]
            CTL.roles = self.role_index(am) if self.tpl else None
            caches = {"main": None, "clean": None}
            done = torch.zeros(B, dtype=torch.bool, device=self.device)
            gen = []
            cur_ids, cur_pos, full_am = ids, pos, am
            acc = cond.get("dw_gen") if cond else None    # per-step direct writes of the patched model's own decoding
            for s in range(max_new):
                CTL.step = s
                if acc is not None and s > 0:
                    CTL.dw = {"mode": "last", "store": {}}
                try:
                    logits = self.step(cur_ids, full_am, cur_pos, caches, cond, "prefill" if s == 0 else "decode")
                    dstore = CTL.dw["store"] if (acc is not None and s > 0) else None
                finally:
                    CTL.dw = None
                if dstore is not None:                    # rows still generating at step s (no eos among tokens 1..s)
                    act = (~done).float()
                    for kb, v in dstore.items():
                        acc["sum"][s, kb] += (v * act[:, None]).sum(0)
                    acc["n"][s] += act.sum()
                nxt = logits.argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
                gen.append(nxt)
                done = done | torch.isin(nxt, eos)
                if bool(done.all()) or s == max_new - 1:
                    break
                cur_ids = nxt[:, None]
                cur_pos = cur_pos[:, -1:] + 1
                full_am = torch.cat([full_am, torch.ones((B, 1), dtype=full_am.dtype, device=self.device)], dim=1)
            CTL.roles, CTL.step = None, None
            if keep is not None:
                keep.append((ids, am, torch.stack(gen, 1)))
            texts += self.tok.batch_decode(torch.stack(gen, 1), skip_special_tokens=True)
        return texts

    def step_dw_nocache(self, kept, max_new, acc):
        """Per-step direct writes of the patched model's own greedy generation, recomputed without a KV cache: for
        each step k >= 1 the prompt + generated tokens 1..k run once (no cache, attach_dw hooks on) and the direct
        write at the last position (= the position of step k) is summed over the rows with no eos among tokens 1..k.
        Same definition as the in-generation capture; needed when attention blocks are patched."""
        torch = self.torch
        eos = torch.tensor(sorted(self.eos_ids), device=self.device)
        for ids, am, gen in kept:
            B = ids.shape[0]
            for k in range(1, min(max_new, gen.shape[1])):    # decoding step k fed token k (as in generate)
                done = torch.isin(gen[:, :k], eos).any(1)
                act = (~done).float()
                if float(act.sum()) == 0:
                    break
                x = torch.cat([ids, gen[:, :k]], 1)
                m = torch.cat([am, torch.ones((B, k), dtype=am.dtype, device=self.device)], 1)
                pos = m.long().cumsum(-1) - 1
                pos.masked_fill_(m == 0, 0)
                CTL.phase = "prefill"
                CTL.dw = {"mode": "last", "store": {}}
                try:
                    self._forward(x, m, pos, None, use_cache=False)
                    dstore = CTL.dw["store"]
                finally:
                    CTL.dw = None
                self._count(int(m.sum()), x.numel(), "prefill")
                for kb, v in dstore.items():
                    acc["sum"][k, kb] += (v * act[:, None]).sum(0)
                acc["n"][k] += act.sum()

    def boundary_resid(self, prompts, with_dw=None):
        """Residual after every layer at the boundary (last prompt token): [n, 24, D] float32 on the device.
        with_dw (patched forward, attach_dw hooks on): also the direct write of every block,
        "last": at the boundary, [n, K, D]; "roles": at every template role (self.tpl; last = boundary), [n, R, K, D]."""
        torch = self.torch
        out, outd = [], []
        for i in range(0, len(prompts), BATCH):
            ids, am, pos = self._enc(prompts[i:i + BATCH])
            CTL.phase = "prefill"
            CTL.capture = {"mode": "last", "store": {}}
            CTL.dw = {"mode": with_dw, "store": {}} if with_dw else None
            CTL.roles = self.role_index(am) if with_dw == "roles" else None
            try:
                self._forward(ids, am, pos, None, use_cache=False)
                store, dstore = CTL.capture["store"], (CTL.dw or {}).get("store")
            finally:
                CTL.capture, CTL.dw, CTL.roles = None, None, None
            self._count(int(am.sum()), ids.numel(), "prefill")
            out.append(torch.stack([store[l] for l in range(N_LAYERS)], 1))
            if with_dw:
                shape = (ids.shape[0], K_BLOCKS, D_MODEL) if with_dw == "last" else \
                    (ids.shape[0], sum(self.tpl), K_BLOCKS, D_MODEL)
                D = torch.zeros(shape, dtype=torch.float32, device=self.device)
                for k, v in dstore.items():
                    if with_dw == "last":
                        D[:, k] = v
                    else:
                        D[:, :, k] = v
                outd.append(D)
        return (torch.cat(out), torch.cat(outd)) if with_dw else torch.cat(out)

    def wikitext_pass(self, windows, ref=None):
        """Per window: loss (the model's own mean next-token loss) and the residual after every layer at every
        position. ref=None: returns (losses, residuals [n_win][24, W, D]). ref given (patched forward, attach_dw hooks
        on): returns (losses, sum over positions of ||Δh_l|| per layer, n positions, sum over positions of ||d^k|| per
        block [K])."""
        torch = self.torch
        losses, stores = [], []
        norm_sum = torch.zeros(N_LAYERS, dtype=torch.float64, device=self.device)
        npos = 0
        dws = {"mode": "normsum", "store": {}}
        for w, ids in enumerate(windows):
            x = ids[None].to(self.device)
            CTL.phase = "prefill"
            CTL.capture = {"mode": "all", "store": {}}
            CTL.dw = dws if ref is not None else None
            try:
                out = self.model(input_ids=x, labels=x, use_cache=False)
                store = CTL.capture["store"]
            finally:
                CTL.capture, CTL.dw = None, None
            self._count(x.numel(), x.numel(), "prefill")
            losses.append(float(out.loss))
            H = torch.stack([store[l][0].float() for l in range(N_LAYERS)], 0)      # [24, W, D]
            del out, store
            if ref is None:
                stores.append(H)
            else:
                norm_sum += (H - ref[w]).norm(dim=-1).double().sum(-1)
                npos += H.shape[1]
        if ref is None:
            return losses, stores
        dsum = torch.zeros(K_BLOCKS, dtype=torch.float64, device=self.device)
        for k, v in dws["store"].items():
            dsum[k] = v
        return losses, norm_sum, npos, dsum

    # -- in-place patch (as the study applied it) and exact restore
    def apply_inplace(self, delta):
        if isinstance(delta, GatedEdit):                       # hooks, not a weight change
            return {"_gated_handles": self.attach_gated(delta, positional=False)}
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
        if isinstance(delta, GatedEdit):
            for h in saved["_gated_handles"]:
                h.remove()
            return True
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
        if isinstance(delta, GatedEdit):
            return delta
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


def s_gen_roles(mean_of_norms_per_role_and_block, denominator_per_block):
    """Amendment 12-04 01:xx (experiment S): mean over the C1 positions (boundary + fixed template roles) of
    sum_k ||d^k|| / mean over every WikiText-2 position of sum_k ||d^k||. Inputs: per role, the MEAN OVER THE TEST
    PROMPTS OF THE PER-POSITION NORM ||d^k(x, role)|| per block (not the norm of the mean vector); per block, the
    WikiText mean of the per-position norm. Returns (value, numerator, denominator); value is "+inf" when the
    denominator is 0 and the numerator > 0, None when both are 0."""
    roles = list(mean_of_norms_per_role_and_block.values())
    num = sum(sum(x or 0.0 for x in v) for v in roles) / len(roles)
    den = sum(x or 0.0 for x in denominator_per_block)
    if den > 0:
        return num / den, num, den
    return ("+inf" if num > 0 else None), num, den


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


def classify2(R):
    """Stage-2 extension (registration 12-03 22:5x), only for stage-1 multi_position_circuit; first match wins."""
    rules = []
    if R["C7"] >= 0.10:
        rules.append("undecidable")
    if R["C5"] >= 0.80:
        rules.append("multi_step_fixed_bias")
    if 0.50 <= R["C5"] < 0.80:
        rules.append("multi_step_mixed")
    if R["C5"] < 0.50 and R["C6"] >= 0.80:
        rules.append("generated_position_conditional_circuit")
    if R["C5"] < 0.50 and R["C6"] < 0.80:
        rules.append("input_word_circuit")
    return rules[0], rules


BIAS_MODES = ("set", "add_increment", "add_cumulative")


def parse_modes(text):
    if (text or "").strip() == "none":
        return []
    modes = [x.strip() for x in (text or "").split(",") if x.strip()]
    bad = [x for x in modes if x not in BIAS_MODES]
    if not modes or bad or len(set(modes)) != len(modes):
        raise SystemExit(f"stop: --secondary-modes must be none or some of {','.join(BIAS_MODES)} (got {text!r})")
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
    return build_plan_task(S["task"], int(S["seed"]), tok, S)


def build_plan_task(task, seed, tok, S=None):
    if task not in TASKS6:
        raise SystemExit(f"stop: task {task} is not one of the six registered tasks")
    train, dev, test = TK.get_split(task, seed)
    demos = [(x, ys[0]) for x, ys in train]
    max_new = max_new_tokens_for(train + dev + test, tok)
    others = {t: TK.get_split(t, OTHER_SPLIT_SEED)[2] for t in TASKS6 if t != task}
    lp, ls, role_names = template_roles(tok, [make_prompt(x) for x, _ in test])
    return {"S": S, "task": task, "seed": seed, "train": train, "dev": dev, "test": test, "demos": demos,
            "tpl": (lp, ls), "role_names": role_names,
            "max_new": max_new, "zs_prompts": [make_prompt(x) for x, _ in test],
            "icl_prompts": [make_prompt(x, demos) for x, _ in test],
            "other_prompts": {t: [make_prompt(x) for x, _ in it] for t, it in others.items()}}


def template_roles(tok, prompts):
    """Template-role tokens of the zero-shot format, by role, not by absolute index: the longest token prefix that is
    identical in every prompt and decodes to a prefix of "Input: ", and the longest identical token suffix that
    decodes to a suffix of "\nOutput:". For word inputs this is 'Input' ':' | '\n' 'Output' ':'; for numbers the
    space before the digits is its own identical token and joins the prefix. The last suffix role is the boundary."""
    ids = [tok(p)["input_ids"] for p in prompts]
    n_min = min(len(i) for i in ids)
    lp = 0
    while lp < n_min and len({i[lp] for i in ids}) == 1 and "Input: ".startswith(tok.decode(ids[0][:lp + 1])):
        lp += 1
    ls = 0
    while ls < n_min and len({i[-1 - ls] for i in ids}) == 1 and "\nOutput:".endswith(tok.decode(ids[0][-1 - ls:])):
        ls += 1
    if ls < 1 or lp + ls >= n_min:
        raise SystemExit(f"stop: template roles not found (prefix {lp}, suffix {ls}, shortest prompt {n_min} tokens)")
    names = [f"pre{j}:{tok.decode([ids[0][j]])!r}" for j in range(lp)] + \
            [f"suf{j}:{tok.decode([ids[0][len(ids[0]) - ls + j]])!r}" for j in range(ls)]
    return lp, ls, names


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
    modes = parse_modes(args.secondary_modes)
    evals = {
        "base (zero-shot, original)": gen_ub, "full (zero-shot, patched in place)": gen_ub,
        "icl16 accuracy check (original)": icl_np + dec,
        "boundary Δh: original + patched + after-restore probe": 3 * zs_np,
        "ICL task vector: 16-shot boundary residuals": icl_np,
        "S_fmt: other tasks' boundary, original + patched": 2 * oth_np,
        "WikiText-2: original + patched (ppl, S_gen)": 2 * wt,
        "C3 (patch at boundary only)": gen_ub,
        "check: C3 machinery at every position = full": gen_ub,
        "primary C1 (mean direct write per template role and block)": gen_ub,
        "secondary C1b (boundary only, amendment 1)": gen_ub,
        "primary C2 (C1 + boundary mean at generated positions)": gen_ub,
        f"primary C4 x{N_C4} (random per role and block)": N_C4 * gen_ub,
        "secondary 2-fold cross C1 (both halves)": gen_ub}
    if args.stage2:
        evals.update({"stage 2 C5 (C1 + per-step mean direct writes)": gen_ub,
                      "stage 2 C6 (real patch except input-word positions)": gen_ub,
                      f"stage 2 C7 x{N_C4} (random at the C5 positions)": N_C4 * gen_ub})
    if "set" in modes:
        evals["[secondary] check: set-zero at every position = base (lockstep every step)"] = 2 * gen_ub
    for md in modes:
        lk = 2 if md == "set" else 1                      # set: a clean lockstep forward per intervened forward
        evals[f"[secondary {md}] C1"] = lk * zs_np + dec
        evals[f"[secondary {md}] C2"] = lk * gen_ub
        evals[f"[secondary {md}] C4 x{N_C4}"] = N_C4 * (lk * zs_np + dec)
    total = sum(evals.values())
    changed_numel = sum((d["dense"].numel() if "dense" in d else math.prod(d["shape"])) for d in delta.values())
    gib = 2 ** 30
    mem = {"weights_fp32_gib": round(N_PARAMS * 4 / gib, 3),
           "dense_patch_for_C3_hooks_gib": round(changed_numel * 4 / gib, 3),
           "original_copies_for_direct_write_gib": round(changed_numel * 4 / gib, 3),
           "direct_write_boundary_stores_gib": round((n + sum(len(p) for p in plan["other_prompts"].values()))
                                                     * K_BLOCKS * D_MODEL * 4 / gib, 3),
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
    out = {"dry_run": True, "patch": args.patch, "stage2": bool(args.stage2), "secondary_modes": modes,
           "template_roles": plan["role_names"], "task": plan["task"], "split_seed": plan["seed"],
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
                      "gate |full - paper| <= 0.03; G >= 0.3 -> C3 (+ check), primary C1, C2, C4 x5 on block direct "
                      "writes; secondary readings on cumulative Δh",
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
    trained = bool(getattr(args, "delta_file", None))     # experiment S: our trained edit, dissected the same way
    run = args.label if trained else args.patch
    ref_run = args.ref_run if trained else args.patch      # the study run whose task and split are used
    smoke = bool(args.smoke or os.environ.get("RUN_SMOKE") == "1")
    run_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or ".")
    run_dir.mkdir(parents=True, exist_ok=True)
    sec_modes = parse_modes(args.secondary_modes)
    n_steps_controls = 2 + (3 + N_C4 + 2) + 7 * len(sec_modes) + (1 if "set" in sec_modes else 0) + \
        ((2 + N_C4) if args.stage2 else 0) + (1 if getattr(args, "step_dw", "ingen") == "nocache" else 0)
    prog = Progress(Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else run_dir / "progress.json",
                    13 + n_steps_controls)       # loaded + 11 measurements + done, + the control evaluations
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
    plan = build_plan(ref_run, tok)
    lab.set_template(*plan["tpl"])
    S, test, max_new = plan["S"], plan["test"], plan["max_new"]
    zs_p, icl_p = plan["zs_prompts"], plan["icl_prompts"]
    info = {"editor_model": args.label} if trained else read_ext_json(f"runs/{run}/run.json")
    delta = load_delta(path=args.delta_file) if trained else load_delta(run)
    checks = {}
    ed = editor_demos(ref_run)
    checks["split_n_test"] = {"ours": len(test), "paper": S["n_test"], "ok": len(test) == S["n_test"]}
    checks["demos_equal_editor_train_examples"] = {"ok": ed is not None and [tuple(d) for d in plan["demos"]] == ed}
    if not trained:
        checks["n_changed"] = {"ours": delta_count(delta), "paper": S["edit_stats"]["n_changed"],
                               "ok": delta_count(delta) == S["edit_stats"]["n_changed"]}
    attn_patched = any(".self_attn." in n for n in delta)
    step_dw = getattr(args, "step_dw", "ingen")
    if attn_patched and step_dw != "nocache":
        raise SystemExit("stop: attention blocks are patched; the per-step direct writes need --step-dw nocache")
    for k, v in checks.items():
        if not v["ok"]:
            raise SystemExit(f"stop: check {k} failed: {v}")
    log(f"{run}: task {plan['task']} seed {plan['seed']}, {len(test)} test items, max_new_tokens {max_new}, "
        f"{delta_count(delta)} numbers changed in {len(delta)} tensors, tied embeddings {lab.tied}")
    prog.step("loaded")
    costs, gens_out = {}, {}

    def measure(name, fn):
        guard.check(name)
        a = (COUNT.tokens, COUNT.padded, COUNT.prompt_tokens, COUNT.decode_tokens, COUNT.hook_flops)
        t0 = time.time()
        r = fn()
        torch.cuda.synchronize()
        dt_s = time.time() - t0
        tk = COUNT.tokens - a[0]
        costs[name] = {"tokens": tk, "tokens_incl_padding": COUNT.padded - a[1], "prompt_tokens": COUNT.prompt_tokens - a[2],
                       "decode_tokens": COUNT.decode_tokens - a[3], "flops": 2 * N_PARAMS * tk,
                       "hook_flops": COUNT.hook_flops - a[4], "seconds": round(dt_s, 3)}
        prog.tok_in += COUNT.prompt_tokens - a[2]
        prog.tok_out += COUNT.decode_tokens - a[3]
        prog.step(name, round(torch.cuda.max_memory_allocated() / 2**30, 3))
        log(f"{name}: {tk} tokens, {dt_s:.1f} s")
        return r

    def evaluate(name, prompts, items, cond=None, keep=None):
        g = measure(name, lambda: lab.generate(prompts, max_new, cond, keep=keep))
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

    # ---- stage 2: the patch in place (as the study applied it); direct writes measured in this forward
    params = dict(lab.model.named_parameters())
    orig = {n: params[n].data.clone() for n in delta}                 # exact original tensors for the direct write
    saved = lab.apply_inplace(delta)
    dw_handles, dw_blocks = lab.attach_dw(orig)
    try:
        gen_acc = {"sum": torch.zeros(max_new, K_BLOCKS, D_MODEL, dtype=torch.float64, device=device),
                   "n": torch.zeros(max_new, dtype=torch.float64, device=device)}
        kept = []
        if step_dw == "ingen":
            full, g_full = evaluate("full", zs_p, test, {"dw_gen": gen_acc})   # also the per-step direct writes
        else:
            gen_ing = None if attn_patched else {"sum": torch.zeros_like(gen_acc["sum"]), "n": torch.zeros_like(gen_acc["n"])}
            full, g_full = evaluate("full", zs_p, test, {"dw_gen": gen_ing} if gen_ing else None, keep=kept)
            measure("step_direct_writes_nocache", lambda: lab.step_dw_nocache(kept, max_new, gen_acc))
            if gen_ing is not None:                   # both ways available (no attention patch): they must agree
                a1 = gen_acc["sum"] / gen_acc["n"].clamp(min=1)[:, None, None]
                a2 = gen_ing["sum"] / gen_ing["n"].clamp(min=1)[:, None, None]
                checks["step_dw_nocache_vs_ingen"] = {"max_abs": float((a1 - a2).abs().max()),
                                                      "n_equal": bool(torch.equal(gen_acc["n"], gen_ing["n"]))}
            del kept
        H1, D1r = measure("boundary_patched", lambda: lab.boundary_resid(zs_p, with_dw="roles"))
        OD = measure("boundary_other_tasks_patched",
                     lambda: {t: lab.boundary_resid(p, with_dw="last") for t, p in plan["other_prompts"].items()})
        loss1, wnorm, wpos, wdw = measure("wikitext_patched", lambda: lab.wikitext_pass(windows, ref=W0))
        ppl1 = math.exp(sum(loss1) / len(loss1))
    finally:
        for h in dw_handles:
            h.remove()
        restored = lab.restore(delta, saved)
    O1 = {t: v[0] for t, v in OD.items()}
    OD1 = {t: v[1] for t, v in OD.items()}
    del W0, saved
    # after restore: residual probe, and the direct-write hooks on the ORIGINAL weights must give d = 0
    dw_handles, _ = lab.attach_dw(orig)
    try:
        probe, Dz = measure("restore_probe", lambda: lab.boundary_resid(zs_p[:BATCH], with_dw="roles"))
    finally:
        for h in dw_handles:
            h.remove()
    del orig
    probe_diff = float((probe - H0[:BATCH]).abs().max())
    checks["restore_exact"] = {"weights_equal": restored, "probe_boundary_max_abs_diff": probe_diff,
                               "ok": restored and probe_diff <= 1e-3}
    checks["direct_write_zero_on_original"] = {"max_abs": float(Dz.abs().max()), "ok": float(Dz.abs().max()) <= 1e-5}
    if not checks["restore_exact"]["ok"]:
        raise SystemExit(f"stop: restore failed: {checks['restore_exact']}")
    if not checks["direct_write_zero_on_original"]["ok"]:
        warnings.append("the direct-write recomputation is not exactly the module's output on the original weights")

    # ---- cumulative Δh (secondary readings, ICL cosine), block direct writes (primary), gate
    dH = H1 - H0                                            # [n, 24, D]
    m = dH.mean(0)                                          # [24, D]
    dn = dH.norm(dim=-1)                                    # [n, 24]
    D1 = D1r[:, -1]                                         # [n, K, D]  direct writes at the boundary
    nstep = gen_acc["n"].clamp(min=1)[:, None, None]
    gen_mean = (gen_acc["sum"] / nstep).float()             # [max_new, K, D] per-step mean (step 0 unused, zero)
    gen_mean[gen_acc["n"] == 0] = 0
    gen_info = {"n_items_reaching_step": [int(x) for x in gen_acc["n"].tolist()],
                "mean_norm_sum_over_blocks_per_step": [fnum(x) for x in gen_mean.norm(dim=-1).sum(-1).tolist()],
                "note": "step k >= 1 = decoding step k of the patched model's own greedy generation (predicts answer "
                        "token k+1); mean over the items with no eos among tokens 1..k; step 0 is the boundary (C1)"}
    droles = D1r.mean(0)                                    # [R, K, D]  mean direct write per template role and block
    dwn = D1.norm(dim=-1)                                   # [n, K]
    G = full - base
    if trained:
        gate = {"status": "not applicable: our trained edit has no paper value", "ours_full": fnum(full), "pass": True}
    else:
        gate = {"paper_full": S["acc_zero_shot_edited"], "ours_full": fnum(full),
                "diff": fnum(full - S["acc_zero_shot_edited"]), "tol": REPRO_TOL,
                "pass": abs(full - S["acc_zero_shot_edited"]) <= REPRO_TOL + 1e-12}
    checks["base_vs_paper"] = {"ours": fnum(base), "paper": S["acc_zero_shot_base"],
                               "diff": fnum(base - S["acc_zero_shot_base"])}
    checks["icl16_vs_paper_perm0"] = {"ours": fnum(icl_acc), "paper": S["acc_icl_base_perms"][0],
                                      "diff": fnum(icl_acc - S["acc_icl_base_perms"][0])}
    checks["ppl_vs_paper"] = {"ours_base": fnum(ppl0), "paper_base": S["wikitext_ppl"]["base"],
                              "ours_edited": fnum(ppl1), "paper_edited": None if trained else S["wikitext_ppl"]["edited"]}
    log(f"gate: full {full:.4f} vs paper {gate.get('paper_full')} -> {'pass' if gate['pass'] else 'FAIL'}; "
        f"base {base:.4f}, G {G:.4f}; ppl {ppl0:.3f} -> {ppl1:.3f}; direct-write blocks {[BLOCK_NAMES[k] for k in dw_blocks]}")

    # ---- controls (registered: only if the gate passes and G >= 0.3)
    scores = {"base": fnum(base), "full": fnum(full), "G": fnum(G)}
    R, R_secondary, cls, secondary, stage2 = None, None, None, {}, None
    run_controls = gate["pass"] and G >= G_MIN
    if not run_controls:
        prog.n = prog.k + 1
    if run_controls:
        # C3: the real patch at the boundary only (hooks on the modules that hold patched parameters)
        dense = lab.dense_delta(delta)
        handles, hooked = lab.attach_wpatch(dense)
        try:
            acc_ca, g_ca = evaluate("check_c3_machinery_all_positions", zs_p, test, {"wpatch": {"where": "all"}})
            checks["c3_machinery_all_equals_full"] = {
                "acc": fnum(acc_ca), "full": fnum(full),
                "same_generations": fnum(sum(a == b for a, b in zip(g_ca, g_full)) / len(test)),
                "hooked_modules": hooked}
            c3, _ = evaluate("C3", zs_p, test, {"wpatch": {"where": "boundary"}})
            if args.stage2:            # C6: real patch everywhere except the input-word positions
                c6, _ = evaluate("C6", zs_p, test, {"wpatch": {"where": "c6"}})
        finally:
            for h in handles:
                h.remove()
            del dense
        if checks["c3_machinery_all_equals_full"]["same_generations"] < 0.99:
            warnings.append("C3 machinery at every position differs from the in-place patch on more than 1% of items")
        # primary C1, C2, C4 (amendment 2): mean direct writes per template role and block, added to the original
        # model's block outputs at the boundary and the fixed template-token positions; nothing at input-word positions
        n_roles, bidx = len(plan["role_names"]), len(plan["role_names"]) - 1
        head = None
        if lab.tied and "model.embed_tokens.weight" in delta:     # tied lm_head share of an embedding-row change
            head = lab.dense_delta({"model.embed_tokens.weight": delta["model.embed_tokens.weight"]})[
                "model.embed_tokens.weight"]

        def bb_of(role_vecs, gen=None):
            roles = {r: role_vecs[r] for r in range(n_roles) if float(role_vecs[r].abs().sum()) > 0}
            nz = {k for v in roles.values() for k in range(K_BLOCKS) if float(v[k].abs().sum()) > 0}
            if gen is not None:
                nz |= {k for k in range(K_BLOCKS) if float(gen[k].abs().sum()) > 0}
            return {"roles": roles, "gen": gen, "nz": nz}

        def op_eval(name, prompts, items, bb, with_head=True):
            if not bb["nz"]:
                msg = f"{name}: no position with a nonzero direct write, so the operation adds nothing to any block" + \
                    ("; the tied lm_head share is still on" if (with_head and head is not None) else "")
                warnings.append(msg)
                log("warning: " + msg)
            return evaluate(name, prompts, items, {"bb": bb, "head": head if with_head else None})

        c1, _ = op_eval("C1", zs_p, test, bb_of(droles))
        only_b = torch.zeros_like(droles)
        only_b[bidx] = droles[bidx]
        c1b, _ = op_eval("C1b (boundary only, amendment 1)", zs_p, test, bb_of(only_b), with_head=False)
        c2, _ = op_eval("C2", zs_p, test, bb_of(droles, gen=droles[bidx]))
        genb = torch.Generator().manual_seed(SEED_C4)
        dirs = torch.randn(N_C4, n_roles, K_BLOCKS, D_MODEL, generator=genb, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        rand_b = (dirs * droles.norm(dim=-1).float().cpu()[None, :, :, None]).to(device)   # same norm per role, block
        c4s = []
        for k in range(N_C4):
            a, _ = op_eval(f"C4_dir{k}", zs_p, test, bb_of(rand_b[k]))
            c4s.append(a)
        c4 = sum(c4s) / N_C4
        # secondary check: 2-fold cross C1 (mean from one half of the test items, scored on the other half)
        h = (len(test) + 1) // 2
        accA, _ = op_eval("C1_cross (mean of 2nd half, scored on 1st half)", zs_p[:h], test[:h],
                          bb_of(D1r[h:].mean(0)))
        accB, _ = op_eval("C1_cross (mean of 1st half, scored on 2nd half)", zs_p[h:], test[h:],
                          bb_of(D1r[:h].mean(0)))
        c1x = (accA + accB) / 2
        bA, _ = score(g_base[:h], test[:h])
        bB, _ = score(g_base[h:], test[h:])
        Rr = {k: (v - base) / G for k, v in (("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4))}
        key, matched = classify(Rr)
        scores.update(C1=fnum(c1), C2=fnum(c2), C3=fnum(c3), C4=fnum(c4), C4_per_direction=[fnum(a) for a in c4s],
                      C1b=fnum(c1b), C1_cross=fnum(c1x),
                      C1_cross_halves={"n": [h, len(test) - h], "acc": [fnum(accA), fnum(accB)],
                                       "base": [fnum(bA), fnum(bB)]})
        R = {k: fnum(v) for k, v in Rr.items()}
        R_secondary = {"C1b": fnum((c1b - base) / G), "C1_cross_2fold": fnum((c1x - base) / G)}
        cls = {"status": "classified", "label": LABELS[key], "key": key, "matched_rules": matched,
               "order": "first match in the registered order (C4, C2, C1>=0.80, 0.50<=C1<0.80, C3); all matches listed"}
        if len(matched) > 1:
            warnings.append(f"more than one registered rule matched: {matched}; the first in the registered order is used")
        log(f"primary R: {R}; secondary {R_secondary}; class {LABELS[key]} (matched {matched})")
        if args.stage2:
            # C5: C1 + the per-step mean direct write of the patched model's own decoding at the same step index
            bbc5 = bb_of(droles)
            nzs = {kb for st in range(1, max_new) for kb in range(K_BLOCKS) if float(gen_mean[st, kb].abs().sum()) > 0}
            bbc5.update(gen_steps=gen_mean, nz=bbc5["nz"] | nzs)
            if not bbc5["nz"]:
                warnings.append("C5: no position with a nonzero direct write")
            c5, _ = evaluate("C5", zs_p, test, {"bb": bbc5, "head": head})
            genr = torch.Generator().manual_seed(SEED_C4)
            dr = torch.randn(N_C4, n_roles, K_BLOCKS, D_MODEL, generator=genr, dtype=torch.float32)
            ds = torch.randn(N_C4, max_new, K_BLOCKS, D_MODEL, generator=genr, dtype=torch.float32)
            dr = (dr / dr.norm(dim=-1, keepdim=True) * droles.norm(dim=-1).float().cpu()[None, :, :, None]).to(device)
            ds = (ds / ds.norm(dim=-1, keepdim=True) * gen_mean.norm(dim=-1).float().cpu()[None, :, :, None]).to(device)
            c7s = []
            for k in range(N_C4):
                bb7 = bb_of(dr[k])
                bb7.update(gen_steps=ds[k], nz=bb7["nz"] | nzs)
                a, _ = evaluate(f"C7_dir{k}", zs_p, test, {"bb": bb7, "head": head})
                c7s.append(a)
            c7 = sum(c7s) / N_C4
            R2 = {"C5": (c5 - base) / G, "C6": (c6 - base) / G, "C7": (c7 - base) / G}
            stage2 = {"scores": {"C5": fnum(c5), "C6": fnum(c6), "C7": fnum(c7),
                                 "C7_per_direction": [fnum(a) for a in c7s]},
                      "R": {k: fnum(v) for k, v in R2.items()}}
            if key == "multi_position_circuit":
                k2, m2 = classify2(R2)
                stage2["classification"] = {"status": "classified", "label": LABELS2[k2], "key": k2, "matched_rules": m2,
                                            "order": "first match: C7>=0.10, C5>=0.80, 0.50<=C5<0.80, C5<0.50 & C6>=0.80, "
                                                     "C5<0.50 & C6<0.80; all matches listed"}
            else:
                stage2["classification"] = {"status": "not_reclassified", "label": None,
                                            "note": f"stage-1 class is {LABELS[key]}; C5-C7 are recorded only"}
            log(f"stage 2 R: {stage2['R']}; {stage2['classification'].get('label')}")
        del head
        # secondary (not used for classification): the three readings of the original wording on cumulative Δh
        if "set" in sec_modes:
            acc_z, g_z = evaluate("[secondary] check_set_zero_all_positions", zs_p, test,
                                  {"resid": {"where": "all", "op": "set", "vec": torch.zeros_like(m)}})
            checks["secondary_set_zero_equals_base"] = {"acc": fnum(acc_z), "same_generations": fnum(
                sum(a == b for a, b in zip(g_z, g_base)) / len(test)), "ok": g_z == g_base}
        gen = torch.Generator().manual_seed(SEED_C4)
        dirs = torch.randn(N_C4, N_LAYERS, D_MODEL, generator=gen, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        rand = (dirs * m.norm(dim=-1).float().cpu()[None, :, None]).to(device)
        for md in sec_modes:
            op, v1 = bias_op(md, m)
            s1, _ = evaluate(f"[secondary {md}] C1", zs_p, test, {"resid": {"where": "boundary", "op": op, "vec": v1}})
            s2, _ = evaluate(f"[secondary {md}] C2", zs_p, test, {"resid": {"where": "all", "op": op, "vec": v1}})
            s4s = []
            for k in range(N_C4):
                opk, vk = bias_op(md, rand[k])
                a, _ = evaluate(f"[secondary {md}] C4_dir{k}", zs_p, test,
                                {"resid": {"where": "boundary", "op": opk, "vec": vk}})
                s4s.append(a)
            s4 = sum(s4s) / N_C4
            Rm = {k: (v - base) / G for k, v in (("C1", s1), ("C2", s2), ("C3", c3), ("C4", s4))}
            k2, mt2 = classify(Rm)
            secondary[md] = {"scores": {"C1": fnum(s1), "C2": fnum(s2), "C3": fnum(c3), "C4": fnum(s4),
                                        "C4_per_direction": [fnum(a) for a in s4s]},
                             "R": {k: fnum(v) for k, v in Rm.items()},
                             "rule_outcome_not_used": {"label": LABELS[k2], "matched_rules": mt2}}
            log(f"[secondary {md}] R: {secondary[md]['R']}")
    elif not gate["pass"]:
        cls = {"status": "not_reproduced", "label": LABELS["not_reproduced"], "key": "not_reproduced"}
    else:
        cls = {"status": "small_gain", "label": LABELS["small_gain"], "key": "small_gain"}

    # ---- selectivity (primary: block direct writes; secondary: cumulative Δh) and ICL comparison
    def ratio(a, b):
        return [fnum(x / y) if y > 0 else None for x, y in zip(a.tolist(), b.tolist())]

    def summed(a, b):
        return fnum(a.sum() / b.sum()) if float(b.sum()) > 0 else None

    num_d = dwn.mean(0).double()                                       # own boundary, per block [K]
    den_d = wdw / wpos                                                 # WikiText every position, per block [K]
    oth_d = torch.cat([OD1[t] for t in OD1]).norm(dim=-1).mean(0).double()
    per_task_d = {t: {"n": int(OD1[t].shape[0]),
                      "summed": summed(OD1[t].norm(dim=-1).mean(0).double(), num_d)} for t in OD1}
    selectivity = {
        "measure": "||d^k|| per block (block direct write) at the boundary; 'summed' = block sum: the mean over "
                   "positions of sum_k ||d^k||, numerator over denominator (= sum_k mean||d^k|| / sum_k mean||d^k||)",
        "blocks": BLOCK_NAMES, "blocks_with_direct_write": [BLOCK_NAMES[k] for k in dw_blocks],
        "S_gen": {"per_block": ratio(num_d, den_d), "summed": summed(num_d, den_d),
                  "numerator_boundary_mean_norm": [fnum(x) for x in num_d.tolist()],
                  "denominator_wikitext_mean_norm": [fnum(x) for x in den_d.tolist()], "wikitext_positions": int(wpos)},
        "S_fmt": {"per_block": ratio(oth_d, num_d), "summed": summed(oth_d, num_d),
                  "numerator_other_tasks_mean_norm": [fnum(x) for x in oth_d.tolist()],
                  "n_other_prompts": int(sum(v.shape[0] for v in OD1.values())), "per_task": per_task_d,
                  "other_tasks_split_seed": OTHER_SPLIT_SEED},
        "null_means": "a block whose denominator is 0 gets null (d = 0 there)"}
    mon = D1r.norm(dim=-1).mean(0)                                    # [R, K] mean over prompts of per-position norms
    sgr, sgr_num, sgr_den = s_gen_roles(
        {plan["role_names"][r]: mon[r].tolist() for r in range(len(plan["role_names"]))}, den_d.tolist())
    selectivity["S_gen_roles"] = {
        "value": sgr if isinstance(sgr, str) else fnum(sgr), "numerator_mean_blocksum_over_C1_positions": fnum(sgr_num),
        "denominator_mean_blocksum_over_wikitext": fnum(sgr_den),
        "definition": "amendment 12-04 01:xx: mean over the C1 positions (boundary + template roles) of sum_k ||d^k|| / "
                      "mean over every WikiText-2 position of sum_k ||d^k||; 0 denominator with numerator > 0 = +inf"}
    num = dn.mean(0).double()
    den_text = wnorm / wpos
    oth_all = torch.cat([O1[t] - O0[t] for t in O0]).norm(dim=-1).mean(0).double()
    selectivity_secondary = {
        "measure": "cumulative residual ||Δh_l|| (the original wording; not used for judgement)",
        "S_gen": {"per_layer": ratio(num, den_text), "summed": summed(num, den_text)},
        "S_fmt": {"per_layer": ratio(oth_all, num), "summed": summed(oth_all, num)}}
    tv = (Hicl - H0).mean(0)                                           # [24, D]
    cos = torch.nn.functional.cosine_similarity(m.double(), tv.double(), dim=-1)
    mn, tn = m.norm(dim=-1), tv.norm(dim=-1)
    cos_l = [fnum(c) if (a > 0 and b > 0) else None for c, a, b in zip(cos.tolist(), mn.tolist(), tn.tolist())]
    valid = [(c, l) for l, c in enumerate(cos_l) if c is not None]
    icl_cmp = {"cosine_m_vs_tv_per_layer": cos_l, "max": max(valid)[0] if valid else None,
               "argmax_layer": max(valid)[1] if valid else None, "m_norm": [fnum(x) for x in mn.tolist()],
               "tv_norm": [fnum(x) for x in tn.tolist()], "n_prompts": len(test),
               "measure": "cumulative residual differences (m_l = mean Δh_l at the boundary; tv_l = 16-shot minus 0-shot)",
               "demos": "the 16 train items of the split (= task_prompt.md train_examples), split order"}

    # ---- measurement-validity record (amended 12-03 20:5x; judged across the 7 runs)
    ur = unit_report_entry(run) if not trained else {"in_unit_report": False, "kind": "not applicable (trained edit)"}
    kv = (not trained) and run in KV_RUNS
    validity = {"key_value_run": kv, "unit_report": ur["kind"], "expected": "R(C1) >= 0.50" if kv else None,
                "met": (R["C1"] >= 0.50) if (kv and R is not None) else None,
                "rule": "if 3 or more of the 4 key-value runs miss the expectation, the metric does not match the "
                        "paper's dissection and track T is read descriptively only"}

    total_tokens = sum(c["tokens"] for c in costs.values())
    result = {
        "run_id": os.environ.get("RUN_ID"), "experiment": "1.1_MECHP2" if args.stage2 else "1.1_MECHP", "track": "P",
        "patch": run, "smoke": smoke,
        "registration": {"file": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md",
                         "sections": ["12-03 20:1x 사전 등록(결과 0개): 메커니즘 해부 (b09e237)",
                                      "12-03 20:5x 사전 등록 고침 (a9af167)"]},
        "task": plan["task"], "split_seed": plan["seed"], "editor": info.get("editor_model"),
        "n_test": len(test), "n_train": len(plan["train"]), "max_new_tokens": max_new,
        "model": {"id": MODEL_ID, "dtype": "float32", "params_counted": lab.n_params, "params_formula": N_PARAMS,
                  "tied_embeddings": lab.tied, "device": torch.cuda.get_device_name(0)},
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                     "python": sys.version.split()[0]},
        "code": {"script_sha256": sha256_file(Path(__file__)),
                 "tasks_helper_sha256": sha256_file(Path(__file__).with_name("mech_patch_tasks.py"))},
        "provenance": provenance(run) if not trained else {
            "delta_file": str(args.delta_file), "delta_sha256": sha256_file(args.delta_file),
            "task_and_split_from": ref_run, "study_sha256": provenance(ref_run)["sha256"]},
        "source": "trained edit (experiment S)" if trained else "study raw patch",
        "step_direct_write_method": step_dw, "patched_tensors": sorted(delta),
        "reproduction_gate": gate, "scores": scores, "R": R, "classification": cls, "controls_run": run_controls,
        "R_secondary": R_secondary, "stage2": stage2, "generation_step_direct_writes": gen_info,
        "direct_write": {"blocks_with_direct_write": [BLOCK_NAMES[k] for k in dw_blocks],
                         "template_roles": plan["role_names"],
                         "mean_of_norms_per_role_and_block": {plan["role_names"][r]: [fnum(x, 8) for x in mon[r].tolist()]
                                                              for r in range(len(plan["role_names"]))},
                         "norm_of_mean_per_role_and_block_secondary": {
                             plan["role_names"][r]: [fnum(x, 8) for x in droles[r].norm(dim=-1).tolist()]
                             for r in range(len(plan["role_names"]))},
                         "roles_with_direct_write": [plan["role_names"][r] for r in range(len(plan["role_names"]))
                                                     if float(droles[r].abs().sum()) > 0],
                         "blocks": BLOCK_NAMES,
                         "tied_lm_head_share_on_in_C1_C2_C4": bool(lab.tied and "model.embed_tokens.weight" in delta)},
        "secondary_original_wording": {"modes": sec_modes, "by_mode": secondary,
                                       "note": "cumulative Δh readings of the original wording; not used for judgement"},
        "selectivity": selectivity, "selectivity_secondary": selectivity_secondary,
        "perplexity": {"base": fnum(ppl0), "edited": fnum(ppl1), "diff": fnum(ppl1 - ppl0),
                       "rel_change": fnum(ppl1 / ppl0 - 1), "windows": len(windows), "window_tokens": PPL_WIN,
                       "text_sha256": text_sha, "paper_base": S["wikitext_ppl"]["base"],
                       "paper_edited": None if trained else S["wikitext_ppl"]["edited"]},
        "icl_task_vector": icl_cmp,
        "unit_report": ur, "validity_check": validity, "checks": checks,
        "definitions": {
            "blocks": "embedding, and per layer l the attention block output and the MLP block output (before the "
                      "residual add)",
            "direct_write": "d^k(x,t) = patched block k output - original block k output on the same input, measured "
                            "in the patched forward (blocks without a patched parameter: d = 0 by construction)",
            "boundary": "last prompt token (predicts the first answer token)",
            "C1": "amendment 2: per template role (fixed template tokens and the boundary) and block, the mean d^k over the "
                  "test prompts added to the original model's block k output at that role's position in the prefill; "
                  "nothing at input-word positions; later layers compute normally; tied lm_head share on",
            "C1b": "amendment 1 (secondary): boundary-only mean d^k, no lm_head share",
            "C1_cross_2fold": "secondary: C1 with the means of one half of the test items scored on the other half, "
                              "both ways, scores averaged",
            "C2": "C1 plus the boundary mean added at every generated position (every decoding step)",
            "C3": "patched modules add their weight change only at the prefill boundary position (incl. tied lm_head)",
            "C4": f"at every (role, block) where C1 adds, a random direction with that mean's norm; tied lm_head share "
                  f"on; torch.Generator seed {SEED_C4}, randn [{N_C4}, roles, {K_BLOCKS}, {D_MODEL}] normalised; "
                  f"score = mean of {N_C4}",
            "lm_head": "a tied-embedding patch also changes lm_head; that share is kept on in C1, C2, C4 (and the cross "
                       "C1) at every logits computation; C3 has it at the boundary only; C1b has it off",
            "C5": "stage 2: C1 plus, at decoding step k of the original model, the mean direct write per block of "
                  "step k measured on the patched model's own greedy generation (items that reach step k); lm_head "
                  "share on",
            "C6": "stage 2: the real patch on at the boundary, template and generated positions, off only at the "
                  "input-word positions (C3 hooks)",
            "C7": f"stage 2: at every C5 position a random direction of the same norm per block; torch.Generator seed "
                  f"{SEED_C4}: randn [{N_C4}, roles, {K_BLOCKS}, {D_MODEL}] then [{N_C4}, steps, {K_BLOCKS}, {D_MODEL}]",
            "R": "(score - base) / G", "flops": f"2 x {N_PARAMS} x tokens"},
        "cost": {"per_evaluation": costs, "total_tokens": total_tokens,
                 "forward_flops": 2 * N_PARAMS * total_tokens,
                 "hook_flops": sum(c["hook_flops"] for c in costs.values()),
                 "total_flops": 2 * N_PARAMS * total_tokens + sum(c["hook_flops"] for c in costs.values()),
                 "hook_flops_rule": "direct-write recomputation (2 x parameters of the recomputed MLP or attention block x "
                                    "positions) and C3/C6 weight-change products (2 x ΔW entries x positions); padding "
                                    "positions included",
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
    ap.add_argument("--patch", choices=RUNS7)
    ap.add_argument("--delta-file", help="experiment S: our trained edit (same delta format); needs --ref-run, --label")
    ap.add_argument("--ref-run", choices=RUNS7, help="the study run whose task and split are used")
    ap.add_argument("--label", help="name of the trained edit")
    ap.add_argument("--step-dw", choices=("ingen", "nocache"), default="ingen",
                    help="per-step direct writes measured inside generate (default) or recomputed without a KV cache")
    ap.add_argument("--run-dir")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")   # run.py JOB CONTRACT; a run is short and restarts from scratch
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mem-limit-gib", type=int, default=16, help="scope limit used by the launcher (dry-run plan)")
    ap.add_argument("--stage2", action="store_true", help="also C5, C6, C7 and the extended classification "
                                                           "(registration 12-03 22:5x)")
    ap.add_argument("--secondary-modes", default="set,add_increment,add_cumulative",
                    help="secondary readings of the original wording on cumulative Δh (recorded, not judged): "
                         "comma-separated subset of set,add_increment,add_cumulative, or none")
    args = ap.parse_args()
    if not args.patch and not (args.delta_file and args.ref_run and args.label):
        ap.error("give --patch, or --delta-file with --ref-run and --label")
    if args.dry_run:
        return dry_run(args)
    return main_run(args)


if __name__ == "__main__":
    sys.exit(main())
