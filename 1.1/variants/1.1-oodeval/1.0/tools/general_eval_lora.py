#!/usr/bin/env python3
"""1.1 GENEVAL: general ability of the edited model on two standard measures (ledger kind check; no new edit, not an arm).
Plan: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, last section (theo's question on the thin design), item 2,
and the 12-03 12:18 pre-registration in the same file.

Why. The only "general" control so far is 32 items of addition and string copying. Editing papers report general ability on
standard benchmarks next to the edit scores (MMLU-style knowledge and language-model fluency). This tool measures both, once
on the unedited model and once per saved edit, on the same items, so every number is a paired before/after difference.

What is measured (all settings are recorded in base.json and result.json):
  MMLU   cais/mmlu, config "all". 500 test questions spread evenly over the 57 subjects: every subject gets 8, and 44
         subjects drawn with a fixed seed get a 9th (np.random.default_rng([seed, 57]).choice); inside a subject the questions
         are the first ones of a fixed permutation (np.random.default_rng([seed, subject index])). Seed 0. A smaller sample
         with the same seed is a subset of the larger one (smoke: 57 = the first question of every subject).
         5-shot, the original MMLU protocol (Hendrycks et al. 2021; lm-eval-harness prompt): BOS + "The following are multiple
         choice questions (with answers) about <subject with spaces>.\\n\\n" + the subject's 5 dev questions with their
         answers + the test question, each "<question>\\nA. ..\\nB. ..\\nC. ..\\nD. ..\\nAnswer:" (" <letter>\\n\\n" after the
         shots). Raw text, no chat template. Score = the next-token log-probabilities of " A", " B", " C", " D" (one token
         each, checked); the prediction is the largest of the four. Recorded per question: the four log-probabilities.
  PPL    WikiText-103 test (Salesforce/wikitext, config wikitext-103-raw-v1, split test; the rows joined with "" = the
         original wiki.test.raw text). The first 49 x 1024 = 50,176 tokens, cut into 49 windows of 1024 tokens; each window
         is scored as BOS + the window (every window token predicted from BOS and the window tokens before it, no overlap).
         Perplexity = exp(total NLL / total scored tokens). Recorded per window: the summed NLL.
  No batching: one sequence per forward (bfloat16 results change with the batch), log-softmax in float32, KV cache off.
  The MEMIT/AlphaEdit second-moment statistics were computed on WikiText-103 TRAIN (baseline_memit.MOM2), so the test split
  used here shares no text with any edit.

Model and edits. The bfloat16 evaluation target every arm is graded on (wsp_core.EvalTarget = IWIBench NativeTarget, Gemma 3
4B IT at the IWIBench revision); the float32 build model is not loaded. Each session's saved edit (edits.npz next to its
result.json) is installed exactly as grading installed it: keys s{i}_u_L{l}, s{i}_v_L{l}, s{i}_scale
(write_tool.Session.edits_tensors), the stack built in i order and passed to EvalTarget.set_stack (rank1_stack copied from
cf_prob_rescore.py, branch daehanwon/1.1-cfp, which re-installed these same files and reproduced the graded test outputs).
This covers the 34-layer edits (v9n), the layer-restricted edits (v9nL412: only L4..L12 present in the npz, write_tool
Session.layer_set) and the MEMIT/AlphaEdit ports (L4..L8). No-tool sessions are skipped with the reason.
LoRA sessions (variant 1.1-genevallora; arms lora_cd_ref, lora_ours_ref, lora_r1down_ref of baseline_lora.py) are installed
exactly as grading installed them: keys [s{i}_]A_{module}_L{l} [r, in], [s{i}_]B_{module}_L{l} [out, r], [s{i}_]lora_scale
(baseline_lora.LoraSession.edits_tensors; prefix "" for i = 0); as LoraSession._ev_weights did, only the TOP stack entry (the
largest i) is put on the evaluation target, by one forward hook per (module, layer) in the npz that returns
out + scale * (x @ A^T) @ B^T with the delta and the sum in float32, cast to out's dtype (baseline_lora._hook copied). The
npz holds A and B in float16 (the graded adapter was the float32 checkpoint), so the installed adapter can differ from the
graded one by float16 rounding of A and B. No weight is written: sanity 1 for LoRA = every hook registered and called
during the measurement, and the probe changed by the install; sanity 2 (restore) = the hooks removed (forward-hook count of
every hooked module back to its count before the install), every down_proj weight equal to the stored original, a
fingerprint (float64 sum and sum of squares) of every hooked module's weight equal to the one taken before the install,
and the probe equal to its value just before the install (the same tolerance as the rank-1 path).

Sanity (in each session file; a failed restore stops the job with exit 2, since every later session would be measured on a
changed model):
  1 install: the down_proj layers that changed are exactly the npz layers; relative Frobenius change per layer recorded.
  2 restore: after each session set_stack([]): every down_proj weight equal to the stored original, and the probe (MMLU
    question 0's four log-probabilities and WikiText window 0's NLL) equal to the values just before the install.
  3 base sense: the unedited MMLU accuracy (warning under 0.40; the Gemma 3 report gives about 0.6 5-shot for the
    pre-trained 4B model) and the mass of the four letters (warning under 0.5); the unedited perplexity (warning over 100).
  4 tokenisation: one BOS, each letter one token, and prompt + " <letter>" tokenises to the prompt ids + the letter id.

Outputs in the run folder ($RUN_DIR under run.py, or --run-dir):
  base.json                              unedited values (per question, per window), data provenance, fingerprint
  sessions/<run>__<session>/general_eval.json   one per session (error.json instead on an exception; retried on --resume)
  skipped.jsonl                          sessions not selected, with the reason
  summary_partial.json                   the aggregate so far (rewritten after every session)
  result.json                            written once at the end: per-session rows (MMLU accuracy, perplexity, differences to
                                         the unedited model), the per-method table, the per-case table, the pre-registered
                                         criterion, warnings, memory; table.txt = the per-method table as text

Pre-registered reading (12-03 12:18): a method "keeps general ability" when its mean MMLU change is >= -1.0 point and its mean
perplexity change is <= +2%; the largest per-session drop is reported next to it.

Run (paths relative to the project folder; --runs takes run folder names under 1.0/runs or paths):
  run.py --run-id 1.1_GENEVAL_nl --job 1.0/tools/general_eval.py --experiment 1.1_GENEVAL --kind check -- \\
         --runs 1.1_V9NL412_cf1,1.1_V9NL412_cf2,1.1_V9NDE_cf1,1.1_V9NDE_cf2
  options: --pairs task:episode:seed,... (keep only these cases), --arms a,b (keep only these arms), --per-run-limit N,
           --limit N, --mmlu-n, --mmlu-shots, --mmlu-seed, --ppl-windows, --ppl-window-len.
  --smoke (or RUN_SMOKE=1): MMLU 57 questions (one per subject), 4 WikiText windows, at most 1 session per run unless
  --per-run-limit is given. --resume (or RUN_RESUME=1): sessions with general_eval.json are kept; base.json is reused when its
  fingerprint and device match.
Data: read from the local HF cache ($HF_HOME/hub, nothing downloaded when present); a dataset missing there is fetched once
with huggingface_hub.snapshot_download into $HF_HOME (only the needed files), and its snapshot and file sha256 are recorded.
Memory: the process is capped at 30 GiB (torch.cuda.set_per_process_memory_fraction; WSP_GPU_FRAC wins when set).
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402

TOOL = "general_eval"
SCORER = "geneval-1"                 # change when the measurement changes: a base.json with another scorer is redone
MEMORY_CAP_GIB = 30.0
PROBE_TOL = 1e-4
LETTERS = ("A", "B", "C", "D")
MMLU_REPO, MMLU_CONFIG = "cais/mmlu", "all"
MMLU_PATTERNS = {"test": f"{MMLU_CONFIG}/test-*.parquet", "dev": f"{MMLU_CONFIG}/dev-*.parquet"}
WIKI_REPO, WIKI_CONFIG, WIKI_SPLIT = "Salesforce/wikitext", "wikitext-103-raw-v1", "test"
WIKI_PATTERNS = {"test": f"{WIKI_CONFIG}/{WIKI_SPLIT}-*.parquet"}
DEFAULTS = {"mmlu_n": 500, "mmlu_shots": 5, "mmlu_seed": 0, "ppl_windows": 49, "ppl_window_len": 1024}
SMOKE = {"mmlu_n": 57, "ppl_windows": 4}
CRITERION = {"mmlu_points_min": -1.0, "ppl_pct_max": 2.0,
             "text": "keeps general ability: mean MMLU change >= -1.0 point AND mean perplexity change <= +2% "
                     "(pre-registered 12-03 12:18)"}
BASE_ACC_WARN, LETTER_MASS_WARN, BASE_PPL_WARN = 0.40, 0.5, 100.0

RANK1_U = re.compile(r"^s(\d+)_u_L(\d+)$")
RANK1_V = re.compile(r"^s(\d+)_v_L(\d+)$")
RANK1_SCALE = re.compile(r"^s(\d+)_scale$")
LORA_KEY = re.compile(r"^(?:s(\d+)_)?([AB])_([a-z_]+)_L(\d+)$")
NOTOOL_KEY = re.compile(r"^w\d+_")


def log(msg):
    print(f"[geneval {C.now_kst()}] {msg}", flush=True)


def write_json_atomic(path, obj):
    """tmp (named by pid) + os.replace"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=C._json_default) + "\n")
    os.replace(tmp, path)


def project_path(p):
    p = Path(p)
    return p if p.is_absolute() else C.ROOT / p


def rel(p):
    p = Path(p)
    return str(p.relative_to(C.ROOT)) if C.ROOT in p.parents else str(p)


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


# ---------------------------------------------------------------- edits (cf_prob_rescore.py, branch daehanwon/1.1-cfp)

def edit_kind(keys):
    if any(NOTOOL_KEY.match(k) for k in keys):
        return "notool"
    if any(LORA_KEY.match(k) for k in keys):
        return "lora"
    if any(RANK1_U.match(k) for k in keys) and any(RANK1_SCALE.match(k) for k in keys):
        return "rank1"
    return "unknown"


def rank1_stack(z):
    """cf_prob_rescore.rank1_stack, copied: [(edits, scale)] in stack order i = 0, 1, ...; edits = [dict(layer, u, v)]
    (float32, as Session.stack held them); s{i}_scale already holds the applied scale (not multiplied again)"""
    keys = list(z.files)
    ids = sorted({int(m.group(1)) for k in keys for m in [RANK1_SCALE.match(k)] if m})
    if ids != list(range(len(ids))):
        raise ValueError(f"rank-1 stack indices {ids} are not 0..n-1")
    stack, layers, used = [], [], set()
    for i in ids:
        ls = sorted({int(m.group(2)) for k in keys for m in [RANK1_U.match(k)] if m and int(m.group(1)) == i})
        lv = sorted({int(m.group(2)) for k in keys for m in [RANK1_V.match(k)] if m and int(m.group(1)) == i})
        if not ls or ls != lv:
            raise ValueError(f"stack {i}: u layers {ls} != v layers {lv}")
        edits = []
        for l in ls:
            edits.append({"layer": l, "u": torch.from_numpy(np.asarray(z[f"s{i}_u_L{l}"], np.float32).copy()),
                          "v": torch.from_numpy(np.asarray(z[f"s{i}_v_L{l}"], np.float32).copy())})
            used |= {f"s{i}_u_L{l}", f"s{i}_v_L{l}"}
        stack.append((edits, float(np.asarray(z[f"s{i}_scale"]).reshape(()))))
        used.add(f"s{i}_scale")
        layers.append(ls)
    return stack, {"n_stack": len(stack), "scales": [s for _, s in stack], "layers": layers,
                   "unused_keys": sorted(set(keys) - used)}


LORA_SCALE_KEY = re.compile(r"^(?:s(\d+)_)?lora_scale$")
LORA_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")             # baseline_lora._ATTN; the other modules are in layer.mlp


def lora_adapter(z):
    """(weights {(module, layer): (A, B)} float32 cpu, scale, info) of the TOP stack entry of a LoRA edits.npz (the entry
    LoraSession._ev_weights put on the evaluation target: stack[-1]); keys of baseline_lora.LoraSession.edits_tensors"""
    keys = list(z.files)
    ids = set()
    for k in keys:
        m = LORA_KEY.match(k) or LORA_SCALE_KEY.match(k)
        if m:
            ids.add(int(m.group(1)) if m.group(1) is not None else 0)
    if not ids:
        raise ValueError("no LoRA keys")
    top = max(ids)
    pre = "" if top == 0 else f"s{top}_"
    if f"{pre}lora_scale" not in z.files:
        raise ValueError(f"{pre}lora_scale missing")
    scale = float(np.asarray(z[f"{pre}lora_scale"]).reshape(()))
    A, B = {}, {}
    for k in keys:
        m = LORA_KEY.match(k)
        if m and (int(m.group(1)) if m.group(1) is not None else 0) == top:
            (A if m.group(2) == "A" else B)[(m.group(3), int(m.group(4)))] = k
    if not A or sorted(A) != sorted(B):
        raise ValueError(f"stack {top}: A modules != B modules ({len(A)} vs {len(B)})")
    weights, ranks, used = {}, set(), set()
    for nl in sorted(A, key=lambda x: (x[1], x[0])):
        a = torch.from_numpy(np.asarray(z[A[nl]], np.float32).copy())
        b = torch.from_numpy(np.asarray(z[B[nl]], np.float32).copy())
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f"{nl}: A {tuple(a.shape)} and B {tuple(b.shape)} do not form a rank-r product")
        ranks.add(int(a.shape[0]))
        weights[nl] = (a, b)
        used |= {A[nl], B[nl]}
    used.add(f"{pre}lora_scale")
    if f"{pre}chosen_step" in z.files:
        used.add(f"{pre}chosen_step")
    step = int(np.asarray(z[f"{pre}chosen_step"]).reshape(())) if f"{pre}chosen_step" in z.files else None
    layers = sorted({l for _, l in weights})
    info = {"kind": "lora", "n_stack": len(ids), "installed_stack_index": top, "lora_scale": scale, "chosen_step": step,
            "ranks": sorted(ranks), "modules": sorted({n for n, _ in weights}), "n_modules": len(weights), "layers": [layers],
            "n_params": int(sum(a.numel() + b.numel() for a, b in weights.values())),
            "stored_dtype": "float16 in the npz (installed as float32 copies)",
            "unused_keys": sorted(k for k in set(keys) - used if not (LORA_KEY.match(k) or LORA_SCALE_KEY.match(k)
                                                                     or k.endswith("chosen_step")))}
    return weights, scale, info


class LoraHooks:
    """baseline_lora.hook_ev / _hook / remove_hooks for one adapter on the evaluation target"""

    def __init__(self, ev):
        self.ev, self.handles, self.fires, self.mods = ev, [], 0, {}
        self.hooks_before, self.fp_before = {}, {}

    def module(self, name, l):
        layer = self.ev.layers[l]
        parent = layer.self_attn if name in LORA_ATTN else layer.mlp
        mod = getattr(parent, name, None)
        if not isinstance(mod, torch.nn.Linear):
            raise RuntimeError(f"layer {l}: {name} is {type(mod).__name__}, not nn.Linear")
        return mod

    def _hook(self, A, B, scale):
        def fn(mod, inp, out):
            self.fires += 1
            d = (inp[0].to(A.dtype) @ A.T) @ B.T
            return (out.to(d.dtype) + scale * d).to(out.dtype)
        return fn

    @torch.no_grad()
    def fingerprint(self):
        """{module_layer: [float64 sum, float64 sum of squares]} of every module this adapter hooks"""
        return {f"{n}_L{l}": [float(m.weight.double().sum()), float(m.weight.double().pow(2).sum())]
                for (n, l), m in self.mods.items()}

    def install(self, weights, scale):
        if self.handles:
            raise RuntimeError("LoRA hooks are already on the evaluation target")
        self.mods = {nl: self.module(*nl) for nl in weights}
        self.hooks_before = {f"{n}_L{l}": len(m._forward_hooks) for (n, l), m in self.mods.items()}
        self.fp_before = self.fingerprint()
        for nl, (A, B) in weights.items():
            mod = self.mods[nl]
            dev = mod.weight.device
            self.handles.append(mod.register_forward_hook(self._hook(A.to(dev, torch.float32), B.to(dev, torch.float32),
                                                                     float(scale))))
        self.ev.nt.invalidate_cache()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.ev.nt.invalidate_cache()

    def removed_check(self):
        after = {f"{n}_L{l}": len(m._forward_hooks) for (n, l), m in self.mods.items()}
        fp_after = self.fingerprint()
        return {"hooks_removed": after == self.hooks_before and not self.handles,
                "hooked_weights_unchanged": fp_after == self.fp_before, "n_hooked_modules": len(self.mods)}


@torch.no_grad()
def weight_change(ev):
    """{layer: ||W - W0||_F / ||W0||_F} for every down_proj that differs from the original"""
    out = {}
    for l, (m, w0) in enumerate(zip(ev.down, ev.W0)):
        if not torch.equal(m.weight, w0):
            d = (m.weight.float() - w0.float()).norm().item()
            out[l] = d / max(w0.float().norm().item(), 1e-30)
    return out


# ---------------------------------------------------------------- data (local HF cache first, else one download)

def hf_home():
    return Path(os.environ.get("HF_HOME") or "/data/daehan/hf_home")


def dataset_files(repo, patterns):
    """(snapshot dir, {name: [files]}, downloaded?) for a dataset repo: a local snapshot that has every pattern, else
    huggingface_hub.snapshot_download of only those files into $HF_HOME"""
    root = hf_home() / "hub" / ("datasets--" + repo.replace("/", "--")) / "snapshots"
    for snap in sorted(root.glob("*")) if root.is_dir() else []:
        got = {k: sorted(snap.glob(p)) for k, p in patterns.items()}
        if all(got.values()):
            return snap, got, False
    from huggingface_hub import snapshot_download
    log(f"{repo}: not in the local cache {root}; downloading {sorted(patterns.values())} into HF_HOME={hf_home()}")
    snap = Path(snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=list(patterns.values())))
    got = {k: sorted(snap.glob(p)) for k, p in patterns.items()}
    missing = [patterns[k] for k, v in got.items() if not v]
    if missing:
        raise FileNotFoundError(f"{repo}: {missing} not found in the downloaded snapshot {snap}")
    return snap, got, True


def parquet_rows(files):
    import pyarrow.parquet as pq
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
    return rows


def provenance(repo, snap, got, downloaded):
    return {"repo": repo, "snapshot": snap.name, "downloaded_now": downloaded,
            "files": {k: [{"path": str(Path(f).relative_to(hf_home())) if hf_home() in Path(f).parents else str(f),
                           "sha256": C.sha256_file(f)} for f in v] for k, v in got.items()}}


def mmlu_prompt(subject, shots, row):
    """lm-eval-harness / Hendrycks MMLU prompt: header, the shots with answers, the test question ending in "Answer:" """
    def fmt(r, answer):
        s = str(r["question"]).strip()
        for L, c in zip(LETTERS, r["choices"]):
            s += f"\n{L}. {c}"
        s += "\nAnswer:"
        return s + (f" {LETTERS[int(r['answer'])]}\n\n" if answer else "")
    head = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
    return head + "".join(fmt(r, True) for r in shots) + fmt(row, False)


def mmlu_items(n, shots, seed):
    snap, got, dl = dataset_files(MMLU_REPO, MMLU_PATTERNS)
    test, dev = parquet_rows(got["test"]), parquet_rows(got["dev"])
    for r in test[:1] + dev[:1]:
        miss = [k for k in ("question", "subject", "choices", "answer") if k not in r]
        if miss:
            raise RuntimeError(f"MMLU rows lack {miss}")
    subjects = sorted({r["subject"] for r in test})
    by_sub = {s: [] for s in subjects}
    for i, r in enumerate(test):
        by_sub[r["subject"]].append(i)
    dev_by = {s: [r for r in dev if r["subject"] == s] for s in subjects}
    base, extra = divmod(n, len(subjects))
    if base + (1 if extra else 0) > min(len(v) for v in by_sub.values()):
        raise ValueError(f"{n} questions need more than the smallest subject has")
    short = [s for s in subjects if len(dev_by[s]) < shots]
    if short:
        raise ValueError(f"subjects with fewer than {shots} dev questions: {short[:5]}")
    extra_k = set(np.random.default_rng([seed, len(subjects)]).choice(len(subjects), size=extra, replace=False).tolist()) \
        if extra else set()
    items = []
    for k, s in enumerate(subjects):
        perm = np.random.default_rng([seed, k]).permutation(len(by_sub[s])).tolist()
        take = sorted(by_sub[s][j] for j in perm[:base + (1 if k in extra_k else 0)])
        for i in take:
            r = test[i]
            if len(r["choices"]) != 4 or int(r["answer"]) not in range(4):
                raise ValueError(f"MMLU row {i} is not a 4-choice question")
            items.append({"id": f"{s}/{i}", "subject": s, "test_index": i, "answer": int(r["answer"]),
                          "prompt": mmlu_prompt(s, dev_by[s][:shots], r)})
    prov = provenance(MMLU_REPO, snap, got, dl)
    prov.update(n_test_rows=len(test), n_dev_rows=len(dev), n_subjects=len(subjects),
                per_subject=dict(Counter(it["subject"] for it in items)))
    return items, prov


def wiki_tokens(tok, n_need):
    """the first n_need tokens of the WikiText-103 test text (rows joined with ""), BOS not included"""
    snap, got, dl = dataset_files(WIKI_REPO, WIKI_PATTERNS)
    rows = parquet_rows(got["test"])
    text = "".join(str(r["text"]) for r in rows)
    margin = 64                                    # tokens near the cut of a tokenised prefix may merge differently
    chars = max(8 * n_need, 10000)
    while True:
        ids = list(tok(text[:chars], add_special_tokens=False).input_ids)
        if len(ids) >= n_need + margin or chars >= len(text):
            break
        chars *= 2
    if len(ids) < n_need + (margin if chars < len(text) else 0):
        raise ValueError(f"WikiText test has {len(ids)} tokens, {n_need} needed")
    prov = provenance(WIKI_REPO, snap, got, dl)
    prov.update(n_rows=len(rows), n_chars=len(text), text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                chars_tokenised=min(chars, len(text)), join='""')
    return ids[:n_need], prov


# ---------------------------------------------------------------- measurement

class Ctx:
    def __init__(self, ev, prog, settings):
        self.ev, self.prog, self.settings = ev, prog, settings
        self.nt = ev.nt
        self.tok = ev.nt.tokenizer
        self.device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        self.restore_ok = True
        self.mmlu, self.mmlu_prov = mmlu_items(settings["mmlu_n"], settings["mmlu_shots"], settings["mmlu_seed"])
        self.bos = self.tok.bos_token_id
        self.mmlu_ids = [[self.bos] + list(self.tok(it["prompt"], add_special_tokens=False).input_ids) for it in self.mmlu]
        self.letter_ids = []
        for L in LETTERS:
            t = list(self.tok(" " + L, add_special_tokens=False).input_ids)
            if len(t) != 1:
                raise RuntimeError(f"' {L}' is {len(t)} tokens: {t}")
            self.letter_ids.append(t[0])
        n_tok = settings["ppl_windows"] * settings["ppl_window_len"]
        self.wiki, self.wiki_prov = wiki_tokens(self.tok, n_tok)
        self.tok_check = self.tokenisation_check()

    def count(self, tin):
        if self.prog is not None:
            self.prog.tokens(tin, 0)

    def tokenisation_check(self):
        """sanity 4 on every question: one BOS, the prompt + ' <letter>' = the prompt ids + the letter id"""
        bad = []
        for it, ids in zip(self.mmlu, self.mmlu_ids):
            if ids.count(self.bos) != 1:
                bad.append({"item": it["id"], "problem": "BOS count"})
            L = LETTERS[it["answer"]]
            full = [self.bos] + list(self.tok(it["prompt"] + " " + L, add_special_tokens=False).input_ids)
            if full[:-1] != ids or full[-1] != self.letter_ids[it["answer"]]:
                bad.append({"item": it["id"], "problem": "prompt + letter does not tokenise to prompt ids + letter id"})
        return {"letter_ids": dict(zip(LETTERS, self.letter_ids)), "bos_id": self.bos, "n_flags": len(bad),
                "flags": bad[:20], "prompt_tokens": {"mean": mean([len(x) for x in self.mmlu_ids]),
                                                     "max": max(len(x) for x in self.mmlu_ids),
                                                     "total": sum(len(x) for x in self.mmlu_ids)}}

    @torch.inference_mode()
    def letters(self, ids):
        out = self.nt.model(input_ids=torch.tensor([ids], device=self.nt.device), use_cache=False, logits_to_keep=1)
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        self.count(len(ids))
        return [float(lp[t].item()) for t in self.letter_ids]

    @torch.inference_mode()
    def window_nll(self, w):
        L = self.settings["ppl_window_len"]
        seg = self.wiki[w * L:(w + 1) * L]
        x = torch.tensor([[self.bos] + seg], device=self.nt.device)
        out = self.nt.model(input_ids=x, use_cache=False)
        lg = out.logits[0]
        if lg.shape[0] != len(seg) + 1:
            raise RuntimeError(f"logits rows {lg.shape[0]} != {len(seg) + 1}")
        tgt = x[0, 1:]
        tot = 0.0
        for s in range(0, len(seg), 256):
            lp = torch.log_softmax(lg[s:s + 256].float(), -1)
            tot -= lp.gather(1, tgt[s:s + 256, None]).double().sum().item()
        self.count(len(seg) + 1)
        return tot

    def eval_mmlu(self):
        lp4 = [self.letters(ids) for ids in self.mmlu_ids]
        return mmlu_summary(self.mmlu, lp4)

    def eval_ppl(self):
        nll = [self.window_nll(w) for w in range(self.settings["ppl_windows"])]
        return ppl_summary(nll, self.settings["ppl_window_len"])

    def probe(self):
        return {"mmlu0_lp4": self.letters(self.mmlu_ids[0]), "wiki0_nll": self.window_nll(0)}


def mmlu_summary(items, lp4):
    preds = [int(np.argmax(x)) for x in lp4]
    right = [p == it["answer"] for p, it in zip(preds, items)]
    corr = [x[it["answer"]] - logsumexp(x) for x, it in zip(lp4, items)]
    mass = [sum(math.exp(v) for v in x) for x in lp4]
    by_sub = {}
    for it, r in zip(items, right):
        by_sub.setdefault(it["subject"], []).append(r)
    return {"acc": sum(right) / len(right), "n": len(right), "n_correct": sum(right),
            "mean_logp_correct_4way": mean(corr), "letter_mass_mean": mean(mass), "letter_mass_min": min(mass),
            "pred": "".join(LETTERS[p] for p in preds), "correct": [bool(r) for r in right],
            "lp4": [[round(v, 5) for v in x] for x in lp4],
            "acc_by_subject": {s: sum(v) / len(v) for s, v in sorted(by_sub.items())}}


def ppl_summary(nll, L):
    n_tok = L * len(nll)
    tot = sum(nll)
    return {"ppl": math.exp(tot / n_tok), "mean_nll": tot / n_tok, "n_tokens": n_tok, "n_windows": len(nll),
            "window_nll": [round(x, 4) for x in nll]}


def compare(base, post):
    """paired differences (same questions, same windows) of one session against the unedited model"""
    bm, pm, bp, pp = base["mmlu"], post["mmlu"], base["ppl"], post["ppl"]
    r2w = sum(1 for a, b in zip(bm["correct"], pm["correct"]) if a and not b)
    w2r = sum(1 for a, b in zip(bm["correct"], pm["correct"]) if b and not a)
    changed = sum(1 for a, b in zip(bm["pred"], pm["pred"]) if a != b)
    kl = []
    for a, b in zip(bm["lp4"], pm["lp4"]):
        la, lb = logsumexp(a), logsumexp(b)
        pa = [math.exp(x - la) for x in a]
        kl.append(sum(p * ((x - la) - (y - lb)) for p, x, y in zip(pa, a, b)))
    win = [b - a for a, b in zip(bp["window_nll"], pp["window_nll"])]
    return {"mmlu_points": 100.0 * (pm["acc"] - bm["acc"]), "mmlu_right_to_wrong": r2w, "mmlu_wrong_to_right": w2r,
            "mmlu_pred_changed": changed, "mmlu_logp_correct_4way": pm["mean_logp_correct_4way"] - bm["mean_logp_correct_4way"],
            "mmlu_letter_kl_mean": mean(kl),
            "ppl_pct": 100.0 * (pp["ppl"] / bp["ppl"] - 1.0), "ppl_abs": pp["ppl"] - bp["ppl"],
            "nll_per_token": pp["mean_nll"] - bp["mean_nll"],
            "windows_worse": sum(1 for d in win if d > 0), "window_nll_change_max": max(win) if win else None}


# ---------------------------------------------------------------- base (the unedited model, once per job)

def base_fingerprint(ctx):
    return sha256_json({"scorer": SCORER, "settings": ctx.settings, "model": [C.TARGET_ID, C.TARGET_REVISION],
                        "mmlu": [[it["id"], hashlib.sha256(it["prompt"].encode()).hexdigest()] for it in ctx.mmlu],
                        "letters": ctx.letter_ids, "wiki": hashlib.sha256(json.dumps(ctx.wiki).encode()).hexdigest()})


def get_base(ctx, out, resume):
    path = out / "base.json"
    fp = base_fingerprint(ctx)
    b = C.read_json(path)
    if resume and b and b.get("fingerprint") == fp and b.get("device") == ctx.device:
        log(f"base.json reused (fingerprint {fp[:12]}, {b['device']})")
        return b
    ctx.ev.set_stack([])
    t0 = time.time()
    mm = ctx.eval_mmlu()
    t1 = time.time()
    pp = ctx.eval_ppl()
    t2 = time.time()
    warn = []
    if mm["acc"] < BASE_ACC_WARN:
        warn.append(f"unedited MMLU accuracy {mm['acc']:.3f} < {BASE_ACC_WARN}")
    if mm["letter_mass_mean"] < LETTER_MASS_WARN:
        warn.append(f"mean mass of the four letters {mm['letter_mass_mean']:.3f} < {LETTER_MASS_WARN}")
    if pp["ppl"] > BASE_PPL_WARN:
        warn.append(f"unedited perplexity {pp['ppl']:.2f} > {BASE_PPL_WARN}")
    b = {"tool": TOOL, "scorer": SCORER, "fingerprint": fp, "created_at": C.now_kst(), "device": ctx.device,
         "model": {"id": C.TARGET_ID, "revision": C.TARGET_REVISION, "dtype": "bfloat16 (IWIBench NativeTarget)"},
         "settings": ctx.settings, "mmlu": mm, "ppl": pp, "warnings": warn,
         "seconds": {"mmlu": round(t1 - t0, 2), "ppl": round(t2 - t1, 2)},
         "data": {"mmlu": ctx.mmlu_prov, "wikitext": ctx.wiki_prov}, "tokenisation": ctx.tok_check,
         "mmlu_items": [{"id": it["id"], "answer": LETTERS[it["answer"]]} for it in ctx.mmlu]}
    write_json_atomic(path, b)
    log(f"base: MMLU {mm['acc']:.4f} ({mm['n_correct']}/{mm['n']}, letter mass {mm['letter_mass_mean']:.3f}, "
        f"{t1 - t0:.1f} s); perplexity {pp['ppl']:.4f} over {pp['n_tokens']} tokens ({t2 - t1:.1f} s)")
    for w in warn:
        log(f"warning: {w}")
    return b


# ---------------------------------------------------------------- one session

def restore_check(ctx, before, hooks=None):
    """sanity 2: original weights back, the probe equal to its value just before the install (LoRA: the hooks removed
    and every hooked module's weight unchanged, then the same weight and probe checks)"""
    ev = ctx.ev
    if hooks is not None:
        hooks.remove()
    ev.set_stack([])
    w_eq = all(torch.equal(m.weight, w0) for m, w0 in zip(ev.down, ev.W0))
    lora = hooks.removed_check() if hooks is not None else None
    after = ctx.probe()
    diff = max([abs(a - b) for a, b in zip(after["mmlu0_lp4"], before["mmlu0_lp4"])]
               + [abs(after["wiki0_nll"] - before["wiki0_nll"]) / max(1.0, abs(before["wiki0_nll"]))])
    ok = w_eq and diff <= PROBE_TOL and (lora is None or (lora["hooks_removed"] and lora["hooked_weights_unchanged"]))
    return {"ok": ok, "down_proj_equal_to_original": w_eq, "lora": lora, "probe_before": before,
            "probe_after": after, "probe_max_diff": diff, "tolerance": PROBE_TOL}


def probe_diff(a, b):
    return max([abs(x - y) for x, y in zip(a["mmlu0_lp4"], b["mmlu0_lp4"])] + [abs(a["wiki0_nll"] - b["wiki0_nll"])])


def process(ctx, sel, out, base):
    r, sid = sel["r"], sel["sid"]
    t0 = time.time()
    ev = ctx.ev
    ev.set_stack([])
    before = ctx.probe()
    kind = sel.get("kind", "rank1")
    hooks, lora_install = None, None
    with np.load(sel["npz"]) as z:
        if kind == "lora":
            stack, scale, info = lora_adapter(z)       # stack = {(module, layer): (A, B)} of the top entry
        else:
            stack, info = rank1_stack(z)
    change, mm, pp = None, None, None
    try:
        if kind == "lora":
            ev.set_stack([])                           # LoraSession._ev_weights: original weights, then the adapter's hooks
            hooks = LoraHooks(ev)
            hooks.install(stack, scale)
            change = weight_change(ev)                 # must stay empty: LoRA writes no weight
            after_install = ctx.probe()
            lora_install = {"n_hooks": len(hooks.handles), "n_modules_in_npz": len(stack),
                            "probe_after_install": after_install, "probe_change": probe_diff(after_install, before)}
            hooks.fires = 0
        else:
            ev.set_stack(stack)                        # Session._install / _ev_weights: EvalTarget.set_stack(stack pairs)
            change = weight_change(ev)
        t1 = time.time()
        mm = ctx.eval_mmlu()
        t2 = time.time()
        pp = ctx.eval_ppl()
        t3 = time.time()
        if hooks is not None:
            n_fwd = len(ctx.mmlu_ids) + ctx.settings["ppl_windows"]
            lora_install.update(hook_calls_during_measurement=hooks.fires, forwards=n_fwd,
                                hook_calls_expected=n_fwd * len(hooks.handles))
    finally:
        try:
            rs = restore_check(ctx, before, hooks)
        except Exception as e:                         # noqa: BLE001  (a restore that cannot be checked counts as failed)
            rs = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        ctx.restore_ok = rs["ok"]
    del stack
    npz_layers = sorted({l for ls in info["layers"] for l in ls})
    changed = sorted(change)
    status, warnings = "ok", []
    if kind == "lora":
        info["install_check"] = lora_install
        if changed:
            warnings.append(f"LoRA install changed down_proj weights of layers {changed}")
        if lora_install["n_hooks"] != lora_install["n_modules_in_npz"]:
            warnings.append(f"{lora_install['n_hooks']} hooks for {lora_install['n_modules_in_npz']} npz modules")
        if lora_install["hook_calls_during_measurement"] != lora_install["hook_calls_expected"]:
            warnings.append(f"hook calls {lora_install['hook_calls_during_measurement']} != expected "
                            f"{lora_install['hook_calls_expected']}")
        if lora_install["probe_change"] == 0.0:
            warnings.append("installing the adapter changed nothing in the probe")
    elif not changed:
        warnings.append("installing the edit changed no down_proj weight")
    elif changed != npz_layers:
        warnings.append(f"changed layers {changed} != npz layers {npz_layers}")
    if not rs["ok"]:
        warnings.append("restore check failed")
    base_probe_diff = max(abs(a - b) for a, b in zip(before["mmlu0_lp4"], base["mmlu"]["lp4"][0]))
    if base_probe_diff > PROBE_TOL:
        warnings.append(f"probe before install differs from base.json by {base_probe_diff:.2e} (other device or attempt?)")
    if warnings:
        status = "warn"
    post = {"mmlu": mm, "ppl": pp}
    diff = compare(base, post)
    mem = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
    res = {"tool": TOOL, "scorer": SCORER, "created_at": C.now_kst(), "device": ctx.device,
           "run_id": r.get("run_id") or sel["run"], "session_id": sid, "arm": r.get("arm"), "version": r.get("version"),
           "task": r.get("task"), "split": r.get("split"), "episode": r.get("episode"), "seed": r.get("seed"),
           "case": case_key(r), "source_result": rel(sel["result"]), "edits_npz_sha256": C.sha256_file(sel["npz"]),
           "edit_kind": kind, "edit_info": info, "npz_layers": npz_layers,
           "weight_change_rel_fro": {str(l): round(v, 8) for l, v in sorted(change.items())},
           "edit_string_scores": {k: r.get(k) for k in ("test_reward", "test_target_success", "test_control_kept",
                                                        "status")},
           "status": status, "warnings": warnings,
           "mmlu": mm, "ppl": pp, "diff_vs_base": diff,
           "base": {"mmlu_acc": base["mmlu"]["acc"], "ppl": base["ppl"]["ppl"], "fingerprint": base["fingerprint"]},
           "sanity": {"restore": rs, "probe_before_vs_base_max_diff": base_probe_diff},
           "seconds": {"mmlu": round(t2 - t1, 2), "ppl": round(t3 - t2, 2), "total": round(time.time() - t0, 2)},
           "max_memory_allocated_gib": mem}
    write_json_atomic(out / "sessions" / sel["key"] / "general_eval.json", res)
    return res


# ---------------------------------------------------------------- selection

def case_key(r):
    return f"{r.get('task')}:{r.get('episode')}:{r.get('seed')}"


def parse_pairs(s):
    if not s:
        return None
    out = set()
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        task, ep, seed = p.rsplit(":", 2)
        out.add(f"{task}:{int(ep)}:{int(seed)}")
    return out


def select_sessions(runs, pairs, arms, per_run_limit):
    sel, skipped = [], []
    for run in runs:
        src = project_path(run if "/" in run else C.V / "runs" / run).resolve()
        if not (src / "sessions").is_dir():
            raise SystemExit(f"refused: {src}/sessions is not a folder")
        mine = []
        for rp in sorted(src.glob("sessions/*/result.json")):
            sid = rp.parent.name
            r = C.read_json(rp)
            base = {"run": src.name, "session_id": sid}
            if not isinstance(r, dict):
                skipped.append(dict(base, reason="result.json unreadable"))
                continue
            base.update(arm=r.get("arm"), case=case_key(r))
            if arms and r.get("arm") not in arms:
                skipped.append(dict(base, reason="arm not in --arms"))
                continue
            if pairs is not None:
                try:
                    ck = f"{r.get('task')}:{int(r.get('episode'))}:{int(r.get('seed'))}"
                except (TypeError, ValueError):
                    ck = None
                if ck not in pairs:
                    skipped.append(dict(base, reason="case not in --pairs"))
                    continue
            npz = rp.parent / "edits.npz"
            if not npz.exists():
                skipped.append(dict(base, reason="no edits.npz (no edit was installed)"))
                continue
            try:
                with np.load(npz) as z:
                    kind = edit_kind(list(z.files))
            except Exception as e:                     # noqa: BLE001
                skipped.append(dict(base, reason=f"edits.npz unreadable: {type(e).__name__}: {e}"))
                continue
            if kind not in ("rank1", "lora"):
                skipped.append(dict(base, reason=f"edit kind {kind}: only rank-1 stacks and LoRA adapters are installed "
                                                 f"by this tool"))
                continue
            mine.append({"run": src.name, "sid": sid, "key": f"{src.name}__{sid}", "r": r, "result": rp, "npz": npz,
                         "kind": kind})
        if per_run_limit is not None:
            for s in mine[per_run_limit:]:
                skipped.append({"run": s["run"], "session_id": s["sid"], "arm": s["r"].get("arm"),
                                "case": case_key(s["r"]), "reason": f"beyond --per-run-limit {per_run_limit}"})
            mine = mine[:per_run_limit]
        sel += mine
    return sel, skipped


# ---------------------------------------------------------------- aggregate

def row(x):
    d = x["diff_vs_base"]
    return {"run_id": x["run_id"], "session_id": x["session_id"], "arm": x["arm"], "case": x["case"],
            "layers": x["npz_layers"], "status": x["status"],
            "mmlu_acc": x["mmlu"]["acc"], "mmlu_points_vs_base": d["mmlu_points"],
            "mmlu_right_to_wrong": d["mmlu_right_to_wrong"], "mmlu_wrong_to_right": d["mmlu_wrong_to_right"],
            "mmlu_letter_kl_mean": d["mmlu_letter_kl_mean"],
            "ppl": x["ppl"]["ppl"], "ppl_pct_vs_base": d["ppl_pct"], "nll_per_token_vs_base": d["nll_per_token"],
            "edit_test_reward": x["edit_string_scores"].get("test_reward"), "seconds": x["seconds"]["total"]}


def method_table(rows):
    out = {}
    for arm in sorted({str(x["arm"]) for x in rows}):
        g = [x for x in rows if str(x["arm"]) == arm]
        dm = [x["mmlu_points_vs_base"] for x in g]
        dp = [x["ppl_pct_vs_base"] for x in g]
        worst_m = min(g, key=lambda x: x["mmlu_points_vs_base"])
        worst_p = max(g, key=lambda x: x["ppl_pct_vs_base"])
        m_mean, p_mean = mean(dm), mean(dp)
        out[arm] = {
            "n_sessions": len(g), "runs": sorted({x["run_id"] for x in g}), "layers": sorted({l for x in g for l in x["layers"]}),
            "mmlu_acc_mean": mean([x["mmlu_acc"] for x in g]),
            "mmlu_points": {"mean": m_mean, "sd": sd(dm), "se": (sd(dm) / math.sqrt(len(dm))) if sd(dm) is not None else None,
                            "min": min(dm), "max": max(dm), "worst_session": worst_m["session_id"]},
            "mmlu_right_to_wrong_mean": mean([x["mmlu_right_to_wrong"] for x in g]),
            "mmlu_wrong_to_right_mean": mean([x["mmlu_wrong_to_right"] for x in g]),
            "mmlu_letter_kl_mean": mean([x["mmlu_letter_kl_mean"] for x in g]),
            "ppl_mean": mean([x["ppl"] for x in g]),
            "ppl_pct": {"mean": p_mean, "sd": sd(dp), "se": (sd(dp) / math.sqrt(len(dp))) if sd(dp) is not None else None,
                        "min": min(dp), "max": max(dp), "worst_session": worst_p["session_id"]},
            "criterion_met": bool(m_mean >= CRITERION["mmlu_points_min"] and p_mean <= CRITERION["ppl_pct_max"])}
    return out


def table_text(base, by_method):
    lines = [f"unedited: MMLU {100 * base['mmlu']['acc']:.2f}% ({base['mmlu']['n_correct']}/{base['mmlu']['n']}), "
             f"perplexity {base['ppl']['ppl']:.4f} ({base['ppl']['n_tokens']} tokens)",
             "arm | n | layers | MMLU % mean | MMLU change, points: mean [min, max] | perplexity mean | "
             "perplexity change %: mean [min, max] | criterion"]
    for arm, a in by_method.items():
        lay = a["layers"]
        lines.append(f"{arm} | {a['n_sessions']} | L{lay[0]}-L{lay[-1]} ({len(lay)}) | {100 * a['mmlu_acc_mean']:.2f} | "
                     f"{a['mmlu_points']['mean']:+.2f} [{a['mmlu_points']['min']:+.2f}, {a['mmlu_points']['max']:+.2f}] | "
                     f"{a['ppl_mean']:.4f} | {a['ppl_pct']['mean']:+.3f} [{a['ppl_pct']['min']:+.3f}, "
                     f"{a['ppl_pct']['max']:+.3f}] | {'met' if a['criterion_met'] else 'not met'}")
    lines.append(f"criterion: {CRITERION['text']}")
    return "\n".join(lines) + "\n"


def aggregate(out, base, extra, final):
    recs = [C.read_json(p) for p in sorted((out / "sessions").glob("*/general_eval.json"))]
    recs = [x for x in recs if isinstance(x, dict)]
    errors = sorted(p.parent.name for p in (out / "sessions").glob("*/error.json")
                    if not (p.parent / "general_eval.json").exists())
    rows = [row(x) for x in recs]
    use = [x for x in rows if x["status"] in ("ok", "warn")]
    by_method = method_table(use) if use else {}
    by_case = {}
    for x in use:
        by_case.setdefault(x["case"], {})[str(x["arm"])] = {"mmlu_points": x["mmlu_points_vs_base"],
                                                            "ppl_pct": x["ppl_pct_vs_base"], "session_id": x["session_id"]}
    mem = max([x.get("max_memory_allocated_gib") or 0 for x in recs] or [0])
    warnings = list(base.get("warnings") or [])
    warnings += [f"{x['run_id']}/{x['session_id']}: {w}" for x in recs for w in x.get("warnings") or []]
    if mem > MEMORY_CAP_GIB:
        warnings.append(f"max_memory_allocated {mem} GiB > {MEMORY_CAP_GIB}")
    if errors:
        warnings.append(f"{len(errors)} sessions failed: {errors[:5]}")
    summ = dict(extra, tool=TOOL, scorer=SCORER, created_at=C.now_kst(), complete=final and not errors,
                script_sha256=C.sha256_file(Path(__file__).resolve()), device=base.get("device"),
                settings=base["settings"], model=base["model"], data=base["data"],
                base={"mmlu_acc": base["mmlu"]["acc"], "mmlu_n_correct": base["mmlu"]["n_correct"],
                      "mmlu_n": base["mmlu"]["n"], "mmlu_letter_mass_mean": base["mmlu"]["letter_mass_mean"],
                      "ppl": base["ppl"]["ppl"], "ppl_tokens": base["ppl"]["n_tokens"], "file": "base.json",
                      "seconds": base.get("seconds")},
                n_scored=len(recs), status_counts=dict(Counter(x["status"] for x in recs)), errors_without_result=errors,
                criterion=CRITERION, by_method=by_method, by_case=by_case, sessions=rows,
                seconds_per_session_mean=mean([x["seconds"] for x in rows]), max_memory_allocated_gib=mem,
                warnings=warnings,
                reading="differences are paired (the same questions and windows on the same card, before and after the "
                        "install); mmlu_points = 100 x (accuracy after - accuracy before); ppl_pct = 100 x (ppl after / "
                        "ppl before - 1); by_method = mean over the method's sessions with status ok/warn")
    write_json_atomic(out / "summary_partial.json", summ)
    if final:
        (out / "table.txt").write_text(table_text(base, by_method) if by_method else "no session scored\n")
        write_json_atomic(out / "result.json", summ)
    return summ


# ---------------------------------------------------------------- main

def memory_guard():
    if not torch.cuda.is_available():
        return None
    if os.environ.get("WSP_GPU_FRAC"):
        return C.apply_gpu_cap(log)
    total = torch.cuda.get_device_properties(0).total_memory
    frac = min(1.0, MEMORY_CAP_GIB * 2**30 / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    log(f"[gpu cap] per-process CUDA memory fraction {frac:.3f} ({MEMORY_CAP_GIB} GiB of {total / 2**30:.1f})")
    return frac


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", help="output folder (run.py passes its run folder; default $RUN_DIR)")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--runs", required=True, help="comma-separated source runs (names under 1.0/runs, or paths)")
    ap.add_argument("--pairs", help="keep only these cases, task:episode:seed comma-separated (the job lines' --pairs)")
    ap.add_argument("--arms", help="keep only these arms, comma-separated")
    ap.add_argument("--per-run-limit", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=None, help=f"default {v} (smoke: {SMOKE.get(k, v)})")
    args = ap.parse_args([a for a in sys.argv[1:] if a != "--"])
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    settings = {k: (getattr(args, k) if getattr(args, k) is not None else (SMOKE.get(k, v) if smoke else v))
                for k, v in DEFAULTS.items()}
    settings.update(mmlu_format="5-shot raw text (no chat template), next-token log-probabilities of ' A' ' B' ' C' ' D'"
                    if settings["mmlu_shots"] == 5 else f"{settings['mmlu_shots']}-shot raw text, next-token letters",
                    mmlu_config=MMLU_CONFIG, wiki=f"{WIKI_REPO} {WIKI_CONFIG} {WIKI_SPLIT}",
                    ppl_form="BOS + window, non-overlapping windows from the start of the test text")
    per_run_limit = args.per_run_limit if args.per_run_limit is not None else (1 if smoke else None)
    out = project_path(args.run_dir or os.environ.get("RUN_DIR") or "").resolve()
    if not (args.run_dir or os.environ.get("RUN_DIR")):
        sys.exit("refused: --run-dir (the output folder) is required outside run.py")
    runs = [x.strip() for x in args.runs.split(",") if x.strip()]
    pairs = parse_pairs(args.pairs)
    arms = {x.strip() for x in args.arms.split(",") if x.strip()} if args.arms else None

    sel, skipped = select_sessions(runs, pairs, arms, per_run_limit)
    srcs = {project_path(C.V / "runs" / s["run"]).resolve() for s in sel}
    if out in srcs or any(s in out.parents for s in srcs):
        sys.exit(f"refused: the output folder {out} is inside a source run")
    out.mkdir(parents=True, exist_ok=True)
    n_found = len(sel)
    if args.limit is not None:
        sel = sel[:max(0, args.limit)]
    with open(out / f"skipped.jsonl.tmp{os.getpid()}", "w") as f:
        for s in skipped:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    os.replace(out / f"skipped.jsonl.tmp{os.getpid()}", out / "skipped.jsonl")
    done = [s for s in sel if (out / "sessions" / s["key"] / "general_eval.json").exists()]
    if done and not resume:
        sys.exit(f"refused: {len(done)} selected sessions already have general_eval.json in {out}; use --resume")
    todo = [s for s in sel if s not in done]
    extra = {"args": {"runs": runs, "pairs": sorted(pairs) if pairs else None, "arms": sorted(arms) if arms else None,
                      "per_run_limit": per_run_limit, "limit": args.limit, "smoke": smoke, "resume": resume,
                      "out_dir": rel(out)},
             "n_selected": n_found, "n_in_this_call": len(sel), "n_skipped": len(skipped),
             "selected": [s["key"] for s in sel], "by_run": dict(Counter(s["run"] for s in sel))}
    log(f"{len(runs)} runs: {n_found} sessions selected ({dict(Counter(str(s['r'].get('arm')) for s in sel))}), "
        f"{len(skipped)} skipped; this call {len(sel)} ({len(done)} already done, {len(todo)} to measure); settings "
        f"{ {k: settings[k] for k in DEFAULTS} }")

    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    memory_guard()
    prog.update(stage="load", n=len(sel), k=len(done), errors=0, last_progress_at=C.now_kst())
    ev = C.EvalTarget(counter=None)                    # the bfloat16 evaluation target only (no float32 build model)
    torch.cuda.empty_cache()
    ctx = Ctx(ev, prog, settings)
    log(f"evaluation target loaded on {ctx.device}; MMLU {len(ctx.mmlu)} questions "
        f"({ctx.tok_check['prompt_tokens']['total']} prompt tokens, longest {ctx.tok_check['prompt_tokens']['max']}), "
        f"tokenisation flags {ctx.tok_check['n_flags']}; WikiText {len(ctx.wiki)} tokens; max_memory_allocated "
        f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    if ctx.tok_check["n_flags"]:
        log(f"warning: tokenisation flags {ctx.tok_check['flags'][:3]}")
    prog.update(stage="base", last_progress_at=C.now_kst())
    base = get_base(ctx, out, resume)
    errors, code = 0, 0
    for i, s in enumerate(todo):
        prog.update(stage=s["key"], k=len(done) + i, last_progress_at=C.now_kst())
        sdir = out / "sessions" / s["key"]
        try:
            res = process(ctx, s, out, base)
            (sdir / "error.json").unlink(missing_ok=True)
            d = res["diff_vs_base"]
            log(f"{s['key']} [{res['arm']}, L{res['npz_layers'][0]}-L{res['npz_layers'][-1]}] {res['status']}: MMLU "
                f"{res['mmlu']['acc']:.4f} ({d['mmlu_points']:+.2f} points, {d['mmlu_right_to_wrong']} right->wrong, "
                f"{d['mmlu_wrong_to_right']} wrong->right); perplexity {res['ppl']['ppl']:.4f} ({d['ppl_pct']:+.3f}%); "
                f"{res['seconds']['total']} s; max_memory_allocated {res['max_memory_allocated_gib']} GiB")
        except Exception as e:                         # noqa: BLE001  (recorded; the next session runs)
            errors += 1
            tb = traceback.format_exc()
            log(f"{s['key']} FAILED: {type(e).__name__}: {e}\n{tb[-2000:]}")
            write_json_atomic(sdir / "error.json", {"session": s["key"], "error": f"{type(e).__name__}: {e}",
                                                    "traceback": tb[-4000:], "at": C.now_kst()})
        prog.update(k=len(done) + i + 1, errors=errors, last_progress_at=C.now_kst())
        aggregate(out, base, extra, final=False)
        if not ctx.restore_ok:
            log("restore check failed: the evaluation target is no longer the original model; stopping (exit 2)")
            code = 2
            break
    summ = aggregate(out, base, extra, final=(code == 0))
    for w in summ["warnings"][:20]:
        log(f"warning: {w}")
    if code == 0:
        log("per-method table:\n" + (out / "table.txt").read_text())
    log(f"done: {summ['status_counts']}, errors {errors}, max_memory_allocated {summ['max_memory_allocated_gib']} GiB")
    prog.update(stage="done" if code == 0 else "stopped: restore check failed", k=len(done) + len(todo), errors=errors,
                last_progress_at=C.now_kst())
    return code or (1 if errors else 0)


if __name__ == "__main__":
    sys.exit(main())
