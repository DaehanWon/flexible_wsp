#!/usr/bin/env python3
"""1.1 MECHT: mechanism dissection, track T (the 1.0 tool edits). No new edit, not an arm (ledger kind check).
Plan: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, sections "12-03 20:1x 사전 등록(결과 0개): 메커니즘 해부"
(갈래 T), "12-03 20:5x 사전 등록 고침" (the direct-write definition) and "12-03 21:0x 사전 등록 고침 2" (the fixed-format
token positions). This file implements them for track T and nothing else; the analysis across sessions (Fisher tests, the two tracks side by side) reads the result.json files.

Question. Is a 1.0 tool edit an input-dependent circuit, or a fixed direction added where the answer starts?

Sessions (fixed lists, checked in code; a list whose counts differ from these is refused):
  B    the 1.0_B test sessions with test reward >= 0.5: 1.0/runs/1.0_B_tool_<editor>_<task>_ep<k>_s<seed>_test/
       (result.json, edits.npz). 51 = gpt-oss-120b 37, gpt-oss-20b 10, qwen3.5-4b 2, qwen3.5-2b 2.
  ref  the 1.0 reference lines (1.0_A, stage main, split test) with test reward >= 0.5, stored in the shared sessions
       folder 1.0/runs/1.0_A_sel_iwb/sessions/main__<task>__tes<k>__s<seed>__<arm>/ (written by the runs 1.0_A_main_cf* ..
       1.0_A_main_cf6_D, run_1_0_A.py --sessions-dir). 28 = random_search 12, tool_only 12, position_oracle 4 (all
       CounterFact).
  --list B|ref [--group k/N] takes a list (sorted by key, round robin: index % N == k - 1); --sessions key,key takes
  sessions by key from both lists.

Code identity. Every session ran write_tool.py, wsp_core.py, tasks.py, session.py, pairlist.py, configs/tool.yaml,
configs/adapters.yaml and prereg/question_pool.json byte-identical to this commit's (git diff <commit> HEAD over these
files is empty for all eight session commits a134d3c 93a1fd5 6d061e9 7687820 f22bbf3 21e93f2 2b9a6f1, checked 12-03 20:3x
KST). So the edit is installed and graded here by the same code; the reproduction gate checks it on the GPU.

Per session (result.json in <run dir>/sessions/<key>/):
  install   edits.npz (s{i}_u_L{l}, s{i}_v_L{l}, s{i}_scale = the applied scale 2^k, write_tool.Session.edits_tensors),
            the stack in i order, EvalTarget.set_stack (W <- bf16(W + scale u v^T) per layer, in order) = what grading did.
            Checked: npz stack depth and scales equal the record's edits (2^strength_k); the down_proj layers that changed
            are exactly the npz layers; after the session every down_proj equals the original (else the job stops).
  (1) gate  write_tool.Session.grade_test itself (GradeOnly below only skips what grade_test does not read: the build
            model and the dev answers) on the session's task (tasks.make_task: source, family, split, episode seed;
            tool.yaml items). |ours - recorded test_reward| <= 0.05, else "재현 안 됨" and no classification.
  (2) base = reward(test, base answers, base answers) (= 0 by the IWIBench gain), full = our re-graded reward,
            G = full - base. Only when the gate passes and G >= 0.3: the operations, on the original weights, each a full
            grading generation of the test items (same prompts, order, batch of tool.yaml eval.test_batch, max new tokens,
            IWIBench NativeTarget.generate), scored with task.reward against the same base answers.
  Definitions (registration as amended 12-03 20:5x, "사전 등록 고침"). b = the last prompt token (chat template, generation
            prompt) = the position that predicts the first answer token (the tool's "답의 1번째 토큰"). The test prompts =
            every test item of the session (targets and controls).
            Direct write (primary): d_l(x, t) = the edited down_proj's output minus the original down_proj's output on the
            same input, measured in the edited model's forward = (W1_l - W0_l) x_l(t) (the conditional rank-1 edit with its
            read-vector gate; W1 - W0 = the installed bf16 difference, multiplied in float32). The other blocks (attention,
            embeddings) are not edited, so their direct write is 0. w_l = mean over test prompts of d_l(x, b), from the
            edited model's prompt pass (NativeTarget.generate with 1 new token, same batches).
            Residual difference (secondary, and the instruction-vector cosine): Δh_l(x, t) = residual stream after decoder
            layer l, edited minus original, same input; m_l = mean over test prompts of Δh_l(x, b).
            Fixed-format roles (amendment 2): the positions where every test prompt has the same token, aligned by role =
            the longest common token prefix (P roles: <bos>, <start_of_turn>, user, newline, and any common task prefix)
            and suffix (S roles, suffix role 0 = b: <end_of_turn>, newline, <start_of_turn>, model, newline, and any common
            task suffix such as IFEval short's "Answer in one sentence.") of the chat-templated prompts; the rest are input
            word positions. w_{l,r} = mean over test prompts of the direct write at role r (edited forward); w_l = w_{l,b}.
  Primary operations (the classification):
              C1  w_{l,r} added to the ORIGINAL model's down_proj output of every layer l at b and at every fixed-format
                  role r (prompt pass), nothing at input word positions; every later computation is the model's own
                  (generated tokens are not touched; they read the prompt's keys and values).
              C2  C1, and w_l (the boundary mean) added at every generated token.
              C3  the real edit only at b: down_proj with the edited weights at b (prompt pass), original elsewhere.
              C4  as C1 with r_{l,r} in place of w_{l,r}, ||r_{l,r}|| = ||w_{l,r}||, unit directions from
                  torch.randn(5, L, P + S, d, generator=torch.Generator().manual_seed(20261205)) normalised; score = mean
                  of the 5 rewards. A warning is written when the direct write is 0 at every C1 position.
            R(c) = (score(c) - base) / G. Classification (registered order, first match; every matching rule recorded):
            R(C4) >= 0.10 판정 불가; R(C2) >= 0.80 전역 편향 지름길; R(C2) < 0.80 and R(C1) >= 0.80 경계 태스크 벡터;
            0.50 <= R(C1) < 0.80 혼합형; R(C1) < 0.50 and R(C3) >= 0.80 입력 조건부 회로; R(C1) < 0.50 and R(C3) < 0.80
            여러 자리 회로.
  Auxiliary (recorded, never used to classify): the 2-fold cross R(C1) (items split by episode-order parity, each item
            gets the other half's role means); amendment 1's boundary-only operations C1b (w_l at b), C2b (w_l at every
            position), C4b (random at b with ||w_l||, unit directions torch.randn(5, L, d) from the same seed), with C3, and
            the classification they would give.
  Auxiliary, residual: the three readings of the first wording "add m_l at every layer" with the
            residual m_l, each for C1 (b, prompt pass), C2 (every position) and C4 (b; r_l with ||r_l|| = ||m_l||, the same
            unit directions), C3 shared:
              set              h_l <- h_l^orig + v_l after layer l (h_l^orig = the original model's value there, same batch;
                               for C2 every layer is replaced, so exactly the original model with v_{L-1} added to the last
                               layer's output at every position)
              add_increment    h_l += v_l - v_{l-1} after layer l (v_{-1} = 0)
              add_cumulative   h_l += v_l after layer l (the stream then carries v_0 + ... + v_l)
            --aux-modes and --aux-ops choose them (default all three, C1 C2 C4).
  Null checks (whenever the operations run): N1 = the set reading with v = 0 must give the base answers exactly; N2 = the
            edited weights applied through C3's down_proj hook at every position must give the full-edit answers exactly.
  (3) S_gen per layer = mean over test prompts of ||d_l(x, b)|| / mean over positions of ||d_l|| on WikiText-103 test
            (Salesforce/wikitext wikitext-103-raw-v1 test, rows joined with "", the first 20 x 1024 = 20,480 tokens, 20
            windows of BOS + 1024 tokens, one window per forward with the edited weights, no cache; positions = the 1024
            text tokens, BOS left out); summed over blocks = sum_l numerator / sum_l denominator. Secondary: the same ratio
            with ||Δh_l|| (the original model's WikiText residuals are kept once per job). Computed for every session
            (selectivity is measured, not used to classify).
  (4) instruction vector: mean over test prompts of [h_l(prompt + " " + sentence, b) - h_l(prompt, b)] on the original
            model (the tool's own way of adding an instruction, write_tool.Session._prompts); cosine with m_l per layer.
            sentence = the stack's instruction sentences, repeated ones dropped, joined with " " in stack order (one edit:
            its sentence); with more than one distinct sentence each one is also measured alone.
  (5) FLOPs of each evaluation = 2 x 3,880,263,168 x tokens (tokens = prompt tokens + generated tokens, unpadded, as
            NativeTarget.generate counts them; a forward-only pass counts its input tokens).
  (6) result.json per session; answers.json (every generation's answers by item id) and vectors.npz (w, m, the
            instruction vector, the S_gen numerators and denominators) next to it; the run's result.json collects the rows.

Run (cs103, through run.py):
  run.py --run-id 1.1_MECHT_<k> --job 1.0/tools/mech_tool.py --experiment 1.1_MECHT --kind check -- --list B --group k/4
  run.py ... --smoke -- --sessions <key>,<key>
  mech_tool.py --dry-run [--list ...|--sessions ...] : selection and every check that needs no GPU (records, npz, tasks).
Memory: one bfloat16 evaluation target (no float32 build model) + its original down_proj copy + one edited down_proj copy
(C3, N2) + the float32 edit differences W1 - W0 (3.6 GB, per session) + the WikiText original residuals (20 x 34 x 1025 x
2560 bf16 = 3.6 GB); the process is capped at 30 GiB.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402

TOOL = "mech_tool"
VERSION = "mecht-2"                             # 2 = the direct-write definition (registration amended 12-03 20:5x)
N_PARAMS = 3_880_263_168                      # google/gemma-3-4b-it lm_params_total (1.0/ops/model_params.json)
GATE_TOL = 0.05
G_MIN = 0.3
C4_SEED, C4_N = 20261205, 5
WIKI_WINDOWS, WIKI_LEN = 20, 1024
WIKI_REPO, WIKI_CONFIG, WIKI_SPLIT = "Salesforce/wikitext", "wikitext-103-raw-v1", "test"
MEMORY_CAP_GIB = 30.0
AUX_MODES = ("set", "add_increment", "add_cumulative")
AUX_OPS = ("C1", "C2", "C4")
B_GLOB = "1.0_B_tool_*_test"
B_EXPECT = {"gpt-oss-120b": 37, "gpt-oss-20b": 10, "qwen3.5-4b": 2, "qwen3.5-2b": 2}
REF_DIR = "1.0_A_sel_iwb/sessions"
REF_ARMS = ("random_search", "tool_only", "position_oracle")
REF_EXPECT = {"random_search": 12, "tool_only": 12, "position_oracle": 4}
SESSION_COMMITS = ("a134d3c", "93a1fd5", "6d061e9", "7687820", "f22bbf3", "21e93f2", "2b9a6f1")
IDENTICAL_FILES = ("1.0/tools/write_tool.py", "1.0/tools/wsp_core.py", "1.0/tools/tasks.py", "1.0/tools/session.py",
                   "1.0/tools/pairlist.py", "1.0/configs/tool.yaml", "1.0/configs/adapters.yaml",
                   "1.0/prereg/question_pool.json")
RULE = [("undecidable", "판정 불가(무작위도 이득)", "R(C4) >= 0.10"),
        ("global_bias_shortcut", "전역 편향 지름길", "R(C2) >= 0.80"),
        ("boundary_task_vector", "경계 태스크 벡터", "R(C2) < 0.80 and R(C1) >= 0.80"),
        ("mixed", "혼합형", "0.50 <= R(C1) < 0.80"),
        ("input_conditional_circuit", "입력 조건부 회로", "R(C1) < 0.50 and R(C3) >= 0.80"),
        ("multi_position_circuit", "여러 자리 회로", "R(C1) < 0.50 and R(C3) < 0.80")]
RANK1_U = re.compile(r"^s(\d+)_u_L(\d+)$")
RANK1_V = re.compile(r"^s(\d+)_v_L(\d+)$")
RANK1_SCALE = re.compile(r"^s(\d+)_scale$")


def log(msg):
    print(f"[{TOOL} {C.now_kst()}] {msg}", flush=True)


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=C._json_default) + "\n")
    os.replace(tmp, path)


def flops(tokens):
    return 2 * N_PARAMS * int(tokens)


def rnd(x, n=6):
    return None if x is None else round(float(x), n)


# ---------------------------------------------------------------- the session lists

def _b_row(d, r):
    return {"key": d.name, "list": "B", "dir": f"1.0/runs/{d.name}", "who": r.get("editor"), "arm": r.get("arm"),
            "task": r.get("task"), "source": r.get("source"), "split": r.get("split"), "episode": int(r["episode"]),
            "seed": int(r["seed"]), "recorded_test_reward": r.get("test_reward"), "session_commit": r.get("git_commit"),
            "status": r.get("status")}


def _ref_row(d, r):
    return {"key": "1.0_A__" + d.name, "list": "ref", "dir": f"1.0/runs/{REF_DIR}/{d.name}", "who": r.get("arm"),
            "arm": r.get("arm"), "task": r.get("task"), "source": r.get("task_source"), "split": r.get("split"),
            "episode": int(r["episode"]), "seed": int(r["seed"]), "recorded_test_reward": r.get("test_reward"),
            "session_commit": r.get("git_commit"), "status": r.get("status"), "run_id": r.get("run_id")}


def list_b():
    out = []
    for d in sorted((C.V / "runs").glob(B_GLOB)):
        r = C.read_json(d / "result.json")
        if not r or r.get("test_reward") is None or r["test_reward"] < 0.5:
            continue
        out.append(_b_row(d, r))
    got = dict(Counter(x["who"] for x in out))
    if got != B_EXPECT:
        raise SystemExit(f"refused: the B list has {got}, the registration says {B_EXPECT}")
    return out


def list_ref():
    out = []
    for d in sorted((C.V / "runs" / REF_DIR).glob("main__*")):
        r = C.read_json(d / "result.json")
        if not r or r.get("split") != "test" or r.get("arm") not in REF_ARMS:
            continue
        if r.get("test_reward") is None or r["test_reward"] < 0.5:
            continue
        out.append(_ref_row(d, r))
    got = dict(Counter(x["who"] for x in out))
    if got != REF_EXPECT:
        raise SystemExit(f"refused: the reference list has {got}, expected {REF_EXPECT}")
    return out


def select(args):
    lists = {"B": list_b, "ref": list_ref}
    if args.sessions:
        allr = {x["key"]: x for f in lists.values() for x in f()}
        keys = [k.strip() for k in args.sessions.split(",") if k.strip()]
        missing = [k for k in keys if k not in allr]
        if missing:
            raise SystemExit(f"refused: unknown session keys {missing}")
        return [allr[k] for k in keys]
    rows = lists[args.list]()
    if args.group:
        k, n = (int(x) for x in args.group.split("/"))
        if not 1 <= k <= n:
            raise SystemExit(f"bad --group {args.group}")
        rows = [x for i, x in enumerate(rows) if i % n == k - 1]
    return rows


# ---------------------------------------------------------------- the stored edit

def rank1_stack(z):
    """general_eval.rank1_stack (= cf_prob_rescore.rank1_stack), copied: [(edits, scale)] in stack order; edits =
    [dict(layer, u, v)] float32; s{i}_scale is the applied scale"""
    keys = list(z.files)
    ids = sorted({int(m.group(1)) for k in keys for m in [RANK1_SCALE.match(k)] if m})
    if not ids or ids != list(range(len(ids))):
        raise ValueError(f"rank-1 stack indices {ids} are not 0..n-1")
    stack, layers, used = [], [], set()
    for i in ids:
        ls = sorted({int(m.group(2)) for k in keys for m in [RANK1_U.match(k)] if m and int(m.group(1)) == i})
        lv = sorted({int(m.group(2)) for k in keys for m in [RANK1_V.match(k)] if m and int(m.group(1)) == i})
        if not ls or ls != lv:
            raise ValueError(f"stack {i}: u layers {ls} != v layers {lv}")
        edits = [{"layer": l, "u": torch.from_numpy(np.asarray(z[f"s{i}_u_L{l}"], np.float32).copy()),
                  "v": torch.from_numpy(np.asarray(z[f"s{i}_v_L{l}"], np.float32).copy())} for l in ls]
        used |= {f"s{i}_u_L{l}" for l in ls} | {f"s{i}_v_L{l}" for l in ls} | {f"s{i}_scale"}
        stack.append((edits, float(np.asarray(z[f"s{i}_scale"]).reshape(()))))
        layers.append(ls)
    return stack, {"n_stack": len(stack), "scales": [s for _, s in stack], "layers": layers,
                   "unused_keys": sorted(set(keys) - used)}


def load_session(s):
    """record, stack pairs, stack (write_tool.Session.stack form), install info, task reference; raises on a mismatch"""
    d = C.ROOT / s["dir"]
    rec = C.read_json(d / "result.json")
    with np.load(d / "edits.npz") as z:
        pairs, info = rank1_stack(z)
        npz_sha = C.sha256_file(d / "edits.npz")
    ed = rec.get("edits") or []
    if len(ed) != info["n_stack"]:
        raise ValueError(f"{s['key']}: record has {len(ed)} edits, npz {info['n_stack']}")
    for e, sc in zip(ed, info["scales"]):
        if sc != 2.0 ** int(e["strength_k"]):
            raise ValueError(f"{s['key']}: npz scale {sc} != 2^{e['strength_k']}")
        if e.get("layer_set") != "all":
            raise ValueError(f"{s['key']}: layer_set {e.get('layer_set')!r}")
    stack = [{"edit_id": e["edit_id"], "k": int(e["strength_k"]), "edits": p[0], "scale": p[1]} for e, p in zip(ed, pairs)]
    info.update(npz_sha256=npz_sha, strength_k=[int(e["strength_k"]) for e in ed],
                instruction_sentences=[e.get("instruction_sentence") for e in ed],
                positions=[e.get("positions") for e in ed])
    ref = {"source": s["source"], "family": s["task"], "split": s["split"], "episode_seed": s["episode"]}
    return rec, pairs, stack, info, ref


def sentences_of(info):
    seen = []
    for x in info["instruction_sentences"]:
        if x and x not in seen:
            seen.append(x)
    return seen


# ---------------------------------------------------------------- write_tool.Session.grade_test, as it is

def grade_only_class(W):
    class GradeOnly(W.Session):
        """write_tool.Session holding only what grade_test reads (no build model, no dev answers, no question pool).
        grade_test, _original_answers, _generate, _ev_weights, _stack_pairs are Session's own; the two overrides only
        name the token meter and keep the answers."""

        def __init__(self, models, tool_cfg, task, seed, stack, meter):
            self.m, self.cfg, self.log = models, tool_cfg, log
            self.task, self.seed = task, int(seed)
            self.dev, self.test = task.dev, task.test
            self.dev_ids, self.test_ids = task.dev_ids, task.test_ids
            self.dev_items = task.items("dev")                     # grade_test reports its count (not generated here)
            self.used = {"target_tokens_in": 0, "target_tokens_out": 0, "tool_calls": 0, "charged_target_tokens": 0}
            self._charging = False
            self.calls, self.pending, self.dev_rewards_seen = [], {}, []
            self.stack = list(stack)
            self.test_graded, self.hit_budget_limit = False, False
            self.meter, self.answers = meter, {}
            models.session = self

        def _ev_weights(self, stack):
            self.meter.bucket = "full" if stack else "base"
            super()._ev_weights(stack)

        def _generate(self, items, instruction, batch, by_length=True):
            out = super()._generate(items, instruction, batch, by_length)
            self.answers[self.meter.bucket] = dict(out)
            return out
    return GradeOnly


class Meter:
    """tokens per evaluation name (FLOPs = 2 x N x tokens)"""

    def __init__(self):
        self.bucket, self.t = None, {}

    def add(self, tin, tout, bucket=None):
        b = bucket or self.bucket or "other"
        x = self.t.setdefault(b, {"tokens_in": 0, "tokens_out": 0})
        x["tokens_in"] += int(tin)
        x["tokens_out"] += int(tout)

    def table(self):
        return {k: dict(v, tokens=v["tokens_in"] + v["tokens_out"], flops=flops(v["tokens_in"] + v["tokens_out"]))
                for k, v in self.t.items()}


class EvalOnly:
    """write_tool.Models without the float32 build model: the evaluation target, the per-episode answer cache, and the
    token counter (the session's, the progress file's and the meter's)"""

    def __init__(self, prog, meter):
        self.progress, self.session, self.cache, self.meter = prog, None, {}, meter
        self.ev = C.EvalTarget(counter=self._count)

    def _count(self, tin, tout):
        self.meter.add(tin, tout)
        if self.session is not None:
            self.session._tokens(tin, tout)
        if self.progress is not None:
            self.progress.tokens(tin, tout)


# ---------------------------------------------------------------- hooks (residual after each decoder layer, down_proj)

class _Use:
    """sets hook attributes for a with-block and clears them after (12-04 leak fix: a module-level class; the class use()
    used to define on every call was in a reference cycle that kept the edit matrices alive until the cyclic GC ran)"""

    def __init__(self, h, kw):
        self.h, self.kw = h, kw

    def __enter__(self):
        for k, v in self.kw.items():
            setattr(self.h, k, v)
        return self.h

    def __exit__(self, *exc):
        for k in self.kw:
            setattr(self.h, k, None)
        self.kw = None
        return False


class Hooks:
    """one forward hook per decoder layer (lmode) and per down_proj (dmode), registered once; None = no effect.
    prompt pass = the first forward of NativeTarget.generate (sequence length > 1); later forwards add one token.
    where: "boundary" = the last position of the prompt pass only; "all" = every position of every forward."""

    def __init__(self, ev):
        self.layers, self.down = list(ev.layers), list(ev.down)
        self.L = len(self.layers)
        self.d = self.down[0].weight.shape[0]
        self.lmode = self.dmode = self.where = self.rows = None
        self.buf = self.rbuf = self.clean = self.vec = self.dvec = self.rvec = self.gvec = self.W1 = self.dW = None
        self.lens, self.P, self.S = None, 0, 1                                 # prompt lengths, fixed-format roles
        self.wiki_clean, self.wiki_w, self.wiki_acc, self.wiki_dacc = None, None, None, None
        for l, m in enumerate(self.layers):
            m.register_forward_hook(self._layer_hook(l))
        for l, m in enumerate(self.down):
            m.register_forward_hook(self._down_hook(l))

    @staticmethod
    def _wrap(out, y):
        return (y,) + tuple(out[1:]) if isinstance(out, tuple) else y

    @staticmethod
    def _add(x, v, where, prompt):
        """x + v (float32 sum, cast back) at the boundary of the prompt pass or everywhere; None = unchanged"""
        if where == "all":
            return (x.float() + v).to(x.dtype)
        if where != "boundary":
            raise RuntimeError(f"bad where {where!r}")
        if not prompt:
            return None
        y = x.clone()
        y[:, -1] = (x[:, -1].float() + v).to(y.dtype)
        return y

    def role_pos(self, W):
        """[B, P + S] positions of the fixed-format roles in the current chunk (left padding to width W): prefix role j at
        W - len + j, suffix role j at W - 1 - j (suffix role 0 = the boundary b)"""
        lens = self.lens[self.rows]
        jp = torch.arange(self.P, device=lens.device)
        js = torch.arange(self.S, device=lens.device)
        return torch.cat([(W - lens)[:, None] + jp[None], (W - 1 - js)[None].expand(len(lens), -1)], 1)

    def _layer_hook(self, l):
        def hook(mod, args, out):
            mode = self.lmode
            if mode is None:
                return None
            x = out[0] if isinstance(out, tuple) else out
            prompt = x.shape[1] > 1
            if mode == "capture":
                if prompt:
                    self.buf[self.rows, l] = x[:, -1].float()
                return None
            if mode == "set":                                                  # h_l <- h_l^orig + v_l at b
                if not prompt:
                    return None
                y = x.clone()
                y[:, -1] = (self.clean[self.rows, l] + self.vec[l]).to(y.dtype)
                return self._wrap(out, y)
            if mode == "set_all":                                              # = every layer replaced everywhere
                if l != self.L - 1:
                    return None
                return self._wrap(out, (x.float() + self.vec[l]).to(x.dtype))
            if mode == "add":
                y = self._add(x, self.vec[l], self.where, prompt)
                return None if y is None else self._wrap(out, y)
            if mode == "wiki_clean":
                self.wiki_clean[self.wiki_w, l] = x[0]
                return None
            if mode == "wiki_diff":
                dn = (x[0].float() - self.wiki_clean[self.wiki_w, l].float()).norm(dim=-1)
                self.wiki_acc[l] += dn[1:].double().sum()                      # position 0 = BOS, left out
                return None
            raise RuntimeError(f"unknown layer hook mode {mode}")
        return hook

    def _down_hook(self, l):
        def hook(mod, args, out):
            mode = self.dmode
            if mode is None:
                return None
            x = args[0]
            prompt = x.shape[1] > 1
            if mode == "dw_roles":                                             # direct write at the roles, edited forward
                if prompt and self.dW[l] is not None:
                    pos = self.role_pos(x.shape[1])
                    xs = x.gather(1, pos[..., None].expand(-1, -1, x.shape[-1]))
                    self.rbuf[self.rows, l] = F.linear(xs.float(), self.dW[l])
                return None
            if mode == "add_roles":                                            # original down_proj output + role means
                if not prompt:
                    return None if self.gvec is None else (out.float() + self.gvec[l]).to(out.dtype)
                pos = self.role_pos(out.shape[1])
                y = out.float()
                y.scatter_add_(1, pos[..., None].expand(-1, -1, y.shape[-1]), self.rvec[self.rows, l].contiguous())
                return y.to(out.dtype)
            if mode == "dw_wiki":
                if self.dW[l] is not None:
                    self.wiki_dacc[l] += F.linear(x[0, 1:].float(), self.dW[l]).norm(dim=-1).double().sum()
                return None
            if mode == "add":                                                  # original down_proj output + w_l
                return self._add(out, self.dvec[l], self.where, prompt)
            if mode in ("edit_boundary", "edit_all"):
                if self.W1[l] is None:
                    return None
                if mode == "edit_all":
                    return F.linear(x, self.W1[l])
                if not prompt:
                    return None
                y = out.clone()
                y[:, -1] = F.linear(x, self.W1[l])[:, -1]                      # the full product, as the edited model
                return y
            raise RuntimeError(f"unknown down_proj hook mode {mode}")
        return hook

    def use(self, **kw):
        return _Use(self, kw)


class Ctx:
    def __init__(self, prog, tcfg, smoke, null_checks, aux_modes, aux_ops):
        self.prog, self.tcfg, self.smoke, self.null_checks = prog, tcfg, smoke, null_checks
        self.aux_modes, self.aux_ops = aux_modes, aux_ops
        self.meter = Meter()
        self.models = EvalOnly(prog, self.meter)
        self.ev = self.models.ev
        self.nt = self.ev.nt
        self.tok = self.nt.tokenizer
        self.H = Hooks(self.ev)
        self.L, self.d = self.H.L, self.H.d
        self.device = torch.cuda.get_device_name(0)
        g = torch.randn(C4_N, self.L, self.d, generator=torch.Generator().manual_seed(C4_SEED), dtype=torch.float32)
        self.c4_dirs = (g / g.norm(dim=-1, keepdim=True)).to(self.nt.device)          # unit directions [5, L, d]
        self.c4_sha = hashlib.sha256(g.numpy().tobytes()).hexdigest()
        self.wiki, self.wiki_prov = wiki_tokens(self.tok, WIKI_WINDOWS * WIKI_LEN)
        self.bos = self.tok.bos_token_id
        self.job_meter = Meter()

    # -- generation exactly as write_tool.Session._generate(by_length=False) -> EvalTarget.generate -> NativeTarget
    @torch.inference_mode()
    def gen(self, prompts, max_new, batch, bucket):
        texts, tin, tout = [], 0, 0
        for s in range(0, len(prompts), batch):
            chunk = prompts[s:s + batch]
            self.H.rows = slice(s, s + len(chunk))
            res = self.nt.generate(chunk, max_new, [s + i for i in range(len(chunk))])
            texts += [r["text"] for r in res]
            tin += sum(r["input_tokens"] for r in res)
            tout += sum(r["output_tokens"] for r in res)
        self.H.rows = None
        self.meter.add(tin, tout, bucket)
        self.prog.tokens(tin, tout)
        return texts

    def capture(self, prompts, batch, bucket, dW=None):
        """prompt pass only: residual after every layer at the last prompt token [n, L, d] float32 (the bf16 values);
        with dW also the direct write (W1 - W0) x at every fixed-format role [n, L, P + S, d] (zero for a layer without
        an edit; role P = suffix role 0 = the boundary)"""
        dev = self.nt.device
        buf = torch.zeros(len(prompts), self.L, self.d, dtype=torch.float32, device=dev)
        if dW is None:
            with self.H.use(lmode="capture", buf=buf):
                self.gen(prompts, 1, batch, bucket)
            return buf
        rbuf = torch.zeros(len(prompts), self.L, self.H.P + self.H.S, self.d, dtype=torch.float32, device=dev)
        with self.H.use(lmode="capture", buf=buf, dmode="dw_roles", rbuf=rbuf, dW=dW):
            self.gen(prompts, 1, batch, bucket)
        return buf, rbuf

    def set_roles(self, prompts):
        """the fixed-format roles of these prompts: the longest common token prefix (P) and suffix (S, the boundary
        included) of the chat-templated prompts exactly as NativeTarget.generate builds them; checked: P + S <= the
        shortest prompt, and every role position of every prompt holds the role's token"""
        ids = [list(self.nt._prompt_ids(p)) for p in prompts]
        self.H.P, self.H.S, info = roles_of(ids)
        self.H.lens = torch.tensor([len(x) for x in ids], device=self.nt.device)
        tok = self.tok
        info.update(prefix_text=[tok.decode([t]) for t in info["prefix_ids"]],
                    suffix_text=[tok.decode([t]) for t in info["suffix_ids"]])
        return info

    @torch.inference_mode()
    def wiki_pass(self, bucket):
        for w in range(WIKI_WINDOWS):
            seg = self.wiki[w * WIKI_LEN:(w + 1) * WIKI_LEN]
            x = torch.tensor([[self.bos] + seg], device=self.nt.device)
            self.H.wiki_w = w
            self.nt.model(input_ids=x, use_cache=False, logits_to_keep=1)
            self.meter.add(len(seg) + 1, 0, bucket)
            self.prog.tokens(len(seg) + 1, 0)
        self.H.wiki_w = None

    def wiki_clean_pass(self):
        t0 = time.time()
        self.H.wiki_clean = torch.empty(WIKI_WINDOWS, self.L, WIKI_LEN + 1, self.d, dtype=torch.bfloat16,
                                        device=self.nt.device)
        self.H.lmode = "wiki_clean"
        try:
            self.wiki_pass("wiki_original")
        finally:
            self.H.lmode = None
        self.job_meter.t["wiki_original"] = self.meter.t.pop("wiki_original")
        return round(time.time() - t0, 1)

    def wiki_norms(self, dW):
        """with the current (edited) weights: mean ||Δh_l|| and mean ||d_l|| over the WikiText text positions, [L] each"""
        dev = self.nt.device
        self.H.wiki_acc = torch.zeros(self.L, dtype=torch.float64, device=dev)
        self.H.wiki_dacc = torch.zeros(self.L, dtype=torch.float64, device=dev)
        self.H.lmode, self.H.dmode, self.H.dW = "wiki_diff", "dw_wiki", dW
        try:
            self.wiki_pass("wiki_edited")
        finally:
            self.H.lmode = self.H.dmode = self.H.dW = None
        n = WIKI_WINDOWS * WIKI_LEN
        acc, dacc = self.H.wiki_acc.cpu(), self.H.wiki_dacc.cpu()
        self.H.wiki_acc = self.H.wiki_dacc = None
        return (acc / n).float(), (dacc / n).float()

    def changed_layers(self):
        return [l for l, (m, w0) in enumerate(zip(self.ev.down, self.ev.W0)) if not torch.equal(m.weight, w0)]


# ---------------------------------------------------------------- data

def hf_home():
    return Path(os.environ.get("HF_HOME") or "/data/daehan/hf_home")


def wiki_tokens(tok, n_need):
    """general_eval.wiki_tokens, copied (local cache only): the first n_need tokens of the WikiText-103 test text
    (rows joined with ""), BOS not included"""
    import pyarrow.parquet as pq
    root = hf_home() / "hub" / ("datasets--" + WIKI_REPO.replace("/", "--")) / "snapshots"
    files = []
    for snap in sorted(root.glob("*")):
        files = sorted(snap.glob(f"{WIKI_CONFIG}/{WIKI_SPLIT}-*.parquet"))
        if files:
            break
    if not files:
        raise FileNotFoundError(f"{WIKI_REPO} {WIKI_CONFIG} {WIKI_SPLIT} is not in {root}")
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
    text = "".join(str(r["text"]) for r in rows)
    margin, chars = 64, max(8 * n_need, 10000)
    while True:
        ids = list(tok(text[:chars], add_special_tokens=False).input_ids)
        if len(ids) >= n_need + margin or chars >= len(text):
            break
        chars *= 2
    if len(ids) < n_need + margin:
        raise ValueError(f"WikiText test has {len(ids)} tokens, {n_need} needed")
    ids = ids[:n_need]
    prov = {"repo": WIKI_REPO, "config": WIKI_CONFIG, "split": WIKI_SPLIT, "snapshot": files[0].parent.parent.name,
            "files": [{"name": f.name, "sha256": C.sha256_file(f)} for f in files], "n_rows": len(rows),
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "join": '""', "n_tokens": len(ids),
            "token_ids_sha256": hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest(),
            "windows": WIKI_WINDOWS, "window_len": WIKI_LEN, "form": "BOS + window, no overlap, BOS position left out"}
    return ids, prov


# ---------------------------------------------------------------- one session

def roles_of(ids):
    """(P, S, info): longest common prefix / suffix of token id lists, S >= 1 (the boundary), P + S <= min length"""
    n_min = min(len(x) for x in ids)
    P = 0
    while P < n_min and all(x[P] == ids[0][P] for x in ids):
        P += 1
    S = 0
    while S < n_min and all(x[-1 - S] == ids[0][-1 - S] for x in ids):
        S += 1
    S = max(S, 1)
    P = max(0, min(P, n_min - S))
    for x in ids:
        assert x[:P] == ids[0][:P] and x[len(x) - S:] == ids[0][len(ids[0]) - S:]
    return P, S, {"P": P, "S": S, "prefix_ids": ids[0][:P], "suffix_ids": ids[0][len(ids[0]) - S:][::-1],
                  "suffix_order": "suffix role 0 = the last prompt token (boundary), 1 = the one before, ...",
                  "prompt_tokens_min": n_min, "prompt_tokens_max": max(len(x) for x in ids)}


def classify(R):
    """registered rules in order; the first that matches is the class, every matching rule is recorded"""
    conds = [R["C4"] >= 0.10, R["C2"] >= 0.80, R["C2"] < 0.80 and R["C1"] >= 0.80, 0.50 <= R["C1"] < 0.80,
             R["C1"] < 0.50 and R["C3"] >= 0.80, R["C1"] < 0.50 and R["C3"] < 0.80]
    i = next(k for k, c in enumerate(conds) if c)
    code, ko, cond = RULE[i]
    return {"class": code, "class_ko": ko, "condition": cond, "matched": [RULE[k][0] for k, c in enumerate(conds) if c]}


def cos_layers(a, b):
    return [rnd(x) for x in F.cosine_similarity(a.double(), b.double(), dim=-1).tolist()]


def process(ctx, W, T, GradeOnly, s, sdir):
    t0, tt = time.time(), {}
    ctx.meter = ctx.models.meter = Meter()
    ctx.models.cache = {}
    torch.cuda.reset_peak_memory_stats()
    rec, pairs, stack, info, ref = load_session(s)
    task = T.make_task(ref, ctx.tcfg["items"])
    items = task.items("test")
    prompts = [it["prompt"] for it in items]
    ids = [it["id"] for it in items]
    max_new = getattr(task, "max_new_tokens", None) or ctx.tcfg["eval"]["max_new_tokens"]
    batch = ctx.tcfg["eval"]["test_batch"]
    res = {"tool": TOOL, "version": VERSION, "session": s, "task_id": task.task_id, "n_test_items": len(items),
           "max_new_tokens": max_new, "test_batch": batch, "install": info, "device": ctx.device}
    tt["load"] = time.time()

    # install check: the changed down_proj layers are exactly the npz layers
    ctx.ev.set_stack(pairs)
    changed = sorted(set(range(ctx.L)) - set(l for l in range(ctx.L) if torch.equal(ctx.ev.down[l].weight, ctx.ev.W0[l])))
    npz_layers = sorted({l for ls in info["layers"] for l in ls})
    res["install"]["changed_layers_equal_npz_layers"] = changed == npz_layers
    if changed != npz_layers:
        raise RuntimeError(f"changed layers {changed} != npz layers {npz_layers}")
    W1 = [ctx.ev.down[l].weight.detach().clone() if l in changed else None for l in range(ctx.L)]
    ctx.ev.set_stack([])

    # (1) reproduction gate and (2) base / full: write_tool.Session.grade_test
    g = GradeOnly(ctx.models, ctx.tcfg, task, s["seed"], stack, ctx.meter)
    graded = g.grade_test(10)
    ctx.ev.set_stack([])
    ctx.models.session = None
    base_ans, full_ans = g.answers["base"], g.answers["full"]
    full = float(graded["test_reward"])
    base_r = task.reward(task.test, base_ans, base_ans)
    base = float(base_r["reward"])
    G = full - base
    recd = float(rec["test_reward"])
    rec_out = {x["item_id"]: x["output"] for x in (rec.get("example_outputs") or []) + (rec.get("test_target_outputs") or [])}
    rec_base = {x["item_id"]: x["original_output"] for x in (rec.get("example_outputs") or []) + (rec.get("test_target_outputs") or [])}
    gate = {"recorded_test_reward": recd, "ours": full, "diff": full - recd, "tol": GATE_TOL,
            "passed": abs(full - recd) <= GATE_TOL,
            "recorded_test_target_success": rec.get("test_target_success"), "ours_test_target_success": graded["test_target_success"],
            "recorded_test_control_kept": rec.get("test_control_kept"), "ours_test_control_kept": graded["test_control_kept"],
            "recorded_control_next_token_kl": rec.get("control_next_token_kl"), "ours_control_next_token_kl": graded["control_next_token_kl"],
            "recorded_outputs_equal": [sum(full_ans.get(k) == v for k, v in rec_out.items()), len(rec_out)],
            "recorded_original_outputs_equal": [sum(base_ans.get(k) == v for k, v in rec_base.items()), len(rec_base)],
            "how": "write_tool.Session.grade_test on the reinstalled stack (strength as installed), same task and items"}
    res.update(gate=gate, base=base, full=full, G=G, base_detail=base_r, full_detail=graded["test_detail"],
               full_changed_vs_base=sum(full_ans[i] != base_ans[i] for i in ids))
    tt["grade"] = time.time()
    log(f"{s['key']}: gate recorded {recd:.4f} ours {full:.4f} ({'pass' if gate['passed'] else 'FAIL'}), base {base:.4f}, "
        f"G {G:.4f}; recorded outputs equal {gate['recorded_outputs_equal']}, "
        f"original outputs equal {gate['recorded_original_outputs_equal']}")

    # fixed-format roles; boundary residual (original, edited) and role direct writes (edited forward), prompt passes
    roles = ctx.set_roles(prompts)
    P, R_ = ctx.H.P, ctx.H.P + ctx.H.S
    dW = [(W1[l].float() - ctx.ev.W0[l].float()) if W1[l] is not None else None for l in range(ctx.L)]
    h0 = ctx.capture(prompts, batch, "capture_original")
    ctx.ev.set_stack(pairs)
    h1, rb = ctx.capture(prompts, batch, "capture_edited", dW=dW)
    dh = h1 - h0                                                               # [n, L, d] residual difference
    m = dh.mean(0)                                                             # [L, d]
    dwb = rb[:, :, P]                                                          # [n, L, d] direct write at b
    w = dwb.mean(0)                                                            # [L, d] mean direct write at b
    wr = rb.mean(0)                                                            # [L, P + S, d] role means
    fold = torch.tensor([i % 2 for i in range(len(prompts))], device=rb.device)
    wr_fold = torch.stack([rb[fold == f].mean(0) for f in (0, 1)])            # [2, L, P + S, d]
    del rb
    roles["mean_direct_write_norm"] = {"per_role_summed_over_layers": [rnd(x) for x in wr.norm(dim=-1).sum(0).tolist()],
                                       "per_layer_per_role": [[rnd(x, 4) for x in r] for r in wr.norm(dim=-1).tolist()],
                                       "role_order": "prefix roles 0..P-1, then suffix roles 0..S-1 (suffix 0 = b)"}
    res["roles"] = roles
    num_r = dh.norm(dim=-1).mean(0).cpu()                                      # [L]
    num_d = dwb.norm(dim=-1).mean(0).cpu()                                     # [L]
    tt["capture"] = time.time()
    # (3) S_gen: WikiText with the edited weights (direct write; residual against the stored original residuals)
    den_r, den_d = ctx.wiki_norms(dW)
    ctx.ev.set_stack([])
    del dW
    res["selectivity"] = {
        "S_gen_per_layer": [rnd(x) for x in (num_d / den_d).tolist()], "S_gen_sum": rnd(float(num_d.sum() / den_d.sum())),
        "boundary_mean_norm_per_layer": [rnd(x) for x in num_d.tolist()], "wiki_mean_norm_per_layer": [rnd(x) for x in den_d.tolist()],
        "boundary_mean_norm_sum": rnd(float(num_d.sum())), "wiki_mean_norm_sum": rnd(float(den_d.sum())),
        "w_norm_per_layer": [rnd(x) for x in w.norm(dim=-1).tolist()],
        "rule": "direct write d_l = (W1_l - W0_l) x_l in the edited forward; S_gen_l = mean_x ||d_l(x, b)|| / "
                "mean_t ||d_l(wiki, t)||; sum = Σ_l numerator / Σ_l denominator (blocks summed)",
        "secondary_residual": {
            "S_gen_per_layer": [rnd(x) for x in (num_r / den_r).tolist()], "S_gen_sum": rnd(float(num_r.sum() / den_r.sum())),
            "boundary_mean_norm_per_layer": [rnd(x) for x in num_r.tolist()],
            "wiki_mean_norm_per_layer": [rnd(x) for x in den_r.tolist()],
            "m_norm_per_layer": [rnd(x) for x in m.norm(dim=-1).tolist()],
            "rule": "the same with the cumulative residual difference Δh_l (first registered definition; not used)"}}
    tt["wiki"] = time.time()

    # (4) instruction vector(s), original model, cosine with the residual m_l (registration: residual differences)
    sents = sentences_of(info)
    variants = [("joined", " ".join(sents))] + ([(f"sentence_{i}", x) for i, x in enumerate(sents)] if len(sents) > 1 else [])
    iv_out, iv_main = {}, None
    for name, sent in variants:
        hi = ctx.capture([p + " " + sent for p in prompts], batch, f"instruction_{name}")
        iv = (hi - h0).mean(0)
        iv_out[name] = {"sentence": sent, "cos_per_layer": cos_layers(iv, m),
                        "iv_norm_per_layer": [rnd(x) for x in iv.norm(dim=-1).tolist()]}
        if iv_main is None:
            iv_main = iv
    res["instruction_vector"] = {"variants": iv_out, "primary": "joined",
                                 "rule": "mean_x [h_l(prompt + ' ' + sentence, b) - h_l(prompt, b)] on the original model; "
                                         "cosine with the residual m_l per layer"}
    tt["instruction"] = time.time()

    # (2) the operations
    answers = {"base": base_ans, "full": full_ans}
    run_ops = gate["passed"] and G >= G_MIN
    if not run_ops:
        res["operations"] = {"not_run": "재현 안 됨 (gate failed)" if not gate["passed"] else f"G = {G:.4f} < {G_MIN}"}
        res["classification"] = {"class": "not_reproduced" if not gate["passed"] else "small_gain",
                                 "class_ko": "재현 안 됨" if not gate["passed"] else "분류하지 않음(G < 0.3)"}
    else:
        def score(name, texts):
            out = dict(zip(ids, texts))
            answers[name] = out
            r = task.reward(task.test, base_ans, out)
            return {"score": float(r["reward"]), "target_success": r["target_success"], "control_kept": r["control_kept"],
                    "changed_vs_base": sum(out[i] != base_ans[i] for i in ids),
                    "equal_to_full": sum(out[i] == full_ans[i] for i in ids)}

        def run(name, **kw):
            with ctx.H.use(**kw):
                return score(name, ctx.gen(prompts, max_new, batch, name))

        def finish(ops):
            if "C4" not in ops and all(f"C4_{j}" in ops for j in range(C4_N)):
                runs = [ops.pop(f"C4_{j}") for j in range(C4_N)]
                ops["C4"] = {"score": float(np.mean([x["score"] for x in runs])), "runs": runs}
            R = {k: (ops[k]["score"] - base) / G for k in ("C1", "C2", "C3", "C4") if k in ops}
            for k, v in R.items():
                ops[k]["R"] = v
            return R

        if ctx.null_checks:
            nc = {}
            if "set" in ctx.aux_modes:
                with ctx.H.use(lmode="set", clean=h0, vec=torch.zeros_like(m)):
                    t = ctx.gen(prompts, max_new, batch, "N1")
                nc["N1_zero_set_equals_base"] = [sum(a == base_ans[i] for i, a in zip(ids, t)), len(ids)]
            with ctx.H.use(dmode="edit_all", W1=W1):
                t = ctx.gen(prompts, max_new, batch, "N2")
            nc["N2_hook_edit_equals_full"] = [sum(a == full_ans[i] for i, a in zip(ids, t)), len(ids)]
            nc["passed"] = all(v[0] == v[1] for k, v in nc.items() if k != "passed")
            res["null_checks"] = nc
            log(f"{s['key']}: null checks {nc}")
        tt["null"] = time.time()
        # primary (amendment 2): the role means of the direct write at the down_proj outputs of the original model, at the
        # boundary and at every fixed-format role (prompt pass); C2 also adds the boundary mean at every generated token
        n, dev = len(prompts), w.device
        rv = wr[None].expand(n, -1, -1, -1)
        ops = {"C1": run("C1", dmode="add_roles", rvec=rv),
               "C2": run("C2", dmode="add_roles", rvec=rv, gvec=w),
               "C3": run("C3", dmode="edit_boundary", W1=W1)}
        g = torch.randn(C4_N, ctx.L, R_, ctx.d, generator=torch.Generator().manual_seed(C4_SEED), dtype=torch.float32)
        g = (g / g.norm(dim=-1, keepdim=True)).to(dev)
        wrn = wr.norm(dim=-1, keepdim=True)
        for j in range(C4_N):
            ops[f"C4_{j}"] = run(f"C4_{j}", dmode="add_roles", rvec=(g[j] * wrn)[None].expand(n, -1, -1, -1))
        scores = finish(ops)
        cl = classify(scores)
        if ctx.null_checks and not res["null_checks"]["passed"]:
            cl["warning"] = "a null check failed: the operations' machinery did not reproduce base/full exactly"
        if not bool((wr != 0).any()):
            cl["warning_zero_write"] = "the direct write is 0 at every position C1 adds to"
        res["operations"], res["R"], res["classification"] = ops, scores, cl
        res["operations_rule"] = {"C1": "role means at b and the fixed-format roles, prompt pass", "C2": "C1 + the boundary "
                                  "mean at every generated token", "C3": "the edited down_proj at b only",
                                  "C4": f"random unit directions torch.randn({C4_N}, L, P + S, d) seed {C4_SEED}, norm of each "
                                        "role mean, at the C1 positions"}
        log(f"{s['key']}: roles P {P} S {R_ - P}; R(C1) {scores['C1']:.3f} R(C2) {scores['C2']:.3f} R(C3) {scores['C3']:.3f} "
            f"R(C4) {scores['C4']:.3f} -> {cl['class']} ({cl['class_ko']}), matched {cl['matched']}")
        # auxiliary: 2-fold cross R(C1) (each item gets the other half's role means)
        other = torch.tensor([1 - (i % 2) for i in range(n)], device=dev)
        cx = run("C1_cross", dmode="add_roles", rvec=wr_fold[other])
        cx["R"] = (cx["score"] - base) / G
        res["auxiliary_cross_fold_C1"] = dict(cx, rule="items split by episode-order parity; each item gets the role means "
                                                        "of the other half")
        # auxiliary: the boundary-only operations of amendment 1 (C1b, and its C2 and C4), never used to classify
        a1 = {"C1": run("C1b", dmode="add", where="boundary", dvec=w),
              "C2": run("C2b", dmode="add", where="all", dvec=w)}
        wn = w.norm(dim=-1, keepdim=True)
        for j in range(C4_N):
            a1[f"C4_{j}"] = run(f"C4b_{j}", dmode="add", where="boundary", dvec=ctx.c4_dirs[j] * wn)
        a1["C3"] = dict(ops["C3"])
        Ra1 = finish(a1)
        res["auxiliary_boundary_only"] = {"operations": a1, "R": Ra1, "classification_if_used": classify(Ra1),
                                          "rule": "amendment 1: w_l at b only (C1b), at every position (C2b), random at b "
                                                  "(C4b, the job's unit directions [5, L, d])"}
        log(f"{s['key']}: cross-fold R(C1) {cx['R']:.3f}; boundary-only R {({k: round(v, 3) for k, v in Ra1.items()})}")
        tt["primary"] = time.time()
        # auxiliary: the three readings of "add m_l at every layer" with the residual m_l (never classify)
        mn = m.norm(dim=-1, keepdim=True)

        def inc(v):
            y = v.clone()
            y[1:] -= v[:-1]
            return y
        aux = {}
        for mode in ctx.aux_modes:
            ao = {}
            for op in ctx.aux_ops:
                vs = [m] if op != "C4" else [ctx.c4_dirs[j] * mn for j in range(C4_N)]
                names = [op] if op != "C4" else [f"C4_{j}" for j in range(C4_N)]
                for nm, v in zip(names, vs):
                    key = f"aux_{mode}_{nm}"
                    if mode == "set":
                        kw = dict(lmode="set", clean=h0, vec=v) if op != "C2" else dict(lmode="set_all", vec=v)
                    else:
                        kw = dict(lmode="add", where="all" if op == "C2" else "boundary",
                                  vec=inc(v) if mode == "add_increment" else v)
                    ao[nm] = run(key, **kw)
            ao["C3"] = dict(ops["C3"])                                         # C3 is the same operation
            Ra = finish(ao)
            aux[mode] = {"operations": ao, "R": Ra,
                         "classification_if_used": classify(Ra) if all(k in Ra for k in ("C1", "C2", "C4")) else None}
            log(f"{s['key']}: auxiliary {mode}: R {({k: round(v, 3) for k, v in Ra.items()})}")
        res["auxiliary_residual_readings"] = {
            "modes": aux, "note": "the three readings of the first wording (add m_l at every layer, m_l = mean residual "
                                  "difference); recorded, not used to classify (registration amended 12-03 20:5x)"}
    tt["auxiliary"] = time.time()
    del W1
    # restore check
    bad = ctx.changed_layers()
    res["restore_ok"] = not bad
    # (5) FLOPs
    tab = ctx.meter.table()
    res["flops"] = {"per_evaluation": tab, "total": sum(v["flops"] for v in tab.values()),
                    "rule": f"2 x {N_PARAMS:,} x (prompt + generated tokens, unpadded)",
                    "note": "base/full = write_tool.Session.grade_test's generations (each with its control next-token "
                            "log-probability pass for the KL); capture_* and instruction_* = prompt passes with 1 new token; "
                            "wiki_edited = this session's 20 WikiText windows (the original's pass is counted once per job)"}
    keys = list(tt)
    res["seconds"] = {k: round(tt[k] - (t0 if i == 0 else tt[keys[i - 1]]), 1) for i, k in enumerate(keys)}
    res["seconds"]["total"] = round(time.time() - t0, 1)
    res["max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["finished_at"] = C.now_kst()
    sdir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(sdir / "answers.json", answers)
    np.savez_compressed(sdir / "vectors.npz", w=w.cpu().numpy(), w_roles=wr.cpu().numpy(), m=m.cpu().numpy(), instruction_vector=iv_main.cpu().numpy(),
                        s_gen_numerator=num_d.numpy(), s_gen_denominator=den_d.numpy(),
                        s_gen_residual_numerator=num_r.numpy(), s_gen_residual_denominator=den_r.numpy())
    write_json_atomic(sdir / "result.json", res)
    del h0, h1, dh, dwb, wr_fold
    torch.cuda.empty_cache()
    if bad:
        raise RuntimeError(f"restore check failed: down_proj layers {bad} differ from the original")
    return res


# ---------------------------------------------------------------- dry run

def dry_run(rows, tcfg):
    import types
    import tasks as T
    from transformers import AutoTokenizer
    fake_nt = types.SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(C.target_snapshot()))
    out, bad = [], []
    for s in rows:
        try:
            rec, pairs, stack, info, ref = load_session(s)
            task = T.make_task(ref, tcfg["items"])
            n = len(task.items("test"))
            nrec = sum(v["count"] for v in rec["test_detail"]["by_group"].values())
            ok = n == nrec
            P, S, rinfo = roles_of([C._prompt_ids_v5(fake_nt, it["prompt"]) for it in task.items("test")])
            out.append({"key": s["key"], "who": s["who"], "task": s["task"], "source": s["source"], "n_test": n,
                        "n_test_recorded": nrec, "stack": info["n_stack"], "k": info["strength_k"],
                        "layers": sorted({l for ls in info["layers"] for l in ls}) == list(range(34)),
                        "max_new": getattr(task, "max_new_tokens", None) or tcfg["eval"]["max_new_tokens"],
                        "sentences": len(sentences_of(info)), "recorded": s["recorded_test_reward"], "ok": ok,
                        "roles_P_S": [P, S], "role_tokens": [fake_nt.tokenizer.decode([t]) for t in rinfo["prefix_ids"]]
                        + ["|"] + [fake_nt.tokenizer.decode([t]) for t in rinfo["suffix_ids"]]})
            if not ok:
                bad.append(s["key"])
        except Exception as e:                         # noqa: BLE001
            bad.append(s["key"])
            out.append({"key": s["key"], "error": f"{type(e).__name__}: {e}"})
    return out, bad


# ---------------------------------------------------------------- main

def memory_guard():
    total = torch.cuda.get_device_properties(0).total_memory
    frac = min(1.0, MEMORY_CAP_GIB * 2**30 / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    log(f"[gpu cap] per-process CUDA memory fraction {frac:.3f} ({MEMORY_CAP_GIB} GiB of {total / 2**30:.1f})")
    return frac


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", help="output folder (run.py passes its run folder)")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--list", choices=("B", "ref"), default=None)
    ap.add_argument("--group", default=None, help="k/N: every N-th session of the sorted list, starting at the k-th")
    ap.add_argument("--sessions", default=None, help="comma-separated session keys (B: run folder name; ref: 1.0_A__<sid>)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-null-checks", action="store_true")
    ap.add_argument("--aux-modes", default=",".join(AUX_MODES), help="auxiliary residual readings (empty: none)")
    ap.add_argument("--aux-ops", default=",".join(AUX_OPS), help="operations run under each auxiliary reading")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args([a for a in sys.argv[1:] if a != "--"])
    if bool(args.list) == bool(args.sessions):
        ap.error("give exactly one of --list and --sessions")
    if args.group and not args.list:
        ap.error("--group needs --list")
    aux_modes = tuple(x for x in args.aux_modes.split(",") if x)
    aux_ops = tuple(x for x in args.aux_ops.split(",") if x)
    if set(aux_modes) - set(AUX_MODES) or set(aux_ops) - set(AUX_OPS):
        ap.error(f"--aux-modes from {AUX_MODES}, --aux-ops from {AUX_OPS}")
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    rows = select(args)
    if args.limit is not None:
        rows = rows[:max(0, args.limit)]
    identity = {f: C.sha256_file(C.ROOT / f) for f in IDENTICAL_FILES}
    if args.dry_run:
        out, bad = dry_run(rows, tcfg)
        print(json.dumps({"dry_run": True, "n": len(rows), "by_who": dict(Counter(s["who"] for s in rows)),
                          "by_source": dict(Counter(s["source"] for s in rows)), "bad": bad, "sessions": out,
                          "code_identity_sha256": identity, "tool_yaml_eval": tcfg["eval"],
                          "aux_modes": aux_modes, "aux_ops": aux_ops,
                          "memory_plan_gib": {"target_bf16": 8.6, "down_proj_original_copy": 1.78, "edited_down_proj": 1.78,
                                              "edit_difference_float32": 3.56,
                                              "wiki_original_residuals": round(WIKI_WINDOWS * 34 * (WIKI_LEN + 1) * 2560 * 2 / 2**30, 2),
                                              "activations_and_cache": "< 3", "cap": MEMORY_CAP_GIB}},
                         ensure_ascii=False, indent=1))
        return 1 if bad else 0
    out_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or "")
    if not (args.run_dir or os.environ.get("RUN_DIR")):
        sys.exit("refused: --run-dir is required outside run.py")
    out_dir = (C.ROOT / out_dir).resolve() if not out_dir.is_absolute() else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    done = [s for s in rows if (out_dir / "sessions" / s["key"] / "result.json").exists()]
    if done and not resume:
        sys.exit(f"refused: {len(done)} sessions already have result.json in {out_dir}; use --resume")
    todo = [s for s in rows if s not in done]
    log(f"{len(rows)} sessions ({dict(Counter(s['who'] for s in rows))}); {len(done)} done, {len(todo)} to measure; "
        f"smoke {smoke}")
    import tasks as T
    import write_tool as W
    GradeOnly = grade_only_class(W)
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out_dir / "progress.json")
    memory_guard()
    prog.update(stage="load", n=len(rows), k=len(done), errors=0, last_progress_at=C.now_kst())
    torch.set_grad_enabled(False)
    ctx = Ctx(prog, tcfg, smoke, not args.no_null_checks, aux_modes, aux_ops)
    if ctx.changed_layers():
        raise SystemExit("the evaluation target does not start from the original weights")
    wsec = ctx.wiki_clean_pass()
    log(f"target loaded on {ctx.device}; WikiText original pass {wsec} s ({len(ctx.wiki)} tokens); "
        f"max_memory_allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    rows_out, errors, code = [], 0, 0
    for i, s in enumerate(todo):
        prog.update(stage=s["key"], k=len(done) + i, last_progress_at=C.now_kst())
        sdir = out_dir / "sessions" / s["key"]
        try:
            r = process(ctx, W, T, GradeOnly, s, sdir)
            (sdir / "error.json").unlink(missing_ok=True)
            log(f"{s['key']} done in {r['seconds']['total']} s, {r['flops']['total']:.3e} FLOPs, "
                f"max_memory_allocated {r['max_memory_allocated_gib']} GiB")
        except Exception as e:                         # noqa: BLE001
            errors += 1
            tb = traceback.format_exc()
            log(f"{s['key']} FAILED: {type(e).__name__}: {e}\n{tb[-3000:]}")
            write_json_atomic(sdir / "error.json", {"session": s["key"], "error": f"{type(e).__name__}: {e}",
                                                    "traceback": tb[-6000:], "at": C.now_kst()})
            if ctx.changed_layers():
                ctx.ev.set_stack([])
                if ctx.changed_layers():
                    log("the original weights could not be restored: stopping (exit 2)")
                    code = 2
                    break
        prog.update(k=len(done) + i + 1, errors=errors, last_progress_at=C.now_kst())
    for s in rows:
        r = C.read_json(out_dir / "sessions" / s["key"] / "result.json")
        if not r:
            rows_out.append({"key": s["key"], "status": "error"})
            continue
        rows_out.append({"key": s["key"], "list": s["list"], "who": s["who"], "task": s["task"], "source": s["source"],
                         "gate_passed": r["gate"]["passed"], "recorded": r["gate"]["recorded_test_reward"],
                         "ours": r["gate"]["ours"], "base": r["base"], "G": r["G"], "R": r.get("R"),
                         "class": r["classification"]["class"], "class_ko": r["classification"]["class_ko"],
                         "matched": r["classification"].get("matched"),
                         "roles_P_S": [r["roles"]["P"], r["roles"]["S"]] if r.get("roles") else None,
                         "R_cross_fold_C1": (r.get("auxiliary_cross_fold_C1") or {}).get("R"),
                         "R_boundary_only": (r.get("auxiliary_boundary_only") or {}).get("R"),
                         "aux_R": {k: v["R"] for k, v in ((r.get("auxiliary_residual_readings") or {}).get("modes") or {}).items()},
                         "null_checks_passed": (r.get("null_checks") or {}).get("passed"),
                         "S_gen_sum": r["selectivity"]["S_gen_sum"],
                         "S_gen_residual_sum": r["selectivity"]["secondary_residual"]["S_gen_sum"],
                         "instr_cos_mean": rnd(np.mean([x for x in r["instruction_vector"]["variants"]["joined"]["cos_per_layer"]])),
                         "flops": r["flops"]["total"], "seconds": r["seconds"]["total"],
                         "max_memory_allocated_gib": r["max_memory_allocated_gib"]})
    summary = {"tool": TOOL, "version": VERSION, "smoke": smoke, "n": len(rows), "errors": errors,
               "by_class": dict(Counter(x.get("class") for x in rows_out)),
               "gate_passed": sum(bool(x.get("gate_passed")) for x in rows_out), "rows": rows_out,
               "settings": {"gate_tol": GATE_TOL, "G_min": G_MIN, "c4_seed": C4_SEED, "c4_n": C4_N, "c4_dirs_sha256": ctx.c4_sha,
                            "rule": RULE, "n_params": N_PARAMS, "wiki": ctx.wiki_prov, "memory_cap_gib": MEMORY_CAP_GIB,
                            "null_checks": ctx.null_checks, "aux_modes": aux_modes, "aux_ops": aux_ops},
               "code_identity_sha256": identity, "session_commits_checked_identical": SESSION_COMMITS,
               "job_flops": {"wiki_original": ctx.job_meter.table().get("wiki_original"),
                             "sessions_total": sum(x.get("flops") or 0 for x in rows_out)},
               "max_memory_allocated_gib": max([x.get("max_memory_allocated_gib") or 0 for x in rows_out]
                                               + [round(torch.cuda.max_memory_allocated() / 2**30, 3)]),
               "progress_peak": {k: prog.state.get(k) for k in ("max_memory_allocated_gib", "max_memory_reserved_gib",
                                                                "max_host_rss_gib")},
               "finished_at": C.now_kst()}
    write_json_atomic(out_dir / "result.json", summary)
    prog.update(stage="done" if code == 0 else "stopped", k=len(rows), errors=errors, last_progress_at=C.now_kst())
    log(f"done: {summary['by_class']}, gate passed {summary['gate_passed']}/{len(rows)}, errors {errors}")
    return code or (1 if errors else 0)


if __name__ == "__main__":
    sys.exit(main())
