#!/usr/bin/env python3
"""VARIANT 1.1-mechv9g (12-04 05:2x, orchestrator): main's mech_tool2.py (ac8cddc) + the v9 measurement widened to the v9lmkl
and v9gate edits of the same 19 range-suite pairs. Additions only; the B / ref paths are main's unchanged.
  --list v9 | v9lmkl | v9gate   1.0/runs/1.1_RS_<v9|v9lmkl|v9gate>_<t>/sessions/*__<v9_auto|v9_lmkl_auto|v9_gate_auto>,
                                t in drl fu ide iec ikw inc iqt itl ocr tp (19 sessions each; the *_smoke runs are not used).
  A plain edit (v9, v9lmkl: s{i}_u_L, s{i}_v_L, s{i}_scale) is installed as before (EvalTarget.set_stack, bf16 weight
  write) and its direct write is x (W1 - W0)^T. A gated edit (v9gate: also s{i}_k_L, s{i}_b_L) is installed exactly as
  1.1-v9gate's general_eval / grading did it: v9gate_install.make_gate_aware(EvalTarget, down_proj modules) and set_stack,
  i.e. one forward hook per layer adding scale * sigmoid(k . x + b) * u (v . x) in float32 to the down_proj output, x =
  the down_proj input (the same x the training hook of 1.1-v9gate write_tool.train_rank1 gated); its direct write is that
  term, computed here by the same float32 expression on the same x (no weight changes; checked).
  Measured for every v9-family session, the same definitions for the three lists:
    S_gen (as before): mean over the test prompts of ||d_l|| at the boundary (last prompt token) / mean ||d_l|| over the
      20,480 WikiText-103 test tokens of stage 1 (BOS left out), per layer and layer-summed.
    S_gen_roles: the same with the numerator = mean over the test prompts and their C1 positions (the boundary and the
      fixed-format roles: common token prefix P and suffix S of the chat-templated prompts, mech_tool.roles_of).
    --v9-ppl: Δppl% on WikiText-103 test, general_eval.py's 49 x 1024 windows (wiki_ppl), edit installed.
    the edited model's greedy answers to the test prompts (tool.yaml test batch and max new tokens), compared with the
      recorded test answers of the session (example_outputs, test_target_outputs).
    v9gate only: the gate mean per layer and over layers (a) at the C1 positions of the test prompts (all, targets,
      controls, boundary only), (b) at the generated positions of that greedy generation (a row's positions until its first
      end token), (c) at the WikiText positions of the S_gen denominator.
    the S_gen_roles numerator split, definitions unchanged (result.json c1_numerators): per C1 position (role, token id
      and token, per layer and layer-summed, share of the position sum) and per group (targets / controls: C1 numerator
      per layer and summed, boundary numerator, per-position sums); the job summary rows carry N_task
      (roles_mean_norm_sum), N_gen (wiki_mean_norm_sum), N_task of targets / controls and install.scales.
    After each session: set_stack([]), every down_proj equal to the original, no gate hook left, and the NLL of
      WikiText window 0 equal to the value before any install (restore difference, expected 0). A failed restore writes
      result.json with status "failed" (not "ok"), stops the session with an error, and --resume measures it again.
  --selftest (first v9gate session of the call): the same S_gen measurement for the edit as stored, with b = +50
    (gate = 1 in float32), as a plain weight edit (u, v, scale; the v9 path), and with k = 0, b = 0 (gate = 0.5): the
    b = +50 values must match the plain path up to the bf16 rounding of W1, and the k = 0, b = 0 boundary writes of layer 0
    (same x) must be exactly 0.5 x those of b = +50. Written to <run dir>/selftest.json.
  --toytest (CPU, no model): the direct-write expression against v9gate_install.gated_hook, b = +50 / k = 0, b = 0 exactness,
    and install / restore on a small stand-in target (hooks removed, weights and outputs back to the original exactly).

1.1 MECHT2: mechanism dissection stage 2, track T (the 1.0 tool edits). No new edit, not an arm (ledger kind check).
Plan: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, section "12-03 22:5x 사전 등록(결과 0개): 메커니즘 해부
2단계". Stage 1 (mech_tool.py, runs 1.1_MECHT_1..5) is reused as stored: per session its result.json (gate, base, full, G,
S_gen, class), answers.json (base, full and C1 answers) and vectors.npz (w_roles = the role means of the direct write).

Sessions: the stage-1 lists (mech_tool.list_b 51, list_ref 28; --list B|ref [--group k/N] or --sessions keys, the same
splits as stage 1), plus the secondary list v9 (the 19 v9_auto edits of range suite 1 that 1.1_GENEVAL_rs_v9 measured:
1.0/runs/1.1_RS_v9_{drl,fu,ide,iec,ikw,inc,iqt,itl,ocr,tp}/sessions/*__v9_auto, second-seed runs not included).

Definitions (stage 1 amendments 1 and 2). Direct write d_l(x, t) = (W1_l - W0_l) x_l(t) in the edited model's forward (the
installed bf16 difference, float32 product). Roles = the common token prefix (P) and suffix (S; suffix role 0 = b) of the
session's chat-templated test prompts. Generation step k = 1, 2, ... = the decode forward that reads the k-th generated
token and predicts the (k+1)-th (k = 0 is b, the prompt pass). An item reaches step k when none of its generated tokens
1..k is an end token (NativeTarget's eos ids: what NativeTarget.generate truncates at).

Per T session (result.json in <run dir>/sessions/<key>/):
  reproduction   the stored stack is installed (mech_tool.load_session, EvalTarget.set_stack) and a measuring generation of
                 the test items with the edited weights must give stage 1's full answers; C1 (stage 1's role means, the
                 stored w_roles) is run again and must give stage 1's C1 answers. Both counts are recorded.
  measure        during that edited generation, at every step k: s_{k,l} = mean over the items that reach step k of
                 d_l(x, step k); n_k = how many reach it.
  C5   C1 (the role means at b and the fixed-format roles, prompt pass) + s_{k,l} added to the original model's down_proj
       output of every layer at generation step k (every row; nothing at a step no item reached).
  C6   the real edit (edited down_proj weights) at b, the fixed-format roles and every generated position; the original
       weights only at the input word positions.
  C7   as C5 with random directions of the same norm at every C5 position: torch.Generator().manual_seed(20261205), first
       torch.randn(5, L, P + S, d) (the role part, = stage 1's C4 draws), then torch.randn(5, K, L, d) (the step part,
       K = max new tokens - 1), each vector normalised, times ||w_{l,r}|| or ||s_{k,l}||; 5 directions, score = mean.
  R(c) = (score(c) - base) / G with stage 1's base and G; scores are task.reward against stage 1's base answers.
  Extended classification, only for stage-1 "multi_position_circuit" (registered order; first match; all matches kept):
    R(C7) >= 0.10 판정 불가; R(C5) >= 0.80 다중 스텝 고정 편향; 0.50 <= R(C5) < 0.80 다중 스텝 혼합형;
    R(C5) < 0.50 and R(C6) >= 0.80 생성 자리 입력 조건부 회로; R(C5) < 0.50 and R(C6) < 0.80 입력 낱말 자리까지 쓰는 회로.
    Other stage-1 classes: C5, C6, C7 recorded, class unchanged.
  Perplexity     WikiText-103 test exactly as general_eval.py: rows joined with "", the first 49 x 1024 = 50,176 tokens,
                 49 windows, each BOS + window, one sequence per forward, no cache, log-softmax in float32 in chunks of 256,
                 ppl = exp(total NLL / 50,176). The original model's value once per job (checked against cs103's GENEVAL
                 base 19.02406484812612), the edited model's per session; Δppl% = 100 (ppl_edited / ppl_original - 1).
Per v9 session (secondary, never a judgement): S_gen as in stage 1 (boundary mean ||d_l|| over the session's test prompts
  / mean ||d_l|| over the 20,480 WikiText-103 test tokens of stage 1, layer-summed), after checking that tasks.make_task
  rebuilds the recorded test items (count and the recorded questions); else "unreadable" with the reason.
Aggregate (--aggregate, CPU only): Spearman ρ(S_gen, Δppl%) over the T sessions, one-sided p for ρ < 0 (scipy.stats.spearmanr
  alternative="less"); pass = ρ < 0 and p < 0.05. Descriptive: share with Δppl% > +2%, medians by editor / reference arm,
  the extended classes. Secondary: Spearman ρ(S_gen v9, GENEVAL's recorded Δppl%) from --geneval-dir.
FLOPs per evaluation = 2 x 3,880,263,168 x tokens (prompt + generated, unpadded; forward-only passes their input tokens).

Run (cs103, through run.py):
  run.py --run-id 1.1_MECHT2_<k> --job 1.0/tools/mech_tool2.py --experiment 1.1_MECHT2 --kind check -- --list B --group k/4
  run.py ... -- --list ref ; run.py ... -- --list v9 ; run.py ... --smoke -- --sessions <key>,<key>,<v9 key>
  mech_tool2.py --dry-run (--list ...|--sessions ...) ; mech_tool2.py --aggregate --run-dir <out> --stage2-runs a,b,..
"""
import argparse
import json
import math
import re
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_tool as M                                                          # noqa: E402
import wsp_core as C                                                           # noqa: E402

TOOL = "mech_tool2"
VERSION = "mecht2-1"
STAGE1_RUNS = ("1.1_MECHT_1", "1.1_MECHT_2", "1.1_MECHT_3", "1.1_MECHT_4", "1.1_MECHT_5")
PPL_WINDOWS, PPL_LEN = 49, 1024
GENEVAL_CS103_BASE_PPL = 19.02406484812612          # 1.1_GENEVAL_ae/aec/nl base.json, RTX PRO 6000, 49 x 1024
V9_RUNS = ("1.1_RS_v9_drl", "1.1_RS_v9_fu", "1.1_RS_v9_ide", "1.1_RS_v9_iec", "1.1_RS_v9_ikw", "1.1_RS_v9_inc",
           "1.1_RS_v9_iqt", "1.1_RS_v9_itl", "1.1_RS_v9_ocr", "1.1_RS_v9_tp")
V9_EXPECT = 19
V9_TASKS = ("drl", "fu", "ide", "iec", "ikw", "inc", "iqt", "itl", "ocr", "tp")
V9_FAMILY = {"v9": ("1.1_RS_v9_", "v9_auto"), "v9lmkl": ("1.1_RS_v9lmkl_", "v9_lmkl_auto"),
             "v9gate": ("1.1_RS_v9gate_", "v9_gate_auto")}
GATE_KEY = re.compile(r"^s(\d+)_k_L(\d+)$")
ALLOW_PARTIAL = False                                  # set by --dry-run --allow-partial (a list still being written)
RULE2 = [("undecidable", "판정 불가(무작위도 이득)", "R(C7) >= 0.10"),
         ("multi_step_fixed_bias", "다중 스텝 고정 편향", "R(C5) >= 0.80"),
         ("multi_step_mixed", "다중 스텝 혼합형", "0.50 <= R(C5) < 0.80"),
         ("generated_position_input_conditional", "생성 자리 입력 조건부 회로", "R(C5) < 0.50 and R(C6) >= 0.80"),
         ("input_word_position_circuit", "입력 낱말 자리까지 쓰는 회로", "R(C5) < 0.50 and R(C6) < 0.80")]
log, rnd, write_json_atomic = M.log, M.rnd, M.write_json_atomic


def classify2(R):
    conds = [R["C7"] >= 0.10, R["C5"] >= 0.80, 0.50 <= R["C5"] < 0.80, R["C5"] < 0.50 and R["C6"] >= 0.80,
             R["C5"] < 0.50 and R["C6"] < 0.80]
    i = next(k for k, c in enumerate(conds) if c)
    code, ko, cond = RULE2[i]
    return {"class": code, "class_ko": ko, "condition": cond, "matched": [RULE2[k][0] for k, c in enumerate(conds) if c]}


# ---------------------------------------------------------------- session lists

def list_family(kind, strict=True):
    """the 19 sessions of one v9-family list (same pairs, same row form as the v9 list); strict = refuse another count"""
    prefix, arm = V9_FAMILY[kind]
    out = []
    for t in V9_TASKS:
        run = prefix + t
        for d in sorted((C.V / "runs" / run / "sessions").glob(f"*__{arm}")):
            r = C.read_json(d / "result.json")
            if not r or r.get("split") != "test":
                continue
            out.append({"key": f"{run}__{d.name}", "list": kind, "dir": f"1.0/runs/{run}/sessions/{d.name}", "who": arm,
                        "arm": r.get("arm"), "task": r.get("task"), "source": r.get("task_source"), "split": r.get("split"),
                        "episode": int(r["episode"]), "seed": int(r["seed"]), "recorded_test_reward": r.get("test_reward"),
                        "session_commit": None, "status": r.get("status")})
    if strict and len(out) != V9_EXPECT and not ALLOW_PARTIAL:
        raise SystemExit(f"refused: the {kind} list has {len(out)} sessions, expected {V9_EXPECT}")
    return out


def list_v9():
    return list_family("v9")


def select(args):
    lists = {"B": M.list_b, "ref": M.list_ref, "v9": list_v9, "v9lmkl": lambda: list_family("v9lmkl"),
             "v9gate": lambda: list_family("v9gate")}
    if args.sessions:                                  # named keys: a v9-family list may still be partial
        allr = {x["key"]: x for f in (M.list_b, M.list_ref) for x in f()}
        allr.update({x["key"]: x for kind in V9_FAMILY for x in list_family(kind, strict=False)})
        keys = [k.strip() for k in args.sessions.split(",") if k.strip()]
        missing = [k for k in keys if k not in allr]
        if missing:
            raise SystemExit(f"refused: unknown session keys {missing}")
        return [allr[k] for k in keys]
    rows = lists[args.list]()
    if args.group:
        k, n = (int(x) for x in args.group.split("/"))
        rows = [x for i, x in enumerate(rows) if i % n == k - 1]
    return rows


def relpath(d):
    d = Path(d)
    return str(d.relative_to(C.ROOT)) if C.ROOT in d.parents else str(d)


def gated_stack(z):
    """[(edits, scale)] with edits = [dict(layer, u, v, k, b)] (float32), the v9gate edits_tensors form"""
    import torch as _t
    keys = list(z.files)
    ids = sorted({int(m.group(1)) for k in keys for m in [M.RANK1_SCALE.match(k)] if m})
    if not ids or ids != list(range(len(ids))):
        raise ValueError(f"stack indices {ids} are not 0..n-1")
    stack, layers, used = [], [], set()
    for i in ids:
        ls = sorted({int(m.group(2)) for k in keys for m in [M.RANK1_U.match(k)] if m and int(m.group(1)) == i})
        for nm in ("v", "k", "b"):
            lx = sorted({int(k.split("_L")[1]) for k in keys if k.startswith(f"s{i}_{nm}_L")})
            if lx != ls:
                raise ValueError(f"stack {i}: {nm} layers {lx} != u layers {ls}")
        edits = []
        for l in ls:
            e = {"layer": l}
            for nm in ("u", "v", "k", "b"):
                e[nm] = _t.from_numpy(np.asarray(z[f"s{i}_{nm}_L{l}"], np.float32).copy())
                used.add(f"s{i}_{nm}_L{l}")
            edits.append(e)
        stack.append((edits, float(np.asarray(z[f"s{i}_scale"]).reshape(()))))
        used.add(f"s{i}_scale")
        layers.append(ls)
    return stack, {"n_stack": len(stack), "scales": [sc for _, sc in stack], "layers": layers, "gated": True,
                   "unused_keys": sorted(set(keys) - used)}


def load_edit(s):
    """(record, stack [(edits, scale)], info, task reference) for a plain or a gated v9-family session; the stack depth and
    the scales 2^strength_k are checked against the record (mech_tool.load_session's checks)"""
    d = C.ROOT / s["dir"]
    rec = C.read_json(d / "result.json")
    with np.load(d / "edits.npz") as z:
        if any(GATE_KEY.match(k) for k in z.files):
            stack, info = gated_stack(z)
        else:
            stack, info = M.rank1_stack(z)
            info["gated"] = False
    info["npz_sha256"] = C.sha256_file(d / "edits.npz")
    ed = rec.get("edits") or []
    if len(ed) != info["n_stack"]:
        raise ValueError(f"{s['key']}: record has {len(ed)} edits, npz {info['n_stack']}")
    for e, sc in zip(ed, info["scales"]):
        if sc != 2.0 ** int(e["strength_k"]) or e.get("layer_set") != "all":
            raise ValueError(f"{s['key']}: scale {sc} / strength_k {e['strength_k']} / layer_set {e.get('layer_set')}")
    info["strength_k"] = [int(e["strength_k"]) for e in ed]
    ref = {"source": s["source"], "family": s["task"], "split": s["split"], "episode_seed": s["episode"]}
    return rec, stack, info, ref


def stage1_dirs(runs):
    out = {}
    for run in runs:
        for d in sorted((C.V / "runs" / run / "sessions").glob("*")):
            if (d / "result.json").exists():
                out[d.name] = d
    return out


# ---------------------------------------------------------------- hooks

class _Use:
    """sets hook attributes for a with-block and clears them after. A module-level class (12-04 leak fix): the class that
    use() used to define on every call was in a reference cycle that held kw (W1, dW: 3.35 GiB) until Python's cyclic GC
    ran, so short sessions in a row stacked it up (1.1_MECHT2_v9: 4 OOM at the 30 GiB cap). No cycle here, and the
    references are dropped on exit."""

    def __init__(self, h, kw, reset_steps=False):
        self.h, self.kw, self.reset_steps = h, kw, reset_steps

    def __enter__(self):
        for k, v in self.kw.items():
            setattr(self.h, k, v)
        return self.h

    def __exit__(self, *exc):
        for k in self.kw:
            setattr(self.h, k, None)
        if self.reset_steps:
            self.h.step, self.h.alive = 0, None
        self.kw = None
        return False


class Hooks2:
    """an end-token watcher on the input embedding (prompt pass: step 0, every row alive; each later forward: step + 1,
    a row stops being alive once its input token is an end token) and one forward hook per down_proj; mode None = none"""

    def __init__(self, ev, eos_ids):
        self.down = list(ev.down)
        self.L, self.d = len(self.down), self.down[0].weight.shape[0]
        self.eos = torch.tensor(sorted(eos_ids), device=ev.nt.device)
        self.mode, self.rows, self.lens, self.P, self.S = None, None, None, 0, 1
        self.step, self.alive, self.K = 0, None, 0
        self.rvec = self.svec = self.W1 = self.dW = self.sums = self.counts = self.buf = self.dacc = None
        self.gent = self.nbuf = self.gbuf = self.gwacc = self.gsum = self.gcnt = self.rowgrp = None   # v9-family modes
        self.zbuf = None                                 # --selftest only: the gate pre-activation k . x + b at C1
        ev.nt.model.get_input_embeddings().register_forward_pre_hook(self._embed_pre, with_kwargs=True)
        for l, m in enumerate(self.down):
            m.register_forward_hook(self._down_hook(l))

    def _embed_pre(self, mod, args, kwargs):
        if self.mode is None:
            return None
        ids = args[0] if args else kwargs.get("input")
        if ids.shape[1] > 1:
            self.step = 0
            self.alive = torch.ones(ids.shape[0], dtype=torch.bool, device=ids.device)
        else:
            self.step += 1
            self.alive = self.alive & ~torch.isin(ids[:, 0], self.eos)
            if self.mode == "measure" and self.step <= self.K:
                self.counts[self.step - 1] += self.alive.sum()
            if self.mode == "gen_gate":                  # generated positions per group (0 targets, 1 controls)
                rg = self.rowgrp[self.rows]
                self.gcnt += torch.stack([(self.alive & (rg == j)).sum() for j in (0, 1)])
        return None

    def _write(self, l, x):
        """the direct write of layer l on the down_proj input x (float32) and its gate (None for a plain edit). Plain:
        x (W1 - W0)^T. Gated: v9gate_install.gated_hook's term, the same float32 expression on the same x."""
        if self.dW is not None and self.dW[l] is not None:
            return F.linear(x.float(), self.dW[l]), None
        ents = (self.gent or {}).get(l)
        if not ents:
            return None, None
        xf = x.float()
        acc, gs = None, []
        for scale, u, v, k, b in ents:
            g = torch.sigmoid(xf @ k + b)
            w = scale * g[..., None] * ((xf @ v)[..., None] * u)
            acc = w if acc is None else acc + w
            gs.append(g)
        return acc, (gs[0] if len(gs) == 1 else torch.stack(gs).mean(0))

    def role_pos(self, W):
        lens = self.lens[self.rows]
        jp = torch.arange(self.P, device=lens.device)
        js = torch.arange(self.S, device=lens.device)
        return torch.cat([(W - lens)[:, None] + jp[None], (W - 1 - js)[None].expand(len(lens), -1)], 1)

    def _down_hook(self, l):
        def hook(mod, args, out):
            mode = self.mode
            if mode is None:
                return None
            x = args[0]
            prompt = x.shape[1] > 1
            if mode == "measure":                                              # edited weights, generated positions
                if not prompt and 1 <= self.step <= self.K and self.dW[l] is not None:
                    dd = F.linear(x[:, 0].float(), self.dW[l])
                    self.sums[self.step - 1, l] += (dd * self.alive[:, None]).sum(0)
                return None
            if mode == "boundary_dw":                                          # edited weights, prompt pass, b only
                if prompt and self.dW[l] is not None:
                    self.buf[self.rows, l] = F.linear(x[:, -1].float(), self.dW[l])
                return None
            if mode == "wiki_dw":
                if self.dW[l] is not None:
                    self.dacc[l] += F.linear(x[0, 1:].float(), self.dW[l]).norm(dim=-1).double().sum()
                return None
            if mode == "roles_w":                                              # edited model, prompt pass, C1 positions
                if prompt:
                    pos = self.role_pos(x.shape[1])
                    xg = x.gather(1, pos[..., None].expand(-1, -1, x.shape[-1]))
                    w, g = self._write(l, xg)
                    if w is not None:
                        self.nbuf[self.rows, l] = w.norm(dim=-1)
                    if g is not None and self.gbuf is not None:
                        self.gbuf[self.rows, l] = g
                    if self.zbuf is not None and (self.gent or {}).get(l):   # selftest: _write's k . x + b, same x
                        xf = xg.float()
                        self.zbuf[self.rows, l] = torch.stack([xf @ k + b for _, _, _, k, b in self.gent[l]]).amin(0)
                return None
            if mode == "wiki_w":                                               # edited model, WikiText window
                w, g = self._write(l, x[0, 1:])
                if w is not None:
                    self.dacc[l] += w.norm(dim=-1).double().sum()
                if g is not None and self.gwacc is not None:
                    self.gwacc[l] += g.double().sum()
                return None
            if mode == "gen_gate":                                             # edited model, generated positions
                if not prompt and self.step >= 1:
                    _, g = self._write(l, x[:, 0])
                    if g is not None:
                        rg = self.rowgrp[self.rows]
                        for j in (0, 1):
                            self.gsum[l, j] += (g * (self.alive & (rg == j))).double().sum()
                return None
            if mode in ("c1", "c5"):                                           # original weights + fixed writes
                if prompt:
                    pos = self.role_pos(out.shape[1])
                    y = out.float()
                    y.scatter_add_(1, pos[..., None].expand(-1, -1, y.shape[-1]), self.rvec[self.rows, l].contiguous())
                    return y.to(out.dtype)
                if mode == "c5" and 1 <= self.step <= self.K:
                    return (out.float() + self.svec[self.step - 1, l]).to(out.dtype)
                return None
            if mode == "c6":                                                   # edited weights except input words
                if self.W1[l] is None:
                    return None
                full = F.linear(x, self.W1[l])
                if not prompt:
                    return full
                pos = self.role_pos(out.shape[1])[..., None].expand(-1, -1, out.shape[-1])
                y = out.clone()
                y.scatter_(1, pos, full.gather(1, pos))
                return y
            raise RuntimeError(f"unknown mode {mode}")
        return hook

    def use(self, **kw):
        return _Use(self, kw, reset_steps=True)


class Ctx2:
    def __init__(self, prog, tcfg, do_ppl=True, do_wiki20=False):
        self.prog, self.tcfg = prog, tcfg
        self.meter = M.Meter()
        self.models = M.EvalOnly(prog, self.meter)
        self.ev = self.models.ev
        self.nt = self.ev.nt
        self.tok = self.nt.tokenizer
        eos = self.nt.generation_config.eos_token_id
        self.H = Hooks2(self.ev, set(eos if isinstance(eos, list) else [eos]))
        import v9gate_install as VG                       # 1.1-v9gate's installer, unchanged: gated edits by hooks,
        VG.make_gate_aware(self.ev, self.ev.down, "ev")   # plain ones by the same weight writes as before
        self.L, self.d = self.H.L, self.H.d
        self.device = torch.cuda.get_device_name(0)
        self.bos = self.tok.bos_token_id
        self.job = {}
        if do_ppl:
            self.ppl_ids, self.ppl_prov = M.wiki_tokens(self.tok, PPL_WINDOWS * PPL_LEN)
        if do_wiki20:
            self.wiki20, self.wiki20_prov = M.wiki_tokens(self.tok, M.WIKI_WINDOWS * M.WIKI_LEN)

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

    def ppl(self, bucket):
        return wiki_ppl(self.nt, self.ppl_ids, self.bos, lambda n: (self.meter.add(n, 0, bucket), self.prog.tokens(n, 0)))

    @torch.inference_mode()
    def wiki20_dw(self, dW):
        self.H.dacc = torch.zeros(self.L, dtype=torch.float64, device=self.nt.device)
        with self.H.use(mode="wiki_dw", dW=dW):
            for w in range(M.WIKI_WINDOWS):
                seg = self.wiki20[w * M.WIKI_LEN:(w + 1) * M.WIKI_LEN]
                self.nt.model(input_ids=torch.tensor([[self.bos] + seg], device=self.nt.device), use_cache=False,
                              logits_to_keep=1)
                self.meter.add(len(seg) + 1, 0, "wiki_edited")
            acc = self.H.dacc.cpu()
        self.H.dacc = None
        return (acc / (M.WIKI_WINDOWS * M.WIKI_LEN)).float()

    def changed_layers(self):
        return [l for l, (m, w0) in enumerate(zip(self.ev.down, self.ev.W0)) if not torch.equal(m.weight, w0)]

    def install_gated(self, stack, info):
        """gate-aware set_stack (hooks); no weight may change; the hooked layers must be the npz layers. Returns the
        per-layer entries in v9gate_install's form [(scale, u, v, k, b)] for the direct-write measurement."""
        self.ev.set_stack(stack)
        if self.changed_layers():
            raise RuntimeError(f"a gated install changed weights: {self.changed_layers()}")
        npz_layers = sorted({l for ls in info["layers"] for l in ls})
        if sorted(self.ev._gate_layers) != npz_layers:
            raise RuntimeError(f"gate hooks on {sorted(self.ev._gate_layers)} != npz layers {npz_layers}")
        gent = {}
        for edits, scale in stack:
            for e in edits:
                dev = self.ev.down[int(e["layer"])].weight.device
                t = (lambda a, dev=dev: torch.as_tensor(a).float().to(dev))
                gent.setdefault(int(e["layer"]), []).append((float(scale), t(e["u"]), t(e["v"]), t(e["k"]), t(e["b"])))
        return gent

    def restored(self):
        return not self.changed_layers() and not getattr(self.ev, "_gate_layers", set()) and \
            not getattr(self.ev, "_gate_handles", [])

    @torch.inference_mode()
    def nll_window0(self):
        seg = self.ppl_ids[:PPL_LEN]
        x = torch.tensor([[self.bos] + seg], device=self.nt.device)
        lg = self.nt.model(input_ids=x, use_cache=False).logits[0]
        tot = 0.0
        for s in range(0, len(seg), 256):
            lp = torch.log_softmax(lg[s:s + 256].float(), -1)
            tot -= lp.gather(1, x[0, 1:][s:s + 256, None]).double().sum().item()
        return tot

    @torch.inference_mode()
    def wiki20_w(self, dW, gent):
        """mean ||d_l|| and (gated) the mean gate over the 20,480 WikiText positions (BOS left out), [L] each"""
        dev = self.nt.device
        self.H.dacc = torch.zeros(self.L, dtype=torch.float64, device=dev)
        self.H.gwacc = torch.zeros(self.L, dtype=torch.float64, device=dev) if gent else None
        with self.H.use(mode="wiki_w", dW=dW, gent=gent):
            for w in range(M.WIKI_WINDOWS):
                seg = self.wiki20[w * M.WIKI_LEN:(w + 1) * M.WIKI_LEN]
                self.nt.model(input_ids=torch.tensor([[self.bos] + seg], device=dev), use_cache=False, logits_to_keep=1)
                self.meter.add(len(seg) + 1, 0, "wiki_edited")
        n = M.WIKI_WINDOWS * M.WIKI_LEN
        den = (self.H.dacc.cpu() / n).float()
        gw = (self.H.gwacc.cpu() / n).float() if gent else None
        self.H.dacc = self.H.gwacc = None
        return den, gw

    def install(self, pairs, info):
        self.ev.set_stack(pairs)
        changed = self.changed_layers()
        npz_layers = sorted({l for ls in info["layers"] for l in ls})
        if changed != npz_layers:
            raise RuntimeError(f"changed layers {changed} != npz layers {npz_layers}")
        W1 = [self.ev.down[l].weight.detach().clone() if l in changed else None for l in range(self.L)]
        dW = [(W1[l].float() - self.ev.W0[l].float()) if W1[l] is not None else None for l in range(self.L)]
        return W1, dW


@torch.inference_mode()
def wiki_ppl(nt, ids, bos, count=None):
    """general_eval.Ctx.window_nll over PPL_WINDOWS windows of PPL_LEN tokens (BOS + window, one sequence per forward,
    no cache, float32 log-softmax in chunks of 256) and general_eval.ppl_summary"""
    nll = []
    for w in range(PPL_WINDOWS):
        seg = ids[w * PPL_LEN:(w + 1) * PPL_LEN]
        x = torch.tensor([[bos] + seg], device=nt.device)
        lg = nt.model(input_ids=x, use_cache=False).logits[0]
        if lg.shape[0] != len(seg) + 1:
            raise RuntimeError(f"logits rows {lg.shape[0]} != {len(seg) + 1}")
        tgt = x[0, 1:]
        tot = 0.0
        for s in range(0, len(seg), 256):
            lp = torch.log_softmax(lg[s:s + 256].float(), -1)
            tot -= lp.gather(1, tgt[s:s + 256, None]).double().sum().item()
        nll.append(tot)
        del lg
        if count is not None:
            count(len(seg) + 1)
    n_tok = PPL_LEN * len(nll)
    return {"ppl": math.exp(sum(nll) / n_tok), "mean_nll": sum(nll) / n_tok, "n_tokens": n_tok, "n_windows": len(nll),
            "window_nll": [round(x, 4) for x in nll]}


# ---------------------------------------------------------------- one T session

def process_t(ctx, T, s, s1dir, sdir):
    t0, tt = time.time(), {}
    ctx.meter = ctx.models.meter = M.Meter()
    torch.cuda.reset_peak_memory_stats()
    r1 = C.read_json(s1dir / "result.json")
    a1 = C.read_json(s1dir / "answers.json")
    with np.load(s1dir / "vectors.npz") as z:
        w_roles = torch.from_numpy(np.asarray(z["w_roles"], np.float32))     # [L, P + S, d]
    if not r1["gate"]["passed"] or r1["G"] < M.G_MIN:
        raise RuntimeError(f"stage 1 did not run the operations for {s['key']}")
    rec, pairs, stack, info, ref = M.load_session(s)
    if info["npz_sha256"] != r1["install"]["npz_sha256"]:
        raise RuntimeError("edits.npz changed since stage 1")
    task = T.make_task(ref, ctx.tcfg["items"])
    items = task.items("test")
    prompts, ids = [it["prompt"] for it in items], [it["id"] for it in items]
    if list(a1["base"]) != ids:
        raise RuntimeError("the test items differ from stage 1's")
    max_new = getattr(task, "max_new_tokens", None) or ctx.tcfg["eval"]["max_new_tokens"]
    batch = ctx.tcfg["eval"]["test_batch"]
    base, G = float(r1["base"]), float(r1["G"])
    base_ans, full_ans = a1["base"], a1["full"]
    tok_ids = [list(ctx.nt._prompt_ids(p)) for p in prompts]
    P, S, rinfo = M.roles_of(tok_ids)
    if [P, S] != [r1["roles"]["P"], r1["roles"]["S"]] or tuple(w_roles.shape) != (ctx.L, P + S, ctx.d):
        raise RuntimeError(f"roles {P},{S} / w_roles {tuple(w_roles.shape)} differ from stage 1")
    ctx.H.P, ctx.H.S = P, S
    ctx.H.lens = torch.tensor([len(x) for x in tok_ids], device=ctx.nt.device)
    dev = ctx.nt.device
    w_roles = w_roles.to(dev)
    n, K = len(prompts), max_new - 1
    res = {"tool": TOOL, "version": VERSION, "session": s, "stage1_dir": relpath(s1dir), "task_id": task.task_id,
           "n_test_items": n, "max_new_tokens": max_new, "steps_K": K, "roles_P_S": [P, S], "device": ctx.device,
           "stage1": {"class": r1["classification"]["class"], "R": r1["R"], "base": base, "full": r1["full"], "G": G,
                      "S_gen_sum": r1["selectivity"]["S_gen_sum"]}}
    answers = {}

    def score(name, texts):
        out = dict(zip(ids, texts))
        answers[name] = out
        r = task.reward(task.test, base_ans, out)
        return {"score": float(r["reward"]), "R": (float(r["reward"]) - base) / G, "target_success": r["target_success"],
                "control_kept": r["control_kept"], "changed_vs_base": sum(out[i] != base_ans[i] for i in ids),
                "equal_to_full": sum(out[i] == full_ans[i] for i in ids)}

    def run(name, **kw):
        with ctx.H.use(**kw):
            return score(name, ctx.gen(prompts, max_new, batch, name))
    tt["load"] = time.time()

    # edited: measuring generation (= stage 1's full answers) and perplexity
    W1, dW = ctx.install(pairs, info)
    sums = torch.zeros(K, ctx.L, ctx.d, dtype=torch.float32, device=dev)
    counts = torch.zeros(K, dtype=torch.long, device=dev)
    with ctx.H.use(mode="measure", dW=dW, sums=sums, counts=counts, K=K):
        tm = ctx.gen(prompts, max_new, batch, "measure_edited")
    rep = {"full_answers_equal": [sum(a == full_ans[i] for i, a in zip(ids, tm)), n]}
    ppl_e = ctx.ppl("ppl_edited")
    ctx.ev.set_stack([])
    del dW
    cnt = counts.cpu()
    svec = sums / counts.clamp(min=1)[:, None, None].float()                   # [K, L, d], zero where no item reached
    res["steps"] = {"items_reaching_step": cnt.tolist(), "last_step_with_items": int((cnt > 0).nonzero().max()) + 1 if bool((cnt > 0).any()) else 0,
                    "mean_write_norm_summed_over_layers": [rnd(x, 4) for x in svec.norm(dim=-1).sum(1).tolist()]}
    tt["edited"] = time.time()

    # original model: C1 again (stage 1), C5, C6, C7
    rv = w_roles[None].expand(n, -1, -1, -1)
    c1 = run("C1_again", mode="c1", rvec=rv)
    rep["C1_answers_equal_stage1"] = [sum(answers["C1_again"][i] == a1["C1"][i] for i in ids), n]
    rep["C1_score_stage1"], rep["C1_score_now"] = r1["operations"]["C1"]["score"], c1["score"]
    rep["passed"] = rep["full_answers_equal"][0] == n and rep["C1_answers_equal_stage1"][0] == n
    res["reproduction"] = rep
    log(f"{s['key']}: reproduction {rep}")
    ops = {"C5": run("C5", mode="c5", rvec=rv, svec=svec, K=K),
           "C6": run("C6", mode="c6", W1=W1)}
    g = torch.Generator().manual_seed(M.C4_SEED)
    rdir = torch.randn(M.C4_N, ctx.L, P + S, ctx.d, generator=g, dtype=torch.float32)
    sdir_ = torch.randn(M.C4_N, K, ctx.L, ctx.d, generator=g, dtype=torch.float32)
    rn, sn = w_roles.norm(dim=-1, keepdim=True), svec.norm(dim=-1, keepdim=True)
    runs = []
    for j in range(M.C4_N):
        rj = (rdir[j] / rdir[j].norm(dim=-1, keepdim=True)).to(dev) * rn
        sj = (sdir_[j] / sdir_[j].norm(dim=-1, keepdim=True)).to(dev) * sn
        runs.append(run(f"C7_{j}", mode="c5", rvec=rj[None].expand(n, -1, -1, -1), svec=sj, K=K))
        del rj, sj
    ops["C7"] = {"score": float(np.mean([x["score"] for x in runs])), "runs": runs}
    ops["C7"]["R"] = (ops["C7"]["score"] - base) / G
    R = {k: ops[k]["R"] for k in ("C5", "C6", "C7")}
    res["operations"], res["R"] = ops, R
    res["operations_rule"] = {"C5": "C1 + the step-k mean direct write at generation step k", "C6": "edited weights at b, "
                              "the fixed-format roles and every generated position; original at the input words",
                              "C7": f"random, same norm at every C5 position (seed {M.C4_SEED}, {M.C4_N} directions)"}
    if r1["classification"]["class"] == "multi_position_circuit":
        res["classification2"] = classify2(R)
    else:
        res["classification2"] = {"class": None, "note": f"stage-1 class {r1['classification']['class']} kept; C5-C7 recorded"}
    tt["ops"] = time.time()
    ppl_o = ctx.job["ppl_original"]["ppl"]
    res["ppl"] = {"original": ppl_o, "edited": ppl_e["ppl"], "delta_pct": 100.0 * (ppl_e["ppl"] / ppl_o - 1.0),
                  "edited_detail": ppl_e, "rule": "general_eval.py windowing: 49 x 1024 WikiText-103 test tokens, BOS + window"}
    del W1
    bad = ctx.changed_layers()
    res["restore_ok"] = not bad
    tab = ctx.meter.table()
    res["flops"] = {"per_evaluation": tab, "total": sum(v["flops"] for v in tab.values()),
                    "rule": f"2 x {M.N_PARAMS:,} x (prompt + generated tokens, unpadded)"}
    keys = list(tt)
    res["seconds"] = {k: round(tt[k] - (t0 if i == 0 else tt[keys[i - 1]]), 1) for i, k in enumerate(keys)}
    res["seconds"]["total"] = round(time.time() - t0, 1)
    res["max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["finished_at"] = C.now_kst()
    write_json_atomic(sdir / "answers.json", answers)
    np.savez_compressed(sdir / "steps.npz", step_mean_write=svec.cpu().numpy(), items_reaching_step=cnt.numpy())
    write_json_atomic(sdir / "result.json", res)
    log(f"{s['key']}: R(C5) {R['C5']:.3f} R(C6) {R['C6']:.3f} R(C7) {R['C7']:.3f} -> {res['classification2'].get('class')}; "
        f"ppl {ppl_e['ppl']:.4f} ({res['ppl']['delta_pct']:+.2f}%)")
    del svec, sums, counts
    torch.cuda.empty_cache()
    if bad:
        raise RuntimeError(f"restore check failed: {bad}")
    return res


# ---------------------------------------------------------------- one v9 session (secondary: S_gen only)

def measure_writes(ctx, stack, info, prompts, batch, rowgrp_t=None, tag="", zbuf=None):
    """install the stack (plain: weight write; gated: hooks), capture the direct-write norms (and gates) at the C1
    positions of the prompts (prompt pass) and over the WikiText positions; returns (dict of tensors, dW or None, gent)"""
    L, dev = ctx.L, ctx.nt.device
    R = ctx.H.P + ctx.H.S
    if info.get("gated"):
        gent, dW = ctx.install_gated(stack, info), None
    else:
        _, dW = ctx.install(stack, info)
        gent = None
    nbuf = torch.zeros(len(prompts), L, R, dtype=torch.float32, device=dev)
    gbuf = torch.zeros(len(prompts), L, R, dtype=torch.float32, device=dev) if gent else None
    with ctx.H.use(mode="roles_w", dW=dW, gent=gent, nbuf=nbuf, gbuf=gbuf, zbuf=zbuf):
        ctx.gen(prompts, 1, batch, f"capture_edited{tag}")
    den, gw = ctx.wiki20_w(dW, gent)
    return {"nbuf": nbuf, "gbuf": gbuf, "den": den, "gwiki": gw}, dW, gent


def sgen_of(m, P):
    num_b = m["nbuf"][:, :, P].mean(0).cpu()                       # boundary = suffix role 0
    num_r = m["nbuf"].mean(dim=(0, 2)).cpu()                       # every C1 position
    den = m["den"]
    return {"S_gen_per_layer": [rnd(x) for x in (num_b / den).tolist()], "S_gen_sum": rnd(float(num_b.sum() / den.sum())),
            "S_gen_roles_per_layer": [rnd(x) for x in (num_r / den).tolist()],
            "S_gen_roles_sum": rnd(float(num_r.sum() / den.sum())),
            "boundary_mean_norm_per_layer": [rnd(x) for x in num_b.tolist()],
            "roles_mean_norm_per_layer": [rnd(x) for x in num_r.tolist()],
            "wiki_mean_norm_per_layer": [rnd(x) for x in den.tolist()],
            "boundary_mean_norm_sum": rnd(float(num_b.sum())), "roles_mean_norm_sum": rnd(float(num_r.sum())),
            "wiki_mean_norm_sum": rnd(float(den.sum()))}


def c1_numerators(ctx, m, rowgrp, P, S, rinfo):
    """the S_gen_roles numerator split without changing it: per C1 position (named by its token) and per group
    (targets = task.target_group, controls = the other test items). nbuf = ||d_l|| [prompt, layer, position], positions
    = P prefix roles then suffix roles 0..S-1 (0 = boundary); the numerator of S_gen_roles = nbuf.mean(0, 2) summed over
    layers = the mean over positions of the per-position layer sums below"""
    nb = m["nbuf"]
    pos_ids = list(rinfo["prefix_ids"]) + list(rinfo["suffix_ids"])
    toks = ctx.tok.convert_ids_to_tokens(pos_ids)
    roles = [f"prefix{j}" for j in range(P)] + [f"suffix{j}" for j in range(S)]
    per_pos = nb.mean(0).cpu()                                     # [L, P + S]
    tot = float(per_pos.sum())

    def group(j):
        sel = nb[rowgrp == j]
        if not len(sel):
            return None
        num = sel.mean(dim=(0, 2)).cpu()
        pp = sel.mean(0).cpu()
        return {"n_prompts": int(len(sel)), "c1_numerator_per_layer": [rnd(x) for x in num.tolist()],
                "c1_numerator_sum": rnd(float(num.sum())),
                "S_gen_roles_sum": rnd(float(num.sum() / m["den"].sum())),
                "boundary_numerator_per_layer": [rnd(x) for x in pp[:, P].tolist()],
                "boundary_numerator_sum": rnd(float(pp[:, P].sum())),
                "per_position_numerator_sum": [rnd(x) for x in pp.sum(0).tolist()]}
    return {"positions": [{"index": r, "role": roles[r], "token_id": int(pos_ids[r]), "token": toks[r],
                           "numerator_per_layer": [rnd(x) for x in per_pos[:, r].tolist()],
                           "numerator_sum": rnd(float(per_pos[:, r].sum())),
                           "share_of_all_positions": rnd(float(per_pos[:, r].sum()) / tot if tot else 0.0)}
                          for r in range(P + S)],
            "targets": group(0), "controls": group(1),
            "rule": "numerator = mean ||d_l|| over the prompts (of the group) at that C1 position; the S_gen_roles numerator "
                    "(roles_mean_norm_sum) = the mean over the P + S positions of numerator_sum; share = numerator_sum / "
                    "the sum over positions; per_position_numerator_sum in the position order above"}


def layer_means(t):
    """[L] tensor -> per-layer list and the mean over layers"""
    t = t.float().cpu()
    return {"per_layer": [rnd(x, 5) for x in t.tolist()], "mean": rnd(float(t.mean()), 5)}


def process_v9(ctx, T, s, sdir):
    """one v9-family session (v9, v9lmkl: plain; v9gate: gated)"""
    t0 = time.time()
    ctx.meter = ctx.models.meter = M.Meter()
    torch.cuda.reset_peak_memory_stats()
    res = {"tool": TOOL, "version": VERSION, "variant": "1.1-mechv9g", "session": s, "kind": f"{s['list']} S_gen (secondary)",
           "device": ctx.device}
    try:
        rec, stack, info, ref = load_edit(s)
        task = T.make_task(ref, ctx.tcfg["items"])
        items = task.items("test")
    except Exception as e:                             # noqa: BLE001
        res.update(status="unreadable", reason=f"{type(e).__name__}: {e}")
        write_json_atomic(sdir / "result.json", res)
        return res
    nrec = sum(v["count"] for v in rec["test_detail"]["by_group"].values())
    recq = {x["item_id"]: x["question"] for x in (rec.get("example_outputs") or []) + (rec.get("test_target_outputs") or [])}
    reco = {x["item_id"]: x["output"] for x in (rec.get("example_outputs") or []) + (rec.get("test_target_outputs") or [])}
    ours = {it["id"]: it["prompt"] for it in items}
    qeq = sum(ours.get(k) == v for k, v in recq.items())
    res["items_check"] = {"n_ours": len(items), "n_recorded": nrec, "recorded_questions_equal": [qeq, len(recq)]}
    if len(items) != nrec or qeq != len(recq):
        res.update(status="unreadable", reason="tasks.make_task does not rebuild the recorded test items")
        write_json_atomic(sdir / "result.json", res)
        return res
    prompts, ids = [it["prompt"] for it in items], [it["id"] for it in items]
    tgt = {it["id"] for it in task.test[task.target_group]}
    rowgrp = torch.tensor([0 if i in tgt else 1 for i in ids], device=ctx.nt.device)
    batch = ctx.tcfg["eval"]["test_batch"]
    max_new = getattr(task, "max_new_tokens", None) or ctx.tcfg["eval"]["max_new_tokens"]
    tok_ids = [list(ctx.nt._prompt_ids(p)) for p in prompts]
    P, S, rinfo = M.roles_of(tok_ids)
    ctx.H.P, ctx.H.S = P, S
    ctx.H.lens = torch.tensor([len(x) for x in tok_ids], device=ctx.nt.device)
    m, dW, gent = measure_writes(ctx, stack, info, prompts, batch)
    # the edited model's greedy answers (reproduction) and, gated, the gate at the generated positions
    gsum = torch.zeros(ctx.L, 2, dtype=torch.float64, device=ctx.nt.device)
    gcnt = torch.zeros(2, dtype=torch.long, device=ctx.nt.device)
    with ctx.H.use(mode="gen_gate" if gent else None, gent=gent, gsum=gsum, gcnt=gcnt, rowgrp=rowgrp):
        texts = ctx.gen(prompts, max_new, batch, "generate_edited")
    out = dict(zip(ids, texts))
    ppl_e = ctx.ppl("ppl_edited") if "ppl_original" in ctx.job else None
    ctx.ev.set_stack([])
    restore_ok = ctx.restored()
    nll0 = ctx.nll_window0() if "nll0_original" in ctx.job else None
    res.update(status="ok" if restore_ok else "failed", install={k: v for k, v in info.items() if k != "layers"},
               roles={"P": P, "S": S, "prefix_ids": rinfo["prefix_ids"], "suffix_ids": rinfo["suffix_ids"]},
               selectivity=dict(sgen_of(m, P), rule="boundary (S_gen) or every C1 position (S_gen_roles) mean ||d_l|| over the "
                                                    "test prompts / mean ||d_l|| over the 20,480 WikiText-103 test tokens"),
               recorded_outputs_equal=[sum(out.get(k) == v for k, v in reco.items()), len(reco)],
               restore={"ok": restore_ok, "nll_window0_diff": (nll0 - ctx.job["nll0_original"]) if nll0 is not None else None},
               c1_numerators=c1_numerators(ctx, m, rowgrp, P, S, rinfo))
    if not restore_ok:
        res["reason"] = "restore check failed: a down_proj differs from the original or a gate hook is left"
    if gent:
        gb = m["gbuf"]
        sel = lambda j: gb[(rowgrp == j)]
        gm = {"c1_roles_all": layer_means(gb.mean(dim=(0, 2))), "c1_roles_targets": layer_means(sel(0).mean(dim=(0, 2))),
              "c1_roles_controls": layer_means(sel(1).mean(dim=(0, 2))), "boundary_all": layer_means(gb[:, :, P].mean(0)),
              "wikitext": layer_means(m["gwiki"])}
        cnt = gcnt.cpu()
        for j, nm in ((0, "generated_targets"), (1, "generated_controls")):
            gm[nm] = layer_means(gsum[:, j].cpu() / max(int(cnt[j]), 1)) if int(cnt[j]) else None
        gm["generated_all"] = layer_means(gsum.sum(1).cpu() / max(int(cnt.sum()), 1)) if int(cnt.sum()) else None
        gm["generated_positions"] = {"targets": int(cnt[0]), "controls": int(cnt[1])}
        gm["rule"] = ("gate g_l = sigmoid(k_l . x + b_l) on the down_proj input of the edited model; C1 = boundary + fixed-"
                      "format roles of the test prompts (prompt pass); generated = the greedy answers' positions until the "
                      "first end token; wikitext = the S_gen denominator's positions (BOS left out)")
        res["gate_means"] = gm
    if ppl_e is not None:
        ppl_o = ctx.job["ppl_original"]["ppl"]
        res["ppl"] = {"original": ppl_o, "edited": ppl_e["ppl"], "delta_pct": 100.0 * (ppl_e["ppl"] / ppl_o - 1.0),
                      "edited_detail": ppl_e, "rule": "general_eval.py windowing: 49 x 1024 WikiText-103 test tokens"}
    res.update(flops={"per_evaluation": ctx.meter.table()}, seconds=round(time.time() - t0, 1),
               max_memory_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    write_json_atomic(sdir / "result.json", res)
    cn = res["c1_numerators"]
    log(f"{s['key']}: S_gen {res['selectivity']['S_gen_sum']}, S_gen_roles {res['selectivity']['S_gen_roles_sum']}"
        f", N_task targets {(cn['targets'] or {}).get('c1_numerator_sum')} controls {(cn['controls'] or {}).get('c1_numerator_sum')}"
        + (f", ppl {res['ppl']['edited']:.4f} ({res['ppl']['delta_pct']:+.2f}%)" if res.get("ppl") else "")
        + (f", gate C1 {res['gate_means']['c1_roles_all']['mean']} gen {(res['gate_means']['generated_all'] or {}).get('mean')}"
           f" wiki {res['gate_means']['wikitext']['mean']}" if gent else "")
        + f", outputs equal {res['recorded_outputs_equal']}, restore {res['restore']}")
    del m, dW, gent
    torch.cuda.empty_cache()
    if not restore_ok:
        raise RuntimeError(f"restore check failed: {res['restore']}")
    if res["restore"]["nll_window0_diff"] not in (None, 0.0):
        log(f"WARNING {s['key']}: window-0 NLL after restore differs by {res['restore']['nll_window0_diff']!r}")
    return res


def selftest(ctx, T, s, run_dir):
    """on one v9gate session, the same S_gen measurement (definitions unchanged) for: the edit as stored; b = +50; k = 0,
    b = +50 (gate exactly 1 at every position); the plain weight path (u, v, scale); k = 0, b = 0 (gate 0.5). Checks:
    k = 0, b = +50 vs plain within the bf16 rounding of W1 (<= 1 %); k = 0, b = 0 exactly half of k = 0, b = +50 at layer
    0; and where b = +50 leaves sigma below 0.99 (stored k): the (layer, C1 position) cells, the stored k . x + b minima,
    and the share of the plain - b50 difference of the C1 numerator that those cells carry"""
    import copy
    rec, stack, info, ref = load_edit(s)
    if not info.get("gated"):
        raise SystemExit("stop: --selftest needs a v9gate session")
    task = T.make_task(ref, ctx.tcfg["items"])
    prompts = [it["prompt"] for it in task.items("test")]
    batch = ctx.tcfg["eval"]["test_batch"]
    tok_ids = [list(ctx.nt._prompt_ids(p)) for p in prompts]
    P, S, rinfo = M.roles_of(tok_ids)
    R = P + S
    ctx.H.P, ctx.H.S = P, S
    ctx.H.lens = torch.tensor([len(x) for x in tok_ids], device=ctx.nt.device)
    pos_ids = list(rinfo["prefix_ids"]) + list(rinfo["suffix_ids"])
    pos_names = [f"{nm}:{tk}" for nm, tk in zip([f"prefix{j}" for j in range(P)] + [f"suffix{j}" for j in range(S)],
                                                 ctx.tok.convert_ids_to_tokens(pos_ids))]

    def variant(fn):
        st = copy.deepcopy(stack)
        for edits, _ in st:
            for e in edits:
                fn(e)
        return st
    plain = [([{k: e[k] for k in ("layer", "u", "v")} for e in edits], sc) for edits, sc in stack]
    pinfo = dict(info, gated=False)
    zero_k = lambda e: e.__setitem__("k", torch.zeros_like(e["k"]))
    out = {}
    for name, st, inf in (("stored", stack, info), ("b50", variant(lambda e: e.__setitem__("b", torch.tensor(50.0))), info),
                          ("k0b50", variant(lambda e: (zero_k(e), e.__setitem__("b", torch.tensor(50.0)))), info),
                          ("plain_weight_path", plain, pinfo),
                          ("k0b0", variant(lambda e: (zero_k(e), e.__setitem__("b", torch.tensor(0.0)))), info)):
        zb = torch.full((len(prompts), ctx.L, R), float("nan"), device=ctx.nt.device) if inf.get("gated") else None
        m, dW, gent = measure_writes(ctx, st, inf, prompts, batch, tag=f"_{name}", zbuf=zb)
        ctx.ev.set_stack([])
        out[name] = {"sgen": sgen_of(m, P), "layer0_boundary_norms": m["nbuf"][:, 0, P].cpu(),
                     "per_cell": m["nbuf"].mean(0).cpu().double(),                 # [L, R] C1 numerator cells
                     "gate_boundary_mean": float(m["gbuf"][:, :, P].mean()) if m["gbuf"] is not None else None,
                     "gate_c1_min": float(m["gbuf"].min()) if m["gbuf"] is not None else None,
                     "z": zb.cpu() if zb is not None else None, "restored": ctx.restored()}
        del m, dW, gent
    rel = lambda a, b: abs(a - b) / max(abs(b), 1e-30)
    fields = ("S_gen_sum", "S_gen_roles_sum", "boundary_mean_norm_sum", "roles_mean_norm_sum", "wiki_mean_norm_sum")
    cmp = lambda a, b: {f: {"gated": out[a]["sgen"][f], "plain": out[b]["sgen"][f],
                            "rel_diff": rnd(rel(out[a]["sgen"][f], out[b]["sgen"][f]), 8)} for f in fields}
    k0 = cmp("k0b50", "plain_weight_path")
    k0_ok = all(v["rel_diff"] <= 0.01 for v in k0.values())
    ratio = (out["k0b0"]["layer0_boundary_norms"] / out["k0b50"]["layer0_boundary_norms"]).double()
    # where b = +50 does not open the stored gate
    z_st, z50 = out["stored"]["z"], out["b50"]["z"]                                 # [N, L, R]
    g50 = torch.sigmoid(z50)
    low = g50 < 0.99
    cells = low.any(0)                                                             # [L, R]
    zmin = z_st.amin(0)                                                            # [L, R]
    diff = out["plain_weight_path"]["per_cell"] - out["b50"]["per_cell"]            # [L, R]; / R = the numerator's share
    tot, inc = float(diff.sum()) / R, float(diff[cells].sum()) / R
    cell_list = [{"layer": int(l), "position": int(r), "name": pos_names[r], "prompts_below_0.99": int(low[:, l, r].sum()),
                  "n_prompts": int(low.shape[0]), "sigma_b50_min": rnd(float(g50[:, l, r].min()), 8),
                  "z_b50_min": rnd(float(z50[:, l, r].min()), 4), "z_stored_min": rnd(float(zmin[l, r]), 4),
                  "numerator_plain": rnd(float(out["plain_weight_path"]["per_cell"][l, r])),
                  "numerator_b50": rnd(float(out["b50"]["per_cell"][l, r]))}
                 for l, r in cells.nonzero().tolist()]
    rep_ = {"session": s["key"], "positions": pos_names,
            "k0b50_vs_plain": k0, "k0b50_vs_plain_within_1pct": k0_ok,
            "k0b50_gate_c1_min": out["k0b50"]["gate_c1_min"],
            "k0b50_gate_exactly_one": bool((torch.sigmoid(out["k0b50"]["z"]) == 1.0).all()),
            "b50_vs_plain": cmp("b50", "plain_weight_path"),
            "b50_gate_boundary_mean": out["b50"]["gate_boundary_mean"], "b50_gate_c1_min": out["b50"]["gate_c1_min"],
            "k0b0_over_k0b50_layer0_boundary": {"min": float(ratio.min()), "max": float(ratio.max()),
                                                "exactly_half": bool((ratio == 0.5).all())},
            "k0b0_gate_boundary_mean": out["k0b0"]["gate_boundary_mean"],
            "k0b0_over_k0b50_roles_norm_sum": rnd(out["k0b0"]["sgen"]["roles_mean_norm_sum"]
                                                  / out["k0b50"]["sgen"]["roles_mean_norm_sum"], 6),
            "stored_preactivation": {"rule": "k . x + b of the stored gate at the C1 positions (edited model as stored), "
                                             "min over the test prompts, [layer][position]",
                                     "min_per_layer_position": [[rnd(x, 4) for x in row] for row in zmin.tolist()],
                                     "min_per_position": [rnd(x, 4) for x in zmin.amin(0).tolist()],
                                     "min_per_layer": [rnd(x, 4) for x in zmin.amin(1).tolist()]},
            "b50_sigma_below_0.99": {"n_cells": len(cell_list), "n_cells_total": int(cells.numel()), "cells": cell_list,
                                     "per_position_cells": {pos_names[r]: int(cells[:, r].sum()) for r in range(R)}},
            "plain_minus_b50_roles_numerator": {
                "total": rnd(tot), "in_cells_below_0.99": rnd(inc), "elsewhere": rnd(tot - inc),
                "share_in_cells": rnd(inc / tot, 6) if tot else None,
                "check_total_equals_sgen_difference": rnd(out["plain_weight_path"]["sgen"]["roles_mean_norm_sum"]
                                                          - out["b50"]["sgen"]["roles_mean_norm_sum"]),
                "rule": "per cell (layer, C1 position) mean ||d|| over the prompts, plain - b50, summed and divided by the "
                        "P + S positions (= the roles_mean_norm_sum difference); elsewhere = cells where sigma >= 0.99 for "
                        "every prompt (their x can still differ downstream)"},
            "stored": out["stored"]["sgen"], "restored_after_each": {k: v["restored"] for k, v in out.items()},
            "rule": "k = 0, b = +50: sigmoid(50) = 1 in float32 at every position, so the gated write equals scale u (v . x) "
                    "and differs from the plain path only by the bf16 rounding of W1 (pass: every field within 1 %); b = +50 "
                    "with the stored k opens the gate only where k . x > -50 + logit(0.99); k = 0, b = 0: sigmoid = 0.5, so "
                    "at layer 0 (same x) the write is exactly half of k = 0, b = +50"}
    write_json_atomic(run_dir / "selftest.json", rep_)
    log(f"selftest: k0b50 vs plain within 1% {k0_ok} ({json.dumps({f: v['rel_diff'] for f, v in k0.items()})}); "
        f"b50 cells below 0.99: {len(cell_list)} / {int(cells.numel())}, share of the plain - b50 numerator in them "
        f"{rep_['plain_minus_b50_roles_numerator']['share_in_cells']}; k0b0 exactly half {rep_['k0b0_over_k0b50_layer0_boundary']['exactly_half']}")
    return rep_


# ---------------------------------------------------------------- toy test (CPU)

def toytest():
    """CPU only: the direct-write expression vs v9gate_install.gated_hook, exactness at b = +50 and k = 0, b = 0, and
    install / restore on a small stand-in target"""
    import torch as t
    import v9gate_install as VG
    g = t.Generator().manual_seed(20261204)
    x = t.randn(3, 5, 64, generator=g)
    u, v, k = t.randn(32, generator=g), t.randn(64, generator=g), t.randn(64, generator=g)
    b, scale = t.tensor(-0.3), 4.0
    out0 = t.zeros(3, 5, 32)
    ref = VG.gated_hook([(scale, u, v, k, b)])(None, (x,), out0)
    H = type("H", (), {})()
    H.dW, H.gent = None, {0: [(scale, u, v, k, b)]}
    w, gate = Hooks2._write(H, 0, x)
    res = {"write_equals_hook_term": bool(t.equal(w, ref)), "max_abs": float((w - ref).abs().max())}
    H.gent = {0: [(scale, u, v, k, t.tensor(50.0))]}
    w50, g50 = Hooks2._write(H, 0, x)
    plain = scale * ((x @ v)[..., None] * u)
    res.update(b50_gate_all_one=bool((g50 == 1.0).all()), b50_equals_plain_rank1=bool(t.equal(w50, plain)))
    H.gent = {0: [(scale, u, v, t.zeros(64), t.tensor(0.0))]}
    w0, g0 = Hooks2._write(H, 0, x)
    res.update(k0b0_gate_all_half=bool((g0 == 0.5).all()), k0b0_exactly_half_of_b50=bool(t.equal(w0, 0.5 * w50)))

    class NT:
        def invalidate_cache(self):
            pass

    class Target:                                       # EvalTarget's set_stack (weight writes in bf16) on 2 Linear layers
        def __init__(self):
            gg = t.Generator().manual_seed(1)
            self.down = [t.nn.Linear(64, 32, bias=False).to(t.bfloat16) for _ in range(2)]
            for m_ in self.down:
                m_.weight.data.copy_(t.randn(32, 64, generator=gg).to(t.bfloat16))
            self.W0 = [m_.weight.detach().clone() for m_ in self.down]
            self.nt = NT()

        def set_stack(self, stack):
            with t.no_grad():
                for m_, w0 in zip(self.down, self.W0):
                    m_.weight.data.copy_(w0)
                for edits, sc in stack:
                    for e in edits:
                        W = self.down[e["layer"]].weight
                        W.data.copy_((W.data.float() + sc * t.outer(t.as_tensor(e["u"]).float(), t.as_tensor(e["v"]).float())).to(t.bfloat16))
    tg = Target()
    VG.make_gate_aware(tg, tg.down, "ev")
    xb = x.to(t.bfloat16)
    before = [m_(xb) for m_ in tg.down]
    tg.set_stack([([{"layer": 1, "u": u, "v": v, "k": k, "b": b}], scale)])
    during = tg.down[1](xb)
    res.update(gated_install_hooks=sorted(tg._gate_layers), gated_install_weights_unchanged=all(
        t.equal(m_.weight, w0) for m_, w0 in zip(tg.down, tg.W0)), gated_install_changes_output=not t.equal(during, before[1]),
        gated_install_output_equals_formula=bool(t.equal(during, before[1] + Hooks2._write(
            type("H", (), {"dW": None, "gent": {1: [(scale, u, v, k, b)]}})(), 1, xb)[0].to(t.bfloat16))))
    tg.set_stack([])
    after = [m_(xb) for m_ in tg.down]
    res.update(restore_no_hooks=not tg._gate_layers and not tg._gate_handles,
               restore_weights_equal=all(t.equal(m_.weight, w0) for m_, w0 in zip(tg.down, tg.W0)),
               restore_outputs_equal=all(t.equal(a_, b_) for a_, b_ in zip(after, before)))
    tg.set_stack([([{"layer": 0, "u": u, "v": v}], scale)])          # a plain edit: weight write, no hook
    res.update(plain_install_no_hooks=not tg._gate_layers, plain_install_changed_weight=not t.equal(tg.down[0].weight, tg.W0[0]))
    tg.set_stack([])
    res.update(plain_restore_weights_equal=all(t.equal(m_.weight, w0) for m_, w0 in zip(tg.down, tg.W0)))
    # roles_w with the selftest's zbuf: sigmoid(z) equals the recorded gate exactly (z = _write's k . x + b, same x)
    class FH(Hooks2):
        def __init__(self):
            pass
    h = FH()
    h.mode, h.dW, h.gent, h.P, h.S, h.rows, h.step, h.alive = "roles_w", None, {0: [(scale, u, v, k, b)]}, 1, 2, slice(0, 3), 0, None
    h.lens = t.tensor([5, 4, 3])
    h.nbuf, h.gbuf, h.zbuf = t.zeros(3, 1, 3), t.zeros(3, 1, 3), t.full((3, 1, 3), float("nan"))
    FH._down_hook(h, 0)(None, (x,), t.zeros(3, 5, 32))
    xs = x.gather(1, h.role_pos(5)[..., None].expand(-1, -1, 64))
    res.update(selftest_z_sigmoid_equals_gate=bool(t.equal(t.sigmoid(h.zbuf), h.gbuf)),
               selftest_z_equals_formula=bool(t.equal(h.zbuf[:, 0], xs @ k + b)),
               selftest_norms_equal_write=bool(t.equal(h.nbuf[:, 0], Hooks2._write(h, 0, xs)[0].norm(dim=-1))))
    # the S_gen_roles numerator split (c1_numerators) adds back to sgen_of's numerator
    nb, den = t.rand(6, 4, 3, generator=g), t.rand(4, generator=g) + 0.5
    mm, rg = {"nbuf": nb, "den": den}, t.tensor([0, 0, 1, 1, 1, 0])
    fake = type("X", (), {"tok": type("T", (), {"convert_ids_to_tokens": staticmethod(lambda q: [f"t{i}" for i in q])})()})()
    cn, sg = c1_numerators(fake, mm, rg, 1, 2, {"prefix_ids": [7], "suffix_ids": [9, 8]}), sgen_of(mm, 1)
    pos_mean = sum(x["numerator_sum"] for x in cn["positions"]) / 3
    res.update(c1_split_positions_mean_equals_roles_sum=abs(pos_mean - sg["roles_mean_norm_sum"]) < 1e-5,
               c1_split_groups_weighted_equal_all=abs((3 * cn["targets"]["c1_numerator_sum"] + 3 * cn["controls"]
                                                       ["c1_numerator_sum"]) / 6 - sg["roles_mean_norm_sum"]) < 1e-5,
               c1_split_boundary_is_suffix0=cn["positions"][1]["role"] == "suffix0" and cn["positions"][1]["token_id"] == 9
               and abs(cn["positions"][1]["numerator_sum"] - sg["boundary_mean_norm_sum"]) < 1e-5)
    res["all_ok"] = all(v_ for k_, v_ in res.items() if isinstance(v_, bool))
    print(json.dumps(res, indent=1))
    return 0 if res["all_ok"] else 1


# ---------------------------------------------------------------- aggregate (CPU)

def aggregate(out_dir, stage2_runs, v9_run, geneval_dir):
    from scipy.stats import spearmanr
    rows = []
    for run in stage2_runs:
        for f in sorted((C.V / "runs" / run / "sessions").glob("*/result.json")):
            r = C.read_json(f)
            if r and r.get("ppl"):
                rows.append({"key": r["session"]["key"], "list": r["session"]["list"], "who": r["session"]["who"],
                             "task": r["session"]["task"], "S_gen": r["stage1"]["S_gen_sum"], "dppl": r["ppl"]["delta_pct"],
                             "ppl_original": r["ppl"]["original"], "class1": r["stage1"]["class"],
                             "class2": r["classification2"].get("class"), "R": r["R"],
                             "reproduced": r["reproduction"]["passed"]})
    x, y = [r["S_gen"] for r in rows], [r["dppl"] for r in rows]
    rho, p = spearmanr(x, y, alternative="less") if len(rows) > 2 else (None, None)
    by = {}
    for r in rows:
        by.setdefault(r["who"], []).append(r["dppl"])
    summ = {"n": len(rows), "n_reproduced": sum(r["reproduced"] for r in rows),
            "primary": {"spearman_rho": rnd(rho), "p_one_sided_less": rnd(p, 8),
                        "passed": bool(rho is not None and rho < 0 and p < 0.05),
                        "rule": "79 sessions: Spearman ρ(S_gen, Δppl%) < 0 and one-sided p < 0.05 (scipy spearmanr, "
                                "alternative='less')"},
            "share_dppl_over_2pct": rnd(sum(v > 2.0 for v in y) / len(y)) if y else None,
            "median_dppl_by_who": {k: rnd(float(np.median(v))) for k, v in sorted(by.items())},
            "n_by_who": {k: len(v) for k, v in sorted(by.items())},
            "class2_counts": dict(Counter(r["class2"] for r in rows if r["class1"] == "multi_position_circuit")),
            "rows": rows}
    if v9_run:
        v = []
        for f in sorted((C.V / "runs" / v9_run / "sessions").glob("*/result.json")):
            r = C.read_json(f)
            if not r:
                continue
            ge = None
            if geneval_dir:
                g = Path(geneval_dir) / r["session"]["key"] / "general_eval.json"
                gj = C.read_json(g) if g.exists() else None
                ge = gj["diff_vs_base"]["ppl_pct"] if gj else None
            v.append({"key": r["session"]["key"], "status": r.get("status"), "reason": r.get("reason"),
                      "S_gen": (r.get("selectivity") or {}).get("S_gen_sum"), "geneval_dppl": ge})
        ok = [t for t in v if t["status"] == "ok" and t["S_gen"] is not None and t["geneval_dppl"] is not None]
        if len(ok) > 2:
            rv, pv = spearmanr([t["S_gen"] for t in ok], [t["geneval_dppl"] for t in ok])
        else:
            rv, pv = None, None
        summ["secondary_v9"] = {"n": len(v), "n_used": len(ok), "spearman_rho": rnd(rv), "p_two_sided": rnd(pv, 8),
                                "note": "GENEVAL Δppl% was measured on penguin GB10 (its own base 19.011); S_gen on cs103",
                                "rows": v}
    write_json_atomic(Path(out_dir) / "aggregate.json", summ)
    log(f"aggregate: n {summ['n']}, ρ {summ['primary']['spearman_rho']}, p {summ['primary']['p_one_sided_less']}, "
        f"passed {summ['primary']['passed']}; secondary {(summ.get('secondary_v9') or {}).get('spearman_rho')}")
    return summ


# ---------------------------------------------------------------- dry run, main

def dry_run(rows, tcfg, s1):
    import types
    import tasks as T
    from transformers import AutoTokenizer
    fake = types.SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(C.target_snapshot()))
    out, bad = [], []
    for s in rows:
        try:
            if s["list"] in V9_FAMILY:
                rec, stack, info, ref = load_edit(s)
            else:
                rec, pairs, stack, info, ref = M.load_session(s)
            task = T.make_task(ref, tcfg["items"])
            items = task.items("test")
            row = {"key": s["key"], "list": s["list"], "who": s["who"], "n_test": len(items), "npz_unused_keys": info["unused_keys"],
                   "stack": info["n_stack"],
                   "max_new": getattr(task, "max_new_tokens", None) or tcfg["eval"]["max_new_tokens"]}
            if s["list"] in V9_FAMILY:
                nrec = sum(v["count"] for v in rec["test_detail"]["by_group"].values())
                recq = {x["item_id"]: x["question"] for x in (rec.get("example_outputs") or []) + (rec.get("test_target_outputs") or [])}
                ours = {it["id"]: it["prompt"] for it in items}
                P, S, _ = M.roles_of([C._prompt_ids_v5(fake, it["prompt"]) for it in items])
                nl = sorted({l for ls in info["layers"] for l in ls})
                row.update(n_recorded=nrec, questions_equal=[sum(ours.get(k) == v for k, v in recq.items()), len(recq)],
                           gated=info["gated"], scales=info["scales"], n_layers=len(nl), roles=[P, S],
                           n_targets=len(task.test[task.target_group]),
                           ok=len(items) == nrec and all(ours.get(k) == v for k, v in recq.items()) and len(nl) == 34
                           and info["gated"] == (s["list"] == "v9gate") and not info["unused_keys"])
            else:
                d = s1.get(s["key"])
                r1 = C.read_json(d / "result.json") if d else None
                a1 = C.read_json(d / "answers.json") if d else None
                P, S, _ = M.roles_of([C._prompt_ids_v5(fake, it["prompt"]) for it in items])
                with np.load(d / "vectors.npz") as z:
                    shp = list(z["w_roles"].shape)
                row.update(stage1=relpath(d), stage1_class=r1["classification"]["class"],
                           ids_equal=list(a1["base"]) == [it["id"] for it in items], has_C1="C1" in a1,
                           roles=[P, S], roles_stage1=[r1["roles"]["P"], r1["roles"]["S"]], w_roles_shape=shp,
                           npz_same=info["npz_sha256"] == r1["install"]["npz_sha256"])
                row["ok"] = (row["ids_equal"] and row["has_C1"] and row["roles"] == row["roles_stage1"] and row["npz_same"]
                             and shp == [34, P + S, 2560] and r1["gate"]["passed"])
            out.append(row)
            if not row["ok"]:
                bad.append(s["key"])
        except Exception as e:                         # noqa: BLE001
            bad.append(s["key"])
            out.append({"key": s["key"], "error": f"{type(e).__name__}: {e}"})
    return out, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--list", choices=("B", "ref", "v9", "v9lmkl", "v9gate"), default=None)
    ap.add_argument("--selftest", action="store_true", help="v9gate: b = +50 / plain path / k = 0, b = 0 checks first")
    ap.add_argument("--toytest", action="store_true", help="CPU only: the gated-write and install / restore checks")
    ap.add_argument("--allow-partial", action="store_true", help="--dry-run only: a v9-family list with fewer than 19")
    ap.add_argument("--group", default=None)
    ap.add_argument("--sessions", default=None)
    ap.add_argument("--stage1-runs", default=",".join(STAGE1_RUNS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--stage2-runs", default=None)
    ap.add_argument("--v9-run", default=None)
    ap.add_argument("--geneval-dir", default=None)
    ap.add_argument("--v9-ppl", action="store_true", help="v9 sessions: also the WikiText-103 perplexity (experiment B)")
    args = ap.parse_args([a for a in sys.argv[1:] if a != "--"])
    global ALLOW_PARTIAL
    if args.toytest:
        return toytest()
    if args.allow_partial and not args.dry_run:
        ap.error("--allow-partial is for --dry-run only")
    ALLOW_PARTIAL = bool(args.allow_partial)
    out_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or "")
    if args.aggregate:
        if not (args.run_dir or os.environ.get("RUN_DIR")) or not args.stage2_runs:
            ap.error("--aggregate needs --run-dir and --stage2-runs")
        out_dir.mkdir(parents=True, exist_ok=True)
        aggregate(out_dir, [x for x in args.stage2_runs.split(",") if x], args.v9_run, args.geneval_dir)
        return 0
    if bool(args.list) == bool(args.sessions):
        ap.error("give exactly one of --list and --sessions")
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    rows = select(args)
    if args.limit is not None:
        rows = rows[:max(0, args.limit)]
    s1 = stage1_dirs([x for x in args.stage1_runs.split(",") if x])
    missing = [s["key"] for s in rows if s["list"] not in V9_FAMILY and s["key"] not in s1]
    if missing:
        sys.exit(f"refused: no stage-1 result for {missing}")
    if args.dry_run:
        out, bad = dry_run(rows, tcfg, s1)
        print(json.dumps({"dry_run": True, "n": len(rows), "by_list": dict(Counter(s["list"] for s in rows)), "bad": bad,
                          "sessions": out, "memory_plan_gib": {"target_bf16": 8.6, "down_proj_original_copy": 1.78,
                          "edited_down_proj": 1.78, "edit_difference_float32": 3.56, "step_sums_max": 0.09,
                          "c7_random_steps_cpu": 0.44, "ppl_logits": 1.1, "cap": M.MEMORY_CAP_GIB}},
                         ensure_ascii=False, indent=1))
        return 1 if bad else 0
    if not (args.run_dir or os.environ.get("RUN_DIR")):
        sys.exit("refused: --run-dir is required outside run.py")
    out_dir = (C.ROOT / out_dir).resolve() if not out_dir.is_absolute() else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    done = [s for s in rows if (out_dir / "sessions" / s["key"] / "result.json").exists()
            and (C.read_json(out_dir / "sessions" / s["key"] / "result.json") or {}).get("status") != "failed"]
    if done and not resume:
        sys.exit(f"refused: {len(done)} sessions already have result.json in {out_dir}; use --resume")
    todo = [s for s in rows if s not in done]
    log(f"{len(rows)} sessions ({dict(Counter(s['list'] for s in rows))}); {len(done)} done, {len(todo)} to measure; smoke {smoke}")
    import tasks as T
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out_dir / "progress.json")
    M.memory_guard()
    prog.update(stage="load", n=len(rows), k=len(done), errors=0, last_progress_at=C.now_kst())
    torch.set_grad_enabled(False)
    has_t = any(s["list"] not in V9_FAMILY for s in rows)
    if args.selftest and not any(s["list"] == "v9gate" for s in rows):
        sys.exit("refused: --selftest needs a v9gate session in the call")
    ctx = Ctx2(prog, tcfg, do_ppl=True, do_wiki20=any(s["list"] in V9_FAMILY for s in rows))
    if ctx.changed_layers():
        raise SystemExit("the evaluation target does not start from the original weights")
    if has_t or args.v9_ppl:                      # experiment B check 5: --v9-ppl measures the v9 edits' perplexity too
        ctx.job["ppl_original"] = ctx.ppl("ppl_original")
        ctx.job["ppl_original"]["matches_geneval_cs103"] = ctx.job["ppl_original"]["ppl"] == GENEVAL_CS103_BASE_PPL
        ctx.job["ppl_original"]["diff_vs_geneval_cs103"] = ctx.job["ppl_original"]["ppl"] - GENEVAL_CS103_BASE_PPL
        ctx.job["ppl_original_flops"] = ctx.meter.table().get("ppl_original")
        ctx.job["ppl_original"]["data"] = ctx.ppl_prov
        log(f"original ppl {ctx.job['ppl_original']['ppl']!r} (cs103 GENEVAL base {GENEVAL_CS103_BASE_PPL!r}, "
            f"equal {ctx.job['ppl_original']['matches_geneval_cs103']})")
    ctx.job["nll0_original"] = ctx.nll_window0()       # the restore check of the v9-family sessions
    log(f"original NLL of WikiText window 0: {ctx.job['nll0_original']!r}")
    if args.selftest and not (out_dir / "selftest.json").exists():
        selftest(ctx, T, next(s for s in rows if s["list"] == "v9gate"), out_dir)
        if not ctx.restored():
            raise SystemExit("stop: the selftest left an edit installed")
    errors, code = 0, 0
    for i, s in enumerate(todo):
        prog.update(stage=s["key"], k=len(done) + i, last_progress_at=C.now_kst())
        sdir = out_dir / "sessions" / s["key"]
        sdir.mkdir(parents=True, exist_ok=True)
        try:
            r = process_v9(ctx, T, s, sdir) if s["list"] in V9_FAMILY else process_t(ctx, T, s, s1[s["key"]], sdir)
            (sdir / "error.json").unlink(missing_ok=True)
            log(f"{s['key']} done in {r['seconds']['total'] if isinstance(r.get('seconds'), dict) else r.get('seconds')} s, "
                f"max_memory_allocated {r.get('max_memory_allocated_gib')} GiB")
        except Exception as e:                         # noqa: BLE001
            errors += 1
            tb = traceback.format_exc()
            log(f"{s['key']} FAILED: {type(e).__name__}: {e}\n{tb[-3000:]}")
            write_json_atomic(sdir / "error.json", {"session": s["key"], "error": f"{type(e).__name__}: {e}",
                                                    "traceback": tb[-6000:], "at": C.now_kst()})
            if not ctx.restored():
                ctx.ev.set_stack([])
                if not ctx.restored():
                    log("the original weights could not be restored: stopping (exit 2)")
                    code = 2
                    break
        prog.update(k=len(done) + i + 1, errors=errors, last_progress_at=C.now_kst())
    rows_out = []
    for s in rows:
        r = C.read_json(out_dir / "sessions" / s["key"] / "result.json")
        if not r:
            rows_out.append({"key": s["key"], "status": "error"})
        elif s["list"] in V9_FAMILY:
            gm, sl, cn = r.get("gate_means") or {}, r.get("selectivity") or {}, r.get("c1_numerators") or {}
            rows_out.append({"key": s["key"], "list": s["list"], "task": s["task"], "status": r.get("status"),
                             "reason": r.get("reason"), "S_gen_sum": sl.get("S_gen_sum"),
                             "S_gen_roles_sum": sl.get("S_gen_roles_sum"),
                             "N_task": sl.get("roles_mean_norm_sum"), "N_gen": sl.get("wiki_mean_norm_sum"),
                             "N_task_targets": (cn.get("targets") or {}).get("c1_numerator_sum"),
                             "N_task_controls": (cn.get("controls") or {}).get("c1_numerator_sum"),
                             "scales": (r.get("install") or {}).get("scales"),
                             "dppl_pct": (r.get("ppl") or {}).get("delta_pct"),
                             "gate_mean_c1": (gm.get("c1_roles_all") or {}).get("mean"),
                             "gate_mean_generated": (gm.get("generated_all") or {}).get("mean"),
                             "gate_mean_wikitext": (gm.get("wikitext") or {}).get("mean"),
                             "recorded_outputs_equal": r.get("recorded_outputs_equal"), "restore": r.get("restore"),
                             "seconds": r.get("seconds"), "max_memory_allocated_gib": r.get("max_memory_allocated_gib")})
        else:
            rows_out.append({"key": s["key"], "list": s["list"], "who": s["who"], "task": s["task"],
                             "reproduced": r["reproduction"]["passed"], "stage1_class": r["stage1"]["class"],
                             "R": r["R"], "class2": r["classification2"].get("class"),
                             "matched2": r["classification2"].get("matched"), "dppl_pct": r["ppl"]["delta_pct"],
                             "S_gen_sum": r["stage1"]["S_gen_sum"], "flops": r["flops"]["total"],
                             "seconds": r["seconds"]["total"], "max_memory_allocated_gib": r["max_memory_allocated_gib"]})
    summary = {"tool": TOOL, "version": VERSION, "smoke": smoke, "n": len(rows), "errors": errors,
               "class2_counts": dict(Counter(x.get("class2") for x in rows_out if x.get("stage1_class") == "multi_position_circuit")),
               "reproduced": sum(bool(x.get("reproduced")) for x in rows_out if x.get("list") not in V9_FAMILY),
               "nll0_original": ctx.job.get("nll0_original"),
               "ppl_original": ctx.job.get("ppl_original"), "job_flops": {"ppl_original": ctx.job.get("ppl_original_flops")},
               "rows": rows_out, "stage1_runs": args.stage1_runs,
               "progress_peak": {k: prog.state.get(k) for k in ("max_memory_allocated_gib", "max_memory_reserved_gib",
                                                                "max_host_rss_gib")},
               "finished_at": C.now_kst()}
    write_json_atomic(out_dir / "result.json", summary)
    prog.update(stage="done" if code == 0 else "stopped", k=len(rows), errors=errors, last_progress_at=C.now_kst())
    log(f"done: reproduced {summary['reproduced']}, class2 {summary['class2_counts']}, errors {errors}")
    return code or (1 if errors else 0)


if __name__ == "__main__":
    sys.exit(main())
