#!/usr/bin/env python3
"""1.1 CONS check (ledger kind check; no test item read): the first CONSOLIDATION -- one low-rank update per layer that
holds N stored single-rule v9 edits at once, made by self-distillation from the single-rule experts, and graded exactly as
stack_check grades a stack.

Why. stack_check (run 1.1_STACK_check9, commit 8b2eabb, 12-03 00:05) installed 8 stored single-rule v9 edits together: the
mean retention of each rule's dev reward fell to 0.38 at N = 8 (both orders, 8 of 8 rules under 0.9; targets erased while
the general controls kept 0.91 vs 0.99 solo). The design note (records/results/2026-12-02_잠_통합_설계.md, section 4) reads
retention < 0.8 as "build the consolidation". This tool is its smallest form: no new rule data, no editor, no question
generation; only what the stored sessions already hold.

Method ("self-distillation from single-rule experts").
  expert i     the original model with ONLY rule i's stored edit(s) installed at the recorded strength (edits.npz, installed
               as stack_check's solo evaluation installs them).
  rule data    rule i's training questions = the questions its installed edit was trained on: the "examples" argument of the
               write_edit call that returned the installed edit_id (result.json tool_calls[]; detail.examples holds the same
               list), or the session's pool u questions (Session.q_u) when that call had none. Stripped, duplicates removed in
               write_tool.question_key form, at most --per-rule drawn per rule (seeded by the session id). Teacher answers are
               not in the record (result.json keeps the questions, the controls and a few answer heads only), so expert i
               answers each question greedily here (float32 build model, --answer-tokens, write_tool.answer_target with
               opt.keep_end: a self-stopped answer keeps its end token) and the target is expert i's full next-token
               distribution at every answer position (teacher forcing), kept as its --topk largest log-probabilities plus
               the log of the remaining mass (one "tail" bin).
  controls     every included rule's write_edit "controls" (as sent; 32 per v9 session) and --pool-controls questions drawn
               from the sessions' pool v questions (Session.q_v, the KL negatives every v9 edit was trained against). Target:
               the ORIGINAL model's distribution along its own greedy answer (--control-tokens, default opt.neg_answer_tokens).
  never used   a question equal (question_key form) to a dev or test item of any included task, any group, is dropped and
               counted; a control equal to a training question of any rule is dropped (the rule wins).
  student      the original weights + one trainable low-rank update per layer on down_proj: out += B_l (A_l h) with
               A_l [r, d_mlp] ~ randn / sqrt(d_mlp), B_l [d_model, r] = 0 (write_tool.train_rank1's hook at rank r = --rank),
               on the float32 build model as train_rank1 trains. Loss per step = mean over the step's rule sequences of
               KL(expert || student) (each sequence: mean over its answer rows; --per-rule-step questions of EVERY included
               rule each step, so every rule weighs the same) + --lam x the same mean for --ctrl-batch control sequences
               against the original model. The KL is the exact KL of the top-k + tail coarsening (k + 1 bins; a lower
               bound of the full-vocabulary KL). AdamW (--lr, --wd), --steps, gradient accumulation over micro-batches of
               --micro sequences (one right-padded forward each, logits only at the answer rows).
  install      the learned dW_l = B_l A_l is added to the bfloat16 evaluation target's down_proj in ONE rounding (W + dW ->
               bfloat16; EvalTarget.set_stack rounds every stacked rank-1 addition the same way), strength 1: the student
               already imitates each expert at that expert's installed strength.

Evaluation (stack_check's, unchanged). Per rule the episode is rebuilt from the session's pair spec, a write_tool.Session
gives the original dev answers, and the solo evaluation must reproduce the recorded dev_reward_final (mismatches flagged).
For every order seed (stack_check's permutation: np.random.default_rng(seed).permutation over the rules sorted by task,
episode, session id) the first --n rules are taken and EVERY included rule is graded on its own dev items with its own
grader and control groups (Session.dev_eval) under two variants: "stacked" (their stored edits installed together = the
stack_check row at this N, the same-run reference) and "consolidated" (the student). Rows are stack_check.make_row's (dev
reward, target success, control / general / nearby / override kept, retention vs the solo values measured here, answers
changed vs solo, ...) plus "variant". A fit check per order: per rule the KL to its expert and the top-1 agreement along the
expert's answers (teacher forcing) for the original model, the stacked edits and the student; the same for the controls.

Decisions (--decisions <decisions.json> --decider algo|llm|default; sleep_decide.py writes the file, design
records/results/2026-12-03_잠_2B_결정_설계.md section 3). Without --decisions nothing below applies and the tool runs as
before. With it:
  rules        the decider's rules, in the file's order (R1..R8), are the group of EVERY seed (no order permutation; --n
               is ignored; --sessions may be left out: the rules' "session" entries are loaded). A rule must be a usable
               session (refused otherwise).
  include      include and rewrite rules are trained (expert targets, KL in the loss); a rewrite is trained as an include
               in this first run (the rewritten teacher is not built yet) and listed as rewrite_treated_as_include.
  defer        not trained (no expert targets), but its recorded controls stay in the control set and it is graded on
               its dev items in both variants like every other rule (a deferred rule counts with what the student does).
  weight       per-rule loss weight, divided by the mean over the rules actually trained (mean 1): the rule part of the
               loss is sum_i w_i KL_i / (rules in the step) and the controls keep --lam, so the weights only move shares
               between rules.
  rank         the decider's rank replaces --rank (recorded as rank_cli).
  seeds        --seeds are then training seeds only (student init C.stable_int("cons_student", seed, n, rank)).
  stacked      the "stacked" variant stays all the group's stored edits (the same-run reference of stacking).
  record       decisions (file, sha256, decider, rules with raw and normalised weights, deferred, rewrites), every row's
               decision, and summaries over the trained rules only next to the summaries over all rules.

Outputs (in the run folder, $RUN_DIR under run.py, else --run-dir):
  consolidate_check.json  sessions (recorded vs reproduced solo values), the data actually used per rule, teacher summaries,
                          per order the student (loss curve, tokens, seconds, update norm, fit), rows, summaries per
                          variant, a solo / stacked / consolidated comparison, timing, GPU-hours, memory, warnings;
                          rewritten after every order (partial: true until the end)
  rows.jsonl              one line per (order seed, variant, rule) as it is computed
  answers.jsonl           base, solo, teacher (expert answers to the training questions), control (original answers) and the
                          stacked / consolidated dev answers, each cut to stack_check.ANSWER_CHARS characters
  consolidated_seed{s}_N{n}.npz   U_L{l} = B_l [d_model, r], V_L{l} = A_l [r, d_mlp] (float32): the update, not the weights;
                          --resume installs it instead of training that order again

Defaults and why. --rank 8 (the request); --steps 300, --per-rule-step 1, --ctrl-batch 8: every rule is seen 300 times
(~12 passes over its 24 questions) where train_rank1 sees one rule's 40-89 examples 200 x 4 times; --lr 1e-3, --lam 1.0 =
configs/tool.yaml opt.lr / opt.lam (train_rank1's values); --wd 0 (AdamW form, no decay, like train_rank1's Adam);
--per-rule 24, --answer-tokens 48, --topk 64 (the request: bounded generation and memory); --control-tokens =
opt.neg_answer_tokens (32, the v9 negatives' cap); --micro 4 = opt.batch (one micro-batch is no larger than train_rank1's
positive batch, and train_rank1 also held its 4 negatives' graphs at the same time).

Memory: write_tool.Models (float32 build model + bfloat16 evaluation target, the setup of a v9 session, whose peak was
29.5-30.6 GiB with train_rank1); Session.__init__ applies the opt memory guard (min(0.5 of the card, 48 GiB)).
Run (paths relative to the project folder):
  run.py --run-id 1.1_CONS_check8 --job 1.0/tools/consolidate_check.py --experiment 1.1_CONS --kind check --
         --sessions <run>/<session>,... [--expect-commits c1,c2] [--min-rules M] [--n 8] [--seeds 0,1] [--rank 8] ...
  run.py --run-id 1.1_CONS_algo8 --job 1.0/tools/consolidate_check.py --experiment 1.1_CONS --kind check --
         --decisions 1.0/runs/1.1_SLEEP_decide/decisions.json --decider algo --seeds 0
  python 1.0/tools/consolidate_check.py --run-dir 1.0/runs/<id> --sessions ...      (outside run.py)
Session entries as in stack_check (a session folder or <run_id>/<session_id>). --smoke (or RUN_SMOKE=1): up to 3 rules (one
per task source in turn, stack_check.smoke_pick), N = all of them, the first seed, 10 steps, 6 questions and 6 controls per
rule, 8 pool controls.
"""
import argparse
import functools
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import tasks as T                                                              # noqa: E402
import run_1_1_auto as A                                                       # noqa: E402
import stack_check as S                                                        # noqa: E402
import write_tool as W                                                         # noqa: E402

TOOL, VERSION = "consolidate_check", "cons-2"    # cons-2: optional --decisions; without it the same as cons-1
VARIANTS = ("stacked", "consolidated")
DECIDERS = ("algo", "llm", "default")
DECISION_ACTIONS = ("include", "defer", "rewrite")
MEMORY_TARGET_GIB = 32.0
FEW_QUESTIONS = 8                   # a rule with fewer training questions than this is flagged (write_tool examples.min)
SUMMARY_KEYS = ("retention_dev_mean", "retention_dev_min", "dev_mean", "solo_dev_mean", "ratio_of_means",
                "retention_target_mean", "target_success_mean", "solo_target_success_mean", "general_kept_mean",
                "solo_general_kept_mean", "general_kept_min", "control_kept_mean", "solo_control_kept_mean")


def log(msg):
    print(f"[cons {C.now_kst()}] {msg}", flush=True)


def cut(answers):
    return {i: a[:S.ANSWER_CHARS] for i, a in answers.items()}


# ---------------------------------------------------------------- the evaluation target: low-rank install

def set_stack_lowrank(ev, stack):
    """wsp_core.EvalTarget.set_stack with one addition: an edit whose u is 2-D (U [d_model, r]) and v 2-D (V [r, d_mlp]) is
    added as W + scale * U @ V in one bfloat16 rounding. A 1-D (rank-1) edit is added exactly as EvalTarget.set_stack adds
    it (the same operations), so the solo and stacked evaluations are stack_check's."""
    with torch.no_grad():
        for m, w0 in zip(ev.down, ev.W0):
            m.weight.data.copy_(w0)
        for edits, scale in stack:
            for e in edits:
                Wt = ev.down[e["layer"]].weight
                u = torch.as_tensor(e["u"]).float().to(Wt.device)
                v = torch.as_tensor(e["v"]).float().to(Wt.device)
                d = torch.outer(u, v) if u.dim() == 1 else u @ v
                Wt.data.copy_((Wt.data.float() + scale * d).to(torch.bfloat16))
    ev.nt.invalidate_cache()


# ---------------------------------------------------------------- the data each session holds

def installed_calls(r):
    """the write_edit call arguments of every installed edit (result.json edits[] -> the tool call that returned its
    edit_id), in stack order"""
    by_id = {}
    for c in r.get("tool_calls") or []:
        rs = c.get("returned_summary")
        if c.get("name") == "write_edit" and isinstance(rs, dict) and rs.get("edit_id"):
            by_id[rs["edit_id"]] = c.get("args") or {}
    out = []
    for e in r.get("edits") or []:
        if e.get("edit_id") not in by_id:
            raise ValueError(f"no write_edit call returned the installed edit {e.get('edit_id')!r}")
        out.append(by_id[e["edit_id"]])
    return out


def dedupe(qs, key):
    """stripped, empty and duplicate (question_key form) questions removed, first occurrence kept"""
    seen, out = set(), []
    for q in qs:
        q = q.strip() if isinstance(q, str) else ""
        k = key(q) if q else ""
        if k and k not in seen:
            seen.add(k)
            out.append(q)
    return out


def draw(qs, n, *seed):
    """at most n of qs, drawn with a seed made of `seed`, in their original order"""
    if len(qs) <= n:
        return list(qs)
    pick = np.random.default_rng(C.stable_int(*seed) % (2**32)).choice(len(qs), n, replace=False)
    return [qs[i] for i in sorted(pick.tolist())]


def rule_data(s, key, forbidden):
    """(training questions, their sources, controls, counts) of rule s from its record, dev/test copies dropped"""
    train, ctrl, src = [], [], []
    for a in installed_calls(s["result"]):
        if a.get("examples"):
            train += list(a["examples"])
            src.append("examples")
        else:
            train += list(s["sess"].q_u)
            src.append("pool u questions")
        ctrl += list(a.get("controls") or [])
    train, ctrl = dedupe(train, key), dedupe(ctrl, key)
    t_ok = [q for q in train if key(q) not in forbidden]
    c_ok = [q for q in ctrl if key(q) not in forbidden]
    return t_ok, src, c_ok, {"n_train_recorded": len(train), "train_dropped_dev_test": len(train) - len(t_ok),
                             "n_controls_recorded": len(ctrl), "controls_dropped_dev_test": len(ctrl) - len(c_ok)}


# ---------------------------------------------------------------- decisions (sleep_decide.py's decisions.json)

def load_decisions(path, decider):
    """the decider's {rank, rules} from decisions.json ({"deciders": {name: {...}}}, or a file that is one decider's
    {rank, rules} itself); refuses anything it cannot apply"""
    p = S.project_path(path)
    d = C.read_json(p)
    if not isinstance(d, dict):
        sys.exit(f"refused: --decisions {path} is not readable")
    dec = (d.get("deciders") or {}).get(decider) if "deciders" in d else d
    if not isinstance(dec, dict) or not dec.get("rules"):
        sys.exit(f"refused: --decisions {path} has no decisions of decider {decider!r}")
    rank = dec.get("rank")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
        sys.exit(f"refused: decider {decider!r} rank {rank!r} is not a positive integer")
    rules, seen = [], set()
    for r in dec["rules"]:
        act, sess = r.get("action"), r.get("session") or r.get("session_id")
        try:
            w = float(r.get("weight", 1))
        except (TypeError, ValueError):
            w = float("nan")
        if act not in DECISION_ACTIONS or not sess or not (w > 0 and math.isfinite(w)):
            sys.exit(f"refused: decision {json.dumps(r, ensure_ascii=False)[:300]} (action, session, weight > 0)")
        sid = r.get("session_id") or Path(str(sess)).name
        if sid in seen:
            sys.exit(f"refused: session {sid} decided twice")
        seen.add(sid)
        rules.append({"id": r.get("id") or sid, "session": str(sess), "session_id": sid, "action": act, "weight": w,
                      "trained": act in ("include", "rewrite"), "source": r.get("source"),
                      "rule_text": r.get("rule_text"), "coerced": r.get("coerced")})
    if not any(r["trained"] for r in rules):
        sys.exit(f"refused: decider {decider!r} trains no rule")
    llm = (d.get("deciders") or {}).get("llm") if "deciders" in d else None
    return {"file": str(p), "sha256": C.sha256_file(p), "decider": decider, "rank": rank, "rules": rules,
            "expect_commits": d.get("expect_commits") or [], "source_tool": d.get("tool"),
            "source_created_at": d.get("created_at"), "evidence": d.get("evidence"),
            "llm_validity": (d.get("validity") or (llm or {}).get("validity")) if decider == "llm" else None,
            "deferred": [r["id"] for r in rules if r["action"] == "defer"],
            "rewrite_treated_as_include": [r["id"] for r in rules if r["action"] == "rewrite"]}


def normalized_weights(rules_trained):
    """{session_id: w / mean w} over the rules actually trained"""
    if not rules_trained:
        return {}
    m = sum(w for _, w in rules_trained) / len(rules_trained)
    return {sid: w / m for sid, w in rules_trained}


# ---------------------------------------------------------------- targets by forward passes

@torch.inference_mode()
def topk_rows(lp, k):
    """lp [R, V] log-probs -> top-k token ids (int32), their log-probs, and the log of the remaining mass; on the cpu"""
    val, idx = lp.topk(k, dim=-1)
    tail = lp.scatter(-1, idx, float("-inf")).logsumexp(-1)
    return idx.to(torch.int32).cpu(), val.float().cpu(), tail.float().cpu()


def make_targets(lm, stack, questions, cap, keep_end, k, budget_tokens):
    """the build model with `stack` installed ([] = the original): its greedy answer to every question (answer_target,
    LM.generate in write_tool.teacher_batch batches) and its next-token distribution at every answer position (the
    position before each answer token, the kept end token included) as top-k + tail. Returns ([seq], [question without an
    answer]); seq = dict(q, p, a, stopped, idx [len(a), k], val [len(a), k], tail [len(a)])."""
    if not questions:
        return [], []
    lm.set_stack(stack)
    try:
        ids = [lm.prompt_ids(q) for q in questions]
        tb = W.teacher_batch([len(x) for x in ids], cap, budget_tokens)
        gen = [W.answer_target(lm, t, cap, keep_end) for t in lm.generate(ids, cap, batch=tb)]
        out, empty = [], []
        for q, p, (a, st) in zip(questions, ids, gen):
            if not a:
                empty.append(q)
                continue
            idx, val, tail = topk_rows(lm.logprobs(p + a)[len(p) - 1:len(p) - 1 + len(a)], k)
            out.append({"q": q, "p": p, "a": a, "stopped": bool(st), "idx": idx, "val": val, "tail": tail})
    finally:
        lm.set_stack([])
    return out, empty


def targets_record(lm, seqs, empty, seconds):
    rows = [r for s in seqs for r in (1.0 - s["tail"].exp()).tolist()]
    return {"n_questions": len(seqs) + len(empty), "n_sequences": len(seqs), "n_without_answer": len(empty),
            "answer_tokens_mean": S.rnd(S.mean([len(s["a"]) for s in seqs]), 2),
            "stopped_share": S.rnd(S.mean([float(s["stopped"]) for s in seqs])),
            "end_kept_share": S.rnd(S.mean([float(s["a"][-1] in lm.end_ids) for s in seqs])),
            "topk_mass_mean": S.rnd(S.mean(rows)), "topk_mass_min": S.rnd(min(rows, default=None)),
            "seconds": round(seconds, 1)}


# ---------------------------------------------------------------- the student

def kl_topk(lps, idx, val, tail):
    """per-row KL(target || model) of the top-k + tail coarsening. lps [R, V] model log-probs; idx, val [R, k] the
    target's top-k token ids and log-probs; tail [R] log of the target's remaining mass"""
    s_top = lps.gather(-1, idx)
    s_tail = lps.scatter(-1, idx, float("-inf")).logsumexp(-1)
    return (val.exp() * (val - s_top)).sum(-1) + tail.exp() * (tail - s_tail)


def seq_kl(lm, seqs):
    """per-sequence mean KL(target || the model as it is now: stack and hooks) over each sequence's answer rows, and the
    per-sequence top-1 agreement; one right-padded forward (train_rank1's padding, causal attention: a pad never reaches an
    earlier row), logits only at the answer rows"""
    pad = next(iter(lm.end_ids))
    Tm = max(len(s["p"]) + len(s["a"]) for s in seqs)
    x = torch.full((len(seqs), Tm), pad, device=lm.device)
    for b, s in enumerate(seqs):
        x[b, :len(s["p"]) + len(s["a"])] = torch.tensor(s["p"] + s["a"], device=lm.device)
    h = lm.body(input_ids=x, use_cache=False).last_hidden_state
    rows = torch.cat([h[b, len(s["p"]) - 1:len(s["p"]) - 1 + len(s["a"])] for b, s in enumerate(seqs)])
    del h
    lps = torch.log_softmax(lm.head(rows).float(), -1)
    idx = torch.cat([s["idx"] for s in seqs]).to(lm.device).long()
    kl = kl_topk(lps, idx, torch.cat([s["val"] for s in seqs]).to(lm.device), torch.cat([s["tail"] for s in seqs]).to(lm.device))
    agree = (lps.detach().argmax(-1) == idx[:, 0]).float()
    n = [len(s["a"]) for s in seqs]
    return torch.stack([k.mean() for k in kl.split(n)]), [float(a.mean()) for a in agree.split(n)]


@torch.no_grad()
def fit_check(lm, groups, micro):
    """{group: [seq]} -> {group: {n, kl_mean, top1_agree}} under the build model as it is now"""
    out = {}
    for g, seqs in groups.items():
        kls, ag = [], []
        for i in range(0, len(seqs), micro):
            k, a = seq_kl(lm, seqs[i:i + micro])
            kls += k.tolist()
            ag += a
        out[g] = {"n": len(seqs), "kl_mean": S.rnd(S.mean(kls), 5), "top1_agree": S.rnd(S.mean(ag))}
    return out


def train_student(lm, rule_seqs, ctrl_seqs, a, seed, diag, weights=None):
    """rule_seqs {session_id: [seq]}, ctrl_seqs [seq] -> (edits [dict(layer, u = B_l [d_model, r], v = A_l [r, d_mlp])],
    record). The hook is write_tool.train_rank1's at rank a.rank; diag (fit_check groups) is measured with the trained
    student before the hooks come off. weights ({session_id: w}, mean 1 over the trained rules; --decisions): each rule
    sequence's KL is multiplied by its rule's weight; None = every rule weighs 1 (the cons-1 computation, unchanged)."""
    rules = sorted(sid for sid, v in rule_seqs.items() if v)
    if not rules:
        raise RuntimeError("no included rule has expert targets: nothing to train on")
    for p in lm.model.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed % (2**63))
    L, r = lm.L, a.rank
    Am = [torch.nn.Parameter((torch.randn(r, lm.d_mlp, generator=g) / math.sqrt(lm.d_mlp)).to(lm.device)) for _ in range(L)]
    Bm = [torch.nn.Parameter(torch.zeros(lm.d_model, r, device=lm.device)) for _ in range(L)]
    hooks = [lm.mlp_out[l].register_forward_hook(
        lambda mod, inp, out, l=l: out + ((inp[0].to(Am[l].dtype) @ Am[l].T) @ Bm[l].T).to(out.dtype)) for l in range(L)]
    opt = torch.optim.AdamW(Am + Bm, lr=a.lr, weight_decay=a.wd)
    rng = np.random.default_rng(seed % (2**32))
    curve, ntok, t0 = [], 0, time.time()
    try:
        for step in range(a.steps):
            rb = [(sid, rule_seqs[sid][j]) for sid in rules
                  for j in rng.choice(len(rule_seqs[sid]), min(a.per_rule_step, len(rule_seqs[sid])), replace=False).tolist()]
            cb = ([ctrl_seqs[j] for j in rng.choice(len(ctrl_seqs), min(a.ctrl_batch, len(ctrl_seqs)), replace=False).tolist()]
                  if ctrl_seqs and a.lam > 0 else [])
            opt.zero_grad(set_to_none=True)
            kr, kc = [], []
            with torch.enable_grad():
                for i in range(0, len(rb), a.micro):
                    part = rb[i:i + a.micro]
                    k, _ = seq_kl(lm, [x for _, x in part])
                    if weights is None:
                        (k.sum() / len(rb)).backward()
                    else:
                        wv = torch.tensor([weights[sid] for sid, _ in part], device=k.device, dtype=k.dtype)
                        ((k * wv).sum() / len(rb)).backward()
                    kr += list(zip([sid for sid, _ in part], k.detach().tolist()))
                for i in range(0, len(cb), a.micro):
                    k, _ = seq_kl(lm, cb[i:i + a.micro])
                    (a.lam * k.sum() / len(cb)).backward()
                    kc += k.detach().tolist()
            opt.step()
            ntok += 2 * sum(len(x["p"]) + len(x["a"]) for x in [x for _, x in rb] + cb)
            klr = S.mean([v for _, v in kr])
            klc = S.mean(kc)
            klw = klr if weights is None else S.mean([weights[sid] * v for sid, v in kr])   # the rule part trained on
            loss = (klw or 0.0) + a.lam * (klc or 0.0)
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}: rule KL {klr}, control KL {klc}")
            if step % 10 == 0 or step == a.steps - 1:
                by = {}
                for sid, v in kr:
                    by.setdefault(sid, []).append(v)
                curve.append({"step": step, "loss": round(loss, 5), "kl_rule": S.rnd(klr, 5), "kl_ctrl": S.rnd(klc, 5),
                              **({} if weights is None else {"kl_rule_weighted": S.rnd(klw, 5)}),
                              "kl_by_rule": {sid: S.rnd(S.mean(v), 5) for sid, v in by.items()},
                              "seconds": round(time.time() - t0, 1)})
            if step % 50 == 0 or step == a.steps - 1:
                log(f"student step {step}/{a.steps}: loss {loss:.4f} (rule KL {klr:.4f}, control KL {klc or 0:.4f}); "
                    f"{time.time() - t0:.0f} s; max_memory_allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        t_train = time.time() - t0
        fit = fit_check(lm, diag, a.micro)
        with torch.no_grad():
            norms = [float(torch.linalg.norm(Bm[l] @ Am[l])) for l in range(L)]
    finally:
        for h in hooks:
            h.remove()
    edits = [dict(layer=l, u=Bm[l].detach().float().cpu(), v=Am[l].detach().float().cpu()) for l in range(L)]
    opt.state.clear()                                  # A, B themselves (~14 MB at rank 8) go with the function's frame
    torch.cuda.empty_cache()
    rec = {"steps": a.steps, "rank": r, "lr": a.lr, "weight_decay": a.wd, "lam": a.lam, "per_rule_step": a.per_rule_step,
           "ctrl_batch": a.ctrl_batch, "micro": a.micro, "init_seed": seed, "n_rules_trained": len(rules),
           "loss_weights": None if weights is None else {sid: S.rnd(weights[sid], 6) for sid in rules},
           "n_rule_sequences": sum(len(rule_seqs[s]) for s in rules), "n_control_sequences": len(ctrl_seqs),
           "train_tokens": ntok, "seconds": round(t_train, 1), "seconds_per_step": round(t_train / a.steps, 3),
           "loss_curve": curve, "loss_first_last": [curve[0], curve[-1]] if curve else None, "fit_student": fit,
           "update_fro_norm": {"total": S.rnd(math.sqrt(sum(x * x for x in norms)), 4), "max_layer": S.rnd(max(norms), 4),
                               "per_layer": [S.rnd(x, 4) for x in norms]}}
    return edits, rec


def save_update(path, edits):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **{f"U_L{e['layer']}": e["u"].numpy() for e in edits}, **{f"V_L{e['layer']}": e["v"].numpy() for e in edits})
    os.replace(tmp, path)


def load_update(path):
    with np.load(path) as z:
        layers = sorted(int(k[3:]) for k in z.files if k.startswith("U_L"))
        return [dict(layer=l, u=torch.from_numpy(np.asarray(z[f"U_L{l}"], np.float32).copy()),
                     v=torch.from_numpy(np.asarray(z[f"V_L{l}"], np.float32).copy())) for l in layers]


# ---------------------------------------------------------------- summaries

def summarize(rows, seeds, n):
    per, by_v = {}, {}
    for v in VARIANTS:
        for seed in seeds:
            rs = [x for x in rows if x.get("variant") == v and x.get("order_seed") == seed and "error" not in x]
            if rs:
                per[f"{v}_seed{seed}"] = dict(S.summarize_rows(rs), variant=v, order_seed=seed, N=n)
        g = [x for x in per.values() if x["variant"] == v]
        if g:
            by_v[v] = {"n_orders": len(g), **{k: S.rnd(S.mean([x[k] for x in g])) for k in SUMMARY_KEYS},
                       "retention_first_rules_mean": S.rnd(S.mean([x["retention_first_rules"]["mean"] for x in g])),
                       "n_retention_below_0.9": [x["n_retention_below_0.9"] for x in g],
                       "n_works": [x["n_works"] for x in g], "n_works_solo": [x["n_works_solo"] for x in g]}
    comp = None
    if by_v:
        anyv = next(iter(by_v.values()))
        comp = {"N": n, "means_over_orders": {
            k: dict({"solo": 1.0 if k == "retention_dev_mean" else anyv.get(f"solo_{k[:-5]}_mean")},
                    **{v: by_v[v][k] for v in by_v})
            for k in ("retention_dev_mean", "dev_mean", "target_success_mean", "general_kept_mean", "control_kept_mean")},
            "consolidated_minus_stacked_retention": (
                S.rnd(by_v["consolidated"]["retention_dev_mean"] - by_v["stacked"]["retention_dev_mean"])
                if all(v in by_v and by_v[v]["retention_dev_mean"] is not None for v in VARIANTS) else None),
            "note": "descriptive only: no verdict is pre-registered for this check (the design note's section 3 criteria "
                    "are for the full experiment: N = 16, test reward). Retention = dev reward / the same rule's solo dev "
                    "reward measured in this run; 0.9 = stack_check's 'holds' line"}
    return per, by_v, comp


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="the output folder (run.py passes its run folder)")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="install a saved consolidated_seed*_N*.npz instead of training")
    ap.add_argument("--sessions", default="", help="comma-separated session folders or <run_id>/<session_id> (with "
                    "--decisions: optional, the decided rules' sessions are loaded)")
    ap.add_argument("--expect-commits", default="", help="comma-separated commit prefixes; other runs' sessions are left out")
    ap.add_argument("--decisions", default="", help="decisions.json of sleep_decide.py: rules, weights, rank (see above)")
    ap.add_argument("--decider", default=None, choices=DECIDERS, help="whose decisions in --decisions are applied")
    ap.add_argument("--min-rules", type=int, default=1, help="refuse to start with fewer usable sessions (not in --smoke)")
    ap.add_argument("--n", type=int, default=8, help="rules consolidated per order (the first n of each order)")
    ap.add_argument("--seeds", default="0,1", help="order seeds (stack_check's permutation)")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the control KL")
    ap.add_argument("--per-rule", type=int, default=24, help="training questions drawn per rule")
    ap.add_argument("--answer-tokens", type=int, default=48, help="cap of the experts' answers")
    ap.add_argument("--control-tokens", type=int, default=None, help="cap of the original answers (default opt.neg_answer_tokens)")
    ap.add_argument("--ctrl-per-rule", type=int, default=32, help="recorded controls used per rule")
    ap.add_argument("--pool-controls", type=int, default=64, help="pool v questions added as controls")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--per-rule-step", type=int, default=1, help="questions of every rule per step")
    ap.add_argument("--ctrl-batch", type=int, default=8, help="control sequences per step")
    ap.add_argument("--micro", type=int, default=4, help="sequences per forward (gradient accumulation)")
    args, _ = ap.parse_known_args([x for x in sys.argv[1:] if x != "--"])
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    out = S.project_path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "consolidate_check.json").exists() and not resume:
        sys.exit(f"refused: {out}/consolidate_check.json exists; use --resume or a new run folder")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    expect = [c.strip() for c in args.expect_commits.split(",") if c.strip()]
    bad = [k for k, ok in (("--n", args.n >= 1), ("--seeds", bool(seeds)), ("--rank", args.rank >= 1),
                           ("--steps", args.steps >= 1), ("--lr", args.lr > 0), ("--wd", args.wd >= 0),
                           ("--lam", args.lam >= 0), ("--per-rule", args.per_rule >= 1),
                           ("--answer-tokens", args.answer_tokens >= 1), ("--ctrl-per-rule", args.ctrl_per_rule >= 0),
                           ("--pool-controls", args.pool_controls >= 0), ("--topk", 1 <= args.topk <= 4096),
                           ("--per-rule-step", args.per_rule_step >= 1), ("--ctrl-batch", args.ctrl_batch >= 1),
                           ("--micro", args.micro >= 1)) if not ok]
    if bad:
        sys.exit(f"refused: bad value of {bad}")
    if not args.sessions and not args.decisions:
        sys.exit("refused: --sessions or --decisions is needed")
    if args.decisions and not args.decider:
        sys.exit(f"refused: --decisions needs --decider {'|'.join(DECIDERS)}")
    dec = load_decisions(args.decisions, args.decider) if args.decisions else None
    rank_cli = args.rank
    entries = [e.strip() for e in args.sessions.split(",") if e.strip()]
    if dec:
        expect = expect or [str(c) for c in dec["expect_commits"]]
        entries = entries or [r["session"] for r in dec["rules"]]
        args.rank = dec["rank"]

    sel, skipped = S.load_sessions(entries, expect)
    n = args.n
    if dec:
        by0 = {s["session_id"]: s for s in sel}
        missing = [r["session_id"] for r in dec["rules"] if r["session_id"] not in by0]
        if missing:
            sys.exit(f"refused: decided rules without a usable session {missing}; left out: "
                     f"{json.dumps([(s['entry'], s['reason']) for s in skipped], ensure_ascii=False)[:2000]}")
        sel = [dict(by0[r["session_id"]], decision=r) for r in dec["rules"]]        # the decision's order (R1..)
        n = len(sel)
    if smoke:
        if dec:
            sel = sel[:3]
            if not any(s["decision"]["trained"] for s in sel):
                sys.exit("refused: smoke with --decisions: none of the first 3 decided rules is trained")
        else:
            sel = S.smoke_pick(sel)
        n, seeds = len(sel), seeds[:1]
        args.steps, args.per_rule = min(args.steps, 10), min(args.per_rule, 6)
        args.ctrl_per_rule, args.pool_controls = min(args.ctrl_per_rule, 6), min(args.pool_controls, 8)
    if not sel or (not smoke and (len(sel) < args.min_rules or len(sel) < n)):
        sys.exit(f"refused: {len(sel)} usable sessions (--min-rules {args.min_rules}, --n {n}); left out: "
                 f"{json.dumps([(s['entry'], s['reason']) for s in skipped], ensure_ascii=False)[:2000]}")
    n_rules = len(sel)
    log(f"{n_rules} rules selected, {len(skipped)} left out; N {n}; order seeds {seeds}; rank {args.rank}; steps "
        f"{args.steps}; smoke {smoke}; resume {resume}")
    if dec:
        log(f"decisions of {dec['decider']} from {dec['file']}: rank {dec['rank']} (--rank {rank_cli} not used); "
            + "; ".join(f"{s['decision']['id']} {s['decision']['action']} w {s['decision']['weight']:g}" for s in sel)
            + "; seeds = training seeds of the same group")
    for s in skipped:
        log(f"left out: {s['entry']}: {s['reason']}")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    planned = 3 * n_rules + 1 + len(seeds) * (1 + 2 * n)
    prog.update(stage="load", n=planned, k=0, errors=0, last_progress_at=C.now_kst())
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget, oc = dict(tcfg["budget"]), tcfg["opt"]
    keep_end = bool(oc.get("keep_end", True))
    control_tokens = args.control_tokens or int(oc["neg_answer_tokens"])
    models = W.Models(prog)                            # float32 build model + bfloat16 evaluation target (a v9 session's)
    models.ev.set_stack = functools.partial(set_stack_lowrank, models.ev)
    lm = models.lm
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t_load = time.time() - t_start
    memory = {"after_load": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None}
    log(f"build model and evaluation target loaded on {device} in {t_load:.0f} s; max_memory_allocated {memory['after_load']} GiB")
    k_done, errors, warnings = 0, 0, []

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    rows_path, ans_path = out / "rows.jsonl", out / "answers.jsonl"
    for p in (rows_path, ans_path):
        p.unlink(missing_ok=True)

    # ---- per rule: the session (original dev answers) and the solo evaluation (reproduction of dev_reward_final)
    usable = []
    for s in sel:
        tag = s["session_id"]
        try:
            fam = s["task"]
            ref = {"source": A.source_of(fam), "family": fam, "split": s["split"], "episode_seed": int(s["episode"])}
            t0 = time.time()
            task = T.make_task(ref, tcfg["items"])
            if task.task_id != s["episode_id"]:
                raise RuntimeError(f"rebuilt task_id {task.task_id} != recorded episode_id {s['episode_id']}")
            if task.source != s["task_source"]:
                warnings.append(f"{tag}: rebuilt task source {task.source} != recorded {s['task_source']}")
            sess = W.Session(models, tcfg, task, int(s["seed"]), budget, log=lambda m, tag=tag: log(f"[{tag}] {m}"))
            s["seconds_base"] = round(time.time() - t0, 2)
            S.append_jsonl(ans_path, {"kind": "base", "session_id": tag, "answers": cut(sess.base_dev)})
            tick(f"base {tag}")
            t1 = time.time()
            solo_out, r = sess.dev_eval(S.entries(s))
            s["seconds_solo"] = round(time.time() - t1, 2)
            s.update(sess=sess, task_ref=ref, solo_out=solo_out, solo=S.metrics(r), reproduction=S.compare_recorded(s["result"], r),
                     n_dev_items={g: len(sess.dev[g]) for g in task.groups})
            S.append_jsonl(ans_path, {"kind": "solo", "session_id": tag, "answers": cut(solo_out)})
            rep = s["reproduction"]
            log(f"{tag}: solo dev {S.rnd(r['reward'])} (recorded {S.rnd(s['dev_reward_final'])}"
                f"{'' if rep['match'] else ', MISMATCH ' + ','.join(rep['differences'])}), target {S.rnd(r['target_success'])}, "
                f"general {S.rnd(S.group_kept(r, 'general_controls'))}")
            if not rep["match"]:
                warnings.append(f"{tag}: solo dev evaluation does not reproduce the record ({sorted(rep['differences'])})")
            usable.append(s)
            tick(f"solo {tag}")
        except Exception as ex:                                        # noqa: BLE001  (recorded; the rule is left out)
            errors += 1
            tb = traceback.format_exc()
            log(f"{tag} FAILED: {type(ex).__name__}: {ex}\n{tb[-1500:]}")
            skipped.append({"entry": s["entry"], "session_id": tag, "reason": f"rebuild/solo failed: {type(ex).__name__}: {ex}",
                            "traceback": tb[-3000:]})
            models.cache.clear()
    if len(usable) < n_rules:
        warnings.append(f"{n_rules - len(usable)} selected rules failed to rebuild; orders are drawn over the {len(usable)} "
                        f"left (they then differ from stack_check's)")
    sel = usable
    n_rules = len(sel)
    t_rules = time.time() - t_start - t_load

    # ---- the data: training questions and controls from the records, dev/test copies dropped
    t0 = time.time()
    key = functools.partial(W.question_key, suffixes=oc["examples"]["compare_suffixes"])
    forbidden = {key(it["prompt"]) for s in sel for d in (s["sess"].dev, s["sess"].test)
                 for g in s["sess"].task.groups for it in d[g]}
    for s in sel:
        s["train_all"], src, s["ctrl_all"], s["data"] = rule_data(s, key, forbidden)
        s["data"]["train_source"] = src
    train_keys = {key(q) for s in sel for q in s["train_all"]}
    ctrl_keys = set()
    for s in sel:
        c_ok = [q for q in s["ctrl_all"] if key(q) not in train_keys]
        s["train_q"] = draw(s["train_all"], args.per_rule, "cons_train", s["session_id"])
        s["ctrl_q"] = draw(c_ok, args.ctrl_per_rule, "cons_ctrl", s["session_id"])
        ctrl_keys |= {key(q) for q in s["ctrl_q"]}
        s["data"].update(n_train_after_guard=len(s["train_all"]), n_train_used=len(s["train_q"]),
                         controls_dropped_as_training_question=len(s["ctrl_all"]) - len(c_ok), n_controls_used=len(s["ctrl_q"]),
                         train_head=[q[:160] for q in s["train_q"][:3]], controls_head=[q[:160] for q in s["ctrl_q"][:3]])
        if len(s["train_q"]) < FEW_QUESTIONS:
            warnings.append(f"{s['session_id']}: only {len(s['train_q'])} training questions")
    pool_all = dedupe([q for s in sel for q in s["sess"].q_v], key)
    pool_ok = [q for q in pool_all if key(q) not in forbidden and key(q) not in train_keys and key(q) not in ctrl_keys]
    pool_q = draw(pool_ok, args.pool_controls, "cons_pool")
    pool_rec = {"n_candidates": len(pool_all), "dropped_dev_test": sum(1 for q in pool_all if key(q) in forbidden),
                "dropped_training_or_rule_control": sum(1 for q in pool_all if key(q) not in forbidden and
                                                        (key(q) in train_keys or key(q) in ctrl_keys)),
                "n_used": len(pool_q), "head": [q[:160] for q in pool_q[:3]]}
    t_data = time.time() - t0
    for s in sel:
        log(f"{s['session_id']}: data {json.dumps({k: v for k, v in s['data'].items() if not k.endswith('_head')})}")
    log(f"pool controls: {json.dumps({k: v for k, v in pool_rec.items() if k != 'head'})}")

    orders = {}
    for seed in seeds:
        if dec:                                        # the decided group, in the decision's order, for every seed
            orders[str(seed)] = [s["session_id"] for s in sel]
            continue
        perm = np.random.default_rng(seed).permutation(n_rules).tolist()
        orders[str(seed)] = [sel[i]["session_id"] for i in perm]
    by_sid = {s["session_id"]: s for s in sel}
    npz_of = {seed: out / f"consolidated_seed{seed}_N{n}.npz" for seed in seeds}
    need = n <= n_rules and not (resume and all(npz_of[sd].exists() for sd in seeds))

    def is_trained(s):
        return not dec or s["decision"]["trained"]

    # ---- teachers (experts on their training questions) and control targets (the original model), forward passes only
    t_teach0 = time.time()
    ctrl_map, ctrl_rec = {}, None
    if need:
        graded = {sid for seed in seeds for sid in orders[str(seed)][:n]}
        used = {sid for sid in graded if is_trained(by_sid[sid])}     # deferred rules: no expert targets
        for s in sel:
            if s["session_id"] not in used:
                continue
            t1 = time.time()
            try:
                seqs, empty = make_targets(lm, s["stack"], s["train_q"], args.answer_tokens, keep_end, args.topk,
                                           oc["teacher_batch_tokens"])
                s["teacher_seqs"] = seqs
                s["teacher"] = targets_record(lm, seqs, empty, time.time() - t1)
                S.append_jsonl(ans_path, {"kind": "teacher", "session_id": s["session_id"],
                                          "answers": [{"q": x["q"][:200], "answer": lm.decode(x["a"])[:S.ANSWER_CHARS],
                                                       "tokens": len(x["a"]), "stopped": x["stopped"]} for x in seqs]})
                log(f"{s['session_id']}: expert targets {json.dumps(s['teacher'])}")
            except Exception as ex:                                    # noqa: BLE001  (recorded; the rule gets no targets)
                errors += 1
                s["teacher"] = {"error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                log(f"{s['session_id']} expert targets FAILED: {s['teacher']['error']}")
            tick(f"teacher {s['session_id']}")
        cq = dedupe([q for s in sel if s["session_id"] in graded for q in s["ctrl_q"]] + pool_q, key)   # deferred too
        t1 = time.time()
        cseqs, cempty = make_targets(lm, [], cq, control_tokens, keep_end, args.topk, oc["teacher_batch_tokens"])
        ctrl_map = {key(x["q"]): x for x in cseqs}
        ctrl_rec = targets_record(lm, cseqs, cempty, time.time() - t1)
        S.append_jsonl(ans_path, {"kind": "control", "answers": [{"q": x["q"][:200], "answer": lm.decode(x["a"])[:S.ANSWER_CHARS],
                                                                 "tokens": len(x["a"])} for x in cseqs]})
        log(f"control targets (original model): {json.dumps(ctrl_rec)}")
        tick("controls")
    t_teach = time.time() - t_teach0
    memory["after_targets"] = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None

    def sess_record(s):
        keep = ("entry", "path", "session_id", "run_id", "git_commit", "run_job_args", "source_gpu_type", "arm", "version",
                "task", "task_source", "split", "episode", "seed", "episode_id", "rule_source", "status", "finished_at",
                "dev_reward_final", "test_reward", "test_target_success", "test_control_kept", "chosen", "ks", "edit_info",
                "edits_npz_sha256", "task_ref", "reproduction", "n_dev_items", "seconds_base", "seconds_solo", "data", "teacher")
        d = {k: s.get(k) for k in keep}
        d["solo"] = {k: (S.rnd(v) if k != "by_group" else v) for k, v in (s.get("solo") or {}).items()}
        return d

    rows, students = [], {}
    t_orders0 = time.time()

    def write_out(partial):
        per, by_v, comp = summarize(rows, seeds, n)
        mem = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
        w = list(warnings)
        if mem is not None and mem > MEMORY_TARGET_GIB:
            w.append(f"max_memory_allocated {mem} GiB > {MEMORY_TARGET_GIB}")
        gpus = sorted({str(s.get("source_gpu_type")) for s in sel})
        if any(g != device for g in gpus):
            w.append(f"source sessions ran on {gpus}; this check on {device} (reproduction may differ)")
        total = time.time() - t_start
        C.write_json(out / "consolidate_check.json", {
            "tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "partial": partial, "device": device,
            "script_sha256": C.sha256_file(Path(__file__).resolve()),
            "args": {"sessions": args.sessions, "expect_commits": expect, "n": n, "seeds": seeds, "rank": args.rank,
                     "steps": args.steps, "lr": args.lr, "wd": args.wd, "lam": args.lam, "per_rule": args.per_rule,
                     "answer_tokens": args.answer_tokens, "control_tokens": control_tokens,
                     "ctrl_per_rule": args.ctrl_per_rule, "pool_controls": args.pool_controls, "topk": args.topk,
                     "per_rule_step": args.per_rule_step, "ctrl_batch": args.ctrl_batch, "micro": args.micro,
                     "keep_end": keep_end, "smoke": smoke, "resume": resume, "run_dir": str(out),
                     "decisions": args.decisions or None, "decider": args.decider, "rank_cli": rank_cli},
            "design": "records/results/2026-12-02_잠_통합_설계.md sections 3-4; after 1.1_STACK_check9 (retention 0.38 at N = 8)"
                      + ("; decisions: records/results/2026-12-03_잠_2B_결정_설계.md section 3" if dec else ""),
            "decisions": None if not dec else dict(dec, rules=[dict(r, rule_text=(r.get("rule_text") or None))
                                                               for r in dec["rules"]]),
            "summary_trained_rules": None if not dec else summarize(
                [x for x in rows if (x.get("decision") or {}).get("trained")], seeds, n)[1],
            "summary_deferred_rules": None if not dec else summarize(
                [x for x in rows if x.get("decision") and not x["decision"]["trained"]], seeds, n)[1],
            "method": "self-distillation from single-rule experts: per order, one rank-r down_proj update per layer trained "
                      "(build model, float32) with KL(expert_i || student) on rule i's training questions along expert i's "
                      "greedy answers (top-k + tail) + lam x KL(original || student) on controls along the original's "
                      "answers; installed as W + B A in one bfloat16 rounding at strength 1; every included rule graded "
                      "with write_tool.Session.dev_eval on its own dev items, grader and controls (stack_check's rows)",
            "data_note": "teacher answers are not stored in the session records; every target here comes from greedy "
                         "answers and forward passes of the expert (rules) or the original model (controls)",
            "n_rules": n_rules, "sessions": [sess_record(s) for s in sel], "skipped": skipped,
            "reproduction": {"n_match": sum(1 for s in sel if s["reproduction"]["match"]), "n_compared": len(sel),
                             "mismatches": [s["session_id"] for s in sel if not s["reproduction"]["match"]]},
            "pool_controls": pool_rec, "control_targets": ctrl_rec, "orders": orders, "students": students,
            "summary_per_order": per, "summary_by_variant": by_v, "comparison": comp,
            "rows": rows, "errors": errors, "warnings": w, "max_memory_allocated_gib": mem, "memory_by_phase_gib": memory,
            "timing_s": {"load": round(t_load, 1), "rules_base_and_solo": round(t_rules, 1), "data": round(t_data, 1),
                         "targets": round(t_teach, 1), "orders": round(time.time() - t_orders0, 1), "total": round(total, 1)},
            "gpu_hours": round(total / 3600, 4)})

    write_out(True)
    if n > n_rules:
        errors += 1
        warnings.append(f"N = {n} > {n_rules} usable rules: nothing consolidated")
        log(warnings[-1])
    for seed in (seeds if n <= n_rules else []):
        inc = [by_sid[sid] for sid in orders[str(seed)][:n]]
        eid = f"cons_seed{seed}_N{n}"
        st = {"order_seed": seed, "N": n, "edit_id": eid, "rules": [s["session_id"] for s in inc], "npz": npz_of[seed].name}
        students[str(seed)] = st
        log(f"order seed {seed}: {[s['task'] + ':' + str(s['episode']) for s in inc]}")
        t_o = time.time()
        try:
            if resume and npz_of[seed].exists():
                edits = load_update(npz_of[seed])
                st["loaded_from"] = str(npz_of[seed])
                log(f"order seed {seed}: update loaded from {npz_of[seed]} (resume)")
            else:
                rule_seqs = {s["session_id"]: s.get("teacher_seqs") or [] for s in inc if is_trained(s)}
                missing = [sid for sid, v in rule_seqs.items() if not v]
                if missing:
                    warnings.append(f"seed {seed}: no expert targets for {missing}; those rules are not trained")
                weights = None
                if dec:                                # mean 1 over the rules actually trained (targets present)
                    weights = normalized_weights([(s["session_id"], s["decision"]["weight"]) for s in inc
                                                  if rule_seqs.get(s["session_id"])])
                    st["decisions"] = {"decider": dec["decider"], "trained": sorted(weights),
                                       "deferred": [s["session_id"] for s in inc if not is_trained(s)],
                                       "weights_raw": {s["session_id"]: s["decision"]["weight"] for s in inc if is_trained(s)},
                                       "weights_normalized": {sid: S.rnd(w, 6) for sid, w in weights.items()}}
                cq = dedupe([q for s in inc for q in s["ctrl_q"]] + pool_q, key)
                ctrl_seqs = [ctrl_map[key(q)] for q in cq if key(q) in ctrl_map]
                diag = {f"rule {sid}": v for sid, v in rule_seqs.items() if v}
                diag["controls"] = ctrl_seqs
                t1 = time.time()
                lm.set_stack([])
                st["fit_original"] = fit_check(lm, diag, args.micro)
                lm.set_stack([pair for s in inc for pair in s["stack"]])
                st["fit_stacked"] = fit_check(lm, diag, args.micro)
                lm.set_stack([])
                st["seconds_fit_reference"] = round(time.time() - t1, 1)
                edits, rec = train_student(lm, rule_seqs, ctrl_seqs, args, C.stable_int("cons_student", seed, n, args.rank), diag,
                                           weights=weights)
                models._count(rec["train_tokens"], 0)  # training forward + backward tokens (train_rank1's count)
                st.update(rec)
                save_update(npz_of[seed], edits)
                memory[f"after_train_seed{seed}"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
                fo, fs, fc = st["fit_original"], st["fit_stacked"], rec["fit_student"]
                log(f"order seed {seed}: trained in {rec['seconds']} s; rule KL original / stacked / student "
                    f"{S.rnd(S.mean([fo[g]['kl_mean'] for g in fo if g.startswith('rule')]))} / "
                    f"{S.rnd(S.mean([fs[g]['kl_mean'] for g in fs if g.startswith('rule')]))} / "
                    f"{S.rnd(S.mean([fc[g]['kl_mean'] for g in fc if g.startswith('rule')]))}; control KL stacked "
                    f"{fs['controls']['kl_mean']}, student {fc['controls']['kl_mean']}")
            tick(f"seed{seed} trained")
            cons = [{"edit_id": eid, "k": 0, "scale": 1.0, "edits": edits}]
            for variant, stack in (("stacked", [e for s in inc for e in S.entries(s)]), ("consolidated", cons)):
                for pos, s in enumerate(inc):
                    t1 = time.time()
                    try:
                        o, r = s["sess"].dev_eval(stack)
                        row = {"variant": variant, **S.make_row(seed, n, pos, s, S.metrics(r), s["solo"], s["solo_out"], o,
                                                               time.time() - t1, s["dev_reward_final"])}
                        if dec:
                            d = s["decision"]
                            row["decision"] = {"id": d["id"], "action": d["action"], "weight": d["weight"],
                                               "trained": d["trained"], "source": d["source"]}
                        S.append_jsonl(ans_path, {"kind": variant, "order_seed": seed, "N": n, "session_id": s["session_id"],
                                                  "answers": cut(o)})
                    except Exception as ex:                            # noqa: BLE001  (recorded; the next rule runs)
                        errors += 1
                        row = {"variant": variant, "order_seed": seed, "N": n, "position": pos, "session_id": s["session_id"],
                               "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                        log(f"seed {seed} {variant} {s['session_id']} FAILED: {row['error']}")
                    rows.append(row)
                    S.append_jsonl(rows_path, row)
                    tick(f"seed{seed} {variant} {s['task']}:{s['episode']}")
                rs = [x for x in rows if x.get("variant") == variant and x["order_seed"] == seed and "error" not in x]
                if rs:
                    sm = S.summarize_rows(rs)
                    log(f"seed {seed} N {n} {variant}: retention {sm['retention_dev_mean']} (min {sm['retention_dev_min']}, "
                        f"{sm['n_retention_below_0.9']} under 0.9), dev {sm['dev_mean']} vs solo {sm['solo_dev_mean']}, target "
                        f"{sm['target_success_mean']} vs solo {sm['solo_target_success_mean']}, general kept "
                        f"{sm['general_kept_mean']} vs solo {sm['solo_general_kept_mean']}, works {sm['n_works']}/{sm['n_works_solo']}")
        except Exception as ex:                                        # noqa: BLE001  (recorded; the next order runs)
            errors += 1
            st["error"] = f"{type(ex).__name__}: {ex}"
            st["traceback"] = traceback.format_exc()[-3000:]
            log(f"order seed {seed} FAILED: {st['error']}\n{st['traceback'][-1500:]}")
            lm.set_stack([])
        st["seconds_order"] = round(time.time() - t_o, 1)
        write_out(True)

    ev = models.ev                                     # every dev_eval put the original weights back (Session.stack = [])
    ev.set_stack([])
    lm.set_stack([])
    restored = all(torch.equal(m.weight.data, w0) for m, w0 in zip(ev.down, ev.W0)) and \
        all(torch.equal(m.weight.data, w0.to(m.weight.dtype)) for m, w0 in zip(lm.mlp_out, lm.W0))
    if not restored:
        warnings.append("restore check failed: down_proj weights differ from the original after set_stack([])")
    write_out(False)
    _, by_v, comp = summarize(rows, seeds, n)
    for v, x in by_v.items():
        log(f"{v}: retention over orders {x['retention_dev_mean']}, dev {x['dev_mean']} (solo {x['solo_dev_mean']}), general "
            f"kept {x['general_kept_mean']} (solo {x['solo_general_kept_mean']})")
    if comp:
        log(f"consolidated - stacked retention: {comp['consolidated_minus_stacked_retention']}")
    log(f"done: {len(rows)} rows, {errors} errors, max_memory_allocated "
        f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, {time.time() - t_start:.0f} s")
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_target=round((time.time() - t_start) / 3600, 6))
    return 0 if errors == 0 and restored else 1


if __name__ == "__main__":
    sys.exit(main())
