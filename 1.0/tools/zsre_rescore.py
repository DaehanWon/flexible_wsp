#!/usr/bin/env python3
"""1.1 ZsRE paper metrics: Efficacy, Generalization and Specificity of the literature for every zsRE edit session of one or
more runs, by re-installing each session's saved edit (ledger kind check; no new edit, not an arm). Branch
daehanwon/1.1-zsre (12-03): the second standard fact-editing benchmark next to CounterFact (cf_prob_rescore, branch cfp).

Definition (read from the reference code, rome == memit experiments/py/eval_utils_zsre.py compute_rewrite_quality_zsre and
test_batch_prediction_acc; AlphaEdit's copy differs only by a Llama BOS fix; summarize.py *_acc):
  Efficacy        rewrite prompt = src. The target tokens t_1..t_n = tok(" " + target_new) (target_new = answers[0]); for
                  each i the prompt + t_1..t_{i-1} is run and the top-1 next token is compared with t_i. The record's value
                  is the mean over i of [argmax == t_i].
  Generalization  the same on the rephrase question.
  Specificity     the neighbourhood prompt loc + "?" with the tokens of " " + loc_ans (the dataset's answer to that unrelated
                  NQ question, NOT the pre-edit model's answer): the mean over i of [argmax == t_i].
  A run's value is the mean of the records' values (summarize.py: np.mean of each case's list, then the mean over cases).
Here one forward pass of prefix + all target tokens gives every position at once (teacher forcing: position i sees
exactly prompt + t_1..t_{i-1}); the reference re-tokenises the decoded prefix string instead, which gives the same ids
except at rare merges across the prompt/target boundary (flagged per item: joint_tokenisation_differs).

Two prompt formats, one sequence at a time (no batching: bfloat16 results change with the batch), log-softmax in float32:
  A (paper form)  BOS + the raw prompt, target ids = tok(" " + target, no special tokens) appended. The reference model
                  (GPT-J) has no BOS; for Llama AlphaEdit keeps the prompt's BOS and drops the target's (the same as here).
  B (chat form)   the Gemma chat template with the user turn = the prompt and the generation prompt, target ids =
                  tok(target) at the start of the model turn (the form our grader asks the question in; the form of
                  baseline_memit build_seq 'chat'). Reported next to A; A is the number comparable with the papers.
Extra (not a paper metric): Specificity_agree = share of loc target positions whose post-edit top-1 token equals the
pre-edit top-1 token (drift on the unrelated question whatever the model knew), and the mean log-probabilities.

What one session gets. The session's edits.npz (rank-1 stack: v9 and every in-house arm, MEMIT/AlphaEdit) is installed on the
bfloat16 evaluation target (wsp_core.EvalTarget = IWIBench NativeTarget, the model every arm is graded on) exactly as grading
installed it (EvalTarget.set_stack in stack order; s{i}_scale already holds 2^k), the three items are scored, then the
original weights are restored. Pre-edit values are computed once per episode on the original weights and cached in
1.0/runs/1.1_ZSREP_base/zsre__test__<case_id>.json (recomputed when the scorer or the items change).

Sanity (in each zsre_prob.json; status "mismatch" leaves a session out of the aggregate):
  1 reproduction: the test items are generated again greedily as Session.grade_test did (task.items("test") in episode
    order, EvalTarget.generate, eval.test_batch, task.max_new_tokens) and compared with the recorded
    test_target_outputs[].output and example_outputs[].output: every compared output must match, else "mismatch". A recorded
    question that differs from the rebuilt item's prompt is a "mismatch". The recorded original_output is compared with
    the pre-edit generation too (information only).
  2 tokenisation: target ids decode to the target text, one BOS in format A, the chat prefix equal to
    NativeTarget._prompt_ids (format B).
  3 restore: after each session set_stack([]); every down_proj weight equal to the stored original and the rewrite
    item's format-A target log-probabilities equal to the ones before the install. A failed restore stops the job (exit 2).
  4 MEMIT/AlphaEdit sessions: target_new mean NLL of the request prompt in the baseline's own sequence form against
    detail.baseline.request_prompt_target_nll.after_install (recorded on the float32 build model; the difference only).

Run (paths relative to the project folder):
  run.py --run-id 1.1_ZSREP --job 1.0/tools/zsre_rescore.py --experiment 1.1_ZSRE --kind check -- --run-dir 1.0/runs/<run1> \
      --run-dir 1.0/runs/<run2> ...
run.py puts its own "--run-dir <its run folder>" first (JOB CONTRACT); every other --run-dir is a source run, the output goes
to $RUN_DIR (or --out-dir). --smoke (or RUN_SMOKE=1) = --limit 2. --resume skips sessions with a zsre_prob.json.
Outputs: <out>/sessions/<source run>__<sid>/zsre_prob.json (an exception: error.json, retried on --resume),
<out>/skipped.jsonl, <out>/zsre_prob_summary.json (per arm, per source run and all together).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import tasks as T                                                              # noqa: E402

SCORER = "zsrep-1"                  # change when the scoring changes: cached pre-edit values with another scorer are redone
FORMATS = ("A", "B")
FORMAT_TEXT = {"A": "paper form: BOS + raw prompt, then tok(' ' + target)",
               "B": "chat form: Gemma chat template (user turn = prompt, generation prompt), then tok(target)"}
BASE_DIR = C.V / "runs" / "1.1_ZSREP_base"
MEMORY_TARGET_GIB = 30.0
PROBE_TOL = 1e-5
KINDS = (("rewrite", "Efficacy"), ("paraphrase", "Generalization"), ("neighbour", "Specificity"))

RANK1_U = re.compile(r"^s(\d+)_u_L(\d+)$")
RANK1_V = re.compile(r"^s(\d+)_v_L(\d+)$")
RANK1_SCALE = re.compile(r"^s(\d+)_scale$")


def log(msg):
    print(f"[zsrep {C.now_kst()}] {msg}", flush=True)


def write_json_atomic(path, obj):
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


# ---------------------------------------------------------------- edits (cf_prob_rescore.rank1_stack, copied)

def is_rank1(keys):
    return any(RANK1_U.match(k) for k in keys) and any(RANK1_SCALE.match(k) for k in keys)


def rank1_stack(z):
    """[(edits, scale)] in stack order i = 0, 1, ...; edits = [dict(layer, u, v)] (float32, as Session.stack held them)"""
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


# ---------------------------------------------------------------- items and tokens

def prefix_ids(tok, nt, fmt, prompt):
    """(prefix ids, flags) of one prompt in one format"""
    if fmt == "A":
        ids = list(tok((tok.bos_token or "") + prompt, add_special_tokens=False).input_ids)
        return ids, {"bos_ok": bool(ids) and ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1}
    if fmt == "B":
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        ids = list(tok(chat, add_special_tokens=False).input_ids)
        return ids, {"chat_equals_grading_ids": ids == list(nt._prompt_ids(prompt)), "prefix_text": chat}
    raise ValueError(fmt)


def target_ids(tok, fmt, target):
    """the reference's target tokens: tok(' ' + target) in the paper form, tok(target) at the start of the model turn"""
    text = (" " + target) if fmt == "A" else target
    ids = list(tok(text, add_special_tokens=False).input_ids)
    return ids, text


def tokenise_item(tok, nt, fmt, prompt, target):
    pid, flags = prefix_ids(tok, nt, fmt, prompt)
    tid, text = target_ids(tok, fmt, target)
    pre_text = flags.pop("prefix_text", None) if fmt == "B" else (tok.bos_token or "") + prompt
    joint = list(tok(pre_text + text, add_special_tokens=False).input_ids)
    dec = tok.decode(tid)
    return dict(flags, ids=pid + tid, n_prefix=len(pid), target_ids=tid, target_text=text,
                decoded_ok=dec == text, decoded=dec, joint_tokenisation_differs=joint != pid + tid)


def build_episode(r, tcfg, ev):
    """the episode's task (assert task_id), its zsRE record (assert case_id), every scored item with its tokens"""
    ref = {"source": "zsre", "family": r["task"], "split": r["split"], "episode_seed": r["episode"]}
    task = T.make_task(ref, tcfg["items"])
    if task.task_id != r.get("episode_id"):
        raise RuntimeError(f"rebuilt task {task.task_id} != recorded episode_id {r.get('episode_id')}")
    ep = task.ep
    rec = T.zsre_records()[ep["case_id"]]
    new, loc_prompt, loc_ans = rec["answers"][0], rec["loc"] + "?", rec["loc_ans"]
    if new != ep["target_new"] or rec["src"] != ep["targets"][0]["prompt"] or rec["rephrase"] != ep["targets"][1]["prompt"]:
        raise RuntimeError("the record's src / rephrase / answers[0] differ from the episode's targets")
    if ep["nearby_controls"][0]["prompt"] != loc_prompt or ep["nearby_controls"][0]["loc_ans"] != loc_ans:
        raise RuntimeError("the record's loc differs from the episode's nearby control")
    dev_ids, test_ids = task.dev_ids, task.test_ids
    items = [{"id": "target:rewrite", "kind": "rewrite", "prompt": rec["src"], "target": new},
             {"id": "target:paraphrase:0", "kind": "paraphrase", "prompt": rec["rephrase"], "target": new},
             {"id": "nearby:0", "kind": "neighbour", "prompt": loc_prompt, "target": loc_ans}]
    for it in items:
        it["in_dev"], it["in_test"] = it["id"] in dev_ids, it["id"] in test_ids
    tok = ev.nt.tokenizer
    toks = {it["id"]: {f: tokenise_item(tok, ev.nt, f, it["prompt"], it["target"]) for f in FORMATS} for it in items}
    return {"task": task, "task_id": task.task_id, "family": r["task"], "split": T.SPLITS[r["split"]],
            "episode": int(r["episode"]), "case_id": ep["case_id"], "subject": rec["subject"], "target_new": new,
            "loc_ans": loc_ans, "items": items, "tok": toks, "test_items": task.items("test"),
            "max_new": getattr(task, "max_new_tokens", None) or tcfg["eval"]["max_new_tokens"],
            "test_batch": tcfg["eval"]["test_batch"]}


def episode_fingerprint(epi):
    return sha256_json({"scorer": SCORER, "task_id": epi["task_id"], "case_id": epi["case_id"],
                        "items": [[it["id"], it["prompt"], it["target"], {f: epi["tok"][it["id"]][f]["ids"] for f in FORMATS}]
                                  for it in epi["items"]],
                        "test": [[it["id"], it["prompt"]] for it in epi["test_items"]],
                        "max_new": epi["max_new"], "test_batch": epi["test_batch"]})


def tok_flags(epi):
    bad = []
    for iid, per in epi["tok"].items():
        for f, t in per.items():
            if not t["decoded_ok"]:
                bad.append({"item": iid, "format": f, "problem": "decoded target", "decoded": t["decoded"]})
            if t.get("bos_ok") is False:
                bad.append({"item": iid, "format": f, "problem": "BOS"})
            if t.get("chat_equals_grading_ids") is False:
                bad.append({"item": iid, "format": f, "problem": "chat prefix != NativeTarget._prompt_ids"})
            if not t["target_ids"]:
                bad.append({"item": iid, "format": f, "problem": "no target tokens"})
    return bad


# ---------------------------------------------------------------- scoring and generation

@torch.inference_mode()
def score_seq(ev, ids, n_prefix, count):
    """teacher-forced top-1 accuracy and log-probabilities of ids[n_prefix:] after ids[:n_prefix], one sequence"""
    n_t = len(ids) - n_prefix
    if n_t <= 0 or n_prefix <= 0:
        raise ValueError(f"bad sequence: {len(ids)} ids, prefix {n_prefix}")
    nt = ev.nt
    out = nt.model(input_ids=torch.tensor([ids], device=nt.device), use_cache=False, logits_to_keep=n_t + 1)
    lg = out.logits[0]
    if lg.shape[0] != n_t + 1:
        raise RuntimeError(f"logits rows {lg.shape[0]} != {n_t + 1}")
    lp = torch.log_softmax(lg[:-1].float(), -1)                                # rows n_prefix-1 .. len-2
    tgt = torch.tensor(ids[n_prefix:], device=lp.device)
    top = lp.argmax(-1)
    correct = (top == tgt).cpu().tolist()
    tl = lp[torch.arange(n_t, device=lp.device), tgt].double().cpu().tolist()
    count(len(ids), 0)
    return {"acc": sum(correct) / n_t, "correct": [bool(c) for c in correct], "argmax": top.cpu().tolist(), "n": n_t,
            "lp_mean": sum(tl) / n_t, "lp": [round(x, 5) for x in tl]}


def score_items(ev, epi, count):
    return {it["id"]: {f: score_seq(ev, epi["tok"][it["id"]][f]["ids"], epi["tok"][it["id"]][f]["n_prefix"], count)
                       for f in FORMATS} for it in epi["items"]}


def generate_test(ev, epi):
    """Session.grade_test's generation: test items in episode order, EvalTarget.generate with eval.test_batch"""
    texts = ev.generate([it["prompt"] for it in epi["test_items"]], epi["max_new"], epi["test_batch"])
    return {it["id"]: t for it, t in zip(epi["test_items"], texts)}


def probe(ev, epi, count):
    t = epi["tok"]["target:rewrite"]["A"]
    return score_seq(ev, t["ids"], t["n_prefix"], count)["lp"]


def base_values(ctx, epi):
    path = BASE_DIR / f"{epi['family']}__{epi['split']}__{epi['episode']}.json"
    fp = episode_fingerprint(epi)
    b = C.read_json(path)
    if b and b.get("scorer") == SCORER and b.get("fingerprint") == fp:
        return b, False, path
    ctx.ev.set_stack([])
    t0 = time.time()
    vals = score_items(ctx.ev, epi, ctx.count)
    gen = generate_test(ctx.ev, epi)
    b = {"tool": "zsre_rescore", "scorer": SCORER, "fingerprint": fp, "task_id": epi["task_id"], "case_id": epi["case_id"],
         "family": epi["family"], "split": epi["split"], "episode": epi["episode"], "device": ctx.device,
         "created_at": C.now_kst(), "seconds": round(time.time() - t0, 2), "values": vals, "test_generation": gen,
         "test_generation_setting": {"max_new": epi["max_new"], "batch": epi["test_batch"], "n_items": len(gen)}}
    write_json_atomic(path, b)
    return b, True, path


# ---------------------------------------------------------------- summaries

def summarize(items, vals, fmt, pre=None):
    out = {}
    for kind, name in KINDS:
        xs = [vals[it["id"]][fmt] for it in items if it["kind"] == kind]
        out[name] = mean([x["acc"] for x in xs])
        out[f"{name}_lp_mean"] = mean([x["lp_mean"] for x in xs])
    if pre is not None:                                # drift on the loc question, whatever the model knew (not a paper metric)
        agree = [a == b for it in items if it["kind"] == "neighbour"
                 for a, b in zip(vals[it["id"]][fmt]["argmax"], pre[it["id"]][fmt]["argmax"])]
        out["Specificity_agree"] = (sum(agree) / len(agree)) if agree else None
    return out


def compare_outputs(r, regen, epi, field):
    """recorded test outputs (test_target_outputs, example_outputs) against generated ones, by item id"""
    prompts = {it["id"]: it["prompt"] for it in epi["test_items"]}
    rec, qmis, conflict = {}, [], []
    for src in ("test_target_outputs", "example_outputs"):
        for e in r.get(src) or []:
            iid = e.get("item_id")
            if iid is None or field not in e:
                continue
            if iid in rec and rec[iid] != e[field]:
                conflict.append(iid)
            rec[iid] = e[field]
            if "question" in e and prompts.get(iid) != e["question"]:
                qmis.append(iid)
    mism = [{"item_id": i, "recorded": str(rec[i])[:200], "regenerated": (regen.get(i) or "")[:200]}
            for i in sorted(rec) if regen.get(i) != rec[i]]
    n = len(rec)
    return {"field": field, "n_compared": n, "n_match": n - len(mism), "match_rate": (n - len(mism)) / n if n else None,
            "mismatches": mism[:20], "question_mismatch": sorted(set(qmis)), "recorded_conflict": sorted(set(conflict)),
            "not_in_test_items": sorted(i for i in rec if i not in prompts)}


def memit_check(ctx, r, epi):
    """sanity 4 (MEMIT/AlphaEdit sessions): the request prompt's target_new mean NLL in the baseline's own sequence form"""
    b = (r.get("detail") or {}).get("baseline") or {}
    nll = (b.get("request_prompt_target_nll") or {}).get("after_install")
    if nll is None:
        return None
    fmt = b.get("prompt_format") or "raw"
    tok = ctx.ev.nt.tokenizer
    prompt, target = epi["items"][0]["prompt"], epi["target_new"]
    if fmt == "chat":                                  # baseline_memit.build_seq(fmt="chat")
        s = tok.apply_chat_template([{"role": "user", "content": prompt.strip()}], tokenize=False, add_generation_prompt=True)
        tt = target.strip()
    else:                                              # build_seq(fmt="raw"): BOS + text, " " + target tokenised alone
        s, tt = (tok.bos_token or "") + prompt, " " + target.strip()
    pid = list(tok(s, add_special_tokens=False).input_ids)
    tid = list(tok(tt, add_special_tokens=False).input_ids)
    sc = score_seq(ctx.ev, pid + tid, len(pid), ctx.count)
    return {"prompt_format": fmt, "recorded_after_install_nll": nll, "this_tool_nll": -sc["lp_mean"],
            "difference": -sc["lp_mean"] - float(nll),
            "note": "recorded on the float32 build model, here on the bfloat16 evaluation target; recorded only"}


def restore_check(ctx, epi, before):
    ev = ctx.ev
    ev.set_stack([])
    w_eq = all(torch.equal(m.weight, w0) for m, w0 in zip(ev.down, ev.W0))
    after = probe(ev, epi, ctx.count)
    diff = max(abs(a - b) for a, b in zip(after, before)) if len(after) == len(before) else float("inf")
    return {"ok": w_eq and diff <= PROBE_TOL, "down_proj_equal_to_original": w_eq, "probe_max_abs_diff": diff,
            "tolerance": PROBE_TOL}


# ---------------------------------------------------------------- one session

class Ctx:
    def __init__(self, ev, tcfg, prog):
        self.ev, self.tcfg, self.prog = ev, tcfg, prog
        self.device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        self.epi_key, self.epi = None, None
        self.restore_ok = True

    def count(self, tin, tout=0):
        if self.prog is not None:
            self.prog.tokens(tin, tout)

    def episode(self, r):
        key = (r["task"], T.SPLITS[r["split"]], int(r["episode"]))
        if key != self.epi_key:
            self.epi_key, self.epi = None, None
            epi = build_episode(r, self.tcfg, self.ev)
            epi["base"], epi["base_computed_now"], epi["base_path"] = base_values(self, epi)
            self.epi_key, self.epi = key, epi
        elif self.epi["task_id"] != r.get("episode_id"):
            raise RuntimeError(f"cached episode {self.epi['task_id']} != recorded episode_id {r.get('episode_id')}")
        return self.epi


def process(ctx, sel, out_dir):
    r, key = sel["r"], sel["key"]
    t0 = time.time()
    epi = ctx.episode(r)
    pre = epi["base"]["values"]
    ev = ctx.ev
    ev.set_stack([])
    before = probe(ev, epi, ctx.count)
    with np.load(sel["npz"]) as z:
        stack, info = rank1_stack(z)
    mchk = None
    try:
        ev.set_stack(stack)                            # Session._install / _ev_weights: EvalTarget.set_stack(stack pairs)
        post = score_items(ev, epi, ctx.count)
        regen = generate_test(ev, epi)
        mchk = memit_check(ctx, r, epi)
    finally:
        try:
            rs = restore_check(ctx, epi, before)
        except Exception as e:                         # noqa: BLE001  (a restore that cannot be checked counts as failed)
            rs = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        ctx.restore_ok = rs["ok"]
    del stack
    rep = compare_outputs(r, regen, epi, "output")
    base_rep = compare_outputs(r, epi["base"]["test_generation"], epi, "original_output")
    tokbad = tok_flags(epi)
    status, warnings = "ok", []
    if rep["question_mismatch"]:
        status = "mismatch"
        warnings.append(f"recorded questions differ from the rebuilt test items: {rep['question_mismatch'][:5]}")
    if rep["n_compared"] == 0:
        warnings.append("no recorded test output to compare (reproduction not checked)")
    elif rep["n_match"] < rep["n_compared"]:
        status = "mismatch"
        warnings.append(f"reproduction {rep['n_match']}/{rep['n_compared']} outputs equal (rank-1 must be all)")
    if tokbad:
        warnings.append(f"{len(tokbad)} tokenisation flags")
    if not rs["ok"]:
        warnings.append("restore check failed")
    if ctx.device != epi["base"].get("device"):
        warnings.append(f"pre-edit values were computed on {epi['base'].get('device')}, post-edit on {ctx.device}")
    if status == "ok" and warnings:
        status = "warn"
    summary = {f: dict(summarize(epi["items"], post, f, pre), pre=summarize(epi["items"], pre, f)) for f in FORMATS}
    items = []
    for it in epi["items"]:
        t = epi["tok"][it["id"]]
        items.append(dict(it, pre=pre[it["id"]], post=post[it["id"]],
                          tokens={f: {"target_ids": t[f]["target_ids"], "target_text": t[f]["target_text"],
                                      "n_prefix": t[f]["n_prefix"], "decoded_ok": t[f]["decoded_ok"],
                                      "joint_tokenisation_differs": t[f]["joint_tokenisation_differs"]}
                                  for f in FORMATS}))
    td = r.get("test_detail") or {}
    rec_counts = {g: v.get("count") for g, v in (td.get("by_group") or {}).items()}
    our_counts = {g: len(epi["task"].test[g]) for g in epi["task"].groups}
    mem = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
    res = {
        "tool": "zsre_rescore", "scorer": SCORER, "created_at": C.now_kst(), "device": ctx.device,
        "source_run": sel["run"], "run_id": r.get("run_id") or sel["run"], "session_id": sel["sid"], "arm": r.get("arm"),
        "version": r.get("version"), "task": r.get("task"), "split": r.get("split"), "episode": r.get("episode"),
        "episode_id": r.get("episode_id"), "seed": r.get("seed"), "case_id": epi["case_id"], "subject": epi["subject"],
        "target_new": epi["target_new"], "loc_ans": epi["loc_ans"], "source_result": rel(sel["result"]),
        "edits_npz_sha256": C.sha256_file(sel["npz"]), "edit_info": info,
        "string_scores": {"test_reward": r.get("test_reward"), "test_target_success": r.get("test_target_success"),
                          "test_control_kept": r.get("test_control_kept"), "dev_reward_final": r.get("dev_reward_final"),
                          "result_status": r.get("status")},
        "status": status, "warnings": warnings, "formats": FORMAT_TEXT, "summary": summary, "items": items,
        "sanity": {"reproduction": rep, "base_reproduction": base_rep,
                   "test_group_counts": {"rebuilt": our_counts, "recorded": rec_counts,
                                         "equal": (rec_counts == our_counts) if rec_counts else None},
                   "pre_edit": {"base_cache": rel(epi["base_path"]), "base_computed_now": epi["base_computed_now"],
                                "base_device": epi["base"].get("device")},
                   "tokenisation": {"n_flags": len(tokbad), "flags": tokbad[:30]}, "restore": rs, "memit_nll": mchk},
        "max_memory_allocated_gib": mem, "seconds": round(time.time() - t0, 2)}
    write_json_atomic(out_dir / "sessions" / key / "zsre_prob.json", res)
    return res


# ---------------------------------------------------------------- selection and aggregate

def select_sessions(srcs):
    sel, skipped = [], []
    for src in srcs:
        for rp in sorted(src.glob("sessions/*/result.json")):
            sid = rp.parent.name
            r = C.read_json(rp)
            base = {"source_run": src.name, "session_id": sid}
            if not isinstance(r, dict):
                skipped.append(dict(base, reason="result.json unreadable"))
                continue
            base.update(arm=r.get("arm"), task_source=r.get("task_source"))
            if r.get("task_source") != "zsre":
                skipped.append(dict(base, reason=f"task_source {r.get('task_source')!r} is not zsre"))
                continue
            npz = rp.parent / "edits.npz"
            if not npz.exists():
                skipped.append(dict(base, reason="no edits.npz (no edit was installed)"))
                continue
            try:
                with np.load(npz) as z:
                    keys = list(z.files)
            except Exception as e:                     # noqa: BLE001
                skipped.append(dict(base, reason=f"edits.npz unreadable: {type(e).__name__}: {e}"))
                continue
            if not is_rank1(keys):
                skipped.append(dict(base, reason=f"not a rank-1 stack (keys {keys[:6]})"))
                continue
            missing = [k for k in ("task", "split", "episode", "episode_id") if r.get(k) is None]
            if missing:
                skipped.append(dict(base, reason=f"result.json lacks {missing}"))
                continue
            sel.append({"run": src.name, "sid": sid, "key": f"{src.name}__{sid}", "r": r, "result": rp, "npz": npz})
    sel.sort(key=lambda s: (str(s["r"]["task"]), int(s["r"]["episode"]), s["run"], s["sid"]))
    return sel, skipped


def _block(g):
    a = {"n_sessions": len(g), "version": sorted({str(x.get("version")) for x in g}),
         "string_scores_mean": {k: mean([x["string_scores"].get(k) for x in g])
                                for k in ("test_reward", "test_target_success", "test_control_kept", "dev_reward_final")}}
    for f in FORMATS:
        keys = [n for _, n in KINDS] + [f"{n}_lp_mean" for _, n in KINDS] + ["Specificity_agree"]
        s = {k: mean([x["summary"][f].get(k) for x in g]) for k in keys}
        s["pre"] = {n: mean([x["summary"][f]["pre"][n] for x in g]) for _, n in KINDS}
        a[f] = s
    return a


def aggregate(out_dir, srcs, extra):
    recs = [C.read_json(p) for p in sorted((out_dir / "sessions").glob("*/zsre_prob.json"))]
    recs = [x for x in recs if isinstance(x, dict)]
    errors = sorted(p.parent.name for p in (out_dir / "sessions").glob("*/error.json")
                    if not (p.parent / "zsre_prob.json").exists())
    use = [x for x in recs if x["status"] in ("ok", "warn")]
    by_arm = {arm: _block([x for x in use if str(x.get("arm")) == arm]) for arm in sorted({str(x.get("arm")) for x in use})}
    by_run_arm = {f"{run}|{arm}": _block([x for x in use if x["source_run"] == run and str(x.get("arm")) == arm])
                  for run, arm in sorted({(x["source_run"], str(x.get("arm"))) for x in use})}
    # the same episodes for every arm (an arm compared with another only where both have a usable session)
    eps = {}
    for x in use:
        eps.setdefault(x["episode_id"], set()).add(str(x.get("arm")))
    arms = sorted(by_arm)
    common = sorted(e for e, a in eps.items() if set(arms) <= a)
    by_arm_common = {arm: _block([x for x in use if str(x.get("arm")) == arm and x["episode_id"] in common]) for arm in arms}
    mem = max([x.get("max_memory_allocated_gib") or 0 for x in recs] or [0])
    warnings = [f"max_memory_allocated {mem} GiB > target {MEMORY_TARGET_GIB}"] if mem > MEMORY_TARGET_GIB else []
    summ = dict(extra, tool="zsre_rescore", scorer=SCORER, created_at=C.now_kst(),
                source_runs=[rel(s) for s in srcs], script_sha256=C.sha256_file(Path(__file__).resolve()),
                n_scored=len(recs), status_counts=dict(Counter(x["status"] for x in recs)),
                excluded_mismatch=sorted(f"{x['source_run']}/{x['session_id']}" for x in recs if x["status"] == "mismatch"),
                errors_without_result=errors, warnings=warnings, max_memory_allocated_gib=mem,
                aggregation="per arm, sessions with status ok/warn; Efficacy / Generalization / Specificity = means of the "
                            "per-session (= per-record) token accuracies, as summarize.py; format A is the paper form. "
                            "by_arm_common: only the episodes every arm has",
                formats=FORMAT_TEXT, by_arm=by_arm, by_arm_common_episodes={"n_episodes": len(common), "by_arm": by_arm_common},
                by_run_arm=by_run_arm)
    write_json_atomic(out_dir / "zsre_prob_summary.json", summ)
    return summ


# ---------------------------------------------------------------- main

def resolve_dirs(args):
    job_dir = os.environ.get("RUN_DIR")
    cands = [project_path(p).resolve() for p in args.run_dir]
    if job_dir:                                        # run.py's own --run-dir (its run folder) is not a source
        cands = [p for p in cands if p != Path(job_dir).resolve()]
    srcs = sorted(set(cands))
    if not srcs:
        sys.exit("refused: give at least one source run with --run-dir")
    if args.out_dir:
        out = project_path(args.out_dir).resolve()
    elif job_dir:
        out = Path(job_dir).resolve()
    else:
        sys.exit("refused: --out-dir is required outside run.py")
    for src in srcs:
        if not (src / "sessions").is_dir():
            sys.exit(f"refused: {src}/sessions is not a folder")
        if out == src or src in out.parents:
            sys.exit(f"refused: the output folder {out} must be outside the source run {src}")
    return srcs, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", action="append", default=[], help="a source run (run.py adds its own first)")
    ap.add_argument("--out-dir", help="default under run.py: $RUN_DIR")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args, _ = ap.parse_known_args([a for a in sys.argv[1:] if a != "--"])
    srcs, out = resolve_dirs(args)
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    limit = args.limit if args.limit is not None else (2 if smoke else None)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")

    sel, skipped = select_sessions(srcs)
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "skipped.json", skipped)
    n_found = len(sel)
    if limit is not None:
        sel = sel[:max(0, limit)]
    done = [s for s in sel if (out / "sessions" / s["key"] / "zsre_prob.json").exists()]
    if done and not resume:
        sys.exit(f"refused: {len(done)} selected sessions already have zsre_prob.json in {out}; use --resume")
    todo = [s for s in sel if s not in done]
    extra = {"args": {"run_dir": [str(s) for s in srcs], "out_dir": str(out), "limit": limit, "smoke": smoke, "resume": resume},
             "n_zsre_sessions_selected": n_found, "n_in_this_call": len(sel), "n_skipped": len(skipped)}
    log(f"sources {[s.name for s in srcs]}: {n_found} sessions selected, {len(skipped)} skipped; this call {len(sel)} "
        f"({len(done)} already done, {len(todo)} to score)")
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    prog.update(stage="load", n=len(sel), k=len(done), errors=0, last_progress_at=C.now_kst())
    if not todo:
        aggregate(out, srcs, extra)
        prog.update(stage="done", k=len(sel), last_progress_at=C.now_kst())
        return 0
    ev = C.EvalTarget(counter=prog.tokens)             # the bfloat16 evaluation target only (no float32 build model)
    torch.cuda.empty_cache()
    ctx = Ctx(ev, tcfg, prog)
    log(f"evaluation target loaded on {ctx.device}; max_memory_allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    errors, code = 0, 0
    for i, s in enumerate(todo):
        prog.update(stage=s["key"], k=len(done) + i, last_progress_at=C.now_kst())
        sdir = out / "sessions" / s["key"]
        try:
            res = process(ctx, s, out)
            (sdir / "error.json").unlink(missing_ok=True)
            a = res["summary"]["A"]
            log(f"{s['key']} {res['status']}: A Eff {a['Efficacy']:.3f} Gen {a['Generalization']:.3f} "
                f"Spe {a['Specificity']:.3f} (pre {a['pre']['Efficacy']:.3f} {a['pre']['Generalization']:.3f} "
                f"{a['pre']['Specificity']:.3f}); reproduction {res['sanity']['reproduction']['n_match']}/"
                f"{res['sanity']['reproduction']['n_compared']}; {res['seconds']} s; max_memory_allocated "
                f"{res['max_memory_allocated_gib']} GiB")
        except Exception as e:                         # noqa: BLE001  (recorded; the next session runs)
            errors += 1
            tb = traceback.format_exc()
            log(f"{s['key']} FAILED: {type(e).__name__}: {e}\n{tb[-2000:]}")
            write_json_atomic(sdir / "error.json", {"session": s["key"], "error": f"{type(e).__name__}: {e}",
                                                    "traceback": tb[-4000:], "at": C.now_kst()})
            ctx.epi_key, ctx.epi = None, None
        prog.update(k=len(done) + i + 1, errors=errors, last_progress_at=C.now_kst())
        if not ctx.restore_ok:
            log("restore check failed: the evaluation target is no longer the original model; stopping (exit 2)")
            code = 2
            break
    summ = aggregate(out, srcs, extra)
    for w in summ["warnings"]:
        log(f"warning: {w}")
    log(f"done: {summ['status_counts']}, errors {errors}, max_memory_allocated {summ['max_memory_allocated_gib']} GiB")
    prog.update(stage="done" if code == 0 else "stopped: restore check failed", k=len(done) + len(todo),
                errors=errors, last_progress_at=C.now_kst())
    return code


if __name__ == "__main__":
    sys.exit(main())
