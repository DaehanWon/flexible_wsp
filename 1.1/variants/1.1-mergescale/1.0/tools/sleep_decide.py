#!/usr/bin/env python3
"""1.1 SLEEP decide (ledger kind check; no training, no new edit, no test item read): the per-rule EVIDENCE TABLE of the
fixed 8-rule group and the DECISIONS of two deciders on that same table -- an algorithm with fixed thresholds and the 2B
editor (Qwen3.5-2B, through two strict tools) -- written as decisions.json, the input of consolidate_check.py --decisions.

Why (records/results/2026-12-03_잠_2B_결정_설계.md, section 5 "먼저 볼 것 하나"): stacking the 8 stored single-rule v9
edits keeps 0.32 of each rule's dev reward (1.1_STACK_check9, order seed 0, N = 8). The sleep consolidation retrains them
as one edit; which rules go in, how strongly, and at what rank is the decision a small LM could make from a cheap table.
Before any consolidation is spent on it, this tool answers three questions on the table alone: (1) does "hurts others"
differ between rules (max >= 2 x min), (2) are >= 7 of the 2B's 9 decisions valid, (3) do the 2B and the algorithm differ
in >= 2 of the 9 decisions. 2 and 3 hold -> section 4 (the consolidation arms) is launched; 2 fails -> the prompt is fixed
once and asked again (--evidence reuses this run's table); 3 fails -> "thresholds suffice on this group".

The group. --sessions as in stack_check (the same 9 entries as 1.1_STACK_check9), sorted as stack_check sorts them; the
rules are the first --n (8) of np.random.default_rng(--order-seed 0).permutation over them -- stack_check's order 0 --
and are named R1..R8 in that order. --stack-record <stack_check.json> checks that its order is the same (refused
otherwise) and compares the all-8 dev rewards measured here with its N = 8 rows (differences are warnings).

Evidence (write_tool.Session.dev_eval, stack_check's evaluation unchanged: every rule on its own dev items, grader and
controls; the bfloat16 evaluation target only, stack_check.EvalModels):
  solo         each rule's own edit(s) at the recorded strength (must reproduce dev_reward_final; mismatches flagged)
  all          the 8 stored edits stacked (EvalTarget.set_stack: added one after another, each rounded to bfloat16)
  leave-one-out  for every rule j, the 7 others stacked, and each of the 7 graded: 8 x 7 = 56 rule evaluations
A table row (rule i): id, rule text (result.json default_sentence, cut at 300 characters), strength (edit_info.scales),
solo dev, stacked dev and retention (stacked / solo), broken items with all 8 installed (targets failing a/b, nearby
controls lost c/d, general controls lost e/f, override controls when the task has them), hurts others (sum over the other
rules of the POSITIVE rise of their dev reward when i is left out, as the design defines it, plus the net sum and the two
rules that rise most), hurt by (the two rules whose removal raises i most, and by how much), overlap (cosine similarity of
the rules' weight changes dW = sum over stack entries of scale x u v^T on every layer's down_proj, Frobenius inner product
summed over layers; the most similar other rule by |cos| and the mean |cos|). Dev questions' texts are not shown to the 2B.

Deciders (same table, same choices; results in decisions.json, consolidate_check's input format):
  algo     fixed before any result (design section 4): defer when hurts-others (positive sum) > the rule's own solo dev,
           the largest hurts-others first, at most 2; weight 2 when retention < 0.5, 0.5 when retention >= 0.85 and
           hurts-others >= 0.3, else 1; rank 2 / 4 / 8 for <= 3 / <= 6 / more included rules; never rewrites.
  llm      the 2B editor, one rule per request (a fresh conversation each time: system prompt + the whole table + the
           decisions so far + "call decide_rule exactly once, for R<i>"), then one set_rank request with all decisions:
           9 requests. Tools (OpenAI function format, parsed by session.parse_turn, the sessions' shared parser):
             decide_rule {rule_id enum R1..R8, action enum include|defer|rewrite, weight number enum 0.5|1|2,
                          rule_text string <= 400, reason string <= 200; required rule_id, action, weight;
                          additionalProperties false}
             set_rank    {rank integer enum 2|4|8; required}
           Accepted when the reply holds exactly one call of the asked tool, its arguments fit the schema, rule_id is
           the asked rule, the lengths hold, and a rewrite has a non-empty rule_text different from the rule's text.
           Otherwise the reason is told in one line and the request is made once more; a second failure takes the
           algorithm's value (for the rank: the algorithm's rank rule on the 2B's own included count) and is counted
           as a fallback. Coercions (not failures, recorded as `coerced`): a rewrite of a rule with solo dev >= 0.7 or
           beyond 1 rewrite -> include; a 5th defer -> include. 3 or more fallbacks of 9 -> "2B decision not
           established" (the consolidation may still run; the 2B's share is not read from it). A rewrite is passed to
           consolidate_check as an include in this first run (rewrite_status records it; the rewritten teacher is
           not built yet).
           Server: editor_server.py, unchanged (configs/editors.yaml: vLLM, qwen3_coder tool parser, qwen3 reasoning
           parser, gpu_memory_utilization 0.15 = 14.3 GiB of a 96 GiB card), started by this job as its child on the
           same card (--server-run own, default; it gets SIGTERM if this job dies) or an existing ready server run
           (--server-run <run id>). Requests as session.Editor sends them: thinking ON (chat_template_kwargs
           enable_thinking, editors.yaml qwen_enable_thinking), temperature 1, top_p 1, max_tokens = editors.yaml
           max_tokens_per_turn (8192), seed = (--llm-seed x 1000 + request index) mod 2^31, streamed, stall limit
           session.yaml editor_stall_timeout_s. Every request's tokens and seconds are recorded (2B GPU-hours).
  default  every rule included, weight 1, rank 4 (the design's plain "consolidation" arm).

Memory: phase 1 (evidence) holds the evaluation target only (stack_check9's peak 10.7 GiB allocated); this process is capped
at --eval-cap-gib (28) with torch.cuda.set_per_process_memory_fraction. The evaluation target is freed before the 2B
server starts (14.3 GiB budget), so the job's card share stays well under 45 GiB; the record has the in-process peaks, the
server's budget, the card's free memory before the server and after it is ready (their difference = the server's actual
use when nothing else changed on the card), and the estimate peak = max(phase 1 reserved, context + server).

Outputs (in the run folder, $RUN_DIR under run.py, else --run-dir):
  evidence.json      the group, every rule's table row, the leave-one-out delta matrix, the overlap matrix, the table text
                     the 2B reads, the reproduction checks
  decisions.json     {"deciders": {"algo": {rank, rules}, "llm": {...}, "default": {...}}, validity, agreement,
                     first_look}; a rule = {id, session, session_id, action, weight, source, ...}
  sleep_decide.json  args, timing, GPU-hours (evidence / 2B server wall / 2B busy / total), memory, warnings, first_look
  llm_calls.jsonl    every 2B request: messages' sizes, reasoning and content (cut), raw tool calls, parse result, tokens
  rows.jsonl, answers.jsonl   every evaluation's metrics and dev answers (cut to stack_check.ANSWER_CHARS)
  editor_server/     the child server's run folder (server.json, tokens.jsonl, vllm log, result.json)

Run (paths relative to the project folder):
  run.py --run-id 1.1_SLEEP_decide --job 1.0/tools/sleep_decide.py --experiment 1.1_SLEEP --kind check
         --editor qwen3.5-2b --gpus <UUID> -- --sessions <the 9 entries of 1.1_STACK_check9>
         --expect-commits e8ef3e7,597713a,d3e8239 --order-seed 0 --n 8
         --stack-record 1.0/runs/1.1_STACK_check9/stack_check.json
  --evidence <run>/evidence.json : decisions only, from an earlier table (no evaluation target is loaded)
  --no-llm : evidence and the algorithm only.  --dry-run : the group, overlap, prompt, tools and server command, no GPU.
  --smoke (or RUN_SMOKE=1): the first 3 rules of the group (3 x 2 leave-one-out evaluations, 4 2B requests).
"""
import argparse
import gc
import json
import os
import signal
import subprocess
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

TOOL, VERSION = "sleep_decide", "sleep-1"
TOOLS_DIR = Path(__file__).resolve().parent
DESIGN = "records/results/2026-12-03_잠_2B_결정_설계.md"
RULE_CHARS = 300                    # rule text shown per row (design section 1)
REWRITE_CHARS, REASON_CHARS = 400, 200
REWRITE_SOLO_BELOW, MAX_REWRITES, MAX_DEFERS = 0.7, 1, 4      # design section 2, acceptance 3 and 4 (first run)
NOT_ESTABLISHED = 3                 # fallbacks of 9 at which the 2B decision is "not established"
ALGO_MAX_DEFERS = 2
ALGO_LOW_KEPT, ALGO_HIGH_KEPT, ALGO_HURTS = 0.5, 0.85, 0.3
ACTIONS, WEIGHTS, RANKS = ("include", "defer", "rewrite"), (0.5, 1, 2), (2, 4, 8)
READ_VALID_MIN, READ_DIFFER_MIN, READ_SPREAD = 7, 2, 2.0    # design section 5's three readings
MEMORY_LIMIT_GIB = 45.0             # one card share incl. the 2B server (the request)
CONTEXT_ALLOWANCE_GIB = 1.0         # CUDA context of this process (not in torch's reserved numbers)
PORT_RANGE = (8960, 8999)           # own server's port (editor_server's per-editor range has only 5 ports)
EPS = 1e-9


def log(msg):
    print(f"[sleep {C.now_kst()}] {msg}", flush=True)


def gib(b):
    return round(b / 2**30, 3)


def rnd(x, n=4):
    return S.rnd(x, n)


def rank_for(n_included):
    """the algorithm's rank rule (design section 4)"""
    return 2 if n_included <= 3 else 4 if n_included <= 6 else 8


def canon_weight(w):
    w = float(w)
    return int(w) if w.is_integer() else w


def norm_text(t):
    return " ".join(str(t or "").split()).lower()


# ---------------------------------------------------------------- the group

def pick_group(sel, seed, n):
    """stack_check's order: the first n of np.random.default_rng(seed).permutation over the sorted sessions"""
    perm = np.random.default_rng(seed).permutation(len(sel)).tolist()
    return [sel[i] for i in perm[:n]]


def check_stack_record(path, seed, n, group):
    """the stack_check record's order must give the same group; returns (record, {session_id: N = n dev reward})"""
    rec = C.read_json(S.project_path(path))
    if not isinstance(rec, dict):
        sys.exit(f"refused: --stack-record {path} is not readable")
    order = (rec.get("orders") or {}).get(str(seed)) or []
    want = [s["session_id"] for s in group]
    if order[:n] != want:
        sys.exit(f"refused: --stack-record order {seed} {order[:n]} != this group {want}")
    rows = {x["session_id"]: x.get("dev_reward") for x in rec.get("rows") or []
            if x.get("order_seed") == seed and x.get("N") == n and "error" not in x}
    return rec, rows


# ---------------------------------------------------------------- edit overlap (no GPU)

def edit_overlap(group):
    """cosine similarity matrix of the rules' weight changes. Rule a's change on layer l is sum over its stack entries of
    scale x u v^T; <dW_a, dW_b> = sum over layers and entry pairs of s_a s_b (u_a . u_b)(v_a . v_b) (float64)"""
    def per_layer(s):
        d = {}
        for edits, scale in s["stack"]:
            for e in edits:
                d.setdefault(int(e["layer"]), []).append((float(scale), e["u"].double().flatten(), e["v"].double().flatten()))
        return d
    L = [per_layer(s) for s in group]

    def inner(a, b):
        tot = 0.0
        for layer, xs in a.items():
            for sa, ua, va in xs:
                for sb, ub, vb in b.get(layer, []):
                    tot += sa * sb * float(ua @ ub) * float(va @ vb)
        return tot
    n = len(group)
    G = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            G[i, j] = G[j, i] = inner(L[i], L[j])
    d = np.sqrt(np.clip(np.diag(G), 0.0, None))
    cos = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cos[i, j] = G[i, j] / (d[i] * d[j]) if d[i] > 0 and d[j] > 0 else 0.0
    return cos, d


# ---------------------------------------------------------------- the table

def broken_counts(by_group, target_group):
    t = (by_group or {}).get(target_group) or {}
    out = {"target_failed": int(t.get("count", 0)) - int(t.get("successes", 0)), "target_count": int(t.get("count", 0))}
    for g, k in (("nearby_controls", "nearby"), ("general_controls", "general"), ("override_controls", "override")):
        b = (by_group or {}).get(g)
        if b is not None:
            out[f"{k}_lost"] = int(b["base_successes"]) - int(b["retained"])
            out[f"{k}_base"] = int(b["base_successes"])
    return out


def build_table(group, ids, full, loo, cos):
    """rows of the evidence table. full[k] = metrics of rule k with all rules stacked; loo[(j, i)] = metrics of rule i
    with every rule but j stacked. delta[j, i] = dev_i(without j) - dev_i(all)"""
    n = len(group)
    delta = np.zeros((n, n))
    for (j, i), m in loo.items():
        d = (m["dev_reward"] or 0.0) - (full[i]["dev_reward"] or 0.0)
        delta[j, i] = 0.0 if abs(d) < EPS else d
    table = []
    for k, s in enumerate(group):
        others = [i for i in range(n) if i != k]
        solo, stk = s["solo"]["dev_reward"], full[k]["dev_reward"]
        gains = sorted(((delta[k, i], i) for i in others if delta[k, i] > EPS), key=lambda x: (-x[0], x[1]))
        hurt = sorted(((delta[j, k], j) for j in others if delta[j, k] > EPS), key=lambda x: (-x[0], x[1]))
        most = max(((cos[k, j], j) for j in others), key=lambda x: (abs(x[0]), -x[1])) if others else None
        text = str((s["result"] or {}).get("default_sentence") or "")
        table.append({
            "id": ids[k], "position": k, "session_id": s["session_id"], "entry": s["entry"], "run_id": s["run_id"],
            "task": s["task"], "episode": s["episode"], "episode_id": s["episode_id"],
            "rule_text": " ".join(text.split())[:RULE_CHARS], "rule_text_full": text, "rule_text_chars": len(text),
            "strength": [S.rnd(x, 4) for x in s["edit_info"]["scales"]], "ks": s["ks"],
            "solo_dev": rnd(solo), "solo_dev_recorded": rnd(s["dev_reward_final"]),
            "solo_reproduces_record": s["reproduction"]["match"],
            "stacked_dev": rnd(stk), "retention": rnd(S.ratio(stk, solo)),
            "stacked_target_success": rnd(full[k]["target_success"]), "stacked_general_kept": rnd(full[k]["general_kept"]),
            "stacked_nearby_kept": rnd(full[k]["nearby_kept"]),
            "broken": broken_counts(full[k]["by_group"], s["sess"].task.target_group),
            "hurts_others": {"sum_positive": rnd(sum(d for d, _ in gains)), "net": rnd(sum(delta[k, i] for i in others)),
                             "top": [{"id": ids[i], "delta": rnd(d)} for d, i in gains[:2]]},
            "hurt_by": {"sum_positive": rnd(sum(d for d, _ in hurt)),
                        "top": [{"id": ids[j], "delta": rnd(d)} for d, j in hurt[:2]]},
            "overlap": {"most": {"id": ids[most[1]], "cos": rnd(most[0])} if most else None,
                        "mean_abs_cos": rnd(S.mean([abs(cos[k, j]) for j in others]))},
            "delta_of_others_when_removed": {ids[i]: rnd(delta[k, i]) for i in others},
            "dev_without": {ids[j]: rnd(loo[(j, k)]["dev_reward"]) for j in others if (j, k) in loo}})
    return table, delta


def q(x, fmt="{:.2f}"):
    return "?" if x is None else fmt.format(x)


def table_line(r):
    """one row as the 2B reads it (design section 1's form)"""
    b = r.get("broken")
    st = r.get("strength") or []
    ret = r.get("retention")
    kept = q(None if ret is None else 100.0 * ret, "{:.0f}%")
    parts = [r["id"], 'rule: "' + str(r["rule_text"]) + '"', "strength " + ("+".join(f"{x:g}" for x in st) if st else "?"),
             "solo " + q(r.get("solo_dev")), "stacked " + q(r.get("stacked_dev")) + " (kept " + kept + ")"]
    if b:
        br = "broken: target %d/%d" % (b["target_failed"], b["target_count"])
        for k in ("nearby", "general", "override"):
            if k + "_lost" in b:
                br += ", %s %d/%d" % (k, b[k + "_lost"], b[k + "_base"])
        parts.append(br)
    else:
        parts.append("broken: ?")
    h = r.get("hurts_others")
    if h:
        top = ", ".join(f"{x['id']} +{x['delta']:.2f}" for x in h["top"]) or "none"
        parts.append(f"hurts others: {h['sum_positive']:.2f} (most: {top})")
    else:
        parts.append("hurts others: ? (most: ?, ?)")
    hb = r.get("hurt_by")
    parts.append("hurt by: " + ((", ".join(f"{x['id']} +{x['delta']:.2f}" for x in hb["top"]) or "none") if hb else "?"))
    o = (r.get("overlap") or {}).get("most")
    parts.append(f"overlaps most: {o['id']} {o['cos']:+.2f}" if o else "overlaps most: ?")
    return " | ".join(parts)


# ---------------------------------------------------------------- deciders

def algo_decide(table):
    """design section 4, fixed before any result"""
    hurts = {r["id"]: r["hurts_others"]["sum_positive"] or 0.0 for r in table}
    solo = {r["id"]: r["solo_dev"] or 0.0 for r in table}
    cand = [r for r in table if hurts[r["id"]] > solo[r["id"]] + EPS]
    cand.sort(key=lambda r: (-hurts[r["id"]], -(hurts[r["id"]] - solo[r["id"]]), r["position"]))
    defer = [r["id"] for r in cand[:ALGO_MAX_DEFERS]]
    rules = []
    for r in table:
        rid, ret, h = r["id"], r["retention"], hurts[r["id"]]
        if ret is not None and ret < ALGO_LOW_KEPT:
            w, why_w = 2, f"retention {ret:.2f} < {ALGO_LOW_KEPT}"
        elif ret is not None and ret >= ALGO_HIGH_KEPT and h >= ALGO_HURTS:
            w, why_w = 0.5, f"retention {ret:.2f} >= {ALGO_HIGH_KEPT} and hurts others {h:.2f} >= {ALGO_HURTS}"
        else:
            w, why_w = 1, "otherwise"
        if rid in defer:
            act, why_a = "defer", f"hurts others {h:.2f} > solo {solo[rid]:.2f} (one of the {ALGO_MAX_DEFERS} largest)"
        elif any(rid == c["id"] for c in cand):
            act, why_a = "include", f"hurts others {h:.2f} > solo {solo[rid]:.2f} but not among the {ALGO_MAX_DEFERS} largest"
        else:
            act, why_a = "include", f"hurts others {h:.2f} <= solo {solo[rid]:.2f}"
        rules.append({"id": rid, "session": r["entry"], "session_id": r["session_id"], "action": act, "weight": w,
                      "source": "algo", "why": f"{why_a}; weight: {why_w}"})
    n_inc = sum(1 for x in rules if x["action"] != "defer")
    return {"decider": "algo", "rank": rank_for(n_inc), "rank_why": f"{n_inc} included -> rank {rank_for(n_inc)} "
            f"(<= 3: 2, <= 6: 4, else 8)", "rules": rules}


def default_decide(table):
    return {"decider": "default", "rank": 4, "rank_why": "the design's plain consolidation arm: all included, weight 1, rank 4",
            "rules": [{"id": r["id"], "session": r["entry"], "session_id": r["session_id"], "action": "include",
                       "weight": 1, "source": "default"} for r in table]}


def decide_tool(ids):
    return {"type": "function", "function": {
        "name": "decide_rule",
        "description": "Decide one rule of the evidence table: include, defer or rewrite it, and its loss weight.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "properties": {"rule_id": {"type": "string", "enum": list(ids)},
                                      "action": {"type": "string", "enum": list(ACTIONS)},
                                      "weight": {"type": "number", "enum": list(WEIGHTS)},
                                      "rule_text": {"type": "string", "maxLength": REWRITE_CHARS},
                                      "reason": {"type": "string", "maxLength": REASON_CHARS}},
                       "required": ["rule_id", "action", "weight"]}}}


def rank_tool():
    return {"type": "function", "function": {
        "name": "set_rank", "description": "Set the rank (size per layer) of the merged edit.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "properties": {"rank": {"type": "integer", "enum": list(RANKS)}}, "required": ["rank"]}}}


def system_prompt(display, ids):
    n = len(ids)
    return (
        f"You are {display}. You decide how {n} stored weight edits of a language model (Gemma 3 4B IT) are merged during "
        "one \"sleep\".\n\n"
        f"Each rule {ids[0]}-{ids[-1]} has its own stored edit: a small change of the model's weights, written for that rule "
        "alone. Installing all of them together erases most of them. The sleep therefore trains ONE new low-rank edit per "
        "layer that imitates each included rule's own edit on that rule's training questions, while keeping the original "
        "answers on control questions (questions a rule must not change). You decide what goes into that training.\n\n"
        "For each rule you call decide_rule once:\n"
        "- action \"include\": train it into the merged edit.\n"
        "- action \"defer\": leave it out of this sleep; it stays stored for a later sleep, but it does not work after "
        f"this one. At most {MAX_DEFERS} defers.\n"
        "- action \"rewrite\": include it with a clearer rule sentence given in rule_text (at most "
        f"{REWRITE_CHARS} characters). Only for a rule whose solo score is below {REWRITE_SOLO_BELOW:.2f}, at most "
        f"{MAX_REWRITES} per sleep.\n"
        "- weight 0.5, 1 or 2: the rule's share of the training loss compared with the other included rules (the weights "
        "are rescaled to mean 1, so only their ratios matter). Ignored for defer.\n"
        f"- reason: optional, at most {REASON_CHARS} characters.\n"
        "After the rules you call set_rank once: rank 2, 4 or 8 = the size of the merged edit per layer. Rank 8 can hold "
        "eight stored edits exactly; a smaller rank is a tighter merge.\n\n"
        "Goal: as many rules as possible working after the sleep on new questions, with their control questions "
        "unchanged.\n\n"
        "Columns of the evidence table (development questions; a score is between 0 and 1, and 1 means the rule's target "
        "answers appear and its control questions keep their original answers):\n"
        "- strength: the scale at which the rule's stored edit is installed (1 or 2).\n"
        "- solo: score with only this rule's edit installed. stacked: score with all the stored edits installed "
        "together; kept = stacked / solo.\n"
        "- broken (all edits installed): target questions failing, nearby controls lost, general controls lost (each as "
        "count / total).\n"
        "- hurts others: total rise of the other rules' scores when this rule's edit is taken out of the stack (in "
        "brackets the rules that rise most).\n"
        "- hurt by: the rules whose removal raises this rule's score most.\n"
        "- overlaps most: cosine similarity between this edit's weight change and the most similar other edit (0 = "
        "unrelated, 1 = same direction, negative = opposite).")


def summary_of(decided):
    return "; ".join(f"{d['id']} {d['action']}" + ("" if d["action"] == "defer" else f" weight {d['weight']:g}")
                     for d in decided) or "none yet"


def rule_message(lines, decided, rid, used, error):
    msg = ("Evidence table:\n" + "\n".join(lines) + f"\n\nDecisions so far: {summary_of(decided)}.\n"
           f"Defers used: {used['defer']} of at most {MAX_DEFERS}. Rewrites used: {used['rewrite']} of at most "
           f"{MAX_REWRITES}.\n\n")
    if error:
        msg += f"Your previous reply for {rid} was not accepted: {error}.\n"
    return msg + f"Now call decide_rule exactly once, for {rid}."


def rank_message(lines, decided, error):
    n_inc = sum(1 for d in decided if d["action"] != "defer")
    msg = ("Evidence table:\n" + "\n".join(lines) + f"\n\nYour decisions: {summary_of(decided)}.\n"
           f"Included rules (include or rewrite): {n_inc} of {len(decided)}.\n\n")
    if error:
        msg += f"Your previous reply was not accepted: {error}.\n"
    return msg + "Now call set_rank exactly once."


def check_rule_call(calls, rid, row):
    """(decision, None) or (None, reason) -- schema, types and enums were checked by session.parse_turn"""
    if len(calls) != 1:
        return None, f"exactly one decide_rule call is needed (got {len(calls)})"
    a = calls[0]["args"]
    if a.get("rule_id") != rid:
        return None, f"rule_id must be {rid} (got {a.get('rule_id')!r})"
    text = a.get("rule_text") or ""
    if len(text) > REWRITE_CHARS:
        return None, f"rule_text is longer than {REWRITE_CHARS} characters"
    if len(a.get("reason") or "") > REASON_CHARS:
        return None, f"reason is longer than {REASON_CHARS} characters"
    if a["action"] == "rewrite":
        if not text.strip():
            return None, "rewrite needs a non-empty rule_text"
        if norm_text(text) in (norm_text(row["rule_text"]), norm_text(row["rule_text_full"])):
            return None, "rule_text must differ from the rule's current text"
    return {"action": a["action"], "weight": canon_weight(a["weight"]),
            "rule_text": text.strip() if a["action"] == "rewrite" else None, "reason": a.get("reason")}, None


def check_rank_call(calls):
    if len(calls) != 1:
        return None, f"exactly one set_rank call is needed (got {len(calls)})"
    return int(calls[0]["args"]["rank"]), None


def llm_decide(ed, table, lines, algo, display, max_tokens, seed0, calls_path, prog):
    """the 2B decider: 8 decide_rule requests and one set_rank request, each retried once, then the algorithm's value"""
    import session as SE
    ids = [r["id"] for r in table]
    sysmsg = system_prompt(display, ids)
    tools_rule, tools_rank = [decide_tool(ids)], [rank_tool()]
    algo_by = {r["id"]: r for r in algo["rules"]}
    st = {"k": 0, "tok_in": 0, "tok_out": 0, "busy_s": 0.0, "infra_streak": 0, "server_down": False, "infra_errors": 0}

    def ask(user, tools, tag, attempt):
        seed = (seed0 * 1000 + st["k"]) % (2 ** 31)
        rec = {"request": st["k"], "tag": tag, "attempt": attempt, "seed": seed, "at": C.now_kst(),
               "user_chars": len(user), "system_chars": len(sysmsg)}
        st["k"] += 1
        if st["server_down"]:
            rec["error"] = "not sent: the server failed twice in a row"
            S.append_jsonl(calls_path, rec)
            return None, rec["error"], rec
        t0 = time.time()
        try:
            resp = ed.chat([{"role": "system", "content": sysmsg}, {"role": "user", "content": user}], tools,
                           max_tokens, seed)
        except Exception as ex:                                        # noqa: BLE001  (infrastructure; recorded)
            st["infra_errors"] += 1
            st["infra_streak"] += 1
            st["server_down"] = st["infra_streak"] >= 2
            rec.update(error=f"{type(ex).__name__}: {str(ex)[:600]}", seconds=round(time.time() - t0, 2))
            S.append_jsonl(calls_path, rec)
            return None, f"the request failed ({type(ex).__name__})", rec
        st["infra_streak"] = 0
        u = resp.get("usage") or {}
        st["tok_in"] += int(u.get("prompt_tokens") or 0)
        st["tok_out"] += int(u.get("completion_tokens") or 0)
        st["busy_s"] += float(resp.get("seconds") or 0.0)
        kind, cl, reason, cat = SE.parse_turn(resp, tools, lambda p: None)
        if kind == "final":
            reason = f"no tool call was made; call {tools[0]['function']['name']} exactly once"
        rec.update(seconds=resp.get("seconds"), prompt_tokens=u.get("prompt_tokens"),
                   completion_tokens=u.get("completion_tokens"), finish_reason=resp.get("finish_reason"),
                   reasoning_chars=len(resp.get("reasoning") or ""), reasoning=(resp.get("reasoning") or "")[:12000],
                   content=(resp.get("content") or "")[:4000], tool_calls_raw=resp.get("tool_calls"),
                   parse_kind=kind, parse_category=cat, parse_reason=reason, calls=cl if kind == "calls" else None,
                   transport_attempts=resp.get("attempts"))
        S.append_jsonl(calls_path, rec)
        prog.update(editor_tokens_in=st["tok_in"], editor_tokens_out=st["tok_out"], last_progress_at=C.now_kst())
        return (cl if kind == "calls" else None), reason, rec

    decided, used = [], {"defer": 0, "rewrite": 0}
    for r in table:
        rid, errors, dec, n_att = r["id"], [], None, 0
        for attempt in (1, 2):
            n_att = attempt
            calls, reason, _ = ask(rule_message(lines, decided, rid, used, errors[-1] if errors else None), tools_rule,
                                   rid, attempt)
            if calls is not None:
                dec, reason = check_rule_call(calls, rid, r)
            if dec is not None:
                break
            errors.append(reason or "invalid reply")
        if dec is not None:
            src, proposed = "2b", dict(dec)
        else:
            a = algo_by[rid]
            dec = {"action": a["action"], "weight": a["weight"], "rule_text": None, "reason": None}
            src, proposed = "fallback", None
        coerced = None
        if dec["action"] == "rewrite":
            if (r["solo_dev"] or 0.0) >= REWRITE_SOLO_BELOW:
                coerced = f"rewrite allowed only for solo dev < {REWRITE_SOLO_BELOW} (solo {r['solo_dev']}): include"
            elif used["rewrite"] >= MAX_REWRITES:
                coerced = f"at most {MAX_REWRITES} rewrite per sleep: include"
        if dec["action"] == "defer" and used["defer"] >= MAX_DEFERS:
            coerced = f"at most {MAX_DEFERS} defers: include"
        if coerced:
            dec = dict(dec, action="include", rule_text=None)
        used[dec["action"]] = used.get(dec["action"], 0) + 1
        d = {"id": rid, "session": r["entry"], "session_id": r["session_id"], "action": dec["action"],
             "weight": dec["weight"], "source": src, "attempts": n_att, "errors": errors, "coerced": coerced,
             "reason": dec.get("reason")}
        if proposed is not None and coerced:
            d["proposed"] = proposed
        if dec["action"] == "rewrite":
            d.update(rule_text=dec["rule_text"], teacher_session=None,
                     rewrite_status="first run: consolidate_check treats it as include (no rewritten teacher yet)")
        if src == "fallback":
            d["fallback_from"] = "algo"
        decided.append(d)
        log(f"2B {rid}: {d['action']} weight {d['weight']} ({src}, {n_att} request(s)"
            f"{', coerced: ' + coerced if coerced else ''}{', errors: ' + ' | '.join(errors) if errors else ''})")

    errors, rank, n_att = [], None, 0
    for attempt in (1, 2):
        n_att = attempt
        calls, reason, _ = ask(rank_message(lines, decided, errors[-1] if errors else None), tools_rank, "rank", attempt)
        if calls is not None:
            rank, reason = check_rank_call(calls)
        if rank is not None:
            break
        errors.append(reason or "invalid reply")
    n_inc = sum(1 for d in decided if d["action"] != "defer")
    rank_rec = {"rank": rank, "source": "2b", "attempts": n_att, "errors": errors}
    if rank is None:
        rank = rank_for(n_inc)
        rank_rec.update(rank=rank, source="fallback", fallback_rule=f"algorithm's rank rule on the 2B's {n_inc} included",
                        algo_rank_of_its_own_set=algo["rank"])
    log(f"2B rank: {rank} ({rank_rec['source']}, {n_att} request(s){', errors: ' + ' | '.join(errors) if errors else ''})")
    decs = [(d["source"], d["attempts"]) for d in decided] + [(rank_rec["source"], n_att)]
    n_fb = sum(1 for s, _ in decs if s == "fallback")
    validity = {"n_decisions": len(decs), "valid": len(decs) - n_fb, "valid_first_request": sum(1 for s, a in decs if s == "2b" and a == 1),
                "valid_after_retry": sum(1 for s, a in decs if s == "2b" and a == 2), "fallback": n_fb,
                "coerced": sum(1 for d in decided if d["coerced"]), "requests": st["k"], "infra_errors": st["infra_errors"],
                "server_down": st["server_down"], "established": n_fb < NOT_ESTABLISHED,
                "rule": f"{NOT_ESTABLISHED} or more fallbacks of {len(decs)} -> the 2B decision is not established"}
    return {"decider": "llm", "rank": rank, "rank_decision": rank_rec, "rules": decided, "validity": validity,
            "tokens": {"prompt": st["tok_in"], "completion": st["tok_out"]}, "busy_seconds": round(st["busy_s"], 2),
            "system_prompt": sysmsg, "tools": tools_rule + tools_rank, "max_tokens": max_tokens, "seed": seed0}


def agreement(algo, llm):
    diffs = []
    for a, b in zip(algo["rules"], llm["rules"]):
        same = a["action"] == b["action"] and (a["action"] == "defer" or float(a["weight"]) == float(b["weight"]))
        if not same:
            diffs.append({"id": a["id"], "algo": [a["action"], a["weight"]], "llm": [b["action"], b["weight"]],
                          "llm_source": b["source"]})
    rank_same = algo["rank"] == llm["rank"]
    return {"n_decisions": len(algo["rules"]) + 1, "n_differ": len(diffs) + (0 if rank_same else 1),
            "n_action_differ": sum(1 for x in diffs if x["algo"][0] != x["llm"][0]), "rank": {"algo": algo["rank"],
            "llm": llm["rank"], "same": rank_same}, "differences": diffs,
            "note": "a decision differs when the action differs, or the weight differs and neither is a defer"}


def first_look(table, llm, agree, smoke):
    hs = [r["hurts_others"]["sum_positive"] or 0.0 for r in table]
    mx, mn = max(hs), min(hs)
    even = mx <= EPS or (mn > EPS and mx < READ_SPREAD * mn)
    q1 = {"hurts_others_max": rnd(mx), "hurts_others_min": rnd(mn),
          "max_over_min": rnd(mx / mn) if mn > EPS else ("inf" if mx > EPS else None), "evenly_spread": even,
          "reading": ("interference is spread evenly (max < 2 x min): deferring is a question of how many, not which"
                      if even else "hurts-others differs between rules (max >= 2 x min): which rules to defer matters")}
    out = {"q1_hurts_spread": q1, "smoke": smoke}
    if llm is None:
        out["next"] = "no 2B decisions in this run"
        return out
    v = llm["validity"]
    q2 = {"valid": v["valid"], "of": v["n_decisions"], "holds": v["valid"] >= READ_VALID_MIN, "rule": f">= {READ_VALID_MIN} of 9"}
    q3 = {"n_differ": agree["n_differ"], "holds": agree["n_differ"] >= READ_DIFFER_MIN, "rule": f">= {READ_DIFFER_MIN} of 9"}
    out.update(q2_llm_valid=q2, q3_llm_vs_algo=q3, llm_established=v["established"])
    out["next"] = ("2 and 3 hold: launch section 4 (consolidation arms) as written" if q2["holds"] and q3["holds"] else
                   "2 fails: fix the prompt once and ask again (--evidence reuses this table)" if not q2["holds"] else
                   "3 fails: thresholds suffice on this group; no 6 consolidations; move to the 15-rule group")
    if smoke:
        out["next"] = "smoke: readings are not read (" + out["next"] + ")"
    return out


# ---------------------------------------------------------------- the 2B server

def _die_with_parent():
    """the server child gets SIGTERM when this job dies (Linux prctl PR_SET_PDEATHSIG = 1); editor_server then stops vLLM"""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGTERM), 0, 0, 0)
    except Exception:                                                  # noqa: BLE001  (not Linux: no parent-death signal)
        pass


class OwnServer:
    """editor_server.py (the queue's server job, unchanged) as this job's child, on this job's card"""

    def __init__(self, out, editor, common, port):
        self.dir, self.editor, self.common, self.port = out / "editor_server", editor, common, port
        self.proc, self.t0, self.logf = None, None, None

    def cmd(self, dry=False):
        c = [sys.executable, str(TOOLS_DIR / "editor_server.py"), "--run-dir", str(self.dir), "--config",
             str(C.V / "configs" / "editors.yaml"), "--editor", self.editor]
        if self.port:
            c += ["--port", str(self.port)]
        return c + (["--dry-run"] if dry else [])

    def start(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in ("stop", "server.json", "result.json"):
            (self.dir / f).unlink(missing_ok=True)
        env = dict(os.environ, RUN_PROGRESS=str(self.dir / "progress.json"), RUN_DIR=str(self.dir))
        self.logf = open(self.dir / "log.txt", "ab")
        self.t0 = time.time()
        self.proc = subprocess.Popen(self.cmd(), cwd=str(C.ROOT), env=env, stdin=subprocess.DEVNULL, stdout=self.logf,
                                     stderr=subprocess.STDOUT, preexec_fn=_die_with_parent)
        log(f"2B server: editor_server pid {self.proc.pid}: {' '.join(self.cmd())}")
        limit = float(self.common.get("server_ready_limit_s", 1800)) + 120
        while True:
            info = C.read_json(self.dir / "server.json", {}) or {}
            if info.get("state") == "ready":
                return info
            if info.get("state") == "failed" or self.proc.poll() is not None:
                raise RuntimeError(f"2B server not ready: state {info.get('state')}, reason {info.get('reason')}, "
                                   f"exit {self.proc.poll()}")
            if time.time() - self.t0 > limit:
                raise RuntimeError(f"2B server not ready after {time.time() - self.t0:.0f} s")
            time.sleep(5)

    def stop(self, hard=False):
        if self.proc is None:
            return None
        if self.proc.poll() is None and not hard:
            (self.dir / "stop").write_text(C.now_kst() + " sleep_decide: decisions done\n")
            t1 = time.time()
            while self.proc.poll() is None and time.time() - t1 < 120:
                time.sleep(1)
        if self.proc.poll() is None:
            self.proc.terminate()                                      # our own child; it stops vLLM's process group
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.logf:
            self.logf.close()
        res = C.read_json(self.dir / "result.json", {}) or {}
        return {"exit_code": self.proc.returncode, "wall_s": round(time.time() - self.t0, 1),
                **{k: res.get(k) for k in ("status", "ready_s", "gpu_hours", "idle_gpu_hours", "editor_tokens_in",
                                           "editor_tokens_out", "stopped_because", "kv_cache", "port")}}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="the output folder (run.py passes its run folder)")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse this run folder's evidence.json (decisions again)")
    ap.add_argument("--dry-run", action="store_true", help="group, overlap, prompt, tools, server command; no GPU")
    ap.add_argument("--sessions", default="", help="comma-separated session folders or <run_id>/<session_id> (stack_check's)")
    ap.add_argument("--expect-commits", default="", help="comma-separated commit prefixes; other runs' sessions are left out")
    ap.add_argument("--order-seed", type=int, default=0, help="stack_check order seed of the group")
    ap.add_argument("--n", type=int, default=8, help="the group = the first n rules of that order")
    ap.add_argument("--stack-record", default="", help="stack_check.json whose order must give the same group")
    ap.add_argument("--evidence", default="", help="evidence.json of an earlier run: decisions only, no evaluation target")
    ap.add_argument("--no-llm", action="store_true", help="evidence and the algorithm only")
    ap.add_argument("--editor", default="qwen3.5-2b", help="key of configs/editors.yaml")
    ap.add_argument("--server-run", default="own", help="'own' (start editor_server.py here) or a ready server run id")
    ap.add_argument("--port", type=int, default=None, help="own server's port (default: a free one in 8960-8998)")
    ap.add_argument("--llm-seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=None, help="per request (default editors.yaml max_tokens_per_turn)")
    ap.add_argument("--eval-cap-gib", type=float, default=28.0, help="CUDA memory cap of this process (evaluation target)")
    args, _ = ap.parse_known_args([x for x in sys.argv[1:] if x != "--"])
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    out = S.project_path(args.run_dir)
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "decisions.json").exists():
            sys.exit(f"refused: {out}/decisions.json exists; use a new run folder")
        if resume and not args.evidence and (out / "evidence.json").exists():
            args.evidence = str(out / "evidence.json")
    if args.n < 1 or (not args.evidence and not args.sessions):
        sys.exit("refused: --sessions (or --evidence) and --n >= 1 are needed")
    expect = [c.strip() for c in args.expect_commits.split(",") if c.strip()]
    ecfg_all = C.load_yaml(C.V / "configs" / "editors.yaml")
    if args.editor not in ecfg_all["editors"]:
        sys.exit(f"refused: unknown editor {args.editor!r}")
    ecfg, common = ecfg_all["editors"][args.editor], ecfg_all["common"]
    max_tokens = args.max_tokens or int(common["max_tokens_per_turn"])
    stall_s = float((C.load_yaml(C.V / "configs" / "session.yaml") or {}).get("editor_stall_timeout_s", 900))
    t_start = time.time()
    warnings, errors = [], 0
    stack_rows = {}

    # ---- the group
    ev_in = None
    if args.evidence:
        ev_in = C.read_json(S.project_path(args.evidence))
        if not isinstance(ev_in, dict) or not ev_in.get("table"):
            sys.exit(f"refused: --evidence {args.evidence} has no table")
        table = ev_in["table"]
        group = None
        log(f"evidence reused from {args.evidence}: {len(table)} rules")
    else:
        sel, skipped = S.load_sessions([e.strip() for e in args.sessions.split(",") if e.strip()], expect)
        for s in skipped:
            log(f"left out: {s['entry']}: {s['reason']}")
        if len(sel) < args.n:
            sys.exit(f"refused: {len(sel)} usable sessions < --n {args.n}; left out: "
                     f"{json.dumps([(s['entry'], s['reason']) for s in skipped], ensure_ascii=False)[:2000]}")
        group = pick_group(sel, args.order_seed, args.n)
        if args.stack_record:
            _, stack_rows = check_stack_record(args.stack_record, args.order_seed, args.n, group)
        if smoke:
            group = group[:3]
        table = None
    ids = [f"R{k + 1}" for k in range(len(group if group is not None else table))]
    if group is not None:
        log("group (order seed %d, first %d): %s" % (args.order_seed, len(group),
            ", ".join(f"{i}={s['task']}:{s['episode']}" for i, s in zip(ids, group))))
    srv = OwnServer(out, args.editor, common, args.port) if args.server_run == "own" else None

    if args.dry_run:
        cos, norms = edit_overlap(group) if group is not None else (None, None)
        rows = table or [{"id": i, "rule_text": " ".join(str((s["result"] or {}).get("default_sentence") or "").split())[:RULE_CHARS],
                          "strength": s["edit_info"]["scales"],
                          "overlap": {"most": None}} for i, s in zip(ids, group)]
        if cos is not None:
            for k, r in enumerate(rows):
                o = [(cos[k, j], j) for j in range(len(rows)) if j != k]
                if o:
                    c, j = max(o, key=lambda x: (abs(x[0]), -x[1]))
                    r["overlap"] = {"most": {"id": ids[j], "cos": rnd(c)}}
        lines = [table_line(r) for r in rows]
        print(json.dumps({"group": [{"id": i, "session": s["entry"], "task": s["task"], "episode": s["episode"],
                                     "scales": s["edit_info"]["scales"]} for i, s in zip(ids, group)] if group else None,
                          "stack_record_rows": stack_rows, "overlap_cos": None if cos is None else np.round(cos, 4).tolist(),
                          "edit_norms": None if norms is None else np.round(norms, 4).tolist(),
                          "system_prompt": system_prompt(ecfg["display_name"], ids), "table_preview": lines,
                          "tools": [decide_tool(ids), rank_tool()], "max_tokens": max_tokens, "stall_s": stall_s,
                          "server": "own: " + " ".join(srv.cmd()) if srv else f"existing run {args.server_run}",
                          "server_budget_gib": round(float(ecfg["gpu_memory_utilization"]) * 96.0, 1),
                          "planned_evaluations": None if group is None else
                          {"base_and_solo": 2 * len(group), "all": len(group), "leave_one_out": len(group) * (len(group) - 1)}},
                         ensure_ascii=False, indent=1))
        if srv:
            subprocess.run(srv.cmd(dry=True), cwd=str(C.ROOT))
        return 0

    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    n = len(ids)
    planned = (0 if group is None else 3 * n + n * (n - 1)) + (0 if args.no_llm else n + 1)
    prog.update(stage="load", n=planned, k=0, errors=0, last_progress_at=C.now_kst())
    k_done = 0

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst())

    term = {"sig": False}

    def on_term(*_):                                   # run.py forwards SIGTERM and kills 5 s later: stop the server hard
        term["sig"] = True
        raise KeyboardInterrupt("SIGTERM")
    signal.signal(signal.SIGTERM, on_term)
    memory ={"limit_gib": MEMORY_LIMIT_GIB, "cuda_context_allowance_gib": CONTEXT_ALLOWANCE_GIB}
    timing = {}
    total_mem = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    memory["card_total_gib"] = gib(total_mem)
    server_budget = float(ecfg["gpu_memory_utilization"]) * total_mem
    memory["server_budget_gib"] = gib(server_budget)

    def cap_memory():
        if total_mem:
            frac = min(0.8, args.eval_cap_gib * 2**30 / total_mem)
            for i in range(torch.cuda.device_count()):
                torch.cuda.set_per_process_memory_fraction(frac, i)
            return round(frac, 4)
        return None

    rows_path, ans_path, calls_path = out / "rows.jsonl", out / "answers.jsonl", out / "llm_calls.jsonl"
    evidence = None
    t_ev0 = time.time()
    rec_extra = {}
    try:
        # ---- phase 1: the evidence table (no training)
        if group is not None:
            for p in (rows_path, ans_path):
                p.unlink(missing_ok=True)
            C.apply_gpu_cap(log)
            memory["eval_cap_fraction"] = cap_memory()
            import write_tool as W
            tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
            budget = dict(tcfg["budget"])
            models = S.EvalModels(prog, W)
            timing["load"] = round(time.time() - t_ev0, 1)
            log(f"evaluation target loaded on {device} in {timing['load']} s; max_memory_allocated "
                f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
            for k, s in enumerate(group):
                tag = s["session_id"]
                fam = s["task"]
                ref = {"source": A.source_of(fam), "family": fam, "split": s["split"], "episode_seed": int(s["episode"])}
                t0 = time.time()
                task = T.make_task(ref, tcfg["items"])
                if task.task_id != s["episode_id"]:
                    raise RuntimeError(f"{tag}: rebuilt task_id {task.task_id} != recorded episode_id {s['episode_id']}")
                if task.source != s["task_source"]:
                    warnings.append(f"{tag}: rebuilt task source {task.source} != recorded {s['task_source']}")
                sess = W.Session(models, tcfg, task, int(s["seed"]), budget, log=lambda m, tag=tag: log(f"[{tag}] {m}"))
                cap_memory()                           # Session applies the opt memory guard (0.5 of the card): ours again
                s["seconds_base"] = round(time.time() - t0, 2)
                S.append_jsonl(ans_path, {"kind": "base", "session_id": tag, "answers": {i: a[:S.ANSWER_CHARS] for i, a in sess.base_dev.items()}})
                tick(f"base {ids[k]}")
                t1 = time.time()
                solo_out, r = sess.dev_eval(S.entries(s))
                s.update(sess=sess, task_ref=ref, solo=S.metrics(r), reproduction=S.compare_recorded(s["result"], r),
                         seconds_solo=round(time.time() - t1, 2), n_dev_items={g: len(sess.dev[g]) for g in task.groups})
                S.append_jsonl(ans_path, {"kind": "solo", "session_id": tag, "answers": {i: a[:S.ANSWER_CHARS] for i, a in solo_out.items()}})
                rep = s["reproduction"]
                if not rep["match"]:
                    warnings.append(f"{tag}: solo dev evaluation does not reproduce the record ({sorted(rep['differences'])})")
                log(f"{ids[k]} {tag}: solo dev {rnd(r['reward'])} (recorded {rnd(s['dev_reward_final'])}"
                    f"{'' if rep['match'] else ', MISMATCH'}); {s['seconds_base']} + {s['seconds_solo']} s")
                tick(f"solo {ids[k]}")

            def evaluate(kind, left_out, stack):
                res = {}
                for i, s in enumerate(group):
                    if i == left_out:
                        continue
                    t1 = time.time()
                    o, r = s["sess"].dev_eval(stack)
                    m = S.metrics(r)
                    res[i] = m
                    row = {"kind": kind, "left_out": None if left_out is None else ids[left_out], "rule": ids[i],
                           "session_id": s["session_id"], **{k: (rnd(v) if k != "by_group" else v) for k, v in m.items()},
                           "solo_dev": rnd(s["solo"]["dev_reward"]), "seconds": round(time.time() - t1, 2)}
                    S.append_jsonl(rows_path, row)
                    S.append_jsonl(ans_path, {"kind": kind, "left_out": row["left_out"], "rule": ids[i],
                                              "answers": {x: a[:S.ANSWER_CHARS] for x, a in o.items()}})
                    tick(f"{kind} {'-' + ids[left_out] + ' ' if left_out is not None else ''}{ids[i]}")
                return res
            full = evaluate("all", None, [e for s in group for e in S.entries(s)])
            log("all stacked: " + ", ".join(f"{ids[i]} {rnd(m['dev_reward'], 3)}" for i, m in full.items()))
            loo = {}
            for j in range(n):
                for i, m in evaluate("loo", j, [e for x, s in enumerate(group) if x != j for e in S.entries(s)]).items():
                    loo[(j, i)] = m
                log(f"without {ids[j]}: " + ", ".join(f"{ids[i]} {rnd(loo[(j, i)]['dev_reward'], 3)}"
                                                      for i in range(n) if i != j))
            ev = models.ev
            ev.set_stack([])
            restored = all(torch.equal(m.weight.data, w0) for m, w0 in zip(ev.down, ev.W0))
            if not restored:
                errors += 1
                warnings.append("restore check failed: down_proj weights differ from the original after set_stack([])")
            cos, norms = edit_overlap(group)
            table, delta = build_table(group, ids, full, loo, cos)
            repro_stack = None
            if stack_rows and not smoke:
                diffs = {r["id"]: {"here": r["stacked_dev"], "stack_record": rnd(stack_rows.get(r["session_id"]))}
                         for r in table if stack_rows.get(r["session_id"]) is None
                         or abs((r["stacked_dev"] or 0) - stack_rows[r["session_id"]]) > 1e-6}
                repro_stack = {"match": not diffs, "differences": diffs}
                if diffs:
                    warnings.append(f"all-{n} stacked dev differs from the stack record for {sorted(diffs)}")
            memory["evidence_max_allocated_gib"] = gib(torch.cuda.max_memory_allocated())
            memory["evidence_max_reserved_gib"] = gib(torch.cuda.max_memory_reserved())
            timing["evidence"] = round(time.time() - t_ev0, 1)
            lines = [table_line(r) for r in table]
            evidence = {"tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "device": device, "design": DESIGN,
                        "script_sha256": C.sha256_file(Path(__file__).resolve()), "smoke": smoke,
                        "group": {"order_seed": args.order_seed, "n": args.n, "n_here": n, "sessions_arg": args.sessions,
                                  "expect_commits": expect, "stack_record": args.stack_record or None,
                                  "rules": [{"id": i, "session": s["entry"], "session_id": s["session_id"]}
                                            for i, s in zip(ids, group)]},
                        "table": table, "table_text": lines, "leave_one_out_delta": {
                            "rows_left_out": ids, "matrix": np.round(delta, 4).tolist(),
                            "meaning": "matrix[j][i] = dev of rule i with every rule but j stacked - dev of rule i with all "
                                       "stacked (0 on the diagonal)"},
                        "overlap": {"cos": np.round(cos, 4).tolist(), "edit_fro_norms": np.round(norms, 4).tolist(),
                                    "meaning": "cosine of the rules' down_proj weight changes, summed over layers"},
                        "reproduction": {"solo_vs_record": {r["id"]: r["solo_reproduces_record"] for r in table},
                                         "all_stacked_vs_stack_record": repro_stack},
                        "sessions": [{k: s.get(k) for k in ("entry", "path", "session_id", "run_id", "git_commit", "task",
                                                            "task_source", "split", "episode", "seed", "episode_id",
                                                            "dev_reward_final", "ks", "edit_info", "edits_npz_sha256",
                                                            "task_ref", "reproduction", "n_dev_items", "seconds_base",
                                                            "seconds_solo")} for s in group],
                        "seconds": timing["evidence"], "gpu_hours": round(timing["evidence"] / 3600, 4),
                        "max_memory_allocated_gib": memory["evidence_max_allocated_gib"]}
            C.write_json(out / "evidence.json", evidence)
            log(f"evidence written ({timing['evidence']} s); table:\n" + "\n".join(lines))
            prog.update(gpu_hours_target=round(timing["evidence"] / 3600, 6))
            for s in group:                                    # free the evaluation target before the 2B server starts
                s.pop("sess", None)
            sess = None
            del models, ev, sess
            gc.collect()
            torch.cuda.empty_cache()
            memory["after_free_reserved_gib"] = gib(torch.cuda.memory_reserved())
        else:
            lines = ev_in.get("table_text") or [table_line(r) for r in table]
            evidence = ev_in

        # ---- phase 2: the deciders
        algo = algo_decide(table)
        default = default_decide(table)
        log("algo: " + summary_of(algo["rules"]) + f"; rank {algo['rank']}")
        llm, srv_rec = None, None
        if not args.no_llm:
            t_l0 = time.time()
            import session as SE
            port = None
            try:
                if srv:
                    if torch.cuda.is_available():
                        free0 = torch.cuda.mem_get_info()[0]
                        memory["card_free_before_server_gib"] = gib(free0)
                        if free0 < server_budget + 2 * 2**30:
                            raise RuntimeError(f"card free {gib(free0)} GiB < server budget {gib(server_budget)} + 2 GiB")
                    if not srv.port:
                        import editor_server as ES
                        srv.port = ES.free_port(*PORT_RANGE)
                    info = srv.start()
                    port = info["port"]
                    timing["server_ready"] = round(time.time() - t_l0, 1)
                    if torch.cuda.is_available():
                        free1 = torch.cuda.mem_get_info()[0]
                        memory["card_free_after_server_ready_gib"] = gib(free1)
                        memory["server_measured_gib"] = gib(free0 - free1)
                    log(f"2B server ready on port {port} after {timing['server_ready']} s; card free "
                        f"{memory.get('card_free_before_server_gib')} -> {memory.get('card_free_after_server_ready_gib')} GiB")
                else:
                    info = C.read_json(C.V / "runs" / args.server_run / "server.json", {}) or {}
                    if info.get("state") != "ready" or info.get("editor") != args.editor:
                        raise RuntimeError(f"server run {args.server_run} is not ready for {args.editor}: {info.get('state')}")
                    port = info["port"]
                ed = SE.Editor(args.editor, ecfg, common, port, prog, log, stall_s)
                prog.update(stage="2B decisions")
                llm = llm_decide(ed, table, lines, algo, ecfg["display_name"], max_tokens, args.llm_seed, calls_path, prog)
                k_done += n                                    # progress: one step per decision
                tick("2B rank")
            except Exception as ex:                            # noqa: BLE001  (recorded; algo and default are still written)
                errors += 1
                rec_extra["llm_error"] = {"error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-3000:]}
                log(f"2B decider FAILED: {rec_extra['llm_error']['error']}")
            finally:
                if srv and srv.proc is not None:
                    srv_rec = srv.stop(hard=term["sig"])
                    log(f"2B server stopped: {json.dumps(srv_rec, ensure_ascii=False)[:600]}")
            timing["llm"] = round(time.time() - t_l0, 1)
    except KeyboardInterrupt:
        if srv and srv.proc is not None and srv.proc.poll() is None:
            srv.stop(hard=True)
        raise
    except Exception as ex:                                            # noqa: BLE001  (phase 1 failed: the group is not formed)
        if srv and srv.proc is not None and srv.proc.poll() is None:
            srv.stop(hard=True)
        tb = traceback.format_exc()
        log(f"FAILED: {type(ex).__name__}: {ex}\n{tb[-2000:]}")
        C.write_json(out / "sleep_decide.json", {
            "tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "device": device, "failed": True,
            "error": f"{type(ex).__name__}: {ex}", "traceback": tb[-4000:], "warnings": warnings,
            "timing_s": dict(timing, total=round(time.time() - t_start, 1)), "memory": memory})
        prog.update(stage="failed", errors=errors + 1, last_progress_at=C.now_kst())
        return 1

    # ---- records
    agree = agreement(algo, llm) if llm else None
    look = first_look(table, llm, agree, smoke)
    if look.get("q1_hurts_spread"):
        log(f"first look 1 (hurts spread): {look['q1_hurts_spread']['reading']} "
            f"(max {look['q1_hurts_spread']['hurts_others_max']}, min {look['q1_hurts_spread']['hurts_others_min']})")
    if llm:
        log(f"first look 2 (2B valid): {look['q2_llm_valid']}; 3 (2B vs algo): {look['q3_llm_vs_algo']}; next: {look['next']}")
    ev_hours = round(timing.get("evidence", 0.0) / 3600, 4)
    srv_hours = (srv_rec or {}).get("gpu_hours")
    if srv_hours is None and srv_rec:
        srv_hours = round(srv_rec["wall_s"] / 3600, 6)
    gpu = {"evidence": ev_hours if group is not None else 0.0,
           "evidence_reused_from": None if group is not None else args.evidence,
           "llm_server_wall": srv_hours, "llm_busy": round(llm["busy_seconds"] / 3600, 6) if llm else None,
           "total_job_wall": round((time.time() - t_start) / 3600, 4),
           "note": "evidence = phase-1 wall time on the card; llm_server_wall = the own 2B server's start-to-stop wall "
                   "time (load included; 0.15 of the card); llm_busy = the sum of the 2B requests' seconds"}
    srv_use = max(memory.get("server_budget_gib") or 0.0, memory.get("server_measured_gib") or 0.0) if srv_rec else 0.0
    phase1 = (memory.get("evidence_max_reserved_gib") or 0.0) + CONTEXT_ALLOWANCE_GIB
    phase2 = CONTEXT_ALLOWANCE_GIB + (memory.get("after_free_reserved_gib") or 0.0) + srv_use
    memory.update(phase1_estimate_gib=round(phase1, 3), phase2_estimate_gib=round(phase2, 3),
                  peak_estimate_gib=round(max(phase1, phase2), 3),
                  peak_rule="max(phase 1 = evaluation reserved + context, phase 2 = context + reserved after freeing + "
                            "max(server budget, measured server use)); the evaluation target is freed before the server "
                            "starts, and this process is capped at --eval-cap-gib in phase 1")
    memory["within_limit"] = memory["peak_estimate_gib"] <= MEMORY_LIMIT_GIB
    if not memory["within_limit"]:
        warnings.append(f"peak estimate {memory['peak_estimate_gib']} GiB > {MEMORY_LIMIT_GIB}")
    decisions = {"tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "design": DESIGN, "smoke": smoke,
                 "format": "deciders.<name> = {rank, rules: [{id, session, session_id, action, weight, source, ...}]}; "
                           "consolidate_check.py --decisions <this file> --decider algo|llm|default",
                 "expect_commits": expect or ((evidence or {}).get("group") or {}).get("expect_commits") or [],
                 "evidence": str(out / "evidence.json") if group is not None else args.evidence,
                 "evidence_sha256": C.sha256_file(out / "evidence.json") if group is not None else
                 C.sha256_file(S.project_path(args.evidence)),
                 "deciders": {"algo": algo, "llm": llm, "default": default},
                 "validity": llm["validity"] if llm else None, "agreement": agree, "first_look": look,
                 "llm_error": rec_extra.get("llm_error"), "table_text": lines}
    C.write_json(out / "decisions.json", decisions)
    mem_now = gib(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
    C.write_json(out / "sleep_decide.json", {
        "tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "device": device, "design": DESIGN,
        "script_sha256": C.sha256_file(Path(__file__).resolve()),
        "args": dict({k: getattr(args, k) for k in ("sessions", "order_seed", "n", "stack_record", "evidence", "no_llm",
                                                     "editor", "server_run", "port", "llm_seed", "eval_cap_gib")},
                     expect_commits=expect, smoke=smoke, resume=resume, max_tokens=max_tokens, stall_s=stall_s,
                     run_dir=str(out)),
        "rules": ids, "first_look": look, "validity": decisions["validity"], "agreement": agree,
        "server": srv_rec, "server_mode": args.server_run, "timing_s": dict(timing, total=round(time.time() - t_start, 1)),
        "gpu_hours": gpu, "memory": memory, "max_memory_allocated_gib": mem_now, "errors": errors, "warnings": warnings,
        "llm_error": rec_extra.get("llm_error")})
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_editor=srv_hours if srv_hours is not None else (gpu["llm_busy"] or 0.0))
    log(f"done: {errors} errors, {len(warnings)} warnings, peak estimate {memory['peak_estimate_gib']} GiB, "
        f"{time.time() - t_start:.0f} s")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
