#!/usr/bin/env python3
"""1.0_A (directive v2 §9.2), end to end, no LLM editor: reference lines, position-answer validation, second task.

Stages (each one waits for the previous; sessions that already have result.json are skipped on --resume, §4.5):
  1. selection  every eligible family, its 4 selection episodes: tool only + tool + position answer, dev only (§9.2 7).
                -> headroom per family and the second task (configs/1_0_A.yaml second_task).
  2. validation the base task (configs base_task) and the second task, each selection episode: 5 random-position runs with the oracle's shape (§9.2 5).
  3. main       the base task and the second task, every main pair: tool only, tool + random search, tool + position answer,
                each graded on the test items once (§9.2 1-4).
  4. analysis   1.0/analysis/1_0_A.json, computed from the session result.json files only (§12).
One session = one (arm, task, episode, seed) = <run dir>/sessions/<session id>/{result.json, transcript.jsonl, edits.npz}.
Sessions run in worker processes (configs/1_0_A.yaml workers.per_gpu per GPU), each loading the build model and the
evaluation target once.
Pairs (pairlist.py, the same function as schedule.py's 1.0_B / 1.0_C queue): configs `episodes` names one or several
pair-list files (IWIBench and the adapters' IFEval / CounterFact), merged; the main pairs are those whose k is in configs
`main_pairs_k` (theo gpu-budget (나): k0..k3). The files are never changed. configs `source_hosts` names the hosts a
task source may run on (CounterFact: cs103 only); a run whose sessions include a source this host may not run is refused
(--sources leaves sources out of a run).

  run.py --job 1.0/tools/run_1_0_A.py --config 1.0/configs/1_0_A.yaml [--smoke] [--resume] [-- --sources a,b]

Runbook: a session that ended with failure_category "code_error" stops its stage. After the bug is fixed (and the fix
verified), rename that session's result.json to attempt_<k>_code_error.json (never delete it); the next run reruns it.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                              # noqa: E402

import pairlist as PL                                                          # noqa: E402
import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

GIT_COMMIT = None
SESSIONS = None                     # the sessions folder: <run dir>/sessions, or --sessions-dir shared by several runs


def sess(sid):
    return SESSIONS / sid


def is_infra_exception(e):
    """§4.5 infrastructure (verifier G2-1): torch.cuda.OutOfMemoryError, a RuntimeError whose message contains "CUDA" or
    "out of memory", OSError, ConnectionError, TimeoutError. Anything else is a code error: a final failed record with
    failure_category "code_error", never requeued, and the stage stops with an error (a deterministic bug cannot silently
    drop a pair)."""
    import torch
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(e, RuntimeError) and ("CUDA" in str(e) or "out of memory" in str(e)):
        return True
    return isinstance(e, (OSError, ConnectionError, TimeoutError))


def legacy_infra(r):
    """a record written before the §4.5 requeue rule: failed before any edit was installed and never requeued"""
    return (r.get("status") == "failed" and not r.get("edits") and "infra_attempts" not in r
            and any(m in (r.get("error") or "") for m in ("OutOfMemoryError", "CUDA", "out of memory")))


def is_done(sid):
    """a session is done when its result.json is final (§4.5: an infrastructure failure before any install is not)"""
    f = sess(sid) / "result.json"
    if not f.exists():
        return False
    return not legacy_infra(C.read_json(f, {}) or {})


# ---------------------------------------------------------------- the three reference lines and the validation runs

def pick(cands):
    """configs/tool.yaml eval.strength_pick: highest dev reward; ties: higher side-effect value, then smaller k"""
    return max(cands, key=lambda c: (c["dev_reward"], c["side_effect_same_answer"] or 0.0, -c["k"]))


def arm_tool_only(s, W, acfg):
    instr = s.task.default_sentence
    out = s.write_edit(instr, [acfg["tool_only"]["position"]])
    best = pick(out["candidates"])
    s.install(out["edit_id"], best["k"])
    return {"instruction": instr}


def s_pool(s, W, instr):
    """the instructed original model's answers to the dev target items (setup, not charged)"""
    ans = s._original_answers("dev_instructed", s.dev[s.task.target_group], instr)
    return [ans[it["id"]] for it in s.dev[s.task.target_group]]


def arm_random_search(s, W, acfg):
    instr = s.task.default_sentence
    pool = s_pool(s, W, instr)
    rng = np.random.default_rng(C.stable_int("random_search", s.task.task_id, s.seed))
    draws = []
    while len(s.stack) < s.cfg["stack_max"]:
        cur = s.dev_eval(s.stack)[1]["reward"]
        p = W.random_position(rng, pool)
        rec = {"position": W.position_text(p), "dev_reward_before": cur}
        try:
            out = s.write_edit(instr, [p])
        except W.BudgetExhausted:
            break
        except W.ToolError as e:
            rec["error"] = str(e)
            draws.append(rec)
            continue
        best = pick(out["candidates"])
        rec.update(best_k=best["k"], best_dev_reward=best["dev_reward"])
        if best["dev_reward"] > cur:
            try:
                s.install(out["edit_id"], best["k"])
                rec["installed"] = True
            except (W.BudgetExhausted, W.ToolError) as e:
                rec["error"] = f"install: {type(e).__name__}: {e}"
                draws.append(rec)
                break
        draws.append(rec)
    return {"instruction": instr, "draws": draws}


def oracle_round_positions(s, W, lm, instr, ocfg):
    """§8.2 on the dev target items, one round with the current stack: per item the first position where
    KL(instructed original || current) > kl_min that no installed edit already fires at (draft `taken` rule: a read value
    above 0.5); the items' positions are grouped (draft candidate_groups) and the largest group is taken. The group is
    then written as ONE pattern of the §7.3 grammar (group_pattern). Returns (pattern or None, record)."""
    items = s.dev[s.task.target_group]
    Q = [{"ids0": lm.prompt_ids(it["prompt"]), "ids1": lm.prompt_ids(it["prompt"], instr)} for it in items]
    lm.set_stack(s._stack_pairs(s.stack))
    info = C.measure(lm, Q, ocfg["max_new"], applied=[st["edits"] for st in s.stack])
    pts = []
    for qi, x in enumerate(info):
        for j in range(len(x["kl"])):
            if float(x["kl"][j]) > ocfg["kl_min"] and not bool(x["taken"][j]):
                pts.append((qi, j))
                break
    groups = C.candidate_groups(lm, info, pts)
    rec = {"items": len(items), "items_with_untaken_divergence": len(pts),
           "taken_positions": int(sum(int(x["taken"].sum()) for x in info)),
           "groups": [{k: v for k, v in g.items() if k != "members"} for g in groups[:6]]}
    if not groups:
        rec["ended"] = "no diverging position left"
        return None, rec
    g = max(groups, key=lambda g: (g["size"], g["kl_sum"]))
    rec["chosen_group"] = {k: v for k, v in g.items() if k != "members"}
    if g["size"] < ocfg["min_group_fraction"] * len(items):
        rec["ended"] = "largest group under 10% of the dev target items"
        return None, rec
    pat, cands = group_pattern(s, W, lm, info, g["members"], ocfg, instr)
    rec["pattern_candidates"] = cands[:8]
    if pat is None:
        rec["ended"] = "no grammar pattern names the group's positions and matches the question pool (§7.3 grammar on the pool)"
        return None, rec
    rec["pattern"] = W.position_text(pat)
    return pat, rec


def group_pattern(s, W, lm, info, members, ocfg, instr=None):
    """Write one KL group as ONE pattern of the §7.3 grammar.
    Candidates: '답의 i번째 토큰' for i = j + 1 <= 8 of some member, and '문자열 S 바로 다음 토큰' for every 1..8-character
    suffix S of the current model's dev answer text before a member position.
    coverage = share of the group's members whose dev position the candidate names exactly, with the write tool's own
    matching rule (write_tool.match_position on that dev answer gives that member's position).
    pool = how many u and v pool questions the candidate matches in the current model's own pool answers (the questions
    the write tool builds from; it needs build.min_members of each).
    Chosen: among candidates with enough pool matches, the highest coverage; ties: the longer string, then more pool
    matches. Returns (pattern or None, candidate records sorted by preference)."""
    cands = {}
    for qi, j in members:
        if j < 8:
            cands[W.position_text({"kind": "answer_token", "i": j + 1})] = {"kind": "answer_token", "i": j + 1}
        text = lm.tok.decode(info[qi]["own"][:j])
        for k in range(1, 9):
            if len(text) >= k:
                p = {"kind": "after_string", "s": text[-k:]}
                cands[W.position_text(p)] = p
    dev_prefix = {qi: [lm.tok.decode(info[qi]["own"][:k]) for k in range(len(info[qi]["own"]) + 1)] for qi, _ in members}
    lm.set_stack(s._stack_pairs(s.stack))
    pools = []
    opt = s.cfg.get("computation", "closed") == "opt"
    if opt:          # the tool trains on the u questions' instructed answers; the v questions are negatives (always used)
        posq, (neg, _) = s._opt_data(instr)
        # matched on the answer's content (a kept end token is never a position), as write_tool.opt_mask_start does
        cont = [W.opt_content(lm, a) for _, a in posq]
        pools.append([(a, [lm.tok.decode(c[:k]) for k in range(len(c) + 1)]) for (_, a), c in zip(posq, cont)])
    else:
        for qs in (s.q_u, s.q_v):
            _, own = s._own_answers(qs)
            pools.append([(o, [lm.tok.decode(o[:k]) for k in range(len(o) + 1)]) for o in own])
    need = s.cfg["build"]["min_members"]
    out = []
    for text, p in cands.items():
        cov = sum(W.match_position(lm, info[qi]["own"], [p], dev_prefix[qi]) == j for qi, j in members) / len(members)
        if cov == 0:
            continue
        if opt:      # the write tool's own CE-mask rule (opt_mask_start), so pool_u = the rows write_edit would train on
            mu = sum(W.opt_mask_start(lm, o, [p], pt) is not None for o, pt in pools[0])
            mv = len(neg)
        else:
            mu = sum(W.match_position(lm, o, [p], pt) is not None for o, pt in pools[0])
            mv = sum(W.match_position(lm, o, [p], pt) is not None for o, pt in pools[1])
        out.append({"pattern": text, "coverage": round(cov, 4), "pool_u": mu, "pool_v": mv, "ok": mu >= need and mv >= need,
                    "length": p["i"] if p["kind"] == "answer_token" else len(p["s"]), "_p": p})
    out.sort(key=lambda c: (c["ok"], c["coverage"], c["_p"]["kind"] == "after_string", c["length"], c["pool_u"] + c["pool_v"]),
             reverse=True)
    best = out[0]["_p"] if out and out[0]["ok"] else None
    return best, [{k: v for k, v in c.items() if k != "_p"} for c in out]


def arm_position_oracle(s, W, acfg, max_rounds):
    """§9.2 3: the default sentence; one edit per KL group (§8.2), each written as one grammar pattern; strength by dev;
    installed every round, at most max_rounds (stack <= 4)."""
    instr = s.task.default_sentence
    ocfg = acfg["position_oracle"]
    rounds = []
    for r in range(max_rounds):
        if len(s.stack) >= s.cfg["stack_max"]:
            break
        pat, rec = oracle_round_positions(s, W, s.m.lm, instr, ocfg)
        rounds.append(rec)
        if pat is None:
            break
        try:
            out = s.write_edit(instr, [pat])
        except W.ToolError as e:
            rec["ended"] = f"ToolError: {e}"
            break
        except W.BudgetExhausted:
            rec["ended"] = "budget"
            break
        rec["matched_questions"] = out["matched_questions"]
        best = pick(out["candidates"])
        try:
            s.install(out["edit_id"], best["k"])
        except (W.BudgetExhausted, W.ToolError) as e:
            rec["ended"] = f"install: {type(e).__name__}: {e}"
            break
        rec.update(installed=out["edit_id"], k=best["k"], dev_reward=best["dev_reward"])
    return {"instruction": instr, "rounds": rounds}


def arm_random_positions(s, W, acfg, shape, run_index):
    """§9.2 5: the oracle's shape (rounds x patterns per round) with random positions"""
    instr = s.task.default_sentence
    pool = s_pool(s, W, instr)
    rng = np.random.default_rng(C.stable_int("validation", s.task.task_id, run_index))
    rounds = []
    for n_pat in shape:
        pats = [W.random_position(rng, pool) for _ in range(n_pat)]
        rec = {"positions": [W.position_text(p) for p in pats]}
        rounds.append(rec)
        try:
            out = s.write_edit(instr, pats)
        except (W.ToolError, W.BudgetExhausted) as e:
            rec["error"] = str(e)
            continue
        best = pick(out["candidates"])
        try:
            s.install(out["edit_id"], best["k"])
        except (W.BudgetExhausted, W.ToolError) as e:
            rec["error"] = f"install: {type(e).__name__}: {e}"
            break
        rec.update(k=best["k"], dev_reward=best["dev_reward"])
    return {"instruction": instr, "rounds": rounds, "shape": shape}


# ---------------------------------------------------------------- one session -> result.json (§12)

def session_id(stage, arm, task, split, ep_seed, seed, extra=""):
    return f"{stage}__{task}__{split[:3]}{ep_seed}__s{seed}__{arm}{extra}"


def task_ref(fam, e):
    """the task reference of an episodes.json entry (source iwibench and split development unless the entry says otherwise)"""
    return {"source": e.get("source", "iwibench"), "family": fam, "split": e.get("split", "development"),
            "episode_seed": e["episode_seed"]}


def run_session(spec, models, W, tcfg, acfg, budget, run_dir, smoke, params):
    sdir = sess(spec["sid"])
    if (sdir / "result.json").exists():
        if not legacy_infra(C.read_json(sdir / "result.json", {}) or {}):
            return "skipped"
        # kept under another name (records are never overwritten), then the session runs again (§4.5)
        k = 1 + len(list(sdir.glob("attempt_*_infra_failure.json")))
        os.replace(sdir / "result.json", sdir / f"attempt_{k}_infra_failure.json")
    sdir.mkdir(parents=True, exist_ok=True)
    prior = len(list(sdir.glob("attempt_*_infra_failure.json")))
    started = C.now_kst()
    t0 = time.time()
    log = lambda m: print(f"[{spec['sid']}] {m}", flush=True)
    task = T.make_task(spec["task_ref"], tcfg["items"])
    s = W.Session(models, tcfg, task, spec["seed"], budget, log=log)
    refusal = None
    if smoke:                                                    # §4.4: ask for a test item on purpose; it must be refused
        tid = sorted(s.test_ids)[0]
        refusal = {}
        n0 = len(s.calls)
        checks = [("dev_reward", lambda: s.dev_reward([tid])), ("compare", lambda: s.compare(tid, "x"))]
        ex_fn = s.smoke_examples_check(tid)
        if ex_fn is not None:                                    # computation opt: the examples path too (verifier e)
            checks.append(("write_edit_examples", ex_fn))
        for name, fn in checks:
            try:
                fn()
                refusal[name] = "NOT REFUSED"
            except W.TestItemRefused as e:
                refusal[name] = f"refused: {e}"
            except Exception as e:                               # recorded, not raised: the check must not end the smoke
                refusal[name] = f"other error: {e!r}"
        del s.calls[n0:]                                         # the deliberate calls leave no call record (the examples check
                                                                 # carried a test prompt as an argument), as in session.py
        s.calls.append({"t": 0, "name": "_smoke_test_refusal_check", "args": {"item_id": tid}, "target_tokens": 0,
                        "returned_summary": refusal})
        # these deliberate calls are not part of the arm's budget
        s.used["tool_calls"] -= len(checks)
    arm, detail, status, err, infra_exc = spec["arm"], None, "ok", None, False
    try:
        if arm == "tool_only":
            detail = arm_tool_only(s, W, acfg)
        elif arm == "random_search":
            detail = arm_random_search(s, W, acfg)
        elif arm == "position_oracle":
            detail = arm_position_oracle(s, W, acfg, spec["max_rounds"])
        elif arm == "random_positions":
            detail = arm_random_positions(s, W, acfg, spec["shape"], spec["run_index"])
        else:
            raise ValueError(arm)
    except Exception as e:                                       # the session still gets a record (§4.5)
        status, err = "failed", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}"
        infra_exc = is_infra_exception(e)
        log(f"FAILED: {err}")
    infra = status == "failed" and not s.stack and infra_exc     # §4.5: an infrastructure error before any install
    try:
        dev_final = s.dev_eval(s.stack)[1]
    except Exception as e:                                       # e.g. the same OOM again: the attempt is still recorded
        dev_final = {"reward": None, "error": f"{type(e).__name__}: {e}"}
    test = None
    if spec["grade_test"] and (status == "ok" or s.stack):       # §4.5: after an install, graded with the installed edits
        try:
            test = s.grade_test()
        except Exception as e:
            status, err = "failed", (err or "") + f"\ngrading: {type(e).__name__}: {e}"
    wall = time.time() - t0
    tin, tout = s.used["target_tokens_in"], s.used["target_tokens_out"]
    tp = params.get(C.TARGET_ID, {}).get("lm_params_total")
    res = {
        "run_id": os.environ.get("RUN_ID"), "session_id": spec["sid"], "experiment": "1.0_A", "stage": spec["stage"],
        "arm": arm, "editor": None, "editor_total_params": None, "editor_active_params": None,
        "task": spec["task"], "task_source": task.source, "split": spec["task_ref"]["split"],
        "episode": spec["episode_seed"], "episode_id": task.task_id, "seed": spec["seed"], "default_sentence": task.default_sentence,
        "pair_k": spec.get("pair_k"), "has_write_tool": True, "has_position_oracle": arm == "position_oracle",
        "budget": {"target_tokens": budget["target_tokens"], "tool_calls": budget["tool_calls"], "wall_clock_s": None},
        "budget_used": {"target_tokens": s.used["charged_target_tokens"], "tool_calls": s.used["tool_calls"],
                        "wall_clock_s": round(wall, 1)},
        "hit_budget_limit": s.hit_budget_limit, "tool_calls": s.calls, "format_errors": 0,
        "edits": s.edits_record(), "dev_rewards_seen": s.dev_rewards_seen,
        "final_edit_id": s.stack[-1]["edit_id"] if s.stack else None,
        "dev_reward_final": dev_final["reward"], "dev_detail_final": dev_final,
        "test_reward": test["test_reward"] if test else None,
        "test_target_success": test["test_target_success"] if test else None,
        "test_control_kept": test["test_control_kept"] if test else None,
        "control_next_token_kl": test["control_next_token_kl"] if test else None,
        "test_detail": test["test_detail"] if test else None,
        "example_outputs": test["example_outputs"] if test else [],
        "items": {"dev": len(s.dev_items), "test": len(s.test_ids)},
        "requeued": prior > 0, "infra_attempts": prior + (1 if infra else 0), "manual_check": {"n_read": 0, "n_ok": None, "notes": "not read yet (§4.6)"},
        "cost": {"gpu_hours_editor": 0.0, "gpu_hours_target": round(wall / 3600, 6), "target_tokens_in": tin,
                 "target_tokens_out": tout, "editor_tokens_in": 0, "editor_tokens_out": 0, "editor_flops": 0,
                 "target_flops": 2 * tp * (tin + tout) if tp else None, "wall_clock_s": round(wall, 1),
                 "gpu_note": "one GPU held by a worker process shared with configs/1_0_A.yaml workers.per_gpu workers"},
        "failure_category": ("infrastructure failure twice: the pair leaves every arm (§4.5)" if infra
                             else "code_error" if status == "failed" and not infra_exc else None),
        "git_commit": GIT_COMMIT, "config_hash": C.sha256_file(C.V / "configs" / "tool.yaml"),
        "started_at": started, "finished_at": C.now_kst(), "status": "smoke" if smoke and status == "ok" else status,
        "error": err, "detail": detail, "test_refusal_check": refusal,
    }
    if infra and prior == 0:                                     # §4.5: put back once; this attempt is kept as a record
        res["status"] = "infra_failure_requeued"
        with open(sdir / "attempt_1_transcript.jsonl", "w") as f:
            for c in s.calls:
                f.write(json.dumps(c, ensure_ascii=False, default=C._json_default) + "\n")
        C.write_json(sdir / "attempt_1_infra_failure.json", res)
        log(f"infrastructure failure before any install: requeued once ({err.splitlines()[0] if err else ''})")
        return "requeue"
    with open(sdir / "transcript.jsonl", "w") as f:
        for c in s.calls:
            f.write(json.dumps(c, ensure_ascii=False, default=C._json_default) + "\n")
    if s.stack:
        np.savez_compressed(sdir / "edits.npz", **s.edits_tensors())
    C.write_json(sdir / "result.json", res)
    log(f"done: dev {dev_final['reward']}" + (f", test {test['test_reward']:.3f}" if test else "") + f", {wall:.0f} s, status {status}")
    return status


def worker(args):
    import write_tool as W
    run_dir = Path(args.run_dir)
    specs = C.read_json(args._worker[1])
    acfg = C.load_yaml(args.config)
    blocked = PL.blocked_sources({s["task_ref"]["source"] for s in specs}, acfg["source_hosts"])
    if blocked:                                              # the driver refuses first; this guards a worker started by hand
        print(f"[worker] refused: host {PL.this_host()} may not run task source(s) {blocked} (configs source_hosts)", flush=True)
        return 2
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    params = C.read_json(C.V / "ops" / "model_params.json", {}) or {}
    budget = dict(tcfg["budget"])
    if args.smoke:
        budget.update(acfg["smoke"]["budget"])
    prog = C.Progress(path=run_dir / "workers" / f"{args._worker[0]}.progress.json")
    C.apply_gpu_cap()                                        # MLML: memory per GPU <= 80% of the card (mlml.sh py)
    prog.update(stage="load")
    models = W.Models(progress=prog)
    for i, spec in enumerate(specs):
        prog.update(stage=spec["sid"], k=i, n=len(specs))
        run_session(spec, models, W, tcfg, acfg, budget, run_dir, args.smoke, params)
        prog.update(k=i + 1, last_progress_at=C.now_kst())
        models.cache.clear() if (i + 1 < len(specs) and specs[i + 1]["episode_id"] != spec["episode_id"]) else None
    prog.update(stage="done")
    return 0


# ---------------------------------------------------------------- driver

def gpu_free_gib(gpus):
    """memory.free of the given cards (by UUID, §4.3), GiB; a card whose query fails counts as full"""
    out = {}
    for g in gpus:
        try:
            r = subprocess.run(["nvidia-smi", f"--id={g}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
            out[g] = float(r.stdout.strip().splitlines()[0]) / 1024
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            out[g] = 0.0
    return out


def run_stage(name, specs, run_dir, args, acfg, prog):
    """An elastic pool: one worker process per episode (its sessions share the per-episode caches). A worker starts on a
    card only while that card runs fewer than its cap of our workers (--slots, else workers.per_gpu) AND its memory.free
    is at least workers.need_gib + workers.margin_gib (the cards are shared with other runs; §4.3, 90% rule). A worker
    that dies before all its sessions have result.json is put back once (§4.5 infrastructure failure)."""
    todo = [s for s in specs if not is_done(s["sid"])]
    print(f"[1.0_A] stage {name}: {len(specs)} sessions, {len(todo)} to run", flush=True)
    if not todo:
        return
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
    cap = {g: acfg["workers"]["per_gpu"] for g in gpus}
    if args.slots:                                   # "UUID:n,UUID:n": at most n of our workers on that card
        cap = {g: 0 for g in gpus}
        for part in args.slots.split(","):
            g, _, n = part.rpartition(":")
            assert g in gpus, f"--slots names a GPU this run was not given: {g}"
            cap[g] = int(n)
    need_gib = acfg["workers"].get("need_gib", 40)
    need = need_gib + acfg["workers"].get("margin_gib", 10)

    def pending_gib(r):
        """memory a running worker of ours may still take on its card: need_gib minus what it holds now (reserved)"""
        if r["p"].poll() is not None:
            return 0.0
        p = C.read_json(run_dir / "workers" / f"{r['wid']}.progress.json", {}) or {}
        now = p.get("memory_reserved_gib_now")
        return max(0.0, need_gib - (now if isinstance(now, (int, float)) else 0.0))

    def first_session_done(r):
        """a worker has passed its first session (its peak) once its progress file counts k >= 1, or it has exited"""
        if r["p"].poll() is not None:
            return True
        p = C.read_json(run_dir / "workers" / f"{r['wid']}.progress.json", {}) or {}
        return (p.get("k") or 0) >= 1
    by_ep = {}
    for s in todo:
        by_ep.setdefault(s["episode_id"], []).append(s)
    groups = [{"specs": v, "tries": 0} for v in sorted(by_ep.values(), key=len, reverse=True)]
    (run_dir / "workers").mkdir(parents=True, exist_ok=True)
    running, last_spawn, n = [], {g: 0.0 for g in gpus}, 0
    while groups or running:
        for r in list(running):
            if r["p"].poll() is None:
                continue
            r["lf"].close()
            running.remove(r)
            left = [x for x in r["group"]["specs"] if not is_done(x["sid"])]
            print(f"[1.0_A] worker {r['wid']}: exit {r['p'].returncode}" + (f", {len(left)} sessions without result" if left else ""),
                  flush=True)
            if left and r["group"]["tries"] < 1:
                groups.append({"specs": left, "tries": r["group"]["tries"] + 1})
        free = gpu_free_gib(gpus) if groups else {}
        if os.environ.get("SLURM_JOB_ID"):                 # a Slurm job owns its card: no other process shares it
            free = {g: float("inf") for g in gpus}
        for g in gpus:
            mine = sum(r["gpu"] == g for r in running)
            # verifier re-gate (2b): one spawn per card until every worker already there has finished its first session,
            # so memory.free is read only after the earlier worker reached its peak (the 04:35 OOM mechanism)
            settled = all(first_session_done(r) for r in running if r["gpu"] == g)
            # pending accounting (verifier should-fix): what our workers there may still allocate is subtracted
            room = free.get(g, 0) - sum(pending_gib(r) for r in running if r["gpu"] == g)
            if groups and mine < cap[g] and settled and room >= need and time.time() - last_spawn[g] > 90:
                grp = groups.pop(0)
                wid = f"{name}_w{n}"
                n += 1
                f = run_dir / "workers" / f"{wid}.specs.json"
                C.write_json(f, grp["specs"])
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
                cmd = [sys.executable, __file__, "--run-dir", str(run_dir), "--config", args.config, "--_worker", wid, str(f),
                       "--sessions-dir", str(SESSIONS)]
                if args.smoke:
                    cmd.append("--smoke")
                lf = open(run_dir / "workers" / f"{wid}.log", "a")
                p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(C.ROOT))
                running.append({"wid": wid, "p": p, "lf": lf, "gpu": g, "group": grp})
                last_spawn[g] = time.time()
                print(f"[1.0_A] worker {wid}: {len(grp['specs'])} sessions on {g[:12]} (free {free[g]:.0f} GiB, room {room:.0f} GiB)",
                      flush=True)
        aggregate(run_dir, prog, name, specs)
        time.sleep(30)
    aggregate(run_dir, prog, name, specs)
    missing = [s["sid"] for s in specs if not is_done(s["sid"])]
    if missing:
        raise RuntimeError(f"stage {name}: {len(missing)} sessions without result.json, e.g. {missing[:3]}")
    code_errors = [s["sid"] for s in specs if (C.read_json(sess(s["sid"]) / "result.json", {}) or {}).get("failure_category") == "code_error"]
    if code_errors:
        raise RuntimeError(f"stage {name}: {len(code_errors)} sessions ended with a code error (G2-1), e.g. {code_errors[:3]}")


def aggregate(run_dir, prog, stage, specs):
    tin = tout = 0
    mem, last = 0.0, None
    for f in (run_dir / "workers").glob("*.progress.json"):
        p = C.read_json(f, {}) or {}
        tin += p.get("target_tokens_in") or 0
        tout += p.get("target_tokens_out") or 0
        mem = max(mem, p.get("max_memory_allocated_gib") or 0)
        lp = p.get("last_progress_at")
        last = max(last, lp) if (last and lp) else (lp or last)
    done = sum(is_done(s["sid"]) for s in specs)
    prog.state.update(target_tokens_in=tin, target_tokens_out=tout, max_memory_allocated_gib=mem or None)
    prog.update(stage=stage, k=done, n=len(specs), last_progress_at=last or prog.state.get("last_progress_at"))


def results(run_dir, specs):
    return {s["sid"]: C.read_json(sess(s["sid"]) / "result.json") for s in specs}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def main():
    global GIT_COMMIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--_worker", nargs=2)
    ap.add_argument("--slots", help="workers per card, 'UUID:n,UUID:n' (default: workers.per_gpu on every given card)")
    ap.add_argument("--sessions-dir", help="sessions folder shared by several runs (default <run dir>/sessions)")
    ap.add_argument("--shard", help="'i/n' or 'i,j/n': run only the episodes whose index in the sorted list of episode ids of "
                                    "the first pool is i (mod n); disjoint shards never run the same session")
    ap.add_argument("--stages", default="all", choices=["all", "pool"],
                    help="pool: only the first pool (selection and main sessions), then stop (shards on other machines)")
    ap.add_argument("--episodes", help="repo-relative pair-list file(s), comma-separated, instead of configs/1_0_A.yaml "
                                       "`episodes` (the smoke, or a provisional pair list; recorded in the output)")
    ap.add_argument("--sources", help="comma-separated task sources this run takes (iwibench, ifeval_short, counterfact); the "
                                      "others are left out (e.g. a run off cs103 without counterfact: configs source_hosts)")
    args = ap.parse_args()
    global SESSIONS
    run_dir = Path(args.run_dir or os.environ["RUN_DIR"])
    SESSIONS = Path(args.sessions_dir) if args.sessions_dir else run_dir / "sessions"
    if not SESSIONS.is_absolute():
        SESSIONS = C.ROOT / SESSIONS
    man = C.read_json(run_dir / "manifest.json", {}) or {}
    GIT_COMMIT = man.get("git_commit")
    if args._worker:
        return worker(args)
    acfg = C.load_yaml(args.config)
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    ep_path = args.episodes or acfg["episodes"]
    epj = PL.load(C.ROOT, ep_path)                           # one or several pair lists, merged; never changed (§4.8)
    ks = acfg["main_pairs_k"]                                # theo gpu-budget (나): k0..k3, = the 1.0_C pairs
    miss = PL.missing_ks(epj["pairs"], ks)
    if miss:
        raise SystemExit(f"pair list(s) {epj['files']}: tasks without every k of main_pairs_k {ks}: {miss}")
    pairs_all = len(epj["pairs"])
    epj["pairs"] = PL.main_pairs(epj["pairs"], ks)           # the same rule as schedule.py (1.0_B, 1.0_C)
    src_of = {f: PL.family_source(epj, f) for f in epj["families"]}
    if args.sources:                                         # a run that leaves some task sources out (another machine)
        keep_src = {x.strip() for x in args.sources.split(",") if x.strip()}
        epj["families"] = {f: v for f, v in epj["families"].items() if src_of[f] in keep_src}
        epj["pairs"] = [p for p in epj["pairs"] if p.get("source", "iwibench") in keep_src]
    prog = C.Progress()
    prog.update(stage="plan", last_progress_at=C.now_kst())
    sm = acfg["smoke"] if args.smoke else None
    fallback = []
    if sm:
        # smoke only: a smoke family that calibrate_and_split.py found short (fewer than 12 eligible episodes) takes its
        # eligible seeds directly, in ascending order (1 for selection, the next ones for the smoke pairs). Not a result.
        for fam in sm["families"]:
            if fam in epj["short_families"]:
                el = epj["calibration"][fam]["eligible"]
                n_sel = sm["selection_episodes"]
                ent = lambda e: {"episode_seed": e["seed"], "episode_id": e["episode_id"]}
                epj["families"][fam] = {"selection": [ent(e) for e in el[:n_sel]],
                                        "main": [ent(e) for e in el[n_sel:n_sel + len(sm["main_pairs"])]]}
                epj["pairs"] += [{"task": fam, "k": k, "episode_seed": e["seed"], "episode_id": e["episode_id"], "seed": k}
                                 for k, e in enumerate(el[n_sel:n_sel + len(sm["main_pairs"])])]
                fallback.append(fam)
    fams = [f for f in epj["families"] if not sm or f in sm["families"]]
    if not sm and acfg.get("selection_tasks") == "all_with_pairs":
        fams = [f for f in fams if epj["families"][f]["main"]]
    BASE = acfg["base_task"]
    out = {"written_at": None, "smoke": bool(sm), "episodes_sha256": epj["sha256"],
           "tool_yaml_sha256": C.sha256_file(C.ROOT / acfg["tool_config"]), "families": fams,
           "short_families": epj["short_families"], "episodes_file": epj["files"], "smoke_short_family_fallback": fallback,
           "main_pairs_k": list(ks), "sources_arg": args.sources, "host": PL.this_host(),
           "main_pairs_by_task": {t: v["k"] for t, v in PL.by_task(epj["pairs"]).items()}}
    # ---- stage 1: selection (dev only)
    max_rounds = sm["oracle_max_rounds"] if sm else acfg["position_oracle"]["max_rounds"]
    sel = []
    for fam in fams:
        eps = epj["families"][fam]["selection"][:(sm["selection_episodes"] if sm else None)]
        for i, e in enumerate(eps):
            for arm in acfg["arms_selection"]:
                ref = task_ref(fam, e)
                sel.append({"sid": session_id("sel", arm, fam, ref["split"], e["episode_seed"], i), "stage": "selection",
                            "arm": arm, "task": fam, "task_ref": ref, "episode_seed": e["episode_seed"],
                            "episode_id": e["episode_id"], "seed": i, "max_rounds": max_rounds, "grade_test": False})
    def build_main(tasks):
        specs = []
        for p in epj["pairs"]:
            if p["task"] not in tasks or (sm and p["k"] not in sm["main_pairs"]):
                continue
            for arm in acfg["arms_main"]:
                ref = task_ref(p["task"], p)
                specs.append({"sid": session_id("main", arm, p["task"], ref["split"], p["episode_seed"], p["seed"]), "stage": "main",
                              "arm": arm, "task": p["task"], "task_ref": ref, "episode_seed": p["episode_seed"],
                              "episode_id": p["episode_id"], "seed": p["seed"], "pair_k": p["k"], "max_rounds": max_rounds,
                              "grade_test": True})
        return specs

    early = [BASE] + [f for f in fams if f != BASE and epj["families"][f]["main"]] if BASE in fams else \
        [f for f in fams if epj["families"][f]["main"]]
    mains = build_main(early)
    # configs source_hosts (CounterFact: cs103 only): every session this run could start, selection and main (the
    # validation and the later main stage only use these tasks), checked before anything runs
    run_sources = sorted({x["task_ref"]["source"] for x in sel + mains})
    blocked = PL.blocked_sources(run_sources, acfg["source_hosts"])
    if args.dry_run:
        # sessions per stage and arm, the ones still to run (is_done: §4.5 legacy infra failures are rerun), the main pairs
        # per task, and the default sentence of every task instance the run would use (first_sentence, B3-1)
        def count(specs):
            out_c = {}
            for x in specs:
                c = out_c.setdefault(x["arm"], {"sessions": 0, "to_run": 0})
                c["sessions"] += 1
                c["to_run"] += not is_done(x["sid"])
            return out_c

        def per_task(specs):
            out_t = {}
            for x in specs:
                out_t[x["task"]] = out_t.get(x["task"], 0) + 1
            return out_t
        sentences = {}                                       # every task instance this run uses, selection and main
        for x in sel + mains:
            ref = x["task_ref"]
            key = f'{x["task"]}/{ref["split"]}/{ref["episode_seed"]}'
            if key not in sentences:
                sentences[key] = T.make_task(ref, tcfg["items"]).default_sentence
        legacy = [x["sid"] for x in sel + mains if (sess(x["sid"]) / "result.json").exists() and not is_done(x["sid"])]
        used = {t: v for t, v in PL.by_task(epj["pairs"]).items() if t in early}
        print(json.dumps({"commit": GIT_COMMIT, "computation": tcfg.get("computation", "closed"),
                          "opt_lam": (tcfg.get("opt") or {}).get("lam") if tcfg.get("computation") == "opt" else None,
                          "opt_keep_end": bool((tcfg.get("opt") or {}).get("keep_end", True)) if tcfg.get("computation") == "opt" else None,
                          "sessions_dir": str(SESSIONS), "episodes_files": epj["sha256"],
                          "main_pairs_k": list(ks), "pairs_in_files": pairs_all, "pairs_kept": len(epj["pairs"]),
                          "sources_arg": args.sources, "host": PL.this_host(), "source_hosts": acfg["source_hosts"],
                          "run_sources": run_sources, "blocked_sources_on_this_host": blocked,
                          "arms_main": acfg["arms_main"],
                          "arms_selection": acfg["arms_selection"], "selection_families": fams, "main_families": early,
                          "selection": count(sel), "main": count(mains), "validation": "built after the selection stage",
                          "selection_sessions_by_task": per_task(sel), "main_sessions_by_task": per_task(mains),
                          "main_pairs_by_task": {t: {"source": v["source"], "n": len(v["k"]), "k": v["k"],
                                                     "episode_ids": v["episode_ids"]} for t, v in used.items()},
                          "legacy_infra_failures_to_rerun": legacy,
                          "to_run": sorted(x["sid"] for x in sel + mains if not is_done(x["sid"])),
                          "default_sentences": sentences}, indent=1, ensure_ascii=False))
        return 0
    if blocked:
        raise SystemExit(f"refused: host {PL.this_host()} may not run task source(s) {blocked} (configs source_hosts "
                         f"{acfg['source_hosts']}); run them there, or leave them out of this run with --sources")
    if acfg.get("main_tasks") == "all_with_pairs":
        # the main tasks do not depend on the selection results: the selection and main sessions share one pool
        pool = mains + sel
        if args.shard:
            idx, _, n = args.shard.partition("/")
            keep = {int(x) for x in idx.split(",")}
            eps = sorted({x["episode_id"] for x in pool})
            mine = {e for i, e in enumerate(eps) if i % int(n) in keep}
            pool = [x for x in pool if x["episode_id"] in mine]
            print(f"[1.0_A] shard {args.shard}: {len(mine)} of {len(eps)} episodes, {len(pool)} sessions", flush=True)
        run_stage("selection_and_main", pool, run_dir, args, acfg, prog)
        if args.stages == "pool":
            C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "stage": "pool only", "shard": args.shard,
                                                   "sessions": [x["sid"] for x in pool], "sessions_dir": str(SESSIONS),
                                                   "status": "smoke" if sm else "ok", "finished_at": C.now_kst()})
            prog.update(stage="done", last_progress_at=C.now_kst())
            return 0
    else:
        run_stage("selection", sel, run_dir, args, acfg, prog)
    R = results(run_dir, sel)
    selection = {}
    for fam in fams:
        rows = []
        for e in [x for x in sel if x["task"] == fam and x["arm"] == "tool_only"]:
            to = R[e["sid"]]
            orc = R[e["sid"].replace("__tool_only", "__position_oracle")]
            rows.append({"episode_seed": e["episode_seed"], "tool_only_dev": to["dev_reward_final"],
                         "oracle_dev": orc["dev_reward_final"], "oracle_rounds": len(orc["edits"]),
                         "headroom": (orc["dev_reward_final"] - to["dev_reward_final"])
                         if orc["dev_reward_final"] is not None and to["dev_reward_final"] is not None else None})
        selection[fam] = {"episodes": rows, "tool_only_dev_mean": mean([r["tool_only_dev"] for r in rows]),
                          "oracle_dev_mean": mean([r["oracle_dev"] for r in rows]), "headroom_mean": mean([r["headroom"] for r in rows])}
    st = acfg["second_task"]
    ok = {f: v for f, v in selection.items() if f != BASE and epj["families"][f]["main"] and v["headroom_mean"] is not None
          and v["headroom_mean"] >= st["min_headroom"] and v["oracle_dev_mean"] >= st["min_oracle_dev"]}
    second = max(ok, key=lambda f: ok[f]["headroom_mean"]) if ok else None
    out["selection"] = selection
    out["second_task"] = {"chosen": second, "qualifying": sorted(ok), "rule": st["rule"],
                          "base_task": BASE, "base_task_headroom_below_0_1": (selection.get(BASE, {}).get("headroom_mean") or 0) < 0.1}
    tasks = [BASE] + ([second] if second else [])
    if acfg.get("main_tasks") == "all_with_pairs":                 # every family with main pairs (base task first)
        tasks = [BASE] + [f for f in fams if f != BASE and epj["families"][f]["main"]] if BASE in fams else \
            [f for f in fams if epj["families"][f]["main"]]
    C.write_json(run_dir / "selection_summary.json", out)
    # ---- stage 2: validation of the position answer
    val = []
    nruns = sm["validation_runs"] if sm else acfg["validation"]["runs"]
    for fam in tasks:
        for e in [x for x in sel if x["task"] == fam and x["arm"] == "position_oracle"]:
            orc = R[e["sid"]]
            shape = [len(ed["positions"]) for ed in orc["edits"]]           # one pattern per installed oracle round
            if not shape:
                continue
            for r in range(nruns):
                val.append({"sid": session_id("val", "random_positions", fam, e["task_ref"]["split"], e["episode_seed"], e["seed"],
                                              f"_r{r}"), "task_ref": e["task_ref"],
                            "stage": "validation", "arm": "random_positions", "task": fam, "episode_seed": e["episode_seed"],
                            "episode_id": e["episode_id"], "seed": e["seed"], "shape": shape, "run_index": r, "grade_test": False})
    run_stage("validation", val, run_dir, args, acfg, prog)
    RV = results(run_dir, val)
    validation = {}
    for fam in tasks:
        orc = [R[x["sid"]]["dev_reward_final"] for x in sel if x["task"] == fam and x["arm"] == "position_oracle"]
        runs = []
        for r in range(nruns):
            vals = [RV[v["sid"]]["dev_reward_final"] for v in val if v["task"] == fam and v["run_index"] == r]
            runs.append(mean(vals))
        om = mean(orc)
        validation[fam] = {"oracle_dev_mean": om, "random_run_dev_means": runs,
                           "passed": (om is not None and all(x is not None for x in runs) and om > max(runs)) if runs else None}
    out["validation"] = validation
    # ---- stage 3: main reference lines on every main pair, graded on test once
    main_specs = build_main(tasks)
    run_stage("main", main_specs, run_dir, args, acfg, prog)
    RM = results(run_dir, main_specs)
    mainres = {}
    for fam in tasks:
        recs = [RM[x["sid"]] for x in main_specs if x["task"] == fam]
        # §4.5 / G2-2: a pair leaves EVERY arm when any arm's record failed twice for infrastructure or has no test reward
        dropped = sorted({r["pair_k"] for r in recs if (r.get("infra_attempts") or 0) >= 2 or r.get("test_reward") is None})
        per = {"dropped_pairs": dropped, "dropped_pair_count": len(dropped)}
        for arm in acfg["arms_main"]:
            rows = sorted([r for r in recs if r["arm"] == arm and r["pair_k"] not in dropped], key=lambda r: r["pair_k"])
            tr = [r["test_reward"] for r in rows]
            per[arm] = {"pairs": [r["pair_k"] for r in rows], "test_reward": tr,
                        "dev_reward": [r["dev_reward_final"] for r in rows], "test_mean": mean(tr),
                        "test_sd": float(np.std(tr, ddof=1)) if len(tr) > 1 else None,
                        "dev_mean": mean([r["dev_reward_final"] for r in rows]),
                        "gpu_hours": sum(r["cost"]["gpu_hours_target"] for r in rows),
                        "target_tokens": sum(r["cost"]["target_tokens_in"] + r["cost"]["target_tokens_out"] for r in rows),
                        "statuses": [r["status"] for r in rows]}
        a, b = per.get("random_search"), per.get("tool_only")
        if a and b and len(a["test_reward"]) > 1 and a["pairs"] == b["pairs"]:
            d = np.array(a["test_reward"]) - np.array(b["test_reward"])
            per["paired_sd_random_minus_tool_only"] = float(np.std(d, ddof=1))
        per["dev_headroom_main"] = (per["position_oracle"]["dev_mean"] - per["tool_only"]["dev_mean"]) \
            if per.get("position_oracle") and per.get("tool_only") and per["position_oracle"]["dev_mean"] is not None \
            and per["tool_only"]["dev_mean"] is not None else None
        mainres[fam] = per
    out["main"] = mainres
    out["written_at"] = C.now_kst()
    out["sessions"] = len(sel) + len(val) + len(main_specs)
    C.write_json(run_dir / "analysis_1_0_A.json", out)
    if not sm:
        C.write_json(C.V / "analysis" / "1_0_A.json", out)
    C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "smoke": bool(sm), "status": "smoke" if sm else "ok",
                                           "summary": "analysis_1_0_A.json", "sessions": out["sessions"],
                                           "finished_at": C.now_kst()})
    prog.update(stage="done", last_progress_at=C.now_kst())
    print(json.dumps({k: out[k] for k in ("second_task", "validation")}, indent=1, default=C._json_default), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
