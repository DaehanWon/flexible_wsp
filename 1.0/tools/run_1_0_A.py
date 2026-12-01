#!/usr/bin/env python3
"""1.0_A (directive v2 §9.2), end to end, no LLM editor: reference lines, position-answer validation, second task.

Stages (each one waits for the previous; sessions that already have result.json are skipped on --resume, §4.5):
  1. selection  every eligible family, its 4 selection episodes: tool only + tool + position answer, dev only (§9.2 7).
                -> selection_summary.json: per task the headroom, the position-answer dev reward and the 1.0_A condition
                (configs task_condition, theo gpu-budget (가)); the second-task record (IWIBench tasks only, §9.2 7).
                --stages selection stops here.
  2. validation the main tasks, each selection episode: 5 random-position runs with the oracle's shape (§9.2 5).
  3. main       the main tasks, every main pair (configs main_pairs_k): tool only, tool + random search, tool + position
                answer, each graded on the test items once (§9.2 1-4).
  The main tasks: configs main_tasks passing = the tasks that pass the condition in stage 1 (selection first, then 2 and
  3); --only-tasks (names or selection_summary.json paths) = those tasks (selection and main share the first pool);
  all_with_pairs = every task with pairs (shared first pool). A task outside the main tasks keeps its selection numbers.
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

GB10_GATE_GIB = 115.0          # CLAUDE.md: our runs on GB10 (unified memory) stay under 115 GiB in total


def unified_free_gib():
    """GB10 (unified memory: nvidia-smi gives memory.free as [N/A]): the host's MemAvailable minus what keeps our total
    under the 115 GiB gate (MemTotal - 115 GiB), GiB; None when /proc/meminfo cannot be read"""
    try:
        kv = {}
        for line in open("/proc/meminfo"):
            k, _, v = line.partition(":")
            kv[k.strip()] = float(v.split()[0]) / 1024 / 1024       # kB -> GiB
        return max(0.0, kv["MemAvailable"] - max(0.0, kv["MemTotal"] - GB10_GATE_GIB))
    except (OSError, KeyError, ValueError, IndexError):
        return None


def gpu_free_gib(gpus):
    """memory.free of the given cards (by UUID, §4.3), GiB; a card whose query fails counts as full. A card that answers
    [N/A] (GB10 unified memory, 12-01 15:4x) uses unified_free_gib() instead"""
    out = {}
    for g in gpus:
        try:
            r = subprocess.run(["nvidia-smi", f"--id={g}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
            txt = r.stdout.strip().splitlines()[0]
            if "N/A" in txt:
                u = unified_free_gib()
                out[g] = u if u is not None else 0.0
            else:
                out[g] = float(txt) / 1024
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
    if os.environ.get("SLURM_JOB_ID"):              # MLML (verifier 12-01): a Slurm job holds one whole card and each opt
        cap = {g: min(c, 1) for g, c in cap.items()}  # process is capped at WSP_GPU_FRAC 0.78 of it (c9718f6): two would pass 80%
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


def usable(r, smoke=False):
    """a session record whose dev reward may be used (verifier 12-01, 2nd): status ok (smoke in a smoke run) and no
    failure_category. A session that failed (e.g. twice on infrastructure, no edit installed) still carries
    dev_reward_final = the ORIGINAL model's dev reward, which is not a measurement of the arm."""
    return bool(r) and r.get("status") in (("ok", "smoke") if smoke else ("ok",)) and not r.get("failure_category")


def summarize_selection(sel, fams, has_main, acfg, base, src_of, smoke=False):
    """the selection summary (dev only) per task: per selection episode the tool-only and position-answer dev rewards and
    their difference (headroom); means; and the 1.0_A condition (configs task_condition: mean headroom >= min_headroom
    and mean position-answer dev reward >= min_oracle_dev; theo gpu-budget (가): only passing tasks go on to the main
    pairs, the validation, 1.0_B and 1.0_C; the others keep their selection numbers, exploratory).
    A task whose selection records are not all there (another shard, a session still running) is "complete": false and
    passes None. An episode in which either arm's record is not usable (status not ok, or a failure_category) leaves
    BOTH arms ("dropped", counted in n_dropped); with fewer than task_condition.min_episodes usable episodes the task
    gets no verdict (passes None). Returns (selection, passing tasks in fams order, second-task record)."""
    cond = acfg["task_condition"]
    selection = {}
    for fam in fams:
        rows, complete = [], True
        eps = [x for x in sel if x["task"] == fam and x["arm"] == "tool_only"]
        for e in eps:
            to = C.read_json(sess(e["sid"]) / "result.json")
            orc = C.read_json(sess(e["sid"].replace("__tool_only", "__position_oracle")) / "result.json")
            if not to or not orc:
                complete = False
                rows.append({"episode_seed": e["episode_seed"], "missing": [n for n, r in (("tool_only", to), ("position_oracle", orc)) if not r]})
                continue
            bad = {n: {"status": r.get("status"), "failure_category": r.get("failure_category"),
                       "infra_attempts": r.get("infra_attempts")}
                   for n, r in (("tool_only", to), ("position_oracle", orc)) if not usable(r, smoke)}
            if bad:
                rows.append({"episode_seed": e["episode_seed"], "dropped": bad})
                continue
            rows.append({"episode_seed": e["episode_seed"], "tool_only_dev": to["dev_reward_final"],
                         "oracle_dev": orc["dev_reward_final"], "oracle_rounds": len(orc["edits"]),
                         "headroom": (orc["dev_reward_final"] - to["dev_reward_final"])
                         if orc["dev_reward_final"] is not None and to["dev_reward_final"] is not None else None})
        complete = complete and bool(eps)
        used = [r for r in rows if "missing" not in r and "dropped" not in r]
        n_drop = sum(1 for r in rows if "dropped" in r)
        hm, om = mean([r.get("headroom") for r in used]), mean([r.get("oracle_dev") for r in used])
        enough = len(used) >= cond["min_episodes"]
        passes = (hm >= cond["min_headroom"] and om >= cond["min_oracle_dev"]) \
            if complete and enough and hm is not None and om is not None else None
        selection[fam] = {"episodes": rows, "complete": complete, "n_episodes": len(rows), "n_used": len(used),
                          "n_dropped": n_drop, "tool_only_dev_mean": mean([r.get("tool_only_dev") for r in used]),
                          "oracle_dev_mean": om, "headroom_mean": hm, "passes_1_0_A_condition": passes,
                          "use": ("main runs: 1.0_A main pairs and validation, 1.0_B, 1.0_C" if passes
                                  else "exploratory: selection numbers only" if passes is False
                                  else f"no verdict: {len(used)} usable episodes < {cond['min_episodes']}" if complete
                                  else "incomplete: no verdict")}
    passing = [f for f in fams if selection[f]["passes_1_0_A_condition"] is True and has_main(f)]
    st = acfg["second_task"]
    # §9.2 7: the second task is an IWIBench task type (verifier 12-01: the adapters' tasks are not candidates), with a
    # verdict (enough usable episodes)
    ok = {f: v for f, v in selection.items() if f != base and src_of.get(f) == "iwibench" and has_main(f)
          and v["passes_1_0_A_condition"] is not None and v["headroom_mean"] is not None
          and v["oracle_dev_mean"] is not None and v["headroom_mean"] >= st["min_headroom"] and v["oracle_dev_mean"] >= st["min_oracle_dev"]}
    second = max(ok, key=lambda f: ok[f]["headroom_mean"]) if ok else None
    second_rec = {"chosen": second, "qualifying": sorted(ok), "rule": st["rule"], "base_task": base,
                  "base_task_headroom_below_0_1": (selection.get(base, {}).get("headroom_mean") or 0) < 0.1}
    return selection, passing, second_rec


def session_seconds(acfg, tcfg, max_rounds):
    """{arm: (low, high) seconds of one session} from configs estimate (smoke measurements, opt, cs103):
    tool_only one session as measured; position_oracle 1..max_rounds rounds of oracle_round_s (KL procedure + write_edit
    + install); random_positions 1..max_rounds write_edits (the oracle's shape) + the session overhead; random_search
    stack_max write_edits (every draw installs) .. as many as the tool-call and target-token budgets allow (no draw
    installs; one opt write_edit is charged about write_edit_target_tokens)."""
    es = acfg["estimate"]
    w, over = es["write_edit_s"], es["tool_only_session_s"] - es["write_edit_s"]
    rs_hi = min(tcfg["budget"]["tool_calls"], int(tcfg["budget"]["target_tokens"] // es["write_edit_target_tokens"]))
    return {"tool_only": (es["tool_only_session_s"], es["tool_only_session_s"]),
            "position_oracle": (es["oracle_round_s"], max_rounds * es["oracle_round_s"]),
            "random_positions": (w + over, max_rounds * w + over),
            "random_search": (tcfg["stack_max"] * w + over, rs_hi * w + over)}


def estimate(acfg, tcfg, stage_specs, max_rounds):
    """GPU-time estimate (dry run): per stage the sessions by arm and [low, high] GPU-hours as the ledger counts them
    (a session's gpu_hours_target = its wall time on its card), and the wall hours with 8 workers at once (cs103 GPU1-4,
    workers.per_gpu 2; assumes no slowdown from sharing a card). Not included: loading the models once per worker
    process. A main session's test grading is small (main tool-only session 1.0_A_r1: 193 s vs 187 s)."""
    secs = session_seconds(acfg, tcfg, max_rounds)
    out = {}
    for name, (specs, mult) in stage_specs.items():
        lo = hi = 0.0
        by_arm = {}
        for x in specs:
            a, b = secs[x["arm"]]
            by_arm[x["arm"]] = by_arm.get(x["arm"], 0) + mult
            lo += mult * a
            hi += mult * b
        out[name] = {"sessions": sum(by_arm.values()), "by_arm": by_arm,
                     "gpu_hours": [round(lo / 3600, 1), round(hi / 3600, 1)],
                     "wall_hours_8_workers": [round(lo / 3600 / 8, 1), round(hi / 3600 / 8, 1)]}
    return out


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
    ap.add_argument("--stages", default="all", choices=["all", "pool", "selection"],
                    help="pool: only the first pool (selection and main sessions, or selection only under main_tasks: passing), "
                         "then stop (shards on other machines); selection: only the selection sessions (tool only + position "
                         "answer, dev only), then selection_summary.json (per task headroom, position-answer dev reward, "
                         "the 1.0_A condition) and stop")
    ap.add_argument("--only-tasks", help="comma-separated task names and/or selection_summary.json paths (their passing_tasks): "
                                         "the selection, validation and main sessions of this run are those tasks' only "
                                         "(give the selection run's --sessions-dir so its selection records are reused); "
                                         "a name that is no task of the pair lists stops the run")
    ap.add_argument("--episodes", help="repo-relative pair-list file(s), comma-separated, instead of configs/1_0_A.yaml "
                                       "`episodes` (the smoke, or a provisional pair list; recorded in the output)")
    ap.add_argument("--sources", help="comma-separated task sources this run takes (iwibench, ifeval_short, counterfact); the "
                                      "others are left out (e.g. a run off cs103 without counterfact: configs source_hosts)")
    ap.add_argument("--selection-shard", help="'i/n': keep only the selection sessions (and so the validation runs) of the "
                                              "episodes whose number (the --shard numbering) is i mod n; main pairs untouched "
                                              "(theo start-b-early (가): CounterFact selection = shard 0/4)")
    ap.add_argument("--selection-shard-sources", help="comma-separated task sources --selection-shard applies to (default: all)")
    ap.add_argument("--defer-main-arms", help="comma-separated arms of arms_main whose main sessions leave the first pool of "
                                              "a pooled run (--only-tasks) and run in stage 3, after the validation; e.g. "
                                              "tool_only,random_search: the selection, the position-answer main sessions "
                                              "and the validation (§9.2 5) come first (main 12-01 19:0x, main_13). Order "
                                              "only: the same sessions run, each once, with the same settings")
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
    lacking = [k for k in ("episodes", "main_pairs_k", "source_hosts", "task_condition", "estimate", "arms_main",
                           "arms_selection", "main_tasks", "second_task", "workers") if k not in acfg]
    if lacking:                                                 # e.g. 1_0_A_sel_iwb.yaml, written for the runner before pairs4
        raise SystemExit(f"{args.config} lacks {lacking}: use configs/1_0_A.yaml (--stages selection for the selection only)")
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    ep_path = args.episodes or acfg["episodes"]
    epj = PL.load(C.ROOT, ep_path)                           # one or several pair lists, merged; never changed (§4.8)
    # --shard numbers the episodes of the full pair lists BEFORE any filter (main_pairs_k, --sources, --only-tasks), so
    # machines given different filters still split the same numbering (verifier 12-01)
    shard_num = PL.episode_numbering(epj)
    ks = acfg["main_pairs_k"]                                # theo gpu-budget (나): k0..k3, = the 1.0_C pairs
    miss = PL.missing_ks(epj["pairs"], ks)
    if miss:
        raise SystemExit(f"pair list(s) {epj['files']}: tasks without every k of main_pairs_k {ks}: {miss}")
    pairs_all = len(epj["pairs"])
    epj["pairs"] = PL.main_pairs(epj["pairs"], ks)           # the same rule as schedule.py (1.0_B, 1.0_C)
    # theo power-alloc (가) 12-01 14:51: per main arm the pair ks it runs (tool only k0..k7 for the P1 premise, random
    # search and position answer k0..k3); an arm not named runs every k of main_pairs_k (the earlier behaviour)
    arm_ks = {a: [int(k) for k in v] for a, v in (acfg.get("arms_main_k") or {}).items()}
    bad = {a: [k for k in v if k not in ks] for a, v in arm_ks.items()}
    if any(bad.values()) or set(arm_ks) - set(acfg["arms_main"]):
        raise SystemExit(f"arms_main_k {arm_ks}: every arm must be in arms_main {acfg['arms_main']} and every k in "
                         f"main_pairs_k {ks} (outside: {bad})")
    # the names --only-tasks may use: the tasks with kept main pairs, before --sources (a family without main pairs
    # has no main stage and is not a selection task either, so naming it is refused rather than silently dropped)
    all_fams = {q["task"] for q in epj["pairs"]}
    src_of = {f: PL.family_source(epj, f) for f in epj["families"]}
    if args.sources:                                         # a run that leaves some task sources out (another machine)
        keep_src = {x.strip() for x in args.sources.split(",") if x.strip()}
        unknown = sorted(keep_src - set(src_of.values()))
        if unknown:
            raise SystemExit(f"--sources: unknown task source(s) {unknown}; the pair lists have {sorted(set(src_of.values()))}")
        epj["families"] = {f: v for f, v in epj["families"].items() if src_of[f] in keep_src}
        epj["pairs"] = [p for p in epj["pairs"] if p.get("source", "iwibench") in keep_src]
    prog = C.Progress()
    prog.update(stage="plan", last_progress_at=C.now_kst())
    sm = acfg["smoke"] if args.smoke else None
    fallback = []
    if sm:
        # smoke only. The old fallback for a short smoke family (its eligible seeds taken directly) read
        # calibration[fam]["eligible"], which neither pair list has in that form (IWIBench keeps it under by_split, the
        # adapters keep test-split episodes) and built entries without source or split (verifier 12-01): it stops here.
        short = [f for f in sm["families"] if f in epj["short_families"] or f not in epj["families"]]
        if short:
            raise SystemExit(f"smoke families {short} are short or not in the pair lists: choose smoke.families among the "
                             f"tasks with selection episodes and pairs (the short-family fallback was removed)")
    fams = [f for f in epj["families"] if not sm or f in sm["families"]]
    if not sm and acfg.get("selection_tasks") == "all_with_pairs":
        fams = [f for f in fams if epj["families"][f]["main"]]
    only, only_rec = None, None
    if args.only_tasks:                                      # theo gpu-budget (가): the tasks that passed the 1.0_A condition
        try:
            only, only_rec = PL.parse_only_tasks(C.ROOT, args.only_tasks, all_fams)
        except ValueError as e:
            raise SystemExit(str(e))
        only_rec["left_out_here"] = [t for t in only if t not in fams]   # by --sources or the smoke's families
        fams = [f for f in fams if f in only]
    # pooled: the main tasks are known before the selection results (an --only-tasks list, or main_tasks: all_with_pairs),
    # so selection and main sessions share the first pool; else (main_tasks: passing) the selection runs first and the
    # validation and main pairs follow for the tasks that pass the 1.0_A condition (configs task_condition)
    pooled = only is not None or acfg.get("main_tasks") == "all_with_pairs"
    if args.shard and args.stages == "all":
        raise SystemExit("--shard runs part of the first pool: use it with --stages pool or --stages selection")
    BASE = acfg["base_task"]
    has_main = lambda f: bool(epj["families"][f]["main"])
    out = {"written_at": None, "smoke": bool(sm), "episodes_sha256": epj["sha256"],
           "tool_yaml_sha256": C.sha256_file(C.ROOT / acfg["tool_config"]), "families": fams,
           "short_families": epj["short_families"], "episodes_file": epj["files"], "smoke_short_family_fallback": fallback,
           "main_pairs_k": list(ks), "sources_arg": args.sources, "host": PL.this_host(),
           "main_pairs_by_task": {t: v["k"] for t, v in PL.by_task(epj["pairs"]).items() if t in fams},
           "stages": args.stages, "main_tasks_rule": acfg.get("main_tasks"), "pooled": pooled, "only_tasks": only_rec,
           "task_condition": acfg["task_condition"], "arms_main_k": arm_ks,
           "selection_shard": args.selection_shard, "selection_shard_sources": args.selection_shard_sources}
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
    if args.selection_shard:
        # theo start-b-early (가) 12-01 14:50: for CounterFact the selection records (and so the position-answer
        # validation, which runs on the selection episodes) are those of shard 0/4 only; the main pairs are not touched
        s_idx, _, s_n = args.selection_shard.partition("/")
        s_keep = {int(x) for x in s_idx.split(",")}
        if not s_n.isdigit() or not s_keep or any(not 0 <= i < int(s_n) for i in s_keep):
            raise SystemExit(f"--selection-shard {args.selection_shard}: 'i/n' or 'i,j/n' with each i in 0..n-1")
        s_src = {x.strip() for x in (args.selection_shard_sources or "").split(",") if x.strip()}
        outside = sorted({x["episode_id"] for x in sel} - set(shard_num))
        if outside:
            raise SystemExit(f"--selection-shard: selection episodes outside the pair lists {outside[:3]}")
        before = len(sel)
        sel = [x for x in sel if (s_src and x["task_ref"]["source"] not in s_src)
               or shard_num[x["episode_id"]] % int(s_n) in s_keep]
        print(f"[1.0_A] selection shard {args.selection_shard} (sources {sorted(s_src) or 'all'}): {len(sel)} of {before} "
              f"selection sessions kept", file=sys.stderr, flush=True)   # stderr: the dry run's stdout is one JSON
    def build_main(tasks):
        specs = []
        for p in epj["pairs"]:
            if p["task"] not in tasks or (sm and p["k"] not in sm["main_pairs"]):
                continue
            for arm in acfg["arms_main"]:
                if arm_ks.get(arm) is not None and int(p["k"]) not in arm_ks[arm]:
                    continue                                 # theo power-alloc (가): this arm runs fewer pairs per task
                ref = task_ref(p["task"], p)
                specs.append({"sid": session_id("main", arm, p["task"], ref["split"], p["episode_seed"], p["seed"]), "stage": "main",
                              "arm": arm, "task": p["task"], "task_ref": ref, "episode_seed": p["episode_seed"],
                              "episode_id": p["episode_id"], "seed": p["seed"], "pair_k": p["k"], "max_rounds": max_rounds,
                              "grade_test": True})
        return specs

    early = [BASE] + [f for f in fams if f != BASE and epj["families"][f]["main"]] if BASE in fams else \
        [f for f in fams if epj["families"][f]["main"]]
    mains = build_main(early)
    # main 12-01 19:0x (main_13): --defer-main-arms moves those arms' main sessions out of the first pool; stage 3 below
    # (build_main(tasks), every arm, the sessions without a final result) runs them after the validation
    defer = [x.strip() for x in (args.defer_main_arms or "").split(",") if x.strip()]
    if sorted(set(defer) - set(acfg["arms_main"])):
        raise SystemExit(f"--defer-main-arms {sorted(set(defer) - set(acfg['arms_main']))}: not in arms_main {acfg['arms_main']}")
    if defer and not pooled:
        raise SystemExit("--defer-main-arms needs a pooled run (--only-tasks): without it every main session already "
                         "runs after the selection and the validation")
    if defer and args.stages != "all":
        raise SystemExit("--defer-main-arms: with --stages pool or selection the deferred sessions would not run in this "
                         "command; use --stages all")
    first_mains = [x for x in mains if x["arm"] not in defer]
    out["defer_main_arms"] = defer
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
        nruns = sm["validation_runs"] if sm else acfg["validation"]["runs"]

        def val_upper(ts):                                   # every position-answer selection session installed >= 1 round
            return [{"arm": "random_positions"} for x in sel if x["task"] in ts and x["arm"] == "position_oracle" for _ in range(nruns)]
        # the stages this command runs (main and validation only when the main tasks are known before the selection:
        # --only-tasks or main_tasks all_with_pairs), and what one passing task adds after the selection (its main
        # pairs x arms_main, and the validation runs on its selection episodes; the same for every task)
        stage_specs = {"selection": (sel, 1)}
        if pooled and args.stages not in ("selection", "pool"):
            stage_specs["main"] = (mains, 1)
            stage_specs["validation (upper: every oracle session installed >= 1 round)"] = (val_upper(early), 1)
        elif pooled and args.stages == "pool":
            stage_specs["main"] = (mains, 1)
        if early:
            stage_specs["per passing task: main"] = (build_main([early[0]]), 1)
            stage_specs["per passing task: validation (upper)"] = (val_upper([early[0]]), 1)
        print(json.dumps({"commit": GIT_COMMIT, "computation": tcfg.get("computation", "closed"),
                          "stages": args.stages, "main_tasks_rule": acfg.get("main_tasks"), "pooled": pooled,
                          "only_tasks": only_rec, "task_condition": acfg["task_condition"],
                          "first_pool": len(sel) if (args.stages == "selection" or not pooled) else len(sel) + len(first_mains),
                          "defer_main_arms": defer,
                          "first_pool_to_run": sorted(x["sid"] for x in (sel if (args.stages == "selection" or not pooled)
                                                                        else sel + first_mains) if not is_done(x["sid"])),
                          "slurm_one_worker_per_card": bool(os.environ.get("SLURM_JOB_ID")),
                          "estimate_basis": acfg["estimate"], "estimate": estimate(acfg, tcfg, stage_specs, max_rounds),
                          "session_seconds": session_seconds(acfg, tcfg, max_rounds),
                          "opt_lam": (tcfg.get("opt") or {}).get("lam") if tcfg.get("computation") == "opt" else None,
                          "opt_keep_end": bool((tcfg.get("opt") or {}).get("keep_end", True)) if tcfg.get("computation") == "opt" else None,
                          "sessions_dir": str(SESSIONS), "episodes_files": epj["sha256"],
                          "main_pairs_k": list(ks), "pairs_in_files": pairs_all, "pairs_kept": len(epj["pairs"]),
                          "sources_arg": args.sources, "host": PL.this_host(), "source_hosts": acfg["source_hosts"],
                          "run_sources": run_sources, "blocked_sources_on_this_host": blocked,
                          "arms_main": acfg["arms_main"], "arms_main_k": arm_ks,
                          "selection_shard": args.selection_shard, "selection_shard_sources": args.selection_shard_sources,
                          "arms_selection": acfg["arms_selection"], "selection_families": fams,
                          # the main sessions this command runs: known only when pooled; else they follow the selection
                          # for the passing tasks (estimate: "per passing task")
                          "main_families": early if pooled and args.stages != "selection" else "after the selection stage: the passing tasks",
                          "selection": count(sel),
                          "main": count(mains) if pooled and args.stages != "selection" else "not in this command",
                          "validation": "built after the selection stage" if args.stages == "all" else "not in this command",
                          "selection_sessions_by_task": per_task(sel),
                          "main_sessions_by_task": per_task(mains) if pooled and args.stages != "selection" else {},
                          "main_pairs_by_task": {t: {"source": v["source"], "n": len(v["k"]), "k": v["k"],
                                                     "episode_ids": v["episode_ids"]} for t, v in used.items()},
                          "legacy_infra_failures_to_rerun": legacy,
                          "to_run": sorted(x["sid"] for x in sel + (mains if pooled and args.stages != "selection" else [])
                                           if not is_done(x["sid"])),
                          "default_sentences": sentences}, indent=1, ensure_ascii=False))
        return 0
    if blocked:
        raise SystemExit(f"refused: host {PL.this_host()} may not run task source(s) {blocked} (configs source_hosts "
                         f"{acfg['source_hosts']}); run them there, or leave them out of this run with --sources")

    def shard_of(pool):
        """the sessions of this shard: an episode's number is its index among every episode id of the pair lists
        before any filter (PL.episode_numbering), so the numbering does not depend on main_pairs_k, --sources or
        --only-tasks"""
        if not args.shard:
            return pool
        idx, _, n = args.shard.partition("/")
        keep = {int(x) for x in idx.split(",")}
        if not keep or any(not 0 <= i < int(n) for i in keep):
            raise SystemExit(f"--shard {args.shard}: each index must be in 0..{int(n) - 1}")
        missing = sorted({x["episode_id"] for x in pool} - set(shard_num))
        if missing:
            raise SystemExit(f"--shard: episodes outside the pair lists {missing[:3]}")
        mine = {x["episode_id"] for x in pool if shard_num[x["episode_id"]] % int(n) in keep}
        print(f"[1.0_A] shard {args.shard}: {len(mine)} of {len({x['episode_id'] for x in pool})} episodes of this run "
              f"({len(shard_num)} in the pair lists)", flush=True)
        return [x for x in pool if x["episode_id"] in mine]

    def write_selection_summary():
        selection, passing, second_rec = summarize_selection(sel, fams, has_main, acfg, BASE, src_of, smoke=bool(sm))
        out.update(selection=selection, passing_tasks=passing, second_task=second_rec, written_at=C.now_kst())
        C.write_json(run_dir / "selection_summary.json", out)
        return selection, passing, second_rec
    if args.stages == "selection":                           # theo gpu-budget (가): the 1.0_A condition first, nothing else
        pool = shard_of(sel)
        run_stage("selection", pool, run_dir, args, acfg, prog)
        _, passing, _ = write_selection_summary()
        C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "stage": "selection only", "shard": args.shard,
                                               "summary": "selection_summary.json", "passing_tasks": passing,
                                               "sessions": [x["sid"] for x in pool], "sessions_dir": str(SESSIONS),
                                               "status": "smoke" if sm else "ok", "finished_at": C.now_kst()})
        prog.update(stage="done", last_progress_at=C.now_kst())
        print(json.dumps({"passing_tasks": passing, "complete": {f: v["complete"] for f, v in out["selection"].items()}},
                         indent=1), flush=True)
        return 0
    pool = shard_of(first_mains + sel if pooled else sel)        # first_mains = mains without --defer-main-arms
    run_stage("selection_and_main" if pooled else "selection", pool, run_dir, args, acfg, prog)
    if args.stages == "pool":
        C.write_json(run_dir / "result.json", {"experiment": "1.0_A", "stage": "pool only", "shard": args.shard,
                                               "sessions": [x["sid"] for x in pool], "sessions_dir": str(SESSIONS),
                                               "status": "smoke" if sm else "ok", "finished_at": C.now_kst()})
        prog.update(stage="done", last_progress_at=C.now_kst())
        return 0
    R = results(run_dir, sel)
    selection, passing, second_rec = write_selection_summary()
    if pooled:                                               # an --only-tasks list, or main_tasks: all_with_pairs
        tasks = early
    elif acfg.get("main_tasks") == "passing":                # theo gpu-budget (가): the tasks that pass the 1.0_A condition
        tasks = [f for f in early if f in passing]
    else:                                                    # the original §9.2 7: the base task and the second task
        tasks = [BASE] + ([second_rec["chosen"]] if second_rec["chosen"] else [])
    out["main_tasks_used"] = tasks
    C.write_json(run_dir / "selection_summary.json", out)
    # ---- stage 2: validation of the position answer
    val = []
    nruns = sm["validation_runs"] if sm else acfg["validation"]["runs"]
    for fam in tasks:
        for e in [x for x in sel if x["task"] == fam and x["arm"] == "position_oracle"]:
            orc = R[e["sid"]]
            if not (usable(orc, bool(sm)) and usable(R[e["sid"].replace("__position_oracle", "__tool_only")], bool(sm))):
                continue                                     # an episode the selection summary dropped (summarize_selection)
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
        orc = [R[x["sid"]]["dev_reward_final"] for x in sel if x["task"] == fam and x["arm"] == "position_oracle"
               and usable(R[x["sid"]], bool(sm)) and usable(R[x["sid"].replace("__position_oracle", "__tool_only")], bool(sm))]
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
