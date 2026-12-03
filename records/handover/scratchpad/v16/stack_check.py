#!/usr/bin/env python3
"""1.1 STACK check (ledger kind check; no training, no new edit, no test item read): do the stored single-rule v9 edits still
work when several of them are installed in ONE model at once?

Why (records/results/2026-12-02_잠_통합_설계.md, section 4, "먼저 볼 것 하나"): the "sleep consolidation" line would write
many rules into one model together. Before any of it is built, the cheapest question: stack the edits that v9 sessions
already wrote, one rule each, and see whether every rule keeps its dev reward and whether the controls survive. Reading
fixed in that note before this tool ran: retention >= 0.9 at N = 8 -> no problem to solve at this scale, the main
experiment is not launched; < 0.8 -> section 3 is launched as planned; in between: not decided by this check.

Input. A list of v9 session folders (--sessions), each with result.json and edits.npz (write_tool.Session.edits_tensors:
s{i}_u_L{l}, s{i}_v_L{l}, s{i}_scale = 2^k of the installed strength, float32). One rule = one session; two sessions of
the same episode are refused. --expect-commits keeps only sessions whose run manifest names one of the given commits.

What is evaluated, with the session machinery itself (write_tool.Session, unchanged):
  per rule   the episode is rebuilt from the session's pair spec exactly as run_1_1_auto.run_session built it
             (tasks.make_task({source: run_1_1_auto.source_of(family), family, split, episode_seed}, tool.yaml items));
             the rebuilt task_id must equal the recorded episode_id. A Session on it computes the original model's dev
             answers (Session.__init__ -> base_dev), then Session.dev_eval(stack) gives the dev reward with the task's own
             grader and control groups (IWIBench formula: gain x retention over base-correct controls).
  solo       stack = the rule's own edit(s) at the recorded strength: must reproduce the recorded dev_reward_final (and
             dev_detail_final's target success, control kept, side effect, per-group counts); both values are written and
             every difference is flagged ("reproduction": match false). Retention is computed against the solo value
             measured here (same footing as the stacked values) and, for reference, against the recorded one.
  stacked    for every order seed (--seeds; np.random.default_rng(seed).permutation over the rules sorted by task,
             episode, session id) and every N in --ns: the first N rules' edits are installed together -- the stack
             [(edits, scale)] of all N sessions, applied one after another on the original down_proj weights by
             EvalTarget.set_stack (each addition rounded to bfloat16, as Session.install does for several stacked edits) --
             and EVERY included rule is evaluated on its own dev items with its own grader and controls. N = 1 is the solo
             evaluation of the order's first rule (cached).
The model: only the bfloat16 evaluation target (wsp_core.EvalTarget = IWIBench NativeTarget, the model every dev and test
answer comes from) is loaded; the float32 build model is not (nothing in dev_eval reads it; Session.__init__ only resets its
stack, see _NoBuildLM). The cf_prob_rescore smoke re-installed edits.npz the same way and reproduced 10/10 recorded greedy
outputs on the same GPU type at 10.1 GiB peak. Session.__init__ applies the opt memory guard (min(0.5 of the card, 48 GiB)).

Outputs (in the run folder, $RUN_DIR under run.py, else --run-dir):
  stack_check.json  sessions (recorded vs reproduced solo values, commit, edit info), orders, rows, summary, reading,
                    timing, memory, warnings; rewritten after every order (partial: true until the end)
  rows.jsonl        one line per (order seed, N, rule) as it is computed (--resume reuses the stacked rows found here)
  answers.jsonl     the dev answers of every evaluation (base, solo, stacked), each cut to ANSWER_CHARS characters
A row: dev_reward, target_success, gain, control_kept, general_kept / nearby_kept / override_kept (retained over
base-correct, per control group), side_effect_same_answer, by_group, the same rule's solo values, retention_dev =
dev_reward / solo dev_reward (None when the solo dev reward is 0), retention_target, changed_vs_solo (dev answers that
differ from the solo answers), seconds. Summary per (order, N) and per N over orders: retention_dev mean / min / count
under 0.9 (rules with solo dev > 0), retention of the order's first min(4, N) rules, mean dev vs mean solo dev, general
control kept vs solo, all-controls kept vs solo, rules with dev >= 0.5.

Run (paths relative to the project folder):
  run.py --run-id 1.1_STACK_check --job 1.0/tools/stack_check.py --experiment 1.1_STACK --kind check --
         --sessions <run>/<session>,... [--expect-commits c1,c2] [--min-rules M] [--ns 1,2,4,8] [--seeds 0,1]
  python 1.0/tools/stack_check.py --run-dir 1.0/runs/<id> --sessions ...      (outside run.py)
A session entry is a session folder (relative to the project folder or absolute) or the short form <run_id>/<session_id>
(read as 1.0/runs/<run_id>/sessions/<session_id>). --smoke (or RUN_SMOKE=1): up to 3 rules, one per task source in turn,
N in {1, 2}, the first seed only.
"""
import argparse
import json
import os
import re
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

TOOL, VERSION = "stack_check", "stack-1"
NS_DEFAULT, SEEDS_DEFAULT = "1,2,4,8", "0,1"
HOLDS, LAUNCH = 0.9, 0.8            # the design note's reading (section 4), fixed before this tool ran
FIRST_K = 4                         # "처음 4개 규칙의 유지율" (design note, section 3)
DONE = 0.5                          # a rule "works" at dev reward >= 0.5 (design note: 됨)
MEMORY_TARGET_GIB = 30.0            # a v9 session's peak (status.json max_memory_allocated_gib 29.5-30.6)
ANSWER_CHARS = 400
TOL = 1e-9

# write_tool.Session.edits_tensors keys (the rank-1 pattern of cf_prob_rescore.py, branch daehanwon/1.1-cfp ff5736c, copied)
RANK1_U = re.compile(r"^s(\d+)_u_L(\d+)$")
RANK1_V = re.compile(r"^s(\d+)_v_L(\d+)$")
RANK1_SCALE = re.compile(r"^s(\d+)_scale$")


def log(msg):
    print(f"[stack {C.now_kst()}] {msg}", flush=True)


def project_path(p):
    p = Path(p)
    return p if p.is_absolute() else C.ROOT / p


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rnd(x, n=4):
    return None if x is None else round(float(x), n)


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=C._json_default) + "\n")


# ---------------------------------------------------------------- edits

def rank1_stack(z):
    """[(edits, scale)] in stack order i = 0, 1, ...; edits = [dict(layer, u, v)] (float32 cpu tensors, as Session.stack
    held them; s{i}_scale already holds 2^k). Copied from cf_prob_rescore.rank1_stack (ff5736c)."""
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
        edits = []
        for l in ls:
            edits.append({"layer": l, "u": torch.from_numpy(np.asarray(z[f"s{i}_u_L{l}"], np.float32).copy()),
                          "v": torch.from_numpy(np.asarray(z[f"s{i}_v_L{l}"], np.float32).copy())})
            used |= {f"s{i}_u_L{l}", f"s{i}_v_L{l}"}
        stack.append((edits, float(np.asarray(z[f"s{i}_scale"]).reshape(()))))
        used.add(f"s{i}_scale")
        layers.append(ls)
    return stack, {"n_stack": len(stack), "scales": [s for _, s in stack], "n_layers": [len(x) for x in layers],
                   "u_norm": [rnd(float(torch.stack([e["u"] for e in ed]).norm()), 6) for ed, _ in stack],
                   "unused_keys": sorted(set(keys) - used)}


def entries(s):
    """the rule's stack entries as Session.stack holds them; edit ids carry the session id, so the signatures of
    different rules never collide in Session's dev_eval cache"""
    return [{"edit_id": f"{s['session_id']}#{i}", "k": k, "edits": edits, "scale": scale}
            for i, (k, (edits, scale)) in enumerate(zip(s["ks"], s["stack"]))]


# ---------------------------------------------------------------- sessions

def resolve_session(entry):
    p = project_path(entry)
    if not p.is_dir() and entry.count("/") == 1:
        run, sid = entry.split("/")
        p = C.V / "runs" / run / "sessions" / sid
    return p


def load_sessions(entry_list, expect):
    sel, skipped = [], []
    for e in entry_list:
        p = resolve_session(e)
        base = {"entry": e, "path": str(p), "session_id": p.name, "run_id": p.parent.parent.name}
        r = C.read_json(p / "result.json")
        if not isinstance(r, dict):
            skipped.append(dict(base, reason="result.json missing or unreadable"))
            continue
        man = C.read_json(p.parent.parent / "manifest.json", {}) or {}
        st = C.read_json(p.parent.parent / "status.json", {}) or {}
        commit = str(man.get("git_commit") or "")
        info = dict(base, git_commit=commit, run_job_args=man.get("job_args"), source_gpu_type=st.get("gpu_type"),
                    arm=r.get("arm"), version=r.get("version"), task=r.get("task"), task_source=r.get("task_source"),
                    split=r.get("split"), episode=r.get("episode"), seed=r.get("seed"), episode_id=r.get("episode_id"),
                    rule_source=r.get("rule_source"), status=r.get("status"), finished_at=r.get("finished_at"),
                    dev_reward_final=r.get("dev_reward_final"), test_reward=r.get("test_reward"),
                    test_target_success=r.get("test_target_success"), test_control_kept=r.get("test_control_kept"),
                    chosen=(r.get("detail") or {}).get("chosen"))
        if r.get("status") != "ok":
            skipped.append(dict(info, reason=f"result status {r.get('status')!r}"))
            continue
        if expect and not any(commit.startswith(c) for c in expect):
            skipped.append(dict(info, reason=f"run commit {commit[:12]} not in --expect-commits {expect}"))
            continue
        missing = [k for k in ("task", "split", "episode", "seed", "episode_id", "dev_reward_final") if r.get(k) is None]
        if missing:
            skipped.append(dict(info, reason=f"result.json lacks {missing}"))
            continue
        npz = p / "edits.npz"
        if not npz.exists():
            skipped.append(dict(info, reason="no edits.npz (no edit was installed)"))
            continue
        try:
            with np.load(npz) as z:
                stack, einfo = rank1_stack(z)
        except Exception as ex:                                        # noqa: BLE001  (recorded; the rule is left out)
            skipped.append(dict(info, reason=f"edits.npz not a rank-1 stack: {type(ex).__name__}: {ex}"))
            continue
        ks = [x.get("strength_k") for x in r.get("edits") or []]
        if len(ks) != len(stack):
            skipped.append(dict(info, reason=f"result edits ({len(ks)}) != npz stack ({len(stack)})"))
            continue
        bad = [i for i, (k, (_, sc)) in enumerate(zip(ks, stack)) if k is None or abs(2.0 ** k - sc) > 1e-6]
        if bad:
            skipped.append(dict(info, reason=f"strength_k vs s{{i}}_scale disagree at {bad}: k {ks}, scales "
                                             f"{einfo['scales']}"))
            continue
        sel.append(dict(info, ks=ks, stack=stack, edit_info=einfo, edits_npz_sha256=C.sha256_file(npz), result=r))
    seen, out = {}, []
    for s in sel:
        if s["episode_id"] in seen:
            sys.exit(f"refused: two sessions of episode {s['episode_id']}: {seen[s['episode_id']]} and {s['path']} "
                     f"(one rule = one session)")
        seen[s["episode_id"]] = s["path"]
        out.append(s)
    out.sort(key=lambda s: (str(s["task"]), int(s["episode"]), s["session_id"]))
    return out, skipped


def smoke_pick(sel, n=3):
    """up to n rules, one per task source in turn (so a smoke sees CounterFact's and IFEval's graders when both exist)"""
    by = {}
    for s in sel:
        by.setdefault(str(s["task_source"]), []).append(s)
    pick = []
    while len(pick) < n and any(by.values()):
        for src in sorted(by):
            if by[src] and len(pick) < n:
                pick.append(by[src].pop(0))
    return sorted(pick, key=lambda s: (str(s["task"]), int(s["episode"]), s["session_id"]))


# ---------------------------------------------------------------- the evaluation target only

class _NoBuildLM:
    """Session.__init__ resets the build model's stack (lm.set_stack([])); dev_eval never reads the build model, so the
    float32 build model is not loaded. Anything that would use it fails loudly."""

    def set_stack(self, stack):
        if stack:
            raise RuntimeError("stack_check: the float32 build model is not loaded")

    def __getattr__(self, name):
        raise RuntimeError(f"stack_check: the float32 build model is not loaded (lm.{name})")


class EvalModels:
    """write_tool.Models without the build model: the bfloat16 evaluation target, the per-episode answer cache and the
    token counter (Models._count: the active session and the job's progress)"""

    def __init__(self, progress, W):
        self.progress, self.session = progress, None
        self._count_fn = W.Models._count
        self.lm = _NoBuildLM()
        self.ev = C.EvalTarget(counter=self._count)
        torch.cuda.empty_cache()
        self.cache = {}

    def _count(self, tin, tout):
        self._count_fn(self, tin, tout)


# ---------------------------------------------------------------- metrics

def group_kept(r, g):
    b = (r.get("by_group") or {}).get(g)
    if not b or not b.get("base_successes"):
        return None
    return b["retained"] / b["base_successes"]


def metrics(r):
    return {"dev_reward": r.get("reward"), "target_success": r.get("target_success"), "gain": r.get("gain"),
            "control_kept": r.get("control_kept"), "general_kept": group_kept(r, "general_controls"),
            "nearby_kept": group_kept(r, "nearby_controls"), "override_kept": group_kept(r, "override_controls"),
            "side_effect_same_answer": r.get("side_effect_same_answer"), "by_group": r.get("by_group")}


def compare_recorded(rec, r):
    """the solo evaluation against the session's recorded dev_reward_final / dev_detail_final"""
    rd = rec.get("dev_detail_final") or {}
    diffs = {}
    for k in ("reward", "target_success", "control_kept", "gain", "side_effect_same_answer"):
        a = rec.get("dev_reward_final") if k == "reward" else rd.get(k)
        b = r.get(k)
        if a is None and b is None:
            continue
        if a is None or b is None or abs(float(a) - float(b)) > TOL:
            diffs[k] = {"recorded": a, "reproduced": b}
    if rd.get("by_group") is not None and rd.get("by_group") != r.get("by_group"):
        diffs["by_group"] = {"recorded": rd.get("by_group"), "reproduced": r.get("by_group")}
    return {"match": not diffs, "recorded_dev_reward_final": rec.get("dev_reward_final"),
            "reproduced_dev_reward": r.get("reward"), "differences": diffs}


def ratio(a, b):
    return None if a is None or not b else a / b


def make_row(seed, n, pos, s, m, solo, solo_out, out, seconds, recorded_dev):
    ctrl_ids = [it["id"] for g in s["sess"].task.control_groups for it in s["sess"].dev[g]]
    base = s["sess"].base_dev
    return {"order_seed": seed, "N": n, "position": pos, "session_id": s["session_id"], "task": s["task"],
            "episode": s["episode"], "episode_id": s["episode_id"],
            **{k: (rnd(v) if k != "by_group" else v) for k, v in m.items()},
            "solo": {k: rnd(v) for k, v in solo.items() if k != "by_group"},
            "retention_dev": rnd(ratio(m["dev_reward"], solo["dev_reward"])),
            "retention_dev_vs_recorded": rnd(ratio(m["dev_reward"], recorded_dev)),
            "retention_target": rnd(ratio(m["target_success"], solo["target_success"])),
            "general_kept_change": rnd(None if m["general_kept"] is None or solo["general_kept"] is None
                                       else m["general_kept"] - solo["general_kept"]),
            "changed_vs_solo": sum(1 for i in out if out[i] != solo_out.get(i)),
            "controls_changed_vs_original": sum(1 for i in ctrl_ids if out.get(i) != base.get(i)),
            "n_dev_items": len(out), "seconds": round(seconds, 2)}


def summarize_rows(rs):
    with_solo = [x for x in rs if x["retention_dev"] is not None]
    first = sorted(rs, key=lambda x: x["position"])[:min(FIRST_K, len(rs))]
    first = [x for x in first if x["retention_dev"] is not None]
    return {"n_rules": len(rs), "n_rules_solo_dev_positive": len(with_solo),
            "rules_solo_dev_zero": [x["session_id"] for x in rs if x["retention_dev"] is None],
            "retention_dev_mean": rnd(mean([x["retention_dev"] for x in with_solo])),
            "retention_dev_min": rnd(min([x["retention_dev"] for x in with_solo])) if with_solo else None,
            "n_retention_below_0.9": sum(1 for x in with_solo if x["retention_dev"] < HOLDS),
            "retention_first_rules": {"k": len(first), "mean": rnd(mean([x["retention_dev"] for x in first]))},
            "retention_target_mean": rnd(mean([x["retention_target"] for x in rs])),
            "dev_mean": rnd(mean([x["dev_reward"] for x in rs])),
            "solo_dev_mean": rnd(mean([x["solo"]["dev_reward"] for x in rs])),
            "ratio_of_means": rnd(ratio(mean([x["dev_reward"] for x in rs]), mean([x["solo"]["dev_reward"] for x in rs]))),
            "target_success_mean": rnd(mean([x["target_success"] for x in rs])),
            "solo_target_success_mean": rnd(mean([x["solo"]["target_success"] for x in rs])),
            "general_kept_mean": rnd(mean([x["general_kept"] for x in rs])),
            "solo_general_kept_mean": rnd(mean([x["solo"]["general_kept"] for x in rs])),
            "general_kept_min": rnd(min([x["general_kept"] for x in rs if x["general_kept"] is not None], default=None)),
            "control_kept_mean": rnd(mean([x["control_kept"] for x in rs])),
            "solo_control_kept_mean": rnd(mean([x["solo"]["control_kept"] for x in rs])),
            "n_works": sum(1 for x in rs if (x["dev_reward"] or 0) >= DONE),
            "n_works_solo": sum(1 for x in rs if (x["solo"]["dev_reward"] or 0) >= DONE)}


def summarize(rows, seeds, ns):
    per = {}
    for seed in seeds:
        for n in ns:
            rs = [x for x in rows if x["order_seed"] == seed and x["N"] == n and "error" not in x]
            if rs:
                per[f"seed{seed}_N{n}"] = dict(summarize_rows(rs), order_seed=seed, N=n)
    by_n = {}
    for n in ns:
        g = [v for v in per.values() if v["N"] == n]
        if not g:
            continue
        by_n[str(n)] = {"n_orders": len(g)}
        for k in ("retention_dev_mean", "retention_dev_min", "dev_mean", "solo_dev_mean", "ratio_of_means",
                  "retention_target_mean", "general_kept_mean", "solo_general_kept_mean", "general_kept_min",
                  "control_kept_mean", "solo_control_kept_mean"):
            by_n[str(n)][k] = rnd(mean([v[k] for v in g]))
        by_n[str(n)]["retention_first_rules_mean"] = rnd(mean([v["retention_first_rules"]["mean"] for v in g]))
        by_n[str(n)]["n_retention_below_0.9"] = [v["n_retention_below_0.9"] for v in g]
        by_n[str(n)]["n_works"] = [v["n_works"] for v in g]
        by_n[str(n)]["n_works_solo"] = [v["n_works_solo"] for v in g]
    reading = None
    done_n = [n for n in ns if str(n) in by_n and n > 1]
    if done_n:
        n = 8 if 8 in done_n else max(done_n)
        ret = by_n[str(n)]["retention_dev_mean"]
        verdict = (None if ret is None else
                   "holds: retention >= 0.9, no problem to solve at this scale; the consolidation main experiment is not "
                   "launched" if ret >= HOLDS else
                   "fails: retention < 0.8; section 3 of the design note is launched as planned" if ret < LAUNCH else
                   "in between (0.8 <= retention < 0.9): not decided by this check")
        reading = {"N": n, "retention_dev_mean_over_orders": ret, "rule": f"design note section 4: >= {HOLDS} holds, "
                   f"< {LAUNCH} launch section 3", "verdict": verdict,
                   "note": "the reading is for N = 8 as pre-registered; another N is shown only when 8 was not run"
                   if n == 8 else f"N = 8 was not run here; the largest N run ({n}) is shown, not the pre-registered one"}
    return per, by_n, reading


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="the output folder (run.py passes its run folder)")
    ap.add_argument("--config")                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sessions", required=True, help="comma-separated session folders or <run_id>/<session_id>")
    ap.add_argument("--expect-commits", default="", help="comma-separated commit prefixes; other runs' sessions are left out")
    ap.add_argument("--ns", default=NS_DEFAULT)
    ap.add_argument("--seeds", default=SEEDS_DEFAULT)
    ap.add_argument("--min-rules", type=int, default=1, help="refuse to start with fewer usable sessions (not in --smoke)")
    args, _ = ap.parse_known_args([a for a in sys.argv[1:] if a != "--"])
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    out = project_path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "stack_check.json").exists() and not resume:
        sys.exit(f"refused: {out}/stack_check.json exists; use --resume or a new run folder")
    ns = sorted({int(x) for x in args.ns.split(",") if x.strip()})
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    expect = [c.strip() for c in args.expect_commits.split(",") if c.strip()]
    if not ns or min(ns) < 1 or not seeds:
        sys.exit(f"refused: --ns {args.ns!r} / --seeds {args.seeds!r}")

    sel, skipped = load_sessions([e.strip() for e in args.sessions.split(",") if e.strip()], expect)
    if smoke:
        sel, ns, seeds = smoke_pick(sel), [n for n in ns if n <= 2] or [1], seeds[:1]
    if not sel or (not smoke and len(sel) < args.min_rules):
        sys.exit(f"refused: {len(sel)} usable sessions (--min-rules {args.min_rules}); left out: "
                 f"{json.dumps([(s['entry'], s['reason']) for s in skipped], ensure_ascii=False)[:2000]}")
    n_rules = len(sel)
    log(f"{n_rules} rules selected, {len(skipped)} left out; N {ns}; order seeds {seeds}; smoke {smoke}")
    for s in skipped:
        log(f"left out: {s['entry']}: {s['reason']}")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    planned = 2 * n_rules + sum(n for _ in seeds for n in ns if 1 < n <= n_rules)
    prog.update(stage="load", n=planned, k=0, errors=0, last_progress_at=C.now_kst())
    import write_tool as W
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget = dict(tcfg["budget"])
    models = EvalModels(prog, W)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t_load = time.time() - t_start
    log(f"evaluation target loaded on {device} in {t_load:.0f} s; max_memory_allocated "
        f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    k_done, errors, warnings = 0, 0, []

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    rows_path, ans_path = out / "rows.jsonl", out / "answers.jsonl"
    prev = {}
    if resume and rows_path.exists():
        for ln in rows_path.read_text().splitlines():
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            if x.get("N", 0) > 1 and "error" not in x:
                prev[(x["order_seed"], x["N"], x["session_id"])] = x
        log(f"resume: {len(prev)} stacked rows reused from {rows_path}")
    else:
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
            append_jsonl(ans_path, {"kind": "base", "session_id": tag,
                                    "answers": {i: a[:ANSWER_CHARS] for i, a in sess.base_dev.items()}})
            tick(f"base {tag}")
            t1 = time.time()
            solo_out, r = sess.dev_eval(entries(s))
            s["seconds_solo"] = round(time.time() - t1, 2)
            s.update(sess=sess, task_ref=ref, solo_out=solo_out, solo=metrics(r), reproduction=compare_recorded(s["result"], r),
                     n_dev_items={g: len(sess.dev[g]) for g in task.groups})
            append_jsonl(ans_path, {"kind": "solo", "session_id": tag,
                                    "answers": {i: a[:ANSWER_CHARS] for i, a in solo_out.items()}})
            rep = s["reproduction"]
            log(f"{tag}: base {s['seconds_base']} s; solo dev {rnd(r['reward'])} (recorded {rnd(s['dev_reward_final'])}"
                f"{'' if rep['match'] else ', MISMATCH ' + ','.join(rep['differences'])}), target {rnd(r['target_success'])}, "
                f"controls {rnd(r['control_kept'])}, general {rnd(group_kept(r, 'general_controls'))}; {s['seconds_solo']} s")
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
        warnings.append(f"{n_rules - len(usable)} selected rules failed to rebuild; orders are drawn over the {len(usable)} left")
    sel = usable
    n_rules = len(sel)
    t_rules = time.time() - t_start - t_load

    def sess_record(s):
        keep = ("entry", "path", "session_id", "run_id", "git_commit", "run_job_args", "source_gpu_type", "arm", "version",
                "task", "task_source", "split", "episode", "seed", "episode_id", "rule_source", "status", "finished_at",
                "dev_reward_final", "test_reward", "test_target_success", "test_control_kept", "chosen", "ks", "edit_info",
                "edits_npz_sha256", "task_ref", "reproduction", "n_dev_items", "seconds_base", "seconds_solo")
        d = {k: s.get(k) for k in keep}
        d["solo"] = {k: (rnd(v) if k != "by_group" else v) for k, v in (s.get("solo") or {}).items()}
        return d

    rows, orders = [], {}
    t_stack0 = time.time()

    def write_out(partial):
        per, by_n, reading = summarize(rows, seeds, ns)
        mem = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
        w = list(warnings)
        if mem is not None and mem > MEMORY_TARGET_GIB:
            w.append(f"max_memory_allocated {mem} GiB > {MEMORY_TARGET_GIB}")
        gpus = sorted({str(s.get("source_gpu_type")) for s in sel})
        if any(g != device for g in gpus):
            w.append(f"source sessions ran on {gpus}; this check on {device} (reproduction may differ)")
        total = time.time() - t_start
        C.write_json(out / "stack_check.json", {
            "tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "partial": partial, "device": device,
            "script_sha256": C.sha256_file(Path(__file__).resolve()),
            "args": {"sessions": args.sessions, "expect_commits": expect, "ns": ns, "seeds": seeds, "smoke": smoke,
                     "resume": resume, "run_dir": str(out)},
            "design": "records/results/2026-12-02_잠_통합_설계.md section 4",
            "stacking": "the first N rules' edits [(edits, scale)] applied one after another on the original down_proj "
                        "weights (EvalTarget.set_stack, each addition rounded to bfloat16), every included rule evaluated "
                        "with write_tool.Session.dev_eval on its own dev items, grader and controls",
            "retention": "retention_dev = dev reward with the stack / the same rule's solo dev reward measured here; the "
                         "summary mean is over rules with a solo dev reward > 0",
            "n_rules": n_rules, "sessions": [sess_record(s) for s in sel], "skipped": skipped,
            "reproduction": {"n_match": sum(1 for s in sel if s["reproduction"]["match"]),
                             "n_compared": len(sel),
                             "mismatches": [s["session_id"] for s in sel if not s["reproduction"]["match"]]},
            "orders": orders, "summary_per_order": per, "summary_by_N": by_n, "reading": reading,
            "rows": rows, "errors": errors, "warnings": w, "max_memory_allocated_gib": mem,
            "timing_s": {"load": round(t_load, 1), "rules_base_and_solo": round(t_rules, 1),
                         "base_per_rule": {s["session_id"]: s.get("seconds_base") for s in sel},
                         "solo_per_rule": {s["session_id"]: s.get("seconds_solo") for s in sel},
                         "stacked": round(time.time() - t_stack0, 1), "total": round(total, 1)},
            "gpu_hours": round(total / 3600, 4)})

    write_out(True)
    for seed in seeds:
        perm = np.random.default_rng(seed).permutation(n_rules).tolist()
        order = [sel[i] for i in perm]
        orders[str(seed)] = [s["session_id"] for s in order]
        log(f"order seed {seed}: {[s['task'] + ':' + str(s['episode']) for s in order]}")
        for n in ns:
            if n > n_rules:
                warnings.append(f"N = {n} > {n_rules} rules: skipped")
                continue
            stack = [e for s in order[:n] for e in entries(s)]
            for pos, s in enumerate(order[:n]):
                key = (seed, n, s["session_id"])
                if key in prev:
                    rows.append(prev[key])
                    continue
                t0 = time.time()
                try:
                    o, r = s["sess"].dev_eval(stack)
                    row = make_row(seed, n, pos, s, metrics(r), s["solo"], s["solo_out"], o, time.time() - t0,
                                   s["dev_reward_final"])
                    if n > 1:
                        append_jsonl(ans_path, {"kind": "stack", "order_seed": seed, "N": n, "session_id": s["session_id"],
                                                "answers": {i: a[:ANSWER_CHARS] for i, a in o.items()}})
                except Exception as ex:                                # noqa: BLE001  (recorded; the next rule runs)
                    errors += 1
                    row = {"order_seed": seed, "N": n, "position": pos, "session_id": s["session_id"],
                           "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                    log(f"seed {seed} N {n} {s['session_id']} FAILED: {row['error']}")
                rows.append(row)
                append_jsonl(rows_path, row)
                if n > 1:
                    tick(f"seed{seed} N{n} {s['task']}:{s['episode']}")
            rs = [x for x in rows if x["order_seed"] == seed and x["N"] == n and "error" not in x]
            if rs:
                sm = summarize_rows(rs)
                log(f"seed {seed} N {n}: retention {sm['retention_dev_mean']} (min {sm['retention_dev_min']}, "
                    f"{sm['n_retention_below_0.9']} under 0.9), dev {sm['dev_mean']} vs solo {sm['solo_dev_mean']}, "
                    f"general kept {sm['general_kept_mean']} vs solo {sm['solo_general_kept_mean']}, works "
                    f"{sm['n_works']}/{sm['n_works_solo']}")
        write_out(True)

    ev = models.ev                                     # every dev_eval put the original weights back (Session.stack = [])
    ev.set_stack([])
    restored = all(torch.equal(m.weight.data, w0) for m, w0 in zip(ev.down, ev.W0))
    if not restored:
        warnings.append("restore check failed: down_proj weights differ from the original after set_stack([])")
    write_out(False)
    _, by_n, reading = summarize(rows, seeds, ns)
    for n, v in by_n.items():
        log(f"N {n}: retention over orders {v['retention_dev_mean']}, general kept {v['general_kept_mean']} "
            f"(solo {v['solo_general_kept_mean']})")
    if reading:
        log(f"reading at N {reading['N']}: {reading['verdict']}")
    log(f"done: {len(rows)} rows, {errors} errors, max_memory_allocated "
        f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, {time.time() - t_start:.0f} s")
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_target=round((time.time() - t_start) / 3600, 6))
    return 0 if errors == 0 and restored else 1


if __name__ == "__main__":
    sys.exit(main())
