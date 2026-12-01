#!/usr/bin/env python3
"""Build 1.0/dashboard/data.json from run records only (directive v2 §5.1). Nothing here is typed in by hand.

Standard library only, so the watcher (§4.5) can run it anywhere.

    python3 1.0/dashboard/build_data.py            # writes 1.0/dashboard/data.json
    python3 1.0/dashboard/build_data.py --root X   # X stands in for 1.0/ (tests); archive is X/../archive/0.x

Reads
  runs/*/result.json          one per session, §12 format
  runs/*/status.json          heartbeat, §4.5 (progress keys k, n)
  runs/*/.lock                PID of the run.py wrapper while the run runs, §4.5
  runs/_alive.json            which locks have a live wrapper PID: {"checked_at", "host", "locks": {run_id: {"pid",
                              "alive"}}}, written on the run host by `run.py --alive` and pulled here by watch.py.
                              A lock counts as running only when this file says alive. Without the file (runs on
                              this machine) the lock's PID is checked locally.
  runs/*/manifest.json        experiment and start time, §4.1
  cost/ledger.jsonl           started/finished lines, §3.2
  ops/watch_heartbeat.json    watcher heartbeat, §4.5 (key last_check_at, ISO time)
  analysis/verdicts.json      optional: {"1.0_B": "통과", ...}; only the six verdict words of §5.7
  prereg/criteria.md          if present: hash of its last commit
  ../archive/0.x/cost_final.jsonl   resources used before 1.0

Ledger lines this file reads (contract for 1.0/tools/run.py):
  every line: event ("started" | "finished"), run_id, experiment ("1.0_A" ...), kind ("session", "sweep",
              "server", "check", ...), arm or variant (판, optional), smoke (bool)
  finished:   status (ok | failed | killed | smoke | crashed), gpu_type, and either gpu_hours or
              gpu_hours_editor + gpu_hours_target; target_tokens_in/out, editor_tokens_in/out,
              editor_flops, target_flops, wall_clock_s.
              kind=server lines also carry gpu_hours_idle (server time with no session, §3.1).
  GPU-hour total = sum over finished non-server lines + gpu_hours_idle of finished server lines
  (session lines already hold their share of server time, §3.1, so a server's busy time is not added twice).

result.json editor names: the five editors of §7.2 (any "org/" prefix is dropped), or for the editor-free
reference lines of §9.2 one of "tool_only", "random_search", "position_oracle".
"""
import argparse
import datetime as dt
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261205          # §4.6: bootstrap seed
BOOT = 10000             # §10: 10,000 resamples
KST = dt.timezone(dt.timedelta(hours=9))
VERDICTS = ("통과", "일부 통과", "기준 미달", "음성", "기준선", "진행 중")
EXP_RE = re.compile(r"^1\.0_([A-Z])$")

EDITORS = {  # result.json editor name (lower case) -> column key; order = column order of §5.5(3)
    "qwen3.5-0.8b": "qwen08b", "qwen3.5-2b": "qwen2b", "qwen3.5-4b": "qwen4b",
    "gpt-oss-20b": "oss20b", "gpt-oss-120b": "oss120b",
}
REFS = ("tool_only", "random_search", "position_oracle")
COL_ORDER = ["tool_only", "random_search", "qwen08b", "qwen2b", "qwen4b", "oss20b", "oss120b", "position_oracle",
             "qwen2b_notool", "oss120b_notool", "qwen08b_oracle", "qwen2b_oracle"]
PAIRS = [("qwen2b", "oss120b"), ("oss120b", "tool_only"), ("qwen2b", "tool_only"), ("qwen2b", "random_search"),
         ("qwen2b", "qwen2b_notool"), ("oss120b", "oss120b_notool")]


def read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def read_jsonl(p):
    out = []
    try:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return out


def kst(epoch):
    return dt.datetime.fromtimestamp(epoch, KST)


def iso_to_kst_str(s):
    """ISO time (any zone; naive = UTC as on the servers) -> 'YYYY-MM-DD HH:MM'."""
    if s is None:
        return None
    try:
        if isinstance(s, (int, float)):
            return kst(s).strftime("%Y-%m-%d %H:%M")
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.timezone.utc)
        return t.astimezone(KST).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return None


def exp_key(exp):
    m = EXP_RE.match(str(exp or ""))
    return m.group(1) if m else None


def task_key(task):
    # explicit: no substring rule, so e.g. ifeval_json_format is never pooled with structured_response_default
    t = str(task or "").lower()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_") or "unknown"


def col_key(r):
    arm = str(r.get("arm") or "").lower()
    if arm in REFS and not r.get("editor"):          # 1.0_A reference lines carry their name in "arm", editor None
        return arm
    e = str(r.get("editor") or "").split("/")[-1].lower()
    if e in REFS:
        return e
    c = EDITORS.get(e)
    if c is None:
        return None
    if r.get("has_write_tool") is False:
        c += "_notool"
    elif r.get("has_position_oracle") is True:
        c += "_oracle"
    return c


def num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


# ---------------------------------------------------------------- liveness of lock files (§4.5)

def local_pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def live_locks(root, now):
    """run_ids whose .lock belongs to a live wrapper (§4.5). Trusts runs/_alive.json from the run host when present."""
    alive = read_json(root / "runs" / "_alive.json")
    out = []
    for lk in sorted((root / "runs").glob("*/.lock")):
        rid = lk.parent.name
        if isinstance(alive, dict):
            if ((alive.get("locks") or {}).get(rid) or {}).get("alive") is True:
                out.append(rid)
            continue
        try:
            pid = int(lk.read_text().split()[0])
        except Exception:
            continue
        if local_pid_alive(pid):
            out.append(rid)
    return out


# ---------------------------------------------------------------- statistics (§10: episode cluster bootstrap)

def _q(sorted_vals, p):
    return sorted_vals[min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))]


def cluster_boot(by_ep):
    """by_ep: {episode: [values]}. Mean and 95% interval by resampling episodes, fixed seed (§4.6)."""
    eps = sorted(by_ep, key=str)
    vals = [v for e in eps for v in by_ep[e]]
    if not vals:
        return None
    mean = sum(vals) / len(vals)
    out = {"mean": mean, "lo": None, "hi": None, "lo_one": None, "n": len(vals), "n_episodes": len(eps)}
    if len(eps) < 2:
        return out
    rng = random.Random(SEED)
    k = len(eps)
    sums = [(sum(by_ep[e]), len(by_ep[e])) for e in eps]
    ms = []
    for _ in range(BOOT):
        s = c = 0
        for _ in range(k):
            a, b = sums[rng.randrange(k)]
            s += a
            c += b
        ms.append(s / c)
    ms.sort()
    out.update(lo=_q(ms, 0.025), hi=_q(ms, 0.975), lo_one=_q(ms, 0.05))
    return out


SESSION_GLOBS = ("*/result.json", "*/sessions/*/result.json", "*_sessions/*/result.json")


def session_files(root):
    """Every result.json a session can write: run folders, <run>/sessions/<sid>/, and the shared
    --sessions-dir folders of the 1.0_A shard runners (runs/1.0_A_sessions/<sid>/). 12-01 17:3x (main): also the finished
    1.0_A reference sessions of GB10 and MLML that watch.py host_sessions copies to runs_hosts/<run>/sessions/<sid>/
    (it skips a session folder already under runs/*/sessions/, a cs103 record copied to the host)."""
    out = {p for g in SESSION_GLOBS for p in (root / "runs").glob(g)}
    out |= set((root / "runs_hosts").glob("*/sessions/main__*/result.json"))
    out |= set((root / "runs_hosts").glob("*/sessions/sel__*/result.json"))      # 17:4x: MLML IFEval selection (task filter)
    return sorted(out)


def exploratory_editors(root):
    """editors.yaml editors marked exploratory: true (gpt-5, theo gpt-token (가)): lower-case names"""
    import yaml
    try:
        cfg = yaml.safe_load((root.parent / "1.0" / "configs" / "editors.yaml").read_text()
                             if (root.parent / "1.0" / "configs" / "editors.yaml").exists()
                             else (root / "configs" / "editors.yaml").read_text()) or {}
    except Exception:
        return {"gpt-5"}
    return {str(k).lower() for k, v in (cfg.get("editors") or {}).items() if isinstance(v, dict) and v.get("exploratory")} or {"gpt-5"}


def dropped_pairs(root):
    """§4.5: a pair whose session failed on infrastructure twice leaves EVERY arm and reference line.
    Sources: records with infra_attempts >= 2 or a requeued (_rq) record that failed on infrastructure,
    and schedule.py queue.json entries in state "dropped"."""
    out = set()
    explo = exploratory_editors(root)        # gpt-5 (API, exploratory): its failures (API errors, the 45 USD stop) never drop a pair
    for p in session_files(root):
        r = read_json(p)
        if not isinstance(r, dict) or r.get("status") == "smoke" or "smoke" in str(r.get("run_id") or ""):
            continue
        if str(r.get("editor") or "").split("/")[-1].lower() in explo:
            continue
        rq_fail = str(r.get("run_id") or p.parent.name).endswith("_rq") and r.get("status") in ("infra_failed", "dropped")
        if (num(r.get("infra_attempts")) or 0) >= 2 or rq_fail or r.get("status") == "dropped":
            out.add((task_key(r.get("task")), str(r.get("episode_id") or r.get("episode")), str(r.get("seed"))))
    for q in (root / "runs").glob("*/queue.json"):
        d = read_json(q) or {}
        if d.get("smoke"):
            continue
        for sp in d.get("sessions") or []:
            if str(sp.get("editor") or "").lower() in explo:
                continue
            if sp.get("state") == "dropped":
                # sp["episode"] is the episode SEED (int); session keys use the episode_id string
                out.add((task_key(sp.get("task")), str(sp.get("episode_id") or sp.get("episode")), str(sp.get("seed"))))
    return out


TOOL_V2_AT = "2026-12-01T10:32"   # main 6b57b4e: write tool v2 (opt) merged; earlier main sessions used the closed form


def load_sessions(root):
    """Every non-smoke session with a test reward. Duplicates of one (experiment, column, task, episode, seed)
    keep the earliest start and are listed in integrity (§4.5: never keep the better of two runs).
    Pairs dropped under §4.5 are removed from every column; their keys are returned."""
    sessions, dups, seen, selection = [], [], {}, []
    dropped = dropped_pairs(root)
    copies = set()
    for p in session_files(root):
        r = read_json(p)
        if not isinstance(r, dict) or r.get("status") == "smoke" or "smoke" in str(r.get("run_id") or ""):
            continue
        # one record can sit in two places (runs/<run>/sessions/<sid>/ and the shared runs/1.0_A_sessions/<sid>/);
        # the same (run, session, start) is one session, not a duplicate run
        ident = (r.get("run_id"), r.get("session_id"), r.get("started_at"))
        if r.get("session_id") and ident in copies:
            continue
        copies.add(ident)
        if r.get("stage") == "selection":                  # development-split diagnostics (§9.2 5-7), not main-run pairs
            selection.append({"task": task_key(r.get("task")), "col": str(r.get("arm") or ""), "episode": r.get("episode_id") or r.get("episode"),
                              "dev_reward": num(r.get("dev_reward_final")), "status": r.get("status")})
            continue
        c, ek = col_key(r), exp_key(r.get("experiment"))
        if c is None or ek is None:
            continue
        cost = r.get("cost") or {}
        ef, tf = num(cost.get("editor_flops")), num(cost.get("target_flops"))
        ge, gt = num(cost.get("gpu_hours_editor")), num(cost.get("gpu_hours_target"))
        s = {
            "run_id": r.get("run_id") or p.parent.name, "exp": ek, "col": c, "task": task_key(r.get("task")),
            "episode": r.get("episode_id") or r.get("episode"), "seed": r.get("seed"), "stage": r.get("stage"),
            "dev_reward": num(r.get("dev_reward_final")), "session_id": r.get("session_id"),
            "test_reward": num(r.get("test_reward")), "test_target_success": num(r.get("test_target_success")),
            "test_control_kept": num(r.get("test_control_kept")),
            "editor_total_params": num(r.get("editor_total_params")),
            "editor_active_params": num(r.get("editor_active_params")),
            "editor_flops": ef, "total_flops": (ef or 0) + (tf or 0) if (ef is not None or tf is not None) else None,
            "gpu_hours": (ge or 0) + (gt or 0) if (ge is not None or gt is not None) else None,
            "wall_clock_s": num(cost.get("wall_clock_s")), "status": r.get("status"),
            "started_at": r.get("started_at"), "finished_at": r.get("finished_at"), "_raw": r,
        }
        if s["test_reward"] is None or (s["task"], str(s["episode"]), str(s["seed"])) in dropped:
            continue
        # a main session started before the write tool v2 (opt computation) was merged ran the old closed-form tool
        # (e.g. 1.0_A_r1 at 04:14, killed): not main-run data, so it neither counts nor shadows a current session
        if str(s["started_at"] or "") < TOOL_V2_AT:
            continue
        key = (ek, c, s["task"], str(s["episode"]), str(s["seed"]))
        if key in seen:
            dups.append(s["run_id"])
            if str(s["started_at"]) >= str(seen[key]["started_at"]):
                continue
            sessions.remove(seen[key])
        seen[key] = s
        sessions.append(s)
    return sessions, dups, selection, sorted(dropped)


def mean_of(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def compute_core(sessions):
    """core[col][task] for the tables and figures; pairs[task]['a__b'] = paired differences (§10)."""
    core, tasks = {}, []
    for s in sessions:
        if s["task"] not in tasks:
            tasks.append(s["task"])
    for c in COL_ORDER:
        for t in tasks:
            ss = [s for s in sessions if s["col"] == c and s["task"] == t]
            if not ss:
                continue
            by_ep, by_ep_k = {}, {}
            for s in ss:
                by_ep.setdefault(str(s["episode"]), []).append(s["test_reward"])
                if s["test_control_kept"] is not None:
                    by_ep_k.setdefault(str(s["episode"]), []).append(s["test_control_kept"])
            core.setdefault(c, {})[t] = {
                "n": len(ss), "test_reward": cluster_boot(by_ep), "control_kept": cluster_boot(by_ep_k),
                "editor_flops": mean_of(s["editor_flops"] for s in ss),
                "total_flops": mean_of(s["total_flops"] for s in ss),
                "gpu_hours": mean_of(s["gpu_hours"] for s in ss),
                "wall_clock_s": mean_of(s["wall_clock_s"] for s in ss),
                "editor_total_params": mean_of(s["editor_total_params"] for s in ss),
                "editor_active_params": mean_of(s["editor_active_params"] for s in ss),
            }
    pairs = {}
    for t in tasks:
        for a, b in PAIRS:
            A = {(str(s["episode"]), str(s["seed"])): s["test_reward"] for s in sessions if s["col"] == a and s["task"] == t}
            B = {(str(s["episode"]), str(s["seed"])): s["test_reward"] for s in sessions if s["col"] == b and s["task"] == t}
            by_ep = {}
            for k in sorted(set(A) & set(B)):
                by_ep.setdefault(k[0], []).append(A[k] - B[k])
            if by_ep:
                pairs.setdefault(t, {})[f"{a}__{b}"] = cluster_boot(by_ep)
    return core, pairs, tasks


def examples(sessions):
    """Real examples for the three step cards (§5.5(1)), taken from the best-scoring session of the claim
    column (smaller editor + tool), else any editor session. Nothing is made up: missing fields stay None."""
    pref = [s for s in sessions if s["col"] in ("qwen2b", "qwen08b")] or [s for s in sessions if s["col"] in EDITORS.values()]
    if not pref:
        return None
    s = max(pref, key=lambda x: (x["test_reward"], str(x["run_id"])))
    r = s["_raw"]
    ex = {"run_id": s["run_id"], "exp": "1.0_" + s["exp"], "question": None, "before": None,
          "instruction": None, "positions": None, "strength_mult": None, "after_question": None, "after": None}
    for call in r.get("tool_calls") or []:
        summ = call.get("returned_summary")
        if "compare" in str(call.get("name", "")).lower() and isinstance(summ, dict):
            q, a = summ.get("question"), summ.get("target_answer", summ.get("current"))
            if q and a:
                ex["question"], ex["before"] = str(q), str(a)
                break
    edits = r.get("edits") or []
    fe = r.get("final_edit_id")
    e = None
    if isinstance(fe, int) and 0 <= fe < len(edits):
        e = edits[fe]
    elif edits:
        e = edits[-1]
    if isinstance(e, dict):
        ex["instruction"] = e.get("instruction_sentence")
        pos = e.get("positions")
        ex["positions"] = ", ".join(map(str, pos)) if isinstance(pos, list) else (str(pos) if pos else None)
        k = num(e.get("strength_k"))
        ex["strength_mult"] = 2.0 ** k if k is not None else None
    outs = r.get("example_outputs") or []
    if outs and isinstance(outs[0], dict):
        ex["after_question"], ex["after"] = outs[0].get("question"), outs[0].get("output")
    return ex


# ---------------------------------------------------------------- cost (§3)

def row_hours(r):
    if num(r.get("gpu_hours")) is not None:
        return r["gpu_hours"]
    a, b = num(r.get("gpu_hours_editor")), num(r.get("gpu_hours_target"))
    return (a or 0) + (b or 0) if (a is not None or b is not None) else None


HOST_LEDGERS = (("cost/hosts/gb10.jsonl", "GB10 서버"), ("cost/hosts/mlml_bengio.jsonl", "MLML bengio"))


def ledger_paths(root):
    """the cs103 ledger and the copies of the GB10 and MLML ledgers (1.0/ops/watch.py hosts() copies them each cycle).
    Every host's run.py appends to its own ledger, so a GPU-hour spent on GB10 or MLML is only in that host's file."""
    return [root / "cost" / "ledger.jsonl"] + [root / rel for rel, _ in HOST_LEDGERS]


def all_ledgers(root):
    """one list over every host's ledger (§3: all GPU-hours); exact duplicate lines once; host tag added where missing"""
    out, seen = [], set()
    for path, host in zip(ledger_paths(root), ["cs103"] + [h for _, h in HOST_LEDGERS]):
        for r in read_jsonl(path):
            k = json.dumps(r, sort_keys=True, ensure_ascii=False)
            if k in seen:
                continue
            seen.add(k)
            out.append(r if r.get("host") else dict(r, host=host))
    return out


def cost_from_ledger(ledger):
    fin = [r for r in ledger if r.get("event") == "finished"]
    started = {r.get("run_id") for r in ledger if r.get("event") == "started"}
    unfinished = sorted(x for x in started - {r.get("run_id") for r in fin} if x)
    # GPU-hours (§3.1, verifier B6-2): every finished line's own gpu_hours, once. A server line is the editor
    # server's whole wall (busy + idle); a session or sweep line is its target card's wall. The per-session
    # editor share in result.json is shown only in the per-edit cost table, never added here (no double count).
    groups, total, server_h = {}, 0.0, 0.0
    for r in fin:
        h = row_hours(r)
        total += h or 0.0
        if r.get("kind") == "server":
            server_h += h or 0.0
        var = "편집자 서버" if r.get("kind") == "server" else (r.get("variant") or r.get("arm"))
        key = (str(r.get("experiment") or "–"), str(var or "–"), str(r.get("gpu_type") or "–"))
        g = groups.setdefault(key, {"experiment": key[0], "variant": key[1], "gpu_type": key[2], "gpu_hours": 0.0,
                                     "target_tokens": 0, "editor_tokens": 0, "editor_flops": 0.0, "wall_clock_s": 0.0,
                                     "n_ok": 0, "n_failed": 0, "n_killed": 0, "n_smoke": 0, "_flops_missing": 0})
        g["gpu_hours"] += h or 0.0
        g["target_tokens"] += int((num(r.get("target_tokens_in")) or 0) + (num(r.get("target_tokens_out")) or 0))
        g["editor_tokens"] += int((num(r.get("editor_tokens_in")) or 0) + (num(r.get("editor_tokens_out")) or 0))
        if r.get("kind") == "session":                   # a missing FLOP count is "–", never 0 (verifier B6-3)
            ef = num(r.get("editor_flops"))
            if ef is None:
                g["_flops_missing"] += 1
            else:
                g["editor_flops"] += ef
        g["wall_clock_s"] += num(r.get("wall_clock_s")) or 0.0
        st = "smoke" if r.get("smoke") is True else r.get("status")
        g[{"ok": "n_ok", "killed": "n_killed", "smoke": "n_smoke"}.get(st, "n_failed")] += 1
    for g in groups.values():
        if g.pop("_flops_missing"):
            g["editor_flops"] = None
    rows = sorted(groups.values(), key=lambda g: (g["experiment"], g["variant"], g["gpu_type"]))
    fl = [g["editor_flops"] for g in rows]
    tot = {"gpu_hours": total, "server_gpu_hours": server_h,
           "target_tokens": sum(g["target_tokens"] for g in rows), "editor_tokens": sum(g["editor_tokens"] for g in rows),
           "editor_flops": None if any(x is None for x in fl) else sum(fl), "wall_clock_s": sum(g["wall_clock_s"] for g in rows),
           "n_ok": sum(g["n_ok"] for g in rows), "n_failed": sum(g["n_failed"] for g in rows),
           "n_killed": sum(g["n_killed"] for g in rows), "n_smoke": sum(g["n_smoke"] for g in rows)}
    return {"rows": rows, "total": tot, "n_unfinished": len(unfinished), "n_lines": len(ledger),
            "n_other": sum(1 for g in rows if not exp_key(g["experiment"]))}


def pre10(path):
    rows = read_jsonl(path)
    runs = [r for r in rows if r.get("kind") == "run"]
    known = [r for r in runs if num(r.get("gpu_hours")) is not None]
    totals = [r for r in rows if r.get("kind") == "total"]
    st = {}
    for r in runs:
        st[r.get("status")] = st.get(r.get("status"), 0) + 1
    types = []
    for r in runs:
        t = r.get("gpu_type")
        if t and t != "mixed" and t not in types:
            types.append(t)
    return {"present": bool(rows), "gpu_hours": sum(r["gpu_hours"] for r in known), "n_runs": len(runs),
            "n_unknown_hours": len(runs) - len(known), "n_ok": st.get("ok", 0),
            "n_failed": st.get("failed", 0) + st.get("crashed", 0), "n_killed": st.get("killed", 0),
            "n_smoke": st.get("smoke", 0), "gpu_types": ", ".join(types) or None,
            "total_line": num(totals[-1].get("gpu_hours_total")) if totals else None}


# ---------------------------------------------------------------- the rest

def git_commit_of(repo, rel):
    p = repo / rel
    if not p.exists():
        return {"present": False, "commit": None, "clean": None}
    try:
        h = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%h", "--", rel],
                           capture_output=True, text=True, timeout=20).stdout.strip() or None
        dirty = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", rel], timeout=20).returncode != 0
    except Exception:
        h, dirty = None, None
    return {"present": True, "commit": h, "clean": (not dirty) if dirty is not None else None}


def pair_lists(repo):
    """(configs/1_0_A.yaml, the merged pair lists, the kept main pairs) read the way the runners read them: its
    `episodes` files merged by pairlist.load, its main_pairs_k applied by pairlist.main_pairs (run_1_0_A.py and
    schedule.py call the same two functions; theo gpu-budget (나): k0..k3 per task)."""
    tools = str(repo / "1.0" / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import pairlist as PL
    import yaml
    acfg = yaml.safe_load((repo / "1.0" / "configs" / "1_0_A.yaml").read_text()) or {}
    epj = PL.load(repo, acfg["episodes"])
    return acfg, epj, PL.main_pairs(epj["pairs"], acfg["main_pairs_k"]), PL


def arg_value(args, name):
    """the value of `name` in a recorded argument list ("--x v" or "--x=v"), else None"""
    for i, x in enumerate(args):
        if x == name and i + 1 < len(args):
            return args[i + 1]
        if x.startswith(name + "="):
            return x.split("=", 1)[1]
    return None


def local_only_tasks(v):
    """an --only-tasks value as a manifest recorded it on the run host: a selection_summary.json path written there
    (absolute, e.g. /data/daehan/Flexible_WSP/1.0/runs/<run>/selection_summary.json) is read here from the same place
    under this repo's 1.0/ (cs103.sh pull10 brings the summaries back); names and relative paths are kept"""
    out = []
    for item in [x.strip() for x in str(v).split(",") if x.strip()]:
        p = Path(item)
        if item.endswith(".json") and p.is_absolute() and not p.exists() and "1.0" in p.parts:
            item = str(Path(*p.parts[p.parts.index("1.0"):]))
        out.append(item)
    return ",".join(out)


def main_plan(root, repo):
    """The planned sessions (theo gpu-budget (가)(나), 12-01). Main pairs = the kept pairs (pair_lists) of the main tasks;
    1.0_C = those of them marked marked_1_0_C. The main tasks (configs/1_0_A.yaml main_tasks): all_with_pairs = every
    task with kept pairs; passing = the tasks a non-smoke 1.0_A selection summary (runs/*/selection_summary.json, the
    latest complete verdict per task) passed, plus the tasks a non-smoke 1.0_A run that runs main pairs was given with
    --only-tasks (its manifest's job_args, or its summary's only_tasks). A run with --stages selection runs no main
    pair, so its --only-tasks is not counted (verifier 12-01, 2nd). A complete task with no verdict (too few usable
    episodes) does not run main pairs. While a task with kept pairs is still neither judged nor given, or an
    --only-tasks list cannot be read (only_tasks_errors), the main plan is unknown (None, shown "–"); n_main_so_far
    counts the tasks known so far. Selection = every selection episode of the tasks with kept pairs x arms_selection."""
    acfg, epj, kept, PL = pair_lists(repo)
    with_pairs = []
    for q in kept:
        if q["task"] not in with_pairs:
            with_pairs.append(q["task"])
    known = set(with_pairs)
    verdict, given, errors = {}, set(), []
    for p in sorted((root / "runs").glob("*/manifest.json")):
        m = read_json(p) or {}
        if not str(m.get("job") or "").endswith("run_1_0_A.py") or m.get("smoke"):
            continue
        ja = [str(x) for x in (m.get("job_args") or [])]
        v = arg_value(ja, "--only-tasks")
        if not v or arg_value(ja, "--stages") == "selection":
            continue
        try:
            given |= set(PL.parse_only_tasks(repo, local_only_tasks(v), known)[0])
        except ValueError as e:
            errors.append(f"{p.parent.name}: {e}")
            print(f"main_plan: {p.parent.name} --only-tasks {v!r}: {e}", file=sys.stderr)
    for p in sorted((root / "runs").glob("*/selection_summary.json")):
        d = read_json(p) or {}
        if d.get("smoke"):
            continue
        at = str(d.get("written_at") or "")
        for t, v in (d.get("selection") or {}).items():
            if t in known and isinstance(v, dict) and v.get("complete"):
                if t not in verdict or at >= verdict[t][0]:
                    verdict[t] = (at, v.get("passes_1_0_A_condition"))
        if d.get("stages") != "selection":
            given |= set((d.get("only_tasks") or {}).get("tasks") or []) & known
    rule = acfg.get("main_tasks")
    if rule == "all_with_pairs":
        tasks, pending = list(with_pairs), []
    else:
        chosen = {t for t, (_, ok) in verdict.items() if ok is True} | given
        tasks = [t for t in with_pairs if t in chosen]
        pending = [t for t in with_pairs if t not in verdict and t not in given]
    known_plan = rule == "all_with_pairs" or (not pending and not errors)
    main = [q for q in kept if q["task"] in tasks]
    n_sel_eps = sum(len(epj["families"][t].get("selection") or []) for t in with_pairs)
    # theo power-alloc (가) 12-01 14:51: the pair ks differ per column (1_0_A.yaml arms_main_k for the reference lines,
    # schedule.yaml experiments.1.0_B.pairs_k for the editors); a column not named there runs every kept k
    import yaml
    sched = yaml.safe_load((repo / "1.0" / "configs" / "schedule.yaml").read_text()) or {}
    col_ks = {a: v for a, v in (acfg.get("arms_main_k") or {}).items()}
    for ed, v in ((((sched.get("experiments") or {}).get("1.0_B") or {}).get("pairs_k")) or {}).items():
        if ed.lower() in EDITORS:
            col_ks[EDITORS[ed.lower()]] = v
    n_by_col = {c: sum(1 for q in main if col_ks.get(c) is None or int(q["k"]) in {int(k) for k in col_ks[c]})
                for c in CAND_EXP if not c.endswith("_notool")}
    return {"main_tasks_rule": rule, "main_pairs_k": acfg.get("main_pairs_k"), "pair_files": epj["files"],
            "pairs_k_by_col": col_ks, "n_by_col_so_far": n_by_col, "n_by_col": n_by_col if known_plan else None,
            "pairs_in_files": len(epj["pairs"]), "pairs_kept": len(kept), "tasks_with_pairs": len(with_pairs),
            "tasks_judged": len(verdict), "tasks_passed": sum(1 for _, ok in verdict.values() if ok is True),
            "tasks_no_verdict": sum(1 for _, ok in verdict.values() if ok is None),
            "tasks_given": len(given), "tasks_pending": len(pending), "main_tasks": tasks, "only_tasks_errors": errors,
            "n_main_so_far": len(main), "n_c_so_far": sum(1 for q in main if q.get("marked_1_0_C")),
            "n_main": len(main) if known_plan else None,
            "n_c": sum(1 for q in main if q.get("marked_1_0_C")) if known_plan else None,
            "arms_main": list(acfg.get("arms_main") or []), "arms_selection": list(acfg.get("arms_selection") or []),
            "n_selection": n_sel_eps * len(acfg.get("arms_selection") or [])}


def prereg_files(repo):
    """§4.8: the pair lists and the question pool are committed before the main runs; their hashes go on the experiments
    tab. Every pair-list file configs/1_0_A.yaml names (IWIBench and the adapters), each with its pair count and its
    kept main pairs (main_pairs_k)."""
    import hashlib
    out = []
    try:
        acfg, epj, _, PL = pair_lists(repo)
        ep_files = [(f, "짝 목록 (과제, episode, seed)" + (" · 어댑터 (IFEval, CounterFact)" if "adapters" in f else " · IWIBench"))
                    for f in epj["files"]]
        ks = {int(k) for k in acfg["main_pairs_k"]}
    except Exception:
        ep_files, ks = [("1.0/prereg/episodes.json", "짝 목록 (과제, episode, seed)"),
                        ("1.0/prereg/episodes_adapters.json", "짝 목록 (과제, episode, seed) · 어댑터 (IFEval, CounterFact)")], None
    for rel, name in ep_files + [("1.0/prereg/question_pool.json", "질문 풀 (u, v 계산용 공개 질문)"),
                                 ("1.0/prereg/criteria.md", "판정 기준과 예측")]:
        p = repo / rel
        g = git_commit_of(repo, rel)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()[:8] if p.exists() else None
        extra = ""
        if p.exists() and rel.startswith("1.0/prereg/episodes"):
            j = read_json(p) or {}
            pairs = [x for x in (j.get("pairs") or j.get("main_pairs") or []) if isinstance(x, dict)]
            fams = sorted({str(x.get("task") or x.get("family")) for x in pairs})
            n_kept = sum(1 for x in pairs if ks is not None and int(x.get("k", -1)) in ks)
            extra = (f"짝 {len(pairs)}개 (본 실행 k{min(ks)}~k{max(ks)} {n_kept}개), 과제 {len(fams)}개" if ks
                     else f"짝 {len(pairs)}개, 과제 {len(fams)}개") if pairs else ""
        if p.exists() and rel.endswith("question_pool.json"):
            j = read_json(p)
            qs = j.get("questions") if isinstance(j, dict) else j
            extra = f"질문 {len(qs):,}개 (nq_open train)" if isinstance(qs, list) else ""
        extra = extra or "–"
        out.append({"name": name, "path": rel, "sha8": sha, "commit": g["commit"] if g["present"] else None,
                    "state": "커밋함" if g["present"] and g["clean"] and g["commit"] else ("고친 뒤 커밋 안 함" if g["present"] else "아직 없음"),
                    "extra": extra})
    return out


def external_refs(here):
    """reference numbers from outside 1.0 with their sources (1.0/dashboard/external_refs.yaml, §5.9, §8.3)"""
    try:
        import yaml
        d = yaml.safe_load((here / "external_refs.yaml").read_text()) or {}
    except (OSError, ImportError):
        return {"groups": []}
    return {"groups": d.get("groups") or []}


# ---------------------------------------------------------------- one list of items (theo 12-01: the candidate list, the
# experiment list and '지금 도는 것' must match; every one opens the same detail page). Every run is attached to one item.
CAND_EXP = {"tool_only": "1.0_A", "random_search": "1.0_A", "position_oracle": "1.0_A", "qwen08b": "1.0_B", "qwen2b": "1.0_B",
            "qwen4b": "1.0_B", "oss20b": "1.0_B", "oss120b": "1.0_B", "qwen2b_notool": "1.0_C", "oss120b_notool": "1.0_C"}
CAND_NAME = {"tool_only": "도구만(기본 설정)", "random_search": "도구 + 무작위 탐색", "position_oracle": "도구 + 자리 정답",
             "qwen08b": "Qwen3.5-0.8B + 도구", "qwen2b": "Qwen3.5-2B + 도구", "qwen4b": "Qwen3.5-4B + 도구",
             "oss20b": "gpt-oss-20b + 도구", "oss120b": "gpt-oss-120b + 도구",
             "qwen2b_notool": "Qwen3.5-2B, 도구 없음", "oss120b_notool": "gpt-oss-120b, 도구 없음"}
CAND_WHAT = {"tool_only": "편집자 없이 기본 지시문과 '답의 1번째 토큰'으로 쓰기 도구만 돌린 참조선",
             "random_search": "편집자 없이 같은 예산으로 켜질 자리를 무작위로 찔러 본 참조선",
             "position_oracle": "편집자 없이 KL로 찾은 자리 정답을 준 천장 참조선",
             "qwen08b": "대상보다 작은 편집자(0.8B)가 쓰기 도구를 쥔다", "qwen2b": "대상보다 작은 편집자(2B)가 쓰기 도구를 쥔다. 주 가설의 편집자다",
             "qwen4b": "대상과 같은 크기 편집자(4B)가 쓰기 도구를 쥔다", "oss20b": "활성 파라미터만 대상보다 작은 편집자(20b)가 쓰기 도구를 쥔다",
             "oss120b": "큰 편집자(120b)가 쓰기 도구를 쥔다. 작은 편집자를 견줄 기준이다",
             "qwen2b_notool": "2B가 쓰기 도구 없이 가중치를 직접 고친다(인터페이스 대조)", "oss120b_notool": "120b가 쓰기 도구 없이 가중치를 직접 고친다(인터페이스 대조)"}


def run_item(rid, mf):
    job = str(mf.get("job") or "")
    ed = str(mf.get("editor") or "").split("/")[-1].lower()
    if "calibrate" in job:
        return "prep_calib"
    if "check_toolcall" in job:
        return "prep_toolcall"
    if "run_1_0_A" in job:
        return "exp_A"
    if "editor_server" in job or mf.get("kind") == "server":
        return "cand_" + EDITORS[ed] if ed in EDITORS else "exp_B"
    c = col_key(mf) if mf.get("editor") else None
    if c in CAND_EXP:
        return "cand_" + c
    exp = exp_key(mf.get("experiment"))
    return "exp_" + exp if exp else "exp_B"


def items_list(root, repo, sessions, running, runs, core, tasks, plan):
    # planned per candidate = the main pairs of the main tasks (main_plan: both pair lists, main_pairs_k, the tasks that
    # passed the 1.0_A condition or were given with --only-tasks); None while only the selection stage has run
    active_arms = (set(plan["arms_main"]) | set(plan["arms_selection"])) if plan else set(REFS)
    n_pairs, n_c = (plan["n_main"], plan["n_c"]) if plan else (None, None)
    by_col = plan.get("n_by_col") if plan else None          # per column ks (theo power-alloc (가)); None while unknown
    items = []
    for c, exp in CAND_EXP.items():
        ss = [s for s in sessions if s["col"] == c]
        planned = n_c if c.endswith("_notool") else (by_col.get(c, n_pairs) if by_col is not None else n_pairs)
        live = [r for r in running if r.get("item") == "cand_" + c or (exp == "1.0_A" and r.get("item") == "exp_A")]
        run_ids = [r["run_id"] for r in live]
        means = [core[c][t]["test_reward"]["mean"] for t in tasks if c in core and t in core[c] and core[c][t].get("test_reward")]
        if c in REFS and c not in active_arms and len(ss) < (planned or 0):
            state = "보류"
        elif planned and len(ss) >= planned:
            state = "끝남"
        elif any(not r.get("smoke") for r in live):
            state = "도는 중"
        elif live:
            state = "점검 중"
        else:
            state = "진행 중" if ss else "대기"
        items.append({"key": "cand_" + c, "col": c, "kind": "후보", "experiment": exp, "name": CAND_NAME[c], "what": CAND_WHAT[c],
                      "n_done": len(ss), "n_planned": planned or None, "mean_reward": num(round(sum(means) / len(means), 4)) if means else None,
                      "n_running": len(run_ids), "state": state, "smaller": c in ("qwen08b", "qwen2b")})
    for k, nm, q in (("prep_toolcall", "편집자 도구 호출 형식 점검", "편집자 다섯이 쓰기 도구를 형식대로 부르는가"),
                     ("prep_calib", "IWIBench 과제군 보정", "어느 과제군의 어느 episode를 쓸 수 있는가")):
        rr = [r for r in runs if r.get("item") == k]
        live = [r for r in running if r.get("item") == k]
        items.append({"key": k, "col": None, "kind": "준비", "experiment": "준비", "name": nm, "what": q, "n_done": None, "n_planned": None,
                      "mean_reward": None, "n_running": len(live), "state": "도는 중" if live else ("끝남" if rr else "대기"), "smaller": False})
    return items


CARD_OWNER = {"GPU1": "1.0_A", "GPU2": "1.0_B·1.0_C", "GPU3": "1.0_B·1.0_C", "GPU4": "1.0_B·1.0_C"}   # card split, 12-01 15:4x


def fmt_dur(sec):
    """seconds -> '3시간 12분' / '45분' (None -> None)"""
    if sec is None:
        return None
    m = int(round(sec / 60))
    return f"{m // 60}시간 {m % 60}분" if m >= 60 else f"{m}분"


def n_only_tasks(root, rid):
    """the number of tasks in a run's --only-tasks (its manifest job_args), or None (12-01 17:3x, §5.1: no hand-written
    numbers on the screen; the queue label said '13과제' after it took 14)"""
    if root is None:
        return None
    args = (read_json(root / "runs" / rid / "manifest.json") or {}).get("job_args") or []
    if "--only-tasks" not in args[:-1]:
        return None
    return len([t for t in str(args[args.index("--only-tasks") + 1]).split(",") if t.strip()])


def run_label(rid, what, root=None):
    """a readable name for one runner or queue on the status panel"""
    import re
    n = n_only_tasks(root, rid)
    m = re.match(r"1\.0_A_sel_cf_s(\d+)", rid)
    if m:
        return f"A 과제 거르기: CounterFact 선택용 shard {m.group(1)} (도구만·자리 정답, 개발 문항)"
    m = re.match(r"1\.0_A_sel_ife_s(\d+)", rid)
    if m:
        return f"A 과제 거르기: IFEval 선택용 shard {m.group(1)} (도구만·자리 정답, 개발 문항)"
    names = {"code": "코드 바꾸기", "json": "JSON", "tool_cf4code": "CounterFact 넷 + 코드 바꾸기 도구만"}
    m = re.match(r"1\.0_A_main_(.+?)(_pg\d*|_m)?$", rid)
    if m:
        nm = "CounterFact" if re.fullmatch(r"cf\d*", m.group(1)) else names.get(m.group(1), m.group(1))
        return f"A 참조선: {nm}{f' {n}과제' if n and nm == 'CounterFact' else ''} (도구만·무작위 탐색·자리 정답·검증)"
    if rid.startswith("1.0_BC_main"):
        return "B·C 본 실행: 편집자 다섯 + 도구 없음 둘" + (f" ({n}과제)" if n else "")
    if rid.startswith("1.0_BC_gpt5"):
        return "B 탐색: gpt-5 편집자"
    return what or rid


# minutes per session by (editor, arm) before a queue has its own finished sessions: means of the 12-01 tool-v2
# sessions (smoke and main, result.json started_at -> finished_at, measured 16:3x)
SESSION_MIN_PRIOR = {("qwen3.5-0.8b", "tool"): 1.0, ("qwen3.5-2b", "tool"): 4.5, ("qwen3.5-4b", "tool"): 12.0,
                     ("gpt-oss-20b", "tool"): 19.0, ("gpt-oss-120b", "tool"): 12.6, ("gpt-5", "tool"): 10.0,
                     ("qwen3.5-2b", "notool"): 1.5, ("gpt-oss-120b", "notool"): 0.8}
SESSION_CAP_DEFAULT = {"qwen3.5-0.8b": 1, "qwen3.5-2b": 3, "qwen3.5-4b": 1, "gpt-oss-20b": 2, "gpt-oss-120b": 1, "gpt-5": 2}


def bc_session_slots(root, q):
    """sessions a queue can run at once (12-01 16:5x: was a fixed 3 from the 16:1x placement; 1.0_BC_main_5 runs 2):
    per session card of configs/schedule.yaml placement.session_cards, whole session_need_gib sessions under the card
    cap (card_cap_fraction x card_total_mib) after the editor servers of queue.json placed on that card whose run is
    still running (status.json); editors.yaml gpu_memory_utilization x card memory each. Returns (slots, text)."""
    import yaml
    try:
        cfg = yaml.safe_load((root / "configs" / "schedule.yaml").read_text()) or {}
        ecfg = (yaml.safe_load((root / "configs" / "editors.yaml").read_text()) or {}).get("editors") or {}
        total = float(cfg["card_total_mib"])
        cap = float(cfg["card_cap_fraction"]) * total
        need = float(cfg["session_need_gib"]) * 1024
        cards = list((cfg.get("placement") or {}).get("session_cards") or [])
    except (OSError, ValueError, KeyError, TypeError):
        return 2, "카드 배치를 읽지 못해 2로 둠"
    used = {c: 0.0 for c in cards}
    for ed, sv in (q.get("servers") or {}).items():
        c = sv.get("card")
        st = read_json(root / "runs" / str(sv.get("run_id")) / "status.json") or {}
        if c in used and st.get("state") == "running":
            used[c] += float((ecfg.get(ed) or {}).get("gpu_memory_utilization") or 0) * total
    per = {c: max(0, int((cap - used[c]) // need)) for c in cards}
    return max(1, sum(per.values())), "·".join(f"{c} {n}개" for c, n in per.items())


def bc_cards(root):
    """the cs103 cards a session queue uses: configs/schedule.yaml placement (server cards and session cards), sorted"""
    import yaml
    try:
        pl = (yaml.safe_load((root / "configs" / "schedule.yaml").read_text()) or {}).get("placement") or {}
        cs = set((pl.get("servers") or {}).values()) | set(pl.get("session_cards") or [])
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return "·".join(sorted(cs)) if cs else None


def bc_queue_model(root, rid, now):
    """expected time left for a session queue (schedule.py): per editor, the sessions left x the mean minutes per
    session (this queue's finished sessions, blended with SESSION_MIN_PRIOR) / the editor's live session cap, and the
    total over the session slots; the larger of the two, +10% for server starts. Returns (seconds, basis text)."""
    q = read_json(root / "runs" / rid / "queue.json") or {}
    ss = q.get("sessions") or []
    if not ss:
        return None, None
    caps = dict(SESSION_CAP_DEFAULT)
    caps.update({k: int(v) for k, v in (q.get("session_caps") or {}).items() if v})
    obs = {}
    for sp in ss:
        if sp.get("state") != "done":
            continue
        res = read_json(root / "runs" / sp["run_id"] / "result.json") or {}
        try:
            w = (dt.datetime.fromisoformat(res["finished_at"]) - dt.datetime.fromisoformat(res["started_at"])).total_seconds() / 60
        except (KeyError, TypeError, ValueError):
            continue
        obs.setdefault((sp.get("editor"), sp.get("arm")), []).append(w)
    left, per_ed, slot_min = {}, {}, 0.0
    for sp in ss:
        st = sp.get("state")
        if st not in ("pending", "pending_resume", "running"):
            continue
        key = (sp.get("editor"), sp.get("arm"))
        o, prior = obs.get(key, []), SESSION_MIN_PRIOR.get(key, 12.0)
        m = (sum(o) + 2 * prior) / (len(o) + 2)          # two prior sessions' weight
        m = m / 2 if st == "running" else m                 # a running one is about half done
        per_ed[key[0]] = per_ed.get(key[0], 0.0) + m
        left[key[0]] = left.get(key[0], 0) + 1
        slot_min += m
    if not per_ed:
        return 0.0, "남은 세션 없음"
    ed_min = {e: v / max(1, caps.get(e, 1)) for e, v in per_ed.items()}
    slots, slot_txt = bc_session_slots(root, q)              # session cards x whole sessions beside their servers
    slowest = max(ed_min, key=ed_min.get)
    tot = max(ed_min[slowest], slot_min / slots) * 1.1
    basis = (f"편집자별 남은 세션 × 세션당 평균 시간 ÷ 동시 수로 계산. 가장 오래 걸리는 편집자 {slowest}: 남은 {left[slowest]}세션, "
             f"한 번에 {caps.get(slowest, 1)}개, 약 {fmt_dur(ed_min[slowest] * 60)}. 세션 자리 {slots}개({slot_txt}): "
             f"모든 세션 합 약 {fmt_dur(slot_min * 60 / slots)}")
    return tot * 60, basis


def runner_rate(root, rid, started, st, k, n, now):
    """(seconds left, basis) of a runner at its own rate. 12-01 16:5x: a runner that begins by reusing the finished
    records of an earlier run (1.0_A_main_cf took 20 sessions of 1.0_A_sel_cf_s0 in its first minutes, then ran 1 in 7
    minutes) showed done / elapsed as if it had run them all (end 17:52 for a run of many hours). So the first (time,
    done) this dashboard saw of each run (run id + start) is kept in out/progress_base.json. First count 0: every item
    was done in this run, rate = done / elapsed. First count > 0, seen within 6 minutes of the start: those are reused
    records, the rate is (done - first) / (time since first sight), shown once 10 minutes passed and one new item ended.
    Seen later than that (the dashboard started after the run): done / elapsed (reuse cannot be told apart there)."""
    classic = (n - k) * (now - st) / k if (st and k and n and k > 0 and n >= k and now > st) else None
    c_basis = "지금까지의 속도(끝난 수 ÷ 지난 시간)로 계산" if classic is not None else "진행 수가 아직 없어 계산하지 않음"
    if root is None or not (st and n and k is not None):
        return classic, c_basis
    path = root / "dashboard" / "out" / "progress_base.json"
    base = read_json(path) or {}
    key = f"{rid}|{started}"
    b = base.get(key)
    if not isinstance(b, dict):
        b = {"t": now, "k": int(k)}
        base[key] = b
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(base, ensure_ascii=False, indent=1) + "\n")
            os.replace(tmp, path)
        except OSError:
            pass
    t0, k0 = float(b["t"]), int(b["k"])
    if k0 == 0 or t0 - st > 360:                             # nothing reused, or not seen at its start: done / elapsed
        return classic, c_basis
    if k > k0 and now - t0 >= 600:
        return ((n - k) * (now - t0) / (k - k0),
                f"{kst(t0).strftime('%H:%M')} 뒤 새로 끝난 {k - k0}개 ÷ 그동안 지난 시간으로 계산"
                f"(시작할 때 앞 실행의 기록을 다시 쓴 {k0}개는 속도에서 뺌)")
    return None, f"시작할 때 앞 실행의 기록 {k0}개를 다시 썼다. 새로 끝난 것으로 속도를 재는 중(10분 뒤부터 계산)"


def run_progress(running, now, root=None):
    """theo 12-01 16:2x: every running runner or queue with what it is, where, done / total, start, time spent and the
    expected time left and end at the rate so far (done / elapsed). Single sessions and editor servers are left out
    (they are counted inside their queue). A session queue (1.0_BC_*) uses bc_queue_model instead of the rate."""
    rows = []
    for r in running:
        w = str(r.get("what") or "")
        if r.get("smoke") or "서버" in w or (r.get("unit") not in (None, "세션") and r.get("k") is not None and "대기열" not in w):
            continue
        if str(r.get("run_id", "")).startswith(("1.0_B_", "1.0_C_")):
            continue                                   # one session of the queue
        try:
            st = dt.datetime.strptime(str(r.get("started"))[:16], "%Y-%m-%d %H:%M").replace(tzinfo=KST).timestamp()
        except ValueError:
            st = None
        k, n = r.get("k"), r.get("n")
        el = (now - st) if st else None
        rid = str(r.get("run_id", ""))
        rem, basis = runner_rate(root, rid, r.get("started"), st, k, n, now)
        if rid.startswith("1.0_BC_") and root is not None:
            m_rem, m_basis = bc_queue_model(root, rid, now)
            if m_rem is not None:
                rem, basis = m_rem, m_basis
        label, where = run_label(rid, w, root), r.get("gpus") or "–"
        if rid.startswith("1.0_BC_") and where in ("GPU 없음", "–"):
            where = bc_cards(root) or "GPU2·GPU3·GPU4"
        rows.append({"name": label, "run_id": rid, "where": where,
                     "done": k, "planned": n, "pct": round(100 * k / n, 1) if (k is not None and n) else 0.0,
                     "started": str(r.get("started") or "–")[5:16], "elapsed": fmt_dur(el) or "–",
                     "remaining": fmt_dur(rem) or ("–" if not k else "–"), "eta": kst(now + rem).strftime("%m-%d %H:%M") if rem else "–",
                     "last": str(r.get("last_progress"))[5:16] if r.get("last_progress") else "–", "basis": basis})
    rows.sort(key=lambda x: (x["name"], x["run_id"]))
    return rows


def situation(root, ledger, running, runs_tbl, sessions, items, now, plan=None, selection=()):
    """the 'at a glance' panel (theo 12-01: from the dashboard alone it must be clear whether things are going well)"""
    gp, gpu_age = [], None
    p = root / "runs" / "_gpus.csv"
    if p.exists():
        for line in p.read_text().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) != 4:
                continue
            u, used, tot, util = parts
            try:
                name = gpu_names([u])[0]
                gp.append({"card": name, "owner": CARD_OWNER.get(name, "–"), "used_gib": round(int(used) / 1024, 1),
                           "total_gib": round(int(tot) / 1024, 1), "util": int(util),
                           "busy": "일함" if int(util) >= 10 else "놂"})
            except ValueError:
                continue
        gpu_age = round((now - p.stat().st_mtime) / 60, 1)
    gp.sort(key=lambda g: g["card"])
    kinds = {"세션": 0, "편집자 서버": 0, "실행기·대기열": 0, "보정·점검": 0}
    for r in running:
        w = r.get("what") or ""
        if "서버" in w:
            kinds["편집자 서버"] += 1
        elif "대기열" in w or "참조선" in w:
            kinds["실행기·대기열"] += 1
        elif "세션" in w:
            kinds["세션"] += 1
        else:
            kinds["보정·점검"] += 1
    refs = [x for x in items if x.get("experiment") == "1.0_A" and x.get("kind") == "후보"]
    b_main = [x for x in items if x.get("experiment") == "1.0_B" and x.get("kind") == "후보"]
    smoke_b = [r for r in runs_tbl if str(r["run_id"]).startswith("1.0_smoke_B_")]
    smoke_done = sum(1 for r in smoke_b if r["state"] in ("끝남", "끝남(점검)"))
    def total(xs):                     # None while the main plan is unknown (only the selection stage so far)
        return None if any(x["n_planned"] is None for x in xs) else sum(x["n_planned"] for x in xs)
    refs_on = [x for x in refs if x.get("state") != "보류"]
    progress = run_progress(running, now, root)
    fails = []
    for r in ledger:
        if r.get("event") != "finished" or r.get("status") not in ("killed", "crashed", "failed"):
            continue
        try:
            t = dt.datetime.fromisoformat(str(r.get("finished_at"))).timestamp()
        except Exception:
            continue
        if now - t <= 3600:
            fails.append({"run_id": r.get("run_id"), "status": r.get("status"), "reason": str(r.get("reason") or "–")[:80],
                          "at": kst(t).strftime("%H:%M"),
                          "kind": "일부러 내림" if r.get("status") == "killed" and str(r.get("reason") or "").startswith("SIGTERM") else "사고"})
    fails.sort(key=lambda f: f["at"], reverse=True)
    audit = None
    ap = root / "ops" / "audit.jsonl"
    if ap.exists():
        lines = [l for l in ap.read_text().splitlines() if l.strip()]
        if lines:
            try:
                a = json.loads(lines[-1])
                items_a = a.get("items") or []
                audit = {"at": str(a.get("at", ""))[11:16], "ok": bool(a.get("ok")),
                         "n_issues": sum(1 for i in items_a if i.get("state") != "ok"),
                         "items": [{"what": str(i.get("what", "")), "state": str(i.get("state", "")),
                                    "detail": str(i.get("detail", ""))[:160], "action": str(i.get("action", "") or "–")[:160]}
                                   for i in items_a][:12]}
            except ValueError:
                audit = None
    # penguin and MLML bengio (written by watch.py every cycle; theo 12-01: every machine we use is visible)
    hosts, hp = [], root / "runs" / "_hosts.json"
    hd = read_json(hp) if hp.exists() else None
    if isinstance(hd, dict):
        age = round((now - hp.stat().st_mtime) / 60, 1)
        pg = hd.get("penguin") or {}
        jobs = [j.get("name") for j in pg.get("jobs") or []]
        hosts.append({"name": "GB10 서버", "owner": "CPU와 GPU가 메모리를 함께 씀, 115 GiB 관문",
                      "line": (f"메모리 {pg.get('mem_used_gib')} / {pg.get('mem_total_gib')} GiB · {pg.get('temp_c')}°C"
                               if pg.get("ok") else "상태를 읽지 못함"),
                      "used_gib": pg.get("mem_used_gib") or 0, "total_gib": pg.get("mem_total_gib") or 115,
                      "jobs": ", ".join(jobs) if jobs else "없음", "n_jobs": len(jobs),
                      "busy": "일함" if jobs else "놂", "age_min": age})
        bg = hd.get("bengio") or {}
        jobs = [j.get("name") for j in bg.get("jobs") or []]
        hosts.append({"name": "MLML 서버", "owner": "A6000, 우리 몫 최대 4장",
                      "line": f"우리 작업 {len(jobs)}개" if bg.get("ok") else "상태를 읽지 못함",
                      "used_gib": len(jobs), "total_gib": 4,
                      "jobs": ", ".join(jobs) if jobs else "없음", "n_jobs": len(jobs),
                      "busy": "일함" if jobs else "놂", "age_min": age})
    return {"gpus": gp, "gpu_age_min": gpu_age, "hosts": hosts, "n_idle_hosts": sum(1 for h in hosts if h["busy"] == "놂"),
            "kinds": kinds, "progress": progress, "fails": fails[:12],
            "n_fails_hour": len(fails), "n_accidents_hour": sum(1 for f in fails if f["kind"] == "사고"),
            "n_stops_hour": sum(1 for f in fails if f["kind"] == "일부러 내림"), "audit": audit,
            "n_idle_cards": sum(1 for g in gp if g["busy"] == "놂")}


def load_versions(root):
    """1.0/ops/versions.yaml: design/code versions; a run belongs to the version current when it started (theo 12-01)"""
    try:
        import yaml
        vs = (yaml.safe_load((root / "ops" / "versions.yaml").read_text()) or {}).get("versions") or []
    except (OSError, ImportError):
        vs = []
    out = []
    for v in vs:
        try:
            t = dt.datetime.fromisoformat(str(v["start"])).timestamp()
        except Exception:
            continue
        out.append({"id": str(v["id"]), "title": str(v.get("title", "")), "start_epoch": t,
                    "start": kst(t).strftime("%m-%d %H:%M"), "changes": [str(c) for c in v.get("changes") or []]})
    out.sort(key=lambda v: v["start_epoch"])
    return out


def version_of(versions, when):
    """the version current at `when` (ISO time or 'YYYY-MM-DD HH:MM' KST string)"""
    if not versions or not when:
        return versions[0]["id"] if versions else "–"
    try:
        w = str(when)
        t = (dt.datetime.fromisoformat(w).timestamp() if "T" in w
             else dt.datetime.strptime(w[:16], "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone(dt.timedelta(hours=9))).timestamp())
    except Exception:
        return versions[-1]["id"]
    cur = versions[0]["id"]
    for v in versions:
        if v["start_epoch"] <= t:
            cur = v["id"]
    return cur


def source_mtime(root):
    ps = list((root / "runs").glob("*/result.json")) + list((root / "runs").glob("*/status.json")) + [root / "cost" / "ledger.jsonl"]
    ms = [p.stat().st_mtime for p in ps if p.exists()]
    return max(ms) if ms else None


GPU_NAMES = {"GPU-50776127": "GPU1", "GPU-37da427c": "GPU2", "GPU-a7b392fa": "GPU3", "GPU-6c3df329": "GPU4"}


def gpu_names(uuids):
    out = []
    for u in uuids or []:
        out.append(next((v for k, v in GPU_NAMES.items() if str(u).startswith(k)), str(u)[:12]))
    return out


def run_what(rid, mf):
    """one plain line saying what this run is, from its manifest (job, kind, editor, smoke), for '지금 도는 것' and the
    run tables of the detail views. The unit word goes with its progress k/n."""
    job = str(mf.get("job") or "")
    args = " ".join(map(str, mf.get("job_args") or []))
    ed = str(mf.get("editor") or "").split("/")[-1]
    smoke = " 점검 실행(n=2)" if mf.get("smoke") else ""
    if "calibrate" in job:
        sp = "test 분할" if "--split test" in args else ("분할 다시 나누기" if "--split-only" in args else "개발 분할")
        return f"IWIBench 과제군 보정 ({sp}){smoke}", "과제군"
    if "check_toolcall" in job:
        return f"편집자 도구 호출 형식 점검 ({ed})", "편집자"
    if "editor_server" in job or mf.get("kind") == "server":
        return f"편집자 서버 {ed}{smoke}", None
    if "run_1_0_A" in job:
        return f"1.0_A 참조선 (도구만, 무작위 탐색, 자리 정답){smoke}", "세션"
    if "queue" in rid or "schedule" in job:
        return f"편집자 세션 대기열{smoke}", "세션"
    if "session" in job or mf.get("kind") == "session":
        task = str(mf.get("task") or "")
        return f"편집자 세션 {ed} {task}{smoke}".strip(), "단계"
    return (job.split("/")[-1] or rid) + smoke, None


def running_list(root, now):
    out = []
    for rid in live_locks(root, now):
        d = root / "runs" / rid
        st = read_json(d / "status.json") or {}
        mf = read_json(d / "manifest.json") or {}
        exp = st.get("experiment") or mf.get("experiment")
        k = st.get("k", st.get("session_k"))
        n = st.get("n", st.get("session_n"))
        if k is None or n is None:                          # a queue (schedule.py) keeps done / total in progress.json
            pj = read_json(d / "progress.json") or {}
            if pj.get("k") is not None and pj.get("n") is not None:
                k, n = pj.get("k"), pj.get("n")
        if (k is None or n is None) and isinstance(st.get("progress"), str) and "/" in st["progress"]:
            a, b = st["progress"].split("/", 1)
            k, n = (int(a) if a.strip().isdigit() else None), (int(b) if b.strip().isdigit() else None)
        what, unit = run_what(rid, mf)
        out.append({"run_id": rid, "item": run_item(rid, mf), "smoke": bool(mf.get("smoke")), "experiment": exp, "exp": exp_key(exp), "k": num(k), "n": num(n),
                    "started": iso_to_kst_str(st.get("started_at") or mf.get("started_at")),
                    "what": what, "unit": unit, "gpus": ", ".join(gpu_names(mf.get("gpus") or st.get("gpus"))) or "GPU 없음",
                    "stage": str(st.get("stage") or "")[:80],
                    "last_progress": iso_to_kst_str(st.get("last_progress_at"))})
    return out


HOST_LABEL = {"penguin": "GB10 서버", "bengio": "MLML bengio"}   # the ledger's host field; the screen never shows the raw name


def ledger_last(ledger):
    """last ledger line of each run. A run on GB10 or MLML has no folder here, so this line (it carries the manifest's
    experiment, job, kind, smoke, host, gpu_type, started_at) stands in for the manifest."""
    last = {}
    for r in ledger:
        if r.get("run_id"):
            last[r["run_id"]] = r
    return last


def run_gpus(mf):
    if mf.get("host") in HOST_LABEL:
        return HOST_LABEL[mf["host"]] + (" · " + str(mf.get("gpu_type") or "").replace("NVIDIA ", "") if mf["host"] == "bengio" else "")
    return ", ".join(gpu_names(mf.get("gpus"))) or "GPU 없음"


def host_running(root, now, last):
    """runs alive on GB10 or MLML: named in watch.py's runs/_hosts.json (written each cycle, used only when at most 15 min
    old) and still open in that host's ledger (last line 'started'). check_dashboard.host_live recomputes the same set."""
    hp = root / "runs" / "_hosts.json"
    hd = read_json(hp) if hp.exists() else None
    if not isinstance(hd, dict) or now - hp.stat().st_mtime > 900:
        return []
    names = {j.get("name") for h in ("penguin", "bengio") for j in ((hd.get(h) or {}).get("jobs") or [])}
    out = []
    for rid in sorted(n for n in names if n):
        r = last.get(rid) or {}
        if r.get("event") != "started" or r.get("host") not in HOST_LABEL:
            continue
        what, unit = run_what(rid, r)
        # 12-01 16:2x: watch.py now copies the host run's progress.json / status.json into 1.0/runs_hosts/<run>/
        hp_ = read_json(root / "runs_hosts" / rid / "progress.json") or {}
        hs_ = read_json(root / "runs_hosts" / rid / "status.json") or {}
        k = hp_.get("k", hs_.get("k"))
        n = hp_.get("n", hs_.get("n"))
        out.append({"run_id": rid, "item": run_item(rid, r), "smoke": bool(r.get("smoke")), "experiment": r.get("experiment"),
                    "exp": exp_key(r.get("experiment")), "k": num(k), "n": num(n), "started": iso_to_kst_str(r.get("started_at")),
                    "what": what, "unit": unit, "gpus": run_gpus(r), "stage": str(hp_.get("stage") or hs_.get("stage") or "")[:80],
                    "last_progress": iso_to_kst_str(hp_.get("last_progress_at") or hs_.get("last_progress_at"))})
    return out


def runs_table(root, ledger, running_ids):
    """every 1.0 run in the ledger (one row per run, last attempt), for the detail views (§5.1: from records only)"""
    last = ledger_last(ledger)
    rows = {}
    for r in ledger:
        rid = r.get("run_id")
        if not rid or str(rid).startswith("1.0_ops_"):
            continue
        row = rows.setdefault(rid, {"run_id": rid, "experiment": r.get("experiment"), "gpu_hours": 0.0,
                                    "attempts": 0, "status": None, "started": None, "finished": None})
        if r.get("event") == "started":
            row["attempts"] += 1
            row["started"] = iso_to_kst_str(r.get("started_at"))
        elif r.get("event") == "finished":
            row["status"] = r.get("status")
            row["finished"] = iso_to_kst_str(r.get("finished_at"))
            row["gpu_hours"] += float(r.get("gpu_hours") or 0)
    out = []
    for rid, row in rows.items():
        mf = read_json(root / "runs" / rid / "manifest.json") or last.get(rid) or {}
        st = read_json(root / "runs" / rid / "status.json") or {}
        what, unit = run_what(rid, mf)
        state = "도는 중" if rid in running_ids else {"ok": "끝남", "smoke": "끝남(점검)", "killed": "멈춤", "crashed": "죽음",
                                                         "failed": "실패"}.get(row["status"] or "", row["status"] or "–")
        out.append(dict(row, item=run_item(rid, mf), what=what, unit=unit, state=state, gpu_hours=round(row["gpu_hours"], 3),
                        gpus=run_gpus(mf), smoke=bool(mf.get("smoke")),
                        k=num(st.get("k")), n=num(st.get("n")), kind=mf.get("kind")))
    out.sort(key=lambda x: x["started"] or "", reverse=True)
    return out


def _calib_when(p):
    """when a calibration summary's run last produced data: its status.json finished_at (else started_at, KST ISO),
    else the file's mtime. Not the mtime alone: pull10 rewrites summaries of old runs, which would make them 'newest'."""
    st = read_json(p.parent / "status.json") or {}
    w = st.get("finished_at") or st.get("started_at")
    if isinstance(w, str) and w:
        return w
    return dt.datetime.fromtimestamp(p.stat().st_mtime, KST).isoformat(timespec="seconds")


def _calib_rows(j):
    """per-(family, split) rows of one calibration_summary.json. Two schemas: IWIBench runs (1.0/ops/summarize_runs.py,
    "families" a list of rows with n_distinct / n_eligible / base_success_mean) and the adapter tool's own summary
    (calibrate_adapters.py calibrate or merge: "families" keyed by name, each {"source", "usable", "splits": {split:
    {"measured", "eligible", "target_success_base_measured", ...}}}). An adapter family's own usable verdict (which
    also holds the IFEval instructed bar) is kept only when that summary has both splits of the family."""
    fams_raw = j.get("families") or []
    if not isinstance(fams_raw, dict):
        return [f for f in fams_raw if isinstance(f, dict) and not f.get("error") and f.get("split")]
    rows = []
    for name, v in fams_raw.items():
        if not isinstance(v, dict):
            continue
        sp = v.get("splits") or {}
        both = all(isinstance(sp.get(s), dict) for s in ("development", "test"))
        for split, s in sp.items():
            if isinstance(s, dict):
                rows.append({"family": v.get("family") or name, "split": split, "source": v.get("source"),
                             "n_distinct": s.get("measured"), "n_eligible": s.get("eligible"),
                             "base_success_mean": s.get("target_success_base_measured"),
                             "usable_own": v.get("usable") if both else None})
    return rows


def prep_calibration(root):
    """calibration per family and split (IWIBench calibrate.py and the IFEval / CounterFact adapters), from
    runs/*/calibration_summary.json (counts only, made on the run host). Smoke calibrations are left out; per (family,
    split) the run that finished last wins (_calib_when)."""
    best = {}
    for p in sorted((root / "runs").glob("*/calibration_summary.json"), key=_calib_when):
        if "smoke" in p.parent.name:
            continue
        for f in _calib_rows(read_json(p) or {}):
            best[(f["family"], f["split"])] = dict(f, run_id=p.parent.name)
    fams = sorted({k[0] for k in best})
    rows = []
    for fam in fams:
        dv, ts = best.get((fam, "development"), {}), best.get((fam, "test"), {})
        usable = bool((dv.get("n_eligible") or 0) >= 4 and (ts.get("n_eligible") or 0) >= 8)
        if dv.get("run_id") and dv.get("run_id") == ts.get("run_id") and dv.get("usable_own") is not None:
            usable = bool(dv["usable_own"])                  # the adapter's own verdict on both splits
        rows.append({"family": fam, "source": dv.get("source") or ts.get("source"),
                     "dev_distinct": num(dv.get("n_distinct")), "dev_eligible": num(dv.get("n_eligible")),
                     "dev_base": num(dv.get("base_success_mean")),
                     "test_distinct": num(ts.get("n_distinct")), "test_eligible": num(ts.get("n_eligible")),
                     "test_base": num(ts.get("base_success_mean")),
                     "usable": usable})
    by_family = {r["family"]: r for r in rows}
    return {"rows": rows, "by_family": by_family, "n_usable": sum(r["usable"] for r in rows), "n_families": len(rows)}


def prep_toolcall(root):
    """the editors' tool-call format check (§7.2, §13 step 4), from runs/1.0_check_toolcall_*/result.json"""
    per = {}
    target = None
    for p in sorted((root / "runs").glob("1.0_check_toolcall_*/result.json"), key=lambda q: q.stat().st_mtime):
        j = read_json(p) or {}
        for name, e in (j.get("editors") or {}).items():
            sm = e.get("summary") or {}
            if not sm:
                continue
            reqs = [r for r in e.get("requests") or [] if r.get("ok")]
            per[name] = {"editor": name, "thinking": "켬" if ("think" in name or "gpt-oss" in name or name == "qwen3.5-4b") else "끔",
                         "n": num(sm.get("n")), "valid": num(sm.get("valid_call")), "hit_cap": num(sm.get("finish_length")),
                         "sec_mean": num(sm.get("seconds_mean")), "sec_max": num(sm.get("seconds_max")),
                         "tokens_mean": num(round(sum(r.get("completion_tokens") or 0 for r in reqs) / len(reqs), 1)) if reqs else None,
                         "secs": [r.get("seconds") for r in reqs], "tokens": [r.get("completion_tokens") for r in reqs],
                         "run_id": p.parent.name}
        t = j.get("target")
        if isinstance(t, dict) and t.get("ok"):
            target = {"alongside": t.get("alongside"), "max_memory_allocated_gib": num(t.get("max_memory_allocated_gib")),
                      "card_free_after_gib": num(t.get("card_free_after_gib")), "run_id": p.parent.name}
    order = ["qwen3.5-0.8b", "qwen3.5-0.8b-think", "qwen3.5-2b", "qwen3.5-2b-think", "qwen3.5-4b", "gpt-oss-20b", "gpt-oss-120b"]
    rows = [per[k] for k in order if k in per] + [v for k, v in per.items() if k not in order]
    short = {"qwen3.5-0.8b": "q08", "qwen3.5-0.8b-think": "q08t", "qwen3.5-2b": "q2", "qwen3.5-2b-think": "q2t",
             "qwen3.5-4b": "q4", "gpt-oss-20b": "o20", "gpt-oss-120b": "o120"}
    by_editor = {short[k]: {kk: vv for kk, vv in v.items() if kk not in ("secs", "tokens")} for k, v in per.items() if k in short}
    n_valid = sum((v.get("valid") or 0) for v in per.values())
    n_all = sum((v.get("n") or 0) for v in per.values())
    return {"rows": rows, "by_editor": by_editor, "target_colocation": target, "n_valid": n_valid, "n_calls": n_all}


DIAG_KIND = {"a": "채점하는 개발 문항", "b": "과제형 질문", "c": "일반 질문 + 지시문", "d": "일반 질문 + 기본 문장"}
ADAPTER_KIND = {"c": "상식 질문", "b2": "과제 모양 질문", "a": "채점하는 개발 문항"}


def diag_files(root, name):
    """runs/*/<name> (cs103, pulled by cs103.sh pull10) and runs_hosts/*/<name> (GB10 and MLML, fetched by watch.py
    host_diagnostics); a run id found in both is read from runs/. Yields (path, run id, host)."""
    seen = set()
    for p in sorted((root / "runs").glob(f"*/{name}")):
        seen.add(p.parent.name)
        yield p, p.parent.name, "cs103"
    for p in sorted((root / "runs_hosts").glob(f"*/{name}")):
        if p.parent.name in seen:
            continue
        src = read_json(p.parent / "_source.json") or {}
        yield p, p.parent.name, src.get("host")


def _int_if_whole(v):
    return int(v) if isinstance(v, float) and v.is_integer() else v


def diagnostics(root):
    """1.0_A diagnostic D6 (short optimization; dev items only).
    curves: from diag_opt.json (diag_files). One curve per (run, case, layer set): the dev reward, target success and
    control kept at each strength. case = <family>_<kind>: kind a = the scored dev target prompts (in sample), b =
    task-like questions (a file in 1.0/configs), c = general pool questions with the instruction, d = pool questions with
    the default sentence. key = the JSON key of a keyed instruction ({"who": "..."}), else None.
    adapters: from diag_opt_adapters.json (IFEval-short and CounterFact; diag_files). One entry per (run, case): the
    behaviour (the case name without its kind suffix), the training-question kind (positives_case: c = general questions,
    b2 = task-shaped questions, ...), the development episode seed, the KL weight lam (settings.lam), the training seed
    train_seed (settings.train_seed, else settings.seed, else 0), and per strength
    the dev reward, target success, target success of the original model, control kept as recorded, and the by_group counts at x1
    (tasks.py reward: gain = (edited - original) / (1 - original), at least 0, times control kept). A run still going has
    the cases it finished."""
    curves = []
    for p, rid, host in diag_files(root, "diag_opt.json"):
        j = read_json(p)
        if not isinstance(j, dict):
            continue
        for c in j.get("cases") or []:
            case = str(c.get("case") or "")
            kind = case.split("_", 1)[1] if "_" in case else None
            tid = str(c.get("task_id") or "")
            parts = tid.split("/")
            ep = c.get("episode_seed")
            if ep is None and parts[-1].isdigit():
                ep = int(parts[-1])
            m = re.search(r'\{"([^"]+)": "\.\.\."', str(c.get("instruction") or ""))
            for a in c.get("arms") or []:
                st = a.get("strengths") or []
                curves.append({"run_id": rid, "host": host, "case": case, "family": parts[1] if len(parts) > 1 else None,
                               "episode": ep, "key": m.group(1) if m else None, "kind": kind,
                               "kind_name": DIAG_KIND.get(kind), "positives": num(c.get("positives")),
                               "arm": a.get("arm"), "layers": a.get("layers"),
                               "scale": [num(s.get("scale")) for s in st],
                               "dev_reward": [num(s.get("dev_reward")) for s in st],
                               "target_success": [num(s.get("target_success")) for s in st],
                               "control_kept": [num(s.get("control_kept")) for s in st],
                               "started": iso_to_kst_str(j.get("started_at")), "finished": iso_to_kst_str(j.get("finished_at"))})
    adapters = []
    for p, rid, host in diag_files(root, "diag_opt_adapters.json"):
        j = read_json(p)
        if not isinstance(j, dict):
            continue
        for c in j.get("cases") or []:
            case = str(c.get("case") or "")
            kind = c.get("positives_case")
            beh = case[:-len("_" + kind)] if kind and case.endswith("_" + kind) else case
            parts = str(c.get("task_id") or "").split("/")
            ep = c.get("episode_seed")
            if ep is None and parts[-1].isdigit():
                ep = int(parts[-1])
            st = c.get("strengths") or []
            se = c.get("settings") or {}
            ts = se.get("train_seed", se.get("seed"))
            adapters.append({"run_id": rid, "host": host, "file": str(p.relative_to(root)), "case": case, "behaviour": beh,
                             "source": parts[0] if parts else None, "family": parts[1] if len(parts) > 1 else None,
                             "kind": kind, "kind_name": ADAPTER_KIND.get(kind, kind), "episode": ep,
                             "lam": _int_if_whole(num(se.get("lam"))),
                             "train_seed": 0 if ts is None else _int_if_whole(num(ts)),   # settings.train_seed, else settings.seed, else 0
                             "positives": num(c.get("positives")),
                             "scale": [num(s.get("scale")) for s in st],
                             "dev_reward": [num(s.get("dev_reward")) for s in st],
                             "target_success": [num(s.get("target_success")) for s in st],
                             "target_success_base": [num(s.get("target_success_base")) for s in st],
                             "control_kept": [num(s.get("control_kept")) for s in st],
                             "by_group_x1": next((s.get("by_group") for s in st if s.get("scale") == 1.0), None),   # x1 only (page size)
                             "started": iso_to_kst_str(j.get("started_at")), "finished": iso_to_kst_str(j.get("finished_at"))})
    return {"curves": curves, "n_curves": len(curves), "n_runs": len({c["run_id"] for c in curves}),
            "adapters": adapters, "n_adapters": len(adapters), "n_adapter_runs": len({a["run_id"] for a in adapters})}


ANALYSIS_COLS = {"tool_only": "도구만", "random_search": "도구 + 무작위 탐색", "position_oracle": "도구 + 자리 정답",
                 "qwen08b": "Qwen3.5-0.8B + 도구", "qwen2b": "Qwen3.5-2B + 도구", "qwen4b": "Qwen3.5-4B + 도구",
                 "oss20b": "gpt-oss-20b + 도구", "oss120b": "gpt-oss-120b + 도구",
                 "qwen2b_notool": "Qwen3.5-2B, 도구 없음", "oss120b_notool": "gpt-oss-120b, 도구 없음"}


def _no_nan(o):
    """NaN and infinities -> None (the analysis notebooks write NaN for an empty column; the page shows '–')"""
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    if isinstance(o, dict):
        return {k: _no_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_no_nan(v) for v in o]
    return o


def bc_config(root):
    """the B·C queue settings the core table's limits paragraph names (configs/schedule.yaml, §5.1: numbers on the page
    come from data): the look-ahead window and gpt-oss-120b's concurrent-session cap"""
    import yaml
    try:
        cfg = yaml.safe_load((root / "configs" / "schedule.yaml").read_text()) or {}
    except (OSError, ValueError):
        return {}
    return {"lookahead_live": cfg.get("lookahead_live"),
            "max_120b": (cfg.get("max_concurrent_sessions") or {}).get("gpt-oss-120b"),
            "priority": "·".join(cfg.get("priority_editors") or []) or "–"}


def v11_summary(root, sessions):
    """1.1 (theo 12-01 21:1x: make small editors able to edit a bigger target) from its own result files only:
    runs_hosts/1.1_*/sessions/*/result.json first, then runs/*/1.1_*/... (one per session_id). Smoke runs and failed
    sessions are left out. Per (experiment, version, arm): sessions, tasks, mean test reward, mean control kept,
    GPU-hours per session, and on the pairs (task, episode, seed) that 1.0 also ran, the means of this arm, of 1.0
    'tool only' and of 1.0 gpt-oss-120b + tool on exactly those pairs."""
    seen, recs = set(), []
    paths = sorted((root / "runs_hosts").glob("1.1_*/sessions/*/result.json")) + sorted((root / "runs").glob("*/1.1_*/sessions/*/result.json"))
    for p in paths:
        r = read_json(p)
        if not isinstance(r, dict) or r.get("session_id") in seen:
            continue
        seen.add(r.get("session_id"))
        if "smoke" in str(r.get("run_id") or "") or r.get("status") != "ok" or num(r.get("test_reward")) is None:
            continue
        recs.append(r)
    ref = {}
    for s in sessions:
        if s.get("col") in ("tool_only", "oss120b"):
            ref.setdefault((s["task"], str(s["episode"]), str(s["seed"])), {})[s["col"]] = s["test_reward"]
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    groups = {}
    for r in recs:
        groups.setdefault((str(r.get("experiment") or "1.1"), str(r.get("version") or ""), str(r.get("arm") or "")), []).append(r)
    rows = []
    for (exp, ver, arm), rs in sorted(groups.items()):
        cost = [(num((r.get("cost") or {}).get("gpu_hours_editor")) or 0) + (num((r.get("cost") or {}).get("gpu_hours_target")) or 0) for r in rs]
        keyed = [(r, ref.get((task_key(r.get("task")), str(r.get("episode_id") or r.get("episode")), str(r.get("seed"))), {})) for r in rs]
        pt = [(num(r["test_reward"]), m["tool_only"]) for r, m in keyed if m.get("tool_only") is not None]
        pb = [(num(r["test_reward"]), m["oss120b"]) for r, m in keyed if m.get("oss120b") is not None]
        rows.append({"experiment": exp, "version": ver, "arm": arm, "n": len(rs),
                     "n_tasks": len({task_key(r.get("task")) for r in rs}),
                     "mean": mean([num(r["test_reward"]) for r in rs]),
                     "control_kept": mean([num(r.get("test_control_kept")) for r in rs if num(r.get("test_control_kept")) is not None]),
                     "gpu_hours": mean(cost),
                     "n_pairs_tool": len(pt), "pair_mean": mean([a for a, _ in pt]), "pair_tool_only": mean([b for _, b in pt]),
                     "n_pairs_120b": len(pb), "pair_mean_120b": mean([a for a, _ in pb]), "pair_oss120b": mean([b for _, b in pb]),
                     "last": max(str(r.get("finished_at") or "") for r in rs)[:16].replace("T", " ")})
    return {"n_sessions": len(recs), "rows": rows}


def analysis_files(root):
    """1.0/analysis/*.json written by the analysis notebooks (main 12-01 17:2x: shown on the experiment and figure tabs):
    1_0_BC_tests.json (P1-P3 by criteria.md, column means), 1_0_A3_failures.json (failure categories by editor,
    criteria.md 7), manual_check.json (§4.6 answers read by hand). Reshaped into lists so that no key holds a dot
    (editor names do; the page's number paths are split on dots). A file that is missing or unreadable is left out."""
    a = root / "analysis"
    out = {}
    bt = _no_nan(read_json(a / "1_0_BC_tests.json"))
    if isinstance(bt, dict):
        out["bc_tests"] = {
            "criteria_commit": bt.get("criteria_commit") or "–", "n_sessions": bt.get("n_sessions"),
            "tests": [{"name": k, "verdict": v.get("verdict") or "–", "reason": v.get("reason") or "–"}
                      for k, v in (bt.get("tests") or {}).items() if isinstance(v, dict) and v],
            "means": [{"col": k, "name": ANALYSIS_COLS.get(k, k), "mean": v} for k, v in (bt.get("column_means") or {}).items()]}
    af = _no_nan(read_json(a / "1_0_A3_failures.json"))
    if isinstance(af, dict):
        by = af.get("by_editor") or {}
        cats = sorted({c for d in by.values() if isinstance(d, dict) for c in d if c != "세션"})
        out["failures"] = {"rule": af.get("rule") or "–", "n_sessions": af.get("n_sessions"), "cats": cats,
                           "rows": [{"editor": e, "n": d.get("세션"), "counts": [d.get(c, 0) for c in cats]}
                                    for e, d in by.items() if isinstance(d, dict)]}
    aa = _no_nan(read_json(a / "1_0_A1_A5.json"))           # 17:4x (main): A1 size curve and A5 cost, pooled over tasks
    if isinstance(aa, dict):
        rows = []
        for name, v in (aa.get("columns") or {}).items():
            if not isinstance(v, dict):
                continue
            ci = v.get("ci95") or [None, None]
            rows.append({"name": name, "n_sessions": v.get("n_sessions"), "n_tasks": v.get("n_tasks"),
                         "pooled": v.get("pooled_test_reward"), "lo": ci[0] if len(ci) > 0 else None,
                         "hi": ci[1] if len(ci) > 1 else None, "control_kept": v.get("control_kept_mean"),
                         "total_params": v.get("editor_total_params"), "active_params": v.get("editor_active_params"),
                         "editor_flops": v.get("editor_flops_per_session"), "total_flops": v.get("total_flops_per_session"),
                         "gpu_hours": v.get("gpu_hours_per_session"), "tool": "도구 없음" not in name,
                         "benchmarks": ", ".join(sorted(v.get("per_benchmark") or {})) or "–"})
        out["a1a5"] = {"rule": aa.get("rule") or "–", "rows": rows}
    cv = _no_nan(read_json(a / "1_0_coverage.json"))         # §4.6 result-file check
    if isinstance(cv, dict):
        out["coverage"] = {"queue": cv.get("queue") or "–", "planned": cv.get("planned"), "results_ok": cv.get("results_ok"),
                           "n_duplicates": len(cv.get("duplicates") or {}), "n_not_in_plan": cv.get("n_not_in_plan"),
                           "n_dropped": cv.get("n_dropped")}
    mc = _no_nan(read_json(a / "manual_check.json"))
    if isinstance(mc, dict):
        out["manual"] = {"checked_at": mc.get("checked_at") or "–", "by": mc.get("by") or "–",
                         "sessions": [{"run_id": s.get("run_id") or "–", "n_read": s.get("n_read"), "n_ok": s.get("n_ok"),
                                       "notes": s.get("notes") or "–"} for s in mc.get("sessions") or [] if isinstance(s, dict)]}
    return out


def build(root):
    now = dt.datetime.now(dt.timezone.utc).timestamp()
    repo = root.parent
    ledger = all_ledgers(root)
    sessions, dups, selection, dropped = load_sessions(root)
    core, pairs, tasks = compute_core(sessions)
    running = running_list(root, now) + host_running(root, now, ledger_last(ledger))
    verdicts = read_json(root / "analysis" / "verdicts.json") or {}
    criteria = git_commit_of(repo, "1.0/prereg/criteria.md")

    started = set()
    for r in ledger:
        if r.get("event") == "started" and r.get("smoke") is not True and r.get("status") != "smoke" and exp_key(r.get("experiment")):
            started.add(r["experiment"])
    started |= {"1.0_" + s["exp"] for s in sessions}
    started |= {r["experiment"] for r in running if r["exp"]}
    exps = {}
    for e in sorted(started):
        k = exp_key(e)
        v = verdicts.get(e)
        nrun = sum(1 for r in running if r["experiment"] == e)
        exps[k] = {"id": e, "n_done": sum(1 for s in sessions if s["exp"] == k), "n_running": nrun,
                   "verdict": v if v in VERDICTS and not nrun else "진행 중",
                   "criteria_commit": criteria["commit"] if criteria["clean"] else None}

    hb = root / "ops" / "watch_heartbeat.json"
    hbt = None
    if hb.exists():
        j = read_json(hb) or {}
        try:
            hbt = dt.datetime.fromisoformat(str(j["last_check_at"])).timestamp()
        except Exception:
            hbt = hb.stat().st_mtime
    age = (now - hbt) / 60 if hbt else None
    watch = {"last": kst(hbt).strftime("%H:%M") if hbt else None, "age_min": age,
             "state": "missing" if hbt is None else ("stale" if age > 15 else "ok")}

    cost = cost_from_ledger(ledger)
    runs_tbl = runs_table(root, ledger, {r["run_id"] for r in running})
    try:
        plan = main_plan(root, repo)
    except Exception as e:             # the pair lists or 1_0_A.yaml unreadable: the plan columns show "–"
        print(f"main_plan: {type(e).__name__}: {e}", file=sys.stderr)
        plan = None
    data = {
        "updated": kst(now).strftime("%Y-%m-%d %H:%M") + " KST",
        "built_at_epoch": now,
        "source_mtime_max": source_mtime(root),
        "watch": watch,
        "counts": {"n_experiments": len(exps), "n_running": len(running), "gpu_hours_total": cost["total"]["gpu_hours"],
                   "n_sessions": len(sessions)},
        "running": running,
        "exps": exps,
        "exp_order": sorted(exps),
        "tasks": tasks,
        "core": core,
        "pairs": pairs,
        "core_meta": {"n_tasks": len(tasks),
                      "n_max_editor": max([c[t]["n"] for k, c in core.items() if k in EDITORS.values() for t in c] or [0])},
        "sessions": [{k: v for k, v in s.items() if k != "_raw"} for s in sessions],
        "examples": examples(sessions),
        "cost": cost,
        "pre10": pre10(repo / "archive" / "0.x" / "cost_final.jsonl"),
        "criteria": criteria,
        "integrity": {"duplicate_sessions": dups, "dropped_pairs": [list(k) for k in dropped], "n_dropped_pairs": len(dropped)},
        "selection_sessions": selection,
        "runs": runs_tbl,
        "plan": plan,
        "items": items_list(root, repo, sessions, running, runs_tbl, core, tasks, plan),
        "prep": {"calibration": prep_calibration(root), "toolcall": prep_toolcall(root)},
        "diagnostics": diagnostics(root),
        "prereg": prereg_files(repo),
        "external": external_refs(HERE),
        "analysis": analysis_files(root),
        "bc_config": bc_config(root),
        "v11": v11_summary(root, sessions),
        "situation": None,
    }
    vers = load_versions(root)
    cur = vers[-1]["id"] if vers else "–"
    for r in data["runs"]:
        r["ver"] = version_of(vers, r.get("started"))
    for r in data["running"]:
        r["ver"] = version_of(vers, r.get("started"))
    for x in data["sessions"]:
        x["ver"] = version_of(vers, x.get("started_at"))
    for it in data["items"]:
        if it.get("col"):
            it["n_done_old"] = sum(1 for x in data["sessions"] if x["col"] == it["col"] and x["ver"] != cur)
    for v in vers:
        v["n_runs"] = sum(1 for r in data["runs"] if r["ver"] == v["id"])
        v["n_sessions"] = sum(1 for x in data["sessions"] if x["ver"] == v["id"])
        v.pop("start_epoch", None)
    data["versions"] = vers
    data["current_version"] = cur
    data["situation"] = situation(root, ledger, running, data["runs"], sessions, data["items"], now, plan, selection)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent), help="the 1.0/ folder (default: this repo's)")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    data = build(root)
    out = root / "dashboard" / "data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(out)
    print(f"data.json: {data['counts']['n_sessions']} sessions, {data['counts']['n_experiments']} experiments, "
          f"{data['counts']['n_running']} running, {data['updated']}")


if __name__ == "__main__":
    sys.exit(main())
