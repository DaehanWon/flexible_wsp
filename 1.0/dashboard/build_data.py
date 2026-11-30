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
    t = str(task or "").lower()
    return "json" if "json" in t else (re.sub(r"[^a-z0-9]+", "_", t).strip("_") or "unknown")


def col_key(r):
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


def load_sessions(root):
    """Every non-smoke session with a test reward. Duplicates of one (experiment, column, task, episode, seed)
    keep the earliest start and are listed in integrity (§4.5: never keep the better of two runs)."""
    sessions, dups, seen = [], [], {}
    for p in sorted((root / "runs").glob("*/result.json")):
        r = read_json(p)
        if not isinstance(r, dict) or r.get("status") == "smoke":
            continue
        c, ek = col_key(r), exp_key(r.get("experiment"))
        if c is None or ek is None:
            continue
        cost = r.get("cost") or {}
        ef, tf = num(cost.get("editor_flops")), num(cost.get("target_flops"))
        ge, gt = num(cost.get("gpu_hours_editor")), num(cost.get("gpu_hours_target"))
        s = {
            "run_id": r.get("run_id") or p.parent.name, "exp": ek, "col": c, "task": task_key(r.get("task")),
            "episode": r.get("episode"), "seed": r.get("seed"),
            "test_reward": num(r.get("test_reward")), "test_target_success": num(r.get("test_target_success")),
            "test_control_kept": num(r.get("test_control_kept")),
            "editor_total_params": num(r.get("editor_total_params")),
            "editor_active_params": num(r.get("editor_active_params")),
            "editor_flops": ef, "total_flops": (ef or 0) + (tf or 0) if (ef is not None or tf is not None) else None,
            "gpu_hours": (ge or 0) + (gt or 0) if (ge is not None or gt is not None) else None,
            "wall_clock_s": num(cost.get("wall_clock_s")), "status": r.get("status"),
            "started_at": r.get("started_at"), "finished_at": r.get("finished_at"), "_raw": r,
        }
        if s["test_reward"] is None:
            continue
        key = (ek, c, s["task"], str(s["episode"]), str(s["seed"]))
        if key in seen:
            dups.append(s["run_id"])
            if str(s["started_at"]) >= str(seen[key]["started_at"]):
                continue
            sessions.remove(seen[key])
        seen[key] = s
        sessions.append(s)
    return sessions, dups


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


def cost_from_ledger(ledger):
    fin = [r for r in ledger if r.get("event") == "finished"]
    started = {r.get("run_id") for r in ledger if r.get("event") == "started"}
    unfinished = sorted(x for x in started - {r.get("run_id") for r in fin} if x)
    groups, total, idle = {}, 0.0, 0.0
    for r in fin:
        if r.get("kind") == "server":
            h = num(r.get("gpu_hours_idle")) or 0.0
            idle += h
            total += h
            continue
        h = row_hours(r)
        total += h or 0.0
        var = r.get("variant") or r.get("arm")
        key = (str(r.get("experiment") or "–"), str(var or "–"), str(r.get("gpu_type") or "–"))
        g = groups.setdefault(key, {"experiment": key[0], "variant": key[1], "gpu_type": key[2], "gpu_hours": 0.0,
                                     "target_tokens": 0, "editor_tokens": 0, "editor_flops": 0.0, "wall_clock_s": 0.0,
                                     "n_ok": 0, "n_failed": 0, "n_killed": 0, "n_smoke": 0})
        g["gpu_hours"] += h or 0.0
        g["target_tokens"] += int((num(r.get("target_tokens_in")) or 0) + (num(r.get("target_tokens_out")) or 0))
        g["editor_tokens"] += int((num(r.get("editor_tokens_in")) or 0) + (num(r.get("editor_tokens_out")) or 0))
        g["editor_flops"] += num(r.get("editor_flops")) or 0.0
        g["wall_clock_s"] += num(r.get("wall_clock_s")) or 0.0
        st = "smoke" if r.get("smoke") is True else r.get("status")
        g[{"ok": "n_ok", "killed": "n_killed", "smoke": "n_smoke"}.get(st, "n_failed")] += 1
    rows = sorted(groups.values(), key=lambda g: (g["experiment"], g["variant"], g["gpu_type"]))
    tot = {"gpu_hours": total, "server_idle_gpu_hours": idle,
           "target_tokens": sum(g["target_tokens"] for g in rows), "editor_tokens": sum(g["editor_tokens"] for g in rows),
           "editor_flops": sum(g["editor_flops"] for g in rows), "wall_clock_s": sum(g["wall_clock_s"] for g in rows),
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


def source_mtime(root):
    ps = list((root / "runs").glob("*/result.json")) + list((root / "runs").glob("*/status.json")) + [root / "cost" / "ledger.jsonl"]
    ms = [p.stat().st_mtime for p in ps if p.exists()]
    return max(ms) if ms else None


def running_list(root, now):
    out = []
    for rid in live_locks(root, now):
        d = root / "runs" / rid
        st = read_json(d / "status.json") or {}
        mf = read_json(d / "manifest.json") or {}
        exp = st.get("experiment") or mf.get("experiment")
        k = st.get("k", st.get("session_k"))
        n = st.get("n", st.get("session_n"))
        if (k is None or n is None) and isinstance(st.get("progress"), str) and "/" in st["progress"]:
            a, b = st["progress"].split("/", 1)
            k, n = (int(a) if a.strip().isdigit() else None), (int(b) if b.strip().isdigit() else None)
        out.append({"run_id": rid, "experiment": exp, "exp": exp_key(exp), "k": num(k), "n": num(n),
                    "started": iso_to_kst_str(st.get("started_at") or mf.get("started_at"))})
    return out


def build(root):
    now = dt.datetime.now(dt.timezone.utc).timestamp()
    repo = root.parent
    ledger = read_jsonl(root / "cost" / "ledger.jsonl")
    sessions, dups = load_sessions(root)
    core, pairs, tasks = compute_core(sessions)
    running = running_list(root, now)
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
        "integrity": {"duplicate_sessions": dups},
    }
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
