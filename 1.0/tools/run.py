#!/usr/bin/env python3
"""Flexible_WSP 1.0 run wrapper: the only way to start a run (directive v2 §3.2, §4.1, §4.2, §4.5).

Runs on cs103 inside /data/daehan/Flexible_WSP (no git there). Start runs from the Mac with
`scripts/cs103.sh launch10 <args>`: it checks for uncommitted code, pushes 1.0/tools, 1.0/configs, 1.0/prereg,
and calls this file on the server with --git-commit and --expect-code-hash.

What one run gets, in 1.0/runs/<run_id>/:
  manifest.json   run_id, experiment, arm, editor, task, episode, seed, config hash, git commit, start time, command
  config.yaml     copy of --config (or the CLI fields when there is no config file)
  log.txt         the job's stdout and stderr (appended across attempts), plus [run.py] lines
  status.json     heartbeat every 60 s: state, stage, progress k/N, last progress time, last tool call time,
                  token totals, error count, PIDs, GPU utilisation (sampled every 30 s)
  .lock           PID of this wrapper while it runs; a second start with the same run_id is refused,
                  a lock whose PID is dead is cleared
  progress.json   written by the job (path in $RUN_PROGRESS), merged into status.json; see JOB CONTRACT
and two lines in 1.0/cost/ledger.jsonl per attempt (`started`, `finished`), appended under fcntl.flock.

JOB CONTRACT (for job scripts under 1.0/tools/):
  argv: <script> --run-dir <dir> --config <dir>/config.yaml [--smoke] [--resume] [extra args after --]
  env:  RUN_ID, RUN_DIR, RUN_PROGRESS, RUN_SMOKE (0/1), RUN_RESUME (0/1); CUDA_VISIBLE_DEVICES = the declared GPUs
  The job writes RUN_PROGRESS atomically (write tmp, os.replace) whenever it makes progress, with any of:
    stage, k, n, last_progress_at (ISO time: last token made by editor or target), last_tool_call_at, errors,
    target_tokens_in, target_tokens_out, editor_tokens_in, editor_tokens_out, api_usd,
    gpu_hours_editor, gpu_hours_target, max_memory_allocated_gib (torch.cuda.max_memory_allocated, in-process)
  A job that never writes last_progress_at counts as stalled 15 min after the attempt started (watch.py).
  The job writes transcript.jsonl and result.json (directive §12) itself.

Usage:
  run.py --run-id ID --job noop|1.0/tools/<script>.py [--config F] [--experiment E --arm A --editor M --task T
         --episode N --seed S --kind session|server|sweep|check] [--gpus UUID,UUID|none]
         [--smoke] [--dry-run] [--noop-seconds N] [-- extra job args]
  run.py --resume --run-id ID          continue a run in its folder (skipped when result.json exists)
  run.py --code-hash                   print the hash of 1.0/tools, 1.0/configs, 1.0/prereg as present here
  run.py --alive                       JSON: every lock and whether its PID is alive
  run.py --reap                        write `crashed` finished lines for open attempts whose wrapper is gone
  run.py --close ID --status killed|crashed [--reason R]   close one run's open attempt (process must be gone)
"""
import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "1.0"
RUNS = V / "runs"
LEDGER = V / "cost" / "ledger.jsonl"
MODEL_PARAMS = V / "ops" / "model_params.json"
CODE_DIRS = ("1.0/tools", "1.0/configs", "1.0/prereg")
SKIP_NAMES = {"__pycache__", ".DS_Store"}
KST = dt.timezone(dt.timedelta(hours=9))
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
SAMPLE_S = 30
STATUS_S = 60
COST_FIELDS = ("gpu_type", "gpu_hours", "gpu_hours_editor", "gpu_hours_target", "gpu_util_mean",
               "target_tokens_in", "target_tokens_out", "editor_tokens_in", "editor_tokens_out",
               "editor_total_params", "editor_active_params", "target_params", "editor_flops", "target_flops",
               "wall_clock_s", "api_usd", "status")
JOB_FIELDS = ("stage", "k", "n", "last_progress_at", "last_tool_call_at", "errors", "target_tokens_in",
              "target_tokens_out", "editor_tokens_in", "editor_tokens_out", "api_usd", "gpu_hours_editor",
              "gpu_hours_target", "max_memory_allocated_gib", "memory_reserved_gib_now")   # the last: what the job holds
ID_FIELDS = ("experiment", "arm", "editor", "target", "task", "episode", "seed", "kind")


def now_kst():
    return dt.datetime.now(KST).isoformat(timespec="seconds")


def parse_time(s):
    if not s:
        return None
    try:
        t = dt.datetime.fromisoformat(str(s))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def write_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_hash():
    """sha256 over (path, file sha256) of everything under 1.0/tools, 1.0/configs, 1.0/prereg (no caches)."""
    h = hashlib.sha256()
    for d in CODE_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_dir() or any(part in SKIP_NAMES for part in rel.parts) or p.suffix == ".pyc":
                continue
            h.update(f"{rel.as_posix()}\0{sha256_file(p)}\n".encode())
    return h.hexdigest()


def log(msg, run_dir=None):
    line = f"[run.py {now_kst()}] {msg}"
    print(line, flush=True)
    if run_dir is not None:
        with open(run_dir / "log.txt", "a") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------- ledger (append only, under flock)

@contextlib.contextmanager
def ledger_locked():
    """Exclusive flock on the ledger. Also the mutex for .lock files, so reaping and starting never race."""
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield f
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def ledger_lines(f):
    f.seek(0)
    out = []
    for ln in f.read().splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def ledger_append(f, rec):
    f.seek(0, os.SEEK_END)
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


def open_attempts(lines):
    """{run_id: started line} for attempts that have a `started` line and no `finished` line."""
    opened = {}
    for r in lines:
        key = (r.get("run_id"), r.get("attempt"))
        if r.get("event") == "started":
            opened[key] = r
        elif r.get("event") == "finished":
            opened.pop(key, None)
    return {k[0]: v for k, v in opened.items()}


# ---------------------------------------------------------------- locks and processes

def pid_alive(pid, needle="run.py"):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    cmd = Path(f"/proc/{pid}/cmdline")
    if cmd.exists():                       # guard against PID reuse: the PID must still be our wrapper
        try:
            return needle in cmd.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            return False
    return True


def read_lock(run_dir):
    try:
        return int((run_dir / ".lock").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def take_lock(run_dir):
    """Called under ledger_locked(). Refuses a live duplicate; clears a lock whose PID is dead."""
    lock = run_dir / ".lock"
    if lock.exists():
        pid = read_lock(run_dir)
        if pid and pid_alive(pid):
            sys.exit(f"refused: run {run_dir.name} is already running (pid {pid})")
        lock.unlink()
        log(f"cleared stale lock (pid {pid} is dead)", run_dir)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    os.write(fd, f"{os.getpid()}\n".encode())
    os.close(fd)


# ---------------------------------------------------------------- GPU sampling (by UUID only)

def gpu_query(gpus):
    """[(name, util%)] for the declared GPUs, or [] when the query fails."""
    if not gpus:
        return []
    try:
        out = subprocess.run(["nvidia-smi", f"--id={','.join(gpus)}", "--query-gpu=name,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for ln in out.strip().splitlines():
        parts = [x.strip() for x in ln.rsplit(",", 1)]
        if len(parts) == 2:
            try:
                rows.append((parts[0], float(parts[1])))
            except ValueError:
                pass
    return rows


# ---------------------------------------------------------------- cost fields

def model_params():
    """1.0/ops/model_params.json (coordinator's file): {name: {total_params, active_params, ...} | int}."""
    return read_json(MODEL_PARAMS, {}) or {}


def param_counts(name, table):
    v = table.get(name) if name else None
    if isinstance(v, (int, float)):
        return int(v), int(v)
    if isinstance(v, dict):
        total = next((v[k] for k in ("lm_params", "total_params", "total", "params") if v.get(k)), None)
        active = next((v[k] for k in ("active_params", "active") if v.get(k)), total)
        return total, active
    return None, None


def cost_record(meta, started_at, finished_at, n_gpus, gpu_type, util_mean, job, status):
    rec = {k: None for k in COST_FIELDS}
    table = model_params()
    e_total, e_active = param_counts(meta.get("editor"), table)
    t_total, _ = param_counts(meta.get("target"), table)
    rec.update(gpu_type=gpu_type, editor_total_params=e_total, editor_active_params=e_active, target_params=t_total,
               status=status)
    for k in ("target_tokens_in", "target_tokens_out", "editor_tokens_in", "editor_tokens_out", "api_usd",
              "gpu_hours_editor", "gpu_hours_target"):
        rec[k] = job.get(k)
    if finished_at is not None:
        t0, t1 = parse_time(started_at), parse_time(finished_at)
        wall = max(0.0, (t1 - t0).total_seconds()) if t0 and t1 else None
        rec["wall_clock_s"] = wall
        rec["gpu_hours"] = None if wall is None else round(wall / 3600 * n_gpus, 6)
        rec["gpu_util_mean"] = util_mean
        ein, eout = job.get("editor_tokens_in"), job.get("editor_tokens_out")
        if e_active and ein is not None and eout is not None:
            rec["editor_flops"] = 2 * e_active * (ein + eout)
        tin, tout = job.get("target_tokens_in"), job.get("target_tokens_out")
        if t_total and tin is not None and tout is not None:
            rec["target_flops"] = 2 * t_total * (tin + tout)
    return rec


def ledger_line(event, man, attempt, status, started_at, finished_at, st, job, extra=None):
    rec = {"event": event, "run_id": man["run_id"], "attempt": attempt}
    rec.update({k: man.get(k) for k in ID_FIELDS})
    rec.update(smoke=man.get("smoke"), job=man.get("job"), host=man.get("host"), gpus=man.get("gpus"),
               n_gpus=len(man.get("gpus") or []), started_at=started_at, finished_at=finished_at,
               git_commit=man.get("git_commit"), config_hash=man.get("config_hash"), code_hash=man.get("code_hash"))
    rec.update(cost_record(man, started_at, finished_at, len(man.get("gpus") or []), st.get("gpu_type"),
                           st.get("gpu_util_mean"), job, status))
    rec["max_memory_allocated_gib"] = job.get("max_memory_allocated_gib")
    rec.update(extra or {})
    return rec


# ---------------------------------------------------------------- closing attempts whose wrapper is gone

def close_open(run_id, status, reason, f):
    """Called under ledger_locked(). Returns a short dict describing what was done."""
    run_dir = RUNS / run_id
    op = open_attempts(ledger_lines(f)).get(run_id)
    pid = read_lock(run_dir)
    if pid and pid_alive(pid):
        return {"run_id": run_id, "action": "none", "why": f"wrapper pid {pid} alive"}
    st = read_json(run_dir / "status.json", {}) or {}
    killed_job = None
    jp = st.get("job_pid")
    if jp and st.get("job_argv") and Path(f"/proc/{jp}/cmdline").exists():
        try:
            argv = Path(f"/proc/{jp}/cmdline").read_bytes().split(b"\0")[:-1]
            if [a.decode(errors="replace") for a in argv] == st["job_argv"]:
                os.kill(jp, signal.SIGTERM)          # orphaned job of ours, identified by its exact argv
                killed_job = jp
        except (OSError, ValueError):
            pass
    if pid:
        (run_dir / ".lock").unlink(missing_ok=True)
    if op is None:
        return {"run_id": run_id, "action": "lock_cleared" if pid else "none", "why": "no open attempt"}
    man = read_json(run_dir / "manifest.json", {}) or {"run_id": run_id}
    man.setdefault("run_id", run_id)
    end = st.get("updated_at") or op.get("started_at")          # last heartbeat = end time (§3.2)
    job = {k: st.get(k) for k in JOB_FIELDS}
    ledger_append(f, ledger_line("finished", man, op.get("attempt"), status, op.get("started_at"), end, st, job,
                                 {"exit_code": None, "reason": reason, "closed_by": "run.py --reap/--close",
                                  "closed_at": now_kst()}))
    if st:
        st.update(state=status, finished_at=end, closed_by="reap", reason=reason)
        write_json(run_dir / "status.json", st)
    return {"run_id": run_id, "action": f"finished:{status}", "end": end, "orphan_job_terminated": killed_job}


def cmd_reap():
    done = []
    with ledger_locked() as f:
        ids = set(open_attempts(ledger_lines(f)))
        ids |= {p.parent.name for p in RUNS.glob("*/.lock")}
        for rid in sorted(ids):
            r = close_open(rid, "crashed", "wrapper process gone without a finished line", f)
            if r["action"] != "none":
                done.append(r)
    print(json.dumps({"checked_at": now_kst(), "closed": done}, ensure_ascii=False))


def cmd_close(run_id, status, reason):
    with ledger_locked() as f:
        r = close_open(run_id, status, reason, f)
    print(json.dumps(r, ensure_ascii=False))


def cmd_alive():
    out = {}
    for lock in sorted(RUNS.glob("*/.lock")):
        pid = read_lock(lock.parent)
        out[lock.parent.name] = {"pid": pid, "alive": bool(pid and pid_alive(pid))}
    print(json.dumps({"checked_at": now_kst(), "host": socket.gethostname(), "locks": out}, ensure_ascii=False))


# ---------------------------------------------------------------- noop job (built in, for testing)

def noop_child(run_dir, seconds, smoke):
    prog = Path(os.environ.get("RUN_PROGRESS", run_dir / "progress.json"))
    n = 2 if smoke else max(1, int(seconds // 5))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    print(f"noop: {n} steps of 5 s", flush=True)
    for k in range(1, n + 1):
        time.sleep(5)
        write_json(prog, {"stage": "noop", "k": k, "n": n, "last_progress_at": now_kst(), "errors": 0,
                          "target_tokens_in": 0, "target_tokens_out": 0, "editor_tokens_in": 0,
                          "editor_tokens_out": 0, "api_usd": 0})
        print(f"noop step {k}/{n}", flush=True)
    print("noop done", flush=True)


# ---------------------------------------------------------------- start / resume

def git_state(args):
    """(commit, dirty). On the server the launcher supplies them; where git exists we check ourselves."""
    if args.git_commit:
        return args.git_commit, bool(args.git_dirty)
    if (ROOT / ".git").exists():
        dirty = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", *CODE_DIRS]).returncode != 0
        dirty |= bool(subprocess.run(["git", "-C", str(ROOT), "ls-files", "--others", "--exclude-standard", "--",
                                      *CODE_DIRS], capture_output=True, text=True).stdout.strip())
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
        return head or None, dirty
    return None, None


def job_argv(man, run_dir):
    if man["job"] == "noop":
        argv = [sys.executable, str(Path(__file__).resolve()), "--_noop-child", "--run-dir", str(run_dir),
                "--noop-seconds", str(man.get("noop_seconds") or 60)]
        return argv + (["--smoke"] if man.get("smoke") else [])
    argv = [sys.executable, str(ROOT / man["job"]), "--run-dir", str(run_dir), "--config", str(run_dir / "config.yaml")]
    return argv + (["--smoke"] if man.get("smoke") else [])


def prepare(args):
    """Validate and build (run_dir, manifest, config_bytes) without writing anything."""
    rid = args.run_id
    if not rid or not RUN_ID_RE.match(rid):
        sys.exit(f"refused: bad --run-id {rid!r}")
    run_dir = RUNS / rid
    chash = code_hash()
    if args.resume:
        man = read_json(run_dir / "manifest.json")
        if not man:
            sys.exit(f"refused: --resume but {run_dir}/manifest.json is missing")
        if man.get("code_hash") != chash:
            sys.exit(f"refused: code changed since this run started (manifest code_hash {man.get('code_hash')}, "
                     f"now {chash}); resume only with the same code")
        return run_dir, man, None
    if (run_dir / "manifest.json").exists():
        sys.exit(f"refused: {run_dir} already has a manifest; use --resume or a new --run-id")
    commit, dirty = git_state(args)
    if not args.dry_run:
        if commit is None:
            sys.exit("refused: no git commit known (start through scripts/cs103.sh launch10)")
        if dirty:
            sys.exit("refused: uncommitted changes in 1.0/tools, 1.0/configs or 1.0/prereg (directive §4.1)")
        if args.expect_code_hash and args.expect_code_hash != chash:
            sys.exit(f"refused: server code hash {chash} differs from the launcher's {args.expect_code_hash}")
    if args.job != "noop":
        jp = (ROOT / args.job).resolve()
        if not jp.is_file() or (ROOT / "1.0" / "tools").resolve() not in jp.parents:
            sys.exit(f"refused: --job must be a script under 1.0/tools (got {args.job})")
    cfg = {}
    cfg_bytes = b""
    if args.config:
        cp = ROOT / args.config
        if not cp.is_file():
            sys.exit(f"refused: config {args.config} not found")
        cfg_bytes = cp.read_bytes()
        import yaml
        cfg = yaml.safe_load(cfg_bytes) or {}
    meta = {k: cfg.get(k) for k in ID_FIELDS}
    for k in ID_FIELDS:
        v = getattr(args, k)
        if v is not None:
            meta[k] = v
    meta["kind"] = meta.get("kind") or "session"
    if not args.config:
        import yaml
        cfg_bytes = yaml.safe_dump({**meta, "job": args.job, "job_args": args.job_args}, allow_unicode=True,
                                   sort_keys=False).encode()
    gpus_s = args.gpus if args.gpus is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpus = [] if gpus_s in ("", "none") else [g.strip() for g in gpus_s.split(",") if g.strip()]
    man = {"run_id": rid, **meta, "job": args.job, "job_args": args.job_args, "smoke": bool(args.smoke),
           "noop_seconds": args.noop_seconds if args.job == "noop" else None,
           "config_source": args.config, "config_hash": hashlib.sha256(cfg_bytes).hexdigest(),
           "git_commit": commit, "git_dirty": dirty, "code_hash": chash, "host": socket.gethostname(),
           "gpus": gpus, "started_at": None, "command": None, "attempts": []}
    return run_dir, man, cfg_bytes


def start(args):
    run_dir, man, cfg_bytes = prepare(args)
    if args.resume and (run_dir / "result.json").exists():
        print(f"skip: {run_dir}/result.json exists (directive §4.5: a finished session is not run again)")
        return 0
    argv = job_argv(man, run_dir) + (["--resume"] if args.resume and man["job"] != "noop" else []) \
        + list(man.get("job_args") or [])
    if args.dry_run:
        pid = read_lock(run_dir)
        print(json.dumps({"dry_run": True, "run_dir": str(run_dir), "resume": bool(args.resume),
                          "lock": {"pid": pid, "alive": bool(pid and pid_alive(pid))},
                          "would_refuse_duplicate": bool(pid and pid_alive(pid)),
                          "job_argv": argv, "manifest": man, "ledger": str(LEDGER)}, ensure_ascii=False, indent=1))
        return 0

    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    stop = {"sig": None}

    def on_term(signum, _frame):
        stop["sig"] = signal.Signals(signum).name
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    run_dir.mkdir(parents=True, exist_ok=True)
    gpus = man["gpus"]
    names = [n for n, _ in gpu_query(gpus)]
    gpu_type = ", ".join(sorted(set(names))) or None
    command = " ".join(shlex.quote(a) for a in sys.argv)
    with ledger_locked() as f:
        take_lock(run_dir)
        attempt = 1 + sum(1 for r in ledger_lines(f) if r.get("run_id") == man["run_id"] and r.get("event") == "started")
        started_at = now_kst()
        if not args.resume:
            (run_dir / "config.yaml").write_bytes(cfg_bytes)
            man["started_at"] = started_at
            man["command"] = command
        man["attempts"].append({"attempt": attempt, "started_at": started_at, "pid": os.getpid(),
                                "command": command, "git_commit_at_launch": args.git_commit})
        write_json(run_dir / "manifest.json", man)
        st = {"run_id": man["run_id"], "attempt": attempt, "state": "running", "smoke": man["smoke"],
              "started_at": started_at, "updated_at": started_at, "last_progress_at": started_at,
              "last_tool_call_at": None, "stage": "starting", "k": None, "n": None, "errors": 0,
              "pid": os.getpid(), "job_pid": None, "job_argv": argv, "host": man["host"], "gpus": gpus,
              "gpu_type": gpu_type, "gpu_util_mean": None, "gpu_util_last": None, "gpu_util_samples": 0}
        write_json(run_dir / "status.json", st)
        ledger_append(f, ledger_line("started", man, attempt, "running", started_at, None, st, {},
                                     {"resume": bool(args.resume), "pid": os.getpid()}))
    log(f"attempt {attempt} started: {' '.join(shlex.quote(a) for a in argv)}", run_dir)

    prog = run_dir / "progress.json"
    if prog.exists():
        prog.rename(run_dir / f"progress.attempt{attempt - 1}.json")
    env = dict(os.environ, RUN_ID=man["run_id"], RUN_DIR=str(run_dir), RUN_PROGRESS=str(prog),
               RUN_SMOKE="1" if man["smoke"] else "0", RUN_RESUME="1" if args.resume else "0",
               CUDA_VISIBLE_DEVICES=",".join(gpus), PYTHONUNBUFFERED="1")
    utils = []
    job = {}
    exit_code = None
    wrapper_error = None

    def heartbeat():
        p = read_json(prog, {}) or {}
        job.update({k: p[k] for k in JOB_FIELDS if k in p})
        st.update(job)
        lp = parse_time(job.get("last_progress_at"))
        st["last_progress_at"] = max(lp, parse_time(started_at)).isoformat(timespec="seconds") if lp else started_at
        st["updated_at"] = now_kst()
        write_json(run_dir / "status.json", st)

    try:
        with open(run_dir / "log.txt", "ab") as lf:
            child = subprocess.Popen(argv, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=lf,
                                     stderr=subprocess.STDOUT)
        st["job_pid"] = child.pid
        t0 = time.time()
        next_sample, next_status = t0 + SAMPLE_S, t0 + STATUS_S
        heartbeat()
        while True:
            exit_code = child.poll()
            if exit_code is not None:
                break
            if stop["sig"]:
                log(f"{stop['sig']} received: stopping job pid {child.pid}", run_dir)
                child.terminate()
                try:
                    exit_code = child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    exit_code = child.wait()
                break
            now = time.time()
            if now >= next_sample:
                rows = gpu_query(gpus)
                if rows:
                    u = sum(x for _, x in rows) / len(rows)
                    utils.append(u)
                    st.update(gpu_util_last=u, gpu_util_mean=round(sum(utils) / len(utils), 2),
                              gpu_util_samples=len(utils))
                next_sample += SAMPLE_S
            if now >= next_status:
                heartbeat()
                next_status += STATUS_S
            time.sleep(1)
    except Exception as e:                       # the wrapper itself failed: still close the attempt
        log(f"wrapper error: {e!r}", run_dir)
        wrapper_error = repr(e)
        if "child" in locals() and child.poll() is None:
            child.kill()
            exit_code = child.wait()
    heartbeat()
    if stop["sig"]:
        status, reason = "killed", stop["sig"]
    elif wrapper_error:
        status, reason = "failed", f"wrapper error: {wrapper_error}"
    elif exit_code == 0:
        status, reason = ("smoke" if man["smoke"] else "ok"), None
    else:
        status, reason = "failed", f"exit code {exit_code}"
    finished_at = now_kst()
    st.update(state=status, finished_at=finished_at, exit_code=exit_code, reason=reason, updated_at=finished_at)
    write_json(run_dir / "status.json", st)
    with ledger_locked() as f:
        ledger_append(f, ledger_line("finished", man, attempt, status, started_at, finished_at, st, job,
                                     {"exit_code": exit_code, "reason": reason,
                                      "gpu_util_samples": len(utils)}))
        (run_dir / ".lock").unlink(missing_ok=True)
    log(f"attempt {attempt} finished: status={status} exit={exit_code}", run_dir)
    return 0 if status in ("ok", "smoke") else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id")
    ap.add_argument("--job", default=None, help="noop, or a script path under 1.0/tools (repo-relative)")
    ap.add_argument("--config", help="repo-relative YAML; top-level keys experiment/arm/editor/... fill the manifest")
    for k in ID_FIELDS:
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--gpus", default=None, help="comma-separated GPU UUIDs, or none (default: CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--noop-seconds", type=float, default=60)
    ap.add_argument("--git-commit", help="set by the launcher (the server has no git)")
    ap.add_argument("--git-dirty", action="store_true", help="set by the launcher when the tree was dirty")
    ap.add_argument("--expect-code-hash", help="set by the launcher: hash of the code it pushed")
    ap.add_argument("--code-hash", action="store_true")
    ap.add_argument("--alive", action="store_true")
    ap.add_argument("--reap", action="store_true")
    ap.add_argument("--close", metavar="RUN_ID")
    ap.add_argument("--status", choices=("killed", "crashed"), default="crashed")
    ap.add_argument("--reason", default=None)
    ap.add_argument("--run-dir", help=argparse.SUPPRESS)
    ap.add_argument("--_noop-child", dest="noop_child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("job_args", nargs="*", help="extra arguments for the job (after --)")
    args = ap.parse_args()
    if args.noop_child:
        noop_child(Path(args.run_dir), args.noop_seconds, args.smoke)
        return 0
    if args.code_hash:
        print(code_hash())
        return 0
    if args.alive:
        cmd_alive()
        return 0
    if args.reap:
        cmd_reap()
        return 0
    if args.close:
        if not RUN_ID_RE.match(args.close):
            sys.exit("bad run id")
        cmd_close(args.close, args.status, args.reason or "closed by watch.py")
        return 0
    if not args.resume and not args.job:
        ap.error("--job is required (noop or a script under 1.0/tools)")
    return start(args)


if __name__ == "__main__":
    sys.exit(main())
