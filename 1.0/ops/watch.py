#!/usr/bin/env python3
"""Flexible_WSP 1.0 watch daemon (directive v2 §4.5, §3.2, §5.1). Runs on the Mac, always on.

Start (once; the outer loop restarts it if it dies):
  nohup 1.0/ops/watch_loop.sh > /dev/null 2>&1 &
One cycle only (testing):
  python3 1.0/ops/watch.py --once

Every 5 minutes, by itself:
  1. pull the small files from cs103 (`scripts/cs103.sh pull10`: status/result/manifest.json, .lock, ledger.jsonl,
     and 1.0/runs/_alive.json = which locks have a live wrapper PID).
  2. stalls: a live run whose status.json last_progress_at is more than 15 min old is stalled. Save the last 200
     log lines to 1.0/ops/stalls/<run_id>-<KST time>.txt, end it with `scripts/cs103.sh stop <run_id>`, close its
     attempt as killed, and resume it once with run.py --resume. A run that stalls a second time (a second file
     in stalls/) is not resumed; its attempt stays `killed` in the ledger.
  3. crashed: `run.py --reap` on the server writes `status=crashed` finished lines for attempts whose wrapper
     is gone without a finished line (end time = last heartbeat), and clears their dead locks.
  4. dashboard (with 1.0/dashboard/.venv/bin/python when it exists): 1.0/dashboard/build_data.py -> render.py -> check_dashboard.py -> publish (publish.py or
     publish.sh in 1.0/dashboard) -> copy out/index.html to last_good.html. A missing step is skipped with a
     logged warning. Three failures in a row append one line to 1.0/ops/alerts.txt.
  5. heartbeat: 1.0/ops/watch_heartbeat.json.
Log: 1.0/ops/watch.log.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "1.0"
OPS = V / "ops"
RUNS = V / "runs"
DASH = V / "dashboard"
CS103 = str(ROOT / "scripts" / "cs103.sh")
STALLS = OPS / "stalls"
ALERTS = OPS / "alerts.txt"
HEARTBEAT = OPS / "watch_heartbeat.json"
LOGF = OPS / "watch.log"
KST = dt.timezone(dt.timedelta(hours=9))
CYCLE_S = 180   # theo, 2026-12-01 04:0x: every 3 minutes (the directive said 5)
STALL_S = 15 * 60
ALERT_AFTER = 3
PY_REMOTE = ".venv/bin/python 1.0/tools/run.py"


def now():
    return dt.datetime.now(KST)


def log(msg):
    line = f"[watch {now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(LOGF, "a") as f:
        f.write(line + "\n")


def alert(msg):
    with open(ALERTS, "a") as f:
        f.write(f"{now().strftime('%Y-%m-%d %H:%M')} KST {msg}\n")
    log(f"ALERT: {msg}")


def sh(args, timeout=300, env=None):
    """Run a command; returns (rc, stdout+stderr). Never raises."""
    try:
        p = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, **(env or {})))
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout} s"
    except OSError as e:
        return 127, repr(e)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def parse_time(s):
    try:
        t = dt.datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def last_json(text):
    for ln in reversed(text.strip().splitlines()):
        try:
            return json.loads(ln)
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------- 1. pull

def pull():
    rc, out = sh([CS103, "pull10"], timeout=300)
    if rc != 0:
        log(f"pull failed rc={rc}: {out.strip()[-500:]}")
    return rc == 0


def copy_ledger(cmd, dest):
    """copy a host's append-only ledger (cat over ssh) to 1.0/cost/hosts/; never shrink the copy, keep only JSON lines"""
    rc, txt = sh(cmd, timeout=120)
    if rc != 0:
        return
    rows = []
    for line in txt.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            json.loads(line)
        except ValueError:
            continue
        rows.append(line)
    old = [l for l in (dest.read_text().splitlines() if dest.exists() else []) if l.strip()]
    if not rows or len(rows) < len(old):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text("\n".join(rows) + "\n")
    os.replace(tmp, dest)


def hosts():
    """penguin and MLML bengio for the dashboard's situation panel (theo 12-01: every machine we use must be visible).
    Read-only status commands; MLML via `mstatus`, which never touches the Slurm queue. Writes 1.0/runs/_hosts.json."""
    out = {"checked_at": now().isoformat(timespec="seconds")}
    rc, txt = sh([str(ROOT / "scripts" / "penguin.sh"), "status"], timeout=90)
    pg = {"ok": rc == 0, "mem_total_gib": None, "mem_used_gib": None, "temp_c": None, "jobs": []}
    sec = None
    for line in txt.splitlines():
        if line.startswith("#"):
            sec = line[1:].strip()
            continue
        if sec == "mem" and len(line.split()) == 2:
            try:
                pg["mem_total_gib"], pg["mem_used_gib"] = (int(x) for x in line.split())
            except ValueError:
                pass
        elif sec == "temp" and line.strip():
            try:
                pg["temp_c"] = int(float(line.strip()))
            except ValueError:
                pass
        elif sec == "jobs" and "\t" in line:
            f = line.split("\t")
            if len(f) >= 2 and f[1] == "alive":
                pg["jobs"].append({"name": f[0], "last": (f[3] if len(f) > 3 else "")[:120]})
    out["penguin"] = pg
    # 1.0 runs on bengio: run.py's status.json with state running, updated within 15 min (login node, no Slurm query)
    cmd = ('for f in 1.0/runs/*/status.json; do [ -f "$f" ] || continue; grep -q \'"state": "running"\' "$f" || continue; '
           'echo "RUN $(basename $(dirname $f)) $(( $(date +%s) - $(stat -c %Y $f) ))"; done')
    rc, txt = sh([str(ROOT / "scripts" / "mlml.sh"), "bengio", "run", cmd], timeout=120)
    bg = {"ok": rc == 0, "jobs": []}
    for line in txt.splitlines():
        f = line.split()
        if len(f) == 3 and f[0] == "RUN" and f[2].isdigit() and int(f[2]) <= 900:
            bg["jobs"].append({"name": f[1], "age_s": int(f[2])})
    out["bengio"] = bg
    # GPU-hours spent on GB10 and MLML are in those hosts' ledgers only (§3): copy them for the dashboard's cost
    for cmd, name in (([str(ROOT / "scripts" / "penguin.sh"), "run", "cat 1.0/cost/ledger.jsonl"], "gb10"),
                      ([str(ROOT / "scripts" / "mlml.sh"), "bengio", "run", "cat 1.0/cost/ledger.jsonl"], "mlml_bengio")):
        try:
            copy_ledger(cmd, V / "cost" / "hosts" / f"{name}.jsonl")
        except Exception as e:                       # a failed copy keeps the last good copy
            log(f"ledger copy {name} failed: {e!r}")
    try:
        host_diagnostics()
    except Exception as e:                           # a failed fetch keeps the last good copies
        log(f"host diagnostics fetch failed: {e!r}")
    try:
        host_sessions()
    except Exception as e:                           # a failed fetch keeps the last good copies
        log(f"host sessions fetch failed: {e!r}")
    tmp = RUNS / "_hosts.json.tmp"
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, RUNS / "_hosts.json")
    return out


RUNS_HOSTS = V / "runs_hosts"
DIAG_FILES = ("diag_opt_adapters.json", "diag_opt.json", "progress.json", "status.json", "selection_summary.json")
# 12-01 16:2x: progress/status (done / total for the status panel) and selection_summary (the task filter) of every
# 1.0_A run on GB10 and MLML, not only the diagnostics
SAFE = __import__("re").compile(r"^[A-Za-z0-9_.-]+$")


HOST_SESSION_FILES = ("manifest.json", "result.json")       # result.json last: a folder with it is complete


def host_sessions():
    """12-01 17:3x (main: the midnight report's analysis notebooks read the 1.0_A reference sessions of every host): the
    finished main__* sessions (and, 17:4x for the IFEval task filter, the sel__* selection sessions) of the 1.0_A runners
    on GB10 and MLML (host 1.0/runs/<run>/sessions/<sid>/result.json and
    manifest.json) are copied to 1.0/runs_hosts/<run>/sessions/<sid>/, the same layout as cs103's 1.0/runs/. Outside
    1.0/runs, so pull10's rsync --delete never touches them and the dashboard's session reader does not count them twice.
    A session whose folder name is already under 1.0/runs/*/sessions/ (a cs103 record copied to the host so the host
    skips it) is not copied, nor one already copied (result.json is written once, §4.5). Read only: one `ls` and then
    `cat` in batches of 30 over the host's run script; a file is written only when it parses as JSON, atomically."""
    local = {p.parent.name for p in (V / "runs").glob("*/sessions/*/result.json")}
    have = {p.parent.name for p in RUNS_HOSTS.glob("*/sessions/*/result.json")}
    for host, cmd0 in (("gb10", [str(ROOT / "scripts" / "penguin.sh"), "run"]),
                       ("mlml_bengio", [str(ROOT / "scripts" / "mlml.sh"), "bengio", "run"])):
        rc, txt = sh(cmd0 + ["cd 1.0/runs 2>/dev/null && ls -d */sessions/main__*/result.json */sessions/sel__*/result.json 2>/dev/null; true"], timeout=120)
        if rc != 0:
            log(f"host sessions {host}: list rc={rc} {txt.strip()[-200:]}")
            continue
        want = []
        for line in txt.splitlines():
            p = line.strip().split("/")
            if len(p) == 4 and p[1] == "sessions" and p[3] == "result.json" and SAFE.match(p[0]) and SAFE.match(p[2]) \
                    and p[2] not in local and p[2] not in have:
                want.append((p[0], p[2]))
        for i in range(0, len(want), 30):
            chunk = want[i:i + 30]
            script = "; ".join(f'for f in {" ".join(HOST_SESSION_FILES)}; do [ -f 1.0/runs/{r}/sessions/{s}/$f ] && '
                               f'{{ echo "@@WSPFILE {r}/{s} $f"; cat 1.0/runs/{r}/sessions/{s}/$f; echo; }}; done'
                               for r, s in chunk)
            rc, txt = sh(cmd0 + [script + "; true"], timeout=180)
            if rc != 0:
                log(f"host sessions {host}: cat rc={rc} {txt.strip()[-200:]}")
                break
            got, cur, buf = {}, None, []
            for line in txt.splitlines() + ["@@WSPFILE @end @end"]:
                if line.startswith("@@WSPFILE "):
                    if cur:
                        got[cur] = "\n".join(buf)
                    parts = line.split()
                    cur = (parts[1], parts[2]) if len(parts) == 3 and parts[2] in HOST_SESSION_FILES else None
                    buf = []
                elif cur:
                    buf.append(line)
            n = 0
            for r, s in chunk:
                objs = {}
                for fn in HOST_SESSION_FILES:
                    try:
                        objs[fn] = json.loads(got.get((f"{r}/{s}", fn), ""))
                    except ValueError:
                        pass
                if not isinstance(objs.get("result.json"), dict):
                    continue                                 # half written or unreadable: next cycle
                d = RUNS_HOSTS / r / "sessions" / s
                d.mkdir(parents=True, exist_ok=True)
                for fn in HOST_SESSION_FILES:
                    if fn in objs:
                        tmp = d / (fn + ".tmp")
                        tmp.write_text(json.dumps(objs[fn], ensure_ascii=False, indent=1) + "\n")
                        os.replace(tmp, d / fn)
                n += 1
            if n:
                log(f"host sessions {host}: copied {n} finished session(s) to 1.0/runs_hosts/<run>/sessions/")


def host_diagnostics():
    """1.0_A diagnostics run on GB10 and MLML (coordinator 12-01 07:5x): their diag_opt_adapters.json / diag_opt.json go
    to 1.0/runs_hosts/<run_id>/ for the dashboard. That folder is outside 1.0/runs, which pull10's rsync --delete mirrors
    from cs103 (anything else there is deleted every cycle), and ignores itself (its own .gitignore). Read only: one
    `cat` command per host over the host's run script (penguin.sh run / mlml.sh bengio run). The runs come from the host
    ledgers copied above (run ids starting 1.0_A_diag_); a run whose ledger has a finished line is fetched once more
    after that line appears and then never again (_source.json final). A file is written only when it parses as JSON,
    atomically (tmp + os.replace)."""
    RUNS_HOSTS.mkdir(parents=True, exist_ok=True)
    gi = RUNS_HOSTS / ".gitignore"
    if not gi.exists():
        gi.write_text("*\n")
    for host, cmd0 in (("gb10", [str(ROOT / "scripts" / "penguin.sh"), "run"]),
                       ("mlml_bengio", [str(ROOT / "scripts" / "mlml.sh"), "bengio", "run"])):
        led = V / "cost" / "hosts" / f"{host}.jsonl"
        runs = {}                                    # run id -> the ledger has its finished line
        for line in (led.read_text().splitlines() if led.exists() else []):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            rid = str(r.get("run_id") or "")
            if rid.startswith("1.0_A_") and SAFE.match(rid):
                runs[rid] = runs.get(rid, False) or r.get("event") == "finished"
        todo = [rid for rid, fin in sorted(runs.items())
                if not (fin and (read_json(RUNS_HOSTS / rid / "_source.json", {}) or {}).get("final"))]
        if not todo:
            continue
        script = "; ".join(f'for f in {" ".join(DIAG_FILES)}; do [ -f 1.0/runs/{rid}/$f ] && '
                           f'{{ echo "@@WSPFILE {rid} $f"; cat 1.0/runs/{rid}/$f; echo; }}; done' for rid in todo)
        rc, txt = sh(cmd0 + [script + "; true"], timeout=180)
        if rc != 0:
            log(f"host diagnostics {host}: rc={rc} {txt.strip()[-200:]}")
            continue
        got = {}
        cur, buf = None, []
        for line in txt.splitlines() + ["@@WSPFILE @end @end"]:
            if line.startswith("@@WSPFILE "):
                if cur:
                    got[cur] = "\n".join(buf)
                parts = line.split()
                cur = (parts[1], parts[2]) if len(parts) == 3 and parts[1] in todo and parts[2] in DIAG_FILES else None
                buf = []
            elif cur:
                buf.append(line)
        for (rid, fn), body in got.items():
            try:
                obj = json.loads(body)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            d = RUNS_HOSTS / rid
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / (fn + ".tmp")
            tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
            os.replace(tmp, d / fn)
        for rid in todo:
            if any(k[0] == rid for k in got):
                src = {"host": host, "fetched_at": now().isoformat(timespec="seconds"), "final": bool(runs[rid]),
                       "files": sorted(fn for (r, fn) in got if r == rid)}
                tmp = RUNS_HOSTS / rid / "_source.json.tmp"
                tmp.write_text(json.dumps(src, ensure_ascii=False) + "\n")
                os.replace(tmp, RUNS_HOSTS / rid / "_source.json")


# ---------------------------------------------------------------- 2. stalls

def alive_runs():
    a = read_json(RUNS / "_alive.json", {}) or {}
    return {rid: v for rid, v in (a.get("locks") or {}).items() if v.get("alive")}


def remote_alive(rid):
    rc, out = sh([CS103, "run", f"{PY_REMOTE} --alive"], timeout=120)
    j = last_json(out) if rc == 0 else None
    return bool(j and (j.get("locks") or {}).get(rid, {}).get("alive"))


def handle_stall(rid, st, age_s):
    prev = sorted(STALLS.glob(f"{rid}-*.txt"))
    stamp = now().strftime("%Y%m%d-%H%M%S")
    rc, tail = sh([CS103, "run", f"tail -n 200 1.0/runs/{rid}/log.txt"], timeout=120)
    STALLS.mkdir(parents=True, exist_ok=True)
    (STALLS / f"{rid}-{stamp}.txt").write_text(
        f"# stall {len(prev) + 1} of run {rid} detected {now().isoformat(timespec='seconds')}\n"
        f"# attempt {st.get('attempt')}, last_progress_at {st.get('last_progress_at')} ({age_s / 60:.1f} min ago), "
        f"stage {st.get('stage')}, k/n {st.get('k')}/{st.get('n')}\n"
        f"# last 200 lines of 1.0/runs/{rid}/log.txt (tail rc={rc}):\n{tail}")
    log(f"stall {len(prev) + 1}: {rid} (no progress for {age_s / 60:.1f} min); log tail saved")
    rc, out = sh([CS103, "stop", rid], timeout=180)
    log(f"stop {rid}: rc={rc} {out.strip()[-300:]}")
    if rc != 0:
        alert(f"멈춘 실행 {rid}을 끝내지 못했다(stop rc={rc}). 확인이 필요하다.")
        return
    rc, out = sh([CS103, "run", f"{PY_REMOTE} --close {rid} --status killed --reason stall"], timeout=120)
    log(f"close {rid} as killed: rc={rc} {out.strip()[-300:]}")
    if prev:
        log(f"{rid} stalled a second time: not resumed, left as killed")
        return
    man = read_json(RUNS / rid / "manifest.json", {}) or {}
    env = {"CS103_DEVICES": ",".join(man["gpus"])} if man.get("gpus") else {}
    rc, out = sh([CS103, "bg", rid, f"{PY_REMOTE} --resume --run-id {rid}"], timeout=120, env=env)
    log(f"resume {rid}: rc={rc} {out.strip()[-300:]}")
    time.sleep(20)
    if rc != 0 or not remote_alive(rid):
        _, o = sh([CS103, "run", f"tail -n 5 logs/{rid}.out"], timeout=60)
        alert(f"멈춘 실행 {rid}을 다시 잇지 못했다: {' '.join(o.split())[-200:]}")


def check_stalls():
    handled = []
    for rid in alive_runs():
        st = read_json(RUNS / rid / "status.json", {}) or {}
        lp = parse_time(st.get("last_progress_at") or st.get("started_at"))
        if lp is None:
            continue
        age = (now() - lp).total_seconds()
        if age > STALL_S:
            handle_stall(rid, st, age)
            handled.append(rid)
    return handled


# ---------------------------------------------------------------- 3. crashed

def reap():
    rc, out = sh([CS103, "run", f"{PY_REMOTE} --reap"], timeout=180)
    j = last_json(out) if rc == 0 else None
    if j is None:
        log(f"reap failed rc={rc}: {out.strip()[-300:]}")
        return None
    for c in j.get("closed") or []:
        log(f"reap: {c}")
    return j.get("closed") or []


# ---------------------------------------------------------------- 4. dashboard

def dashboard(state):
    py = str(DASH / ".venv" / "bin" / "python") if (DASH / ".venv" / "bin" / "python").exists() else sys.executable
    steps = ["build_data.py", "render.py", "check_dashboard.py"]
    missing = [s for s in steps if not (DASH / s).exists()]
    if missing:
        log(f"WARNING: dashboard step(s) missing, skipped: {', '.join('1.0/dashboard/' + m for m in missing)}")
        return "skipped"
    for s in steps:
        rc, out = sh([py, str(DASH / s)], timeout=600)
        if rc != 0:
            state["dashboard_failures"] = state.get("dashboard_failures", 0) + 1
            first = ""
            if s == "check_dashboard.py" and (DASH / "check_fail.txt").exists():
                first = (DASH / "check_fail.txt").read_text().strip().splitlines()[:1]
                first = first[0] if first else ""
            log(f"dashboard {s} failed rc={rc} ({state['dashboard_failures']} in a row): {out.strip()[-400:]}")
            if state["dashboard_failures"] == ALERT_AFTER:
                alert(f"대시보드 {s}가 {ALERT_AFTER}번 연속 실패해 게시하지 않았다: {first or out.strip()[-150:]}")
            return f"failed:{s}"
    pub = next((DASH / p for p in ("publish.py", "publish.sh") if (DASH / p).exists()), None)
    if pub is None:
        log("WARNING: 1.0/dashboard/publish.py|publish.sh missing, checked but not published")
        state["dashboard_failures"] = 0
        return "checked_not_published"
    rc, out = sh([py, str(pub)] if pub.suffix == ".py" else ["bash", str(pub)], timeout=600)
    if rc != 0:
        state["dashboard_failures"] = state.get("dashboard_failures", 0) + 1
        log(f"dashboard publish failed rc={rc} ({state['dashboard_failures']} in a row): {out.strip()[-400:]}")
        if state["dashboard_failures"] == ALERT_AFTER:
            alert(f"대시보드 게시가 {ALERT_AFTER}번 연속 실패했다: {out.strip()[-150:]}")
        return "failed:publish"
    # publish.py writes last_good.html itself from the checked bytes (atomic); no copy of out/index.html here
    state["dashboard_failures"] = 0
    return "published"


# ---------------------------------------------------------------- cycle

def cycle(n):
    t0 = time.time()
    prev = read_json(HEARTBEAT, {}) or {}
    state = {"dashboard_failures": prev.get("dashboard_failures", 0)}
    pulled = pull()
    try:
        hosts()
    except Exception as e:                      # the other machines never block the cs103 cycle
        log(f"hosts status failed: {e}")
    stalled = check_stalls() if pulled else []
    closed = reap()
    if stalled or closed:
        pull()
    dash = dashboard(state)
    hb = {"last_check_at": now().isoformat(timespec="seconds"), "cycle": n, "pid": os.getpid(),
          "pulled": pulled, "stalled": stalled, "reaped": closed, "dashboard": dash,
          "dashboard_failures": state["dashboard_failures"], "cycle_seconds": round(time.time() - t0, 1),
          "interval_s": CYCLE_S}
    tmp = HEARTBEAT.with_name(HEARTBEAT.name + ".tmp")
    tmp.write_text(json.dumps(hb, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, HEARTBEAT)
    log(f"cycle {n} done in {hb['cycle_seconds']} s: pulled={pulled} stalled={stalled} "
        f"reaped={len(closed) if closed is not None else 'error'} dashboard={dash}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    args = ap.parse_args()
    OPS.mkdir(parents=True, exist_ok=True)
    lockf = open(OPS / ".watch.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another watch.py is running")
    n = 0
    while True:
        n += 1
        start = time.time()
        try:
            cycle(n)
        except Exception as e:                  # keep the daemon alive; the error is logged
            log(f"cycle {n} error: {e!r}")
        if args.once:
            return 0
        time.sleep(max(5, CYCLE_S - (time.time() - start)))


if __name__ == "__main__":
    sys.exit(main())
