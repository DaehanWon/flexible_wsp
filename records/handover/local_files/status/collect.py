#!/usr/bin/env python3
"""Server status page, collector.
theo 2026-12-01: "GPU별, 서버별 현황 ... cs103 1~4, MLML GPU별, penguin은 온도까지"; 16:2x "3초마다 refresh";
16:2x "cs103 5,6,7번까지 뜨게" (shown only: card-level numbers, no process lists; this project still runs only on GPU1-4).

cs103 GPU1-7 and penguin: one long-lived read-only connection each (scripts/cs103.sh hwstream, scripts/penguin.sh
hwstream) sends GPU memory, utilisation, temperature and power (penguin: memory, GPU, every thermal zone, load) about
every 3 s. The remote loop ends by itself every 10 minutes and is reopened here. Host RAM, disk and job lists come from
`hw` once a minute. MLML: queue and nodes every 3 minutes (scripts/mlml.sh bengio hw; the lab allows a queue read at
most once a minute and that stamp is shared with the research sessions).
All server rules live in those scripts (GPU UUIDs, sshpass -f, queue stamp). This file only reads; it never launches,
stops or changes anything on a server. GPU0 is never accepted: a sample that names it is dropped.
Output: 1.0/status/out/status.json (served by serve.py): current numbers + one history point per minute for 3 hours.
"""
import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "out"
STATUS = OUT / "status.json"
EVERY = {"cs103": 60, "penguin": 60, "mlml": 180, "hist": 60}  # seconds between history points (older pages draw lines
                                                               # with these: a page that read 3 here broke every line into dots)
LIVE_EVERY = {"cs103": 3, "penguin": 3, "mlml": 180}            # seconds between fresh numbers (staleness on the page)
SLOW = 60                                                     # host RAM, disk, job lists
HIST_N = 180                                                  # history points kept per series (3 hours)
STALL = 20                                                    # no sample for this long -> reopen the stream
CS103_CARDS = {1, 2, 3, 4, 5, 6, 7}                           # never 0
CS103_OURS = {1, 2, 3, 4}                                     # cards this project may run on
LOCK = threading.Lock()
LIVE = {}                                                     # history key -> time its newest point was opened
JOBS_BY_N = {}                                                # cs103 card -> our job names (from the slow read)


def load():
    try:
        return json.loads(STATUS.read_text())
    except Exception:
        return {}


state = load()
state.setdefault("servers", {})
state.setdefault("history", {})
state["every"] = EVERY
state["live"] = LIVE_EVERY


def write():
    with LOCK:
        state["written"] = time.time()
        try:                                                  # open pages reload themselves when index.html changes
            state["page_rev"] = int((HERE / "index.html").stat().st_mtime)
        except OSError:
            pass
        tmp = STATUS.with_name("status.json.part")
        tmp.write_text(json.dumps(state, ensure_ascii=False, separators=(",", ":")))
        os.replace(tmp, STATUS)


def stop(p):
    """End a helper script and everything it started (own process group; ssh itself exits when sshpass's pty closes)."""
    if p.poll() is None:
        for sig, wait in ((signal.SIGTERM, 3), (signal.SIGKILL, 3)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            try:
                p.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue


def run(args, timeout):
    p = subprocess.Popen(args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop(p)
        raise RuntimeError(f"{timeout}초 안에 답이 없음")
    if p.returncode != 0:
        msg = (err or out).strip().splitlines()
        raise RuntimeError(msg[-1][:200] if msg else f"exit {p.returncode}")
    return out


def sections(text):
    out, cur = {}, None
    for line in text.splitlines():
        if line.startswith("#"):
            cur = line[1:].strip()
            out.setdefault(cur, [])
        elif cur is not None and line.strip():
            out[cur].append(line)
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def push(key, row):
    """One history point per EVERY['hist'] seconds; until the next one opens, the newest point follows the live value."""
    h = state["history"].setdefault(key, [])
    if h and key in LIVE and row[0] - LIVE[key] < EVERY["hist"]:
        h[-1] = row
    else:
        h.append(row)
        LIVE[key] = row[0]
    del h[:-HIST_N]


def disk(lines):
    if not lines:
        return None
    f = lines[0].split()
    return {"avail_gb": num(f[0].rstrip("G")), "size_gb": num(f[1].rstrip("G"))} if len(f) >= 2 else None


def host(mem_line, load_line):
    m, l = mem_line.split(), load_line.split()
    return {"ram_total": num(m[0]), "ram_used": num(m[1]), "ram_avail": num(m[2]),
            "cpus": int(l[0]), "load1": num(l[1]), "load5": num(l[2]), "load15": num(l[3])}


def mark(name, field, err):
    with LOCK:
        srv = state["servers"].setdefault(name, {})
        srv[field] = f"{err}"[:300]
        srv[field + "_at"] = time.time()


# ---------------------------------------------------------------- cs103 GPU1-7
def cs103_gpus(lines):
    gpus, by_uuid = [], {}
    for line in lines:
        f = [x.strip() for x in line.split(",")]
        if len(f) < 9:
            continue
        n = int(f[0])
        if n not in CS103_CARDS:
            raise RuntimeError(f"unexpected GPU index {n}; sample dropped")
        g = {"n": n, "name": f[2], "mem_used": num(f[3]), "mem_total": num(f[4]), "util": num(f[5]), "temp": num(f[6]),
             "power": num(f[7]), "power_limit": num(f[8]), "ours": n in CS103_OURS, "jobs": []}
        gpus.append(g)
        by_uuid[f[1]] = n
    if {g["n"] for g in gpus} != CS103_CARDS:
        raise RuntimeError(f"expected GPU1-7, got {sorted(g['n'] for g in gpus)}")
    return sorted(gpus, key=lambda g: g["n"]), by_uuid


def set_cs103_gpus(gpus, now):                                # caller holds LOCK
    srv = state["servers"].setdefault("cs103", {})
    for g in gpus:
        g["jobs"] = JOBS_BY_N.get(g["n"], [])
    srv.update(gpus=gpus, at=now, error=None)
    for g in gpus:
        push(f"cs103/{g['n']}", [round(now), g["mem_used"], g["util"], g["temp"]])


def cs103_block(s):
    gpus, _ = cs103_gpus(s.get("gpu", []))
    with LOCK:
        set_cs103_gpus(gpus, time.time())


def cs103_slow():
    s = sections(run(["scripts/cs103.sh", "hw"], 90))
    gpus, by_uuid = cs103_gpus(s.get("gpu", []))
    jobs, jbn = [], {}
    for line in s.get("jobs", []):
        f = line.split("\t")
        if len(f) < 4:
            continue
        cards = sorted(by_uuid[u] for u in f[3].split(",") if u in by_uuid)
        jobs.append({"name": f[0], "log_mtime": num(f[2]), "gpus": cards})
        for n in cards:
            jbn.setdefault(n, []).append(f[0])
    h = s.get("host", [])
    now = time.time()
    with LOCK:
        JOBS_BY_N.clear()
        JOBS_BY_N.update(jbn)
        srv = state["servers"].setdefault("cs103", {})
        srv.update(jobs=jobs, host=host(h[0], h[1]) if len(h) >= 2 else None, disk=disk(s.get("disk")),
                   slow_at=now, slow_error=None)
        if now - (srv.get("at") or 0) > 10:                   # stream not delivering: use this read's numbers
            set_cs103_gpus(gpus, now)
        else:
            for g in srv.get("gpus", []):
                g["jobs"] = JOBS_BY_N.get(g["n"], [])


# ---------------------------------------------------------------- penguin
def penguin_fields(s):
    m = s.get("mem", [""])[0].split()
    gpu = None
    if s.get("gpu"):
        f = [x.strip() for x in s["gpu"][0].split(",")]
        gpu = {"name": f[0], "temp": num(f[1]), "util": num(f[2]), "power": num(f[3]) if len(f) > 3 else None}
    zones = []
    for line in s.get("zones", []):
        f = line.split("\t")
        if len(f) == 2 and num(f[1]) is not None:
            zones.append({"type": f[0], "temp": round(num(f[1]) / 1000, 1)})
    load = s.get("load", [""])[0].split()
    if len(m) < 3:
        raise RuntimeError("memory line missing")
    return {"mem_total": num(m[0]), "mem_used": num(m[1]), "mem_avail": num(m[2]), "gpu": gpu, "zones": zones,
            "cpus": int(load[0]) if load else None, "load1": num(load[1]) if len(load) > 1 else None}


def set_penguin(fields, now):                                 # caller holds LOCK
    srv = state["servers"].setdefault("penguin", {})
    srv.update(fields)
    srv.update(at=now, error=None, cap_gib=115, hot_c=95)
    srv.setdefault("jobs", [])
    srv.setdefault("disk", None)
    g = fields["gpu"] or {}
    zmax = max((z["temp"] for z in fields["zones"]), default=None)
    push("penguin", [round(now), fields["mem_used"], g.get("temp"), zmax, g.get("util")])


def penguin_block(s):
    f = penguin_fields(s)
    with LOCK:
        set_penguin(f, time.time())


def penguin_slow():
    s = sections(run(["scripts/penguin.sh", "hw"], 90))
    jobs = []
    for line in s.get("jobs", []):
        f = line.split("\t")
        if len(f) >= 3:
            jobs.append({"name": f[0], "limit_gib": num(f[1]), "log_mtime": num(f[2])})
    now = time.time()
    fields = penguin_fields(s)
    with LOCK:
        srv = state["servers"].setdefault("penguin", {})
        srv.update(jobs=jobs, disk=disk(s.get("disk")), slow_at=now, slow_error=None)
        if now - (srv.get("at") or 0) > 10:
            set_penguin(fields, now)


# ---------------------------------------------------------------- MLML (Slurm)
def idx_set(s):
    m = re.search(r"IDX:([0-9,\-]+)", s)
    out = set()
    if m:
        for part in m.group(1).split(","):
            if "-" in part:
                a, b = part.split("-")
                out.update(range(int(a), int(b) + 1))
            elif part:
                out.add(int(part))
    return out


def gres_count(s):
    m = re.search(r"gpu(?::[A-Za-z0-9_.-]+)?[:=](\d+)", s)
    return int(m.group(1)) if m else 0


def memlines(lines):
    out = {}
    for line in lines:
        f = line.split("\t")
        if len(f) < 4:
            continue
        sl = re.search(r"job (\d+) on (\S+) gpu (\S+) start (.+)$", f[2])
        ml = re.search(r"\[mem\] (\S+) gpu (\d+), (\d+) MiB, host RSS ([\d.]+) GiB", f[3])
        out[f[0]] = {"mtime": num(f[1]), "jobid": sl.group(1) if sl else None, "start": sl.group(4) if sl else None,
                     "gpu_used": num(ml.group(2)) if ml else None, "gpu_total": num(ml.group(3)) if ml else None,
                     "rss_gib": num(ml.group(4)) if ml else None, "mem_clock": ml.group(1) if ml else None}
    return out


def mlml_once():
    s = sections(run(["scripts/mlml.sh", "bengio", "hw"], 240))
    if any(line.startswith("SQERR") for line in s.get("jobs", [])):
        raise RuntimeError("sq-all error: " + next(l for l in s["jobs"] if l.startswith("SQERR"))[6:150])
    jobs = []
    for line in s.get("jobs", []):
        f = line.split("|")
        if len(f) < 8:
            continue
        jobs.append({"id": f[0], "name": f[1], "gpus": gres_count(f[2]), "server": f[3], "state": f[4],
                     "node": f[5], "elapsed": f[6], "limit": f[7]})
    nodes = []
    for line in s.get("nodes", []):
        f = line.split()
        if len(f) < 4:
            continue
        t = re.search(r"gpu:([^:,(]+):\d+", f[2])
        used = idx_set(f[3])
        nodes.append({"name": f[0], "state": f[1], "total": gres_count(f[2]), "type": t.group(1) if t else "",
                      "used_idx": sorted(used), "used": len(used), "allowed": f[0] != "lecun",
                      "mine": sum(j["gpus"] for j in jobs if j["state"] == "RUNNING" and j["node"] == f[0])})
    mem = {"bengio": memlines(s.get("mem bengio", []))}
    if any(j["server"] == "hinton" and j["state"] == "RUNNING" for j in jobs):
        try:
            mem["hinton"] = memlines(sections(run(["scripts/mlml.sh", "hinton", "memlines"], 90)).get("mem hinton", []))
        except Exception:
            pass
    for j in jobs:
        if j["name"].startswith("fwsp_"):
            r = mem.get(j["server"], {}).get(j["name"][5:])
            if r and r["jobid"] == j["id"]:
                j["mem"] = r
    data = {"jobs": jobs, "nodes": nodes, "disk_bengio": disk(s.get("disk")), "cap": 4,
            "mine_running": sum(j["gpus"] for j in jobs if j["state"] == "RUNNING"),
            "mine_pending": sum(j["gpus"] for j in jobs if j["state"] != "RUNNING"),
            "at": time.time(), "error": None}
    with LOCK:
        state["servers"]["mlml"] = data


# ---------------------------------------------------------------- loops
def every_loop(name, fn, period, field):
    while True:
        t0 = time.time()
        try:
            fn()
        except Exception as e:                                # keep the last good numbers, mark them
            mark(name, field, f"{type(e).__name__}: {e}")
        write()
        time.sleep(max(5, period - (time.time() - t0)))


def stream_loop(name, args, on_block):
    while True:
        p = subprocess.Popen(args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=True)
        q = queue.Queue()

        def pump():
            for line in p.stdout:
                q.put(line)
            q.put(None)

        threading.Thread(target=pump, daemon=True).start()
        block, got, err = [], 0, None
        try:
            while True:
                try:
                    line = q.get(timeout=STALL)
                except queue.Empty:
                    err = f"{STALL}초 동안 값이 오지 않아 다시 연결"
                    break
                if line is None:
                    break
                line = line.rstrip("\n")
                if line.startswith("#end"):
                    try:
                        on_block(sections("\n".join(block)))
                        got += 1
                        write()
                    except Exception as e:
                        mark(name, "error", f"{type(e).__name__}: {e}")
                    block = []
                else:
                    block.append(line)
        finally:
            stop(p)
        if got == 0 and err is None:
            tail = (p.stderr.read() or "").strip().splitlines()
            err = tail[-1][:200] if tail else f"exit {p.returncode}"
        if err:
            mark(name, "error", err)
            write()
            time.sleep(5)
        else:
            time.sleep(0.5)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for target, args in ((stream_loop, ("cs103", ["scripts/cs103.sh", "hwstream"], cs103_block)),
                         (stream_loop, ("penguin", ["scripts/penguin.sh", "hwstream"], penguin_block)),
                         (every_loop, ("cs103", cs103_slow, SLOW, "slow_error")),
                         (every_loop, ("penguin", penguin_slow, SLOW, "slow_error")),
                         (every_loop, ("mlml", mlml_once, EVERY["mlml"], "error"))):
        threading.Thread(target=target, args=args, daemon=True).start()
    while True:
        time.sleep(3600)
