#!/usr/bin/env python3
"""One editor's vLLM OpenAI-compatible server, as its own run (directive v2 §3.1 kind=server, §4.3, §7.2).

Started through run.py (JOB CONTRACT in run.py's docstring) with --kind server --editor <key of configs/editors.yaml>
and --gpus <one GPU UUID>. The run's config is 1.0/configs/editors.yaml.

What it does:
  1. starts `vllm serve` for the editor on the declared GPU (offline; weights were downloaded and hashed before, §4.4)
     with the flags of editors.yaml: --tool-call-parser, --reasoning-parser, --enable-auto-tool-choice,
     --gpu-memory-utilization (§4.3), --max-model-len = common.context_cap_tokens, --seed = common.server_seed;
  2. when it answers /v1/models, writes <run dir>/server.json {state: ready, port, served_name, ...}; sessions read it;
  3. every SAMPLE_S seconds reads the server's Prometheus counters (vllm:prompt_tokens_total,
     vllm:generation_tokens_total) and appends {t, prompt, generation, running, waiting} to <run dir>/tokens.jsonl.
     These are the token counters of §3.1: a session's gpu_hours_editor = sum over sample intervals of
     (interval hours x the session's share of the tokens the server processed in that interval); see allocate().
     Intervals in which the server processed no token are idle time, summed in result.json (`idle_gpu_hours`);
  4. stops when <run dir>/stop exists (written by schedule.py when no session of this editor is left), on SIGTERM
     (run.py forwards it), or when vLLM exits by itself (then the run fails);
  5. writes result.json (kind=server): ready time, KV-cache lines from the vLLM log, token totals, gpu hours, idle hours.

The ledger lines (started/finished, kind=server) are written by run.py; editor_tokens_in/out of this run are the
server's totals (every session's tokens), gpu_hours_editor is the whole server wall time.
"""
import argparse
import datetime as dt
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

KST = dt.timezone(dt.timedelta(hours=9))
SAMPLE_S = 30
ROOT = Path(__file__).resolve().parents[2]


def now_kst():
    return dt.datetime.now(KST).isoformat(timespec="seconds")


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def http_get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def free_port(lo=8920, hi=8999):
    for p in range(lo, hi):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"no free port in {lo}-{hi - 1}")


METRIC_RE = re.compile(r"^(vllm:[a-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$")


def read_counters(port):
    """{prompt, generation, running, waiting} summed over label sets, from /metrics"""
    out = {"prompt": 0.0, "generation": 0.0, "running": 0.0, "waiting": 0.0}
    names = {"vllm:prompt_tokens_total": "prompt", "vllm:generation_tokens_total": "generation",
             "vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting"}
    for ln in http_get(f"http://127.0.0.1:{port}/metrics").splitlines():
        m = METRIC_RE.match(ln.strip())
        if m and m.group(1) in names:
            out[names[m.group(1)]] += float(m.group(3))
    return out


def kv_lines(log_path):
    keep = []
    try:
        for ln in Path(log_path).read_text(errors="replace").splitlines():
            if re.search(r"KV cache|Maximum concurrency|Available KV|Loading weights took|model weights took", ln):
                keep.append(ln.strip()[-400:])
    except OSError:
        pass
    return keep[-12:]


# ---------------------------------------------------------------- allocation of server time to sessions (§3.1)

def load_samples(server_run_dir):
    out = []
    p = Path(server_run_dir) / "tokens.jsonl"
    if p.exists():
        for ln in p.read_text().splitlines():
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return sorted(out, key=lambda r: r["t"])


def allocate(server_run_dir, calls, n_gpus=1):
    """Session share of the server's GPU time (§3.1).
    calls: [(t_end_epoch, tokens)] of this session's editor requests. For each interval (t_i, t_i+1] between two
    counter samples, the session gets (interval hours x n_gpus) x min(1, its tokens ending in the interval / the
    server's tokens in the interval). Returns (gpu_hours, detail)."""
    s = load_samples(server_run_dir)
    if len(s) < 2:
        return None, {"error": "fewer than two token samples"}
    tot = 0.0
    covered = 0
    for a, b in zip(s, s[1:]):
        own = sum(tok for t, tok in calls if a["t"] < t <= b["t"])
        if not own:
            continue
        server = (b["prompt"] + b["generation"]) - (a["prompt"] + a["generation"])
        share = 1.0 if server <= 0 else min(1.0, own / server)
        tot += (b["t"] - a["t"]) / 3600 * n_gpus * share
        covered += own
    total_own = sum(tok for _, tok in calls)
    return round(tot, 6), {"tokens": total_own, "tokens_in_sampled_intervals": covered, "samples": len(s),
                           "rule": "per 30 s counter interval: interval GPU-hours x min(1, session tokens / server tokens)"}


def idle_hours(samples, n_gpus=1):
    idle = 0.0
    for a, b in zip(samples, samples[1:]):
        if (b["prompt"] + b["generation"]) - (a["prompt"] + a["generation"]) <= 0 and not b.get("running"):
            idle += (b["t"] - a["t"]) / 3600 * n_gpus
    return round(idle, 6)


# ---------------------------------------------------------------- the server run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--editor", default=None, help="key of editors.yaml (default: the manifest's editor field)")
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    cfg = yaml.safe_load(Path(a.config).read_text())
    man = read_json(run_dir / "manifest.json", {}) or {}
    name = a.editor or man.get("editor")
    if name not in cfg["editors"]:
        sys.exit(f"unknown editor {name!r}; keys: {list(cfg['editors'])}")
    e, common = cfg["editors"][name], cfg["common"]
    # a fixed port range per editor (5 ports from 8930 + 5 x its index in editors.yaml), so two servers started at the
    # same moment never pick the same port
    idx = list(cfg["editors"]).index(name)
    port = a.port or free_port(8930 + 5 * idx, 8935 + 5 * idx)
    vllm_bin = str(Path(sys.executable).with_name("vllm"))
    cmd = [vllm_bin, "serve", e["model"], "--revision", e["revision"], "--served-model-name", name,
           "--host", "127.0.0.1", "--port", str(port),
           "--gpu-memory-utilization", str(e["gpu_memory_utilization"]),
           "--max-model-len", str(common["context_cap_tokens"]),
           "--enable-auto-tool-choice", "--tool-call-parser", e["tool_call_parser"],
           "--reasoning-parser", e["reasoning_parser"], "--seed", str(common["server_seed"])]
    cmd += [str(x) for x in common.get("server_extra_args", [])] + [str(x) for x in e.get("extra_args", [])]
    if a.dry_run:
        print(json.dumps({"editor": name, "cmd": cmd}, indent=1))
        return 0
    prog_path = Path(os.environ.get("RUN_PROGRESS") or run_dir / "progress.json")
    prog = {"stage": "starting", "errors": 0, "editor_tokens_in": 0, "editor_tokens_out": 0,
            "last_progress_at": now_kst(), "target_tokens_in": 0, "target_tokens_out": 0}

    def progress(**kw):
        prog.update(kw)
        write_json(prog_path, prog)

    progress()
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    log_path = run_dir / f"vllm_{name}.log"
    t_start = time.time()
    stop = {"why": None}
    box = {}

    def launch():
        box["proc"] = subprocess.Popen(cmd, env=env, stdout=open(log_path, "ab"), stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"[server {now_kst()}] {name}: vllm pid {box['proc'].pid} port {port}: {' '.join(cmd)}", flush=True)
        return box["proc"]
    proc = launch()

    def kill_vllm():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            for _ in range(8):                    # run.py waits 5 s after TERM before KILLing us
                if proc.poll() is not None:
                    break
                time.sleep(0.5)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass

    def on_term(signum, _f):
        stop["why"] = signal.Signals(signum).name
        kill_vllm()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    info = {"kind": "server", "editor": name, "model": e["model"], "revision": e["revision"], "port": port,
            "served_name": name, "pid": os.getpid(), "vllm_pid": proc.pid, "host": socket.gethostname(),
            "gpus": man.get("gpus"), "state": "starting", "started_at": now_kst(), "cmd": cmd,
            "max_model_len": common["context_cap_tokens"], "gpu_memory_utilization": e["gpu_memory_utilization"]}
    write_json(run_dir / "server.json", info)
    ready = False
    waits = list(common.get("retry_waits_s", [10, 30, 90]))
    starts = []
    while time.time() - t_start < common["server_ready_limit_s"] and not stop["why"]:
        if proc.poll() is not None:
            # §4.5 retries: vLLM's start-up memory profile fails when another process on the shared card frees memory
            # meanwhile ("Error in memory profiling"); start again after 10, 30, 90 s
            starts.append({"exit_code": proc.returncode, "at": now_kst()})
            if len(starts) > len(waits):
                break
            print(f"[server {now_kst()}] vllm exited ({proc.returncode}); start again in {waits[len(starts) - 1]} s",
                  flush=True)
            time.sleep(waits[len(starts) - 1])
            proc = launch()
            info.update(vllm_pid=proc.pid, failed_starts=starts)
            write_json(run_dir / "server.json", info)
            continue
        try:
            http_get(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            ready = True
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(5)
            progress(last_progress_at=now_kst())
    if not ready:
        info.update(state="failed", reason=stop["why"] or ("vllm exited" if proc.poll() is not None else "not ready"),
                    kv_cache=kv_lines(log_path))
        write_json(run_dir / "server.json", info)
        kill_vllm()
        write_json(run_dir / "result.json", {**info, "finished_at": now_kst(), "status": "failed"})
        print(f"[server] not ready: {info['reason']}", flush=True)
        return 1
    ready_s = round(time.time() - t_start, 1)
    info.update(state="ready", ready_at=now_kst(), ready_s=ready_s, kv_cache=kv_lines(log_path))
    write_json(run_dir / "server.json", info)
    print(f"[server {now_kst()}] {name} ready after {ready_s} s", flush=True)
    progress(stage="serving")
    tok_f = open(run_dir / "tokens.jsonl", "a")
    errors = 0
    last = None
    while not stop["why"]:
        if proc.poll() is not None:
            stop["why"] = f"vllm exited with code {proc.returncode}"
            break
        if (run_dir / "stop").exists():
            stop["why"] = "stop file"
            break
        try:
            c = read_counters(port)
            rec = {"t": round(time.time(), 2), "at": now_kst(), **c}
            tok_f.write(json.dumps(rec) + "\n")
            tok_f.flush()
            last = rec
            progress(editor_tokens_in=int(c["prompt"]), editor_tokens_out=int(c["generation"]),
                     last_progress_at=now_kst(), stage=f"serving (running {int(c['running'])}, waiting {int(c['waiting'])})")
        except Exception as exc:                  # recorded; the loop goes on while vLLM lives
            errors += 1
            progress(errors=errors)
            print(f"[server] metrics error: {exc!r}", flush=True)
        for _ in range(SAMPLE_S):
            if stop["why"] or (run_dir / "stop").exists() or proc.poll() is not None:
                break
            time.sleep(1)
    try:
        c = read_counters(port)
        last = {"t": round(time.time(), 2), "at": now_kst(), **c}
        tok_f.write(json.dumps(last) + "\n")
    except Exception:
        pass
    tok_f.close()
    vllm_died = proc.poll() is not None and stop["why"] and stop["why"].startswith("vllm exited")
    kill_vllm()
    wall = time.time() - t_start
    samples = load_samples(run_dir)
    n_gpus = max(1, len(man.get("gpus") or []))
    res = {**info, "state": "stopped", "stopped_because": stop["why"], "finished_at": now_kst(),
           "wall_clock_s": round(wall, 1), "gpu_hours": round(wall / 3600 * n_gpus, 6),
           "idle_gpu_hours": idle_hours(samples, n_gpus),
           "editor_tokens_in": int(last["prompt"]) if last else None,
           "editor_tokens_out": int(last["generation"]) if last else None,
           "metrics_errors": errors, "status": "failed" if vllm_died else ("smoke" if a.smoke else "ok")}
    write_json(run_dir / "server.json", {**info, "state": "stopped", "stopped_because": stop["why"]})
    write_json(run_dir / "result.json", res)
    progress(stage="stopped", gpu_hours_editor=res["gpu_hours"], last_progress_at=now_kst())
    print(f"[server {now_kst()}] stopped: {stop['why']}; {res['gpu_hours']} GPU-h, idle {res['idle_gpu_hours']}",
          flush=True)
    return 1 if vllm_died else 0


if __name__ == "__main__":
    sys.exit(main())
