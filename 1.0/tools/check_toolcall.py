#!/usr/bin/env python3
"""Directive v2 §13 step 4 and §7.2 "시작 전 확인", plus §4.3 "120b와 대상이 함께 올라가는지".

For each editor named with --editors (keys of `editors` in the config):
  1. start a vLLM OpenAI-compatible server on this job's GPU (offline, weights already in HF_HOME),
     with the tool-call and reasoning parsers from the config;
  2. send `requests_per_editor` chat requests that offer the two write-side tools and ask for a call;
  3. record per request: wall time, finish_reason, whether `tool_calls` came back, whether its
     arguments parse as JSON with the required keys, completion tokens, reasoning length;
  4. stop the server.
With --with-target, the target (Gemma 3 4B IT, bf16, transformers, `max_memory` cap) is loaded on the
same GPU while the editor server is up, and one greedy generation is run; the in-process
torch.cuda.max_memory_allocated() is recorded (§4.3: own usage only).

This is a check run (ledger kind=check). It writes result.json in its run folder; no session result.
Run through run.py (JOB CONTRACT in run.py's docstring).
"""
import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

KST = dt.timezone(dt.timedelta(hours=9))
SESSION_YAML = Path(__file__).resolve().parents[2] / "1.0" / "configs" / "session.yaml"   # editor_stall_timeout_s (B5-1)


def now():
    return dt.datetime.now(KST).isoformat(timespec="seconds")


class Progress:
    def __init__(self, path, n):
        self.path, self.d = Path(path) if path else None, {"k": 0, "n": n, "errors": 0,
                                                            "editor_tokens_in": 0, "editor_tokens_out": 0,
                                                            "target_tokens_in": 0, "target_tokens_out": 0}

    def update(self, **kw):
        self.d.update(kw)
        self.d["last_progress_at"] = now()
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.d))
            os.replace(tmp, self.path)


def http_json(url, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def start_server(name, e, port, run_dir, common):
    vllm_bin = str(Path(sys.executable).with_name("vllm"))
    cmd = [vllm_bin, "serve", e["model"], "--port", str(port), "--host", "127.0.0.1",
           "--served-model-name", name,
           "--gpu-memory-utilization", str(e["gpu_memory_utilization"]),
           "--max-model-len", str(common["max_model_len"]),
           "--enable-auto-tool-choice", "--tool-call-parser", e["tool_call_parser"],
           "--seed", str(common["seed"])]
    if e.get("reasoning_parser"):
        cmd += ["--reasoning-parser", e["reasoning_parser"]]
    if e.get("revision"):
        cmd += ["--revision", e["revision"]]
    cmd += [str(x) for x in e.get("extra_args", [])]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    log = open(run_dir / f"vllm_{name}.log", "ab")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    print(f"[check] {now()} started {name}: pid {p.pid}: {' '.join(cmd)}", flush=True)
    return p


def wait_ready(p, port, limit_s):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        if p.poll() is not None:
            return False, f"server exited with code {p.returncode}"
        try:
            http_json(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            return True, f"ready after {time.time() - t0:.0f} s"
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(5)
    return False, f"not ready after {limit_s} s"


def stop_server(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def stall_limit_s():
    """B5-1: the editor request time limit is the sessions' stall limit (session.yaml editor_stall_timeout_s, one source):
    a request fails only when nothing streams for this long; there is no total request time"""
    return float(yaml.safe_load(SESSION_YAML.read_text())["editor_stall_timeout_s"])


def one_request(name, e, port, common, tools, seed, prog, stall_s):
    body = {"model": name, "messages": [{"role": "system", "content": common["system_prompt"]},
                                        {"role": "user", "content": common["user_prompt"]}],
            "tools": tools, "tool_choice": "auto", "temperature": common["temperature"],
            "top_p": common["top_p"], "max_tokens": common["max_tokens"], "seed": seed,
            "stream": True, "stream_options": {"include_usage": True}}
    body.update(e.get("request_extra", {}))
    t0 = time.time()
    try:
        # B5-1: the sessions' own streamed request (session.Editor._stream, one attempt, no retry here): the socket
        # timeout is the stall limit, so a long thinking turn is not cut, as in a session
        import session as S
        r = S.Editor(name, e, {}, port, prog, lambda m: None, stall_s)._stream(body, stall_s)
    except Exception as exc:  # recorded, not raised: the point is to see what each editor does
        return {"ok": False, "error": repr(exc)[:500], "seconds": round(time.time() - t0, 2)}
    dt_s = time.time() - t0
    calls = r["tool_calls"]                                  # [{id, name, arguments}] assembled from the stream
    parsed = []
    for c in calls:
        try:
            args = json.loads(c.get("arguments") or "{}")
            ok_args = isinstance(args, dict)
        except json.JSONDecodeError:
            args, ok_args = c.get("arguments"), False
        req = next((t["function"]["parameters"].get("required", []) for t in tools
                    if t["function"]["name"] == c.get("name")), None)
        parsed.append({"name": c.get("name"), "arguments": args, "json_ok": ok_args,
                       "known_tool": req is not None,
                       "required_present": bool(ok_args and req is not None and all(k in args for k in req))})
    usage = r.get("usage") or {}
    return {"ok": True, "seconds": round(dt_s, 2), "finish_reason": r.get("finish_reason"),
            "n_tool_calls": len(calls), "tool_calls": parsed,
            "valid_call": any(c["known_tool"] and c["required_present"] for c in parsed),
            "content_head": (r.get("content") or "")[:300], "reasoning_chars": len(r.get("reasoning") or ""),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "stream_chunks": r.get("chunks")}


def load_target_and_generate(t, run_dir):
    import torch
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = Gemma3ForConditionalGeneration.from_pretrained(
        t["model"], revision=t["revision"], dtype=torch.bfloat16, device_map={"": 0},
        max_memory={0: f"{t['max_memory_gib']}GiB"}).eval()
    proc = AutoProcessor.from_pretrained(t["model"], revision=t["revision"])
    msgs = [{"role": "user", "content": [{"type": "text", "text": t["prompt"]}]}]
    ids = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors="pt").to(0)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=t["max_new_tokens"], do_sample=False)
    n_in = ids["input_ids"].shape[1]
    text = proc.decode(out[0, n_in:], skip_special_tokens=True)
    res = {"ok": True, "load_and_generate_s": round(time.time() - t0, 1), "answer": text[:300],
           "tokens_in": int(n_in), "tokens_out": int(out.shape[1] - n_in),
           "max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
           "card_free_after_gib": round(torch.cuda.mem_get_info()[0] / 2**30, 2)}
    del model
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--editors", required=True, help="comma-separated keys of `editors` in the config")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--with-target", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    cfg = yaml.safe_load(Path(a.config).read_text())
    common, tools = cfg["common"], cfg["tools"]
    names = a.editors.split(",")
    for n in names:
        assert n in cfg["editors"], f"unknown editor {n}"
    n_req = 2 if a.smoke else common["requests_per_editor"]
    prog = Progress(os.environ.get("RUN_PROGRESS"), len(names))
    stall_s = stall_limit_s()
    if a.dry_run:
        import session as S
        assert callable(getattr(S.Editor, "_stream", None)), "session.Editor._stream missing (B5-1 streamed request)"
        print(json.dumps({"editors": names, "requests": n_req, "with_target": a.with_target,
                          "editor_stall_timeout_s": stall_s, "request": "streamed (session.Editor._stream), no total time",
                          "stale_request_timeout_s_in_config": "request_timeout_s" in common}))
        return
    result = {"kind": "check", "check": "toolcall_and_colocation", "started_at": now(),
              "editors": {}, "target": None, "smoke": a.smoke}
    for k, name in enumerate(names):
        e = cfg["editors"][name]
        prog.update(stage=f"start {name}", k=k)
        p = start_server(name, e, a.port, run_dir, common)
        er = {"model": e["model"], "flags": {kk: e.get(kk) for kk in
                                             ("tool_call_parser", "reasoning_parser", "gpu_memory_utilization",
                                              "request_extra")}}
        try:
            ok, msg = wait_ready(p, a.port, common["server_ready_limit_s"])
            er["server"] = {"ready": ok, "detail": msg}
            print(f"[check] {now()} {name}: {msg}", flush=True)
            if not ok:
                prog.update(errors=prog.d["errors"] + 1)
                result["editors"][name] = er
                continue
            prog.update(stage=f"requests {name}")
            if a.with_target and result["target"] is None:
                try:
                    result["target"] = load_target_and_generate(cfg["target"], run_dir)
                    result["target"]["alongside"] = name
                    prog.update(max_memory_allocated_gib=result["target"]["max_memory_allocated_gib"],
                                target_tokens_in=prog.d["target_tokens_in"] + result["target"]["tokens_in"],
                                target_tokens_out=prog.d["target_tokens_out"] + result["target"]["tokens_out"])
                except Exception as exc:
                    result["target"] = {"ok": False, "alongside": name, "error": repr(exc)[:800]}
                    prog.update(errors=prog.d["errors"] + 1)
                print(f"[check] {now()} target: {json.dumps(result['target'])[:400]}", flush=True)
            reqs = []
            for i in range(n_req):
                r = one_request(name, e, a.port, common, tools, common["seed"] + i, prog, stall_s)
                reqs.append(r)
                prog.update(editor_tokens_in=prog.d["editor_tokens_in"] + (r.get("prompt_tokens") or 0),
                            editor_tokens_out=prog.d["editor_tokens_out"] + (r.get("completion_tokens") or 0),
                            last_tool_call_at=now() if r.get("n_tool_calls") else prog.d.get("last_tool_call_at"))
                print(f"[check] {now()} {name} req {i}: valid_call={r.get('valid_call')} "
                      f"finish={r.get('finish_reason')} {r.get('seconds')} s "
                      f"out={r.get('completion_tokens')} err={r.get('error', '')[:120]}", flush=True)
            er["requests"] = reqs
            ok_reqs = [r for r in reqs if r.get("ok")]
            er["summary"] = {"n": len(reqs), "valid_call": sum(bool(r.get("valid_call")) for r in reqs),
                             "any_tool_call": sum(bool(r.get("n_tool_calls")) for r in reqs),
                             "finish_length": sum(r.get("finish_reason") == "length" for r in ok_reqs),
                             "seconds_max": max((r["seconds"] for r in ok_reqs), default=None),
                             "seconds_mean": round(sum(r["seconds"] for r in ok_reqs) / len(ok_reqs), 2)
                             if ok_reqs else None}
        finally:
            stop_server(p)
            result["editors"][name] = er
            (run_dir / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
        prog.update(stage=f"done {name}", k=k + 1)
    result["finished_at"] = now()
    (run_dir / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print("[check] CHECK DONE", flush=True)


if __name__ == "__main__":
    main()
