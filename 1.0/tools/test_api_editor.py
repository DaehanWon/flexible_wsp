#!/usr/bin/env python3
"""CPU test, no network, no model (theo gpt-token (가)): the gpt-5 API editor in session.py and schedule.py.
Run on cs103 only, in a scratch folder (never on the Mac, never against the real API):
  python test_api_editor.py --new <tree> --main <tree> --work <scratch dir>
A tree is a folder holding 1.0/tools, 1.0/configs and 1.0/ops/model_params.json (new = this branch, main = its branch
point). Every scenario runs in its own subprocess on a fresh copy of a tree. In the copies gpt-5's base_url points at the
stub below (http://127.0.0.1:<port>/v1) and the retry waits are 1 s; the target model and IWIBench are fakes (write_tool,
tasks). The fake key is written to <work>/secret/ and passed only through OPENAI_API_KEY_FILE.
Checks:
  accounting      gpt-5 session: request bodies (max_completion_tokens, no max_tokens/temperature/top_p, reasoning_effort
                  medium, the same tools, tool_choice and messages as a vLLM editor but the model name, Bearer key), a
                  refused seed dropped once, a 500 (echoing the key) and a 429 retried, tokens (in, out, cached,
                  reasoning), api_usd per request and in total (result.json, progress.json), editor_flops null,
                  gpu_hours_editor 0
  preflight_cap   ledger at 44.80 USD: refused before the target loads (api_budget, infra_stopped, nothing sent)
  midway_cap      ledger 44.55 finished + 0.05 in an open attempt: requests pass until the next worst case would reach 45,
                  then api_budget; the edit installed by then is graded; the total stays under 45
  spend_sum       api_spend over normal, reaped, resumed, crashed and own attempts; two processes racing for the last
                  reservation: exactly one passes
  key_refused     401 that echoes the key: api_config, infra_stopped, nothing loaded, error text redacted
  no_key_env      OPENAI_API_KEY_FILE unset: api_config
  key_scan        every file under --work (the key file excepted) and every child's output: no key, no key part
  vllm_same       --dry-run of the five vLLM editors prints the same bytes in main and new; a fake qwen3.5-2b and
                  gpt-oss-20b session against a vLLM-style stub sends the same requests and writes the same result.json,
                  transcript and progress (times and config hash removed) in both trees
  schedule_same   try_launch on vLLM sessions logs the same commands and state in both trees; gpt-5 launches with
                  --server-run api, no server, no reservation
"""
import argparse
import http.server
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

KEY = "sk-proj-" + secrets.token_hex(24) + "Zx"                  # a fresh fake key per run (never in any file but the
KEY_PARTS = [KEY, KEY[8:20], KEY[20:40], KEY[-8:]]              # key file); parts of 8+ characters are searched for
TASK, EPISODE, SEED = "structured_response_default", 3, 7
VLLM_EDITORS = ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "gpt-oss-20b", "gpt-oss-120b"]
VOLATILE = {"at", "seconds", "t", "t_end", "finished_at", "wall_clock_s", "gpu_hours_target", "config_hash",
            "last_progress_at", "last_tool_call_at", "saved_at", "from_checkpoint", "elapsed_before",
            "editor_call_seconds", "tool_seconds", "max_memory_allocated_gib", "until", "launched", "launched_t"}
PRICES = {"input": 1.25, "cached_input": 0.125, "output": 10.00}
WRITE = ("write_edit", {"instruction": "Answer in JSON.", "positions": ["답의 1번째 토큰"]})
INSTALL = ("install", {"edit_id": "e1", "k": 0})
DEV = ("dev_reward", {})


def usage(pin, pout, cached=0, reasoning=0):
    return {"prompt_tokens": pin, "completion_tokens": pout, "total_tokens": pin + pout,
            "prompt_tokens_details": {"cached_tokens": cached}, "completion_tokens_details": {"reasoning_tokens": reasoning}}


def reply(calls=None, content=None, use=None):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"id": f"call_{i}_{n}", "type": "function",
                              "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}}
                             for i, (n, a) in enumerate(calls)]
    return 200, {"id": "chatcmpl-test", "object": "chat.completion", "model": "gpt-5",
                 "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
                 "usage": use}


def cost(u):
    c = u["prompt_tokens_details"]["cached_tokens"]
    return ((u["prompt_tokens"] - c) * PRICES["input"] + c * PRICES["cached_input"]
            + u["completion_tokens"] * PRICES["output"]) / 1e6


def scrub(o):
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items() if k not in VOLATILE}
    if isinstance(o, list):
        return [scrub(v) for v in o]
    return o


def jread(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------- the stub (OpenAI-style and vLLM-style)

class Stub:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset([])
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self.handler())
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def reset(self, script, models=None):
        self.script = list(script)
        self.models = models or (200, {"id": "gpt-5", "object": "model", "owned_by": "openai"})
        self.log = []                                           # kept in memory only (it holds the Authorization header)

    def handler(stub):
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, obj=None, raw=None, ctype="application/json"):
                data = raw if raw is not None else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                with stub.lock:
                    stub.log.append({"method": "GET", "path": self.path, "auth": self.headers.get("Authorization")})
                    code, obj = stub.models
                self.send(code, obj)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                with stub.lock:
                    stub.log.append({"method": "POST", "path": self.path, "auth": self.headers.get("Authorization"),
                                     "body": body})
                    if self.path == "/tokenize":
                        return self.send(200, {"count": 1000 + 50 * len(body.get("messages") or [])})
                    code, obj = stub.script.pop(0) if stub.script else (500, {"error": {"message": "script empty"}})
                if body.get("stream"):
                    return self.sse(obj)
                self.send(code, obj)

            def sse(self, obj):
                ch = obj["choices"][0]
                msg = ch["message"]
                chunks = []
                if msg.get("content"):
                    chunks.append({"choices": [{"index": 0, "delta": {"content": msg["content"]}}]})
                for i, tc in enumerate(msg.get("tool_calls") or []):
                    chunks.append({"choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": i, "id": tc["id"], "type": "function", "function": tc["function"]}]}}]})
                chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": ch["finish_reason"]}]})
                chunks.append({"choices": [], "usage": obj["usage"]})
                data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                self.send(200, raw=data.encode(), ctype="text/event-stream")
        return H


# ---------------------------------------------------------------- fakes for the child (no target model, no IWIBench)

def install_fakes(run_dir):
    W = types.ModuleType("write_tool")

    class ToolError(Exception):
        pass

    class BudgetExhausted(Exception):
        pass

    class TestItemRefused(Exception):
        pass

    def parse_position(p):
        if not (isinstance(p, str) and (p.startswith("답의 ") or p.startswith("문자열 "))):
            raise ToolError(f"bad position {p!r}")

    class Models:
        def __init__(self, progress=None):
            self.progress = progress
            (run_dir / "models_loaded").write_text("1\n")

    class FakeSession:
        def __init__(self, models, tcfg, task, seed, budget, log=None):
            self.m, self.task, self.seed, self.budget = models, task, seed, dict(budget)
            self.used = {"tool_calls": 0, "charged_target_tokens": 0}
            self.calls, self.stack, self.dev_rewards_seen, self.edits = [], [], [], {}
            self.dev = {"target": [{"id": "d1", "prompt": "Give the record of Ann as JSON."}],
                        "control": [{"id": "c1", "prompt": "What is 2 + 2?"}]}
            self.dev_items = [it for items in self.dev.values() for it in items]
            self.test_ids = {"t1"}

        def _charge(self, name, args, out):
            if self.used["tool_calls"] >= self.budget["tool_calls"]:
                raise BudgetExhausted("tool calls")
            self.used["tool_calls"] += 1
            self.used["charged_target_tokens"] += 1100
            self.m.progress.tokens(1000, 100)
            self.calls.append({"t": len(self.calls), "name": name, "args": args, "target_tokens": 1100,
                               "returned_summary": out.get("summary")})
            return out

        def write_edit(self, instruction, positions, *rest):
            eid = f"e{len(self.edits) + 1}"
            self.edits[eid] = {"instruction": instruction, "positions": positions}
            return self._charge("write_edit", {"instruction": instruction, "positions": positions}, {
                "edit_id": eid, "strengths": [{"k": k, "dev_reward": round(0.1 * (k + 3), 2), "side_effect": 0.9}
                                              for k in range(-3, 5)], "summary": {"edit_id": eid, "best_k": 4}})

        def install(self, edit_id, k):
            if edit_id not in self.edits:
                raise ToolError(f"unknown edit {edit_id}")
            self.stack.append({"edit_id": edit_id, "k": k})
            self.dev_rewards_seen.append(0.4)
            return self._charge("install", {"edit_id": edit_id, "k": k}, {"dev_reward": 0.4,
                                                                         "summary": {"dev_reward": 0.4}})

        def dev_reward(self, item_ids=None):
            if item_ids and set(item_ids) & self.test_ids:
                raise TestItemRefused("test item")
            return self._charge("dev_reward", {"item_ids": item_ids}, {"dev_reward": 0.4 if self.stack else 0.0,
                                                                        "summary": {"dev_reward": 0.4}})

        def compare(self, item_id, instruction):
            if item_id in self.test_ids:
                raise TestItemRefused("test item")
            return self._charge("compare", {"item_id": item_id}, {"current": "a", "instructed": "b", "summary": {}})

        def has_edit(self):
            return bool(self.stack)

        def state_dict(self):
            return {"stack": self.stack, "used": self.used, "edits": self.edits}

        def load_state_dict(self, st):
            self.stack, self.used, self.edits = st["stack"], st["used"], st["edits"]

        def edits_record(self):
            return [{"layer_set": "all", "edit_id": e["edit_id"], "strength_k": e["k"]} for e in self.stack]

        def final_edit_id(self):
            return self.stack[-1]["edit_id"] if self.stack else None

        def grade_test(self, n):
            r = 0.5 if self.stack else 0.0
            return {"test_reward": r, "test_target_success": r, "test_control_kept": 1.0, "control_next_token_kl": 0.01,
                    "test_detail": None, "example_outputs": [{"question": "q", "output": "o"}], "test_target_outputs": []}

    for k, v in dict(ToolError=ToolError, BudgetExhausted=BudgetExhausted, TestItemRefused=TestItemRefused,
                     parse_position=parse_position, Models=Models, Session=FakeSession).items():
        setattr(W, k, v)
    sys.modules["write_tool"] = W
    T = types.ModuleType("tasks")
    T.make_task = lambda ref, items: types.SimpleNamespace(
        description="Answer with one JSON object.", task_id=f"{ref['family']}_ep{ref['episode_seed']}", practice=[],
        default_sentence="Answer with one JSON object.", ep={})
    sys.modules["tasks"] = T


# ---------------------------------------------------------------- child scenarios

def child_session(a):
    root, run_dir = Path(a.root), Path(a.run_dir)
    sys.path.insert(0, str(root / "1.0" / "tools"))
    install_fakes(run_dir)
    import session as S
    if hasattr(S, "_ENC"):
        S._ENC[:] = [None]                                      # no tiktoken download in the test (no network)
    if a.editor in VLLM_EDITORS:                                # editor_server's sample wait is not under test
        S.Session.editor_gpu_hours = lambda self: (0.0, {"patched": True})
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps({
        "run_id": run_dir.name, "experiment": "1.0_B", "arm": "tool", "editor": a.editor, "task": TASK,
        "episode": EPISODE, "seed": SEED, "git_commit": "TEST", "code_hash": "TEST",
        "started_at": "2026-12-01T00:00:00+09:00"}))
    sys.argv = ["session.py", "--run-dir", str(run_dir), "--config", str(root / "1.0/configs/session.yaml"),
                "--server-run", a.server_run, "--pair", "0"] + (["--dry-run"] if a.dry else [])
    rc = S.main()
    print(f"@@RC {rc}", flush=True)
    return 0


def child_spend(a):
    """api_spend's sum and the reservation race (new tree only)"""
    root = Path(a.root)
    sys.path.insert(0, str(root / "1.0" / "tools"))
    import session as S
    runs, led = root / "1.0/runs_sum", root / "1.0/cost/ledger_sum.jsonl"

    def prog(rid, name, obj):
        (runs / rid).mkdir(parents=True, exist_ok=True)
        (runs / rid / name).write_text(json.dumps(obj))
    lines = [{"event": "started", "run_id": "A", "attempt": 1}, {"event": "finished", "run_id": "A", "attempt": 1, "api_usd": 1.0},
             {"event": "started", "run_id": "B", "attempt": 1},
             {"event": "finished", "run_id": "B", "attempt": 1, "api_usd": 0.5, "closed_by": "run.py --reap/--close"},
             {"event": "started", "run_id": "C", "attempt": 1}, {"event": "finished", "run_id": "C", "attempt": 1, "api_usd": 2.0},
             {"event": "started", "run_id": "C", "attempt": 2},
             {"event": "started", "run_id": "D", "attempt": 1}, {"event": "started", "run_id": "D", "attempt": 2},
             {"event": "started", "run_id": "E", "attempt": 1},
             {"event": "finished", "run_id": "F", "api_usd": 99.0}, {"event": "started", "run_id": "G", "attempt": 1,
                                                                    "api_usd": None}]
    led.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
    prog("A", "progress.json", {"api_usd": 7.0})               # finished normally: the ledger line counts, not this
    prog("B", "progress.json", {"api_usd": 0.7})               # reaped: max(0.5, 0.7)
    prog("C", "progress.attempt1.json", {"api_usd": 9.0})      # finished normally: 2.0
    prog("C", "progress.json", {"api_usd": 0.3, "api_usd_reserved": 0.2})
    prog("D", "progress.attempt1.json", {"api_usd": 0.4})      # crashed, never reaped, then resumed
    prog("D", "progress.json", {"api_usd": 0.1})
    prog("E", "progress.json", {"api_usd": 5.0, "api_usd_reserved": 1.0})   # the caller itself
    acfg = {"ledger": "1.0/cost/ledger_sum.jsonl", "runs": "1.0/runs_sum", "spent_elsewhere_usd": 0.25, "cap_usd": 45.0}
    tot, det = S.api_spend(root, acfg, exclude=runs / "E" / "progress.json")
    tot_all, _ = S.api_spend(root, acfg)
    # the race: 44.80 spent; X and Y (both open) each want a 0.15 worst case: only one fits under 45
    runs2 = root / "1.0/runs_race"
    for rid in ("X", "Y"):
        (runs2 / rid).mkdir(parents=True, exist_ok=True)
    (root / "1.0/cost/ledger_race.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"event": "started", "run_id": "Z", "attempt": 1}, {"event": "finished", "run_id": "Z", "attempt": 1, "api_usd": 44.8},
        {"event": "started", "run_id": "X", "attempt": 1}, {"event": "started", "run_id": "Y", "attempt": 1}]) + "\n")
    acfg2 = {"ledger": "1.0/cost/ledger_race.jsonl", "runs": "1.0/runs_race", "spent_elsewhere_usd": 0.0, "cap_usd": 45.0}
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    bar, q = ctx.Barrier(2), ctx.Queue()

    def racer(rid):
        p = S.Progress(runs2 / rid / "progress.json")
        sp = S.ApiSpend(acfg2, PRICES, p, {"stop_spend": None}, root)
        bar.wait()
        try:
            sp.check(0.15, reserve=True)
            q.put((rid, "pass"))
        except S.ApiStop as exc:
            q.put((rid, exc.reason))
    ps = [ctx.Process(target=racer, args=(r,)) for r in ("X", "Y")]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    race = sorted(q.get(timeout=10) for _ in ps)
    print("@@JSON " + json.dumps({"total": tot, "detail": det, "total_without_exclude": tot_all, "race": race}))
    return 0


def child_schedule(a):
    root = Path(a.root).resolve()
    sys.path.insert(0, str(root / "1.0" / "tools"))
    import yaml
    import schedule as Q
    Q.free_mib = lambda uuid: 90000.0
    Q.lock_alive = lambda rid: True
    Q.current_code_hash = lambda: None
    cfg = yaml.safe_load((root / "1.0/configs/schedule.yaml").read_text())
    ns = argparse.Namespace(smoke=False, dry_run=True, follow_pushes=False)
    run_dir = root / "1.0/runs/queue_test"
    run_dir.mkdir(parents=True, exist_ok=True)

    def mk():
        q = Q.Queue(ns, cfg, run_dir, {"git_commit": "G", "code_hash": "H"})
        logs = []
        q.log = logs.append
        return q, logs
    pairs = [{"task": TASK, "k": k, "episode_seed": 10 + k, "episode_id": f"ep{k}", "seed": k} for k in range(2)]
    queue = [Q.spec("1.0_B", "tool", ed, p, smoke=False) for ed in VLLM_EDITORS for p in pairs]
    q, logs = mk()
    for sp in queue:
        q.try_launch(sp)
    for s in q.servers.values():
        d = Q.RUNS / s["run_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "server.json").write_text(json.dumps({"state": "ready"}))
    for sp in queue:
        if sp["state"] == "pending":
            q.try_launch(sp)
    out = {"vllm": {"logs": logs, "servers": q.servers, "reserved": q.reserved,
                    "queue": [{k: sp.get(k) for k in ("run_id", "state", "card", "attempts")} for sp in queue],
                    "caps": {ed: q.session_cap(ed) for ed in VLLM_EDITORS}}}
    if "gpt-5" in q.ecfg["editors"]:
        q2, logs2 = mk()
        sps = [Q.spec("1.0_B", "tool", "gpt-5", p, smoke=False) for p in pairs]
        for sp in sps:
            q2.try_launch(sp)
        out["api"] = {"logs": logs2, "servers": q2.servers, "reserved": q2.reserved,
                      "states": [(sp["state"], sp.get("card")) for sp in sps], "cap": q2.session_cap("gpt-5"),
                      "ready": q2.server_ready("gpt-5"), "is_api": {e: q2.is_api(e) for e in VLLM_EDITORS + ["gpt-5"]}}
    print("@@JSON " + json.dumps(scrub(out)).replace(str(root), "<ROOT>"))
    return 0


# ---------------------------------------------------------------- the driver

class Run:
    def __init__(self, a):
        self.new, self.main_tree, self.work = Path(a.new).resolve(), Path(a.main).resolve(), Path(a.work).resolve()
        if self.work.exists():
            shutil.rmtree(self.work)
        (self.work / "secret").mkdir(parents=True)
        self.keyfile = self.work / "secret" / "openai_key"
        self.keyfile.write_text(f"export OPENAI_API_KEY='{KEY}'\n")
        os.chmod(self.keyfile, 0o600)
        self.stub = Stub()
        self.fails, self.passes, self.outputs = [], [], []

    def check(self, name, cond, detail=""):
        (self.passes if cond else self.fails).append(f"{name}" + ("" if cond else f": {detail}"))

    def prep(self, name, tree):
        dst = self.work / name / ("new" if tree == self.new else "main")
        for rel in ("1.0/tools", "1.0/configs"):
            shutil.copytree(tree / rel, dst / rel, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for rel in ("1.0/ops", "1.0/runs", "1.0/cost"):
            (dst / rel).mkdir(parents=True, exist_ok=True)
        shutil.copy(tree / "1.0/ops/model_params.json", dst / "1.0/ops/model_params.json")
        p = dst / "1.0/configs/editors.yaml"
        t = p.read_text()
        t2 = t.replace("retry_waits_s: [10, 30, 90]", "retry_waits_s: [1, 1, 1]")
        t2 = t2.replace("base_url: https://api.openai.com/v1", f"base_url: http://127.0.0.1:{self.stub.port}/v1")
        assert "retry_waits_s: [1, 1, 1]" in t2 and "api.openai.com" not in t2
        p.write_text(t2)
        return dst

    def child(self, root, mode, editor="gpt-5", server_run="api", run_id="s1", dry=False, key=True):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        env.pop("RUN_PROGRESS", None)
        env.pop("OPENAI_API_KEY_FILE", None)
        if key:
            env["OPENAI_API_KEY_FILE"] = str(self.keyfile)
        rd = root / "1.0/runs" / run_id
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", mode, "--root", str(root), "--run-dir", str(rd),
               "--editor", editor, "--server-run", server_run] + (["--dry"] if dry else [])
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        self.outputs.append(p.stdout + p.stderr)
        return p, rd

    @staticmethod
    def marked(p, tag):
        ln = [x for x in p.stdout.splitlines() if x.startswith(tag)]
        return ln[-1][len(tag):].strip() if ln else None

    def posts(self):
        return [r for r in self.stub.log if r["method"] == "POST" and r["path"] != "/tokenize"]

    # ---- scenarios
    def accounting(self):
        root = self.prep("accounting", self.new)
        oks = [usage(3000, 1500, 0, 1200), usage(3600, 700, 2944, 500), usage(3900, 300, 3456, 250)]
        self.stub.reset([
            (400, {"error": {"message": "Unsupported parameter: 'seed' is not supported with this model.",
                             "type": "invalid_request_error", "param": "seed", "code": "unsupported_parameter"}}),
            (500, {"error": {"message": f"The server had an error (request key {KEY}).", "type": "server_error"}}),
            (429, {"error": {"message": "Rate limit reached for gpt-5.", "type": "requests", "code": "rate_limit_exceeded"}}),
            reply([WRITE], use=oks[0]), reply([INSTALL], use=oks[1]), reply(content="Done.", use=oks[2])])
        p, rd = self.child(root, "session")
        res, prog = jread(rd / "result.json", {}), jread(rd / "progress.json", {})
        posts = self.posts()
        gets = [r for r in self.stub.log if r["method"] == "GET"]
        n = "accounting"
        self.check(n + ": exit 0, status ok, final reply", self.marked(p, "@@RC") == "0" and res.get("status") == "ok"
                   and res.get("end_reason") == "final_reply", (self.marked(p, "@@RC"), res.get("status"),
                                                                res.get("end_reason"), p.stderr[-800:]))
        self.check(n + ": 6 POSTs (400, 500, 429, 3 replies), 1 GET /models/gpt-5", len(posts) == 6 and
                   [g["path"] for g in gets] == ["/v1/models/gpt-5"], (len(posts), [g["path"] for g in gets]))
        self.check(n + ": Bearer key on every request", all(r["auth"] == "Bearer " + KEY for r in posts + gets))
        self.check(n + ": seed sent once, then dropped", "seed" in posts[0]["body"] and
                   all("seed" not in r["body"] for r in posts[1:]))
        bad = [r["body"].keys() for r in posts if "max_tokens" in r["body"] or "temperature" in r["body"]
               or "top_p" in r["body"] or r["body"].get("stream") or r["body"].get("max_completion_tokens") != 8192
               or r["body"].get("reasoning_effort") != "medium" or r["body"].get("model") != "gpt-5"
               or r["body"].get("tool_choice") != "auto"]
        self.check(n + ": bodies: max_completion_tokens 8192, reasoning_effort medium, no max_tokens/temperature/top_p/"
                   "stream", not bad, bad)
        exp = [round(cost(u), 6) for u in oks]
        calls = res.get("editor_calls") or []
        self.check(n + ": api_usd per request", [c.get("api_usd") for c in calls] == exp, ([c.get("api_usd") for c in calls], exp))
        tot = round(sum(cost(u) for u in oks), 6)
        c = res.get("cost") or {}
        self.check(n + ": api_usd total in result.json and progress.json", c.get("api_usd") == tot and
                   prog.get("api_usd") == tot and prog.get("api_usd_reserved") == 0.0 and c.get("api_usd_uncertain") == 0.0,
                   (c.get("api_usd"), prog.get("api_usd"), prog.get("api_usd_reserved"), tot))
        self.check(n + ": tokens in/out/cached/reasoning", (c.get("editor_tokens_in"), c.get("editor_tokens_out"),
                   c.get("editor_tokens_cached_in"), c.get("editor_reasoning_tokens")) == (10500, 2500, 6400, 1950) and
                   (res.get("budget_used") or {}).get("editor_generation_tokens") == 2500 and
                   (prog.get("editor_tokens_in"), prog.get("editor_tokens_out")) == (10500, 2500),
                   (c, prog))
        self.check(n + ": per-request cached/reasoning tokens", [(x.get("cached_tokens"), x.get("reasoning_tokens"))
                   for x in calls] == [(0, 1200), (2944, 500), (3456, 250)], calls)
        self.check(n + ": editor_flops null, gpu_hours_editor 0, params null", c.get("editor_flops") is None and
                   c.get("gpu_hours_editor") == 0.0 and res.get("editor_total_params") is None and
                   res.get("editor_active_params") is None, c)
        ea = res.get("editor_api") or {}
        self.check(n + ": editor_api record", ea.get("requests") == 3 and [d["param"] for d in ea.get("dropped_params", [])]
                   == ["seed"] and ea.get("preflight") == {"id": "gpt-5", "owned_by": "openai"} and
                   ea.get("exploratory") is True and ea.get("in_p1_p3_tests") is False and
                   any("temperature, top_p not sent" in x for x in ea.get("notes", [])), ea)
        self.check(n + ": prompt count scaled after the first reply", [x.get("count_how") for x in calls] ==
                   ["estimate", "estimate_scaled", "estimate_scaled"], [x.get("count_how") for x in calls])
        tr = [json.loads(x) for x in (rd / "transcript.jsonl").read_text().splitlines()]
        att = [a_ for r in tr if r.get("type") == "editor_reply" for a_ in r.get("attempts") or []]
        self.check(n + ": the 500's key echo is redacted in the record", any("[redacted]" in a_["error"] for a_ in att)
                   and not any(KEY in a_["error"] for a_ in att), att)
        msgs = posts[4]["body"]["messages"]
        self.check(n + ": tool call and tool result go back to the API", msgs[-2].get("tool_calls", [{}])[0].get("id") ==
                   "call_0_write_edit" and msgs[-1].get("role") == "tool" and
                   msgs[-1].get("tool_call_id") == "call_0_write_edit", msgs[-2:])
        self.api_first = posts[3]["body"]

    def preflight_cap(self):
        root = self.prep("preflight_cap", self.new)
        (root / "1.0/cost/ledger.jsonl").write_text("\n".join(json.dumps(x) for x in [
            {"event": "started", "run_id": "old1", "attempt": 1}, {"event": "finished", "run_id": "old1", "attempt": 1, "api_usd": 30.0},
            {"event": "started", "run_id": "old2", "attempt": 1}, {"event": "finished", "run_id": "old2", "attempt": 1, "api_usd": 14.8}]) + "\n")
        self.stub.reset([reply(content="never", use=usage(1, 1))])
        p, rd = self.child(root, "session")
        res = jread(rd / "result.json", {})
        ea = res.get("editor_api") or {}
        n = "preflight_cap"
        self.check(n + ": api_budget before the target loads, nothing sent", res.get("status") == "infra_stopped" and
                   res.get("end_reason") == "api_budget" and not self.stub.log and not (rd / "models_loaded").exists()
                   and self.marked(p, "@@RC") == "1", (res.get("status"), res.get("end_reason"), len(self.stub.log),
                                                       p.stderr[-800:]))
        self.check(n + ": infrastructure, not an editor failure, not a budget hit", res.get("failure_category") ==
                   "infrastructure" and res.get("hit_budget_limit") is False and res.get("test_reward") is None and
                   abs((ea.get("stop_spend") or {}).get("total_usd", 0) - 44.8) < 1e-9, (res.get("failure_category"), ea))

    def midway_cap(self):
        root = self.prep("midway_cap", self.new)
        (root / "1.0/cost/ledger.jsonl").write_text("\n".join(json.dumps(x) for x in [
            {"event": "started", "run_id": "old1", "attempt": 1}, {"event": "finished", "run_id": "old1", "attempt": 1, "api_usd": 44.55},
            {"event": "started", "run_id": "other", "attempt": 1}]) + "\n")
        (root / "1.0/runs/other").mkdir(parents=True)
        (root / "1.0/runs/other/progress.json").write_text(json.dumps({"api_usd": 0.05, "api_usd_reserved": 0.0}))
        script = [reply([WRITE], use=usage(3000, 8000, 0, 7000)), reply([INSTALL], use=usage(3100, 8000, 2900, 7000))]
        script += [reply([DEV], use=usage(3200 + 100 * i, 8000, 3000, 7000)) for i in range(20)]
        self.stub.reset(script)
        p, rd = self.child(root, "session")
        res, prog = jread(rd / "result.json", {}), jread(rd / "progress.json", {})
        ea = res.get("editor_api") or {}
        sp = ea.get("stop_spend") or {}
        spent = (res.get("cost") or {}).get("api_usd") or 0
        n = "midway_cap"
        self.check(n + ": a few requests, then api_budget; installed edit graded", res.get("end_reason") == "api_budget"
                   and res.get("status") == "infra_stopped" and res.get("test_reward") == 0.5 and
                   2 <= ea.get("requests", 0) == len(self.posts()) < 20,
                   (res.get("end_reason"), res.get("status"), res.get("test_reward"), ea.get("requests"),
                    len(self.posts()), p.stderr[-800:]))
        self.check(n + ": project total stays under 45; the next worst case would reach it",
                   44.60 + spent < 45 and sp.get("total_usd", 0) + sp.get("request_worst_usd", 0) >= 45 and
                   abs(sp.get("total_usd", 0) - (44.60 + spent)) < 1e-5 and prog.get("api_usd_reserved") == 0.0,
                   (spent, sp, prog.get("api_usd_reserved")))

    def spend_sum(self):
        root = self.prep("spend_sum", self.new)
        p, _ = self.child(root, "spend")
        out = json.loads(self.marked(p, "@@JSON") or "{}")
        n = "spend_sum"
        self.check(n + ": finished + reaped(max) + open(+reserved) + crashed-then-resumed + elsewhere, own excluded",
                   abs(out.get("total", -1) - 4.95) < 1e-9 and abs(out.get("total_without_exclude", -1) - 10.95) < 1e-9,
                   (out, p.stderr[-800:]))
        self.check(n + ": two sessions racing for the last 0.20 USD: exactly one passes",
                   [r[1] for r in out.get("race", [])].count("pass") == 1 and
                   [r[1] for r in out.get("race", [])].count("api_budget") == 1, out.get("race"))

    def key_refused(self):
        root = self.prep("key_refused", self.new)
        self.stub.reset([], models=(401, {"error": {
            "message": "Incorrect API key provided: " + KEY[:12] + "*" * 30 + KEY[-4:] + ". You can find your API key "
                       "at https://platform.openai.com/account/api-keys.", "type": "invalid_request_error",
            "code": "invalid_api_key", "debug": KEY}}))
        p, rd = self.child(root, "session")
        res = jread(rd / "result.json", {})
        err = str(res.get("error"))
        n = "key_refused"
        self.check(n + ": api_config, infra_stopped, nothing loaded, error redacted (partial echo too)",
                   res.get("status") == "infra_stopped" and res.get("end_reason") == "api_config" and "HTTP 401" in err
                   and "[redacted]" in err and KEY[:12] not in err and KEY[-4:] not in err and
                   not (rd / "models_loaded").exists() and not any(k in json.dumps(res) for k in KEY_PARTS),
                   (res.get("status"), res.get("end_reason"), err, p.stderr[-800:]))

    def no_key_env(self):
        root = self.prep("no_key_env", self.new)
        self.stub.reset([])
        p, rd = self.child(root, "session", key=False)
        res = jread(rd / "result.json", {})
        self.check("no_key_env: api_config naming the variable, nothing sent", res.get("end_reason") == "api_config" and
                   "OPENAI_API_KEY_FILE" in str(res.get("error")) and not self.stub.log and
                   res.get("status") == "infra_stopped", (res.get("end_reason"), res.get("error"), p.stderr[-800:]))

    def vllm_same(self):
        n = "vllm_same"
        for ed in VLLM_EDITORS:                                 # dry runs, byte for byte
            outs = {}
            for tree in (self.main_tree, self.new):
                root = self.prep(f"dry_{ed}", tree)
                p, _ = self.child(root, "session", editor=ed, server_run="none", dry=True, key=False)
                outs[tree] = p.stdout
            self.check(f"{n}: --dry-run {ed} byte-identical", outs[self.main_tree] == outs[self.new] and
                       '"editor"' in outs[self.new], (outs[self.main_tree][-400:], outs[self.new][-400:]))
        root = self.prep("dry_gpt-5", self.new)
        p, _ = self.child(root, "session", editor="gpt-5", server_run="api", dry=True)
        txt = p.stdout.split("@@RC")[0]
        plan = json.loads(txt) if txt.strip().startswith("{") else {}
        self.check(n + ": gpt-5 --dry-run shows the API plan without reading the key", (plan.get("api") or {}).get(
            "key_file_env_set") is True and plan["api"].get("cap_usd") == 45.0 and plan["api"].get("project_spend_usd")
            == 0.0, (plan, p.stderr[-800:]))
        script = [reply([WRITE], use=usage(2000, 500)), reply([INSTALL], use=usage(2600, 300)),
                  reply(content="Done.", use=usage(2900, 100))]
        for ed in ("qwen3.5-2b", "gpt-oss-20b"):                # whole fake sessions against a vLLM-style stub
            got = {}
            for tree in (self.main_tree, self.new):
                root = self.prep(f"vllm_{ed}", tree)
                sd = root / "1.0/runs/srv1"
                sd.mkdir(parents=True)
                (sd / "server.json").write_text(json.dumps({"state": "ready", "editor": ed, "port": self.stub.port}))
                self.stub.reset(script)
                p, rd = self.child(root, "session", editor=ed, server_run="srv1", key=False)
                got[tree] = {"rc": self.marked(p, "@@RC"), "requests": [(r["path"], r["body"]) for r in self.stub.log],
                             "auth": [r["auth"] for r in self.stub.log],
                             "result": scrub(jread(rd / "result.json", {})),
                             "transcript": [scrub(json.loads(x)) for x in (rd / "transcript.jsonl").read_text().splitlines()],
                             "progress": scrub(jread(rd / "progress.json", {}))}
                if ed == "qwen3.5-2b" and tree == self.new:
                    self.vllm_first = [b for pth, b in got[tree]["requests"] if pth == "/v1/chat/completions"][0]
            m, w = got[self.main_tree], got[self.new]
            self.check(f"{n}: {ed} session ok in both trees", m["rc"] == w["rc"] == "0" and
                       m["result"].get("status") == "ok", (m["rc"], w["rc"], m["result"].get("status")))
            for k in ("requests", "auth", "result", "transcript", "progress"):
                self.check(f"{n}: {ed} {k} identical in main and new", m[k] == w[k],
                           json.dumps(m[k], ensure_ascii=False)[:300] + " | " + json.dumps(w[k], ensure_ascii=False)[:300])
        # gpt-5 sees what a vLLM editor sees: same tools, tool_choice, user message, system prompt but the model name
        a5, v = getattr(self, "api_first", None), getattr(self, "vllm_first", None)
        if a5 and v:
            sys5 = a5["messages"][0]["content"].replace("You are gpt-5.", "You are Qwen3.5-2B.", 1)
            self.check(n + ": gpt-5 gets the same tools, tool_choice, user message and system prompt (model name aside)",
                       a5["tools"] == v["tools"] and a5["tool_choice"] == v["tool_choice"] and
                       a5["messages"][1] == v["messages"][1] and sys5 == v["messages"][0]["content"] and
                       a5["messages"][0]["content"].startswith("You are gpt-5."),
                       (a5["messages"][0]["content"][:120], v["messages"][0]["content"][:120]))
        else:
            self.check(n + ": gpt-5 vs vLLM request comparison ran", False, "missing first requests")

    def schedule_same(self):
        outs = {}
        for tree in (self.main_tree, self.new):
            root = self.prep("schedule", tree)
            p, _ = self.child(root, "schedule")
            outs[tree] = json.loads(self.marked(p, "@@JSON") or "{}")
            if not outs[tree]:
                self.check("schedule_same: child ran", False, p.stderr[-1500:])
                return
        m, w = outs[self.main_tree], outs[self.new]
        n = "schedule_same"
        self.check(n + ": vLLM editors: same commands, servers, reservations, states, caps", m["vllm"] == w["vllm"] and
                   any("editor_server.py" in x for x in w["vllm"]["logs"]) and
                   any("session.py" in x for x in w["vllm"]["logs"]),
                   json.dumps(m["vllm"])[:400] + " | " + json.dumps(w["vllm"])[:400])
        api = w.get("api") or {}
        launches = [x for x in api.get("logs", []) if x.startswith("DRY ")]
        self.check(n + ": gpt-5 sessions launch with --server-run api, no server, no reservation",
                   len(launches) == 2 and all("--server-run api" in x and "--editor gpt-5" in x and "session.py" in x
                                              for x in launches) and api.get("servers") == {} and
                   api.get("reserved") == {} and all(s == "running" for s, _ in api.get("states", [])) and
                   api.get("ready") is True and api.get("cap") == 2 and
                   api.get("is_api") == {**{e: False for e in VLLM_EDITORS}, "gpt-5": True} and
                   not any("editor_server.py" in x for x in api.get("logs", [])), api)

    def key_scan(self):
        hits = []
        for p in self.work.rglob("*"):
            if p.is_file() and self.work / "secret" not in p.parents:
                data = p.read_bytes()
                hits += [f"{p.relative_to(self.work)}: part {i}" for i, k in enumerate(KEY_PARTS) if k.encode() in data]
        for i, o in enumerate(self.outputs):
            hits += [f"child output {i}: part {j}" for j, k in enumerate(KEY_PARTS) if k in o]
        n_files = sum(1 for p in self.work.rglob("*") if p.is_file())
        self.check(f"key_scan: no key or key part in {n_files} files and {len(self.outputs)} child outputs", not hits, hits[:10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new")
    ap.add_argument("--main")
    ap.add_argument("--work")
    ap.add_argument("--child")
    ap.add_argument("--root")
    ap.add_argument("--run-dir")
    ap.add_argument("--editor")
    ap.add_argument("--server-run")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.child:
        return {"session": child_session, "spend": child_spend, "schedule": child_schedule}[a.child](a)
    if not (a.new and a.main and a.work):
        ap.error("--new, --main and --work are required")
    R = Run(a)
    t0 = time.time()
    for sc in (R.accounting, R.preflight_cap, R.midway_cap, R.spend_sum, R.key_refused, R.no_key_env, R.vllm_same,
               R.schedule_same, R.key_scan):
        try:
            sc()
        except Exception as exc:
            import traceback
            R.check(sc.__name__ + ": ran", False, f"{exc!r}\n{traceback.format_exc()[-1500:]}")
    for x in R.passes:
        print("PASS", x)
    for x in R.fails:
        print("FAIL", x)
    print(f"{len(R.passes)} passed, {len(R.fails)} failed, {time.time() - t0:.0f} s")
    return 1 if R.fails else 0


if __name__ == "__main__":
    sys.exit(main())
