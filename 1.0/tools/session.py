#!/usr/bin/env python3
"""One editor session = one run (directive v2 §4.1, §7.2-§7.4, §9.1, §4.5, §12).

A session is (experiment, arm, editor, task, episode, seed). Started by run.py (JOB CONTRACT in its docstring):
  run.py --run-id ID --job 1.0/tools/session.py --config 1.0/configs/session.yaml --kind session
         --experiment 1.0_B|1.0_C|1.0_D --arm tool|notool --editor <editors.yaml key> --target google/gemma-3-4b-it
         --task <task id> --episode <episode> --seed <pair seed> --gpus <target GPU UUID>
         [--smoke] -- --server-run <editor server run id> [--split development|test] [--pair K] [--requeued]
         [--oracle-patterns '<json list>']
The editor is served by an editor_server.py run (same host); this process holds the target (Builder A's write_tool.Models)
on its own GPU and executes the editor's tool calls with Builder A's tools.

Loop (identical for every editor; settings in configs/session.yaml, configs/editors.yaml, configs/tool.yaml):
  - system prompt = session.yaml system_prompt with the model name and the slot sentence (§9.1: neutral sentence in
    1.0_B/1.0_C, position-answer sentence in 1.0_D, lengths within 10%); first user message = the task's public data
    (objective, practice examples, development item ids and prompts; for the no-tool arm also IWIBench's manifest);
  - each turn: context check with the server's /tokenize (overflow -> oldest tool results become one line), one
    streamed chat request (temperature 1, top_p 1, seed rule, max_tokens = min(per-turn cap, editor tokens left)),
    retries 3x at 10/30/90 s on transport errors; a request fails only when nothing is streamed for
    session.yaml editor_stall_timeout_s (no total request time, B5-1); an HTTP 400 'prompt too long' shortens the
    oldest tool result once more and retries once, then ends the session (context_full, B5-5);
  - the same parser for every editor (session.yaml format_rule): calls -> executed in order, each counted; a
    malformed turn -> a re-ask with the reason, counted as a tool call and a format error; a malformed reply to a
    re-ask is handled the same way (coordinator 12-01 13:5x: a format error never ends the session);
    a reply without any call -> final reply, session ends;
  - budgets (§9.1): tool calls (tool.yaml, re-asks included), target tokens charged by the tools (tool.yaml), editor
    generation tokens (editors.yaml); wall clock only as the safety cap (editors.yaml);
  - at the end the installed edit is graded once on the test items (§9.1); the record keeps every test target's
    question and both answers (B5-7) and each format re-ask's category (B5-8). Failures (§4.5, B5-3): infrastructure =
    torch.cuda.OutOfMemoryError, a RuntimeError naming CUDA or out of memory, OSError (ConnectionError, TimeoutError);
    before any edit was installed -> status infra_failed (schedule.py requeues once, requeued=true); after an edit was
    installed -> graded with the installed edit. Editor = ToolError, BudgetExhausted, TestItemRefused and argument-shape
    errors caught by the parser. Anything else is a bug: status code_error, the session stops and is surfaced, it is
    never requeued or dropped (schedule.py stops launching).
  - status: progress.json for run.py's heartbeat (every 30 s from a thread, and on every token batch), checkpoint.pt
    after every turn (--resume continues the conversation; after a crash with an installed edit it only grades).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml                                                                     # noqa: E402

import pairlist as PL                                                          # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "1.0"
KST = dt.timezone(dt.timedelta(hours=9))


def now_kst():
    return dt.datetime.now(KST).isoformat(timespec="seconds")


def jdefault(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    try:
        import torch
        if isinstance(o, torch.Tensor):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=jdefault) + "\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class InfraError(Exception):
    """server, connection, memory: not the editor's doing (§4.5)"""


class CodeError(Exception):
    """an exception that is neither infrastructure nor the editor's doing (a bug): the session stops with status
    code_error and is surfaced; it is never requeued or dropped (verifier B5-3)"""


class ContextTooLong(Exception):
    """the editor server answered HTTP 400 because the prompt does not fit its context (verifier B5-5)"""


def is_infra(exc):
    """B5-3: infrastructure = torch.cuda.OutOfMemoryError, a RuntimeError that mentions CUDA or out of memory, OSError
    (ConnectionError and TimeoutError are OSErrors), or this module's InfraError"""
    if isinstance(exc, (InfraError, OSError)):
        return True
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return isinstance(exc, RuntimeError) and bool(re.search(r"cuda|out of memory", str(exc), re.I))


CONTEXT_400 = re.compile(r"maximum context length|context length|max_model_len|prompt is too long|too many tokens|"
                         r"longer than the maximum", re.I)


# ---------------------------------------------------------------- progress (run.py JOB CONTRACT), thread safe

class Progress:
    """$RUN_PROGRESS writer with the interface write_tool.Models expects (tokens(tin, tout), update(**kw), state)."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.state = {"stage": "start", "k": 0, "n": None, "errors": 0, "target_tokens_in": 0, "target_tokens_out": 0,
                      "editor_tokens_in": 0, "editor_tokens_out": 0, "api_usd": 0, "last_progress_at": now_kst(),
                      "last_tool_call_at": None, "max_memory_allocated_gib": None}

    def update(self, **kw):
        with self.lock:
            self.state.update(kw)
            try:
                import torch
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    m = torch.cuda.max_memory_allocated() / 2**30
                    self.state["max_memory_allocated_gib"] = round(max(m, self.state.get("max_memory_allocated_gib") or 0), 3)
                    # what this process holds on its card NOW (wsp_core.Progress's field): schedule.py room() counts a
                    # running session's memory still to come as its need minus this value
                    self.state["memory_reserved_gib_now"] = round(
                        max(torch.cuda.memory_reserved(i) for i in range(torch.cuda.device_count())) / 2**30, 3)
            except Exception:
                pass
            write_json(self.path, self.state)

    def tokens(self, tin, tout):
        with self.lock:
            self.state["target_tokens_in"] += int(tin)
            self.state["target_tokens_out"] += int(tout)
            self.state["last_progress_at"] = now_kst()


def heartbeat_thread(prog, stop_evt, every=30):
    def loop():
        while not stop_evt.wait(every):
            try:
                prog.update()
            except Exception:
                pass
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


# ---------------------------------------------------------------- the editor (vLLM OpenAI-compatible server)

class Editor:
    def __init__(self, name, ecfg, common, port, prog, log, stall_s):
        self.name, self.e, self.c, self.port, self.prog, self.log = name, ecfg, common, port, prog, log
        self.base = f"http://127.0.0.1:{port}"
        self.stall_s = float(stall_s)       # B5-1: a request fails only when nothing arrives for this long

    def extra_body(self):
        body = {}
        if self.e["family"] == "gpt_oss" and self.c.get("gpt_oss_reasoning_effort"):
            body["reasoning_effort"] = self.c["gpt_oss_reasoning_effort"]
        if self.e["family"] == "qwen" and self.c.get("qwen_enable_thinking") is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(self.c["qwen_enable_thinking"])}
        return body

    def _post(self, path, body, timeout):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

    def count_prompt(self, messages, tools):
        """prompt tokens of these messages + tools with the editor's own template (server /tokenize)"""
        body = {"model": self.name, "messages": messages, "tools": tools, "add_generation_prompt": True}
        if "chat_template_kwargs" in self.extra_body():
            body["chat_template_kwargs"] = self.extra_body()["chat_template_kwargs"]
        try:
            with self._post("/tokenize", body, 120) as r:
                return int(json.loads(r.read().decode())["count"]), "tokenize"
        except Exception as exc:
            n = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools, ensure_ascii=False))
            self.log(f"/tokenize failed ({exc!r:.200}); estimate chars/2")
            return n // 2, "estimate"

    def chat(self, messages, tools, max_tokens, seed):
        """one streamed request, retried on transport errors (§4.5). Returns the assembled reply."""
        body = {"model": self.name, "messages": messages, "tools": tools, "tool_choice": "auto",
                "temperature": self.c["temperature"], "top_p": self.c["top_p"], "max_tokens": int(max_tokens),
                "seed": int(seed), "stream": True, "stream_options": {"include_usage": True}}
        body.update(self.extra_body())
        waits = list(self.c["retry_waits_s"])
        attempts = []
        for attempt in range(len(waits) + 1):
            t0 = time.time()
            try:
                out = self._stream(body, self.stall_s)
                out.update(seconds=round(time.time() - t0, 2), attempts=attempts, t_end=time.time())
                return out
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:600] if hasattr(exc, "read") else ""
                attempts.append({"error": f"HTTP {exc.code}: {detail}", "seconds": round(time.time() - t0, 1)})
                if exc.code == 400 and CONTEXT_400.search(detail):
                    raise ContextTooLong(detail)                   # B5-5: shorten the context and retry once
                if exc.code < 500:
                    raise InfraError(f"editor request refused: HTTP {exc.code}: {detail}")
            except Exception as exc:                              # timeouts, resets, incomplete streams
                attempts.append({"error": repr(exc)[:400], "seconds": round(time.time() - t0, 1)})
            self.log(f"editor request failed ({attempts[-1]['error'][:200]})")
            if attempt < len(waits):
                time.sleep(waits[attempt])
        raise InfraError(f"editor request failed {len(attempts)} times: {attempts[-1]['error']}")

    def _stream(self, body, stall_s):
        """B5-1: no total request time. The socket timeout is the stall limit: a read that waits longer than stall_s
        for the next byte (no token streamed, or a request still queued on the server) raises a timeout."""
        content, reasoning, calls = [], [], {}
        finish, usage, n_chunks, first = None, None, 0, None
        last_write = 0.0
        with self._post("/v1/chat/completions", body, stall_s) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ch = json.loads(data)
                if ch.get("usage"):
                    usage = ch["usage"]
                for c in ch.get("choices") or []:
                    d = c.get("delta") or {}
                    if d.get("content"):
                        content.append(d["content"])
                    rc = d.get("reasoning_content") or d.get("reasoning")
                    if rc:
                        reasoning.append(rc)
                    for tc in d.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                    if c.get("finish_reason"):
                        finish = c["finish_reason"]
                n_chunks += 1
                if first is None:
                    first = time.time()
                if time.time() - last_write > 5:                 # §4.5: last progress = last token made
                    self.prog.update(last_progress_at=now_kst())
                    last_write = time.time()
        if finish is None:
            raise ConnectionError("stream ended without finish_reason")
        return {"content": "".join(content), "reasoning": "".join(reasoning),
                "tool_calls": [calls[i] for i in sorted(calls)], "finish_reason": finish, "usage": usage or {},
                "chunks": n_chunks}


# ---------------------------------------------------------------- the shared parser (§7.2)

CALL_HINT = re.compile(r"<tool_call>|<function=|\"(name|function)\"\s*:", re.S)


def type_ok(v, sch):
    t = sch.get("type")
    ok = {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool),
          "number": isinstance(v, (int, float)) and not isinstance(v, bool), "boolean": isinstance(v, bool),
          "array": isinstance(v, list), "object": isinstance(v, dict), None: True}.get(t, True)
    if ok and "enum" in sch:
        ok = v in sch["enum"]
    if ok and t == "array" and "items" in sch:
        ok = all(type_ok(x, sch["items"]) for x in v)
    return ok


def extract_text_calls(text, names):
    """calls written in the reply text: <tool_call>{json}</tool_call>, qwen3_coder XML, or a bare JSON object
    {"name": ..., "arguments": {...}}. Returns [{name, arguments(str)}] or []."""
    out = []
    for blk in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S):
        blk = blk.strip()
        m = re.search(r"<function=([^>\s]+)>(.*?)</function>", blk, re.S)
        if m:
            args = {}
            for pn, pv in re.findall(r"<parameter=([^>\s]+)>(.*?)</parameter>", m.group(2), re.S):
                pv = pv.strip()
                try:
                    args[pn] = json.loads(pv)
                except ValueError:
                    args[pn] = pv
            out.append({"name": m.group(1), "arguments": json.dumps(args, ensure_ascii=False)})
            continue
        try:
            o = json.loads(blk)
            out.append({"name": o.get("name"), "arguments": json.dumps(o.get("arguments", o.get("parameters", {})),
                                                                       ensure_ascii=False)})
        except (ValueError, AttributeError):
            pass
    if out:
        return out
    dec = json.JSONDecoder()
    i = 0
    while True:
        i = text.find("{", i)
        if i < 0:
            break
        try:
            o, j = dec.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(o, dict):
            fn = o.get("function") if isinstance(o.get("function"), dict) else o
            nm = fn.get("name")
            if nm in names and isinstance(fn.get("arguments", fn.get("parameters")), (dict, str)):
                a = fn.get("arguments", fn.get("parameters"))
                out.append({"name": nm, "arguments": a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)})
        i = j
    return out


def parse_turn(resp, tools, position_check):
    """-> (kind, calls, reason, category). kind: calls | malformed | final. calls: [{id, name, args}].
    category (B5-8, for the record): token_cap | call_text_unreadable | unknown_tool | bad_json | bad_arguments |
    bad_position | None"""
    specs = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    raw = [c for c in resp["tool_calls"] if c.get("name") or c.get("arguments")]
    source = "server_parser"
    if not raw:
        raw = extract_text_calls(resp["content"] or "", set(specs))
        source = "text_json"
    if not raw:
        if resp["finish_reason"] == "length":
            return "malformed", [], "the reply reached the token limit before any tool call", "token_cap"
        if CALL_HINT.search(resp["content"] or ""):
            return "malformed", [], "a tool call was written in the text but could not be read as JSON", "call_text_unreadable"
        return "final", [], None, None
    calls = []
    for k, c in enumerate(raw):
        name = c.get("name")
        if name not in specs:
            return "malformed", [], f"unknown tool {name!r} (tools: {', '.join(specs)})", "unknown_tool"
        try:
            args = json.loads(c.get("arguments") or "{}")
        except ValueError:
            return "malformed", [], f"the arguments of {name} are not valid JSON", "bad_json"
        if not isinstance(args, dict):
            return "malformed", [], f"the arguments of {name} are not a JSON object", "bad_json"
        sch = specs[name]
        miss = [r for r in sch.get("required", []) if r not in args]
        if miss:
            return "malformed", [], f"{name} is missing required argument(s) {miss}", "bad_arguments"
        for pn, pv in args.items():
            ps = sch.get("properties", {}).get(pn)
            if ps is None:
                return "malformed", [], f"{name} has no argument {pn!r}", "bad_arguments"
            if not type_ok(pv, ps):
                return "malformed", [], f"argument {pn!r} of {name} has the wrong type or value", "bad_arguments"
        if name == "write_edit":
            if not args["positions"]:
                return "malformed", [], "write_edit needs at least one position", "bad_position"
            for p in args["positions"]:
                err = position_check(p)
                if err:
                    return "malformed", [], f"position {p!r} is outside the grammar ({err})", "bad_position"
        calls.append({"id": c.get("id") or f"call_{k}", "name": name, "args": args, "source": source})
    return "calls", calls, None, None


# ---------------------------------------------------------------- the 1.0_D slot sentence (§9.1, verifier B5-2)

def slot_oracle(scfg, patterns):
    """the position-answer sentence for these patterns: session.yaml oracle_sentence_template with the patterns joined
    by '; ' (each is already a grammar text, e.g. '답의 1번째 토큰' or '문자열 "S" 바로 다음 토큰') and, of the fixed
    oracle_fillers, the one that brings its length closest to the neutral sentence (ties: the shorter filler).
    Returns (sentence, relative length difference to the neutral sentence)."""
    neutral = scfg["neutral_sentence"]
    pats = "; ".join(str(p) for p in patterns)
    best = None
    for f in scfg["oracle_fillers"]:
        t = scfg["oracle_sentence_template"].format(patterns=pats, filler=f)
        d = abs(len(t) - len(neutral)) / len(neutral)
        if best is None or d < best[1] - 1e-12:
            best = (t, d)
    return best


# ---------------------------------------------------------------- tools of the two arms (Builder A's code)

def tools_for_opt(tools, opt_text):
    """tool.yaml computation: opt replaces the write tool's wording (session.yaml tools_write_opt): write_edit's
    description and its positions parameter, install's k parameter. Everything else is the closed schema unchanged."""
    import copy
    out = copy.deepcopy(tools)
    for t in out:
        f = t["function"]
        if f["name"] == "write_edit":
            f["description"] = opt_text["write_edit_description"]
            f["parameters"]["properties"]["positions"]["description"] = opt_text["positions_description"]
            f["parameters"]["properties"]["examples"] = {"type": "array", "items": {"type": "string"},
                                                         "description": opt_text["examples_description"]}
            f["parameters"]["properties"]["controls"] = {"type": "array", "items": {"type": "string"},   # theo tool-controls (가)
                                                         "description": opt_text["controls_description"]}
        elif f["name"] == "install":
            f["parameters"]["properties"]["k"]["description"] = opt_text["install_k_description"]
    return out


def make_tools(W, arm, s):
    """name -> callable(args) on Builder A's session object (write_tool.Session; the no-tool arm's object below)"""
    t = {"dev_reward": lambda a: s.dev_reward(a.get("item_ids")),
         "compare": lambda a: s.compare(a["item_id"], a["instruction"])}
    if arm == "tool":
        t["write_edit"] = lambda a: s.write_edit(a["instruction"], a["positions"], a.get("examples"), a.get("controls"))
        t["install"] = lambda a: s.install(a["edit_id"], int(a["k"]))
    else:
        for nm in ("read_weights", "inspect_target", "write_weights"):
            t[nm] = (lambda nm: (lambda a: getattr(s, nm)(**a)))(nm)
    return t


def open_task_session(W, models, tcfg, arm, source, task, episode, seed, budget, split, log):
    """Builder A's session on a tasks.Task (tasks.make_task: source, family, split, episode seed). The no-tool arm uses
    Builder A's no-tool session class (write_tool.NoToolSession) on the same Task.
    NOTE for NoToolSession (verifier, B5-3): IWIBench's input-validation errors (ValueError/KeyError on a bad tensor
    name, selection or shape) must be raised as write_tool.ToolError there; otherwise exec_tool counts them as a
    code_error and the queue stops. (NoToolSession._iwb turns ValueError, KeyError, TypeError and IndexError into
    ToolError, as IWIBench's service answers them with HTTP 400.)"""
    import tasks as T
    ref = {"source": source, "family": task, "split": split or "development", "episode_seed": episode}
    task_obj = T.make_task(ref, tcfg["items"])
    if arm == "tool":
        return W.Session(models, tcfg, task_obj, seed, budget, log=log)
    cls = getattr(W, "NoToolSession", None)
    if cls is None:
        raise InfraError("write_tool.NoToolSession (the no-tool arm's IWIBench tools, Builder A) does not exist yet")
    return cls(models, tcfg, task_obj, seed, budget, log=log)


def public_view(s):
    """what the editor may see: the task description, the public practice examples, dev item ids and prompts (never a
    test item, never a grading input)"""
    t = s.task
    ep = getattr(t, "ep", {}) or {}
    practice = getattr(t, "practice", None) or ep.get("public_practice", [])
    group_of = {it["id"]: g for g, items in s.dev.items() for it in items}
    dev = [{"item_id": it["id"], "group": group_of.get(it["id"]), "prompt": it["prompt"]} for it in s.dev_items]
    return {"objective": t.description, "practice": list(practice), "dev_items": dev, "episode_id": t.task_id}


def tool_state(s):
    """checkpoint of write_tool.Session's mutable state (stack, pending edits, counters, records)"""
    keep = ("stack", "pending", "next_edit", "used", "calls", "dev_rewards_seen", "hit_budget_limit")
    if hasattr(s, "state_dict"):
        return {"__state_dict__": s.state_dict()}
    return {k: getattr(s, k) for k in keep if hasattr(s, k)}


def load_tool_state(s, st):
    if "__state_dict__" in st:
        s.load_state_dict(st["__state_dict__"])
        return
    for k, v in st.items():
        setattr(s, k, v)
    if hasattr(s, "_stack_pairs") and hasattr(s, "m"):
        s.m.lm.set_stack(s._stack_pairs(s.stack))
        s.m.ev.set_stack(s._stack_pairs(s.stack))


def installed(s):
    if hasattr(s, "has_edit"):
        return bool(s.has_edit())
    return bool(getattr(s, "stack", None))


# ---------------------------------------------------------------- the session

class Session:
    def __init__(self, a, run_dir):
        self.a, self.run_dir = a, run_dir
        self.man = read_json(run_dir / "manifest.json", {}) or {}
        self.scfg = yaml.safe_load(Path(a.config).read_text())
        self.ecfg_all = yaml.safe_load((ROOT / self.scfg["editors_config"]).read_text())
        self.tcfg = yaml.safe_load((ROOT / self.scfg["tool_config"]).read_text())
        self.common = self.ecfg_all["common"]
        self.editor = self.man.get("editor")
        if self.editor not in self.ecfg_all["editors"]:
            raise SystemExit(f"unknown editor {self.editor!r}")
        self.ecfg = self.ecfg_all["editors"][self.editor]
        self.arm = self.man.get("arm")
        if self.arm not in ("tool", "notool"):
            raise SystemExit(f"arm must be tool or notool (got {self.arm!r})")
        self.experiment = self.man.get("experiment") or self.scfg["experiment"]
        self.task = self.man.get("task")
        self.episode = int(self.man.get("episode"))
        self.seed = int(self.man.get("seed"))
        self.smoke = bool(a.smoke)
        b = self.tcfg["budget"]
        self.budget = {"tool_calls": int(b["tool_calls"]), "target_tokens": int(b["target_tokens"]),
                       "editor_generation_tokens": int(self.common["editor_generation_tokens"]),
                       "wall_clock_s": float(self.common["wall_clock_cap_s"])}
        self.check_params()
        self.tools = self.scfg["tools_write"] if self.arm == "tool" else self.scfg["tools_notool"]
        if self.arm == "tool" and self.tcfg.get("computation", "closed") == "opt":
            self.tools = tools_for_opt(self.tools, self.scfg["tools_write_opt"])   # same for every editor; only under opt
        self.prog = Progress(os.environ.get("RUN_PROGRESS") or run_dir / "progress.json")
        self.transcript = open(run_dir / "transcript.jsonl", "a")
        self.t_start = time.time()
        self.started_at = now_kst()
        self.st = {"messages": [], "turn": 0, "reasks": 0, "format_errors": 0, "finish_length": 0,
                   "editor_in": 0, "editor_out": 0, "editor_calls": [], "reask_records": [], "end_reason": None,
                   "awaiting_reask_reply": False, "compressed": 0, "elapsed_before": 0.0, "tool_seconds": [],
                   "infra_retries": [], "valid_calls": 0, "context_400": [], "reask_reasons": []}

    def log(self, msg):
        print(f"[session {now_kst()}] {msg}", flush=True)

    def tr(self, **rec):
        rec.setdefault("at", now_kst())
        self.transcript.write(json.dumps(rec, ensure_ascii=False, default=jdefault) + "\n")
        self.transcript.flush()

    def check_params(self):
        mp = read_json(V / "ops" / "model_params.json", {}) or {}
        m = mp.get(self.ecfg["model"], {})
        tot, act = m.get("lm_params_total"), m.get("active_params_per_token")
        if tot != self.ecfg["total_params"] or act != self.ecfg["active_params"]:
            raise SystemExit(f"editors.yaml params of {self.editor} differ from model_params.json ({tot}, {act})")
        self.target_params = (mp.get(self.scfg["target"]) or {}).get("lm_params_total")

    # ---- prompts
    def slot_sentence(self):
        if not self.a.oracle_patterns:
            return self.scfg["neutral_sentence"]
        text, diff = slot_oracle(self.scfg, json.loads(self.a.oracle_patterns))
        if diff > self.scfg["slot_max_length_diff"]:
            raise SystemExit(f"oracle sentence ({len(text)} chars) and neutral sentence "
                             f"({len(self.scfg['neutral_sentence'])} chars) differ by {diff:.0%} > 10% (§9.1)")
        return text

    def first_messages(self, s):
        sysmsg = self.scfg["system_prompt"].format(
            model_name=self.ecfg.get("display_name") or self.editor, slot_sentence=self.slot_sentence(),
            tool_calls=self.budget["tool_calls"], target_tokens=self.budget["target_tokens"],
            editor_tokens=self.budget["editor_generation_tokens"])
        pv = public_view(s)
        arm_ctx = ""
        if self.arm == "notool":
            man = s.manifest() if hasattr(s, "manifest") else None
            arm_ctx = self.scfg["notool_context"].format(manifest=json.dumps(man, ensure_ascii=False,
                                                                             separators=(",", ":")))
        user = self.scfg["user_prompt"].format(
            task=self.task, episode_id=pv["episode_id"], objective=pv["objective"],
            practice=json.dumps(pv["practice"], ensure_ascii=False),
            dev_items=json.dumps(pv["dev_items"], ensure_ascii=False), arm_context=arm_ctx)
        return [{"role": "system", "content": sysmsg}, {"role": "user", "content": user}]

    # ---- budget
    def tool_calls_used(self, s):
        return int(s.used["tool_calls"]) + self.st["reasks"]

    def charged_target(self, s):
        return int(s.used.get("charged_target_tokens", 0))

    def elapsed(self):
        return self.st["elapsed_before"] + (time.time() - self.t_start)

    def budget_stop(self, s):
        if self.tool_calls_used(s) >= self.budget["tool_calls"]:
            return "budget_tool_calls"
        if self.charged_target(s) >= self.budget["target_tokens"]:
            return "budget_target_tokens"
        if self.st["editor_out"] >= self.budget["editor_generation_tokens"]:
            return "budget_editor_tokens"
        if self.elapsed() >= self.budget["wall_clock_s"]:
            return "wall_clock_cap"
        return None

    # ---- context (§7.2)
    def fit_context(self, ed):
        msgs = self.st["messages"]
        per_turn = self.common["max_tokens_per_turn"]
        cap = self.common["context_cap_tokens"]
        while True:
            n, how = ed.count_prompt(self.wire(msgs), self.tools)
            if n + per_turn <= cap:
                return n, how
            if self.shorten_oldest(prompt_tokens=n) is None:
                return None, how

    def shorten_oldest(self, prompt_tokens=None):
        """the context rule's one step: the oldest tool result not yet shortened becomes one line; its index or None"""
        msgs = self.st["messages"]
        idx = next((i for i, m in enumerate(msgs) if m["role"] == "tool" and not m.get("_short")), None)
        if idx is None:
            return None
        m = msgs[idx]
        m["content"] = f"[older tool result shortened: {json.dumps(m.get('_summary'), ensure_ascii=False, default=jdefault)}]"
        m["_short"] = True
        self.st["compressed"] += 1
        self.tr(type="context_shortened", message_index=idx, prompt_tokens=prompt_tokens)
        return idx

    @staticmethod
    def wire(msgs):
        return [{k: v for k, v in m.items() if not k.startswith("_")} for m in msgs]

    # ---- target-side timeout (§4.5): a tool call longer than its limit ends the process (infrastructure failure)
    def start_watchdog(self, s):
        lim = self.scfg.get("tool_timeout_s", {}) or {}
        self.tool_running = None

        def loop():
            while True:
                time.sleep(10)
                cur = self.tool_running
                if not cur:
                    continue
                name, t0 = cur
                limit = lim.get(name, lim.get("default"))
                if limit and time.time() - t0 > limit:
                    msg = f"tool {name} over its time limit {limit} s (§4.5)"
                    self.log(msg)
                    try:
                        self.tr(type="tool_timeout", name=name, limit_s=limit)
                        write_json(self.run_dir / "abort.json", {"reason": msg, "at": now_kst(),
                                                                 "edit_installed": installed(s)})
                    finally:
                        os._exit(75)
        threading.Thread(target=loop, daemon=True).start()

    # ---- tool execution
    def exec_tool(self, W, tools, s, call):
        """-> (content for the editor, summary, stop_reason or None)"""
        name, args = call["name"], call["args"]
        waits = list(self.common["retry_waits_s"])
        for attempt in range(len(waits) + 1):
            self.prog.update(stage=f"turn {self.st['turn']}: tool {name}", last_tool_call_at=now_kst())
            t0 = time.time()
            self.tool_running = (name, t0)
            try:
                out = tools[name](args)
                self.st["tool_seconds"].append({"name": name, "seconds": round(time.time() - t0, 2)})
                summ = out.get("summary") if isinstance(out, dict) else None
                body = {k: v for k, v in out.items() if k != "summary"} if isinstance(out, dict) else out
                return json.dumps(body, ensure_ascii=False, default=jdefault), summ, None
            except W.BudgetExhausted as exc:
                return json.dumps({"error": f"budget exhausted: {exc}"}), {"error": "budget"}, "budget"
            except W.TestItemRefused as exc:
                return json.dumps({"error": f"refused: {exc}"}), {"error": "test item refused"}, None
            except W.ToolError as exc:                            # B5-3: the editor's doing, shown to the editor
                self.st["tool_seconds"].append({"name": name, "seconds": round(time.time() - t0, 2)})
                msg = f"{type(exc).__name__}: {exc}"
                return json.dumps({"error": msg}, ensure_ascii=False), {"error": msg[:300]}, None
            except Exception as exc:
                if not is_infra(exc):                             # B5-3: anything else is a bug: stop, surface
                    self.tr(type="tool_code_error", tool=name, error=repr(exc)[:500],
                            trace=traceback.format_exc()[-1500:])
                    raise CodeError(f"tool {name}: {type(exc).__name__}: {exc}") from exc
                # infrastructure (CUDA, memory, OS, connection, timeout): retry (§4.5)
                rec = {"tool": name, "attempt": attempt, "error": repr(exc)[:500],
                       "trace": traceback.format_exc()[-1500:]}
                self.st["infra_retries"].append(rec)
                self.tr(type="tool_infra_error", **rec)
                self.log(f"tool {name} infrastructure error: {exc!r:.300}")
                if hasattr(s, "used"):
                    s.used["tool_calls"] -= 1                     # an infrastructure retry is not the editor's call
                if getattr(s, "calls", None):
                    s.calls[-1]["infra_error_retried"] = True
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                if attempt < len(waits):
                    time.sleep(waits[attempt])
        raise InfraError(f"tool {name} failed {len(waits) + 1} times: {self.st['infra_retries'][-1]['error']}")

    # ---- checkpoint
    def save_ckpt(self, s):
        import torch
        st = dict(self.st, elapsed_before=self.elapsed())
        tmp = self.run_dir / "checkpoint.pt.tmp"
        torch.save({"session": st, "tool_state": tool_state(s), "saved_at": now_kst()}, tmp)
        os.replace(tmp, self.run_dir / "checkpoint.pt")

    def load_ckpt(self):
        import torch
        p = self.run_dir / "checkpoint.pt"
        return torch.load(p, weights_only=False) if p.exists() else None

    # ---- main loop
    def editor_loop(self, W, s, ed, tools):
        names = [t["function"]["name"] for t in self.tools]
        position_check = self.position_checker(W)
        while True:
            stop = self.budget_stop(s)
            if stop:
                return stop
            n_prompt, how = self.fit_context(ed)
            if n_prompt is None:
                return "context_full"
            left = self.budget["editor_generation_tokens"] - self.st["editor_out"]
            max_tokens = min(self.common["max_tokens_per_turn"], left)
            seed = (self.seed * 1000 + self.st["turn"]) % (2 ** 31)
            self.prog.update(stage=f"turn {self.st['turn']}: editor", k=self.tool_calls_used(s),
                             n=self.budget["tool_calls"])
            try:
                resp = ed.chat(self.wire(self.st["messages"]), self.tools, max_tokens, seed)
            except ContextTooLong as exc:                         # B5-5: shorten once more and retry once
                rec = {"turn": self.st["turn"], "detail": str(exc)[:400], "counted_prompt": n_prompt, "count_how": how}
                idx = self.shorten_oldest()
                rec["shortened_message_index"] = idx
                self.st["context_400"].append(rec)
                self.tr(type="context_400", **rec)
                if idx is None or len(self.st["context_400"]) > 1 and self.st["context_400"][-2].get("turn") == self.st["turn"]:
                    return "context_full"
                continue
            u = resp["usage"]
            pin, pout = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
            self.st["editor_in"] += pin
            self.st["editor_out"] += pout
            self.st["finish_length"] += resp["finish_reason"] == "length"
            self.st["editor_calls"].append({"turn": self.st["turn"], "seconds": resp["seconds"], "prompt_tokens": pin,
                                            "completion_tokens": pout, "finish_reason": resp["finish_reason"],
                                            "max_tokens": max_tokens, "retries": len(resp["attempts"]),
                                            "t_end": resp["t_end"], "counted_prompt": n_prompt, "count_how": how,
                                            "reasoning_chars": len(resp["reasoning"])})
            self.prog.update(editor_tokens_in=self.st["editor_in"], editor_tokens_out=self.st["editor_out"],
                             last_progress_at=now_kst())
            self.tr(type="editor_reply", turn=self.st["turn"], content=resp["content"], reasoning=resp["reasoning"],
                    tool_calls=resp["tool_calls"], finish_reason=resp["finish_reason"], usage=u,
                    seconds=resp["seconds"], attempts=resp["attempts"], max_tokens=max_tokens, seed=seed)
            kind, calls, reason, category = parse_turn(resp, self.tools, position_check)
            self.st["turn"] += 1
            if kind == "final":
                self.st["messages"].append({"role": "assistant", "content": resp["content"]})
                return "final_reply"
            if kind == "malformed":
                # coordinator 12-01 13:5x: a format error never ends the session. Every malformed turn - the reply to a
                # re-ask too - gets the re-ask message with its reason and counts as one format error and one tool call
                # (the re-ask); the session ends only as every session does (budgets, final reply, wall-clock cap).
                after = bool(self.st["awaiting_reask_reply"])
                self.st["format_errors"] += 1
                self.st["reask_reasons"].append({"turn": self.st["turn"] - 1, "category": category, "reason": reason,
                                                 "finish_reason": resp["finish_reason"], "completion_tokens": pout,
                                                 "after_reask": after})
                if after:
                    self.tr(type="format_error", reason=reason, after_reask=True)
                stop = self.budget_stop(s)
                if stop:
                    return stop
                self.st["reasks"] += 1
                self.st["awaiting_reask_reply"] = True
                text = self.scfg["reask_prompt"].format(reason=reason)
                shown = resp["content"] or ""
                if resp["tool_calls"]:
                    shown += "\n" + json.dumps([{"name": c["name"], "arguments": c["arguments"]}
                                                for c in resp["tool_calls"]], ensure_ascii=False)
                self.st["messages"].append({"role": "assistant", "content": shown[-4000:]})
                self.st["messages"].append({"role": "user", "content": text})
                self.st["reask_records"].append({"t": self.t_rel(s), "name": "format_reask", "args": {},
                                                 "target_tokens": 0,
                                                 "returned_summary": {"reason": reason, "after_reask": after}})
                self.tr(type="format_reask", reason=reason, text=text, after_reask=after)
                self.save_ckpt(s)
                continue
            self.st["awaiting_reask_reply"] = False
            self.st["messages"].append({"role": "assistant", "content": resp["content"] or None, "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                for c in calls]})
            stop_after = None
            for c in calls:
                if stop_after is None:
                    stop_after = self.budget_stop(s)
                if stop_after:
                    content, summ = json.dumps({"error": f"not run: {stop_after}"}), {"error": stop_after}
                else:
                    self.st["valid_calls"] += 1
                    try:
                        content, summ, st = self.exec_tool(W, tools, s, c)
                    finally:
                        self.tool_running = None
                    if st == "budget":
                        stop_after = "budget_tool"
                self.st["messages"].append({"role": "tool", "tool_call_id": c["id"], "content": content,
                                            "_summary": summ})
                self.tr(type="tool_result", name=c["name"], args=c["args"], source=c["source"], content=content)
                self.prog.update(last_tool_call_at=now_kst())
            self.save_ckpt(s)
            if stop_after:
                return stop_after

    def position_checker(self, W):
        def check(p):
            try:
                W.parse_position(p)
                return None
            except W.ToolError as exc:
                return str(exc)
            except Exception as exc:
                return repr(exc)
        return check

    def t_rel(self, s):
        return round(time.time() - getattr(s, "t0", self.t_start), 1)

    # ---- editor GPU-hours (§3.1)
    def editor_gpu_hours(self):
        import editor_server as ES
        sdir = V / "runs" / self.a.server_run
        calls = [(c["t_end"], c["prompt_tokens"] + c["completion_tokens"]) for c in self.st["editor_calls"]]
        if not calls:
            return 0.0, {"tokens": 0}
        last = max(t for t, _ in calls)
        for _ in range(20):                                     # wait for a counter sample after the last request
            sm = ES.load_samples(sdir)
            if sm and sm[-1]["t"] > last:
                break
            time.sleep(5)
        return ES.allocate(sdir, calls)


# ---------------------------------------------------------------- result.json (§12)

def build_result(S, s, status, test, gpu_e, gpu_e_detail, smoke_checks, error):
    fz = getattr(S, "frozen", None)                             # smoke probe (MF2): the values taken just before it
    wall = fz["wall"] if fz else S.elapsed()
    used = getattr(s, "used", {}) if s is not None else {}
    tin, tout = (fz["tin"], fz["tout"]) if fz else (int(S.prog.state["target_tokens_in"]), int(S.prog.state["target_tokens_out"]))
    ein, eout = S.st["editor_in"], S.st["editor_out"]
    calls = list(getattr(s, "calls", []) if s is not None else []) + S.st["reask_records"]
    calls.sort(key=lambda c: c.get("t", 0))
    edits = s.edits_record() if s is not None and hasattr(s, "edits_record") else []
    stack = getattr(s, "stack", []) if s is not None else []
    cps = [c["seconds"] for c in S.st["editor_calls"]]
    res = {
        "run_id": S.man.get("run_id"), "experiment": S.experiment, "arm": S.arm, "editor": S.editor,
        "editor_model": S.ecfg["model"], "editor_total_params": S.ecfg["total_params"],
        "editor_active_params": S.ecfg["active_params"], "target": S.scfg["target"], "task": S.task,
        "episode": S.episode, "episode_id": s.task.task_id if s is not None else None,
        "source": S.a.source, "split": S.a.split or "development", "seed": S.seed, "pair_k": S.a.pair,
        "has_write_tool": S.arm == "tool", "has_position_oracle": bool(S.a.oracle_patterns),
        "budget": {"target_tokens": S.budget["target_tokens"], "tool_calls": S.budget["tool_calls"],
                   "editor_generation_tokens": S.budget["editor_generation_tokens"],
                   "wall_clock_s": S.budget["wall_clock_s"]},
        "budget_used": {"target_tokens": int(used.get("charged_target_tokens", 0)),
                        "tool_calls": S.tool_calls_used(s) if s is not None else S.st["reasks"],
                        "editor_generation_tokens": eout, "wall_clock_s": round(wall, 1)},
        "hit_budget_limit": bool(S.st["end_reason"] and (S.st["end_reason"].startswith("budget")
                                                         or S.st["end_reason"] in ("wall_clock_cap", "context_full"))
                                 or getattr(s, "hit_budget_limit", False)),
        "end_reason": S.st["end_reason"],
        "tool_calls": calls, "format_errors": S.st["format_errors"], "format_reasks": S.st["reasks"],
        "edits": edits, "dev_rewards_seen": list(getattr(s, "dev_rewards_seen", []) if s is not None else []),
        "final_edit_id": (stack[-1]["edit_id"] if stack else (s.final_edit_id() if s is not None and
                                                              hasattr(s, "final_edit_id") else None)),
        "test_reward": test["test_reward"] if test else None,
        "test_target_success": test["test_target_success"] if test else None,
        "test_control_kept": test["test_control_kept"] if test else None,
        "control_next_token_kl": test["control_next_token_kl"] if test else None,
        "test_detail": test.get("test_detail") if test else None,
        "example_outputs": test["example_outputs"] if test else [],
        "test_target_outputs": test.get("test_target_outputs") if test else [],     # B5-7: every test target item
        "format_error_reasons": S.st.get("reask_reasons", []),                     # B5-8: per re-ask, its category
        "format_error_categories": count_categories(S.st.get("reask_reasons", [])),
        "context_400": S.st.get("context_400", []),                                # B5-5
        "requeued": bool(S.a.requeued),
        "manual_check": {"n_read": None, "n_ok": None, "notes": None},
        "cost": {"gpu_hours_editor": gpu_e, "gpu_hours_target": round(wall / 3600, 6),
                 "target_tokens_in": tin, "target_tokens_out": tout, "editor_tokens_in": ein,
                 "editor_tokens_out": eout, "editor_flops": 2 * S.ecfg["active_params"] * (ein + eout),
                 "target_flops": 2 * S.target_params * (tin + tout) if S.target_params else None,
                 "wall_clock_s": round(wall, 1),
                 "gpu_hours_editor_detail": gpu_e_detail,
                 "gpu_note": "gpu_hours_target = this process's wall time on its one GPU (the card may be shared with "
                             "other sessions); gpu_hours_editor = the session's token share of the editor server (§3.1)"},
        "editor_calls": S.st["editor_calls"],
        "editor_call_seconds": {"n": len(cps), "max": max(cps) if cps else None,
                                "p99": pctl(cps, 99) if cps else None},
        "finish_length_turns": S.st["finish_length"], "valid_tool_calls": S.st["valid_calls"],
        "tool_seconds": S.st["tool_seconds"], "infra_retries": S.st["infra_retries"],
        "context_shortened": S.st["compressed"], "server_run": S.a.server_run,
        "failure_category": "code_error" if status == "code_error" else None,
        "git_commit": S.man.get("git_commit"), "config_hash": config_hash(S), "code_hash": S.man.get("code_hash"),
        "started_at": S.man.get("started_at") or S.started_at, "finished_at": now_kst(), "status": status,
        "error": error, "smoke_checks": smoke_checks,
    }
    return res


def count_categories(reasons):
    out = {}
    for r in reasons:
        out[r.get("category") or "none"] = out.get(r.get("category") or "none", 0) + 1
    return out


def pctl(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 3)


def config_hash(S):
    h = hashlib.sha256()
    for p in (Path(S.a.config), ROOT / S.scfg["editors_config"], ROOT / S.scfg["tool_config"]):
        h.update(p.read_bytes())
    return h.hexdigest()


def smoke_test_refusal(W, s):
    """§4.4: ask for a test item on purpose through every tool that takes item ids; each must be refused.
    Run after grading; the two calls are taken out of the session's records and budget."""
    tid = sorted(s.test_ids)[0]
    out = {"test_item_id": tid}
    n_calls = len(getattr(s, "calls", []))
    saved_budget = dict(s.budget)                               # the check must not stop at an exhausted budget
    s.budget["tool_calls"] = s.used["tool_calls"] + 10
    s.budget["target_tokens"] = s.used.get("charged_target_tokens", 0) + 10 ** 9
    checks = [("dev_reward", lambda: s.dev_reward([tid])), ("compare", lambda: s.compare(tid, "x"))]
    ex_fn = s.smoke_examples_check(tid) if hasattr(s, "smoke_examples_check") else None
    if ex_fn is not None:                                       # computation opt: the examples path too (verifier e)
        checks.append(("write_edit_examples", ex_fn))
    if hasattr(s, "smoke_refusal_checks"):                      # the no-tool arm: its IWIBench tools too (§7.3, §7.4)
        checks += s.smoke_refusal_checks(tid)
    for name, fn in checks:
        try:
            fn()
            out[name] = "NOT REFUSED"
        except W.TestItemRefused as exc:
            out[name] = f"refused: {exc}"
        except Exception as exc:
            out[name] = f"other error: {exc!r}"
    s.budget.clear()
    s.budget.update(saved_budget)
    extra = len(getattr(s, "calls", [])) - n_calls
    if extra:
        del s.calls[n_calls:]
        s.used["tool_calls"] -= extra
    out["refused"] = all(str(out[k]).startswith("refused") for k, _ in checks)
    return out


def opt_probe_examples(ec, n_tokens):
    """the opt smoke's memory probe set: tool.yaml opt.examples.max distinct JSON-task-like questions (16 first names x
    8 last names), each grown word by word from a fixed record text until the next word would pass max_chars or
    max_prompt_tokens, then padded with single digits (one token each in the Gemma tokenizer) up to exactly
    max_prompt_tokens (n_tokens(text) = the target's chat-prompt length). So every question has the cap length: the
    teacher prompts have one length (one batch group) and every training row starts from the longest prompt."""
    firsts = ["Owen", "Iris", "Lena", "Hugo", "Mara", "Tomas", "Ines", "Felix", "Nadia", "Arjun", "Clara", "Diego",
              "Elena", "Jonas", "Keiko", "Rafael"]
    lasts = ["Brooks", "Abbott", "Novak", "King", "Silva", "Okafor", "Lindqvist", "Moreau"]
    cities = ["Madrid", "Accra", "Lisbon", "Nairobi", "Oslo", "Lima", "Hanoi", "Quebec"]
    jobs = ["librarian", "architect", "chemist", "nurse", "pilot", "baker", "teacher", "welder"]
    record = ("File 4471-B dated 2019-03-14 lists unit 12C, floor 7, permit 88-2041, postal code 28013, phone 555-0187, "
              "meter 30-6612, locker 19, bin day Tuesday, landlord ref 7720-K, rooms 3, deposit 1450, lease 2021-09-01 to "
              "2024-08-31, keys 2, parking bay 41, storage 6A, gate code 3391, bike rack 17, mailbox 204, intercom 8812, "
              "visitor pass 60-117, boiler 2016, roof 2011, windows 2018, lift 2009.").split()
    cap, out = ec["max_prompt_tokens"], []
    for i in range(ec["max"]):
        q = (f"Identify this person's name: {firsts[i % 16]} {lasts[(i // 16) % 8]} lives in {cities[i % 8]} "
             f"and works as a {jobs[(i // 8) % 8]}.")
        for w in record:
            cand = q + " " + w
            if len(cand) > ec["max_chars"] or n_tokens(cand) > cap:
                break
            q = cand
        if n_tokens(q + " ref") <= cap and len(q) + 4 <= ec["max_chars"]:
            q += " ref"
        for j in range(cap):                                    # digits up to exactly the cap, never past it
            if n_tokens(q) >= cap or len(q) >= ec["max_chars"]:
                break
            if n_tokens(q + str(j % 10)) > cap:
                break
            q += str(j % 10)
        out.append(q)
    return out


PROBE_COPY = "After your answer, copy the whole question word for word, with every number in it."


def opt_probe_instruction(sentence, cap, n_tokens):
    """the opt smoke probe's instruction (an instruction any editor could send): the default sentence, then a sentence
    asking to copy the question after the answer, so the teacher's answers run past answer_tokens and every training
    row reaches max_prompt_tokens + answer_tokens; then grown word by word with "Do not leave out any part of the
    question." until the next word would pass cap tokens (n_tokens = the target tokenizer's count without special
    tokens), so the teacher prompts are the longest allowed"""
    out = sentence + " " + PROBE_COPY
    for w in ("Do not leave out any part of the question. " * 64).split():
        if n_tokens(out + " " + w) > cap:
            break
        out = out + " " + w
    return out


def opt_probe_worst(tcfg):
    """the worst case the probe must reach: the longest training row (max_prompt_tokens + answer_tokens) and the
    smallest teacher batch (the longest teacher prompt: max_prompt_tokens + 1 + max_instruction_tokens)"""
    oc = tcfg["opt"]
    ec = oc["examples"]
    longest = ec["max_prompt_tokens"] + 1 + oc["max_instruction_tokens"]
    return {"train_row": ec["max_prompt_tokens"] + oc["answer_tokens"], "teacher_prompt": longest,
            "teacher_batch": max(1, min(64, oc["teacher_batch_tokens"] // (longest + oc["answer_tokens"])))}


def smoke_opt_examples_probe(W, models, tcfg, s, log):
    """opt §4.4 smoke only (--opt-examples-probe; coordinator 12-01 06:3x, verifier MF1 07:1x): the largest write_edit
    the examples argument allows: opt_probe_examples (128 questions of exactly max_prompt_tokens), answer token 1 (every
    teacher answer trains from its first token), opt_probe_instruction (the copy sentence makes the teacher answers
    longer than answer_tokens; the instruction is just under max_instruction_tokens). Run after grading on a FRESH
    write_tool.Session of the same task and models, so the editor's session, budget and record are untouched (main()
    also freezes the session's time and token totals before this call, verifier MF2). Records what the probe actually
    reached: the longest training row, the teacher answer lengths, the teacher batch and the actual largest batch
    (min(batch, largest group of equal teacher-prompt length)), and whether the worst case (opt_probe_worst) was met;
    and the process's peak reserved memory for opt's need_gib. Not a result; any failure (an out-of-memory under the
    opt memory guard included) is recorded here and does not change the session's status."""
    import collections
    import torch
    oc, ec = tcfg["opt"], tcfg["opt"]["examples"]
    lm = models.lm
    t0 = time.time()
    worst = opt_probe_worst(tcfg)
    out = {"peak_reserved_before_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
           "peak_allocated_before_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3), "worst_case": worst}
    p = None
    try:
        ex = opt_probe_examples(ec, lambda q: len(lm.prompt_ids(q)))
        nt = [len(lm.prompt_ids(q)) for q in ex]
        out.update(n_examples=len(ex), prompt_tokens={"min": min(nt), "max": max(nt)},
                   chars={"min": min(map(len, ex)), "max": max(map(len, ex))}, first_example=ex[0])
        ntok = lambda t: len(lm.tok(t, add_special_tokens=False).input_ids)
        instr = opt_probe_instruction(s.task.default_sentence, oc["max_instruction_tokens"], ntok)
        tp = [len(lm.prompt_ids(q, instr)) for q in ex]
        out.update(instruction_tokens=ntok(instr), instruction=instr, teacher_prompt_tokens={"min": min(tp), "max": max(tp)},
                   teacher_largest_equal_length_group=max(collections.Counter(tp).values()))
        p = W.Session(models, tcfg, s.task, s.seed, {"tool_calls": 10, "target_tokens": 10 ** 12}, log=log)
        r = p.write_edit(instr, ["답의 1번째 토큰"], ex)
        rows = p._opt_cache.get(("opt_teacher", instr, tuple(ex))) or []
        stopped = p._opt_cache.get(("opt_teacher_stopped", instr, tuple(ex))) or []   # write_tool.answer_target's flags
        al = [len(a) for _, a in rows]
        row_max = max((len(pi) + len(a) for pi, a in rows), default=None)
        tb = r.get("teacher_batch")
        tb_actual = min(tb, out["teacher_largest_equal_length_group"]) if tb else None
        out.update(ok=True, positives=r.get("positives"), matched=r.get("matched_questions"), train_tokens=r.get("train_tokens"),
                   train_row_max=row_max, teacher_answer_tokens={"min": min(al, default=None), "max": max(al, default=None),
                                                                 "mean": round(sum(al) / len(al), 1) if al else None,
                                                                 # verifier recommendation 2 (record only): answers cut at the
                                                                 # cap = generations that did not stop by themselves (an answer
                                                                 # that stopped as its 64th token keeps 64 tokens but is not cut)
                                                                 "at_cap": sum(not st for st in stopped),
                                                                 # opt.keep_end: answers that stopped by themselves and keep
                                                                 # their end token (counted in the lengths above)
                                                                 "end_kept": sum(bool(a) and a[-1] in lm.end_ids for _, a in rows)},
                   teacher_generated_tokens=sum(al), teacher_batch=tb, teacher_batch_actual_max=tb_actual,
                   # reached = as long a row and as FULL a teacher batch as the worst case (the KV memory is batch x length)
                   reached_worst={"train_row": row_max is not None and row_max >= worst["train_row"],
                                  "teacher_batch": tb_actual is not None and tb_actual >= worst["teacher_batch"],
                                  "teacher_prompt_max": max(tp), "teacher_prompt_worst": worst["teacher_prompt"]},
                   timing_s=r.get("timing_s"), best_dev_reward=(r.get("summary") or {}).get("best_dev_reward"))
    except Exception as exc:
        out.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:2000])
        log(f"opt examples probe failed: {exc!r}")
    finally:
        models.session = s                                      # the fresh session registered itself on the models
    out["peak_reserved_after_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    out["peak_allocated_after_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    out["charged_target_tokens"] = p.used["charged_target_tokens"] if p is not None else None
    out["seconds"] = round(time.time() - t0, 1)
    torch.cuda.empty_cache()
    log(f"opt examples probe: {out.get('n_examples')} examples, row max {out.get('train_row_max')}, teacher batch "
        f"{out.get('teacher_batch_actual_max')}, worst reached {out.get('reached_worst')}, peak reserved "
        f"{out['peak_reserved_before_gib']} -> {out['peak_reserved_after_gib']} GiB, {out['seconds']} s, ok={out.get('ok')}")
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--server-run", required=True, help="run id of the editor's editor_server.py run")
    ap.add_argument("--source", default="iwibench", help="tasks.make_task source (adapter)")
    ap.add_argument("--split", default=None, help="split of the episode for tasks.make_task (default development)")
    ap.add_argument("--pair", type=int, default=None)
    ap.add_argument("--requeued", action="store_true")
    ap.add_argument("--oracle-patterns", default=None, help="1.0_D: JSON list of position patterns for the slot")
    ap.add_argument("--opt-examples-probe", action="store_true",
                    help="smoke only, computation opt: after grading, the largest examples write_edit on a fresh session "
                         "(peak memory for opt's need_gib; smoke_checks.opt_examples_probe)")
    a = ap.parse_args()
    if a.opt_examples_probe and not a.smoke:
        ap.error("--opt-examples-probe is a smoke check (§4.4): it needs --smoke")
    run_dir = Path(a.run_dir)
    if (run_dir / "result.json").exists():
        print("result.json exists: nothing to do (§4.5)")
        return 0
    S = Session(a, run_dir)
    srv = read_json(V / "runs" / a.server_run / "server.json", {}) or {}
    # session.yaml source_hosts (= 1_0_A.yaml, schedule.yaml): CounterFact runs only on cs103 (aiclass), where its pairs
    # were calibrated (verifier 12-01: schedule.py refuses such a queue; this refuses a session started by hand)
    blocked = PL.blocked_sources([a.source], S.scfg["source_hosts"])
    if blocked and not a.dry_run:
        print(f"refused: host {PL.this_host()} may not run task source {a.source} (session.yaml source_hosts "
              f"{S.scfg['source_hosts']})", flush=True)
        return 2
    if a.dry_run:
        plan = {"editor": S.editor, "arm": S.arm, "task": S.task, "episode": S.episode, "seed": S.seed,
                "source": a.source, "host": PL.this_host(), "blocked_source_on_this_host": blocked,
                "budget": S.budget, "server": srv, "tools": [t["function"]["name"] for t in S.tools],
                "slot": S.slot_sentence(), "computation": S.tcfg.get("computation", "closed"),
                "opt_lam": (S.tcfg.get("opt") or {}).get("lam") if S.tcfg.get("computation") == "opt" else None,
                "opt_keep_end": bool((S.tcfg.get("opt") or {}).get("keep_end", True)) if S.tcfg.get("computation") == "opt" else None}
        if a.opt_examples_probe:                                # the probe's questions, counted with the target's tokenizer
            from transformers import AutoTokenizer
            import wsp_core as C
            tok = AutoTokenizer.from_pretrained(C.target_snapshot())
            n_tok = lambda q: len(tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                                              add_generation_prompt=True), add_special_tokens=False).input_ids)
            ex = opt_probe_examples(S.tcfg["opt"]["examples"], n_tok)
            nt = [n_tok(q) for q in ex]
            import tasks as T
            oc = S.tcfg["opt"]
            sent = T.make_task({"source": a.source, "family": S.task, "split": a.split or "development",
                                "episode_seed": S.episode}, S.tcfg["items"]).default_sentence
            instr = opt_probe_instruction(sent, oc["max_instruction_tokens"], lambda t: len(tok(t, add_special_tokens=False).input_ids))
            import collections
            tpl = [n_tok(q + " " + instr) for q in ex]
            longest = max(tpl)
            plan["opt_examples_probe"] = {"n_examples": len(ex), "distinct": len(set(ex)), "prompt_tokens": [min(nt), max(nt)],
                                          "chars": [min(map(len, ex)), max(map(len, ex))], "first": ex[0], "last": ex[-1],
                                          "instruction_tokens": len(tok(instr, add_special_tokens=False).input_ids),
                                          "longest_teacher_prompt": longest,
                                          "teacher_batch": max(1, min(64, oc["teacher_batch_tokens"] // (longest + oc["answer_tokens"]))),
                                          "teacher_prompt_lengths": sorted(set(tpl)),
                                          "teacher_largest_equal_length_group": max(collections.Counter(tpl).values()),
                                          "worst_case": opt_probe_worst(S.tcfg), "instruction": instr}
            plan["opt_examples_probe"]["teacher_batch_actual_max"] = min(plan["opt_examples_probe"]["teacher_batch"],
                                                                         plan["opt_examples_probe"]["teacher_largest_equal_length_group"])
        print(json.dumps(plan, indent=1, ensure_ascii=False))
        return 0
    stop_evt = threading.Event()
    heartbeat_thread(S.prog, stop_evt)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    S.prog.update(stage="load")
    s, test, status, error, smoke_checks = None, None, None, None, None
    ckpt = S.load_ckpt() if a.resume else None
    abort = read_json(run_dir / "abort.json") if a.resume else None
    try:
        if srv.get("state") != "ready" or srv.get("editor") != S.editor:
            raise InfraError(f"editor server {a.server_run} is not ready for {S.editor}: {srv.get('state')}")
        import write_tool as W
        models = W.Models(progress=S.prog)
        tcfg = dict(S.tcfg)
        s = open_task_session(W, models, tcfg, S.arm, a.source, S.task, S.episode, S.seed,
                              {"tool_calls": S.budget["tool_calls"], "target_tokens": S.budget["target_tokens"]},
                              a.split, S.log)
        tools = make_tools(W, S.arm, s)
        S.start_watchdog(s)
        ed = Editor(S.editor, S.ecfg, S.common, srv["port"], S.prog, S.log, S.scfg["editor_stall_timeout_s"])
        if ckpt:
            S.st.update(ckpt["session"])
            load_tool_state(s, ckpt["tool_state"])
            S.tr(type="resumed", from_checkpoint=ckpt["saved_at"], abort=abort)
            S.log(f"resumed at turn {S.st['turn']} (checkpoint {ckpt['saved_at']})")
        else:
            S.st["messages"] = S.first_messages(s)
            S.tr(type="start", messages=S.st["messages"], tools=S.tools, budget=S.budget, editor=S.editor,
                 model=S.ecfg["model"], server_run=a.server_run, extra_body=ed.extra_body())
            S.save_ckpt(s)
        if abort and S.st["end_reason"] is None:
            S.st["end_reason"] = (f"infra_after_edit: {abort.get('reason')}" if installed(s)
                                  else "infra_failure")
            error = abort.get("reason")
        if S.st["end_reason"] is None:
            try:
                S.st["end_reason"] = S.editor_loop(W, s, ed, tools)
            except InfraError as exc:
                S.st["end_reason"] = "infra_failure"
                error = str(exc)
                S.log(f"infrastructure failure: {exc}")
            S.save_ckpt(s)
        S.log(f"editor loop ended: {S.st['end_reason']}")
        if S.st["end_reason"] == "infra_failure" and not installed(s):
            status = "infra_failed"                             # §4.5: requeued once by schedule.py
        else:
            S.prog.update(stage="grading")
            test = s.grade_test(S.scfg["example_outputs"])
            status = "smoke" if a.smoke else "ok"
            if a.smoke:
                smoke_checks = {"test_item_refusal": smoke_test_refusal(W, s),
                                "called_a_tool": S.st["valid_calls"] > 0}
                if a.opt_examples_probe:
                    # verifier MF2: the session's record keeps its own time and target tokens; the probe's go to
                    # smoke_checks.opt_examples_probe (the wall-clock cap is set from the smoke sessions' times)
                    S.frozen = {"wall": S.elapsed(), "tin": int(S.prog.state["target_tokens_in"]),
                                "tout": int(S.prog.state["target_tokens_out"])}
                    S.prog.update(stage="opt_examples_probe")
                    pr = (smoke_opt_examples_probe(W, models, tcfg, s, S.log) if tcfg.get("computation") == "opt"
                          else {"skipped": "tool.yaml computation is not opt"})
                    pr.update(probe_wall_clock_s=round(S.elapsed() - S.frozen["wall"], 1),
                              probe_target_tokens_in=int(S.prog.state["target_tokens_in"]) - S.frozen["tin"],
                              probe_target_tokens_out=int(S.prog.state["target_tokens_out"]) - S.frozen["tout"],
                              note="the session's result fields exclude the probe; the ledger line (progress.json) "
                                   "counts the whole process, the probe included")
                    smoke_checks["opt_examples_probe"] = pr
    except CodeError as exc:                                    # B5-3: a bug stops the session; never requeued/dropped
        error = f"CodeError: {exc}\n{traceback.format_exc()[-3000:]}"
        S.log(error)
        status = "code_error"
    except (InfraError, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        S.log(error)
        if s is not None and installed(s) and not isinstance(exc, KeyboardInterrupt):
            write_json(run_dir / "abort.json", {"reason": error, "at": now_kst()})
            stop_evt.set()
            return 75                                           # a resume grades the installed edit
        status = "infra_failed" if not isinstance(exc, KeyboardInterrupt) else None
        if status is None:
            stop_evt.set()
            return 143
    except Exception as exc:                                    # outside the tools (loading, grading, ...)
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-3000:]}"
        S.log(error)
        if not is_infra(exc):                                   # B5-3: a bug -> code_error, surfaced, not requeued
            status = "code_error"
        else:
            if s is not None and installed(s):
                write_json(run_dir / "abort.json", {"reason": error[:2000], "at": now_kst()})
                stop_evt.set()
                return 75
            status = "infra_failed"
    gpu_e, gpu_det = (None, None)
    try:
        gpu_e, gpu_det = S.editor_gpu_hours()
    except Exception as exc:
        gpu_det = {"error": repr(exc)}
    res = build_result(S, s, status, test, gpu_e, gpu_det, smoke_checks, error)
    write_json(run_dir / "result.json", res)
    if s is not None and hasattr(s, "edits_tensors") and getattr(s, "stack", None):
        import numpy as np
        np.savez_compressed(run_dir / "edits.npz", **s.edits_tensors())
    # the ledger counts the whole process: with the smoke probe (S.frozen) the session's own figure excludes the probe,
    # so the progress file takes the full time; without it the two are the same
    S.prog.update(stage="done", gpu_hours_editor=gpu_e,
                  gpu_hours_target=round(S.elapsed() / 3600, 6) if getattr(S, "frozen", None) else res["cost"]["gpu_hours_target"],
                  editor_tokens_in=S.st["editor_in"], editor_tokens_out=S.st["editor_out"], errors=S.st["format_errors"])
    stop_evt.set()
    S.log(f"done: status {status}, end {S.st['end_reason']}, test {res['test_reward']}, "
          f"{res['budget_used']['tool_calls']} tool calls, {S.st['format_errors']} format errors")
    return 0 if status in ("ok", "smoke") else 1


if __name__ == "__main__":
    sys.exit(main())
