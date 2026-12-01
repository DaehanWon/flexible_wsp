#!/usr/bin/env python3
"""CPU test (no model, no GPU, no editor server) of the format-error rule in session.Session.editor_loop
(coordinator 12-01 13:5x): a malformed turn - also the reply to a re-ask - never ends the session; each one gets the
re-ask message and counts as one tool call (the re-ask) and one format error; the session ends only by the budgets, a
final reply or the wall-clock cap. The real session.Session (configs, parser, budgets, records, build_result) runs on a
temporary run folder with a scripted stub editor (fixed replies in order) and a stub tool session for each arm.
Checks: (a) two format errors (unreadable call text, then a position outside the grammar / an unknown tool, then bad
JSON) and then valid calls: the edit is installed and the session ends by its final reply; (b) an editor that is always
wrong ends at the tool-call budget; mixed with valid calls the re-asks and the calls share that budget; (c) format_errors,
re-asks, re-ask records, their categories and the tool-call count in result.json agree.
Run on cs103 with CUDA_VISIBLE_DEVICES= : python 1.0/tools/test_format_rule.py   (OK / BAD lines; exit 1 on any BAD)"""
import argparse
import json
import sys
import tempfile
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session as SESS                                                         # noqa: E402
import write_tool as W                                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BAD = []


def check(cond, msg):
    print(("OK  " if cond else "BAD ") + msg, flush=True)
    if not cond:
        BAD.append(msg)


class StubTools:
    """the interface session.py uses of write_tool.Session / NoToolSession, with Session._call's budget rule"""

    def __init__(self, budget):
        self.budget = dict(budget)
        self.used = {"tool_calls": 0, "charged_target_tokens": 0, "target_tokens_in": 0, "target_tokens_out": 0}
        self.calls, self.stack, self.pending, self.dev_rewards_seen = [], [], {}, []
        self.hit_budget_limit, self.next_edit, self.t0 = False, 0, time.time()
        self.task = types.SimpleNamespace(task_id="stub/episode")

    def _call(self, name, args, fn):
        if self.used["tool_calls"] >= self.budget["tool_calls"]:
            self.hit_budget_limit = True
            raise W.BudgetExhausted(f"budget used: {self.used}")
        self.used["tool_calls"] += 1
        out = fn()
        self.calls.append({"t": round(time.time() - self.t0, 1), "name": name, "args": args, "target_tokens": 0,
                           "returned_summary": out.get("summary")})
        return out

    # the tool arm
    def write_edit(self, instruction, positions, examples=None, controls=None):   # controls: merged 1.0_B-tool-controls
        def f():
            eid = f"e{self.next_edit}"
            self.next_edit += 1
            self.pending[eid] = {"instruction": instruction, "positions": positions}
            return {"edit_id": eid, "summary": {"edit_id": eid}}
        return self._call("write_edit", {"instruction": instruction, "positions": positions}, f)

    def install(self, edit_id, k):
        def f():
            if edit_id not in self.pending:
                raise W.ToolError(f"unknown edit {edit_id}")
            self.stack.append({"edit_id": edit_id, "k": k, **self.pending.pop(edit_id)})
            return {"summary": {"installed": edit_id, "k": k}}
        return self._call("install", {"edit_id": edit_id, "k": k}, f)

    # both arms
    def dev_reward(self, item_ids=None):
        return self._call("dev_reward", {"item_ids": item_ids}, lambda: {"dev_reward": 0.0, "summary": {"dev_reward": 0.0}})

    def compare(self, item_id, instruction):
        return self._call("compare", {"item_id": item_id, "instruction": instruction}, lambda: {"summary": {}})

    # the no-tool arm
    def read_weights(self, **a):
        return self._call("read_weights", a, lambda: {"result": {}, "summary": {}})

    def inspect_target(self, **a):
        return self._call("inspect_target", a, lambda: {"result": {}, "summary": {}})

    def write_weights(self, **a):
        def f():
            self.stack.append({"edit_id": f"w{self.next_edit}", "k": None})
            self.next_edit += 1
            return {"result": {"revision": len(self.stack)}, "summary": {}}
        return self._call("write_weights", a, f)

    def edits_record(self):
        return [{"edit_id": s["edit_id"], "k": s["k"]} for s in self.stack]


class StubEditor:
    """replies in order; the last one repeats. Keeps the last message of every request (what the editor was shown)."""

    def __init__(self, replies):
        self.replies, self.i, self.seen = list(replies), 0, []

    def count_prompt(self, messages, tools):
        return 1000, "tokenize"

    def chat(self, messages, tools, max_tokens, seed):
        self.seen.append(messages[-1])
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        tc = r.get("tool_calls", [])
        return {"content": r.get("content", ""), "reasoning": "", "tool_calls": tc,
                "finish_reason": r.get("finish", "tool_calls" if tc else "stop"),
                "usage": {"prompt_tokens": 1000, "completion_tokens": 50}, "seconds": 0.1, "attempts": [], "t_end": time.time()}


def call(name, args, i=0, raw=None):
    return {"tool_calls": [{"id": f"c{i}", "name": name, "arguments": raw if raw is not None else json.dumps(args, ensure_ascii=False)}]}


BAD_TEXT = {"content": '<tool_call>{"name": "write_edit", "arguments": {"instruction": "x", positions: [</tool_call>'}
BAD_POS = call("write_edit", {"instruction": "Answer in JSON.", "positions": ["output: jawaban"]})
GOOD_WRITE = call("write_edit", {"instruction": "Answer in JSON.", "positions": ["답의 1번째 토큰"]})
GOOD_INSTALL = call("install", {"edit_id": "e0", "k": 0})
FINAL = {"content": "I am done."}


def run(arm, replies, tmp):
    rd = Path(tmp) / f"rd_{arm}_{len(list(Path(tmp).iterdir()))}"
    rd.mkdir()
    (rd / "manifest.json").write_text(json.dumps({"run_id": rd.name, "experiment": "1.0_B" if arm == "tool" else "1.0_C",
                                                  "editor": "qwen3.5-0.8b", "arm": arm, "task": "structured_response_default",
                                                  "episode": 0, "seed": 0}))
    a = argparse.Namespace(config=str(ROOT / "1.0" / "configs" / "session.yaml"), smoke=True, resume=False, dry_run=False,
                           server_run="none", source="iwibench", split=None, pair=None, requeued=False, oracle_patterns=None,
                           opt_examples_probe=False)
    S = SESS.Session(a, rd)
    s = StubTools({"tool_calls": S.budget["tool_calls"], "target_tokens": S.budget["target_tokens"]})
    tools = SESS.make_tools(W, arm, s)
    ed = StubEditor(replies)
    S.st["messages"] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "start"}]
    S.st["end_reason"] = S.editor_loop(W, s, ed, tools)
    res = SESS.build_result(S, s, "smoke", None, None, None, None, None)
    json.dumps(res, default=SESS.jdefault)
    return S, s, ed, res


def counts_agree(S, s, res, label):
    n_reask = S.st["reasks"]
    check(res["format_errors"] == S.st["format_errors"] == len(S.st["reask_reasons"]) and res["format_reasks"] == n_reask
          and len(S.st["reask_records"]) == n_reask and all(r["name"] == "format_reask" for r in S.st["reask_records"])
          and res["budget_used"]["tool_calls"] == s.used["tool_calls"] + n_reask == len(res["tool_calls"]),
          f"{label}: format_errors {res['format_errors']}, re-asks {n_reask}, tool calls {res['budget_used']['tool_calls']} "
          f"= {s.used['tool_calls']} executed + {n_reask} re-asks = {len(res['tool_calls'])} records")


def main():
    budget = None
    with tempfile.TemporaryDirectory() as tmp:
        # (a) tool arm: unreadable call text, then a position outside the grammar (the reply to the re-ask), then valid
        S, s, ed, res = run("tool", [BAD_TEXT, BAD_POS, GOOD_WRITE, GOOD_INSTALL, FINAL], tmp)
        budget = S.budget["tool_calls"]
        rr = S.st["reask_reasons"]
        check(res["end_reason"] == "final_reply" and SESS.installed(s) and s.stack[0]["edit_id"] == "e0",
              f"(a) tool arm: two format errors, then write_edit + install: edit installed, end {res['end_reason']}")
        check([r["category"] for r in rr] == ["call_text_unreadable", "bad_position"] and [r["after_reask"] for r in rr] == [False, True],
              f"(a) categories {[r['category'] for r in rr]}, after_reask {[r['after_reask'] for r in rr]}")
        check(ed.seen[2]["role"] == "user" and "outside the grammar" in ed.seen[2]["content"]
              and ed.seen[2]["content"].startswith("Your last reply could not be used:"),
              "(a) the failed reply to the re-ask got the re-ask message with its reason (the session went on)")
        check(res["format_errors"] == 2 and res["format_reasks"] == 2 and res["budget_used"]["tool_calls"] == 4
              and not res["hit_budget_limit"], "(a) 2 format errors, 2 re-asks, 4 tool calls (2 re-asks + write_edit + install)")
        counts_agree(S, s, res, "(c) tool arm")
        # (a') no-tool arm: an unknown tool, then arguments that are not a JSON object, then a valid write
        S, s, ed, res = run("notool", [call("write_edit", {"instruction": "x", "positions": ["답의 1번째 토큰"]}),
                                       call("write_weights", None, raw="[1, 2]"),
                                       call("write_weights", {"tensor": "t", "operation": "add", "value": {"values": 1.0}}),
                                       FINAL], tmp)
        rr = S.st["reask_reasons"]
        check(res["end_reason"] == "final_reply" and SESS.installed(s) and [r["category"] for r in rr] == ["unknown_tool", "bad_json"]
              and res["format_errors"] == 2 and res["budget_used"]["tool_calls"] == 3,
              f"(a') no-tool arm: unknown tool, bad JSON, then write_weights installed; {[r['category'] for r in rr]}, "
              f"end {res['end_reason']}")
        counts_agree(S, s, res, "(c) no-tool arm")
        # (b) always wrong: the tool-call budget ends the session (no format_errors end any more)
        for arm, bad in (("tool", [BAD_POS, BAD_TEXT]), ("notool", [call("nope", {})])):
            replies = bad * budget * 2
            S, s, ed, res = run(arm, replies, tmp)
            check(res["end_reason"] == "budget_tool_calls" and res["format_errors"] == budget and res["format_reasks"] == budget
                  and ed.i == budget and res["hit_budget_limit"] and not SESS.installed(s),
                  f"(b) {arm} arm always wrong: ends {res['end_reason']} after {ed.i} replies, {res['format_errors']} format "
                  f"errors = the {budget}-call budget")
            counts_agree(S, s, res, f"(c) {arm} arm always wrong")
        # (b') wrong and valid calls alternate: re-asks and calls share the budget
        S, s, ed, res = run("tool", [x for _ in range(budget) for x in (BAD_POS, call("dev_reward", {}))], tmp)
        check(res["end_reason"] == "budget_tool_calls" and res["format_errors"] == budget // 2 and s.used["tool_calls"] == budget // 2
              and res["budget_used"]["tool_calls"] == budget,
              f"(b') alternating: {res['format_errors']} re-asks + {s.used['tool_calls']} calls = {res['budget_used']['tool_calls']}, "
              f"end {res['end_reason']}")
        counts_agree(S, s, res, "(c) alternating")
        # a final reply is still the editor's way to end, also right after a re-ask
        S, s, ed, res = run("tool", [BAD_POS, FINAL], tmp)
        check(res["end_reason"] == "final_reply" and res["format_errors"] == 1 and res["budget_used"]["tool_calls"] == 1,
              "a final reply after a re-ask ends the session (1 format error, 1 re-ask)")
    print(f"\n{len(BAD)} BAD")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())
