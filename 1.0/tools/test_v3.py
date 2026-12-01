#!/usr/bin/env python3
"""CPU test (no model, no GPU) of tool v3 (1.0_E, 12-01 17:xx), each switch off = exactly as before:
 1. write_tool.parse_position in "ko" (default): the Korean forms only, as before (the English ones still refused).
 2. In "ko+en": 'answer token i', 'answer_token', 'first answer token', 'after S', 'token after "S"' map to the same kinds;
    junk ('model: who is a citizen of', '第一个token') is still refused, with the English forms in the message.
 3. session.lenient_write_args: positions missing / empty -> ["답의 1번째 토큰"]; positions as one string -> list;
    examples as objects or as one multi-line string -> list of strings; untouched otherwise.
 4. session.parse_turn with lenient=False is unchanged (a missing positions argument is still bad_arguments), and with
    lenient=True the same call is accepted and records what was changed.
 5. Session._prefix_aug / _aug_sig: without prefix_aug the list and the cache key are unchanged; with copies 1 every
    question gets one sentence in front, seeded (same call -> same list), and a prefixed question over the token cap is
    left out.
Run: python3 1.0/tools/test_v3.py"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import write_tool as W                                                         # noqa: E402
import session as SS                                                           # noqa: E402

fails = []


def check(name, got, want):
    ok = got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}, want {want!r}"))
    if not ok:
        fails.append(name)


def refused(p):
    try:
        W.parse_position(p)
        return False
    except W.ToolError:
        return True


# 1
W.set_grammar("ko")
check("1 ko answer", W.parse_position("답의 2번째 토큰"), {"kind": "answer_token", "i": 2})
check("1 ko string", W.parse_position('문자열 "a b" 바로 다음 토큰'), {"kind": "after_string", "s": "a b"})
check("1 ko keeps single quotes", W.parse_position("문자열 'ab' 바로 다음 토큰"), {"kind": "after_string", "s": "'ab'"})
check("1 ko refuses English", refused("answer token 1"), True)
# 2
W.set_grammar("ko+en")
for p, want in [("answer token 1", {"kind": "answer_token", "i": 1}), ("Answer token 3", {"kind": "answer_token", "i": 3}),
                ("answer_token", {"kind": "answer_token", "i": 1}), ("answer_token_2", {"kind": "answer_token", "i": 2}),
                ("first answer token", {"kind": "answer_token", "i": 1}),
                ("the 2nd token of the answer", {"kind": "answer_token", "i": 2}),
                ('after "is"', {"kind": "after_string", "s": "is"}), ("token after 'in'", {"kind": "after_string", "s": "in"}),
                ("after :", {"kind": "after_string", "s": ":"}), ("답의 1번째 토큰", {"kind": "answer_token", "i": 1})]:
    check(f"2 en {p!r}", W.parse_position(p), want)
for p in ["model: who is a citizen of", "第一个token", "answer token 9", "after this is far too long"]:
    check(f"2 en refuses {p!r}", refused(p), True)
try:
    W.parse_position("model: x")
except W.ToolError as e:
    check("2 message names the English forms", "answer token i" in str(e), True)
W.set_grammar("ko")
# 3
a, f = SS.lenient_write_args({"instruction": "x"})
check("3 default positions", (a["positions"], f), (["답의 1번째 토큰"], ["positions default"]))
a, f = SS.lenient_write_args({"instruction": "x", "positions": "after is"})
check("3 one string", a["positions"], ["after is"])
a, f = SS.lenient_write_args({"instruction": "x", "positions": ["답의 1번째 토큰"],
                              "examples": [{"question": "q1"}, {"text": "q2"}, "q3"]})
check("3 examples objects", (a["examples"], f), (["q1", "q2", "q3"], ["examples coerced"]))
a, f = SS.lenient_write_args({"instruction": "x", "positions": ["답의 1번째 토큰"], "examples": "q1\n\nq2\n"})
check("3 examples lines", a["examples"], ["q1", "q2"])
a, f = SS.lenient_write_args({"instruction": "x", "positions": ["답의 1번째 토큰"], "examples": ["q1", "q2"]})
check("3 untouched", f, [])
a, f = SS.lenient_write_args({"instruction": "x", "positions": ["답의 1번째 토큰"], "examples": [{"other": 1}]})
check("3 unusable objects left for the schema check", a["examples"], [{"other": 1}])
# 4
tools = [{"function": {"name": "write_edit", "parameters": {"type": "object", "required": ["instruction", "positions"],
                       "properties": {"instruction": {"type": "string"}, "positions": {"type": "array", "items": {"type": "string"}},
                                      "examples": {"type": "array", "items": {"type": "string"}}}}}}]
resp = {"tool_calls": [{"name": "write_edit", "arguments": json.dumps({"instruction": "x", "examples": [{"question": "q"}]})}],
        "content": "", "finish_reason": "tool_calls"}
chk = lambda p: None if not refused(p) else "bad"
k, c, r, cat = SS.parse_turn(resp, tools, chk)
check("4 strict: still bad_arguments", (k, cat), ("malformed", "bad_arguments"))
k, c, r, cat = SS.parse_turn(resp, tools, chk, lenient=True)
check("4 lenient: accepted", (k, c[0]["args"]["positions"], c[0]["args"]["examples"], c[0]["lenient"]),
      ("calls", ["답의 1번째 토큰"], ["q"], ["positions default", "examples coerced"]))
# 5
lm = SimpleNamespace(prompt_ids=lambda q: list(range(len(q.split()) + 5)))
cfg = {"opt": {"examples": {"max_prompt_tokens": 20}}}
fake = SimpleNamespace(cfg=cfg, m=SimpleNamespace(lm=lm))
qs = ["What is the capital of France?", "Name a red fruit."]
check("5 off: unchanged", W.Session._prefix_aug(fake, list(qs), "ins"), qs)
check("5 off: key unchanged", W.Session._aug_sig(fake), ())
cfg["opt"]["prefix_aug"] = {"copies": 1, "seed": 0, "sentences": ["It rained.", "The bus was late."]}
out = W.Session._prefix_aug(fake, list(qs), "ins")
check("5 on: one copy each", (len(out), out[:2]), (4, qs))
check("5 on: prefixed", all(o.endswith(q) and o != q for o, q in zip(out[2:], qs)), True)
check("5 on: seeded", W.Session._prefix_aug(fake, list(qs), "ins"), out)
check("5 on: key", W.Session._aug_sig(fake), ("prefix_aug", 1, 0))
cfg["opt"]["examples"]["max_prompt_tokens"] = 12
out2 = W.Session._prefix_aug(fake, list(qs), "ins")
check("5 cap: long prefixed left out", len(out2) < 4 and out2[:2] == qs, True)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
