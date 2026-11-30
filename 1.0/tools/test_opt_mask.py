#!/usr/bin/env python3
"""CPU unit test (no model): write_tool.opt_mask_start, the first answer token the "opt" computation's CE loss covers.
A fake tokenizer decodes token ids by joining fixed strings. Run: python 1.0/tools/test_opt_mask.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import write_tool as W                                                         # noqa: E402

VOCAB = {0: '{"', 1: "person", 2: '":', 3: ' "', 4: "Owen", 5: " Brooks", 6: '"}', 7: "\n", 8: "The", 9: " answer"}


class Tok:
    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids)


class FakeLM:
    tok = Tok()


def P(x):
    return W.parse_position(x)


def main():
    lm = FakeLM()
    json_answer = [0, 1, 2, 3, 4, 5, 6, 7]            # {"person": "Owen Brooks"}\n
    prose = [8, 9]                                     # The answer
    cases = [
        ("answer token 1 -> the whole answer", json_answer, ["답의 1번째 토큰"], 0),
        ("answer token 3", json_answer, ["답의 3번째 토큰"], 2),
        ("answer token 8 = the last token", json_answer, ["답의 8번째 토큰"], 7),
        ("answer token past the end -> excluded", prose, ["답의 3번째 토큰"], None),
        ('after {" -> the key token', json_answer, ['문자열 "{\\"" 바로 다음 토큰'], 1),
        ('after ": " -> the value', json_answer, ['문자열 "\\": \\"" 바로 다음 토큰'], 4),
        ("string absent -> excluded", prose, ['문자열 "{\\"" 바로 다음 토큰'], None),
        ("several patterns -> the earliest", json_answer, ['문자열 "Owen" 바로 다음 토큰', "답의 2번째 토큰"], 1),
        ("string at the very end -> excluded (no next token)", json_answer, ['문자열 "\\n" 바로 다음 토큰'], None),
    ]
    bad = 0
    for name, ans, pats, want in cases:
        got = W.opt_mask_start(lm, ans, [P(x) for x in pats])
        ok = got == want
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}: got {got}, want {want}")
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
