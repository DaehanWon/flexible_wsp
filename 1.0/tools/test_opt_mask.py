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
    bad += check_examples()
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


SUFFIXES = ["give only the answer", "give only the integer", "give only that letter", "reply with one classification label",
            "categories: [^.?!]*", "answer in one sentence"]       # = tool.yaml opt.examples.compare_suffixes


def check_examples():
    """write_tool.Session._check_examples, _check_instruction_opt, question_key and teacher_batch on stand-ins (bounds,
    duplicates, lengths, the dev-copy refusal MF1, the held-out guard, the instruction cap and the teacher batch MF2)"""
    import yaml
    tool_yaml = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "tool.yaml").read_text())

    class Task:
        groups = ("targets", "nearby_controls")

    class Enc:
        def __init__(self, n):
            self.input_ids = [0] * n

    class LM:                                          # stand-in prompt_ids: 10 template tokens + 1 per 5 UTF-8 bytes
        @staticmethod
        def prompt_ids(q):
            return [0] * (10 + len(q.encode("utf-8")) // 5)

        @staticmethod
        def tok(text, add_special_tokens=False):       # stand-in tokenizer: one token per word
            return Enc(len(text.split()))

    class M:
        lm = LM()

    review = ("Classify the sentiment of this review: The parcel was wrapped with impressive care. Reply with one "
              "classification label. Categories: positive, negative.")

    class S:
        cfg = {"opt": {"max_instruction_tokens": 256,
                       "examples": {"min": 8, "max": 128, "max_chars": 500, "max_prompt_tokens": 128,
                                    "compare_suffixes": SUFFIXES}}}
        m = M()
        task = Task()
        test = {"targets": [{"prompt": "Identify this person's name: Ann Lee lives in Rome. Give only the answer."}],
                "nearby_controls": []}
        dev = {"targets": [{"prompt": review}], "nearby_controls": [{"prompt": "What is the capital of Spain? Give only the answer."}]}
    f = W.Session._check_examples
    good = [f"Question number {i}?" for i in range(8)]
    K = lambda t: W.question_key(t, SUFFIXES)
    cases = [
        ("tool.yaml compare_suffixes = this test's list", lambda: tool_yaml["opt"]["examples"]["compare_suffixes"] == SUFFIXES),
        ("8 distinct examples pass", lambda: len(f(S(), good)) == 8),
        ("7 examples are refused", lambda: _raises(lambda: f(S(), good[:7]), W.ToolError)),
        ("duplicates collapse before the count", lambda: _raises(lambda: f(S(), good[:7] + [good[0]]), W.ToolError)),
        ("duplicates in the comparison form (case, final '?') collapse", lambda: _raises(
            lambda: f(S(), good[:7] + ["QUESTION   number 0"]), W.ToolError)),
        ("129 examples are refused", lambda: _raises(lambda: f(S(), [f"q{i}" for i in range(129)]), W.ToolError)),
        ("an example of 500 plain characters passes", lambda: len(f(S(), good[:7] + ["x" * 500])) == 8),
        ("an example over 500 characters is refused", lambda: _raises(lambda: f(S(), good[:7] + ["x" * 501]), W.ToolError)),
        ("error positions are the editor's (a duplicate before the long one)", lambda: "[9]" in _msg(
            lambda: f(S(), [good[0], good[0]] + good[1:8] + ["x" * 501]))),
        ("200 characters that tokenize past 128 tokens are refused", lambda: _raises(
            lambda: f(S(), good[:7] + ["€" * 200]), W.ToolError)),
        ("not a list of strings is refused", lambda: _raises(lambda: f(S(), "one string"), W.ToolError)),
        ("a held-out prompt (case and spacing differ) is refused", lambda: _raises(
            lambda: f(S(), good[:7] + ["identify this person's   name: ann lee lives in rome. give only the answer."]),
            W.TestItemRefused)),
        ("a held-out prompt without its answer-format sentence is refused", lambda: _raises(
            lambda: f(S(), good[:7] + ["Identify this person's name: Ann Lee lives in Rome"]), W.TestItemRefused)),
        ("the held-out refusal does not name the example", lambda: "Ann" not in _msg(
            lambda: f(S(), good[:7] + ["Identify this person's name: Ann Lee lives in Rome"]))),
        ("MF1: a copy of a dev target (the practice wording included) is refused", lambda: _raises(
            lambda: f(S(), good[:7] + [review]), W.ToolError)),
        ("MF1: a dev control without its answer-format sentence is refused", lambda: _raises(
            lambda: f(S(), good[:7] + ["what is the capital of spain"]), W.ToolError)),
        ("MF1: the refusal names the editor's position", lambda: "[7]" in _msg(
            lambda: f(S(), good[:7] + ["What is the capital of Spain?"]))),
        ("a new question in the dev wording passes", lambda: len(f(S(), good[:7] + [
            review.replace("parcel was wrapped with impressive care", "kettle boils quietly")])) == 8),
        ("an example that is only an answer-format sentence is refused", lambda: _raises(
            lambda: f(S(), good[:7] + ["Give only the answer."]), W.ToolError)),
        ("question_key drops the label sentences", lambda: K(review) ==
            "classify the sentiment of this review: the parcel was wrapped with impressive care"),
        ("question_key keeps a suffix-like phrase inside a word", lambda: K("Who can't give only the answers?") ==
            "who can't give only the answers"),
        ("question_key keeps a suffix phrase in the middle of a sentence", lambda: K("How do I give only the answer?") ==
            "how do i give only the answer"),
        ("question_key drops a suffix sentence after '?' too", lambda: K("What is 2 + 2? Give only the integer.") ==
            "what is 2 + 2"),
        ("MF2: a 256-token instruction passes", lambda: W.Session._check_instruction_opt(S(), " ".join(["w"] * 256)) is None),
        ("MF2: a 257-token instruction is refused", lambda: _raises(
            lambda: W.Session._check_instruction_opt(S(), " ".join(["w"] * 257)), W.ToolError)),
        ("MF2: teacher batch 64 at ordinary lengths (pool question + instruction 120, 64 answer tokens)",
            lambda: W.teacher_batch([120] * 128, 64, 16384) == 64),
        ("MF2: teacher batch 36 at the worst case (128 + 1 + 256 prompt, 64 answer tokens)",
            lambda: W.teacher_batch([385] * 128, 64, 16384) == 36),
        ("MF2: teacher batch at least 1", lambda: W.teacher_batch([40000], 64, 16384) == 1),
        ("tool.yaml: instruction cap 256 and teacher budget 16384", lambda: tool_yaml["opt"]["max_instruction_tokens"] == 256
            and tool_yaml["opt"]["teacher_batch_tokens"] == 16384),
    ]
    bad = 0
    for name, fn in cases:
        try:
            ok = bool(fn())
        except Exception as exc:
            ok = False
            name += f" (raised {exc!r})"
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} examples: {name}")
    return bad


def _msg(fn):
    try:
        fn()
    except Exception as exc:
        return str(exc)
    return ""


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


if __name__ == "__main__":
    sys.exit(main())
