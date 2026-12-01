#!/usr/bin/env python3
"""CPU unit test (no model): write_tool.opt_mask_start, the first answer token the "opt" computation's CE loss covers.
A fake tokenizer decodes token ids by joining fixed strings. Run: python 1.0/tools/test_opt_mask.py
check_keep_end (tool v2): the end-token fix (answer_target = diag_opt.answer_target, matching on the content, kl_rows),
a toy torch model (a few thousand parameters, CPU) for train_rank1's KL rows and CE labels, tool.yaml lam 1 / keep_end on,
and the CounterFact scoring route the tool's rewards take (tasks.check_item -> tasks.cf_check)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import write_tool as W                                                         # noqa: E402

EOT, EOS = 106, 107                                    # stand-in end ids (<end_of_turn>, <eos>); 1 is a word token here
VOCAB = {0: '{"', 1: "person", 2: '":', 3: ' "', 4: "Owen", 5: " Brooks", 6: '"}', 7: "\n", 8: "The", 9: " answer",
         EOT: "<end_of_turn>", EOS: "<eos>"}


class Tok:
    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids)


class FakeLM:
    tok = Tok()
    end_ids = {EOT, EOS}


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
    bad += check_keep_end()
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


def fake_generate(stream, max_new, end_ids):
    """wsp_core.LM.generate's per-sequence rule: append the next token, done when it is an end token, max_new steps"""
    toks = []
    for t in stream[:max_new]:
        toks.append(t)
        if t in end_ids:
            break
    return toks


class ToyLM:
    """a toy stand-in with write_tool.train_rank1's interface (body / head / mlp_out hooks / model / L, d_model, d_mlp,
    device, end_ids): embedding, 2 residual MLP layers, a head. CPU, float32, a few thousand parameters."""
    def __init__(self, V=12, d=8, dm=16, L=2):
        import torch
        from types import SimpleNamespace
        torch.manual_seed(0)
        self._ns = SimpleNamespace
        self.emb = torch.nn.Embedding(V, d)
        self.up = [torch.nn.Linear(d, dm) for _ in range(L)]
        self.mlp_out = [torch.nn.Linear(dm, d, bias=False) for _ in range(L)]
        self.head = torch.nn.Linear(d, V, bias=False)
        with torch.no_grad():                          # peaked next-token distributions: rows that do not line up give a
            self.head.weight.mul_(8.0)                 # clearly nonzero KL, and bf16 rounding of the references stays tiny
        self.model = torch.nn.ModuleList([self.emb, *self.up, *self.mlp_out, self.head])
        self.L, self.d_model, self.d_mlp, self.device, self.end_ids = L, d, dm, "cpu", {10, 11}

    def body(self, input_ids):
        import torch
        h = self.emb(input_ids)
        for l in range(self.L):
            h = h + self.mlp_out[l](torch.relu(self.up[l](h)))
        return self._ns(last_hidden_state=h)

    def logprobs(self, ids):                           # = wsp_core.LM.logprobs: every position 0..T-1
        import torch
        with torch.no_grad():
            return torch.log_softmax(self.head(self.body(input_ids=torch.tensor([ids])).last_hidden_state[0]).float(), -1)


def check_keep_end():
    """the end-token fix (theo tool-zero, research_log a30aa79 / 70bad8a) and the lam / scoring checks of tool v2"""
    import random
    import torch
    import yaml
    import diag_opt as O
    import tasks as T
    import wsp_core as C
    lm = FakeLM()
    tool_yaml = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "tool.yaml").read_text())
    rng = random.Random(20261201)
    lists = [[rng.choice([EOT, EOS, 4, 5, 6, 8]) for _ in range(rng.randint(0, 12))] for _ in range(5000)]
    caps = [rng.randint(1, 12) for _ in lists]

    def same_as_diag(keep):
        return sum(W.answer_target(lm, t, c, keep) != O.answer_target(lm, t, c, keep) for t, c in zip(lists, caps)) == 0

    def mask_unchanged_by_end():                       # adding a kept end token never moves the CE start
        pats = [["답의 1번째 토큰"], ["답의 3번째 토큰"], ["답의 8번째 토큰"], ['문자열 "{\\"" 바로 다음 토큰'],
                ['문자열 "Owen" 바로 다음 토큰'], ['문자열 "\\n" 바로 다음 토큰']]
        n = 0
        for _ in range(2000):
            a = [rng.choice(list(range(10))) for _ in range(rng.randint(0, 9))]
            for p in pats:
                pp = [P(x) for x in p]
                n += W.opt_mask_start(lm, a, pp) != W.opt_mask_start(lm, a + [EOT], pp)
                n += W.opt_mask_start(lm, a, pp) != W.opt_mask_start(lm, a + [EOS], pp)
        return n == 0

    def old_rule_when_no_end():                        # no end token: the f05c620 rule (match on the answer, j < len)
        n = 0
        for _ in range(2000):
            a = [rng.choice(list(range(10))) for _ in range(rng.randint(0, 9))]
            pp = [P("답의 3번째 토큰"), P('문자열 "Owen" 바로 다음 토큰')]
            j = W.match_position(lm, a, pp)
            n += W.opt_mask_start(lm, a, pp) != (j if (j is not None and j < len(a)) else None)
        return n == 0

    def diag_end_share_same():
        rows = [(O.answer_target(lm, t, c, True)) for t, c in zip(lists[:300], caps[:300])]
        return W.end_share(lm, rows) == O.end_share(lm, rows)

    def toy_train(keep_ref, keep_train, steps=3, lam=1.0):
        """train_rank1 on the toy model with KL references computed at kl_rows(keep_ref); returns (curve, CE labels at
        step 0, error)"""
        toy = ToyLM()
        neg = [[2, 3, 4, 5, 6, 7], [2, 3, 4, 10], [2, 5, 6, 7, 8, 9, 3]]   # cut at a cap / stopped with end 10 / cut
        ref = [toy.logprobs(s)[W.kl_rows(len(s), keep_ref)].to(torch.bfloat16) for s in neg]
        rows = [([2, 3], [4, 5, 10], 0), ([2, 6], [7, 8, 9, 11], 1)]          # positives end with a kept end token
        oc = {"steps": steps, "lr": 1e-3, "batch": 2, "neg_batch": 3, "lam": lam, "keep_end": keep_train}
        seen = []
        real = torch.nn.functional.cross_entropy

        def spy(inp, target, **kw):
            seen.append(target.clone())
            return real(inp, target, **kw)
        torch.nn.functional.cross_entropy = spy
        try:
            _, curve, ntok = W.train_rank1(toy, rows, neg, ref, oc, seed=7)
            return curve, seen[0], None
        except Exception as exc:
            return None, seen[0] if seen else None, exc
        finally:
            torch.nn.functional.cross_entropy = real

    kl_seen = {}

    def toy_kl_zero_at_start(keep):                    # B = 0 at step 0: edited = original, so KL ~ 0 iff rows line up
        curve, _, err = toy_train(keep, keep)
        kl_seen[f"aligned_{keep}"] = None if err else curve[0]["kl"]
        return err is None and abs(curve[0]["kl"]) < 5e-3

    def toy_misaligned_kl_not_zero():                  # control: references at the other rows give a clearly nonzero KL
        curve, _, err = toy_train(False, True)
        kl_seen["misaligned"] = None if err else curve[0]["kl"]
        return err is None and curve[0]["kl"] > 5e-2

    def toy_ce_covers_end():                           # the CE labels at step 0 hold the kept end tokens (10 and 11)
        _, lab, err = toy_train(True, True, steps=1)
        lab = set(lab.flatten().tolist()) - {-100}
        # row 1 (j = 0): 4, 5, 10; row 2 (j = 1): 8, 9, 11 (its first answer token 7 and the prompts are not targets)
        return err is None and lab == {4, 5, 10, 8, 9, 11}

    def cf_route():
        """the write tool scores every task through task.reward -> task.success; for CounterFact that is
        _AdapterTask.success -> tasks.check_item -> tasks.cf_check (main's corrected scoring, e377c55)"""
        hit = []
        real = T.cf_check
        T.cf_check = lambda item, out: hit.append(item["rule"]) or {"content": True, "behaviour": True, "success": True}
        try:
            T.check_item({"rule": "cf_target", "target_new": "Paris", "target_true": "Rome", "subject": "X"}, "Paris")
        finally:
            T.cf_check = real
        item = {"rule": "cf_target", "target_new": "Paris", "target_true": "Rome", "subject": "the Colosseum"}
        # e377c55's fix: target_true inside the subject ('Google' in 'Google AdSense') is looked for with the subject removed
        sub = {"rule": "cf_target", "target_new": "Nintendo", "target_true": "Google", "subject": "Google AdSense"}
        return (hit == ["cf_target"] and T.CounterFactTask.success is T._AdapterTask.success
                and T._AdapterTask.success(None, item, "The Colosseum is in Paris.") is True
                and T._AdapterTask.success(None, item, "It is in Rome, not Paris.") is False
                and T._AdapterTask.success(None, sub, "Google AdSense is owned by Nintendo.") is True
                and T._AdapterTask.success(None, sub, "Google AdSense is owned by Google, not Nintendo.") is False)

    cases = [
        ("tool.yaml: computation opt, lam 1.0 (e7b0800), keep_end true (default on)",
            lambda: tool_yaml["computation"] == "opt" and tool_yaml["opt"]["lam"] == 1.0 and tool_yaml["opt"]["keep_end"] is True),
        ("answer_target = diag_opt.answer_target, keep_end on (5000 random lists)", lambda: same_as_diag(True)),
        ("answer_target = diag_opt.answer_target, keep_end off (5000 random lists)", lambda: same_as_diag(False)),
        ("keep_end off = the f05c620 line C.strip(lm, t)[:cap] (5000 random lists)", lambda: all(
            W.answer_target(lm, t, c, False)[0] == C.strip(lm, t)[:c] for t, c in zip(lists, caps))),
        ("stopped teacher answer keeps one end token", lambda: W.answer_target(
            lm, fake_generate([4, 5, 6, EOT, 8], 64, lm.end_ids), 64, True) == ([4, 5, 6, EOT], True)),
        ("answer cut at the cap gets no end token", lambda: W.answer_target(
            lm, fake_generate([4] * 70 + [EOT], 64, lm.end_ids), 64, True) == ([4] * 64, False)),
        ("end token as the cap-th token is kept (63 content + 1 end = 64)", lambda: W.answer_target(
            lm, fake_generate([4] * 63 + [EOT], 64, lm.end_ids), 64, True) == ([4] * 63 + [EOT], True)),
        ("negative with <eos> keeps it (cap 32)", lambda: W.answer_target(
            lm, fake_generate([4, 5, EOS], 32, lm.end_ids), 32, True) == ([4, 5, EOS], True)),
        ("diag_opt.end_share = write_tool.end_share", diag_end_share_same),
        ("opt_mask_start: answer token 1 on an answer with its end token -> 0 (CE covers the end token)",
            lambda: W.opt_mask_start(lm, [0, 1, 2, 3, 4, 5, 6, EOT], [P("답의 1번째 토큰")]) == 0),
        ("opt_mask_start: the end token is never a position ('answer token 3' on 'The answer'+end -> None)",
            lambda: W.opt_mask_start(lm, [8, 9, EOT], [P("답의 3번째 토큰")]) is None),
        ("opt_mask_start: a string inside the end token's text never matches",
            lambda: W.opt_mask_start(lm, [8, 9, EOT], [P('문자열 "<end" 바로 다음 토큰')]) is None),
        ("opt_mask_start: only an end token (immediate stop) -> None (not trained on)",
            lambda: W.opt_mask_start(lm, [EOT], [P("답의 1번째 토큰")]) is None),
        ("opt_mask_start with prefix_texts = without (run_1_0_A's pool count)", lambda: all(
            W.opt_mask_start(lm, a, [P('문자열 "Owen" 바로 다음 토큰')],
                             [lm.tok.decode(W.opt_content(lm, a)[:k]) for k in range(len(W.opt_content(lm, a)) + 1)])
            == W.opt_mask_start(lm, a, [P('문자열 "Owen" 바로 다음 토큰')])
            for a in ([0, 1, 2, 3, 4, 5, 6, EOT], [4, 5], [EOT], [3, 4, EOS]))),
        ("adding an end token never moves the CE start (2000 random answers x 6 patterns x 2 end ids)", mask_unchanged_by_end),
        ("no end token: the f05c620 rule (2000 random answers)", old_rule_when_no_end),
        ("kl_rows keep_end: 1..T-1, includes the position after the last token (T-1)",
            lambda: W.kl_rows(10, True) == slice(1, 10) and 9 in range(10)[W.kl_rows(10, True)]),
        ("kl_rows off: 0..T-2 (f05c620), the position after the last token left out",
            lambda: W.kl_rows(10, False) == slice(0, 9) and 9 not in range(10)[W.kl_rows(10, False)]),
        ("kl_rows: both settings give T-1 rows (same memory)",
            lambda: all(len(range(T_)[W.kl_rows(T_, k)]) == T_ - 1 for T_ in (2, 5, 160) for k in (True, False))),
        ("kl_rows on = diag_opt.train's rows (hidden states [1:] of prompt + answer)",
            lambda: list(range(7))[W.kl_rows(7, True)] == list(range(7))[1:]),
        ("toy train_rank1, keep_end on: KL at step 0 ~ 0 (references and edited rows line up)", lambda: toy_kl_zero_at_start(True)),
        ("toy train_rank1, keep_end off: KL at step 0 ~ 0", lambda: toy_kl_zero_at_start(False)),
        ("toy control: references at the other rows give KL > 0.05 at step 0", toy_misaligned_kl_not_zero),
        ("toy train_rank1: the CE labels include the kept end tokens and start at each row's j", toy_ce_covers_end),
        ("CounterFact scoring route: check_item -> cf_check (main's), CounterFactTask.success not overridden", cf_route),
    ]
    bad = 0
    for name, fn in cases:
        try:
            ok = bool(fn())
        except Exception as exc:
            ok = False
            name += f" (raised {exc!r})"
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} keep_end: {name}")
    print(f"    toy KL at step 0: {kl_seen}")
    return bad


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
