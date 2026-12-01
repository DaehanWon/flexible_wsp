#!/usr/bin/env python3
"""CPU unit test (no model, token lists only): diag_opt.answer_target (--keep-end), end_tokens_record, repeated_units and
x1_output_stats. End ids are Gemma 3's: 1 = <eos>, 106 = <end_of_turn>. A fake generator copies the stopping rule of
wsp_core.LM.generate (append the token, then stop if it is an end token; at most max_new tokens).
Run: python 1.0/tools/test_keep_end.py"""
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_opt as O                                                           # noqa: E402
import wsp_core as C                                                           # noqa: E402

EOS, EOT = 1, 106


class Tok:
    """fake tokenizer: one token per whitespace-separated word"""
    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=str(text).split())


LM = SimpleNamespace(end_ids={EOS, EOT}, tok=Tok())


def fake_generate(stream, max_new):
    """wsp_core.LM.generate's per-sequence rule: append the next token, done when it is an end token, max_new steps"""
    toks = []
    for t in stream[:max_new]:
        toks.append(t)
        if t in LM.end_ids:
            break
    return toks


def check(name, got, want):
    ok = got == want
    print(f"{'ok ' if ok else 'BAD'} {name}: got {got}, want {want}")
    return 0 if ok else 1


def main():
    bad = 0
    cap = 8
    # 1. keep_end off is the old line C.strip(lm, t)[:cap] on any token list (also lists lm.generate never makes)
    rng = random.Random(20261201)
    n_diff = 0
    for _ in range(5000):
        t = [rng.choice([EOS, EOT, 5, 6, 7, 8]) for _ in range(rng.randint(0, 12))]
        c = rng.randint(1, 12)
        n_diff += O.answer_target(LM, t, c, False)[0] != C.strip(LM, t)[:c]
    bad += check("off = C.strip(lm, t)[:cap] on 5000 random lists (number of differences)", n_diff, 0)
    # 2. the cases lm.generate makes (fake_generate with max_new = cap)
    for name, stream, want_off, want_on, want_stop in [
            ("stopped early: end token kept", [5, 6, 7, EOT, 9], [5, 6, 7], [5, 6, 7, EOT], True),
            ("<eos> also counts as an end token", [5, EOS], [5], [5, EOS], True),
            ("cut at the cap: no end token added", [5] * 20 + [EOT], [5] * 8, [5] * 8, False),
            ("end token is the cap-th token: kept, answer = cap tokens", [5] * 7 + [EOT], [5] * 7, [5] * 7 + [EOT], True),
            ("end token would be token cap + 1: cut, not kept", [5] * 8 + [EOT], [5] * 8, [5] * 8, False),
            ("immediate end: [] off, [end] on", [EOT, 5], [], [EOT], True)]:
        g = fake_generate(stream, cap)
        off, on = O.answer_target(LM, g, cap, False), O.answer_target(LM, g, cap, True)
        bad += check(name + " (off)", off, (want_off, want_stop))
        bad += check(name + " (on)", on, (want_on, want_stop))
        bad += check(name + " (on: length <= cap)", len(on[0]) <= cap, True)
    # 3. a list with tokens after the first end token (lm.generate never makes it): on keeps up to the first end token
    bad += check("tokens after the first end token (on)", O.answer_target(LM, [5, EOT, 7, EOT], cap, True), ([5, EOT], True))
    bad += check("tokens after the first end token (off, old strip)", O.answer_target(LM, [5, EOT, 7, EOT], cap, False),
                 ([5, 7], True))
    # 4. the positives filter "if C.strip(lm, a)": the same as the old "if a" when off; an end token alone is dropped
    streams = [[5, EOT], [EOT], [5] * 10, [EOS], [6, 7, EOS]]
    gens = [fake_generate(s, cap) for s in streams]
    for keep in (False, True):
        ans = [O.answer_target(LM, g, cap, keep)[0] for g in gens]
        kept = [a for a in ans if C.strip(LM, a)]
        bad += check(f"positives filter keep_end={keep}", kept,
                     [[5], [5] * 8, [6, 7]] if not keep else [[5, EOT], [5] * 8, [6, 7, EOS]])
        bad += check(f"positives filter keep_end={keep}: same count as the old 'if a' with keep_end off",
                     len(kept), len([a for a in [C.strip(LM, g)[:cap] for g in gens] if a]))
    # 5. end_tokens_record: shares over the used positives (end-only answers left out) and over all negatives
    gen = [O.answer_target(LM, g, cap, True) for g in gens]
    rec = O.end_tokens_record(LM, gen, gen[:2], True)
    bad += check("record on: positives n / kept / stopped", (rec["positives"]["n"], rec["positives"]["end_kept_share"],
                                                            rec["positives"]["stopped_share"]), (3, 0.6667, 0.6667))
    bad += check("record on: negatives n / kept / stopped", (rec["negatives"]["n"], rec["negatives"]["end_kept_share"],
                                                            rec["negatives"]["stopped_share"]), (2, 1.0, 1.0))
    gen_off = [O.answer_target(LM, g, cap, False) for g in gens]
    rec = O.end_tokens_record(LM, gen_off, gen_off[:2], False)
    bad += check("record off: kept 0, stopped as with on", (rec["keep_end"], rec["positives"]["end_kept_share"],
                                                           rec["positives"]["stopped_share"]), (False, 0.0, 0.6667))
    # 6. repeated_units (the repetition rule)
    for text, want in [("Germany\nGermany\nGermany", ["germany"]),
                       ("Germany\n", []),
                       ("BMW\nBMW\nBMW", ["bmw"]),
                       ("Paris is the capital. Any other questions? Any other questions?", ["any other questions"]),
                       ("Any other questions?\n\nAny other questions", ["any other questions"]),
                       ('```json\n{\n  "a": "x",\n  "b": "y"\n}\n```', []),
                       ("}\n}\n- \n- ", []),
                       ("The answer is 4. The answer is 4.", ["the answer is 4"]),
                       ("One. Two. Three.", [])]:
        bad += check(f"repeated_units({text!r})", O.repeated_units(text), want)
    # 7. x1_output_stats: mean re-tokenized length and repeat share, target and control items
    task = SimpleNamespace(target_group="t", control_groups=["c"])
    s = SimpleNamespace(dev={"t": [{"id": "a"}, {"id": "b"}], "c": [{"id": "x"}]},
                        base_dev={"a": "Germany", "b": "BMW", "x": "fine thanks"})
    out = {"a": "Germany\nGermany\nGermany", "b": "BMW", "x": "fine thanks"}
    st = O.x1_output_stats(LM, task, s, out)
    bad += check("x1 mean tokens (target edited / original / control edited)",
                 (st["mean_tokens"]["target_edited"], st["mean_tokens"]["target_original"],
                  st["mean_tokens"]["control_edited"]), (2.0, 1.0, 2.0))
    bad += check("x1 repeat share (target edited / original / control edited)",
                 (st["repeat_share"]["target_edited"], st["repeat_share"]["target_original"],
                  st["repeat_share"]["control_edited"]), (0.5, 0.0, 0.0))
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
