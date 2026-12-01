#!/usr/bin/env python3
"""CPU unit test for --keep-end-neg {all,none} (diag_opt.py and diag_opt_adapters.py; no real model, no data).
Three settings, as the 1.0_A plan names them: base = no --keep-end; ke = --keep-end (= --keep-end-neg all, the default);
kepos = --keep-end --keep-end-neg none. Checked:
  1. neg_keep_end's table, and the negatives' targets: all = answer_target(keep_end True) (= --keep-end before), none =
     answer_target(keep_end False) (= without --keep-end), on 5000 random token lists and the lm.generate cases;
  2. the KL rows of the REAL diag_opt.train (STEPS set to 2) on a toy CPU model whose last hidden state carries the input
     token id, so each 2-D head call shows the token every KL row sits at: kepos rows = base rows; ke rows = base rows +
     one row at the end token (stopped negatives only); the row at the last answer token (where the original puts its end
     token) is there in all three; KL at step 0 ~ 0 (references and edited rows line up);
  3. the positives' CE labels at step 0: ke = kepos, both hold the kept end token; base has none;
  4. end_tokens_record; the source: every negative answer_target call in both tools uses the negatives' flag and every
     positive one keep_end; --keep-end-neg without --keep-end is refused (both tools, before any file is read).
End ids are Gemma 3's: 1 = <eos>, 106 = <end_of_turn>.
Run: python 1.0/tools/test_keep_end_neg.py"""
import contextlib
import io
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch                                                                   # noqa: E402

import diag_opt as O                                                           # noqa: E402
import diag_opt_adapters as A                                                  # noqa: E402
import wsp_core as C                                                           # noqa: E402

EOS, EOT = 1, 106
LM = SimpleNamespace(end_ids={EOS, EOT})
SETTINGS = {"base": (False, "all"), "ke": (True, "all"), "kepos": (True, "none")}   # (keep_end, keep_end_neg)


def fake_generate(stream, max_new):
    """wsp_core.LM.generate's per-sequence rule: append the next token, done when it is an end token, max_new steps"""
    toks = []
    for t in stream[:max_new]:
        toks.append(t)
        if t in LM.end_ids:
            break
    return toks


class ToyLM:
    """the attributes diag_opt.train, Rank1, ce_positives, fidelity and diag_closed.apply_dw use (one layer, CPU, fp32).
    The last hidden state's channel 0 is the input token id / 128, so a 2-D head call (train's KL: references and
    edited rows) shows the input token of every row it scores."""
    def __init__(self, V=128, D=4, M=6):
        torch.manual_seed(0)
        self.L, self.d_model, self.d_mlp, self.device, self.end_ids = 1, D, M, torch.device("cpu"), {EOS, EOT}
        self.emb, self.up = torch.nn.Embedding(V, D), torch.nn.Linear(D, M)
        self.down, self.out = torch.nn.Linear(M, D, bias=False), torch.nn.Linear(D + 1, V)
        self.model = torch.nn.ModuleList([self.emb, self.up, self.down, self.out])
        self.mlp_out = [self.down]
        self.W0 = {0: self.down.weight.detach().clone()}
        self.rows = None

    def body(self, input_ids):
        e = self.emb(input_ids)
        h = e + self.down(torch.nn.functional.gelu(self.up(e)))
        return SimpleNamespace(last_hidden_state=torch.cat([input_ids.float().unsqueeze(-1) / 128.0, h], -1))

    def head(self, h):
        if h.dim() == 2 and self.rows is not None:
            self.rows.append([round(float(v) * 128) for v in h[:, 0]])
        return self.out(h)

    def restore(self):
        with torch.no_grad():
            self.down.weight.copy_(self.W0[0])


# negatives: (prompt, stream); stopped with <end_of_turn>, stopped with <eos>, cut at NEG_TOK, immediate stop
NEG = [([2, 3, 4], [20, 21, 22, EOT, 9]), ([2, 5], [30, 31, EOS]), ([2, 6, 7], [40] * 40 + [EOT]), ([2, 8], [EOT, 50])]
# positives: stopped with <end_of_turn>, cut at A_TOK, stopped with <eos> (3 <= BATCH, so step 0 draws all of them)
POS = [([2, 10], [60, 61, 62, EOT]), ([2, 11], [70] * 80), ([2, 12, 13], [80, 81, EOS])]


def build(keep_end, ken):
    """the negatives and positives exactly as run_case builds them (answer_target with nke / keep_end)"""
    nke = O.neg_keep_end(keep_end, ken)
    neg = [(p, O.answer_target(LM, fake_generate(s, O.NEG_TOK), O.NEG_TOK, nke)[0]) for p, s in NEG]
    gen = [O.answer_target(LM, fake_generate(s, O.A_TOK), O.A_TOK, keep_end) for _, s in POS]
    pos = [(p, a) for (p, _), (a, _) in zip(POS, gen) if C.strip(LM, a)]
    return neg, pos


def run_train(keep_end, ken):
    """the real diag_opt.train for 2 steps on the toy model: (reference KL rows per negative, step-0 CE labels, curve)"""
    neg, pos = build(keep_end, ken)
    toy, labels, real = ToyLM(), [], torch.nn.functional.cross_entropy

    def spy(inp, target, **kw):
        labels.append(target.clone())
        return real(inp, target, **kw)
    toy.rows, steps = [], O.STEPS
    O.STEPS, torch.nn.functional.cross_entropy = 2, spy
    try:
        _, curve, _, _ = O.train(toy, [0], pos, neg, lambda m: None, None, lam=1.0, seed=0)
    finally:
        O.STEPS, torch.nn.functional.cross_entropy = steps, real
    return toy.rows[:len(neg)], set(labels[0].flatten().tolist()) - {-100}, curve, toy.rows[len(neg):], neg


def check(name, got, want):
    ok = got == want
    print(f"{'ok ' if ok else 'BAD'} {name}: got {got}, want {want}")
    return 0 if ok else 1


def main_rc(mod, argv):
    """mod.main() with sys.argv = argv: (return code or SystemExit code, printed text)"""
    old, buf = sys.argv, io.StringIO()
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            try:
                rc = mod.main()
            except SystemExit as e:
                rc = e.code
    finally:
        sys.argv = old
    return rc, buf.getvalue()


def main():
    bad = 0
    # 1. the flag table and the negatives' targets
    bad += check("neg_keep_end table (off/all, on/all, on/none, off/none)",
                 [O.neg_keep_end(k, v) for k, v in ((False, "all"), (True, "all"), (True, "none"), (False, "none"))],
                 [False, True, False, False])
    try:
        O.neg_keep_end(True, "some")
        bad += check("neg_keep_end refuses an unknown value", "no error", "ValueError")
    except ValueError:
        bad += check("neg_keep_end refuses an unknown value", "ValueError", "ValueError")
    rng = random.Random(20261201)
    lists = [[rng.choice([EOS, EOT, 5, 6, 7, 8]) for _ in range(rng.randint(0, 40))] for _ in range(5000)]
    nd_all = sum(O.answer_target(LM, t, O.NEG_TOK, O.neg_keep_end(True, "all")) != O.answer_target(LM, t, O.NEG_TOK, True)
                 for t in lists)
    nd_none = sum(O.answer_target(LM, t, O.NEG_TOK, O.neg_keep_end(True, "none")) != O.answer_target(LM, t, O.NEG_TOK, False)
                  for t in lists)
    bad += check("negatives, all = --keep-end before (5000 random lists, differences)", nd_all, 0)
    bad += check("negatives, none = without --keep-end (5000 random lists, differences)", nd_none, 0)
    b = {k: build(*v) for k, v in SETTINGS.items()}
    bad += check("negatives' answers: base", [a for _, a in b["base"][0]], [[20, 21, 22], [30, 31], [40] * 32, []])
    bad += check("negatives' answers: ke (end token kept when stopped)", [a for _, a in b["ke"][0]],
                 [[20, 21, 22, EOT], [30, 31, EOS], [40] * 32, [EOT]])
    bad += check("negatives' answers: kepos = base", b["kepos"][0], b["base"][0])
    bad += check("positives: kepos = ke (end token kept)", b["kepos"][1], b["ke"][1])
    bad += check("positives: ke", [a for _, a in b["ke"][1]], [[60, 61, 62, EOT], [70] * 64, [80, 81, EOS]])
    bad += check("positives: base", [a for _, a in b["base"][1]], [[60, 61, 62], [70] * 64, [80, 81]])
    # 2.-3. the real diag_opt.train on the toy model
    t = {k: run_train(*v) for k, v in SETTINGS.items()}
    rows = {k: v[0] for k, v in t.items()}
    bad += check("KL rows: base = [1:] of prompt + answer", rows["base"],
                 [[3, 4, 20, 21, 22], [5, 30, 31], [6, 7] + [40] * 32, [8]])
    bad += check("KL rows: kepos = base", rows["kepos"], rows["base"])
    bad += check("KL rows: ke = base + one row at the end token (stopped negatives only)", rows["ke"],
                 [r + ([e] if e else []) for r, e in zip(rows["base"], [EOT, EOS, None, EOT])])
    last = [22, 31, None, 8]     # the token whose row predicts the original's end token (last answer / prompt token)
    for k in SETTINGS:
        bad += check(f"KL rows ({k}): the row at the last answer token (predicts the end token) is in the KL",
                     all(x is None or x in r for r, x in zip(rows[k], last)), True)
        bad += check(f"KL rows ({k}): every edited row in training = the reference rows of its negative",
                     all(r in rows[k] for r in t[k][3]), True)
        bad += check(f"KL at step 0 ~ 0 ({k}: references and edited rows line up)", abs(t[k][2][0]["kl"]) < 5e-3, True)
    bad += check("CE labels at step 0: kepos = ke", t["kepos"][1], t["ke"][1])
    bad += check("CE labels at step 0: ke holds the kept end tokens", {EOT, EOS} <= t["ke"][1], True)
    bad += check("CE labels at step 0: base holds no end token", bool({EOT, EOS} & t["base"][1]), False)
    # 4. record, source, refusal
    gen = [O.answer_target(LM, fake_generate(s, O.A_TOK), O.A_TOK, True) for _, s in POS]
    for ken, kept in (("all", 0.75), ("none", 0.0)):
        ngen = [O.answer_target(LM, fake_generate(s, O.NEG_TOK), O.NEG_TOK, O.neg_keep_end(True, ken)) for _, s in NEG]
        r = O.end_tokens_record(LM, gen, ngen, True, ken)
        bad += check(f"end_tokens_record {ken}: keep_end_neg / negatives_keep_end / neg kept / neg stopped / pos kept",
                     (r["keep_end_neg"], r["negatives_keep_end"], r["negatives"]["end_kept_share"],
                      r["negatives"]["stopped_share"], r["positives"]["end_kept_share"]),
                     (ken, ken == "all", kept, 0.75, 0.6667))
    r = O.end_tokens_record(LM, gen, gen, False)
    bad += check("end_tokens_record without --keep-end: keep_end_neg None", (r["keep_end_neg"], r["negatives_keep_end"]),
                 (None, False))
    here = Path(__file__).resolve().parent
    for fn in ("diag_opt.py", "diag_opt_adapters.py"):
        src = (here / fn).read_text()
        calls = re.findall(r"answer_target\(lm, t, (?:O\.)?(A_TOK|NEG_TOK), (\w+)\)", src)
        bad += check(f"{fn}: answer_target calls (cap, flag)", sorted(calls),
                     sorted([("A_TOK", "keep_end"), ("NEG_TOK", "nke"), ("NEG_TOK", "nke")]))
        bad += check(f"{fn}: answer_target called nowhere else", src.count("answer_target(lm, t,"), 3)
        bad += check(f"{fn}: nke = neg_keep_end(keep_end, keep_end_neg) in run_case",
                     len(re.findall(r"nke = (?:O\.)?neg_keep_end\(keep_end, keep_end_neg\)", src)), 1)
        bad += check(f"{fn}: end_tokens_record gets keep_end_neg",
                     len(re.findall(r"end_tokens_record\(lm, gen, ngen, keep_end, keep_end_neg\)", src)), 1)
    for mod, name in ((O, "diag_opt.py"), (A, "diag_opt_adapters.py")):
        for argv in (["--keep-end-neg", "none", "--dry-run"], ["--keep-end-neg", "all", "--dry-run"]):
            rc, txt = main_rc(mod, [name] + argv)
            bad += check(f"{name} {' '.join(argv)}: refused", (rc, txt.strip()), (2, "refused: --keep-end-neg needs --keep-end"))
        rc, _ = main_rc(mod, [name, "--keep-end", "--keep-end-neg", "some", "--dry-run"])
        bad += check(f"{name} --keep-end-neg some: argparse refuses", rc, 2)
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
