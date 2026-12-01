#!/usr/bin/env python3
"""CPU unit test (no model; IWIBench data only) of write_edit's optional "controls" (theo tool-controls (가), 12-01 14:00;
write_tool.CONTROLS_MAX): the refusals (held-out items -> TestItemRefused, development items of every group -> ToolError,
on stand-ins and on real IWIBench episodes), the cap of 32 distinct questions, the per-question bounds, the routing
(absent or empty = the call as before), the budget charging of the control negatives (inside the call, cached sets not
charged again), that they are built exactly as the pool negatives, that they enter train_rank1's KL with the same weight
and lam as the pool negatives (a toy torch model), and - with --old <main's 1.0/tools> - that a session without controls
gives byte-identical returns, call records and §12 edits entries in the old and the new write_tool.
Run (GPU hidden): CUDA_VISIBLE_DEVICES= python 1.0/tools/test_controls.py [--old <dir of main's write_tool.py>]"""
import argparse
import contextlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch                                                                   # noqa: E402
import write_tool as W                                                         # noqa: E402
import test_opt_mask as TOM                                                    # noqa: E402

SUF = TOM.SUFFIXES
EOT = 10
BAD = []


def check(name, ok, detail=""):
    print(f"{'ok ' if ok else 'BAD'} {name}{(': ' + str(detail)) if detail and not ok else ''}", flush=True)
    if not ok:
        BAD.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def msg(fn):
    try:
        fn()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return ""


class StandLM:                                     # prompt_ids: 10 template tokens + 1 per 5 UTF-8 bytes (= test_opt_mask)
    end_ids = {EOT, 11}

    @staticmethod
    def prompt_ids(q, instruction=None):
        t = q if instruction is None else q + " " + instruction
        return [0] * (10 + len(t.encode("utf-8")) // 5)

    @staticmethod
    def tok(text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[0] * len(text.split()))


def stand_session(mod=W, test=None, dev=None, groups=("targets", "nearby_controls"), q_u=(), computation="opt"):
    class FS(mod.Session):
        def __init__(self):                       # no models: only what the checks read
            pass
    s = FS()
    s.cfg = {"computation": computation, "stack_max": 4, "strength_ks": [-3, -2, -1, 0, 1, 2, 3, 4], "base_strength": 2.0,
             "opt": {"max_instruction_tokens": 256, "lam": 1.0, "neg_batch": 4, "keep_end": True,
                     "neg_answer_tokens": 6, "answer_tokens": 8, "teacher_batch_tokens": 1000,
                     "examples": {"min": 8, "max": 128, "max_chars": 500, "max_prompt_tokens": 128,
                                  "compare_suffixes": SUF}},
             "build": {"min_members": 2}}
    s.m = SimpleNamespace(lm=StandLM(), progress=None)
    s.task = SimpleNamespace(groups=groups, task_id="stand/1", default_sentence="Answer in JSON.")
    s.test = test if test is not None else {
        "targets": [{"id": "t1", "prompt": "Identify this person's name: Ann Lee lives in Rome. Give only the answer."}],
        "nearby_controls": [{"id": "t2", "prompt": "What is 17 + 25? Give only the integer."}]}
    s.dev = dev if dev is not None else {
        "targets": [{"id": "d1", "prompt": "Identify this person's name: Bo Kim lives in Oslo. Give only the answer."}],
        "nearby_controls": [{"id": "d2", "prompt": "What is the capital of Spain? Give only the answer."}]}
    s.q_u = list(q_u)
    s.seed, s.stack, s.pending, s.calls, s.dev_rewards_seen, s.next_edit = 0, [], {}, [], [], 0
    s.used = {"target_tokens_in": 0, "target_tokens_out": 0, "tool_calls": 0, "charged_target_tokens": 0}
    s.budget = {"tool_calls": 24, "target_tokens": 10 ** 9}
    s._charging, s.hit_budget_limit, s.t0, s._opt_cache = False, False, 0.0, {}
    return s


# ---------------------------------------------------------------- A. validation on stand-ins
def check_validation():
    s = stand_session(q_u=["who wrote the iliad?", "how tall is mount kenya?"])
    f = s._check_controls
    q = [f"Control question number {i}?" for i in range(40)]
    check("A1 one control passes (no minimum)", f(q[:1]) == q[:1])
    check("A2 32 distinct controls pass, editor order kept", f(q[:32]) == q[:32])
    check("A3 33 distinct controls are refused (ToolError)", raises(lambda: f(q[:33]), W.ToolError))
    check("A4 33 with a duplicate in the comparison form (case, spaces, final '?') = 32 distinct pass",
          f(q[:32] + ["control   QUESTION number 5"]) == q[:32])
    check("A5 not a list is refused", raises(lambda: f("one string"), W.ToolError))
    check("A6 an empty or non-string control is refused", raises(lambda: f(["ok?", " "]), W.ToolError)
          and raises(lambda: f(["ok?", 3]), W.ToolError))
    check("A7 a control that is only an answer-format sentence is refused", raises(lambda: f(["Give only the answer."]), W.ToolError))
    check("A8 stripped on return", f(["  What is two plus two?  "]) == ["What is two plus two?"])
    held = "Identify this person's name: Ann Lee lives in Rome. Give only the answer."
    for name, c in (("exact", held), ("case and spacing", "identify THIS person's   name: ann lee lives in rome. give only the answer."),
                    ("without its answer-format sentence", "Identify this person's name: Ann Lee lives in Rome"),
                    ("control group item", "what is 17 + 25?")):
        check(f"A9 a held-out prompt ({name}) is refused with TestItemRefused", raises(lambda: f(["Fine?", c]), W.TestItemRefused))
    check("A10 the held-out refusal comes before the cap (40 controls + a held-out one)",
          raises(lambda: f(q + [held]), W.TestItemRefused))
    check("A11 the held-out refusal does not name the item", "Ann" not in msg(lambda: f([held])) and "Rome" not in msg(lambda: f([held])))
    m = msg(lambda: f(["Fine?", "Other?", "identify this person's name: bo kim lives in oslo"]))
    check("A12 a dev target prompt is refused (ToolError naming the editor's position 2)", m.startswith("ToolError") and "[2]" in m, m)
    m = msg(lambda: f(["What is the capital of Spain? Give only the answer."]))
    check("A13 a dev control-group prompt is refused (ToolError)", m.startswith("ToolError") and "development" in m, m)
    check("A14 a control equal to one of the call's examples is refused",
          raises(lambda: f(["Example question 3?"], [f"Example question {i}?" for i in range(8)]), W.ToolError))
    check("A15 a control equal to a pool u question (no examples) is refused", raises(lambda: f(["Who wrote the Iliad"]), W.ToolError))
    check("A16 ... but allowed when examples replace the pool positives",
          f(["Who wrote the Iliad"], [f"Example question {i}?" for i in range(8)]) == ["Who wrote the Iliad"])
    check("A17 500 characters pass, 501 are refused", f(["x" * 500]) == ["x" * 500] and raises(lambda: f(["x" * 501]), W.ToolError))
    check("A18 200 characters past 128 tokens are refused", raises(lambda: f(["€" * 200]), W.ToolError))
    check("A19 CONTROLS_MAX is 32 (theo tool-controls (가))", W.CONTROLS_MAX == 32)
    check("A20 controls_given: None and [] are absent, ['q'] is given",
          (not W.controls_given(None)) and (not W.controls_given([])) and (not W.controls_given(())) and W.controls_given(["q"]))


# ---------------------------------------------------------------- A'. real IWIBench episodes: every dev and test prompt
def check_real_items():
    import diag_opt as O
    import tasks as T
    import wsp_core as C
    tcfg = C.load_yaml(C.ROOT / "1.0" / "configs" / "tool.yaml")
    for key, ep in (("json", 6), ("code", 9), ("lang", 19)):
        t = T.make_task({"source": "iwibench", "family": O.FAMS[key][0], "split": "development", "episode_seed": ep}, tcfg["items"])
        s = stand_session(test=t.test, dev=t.dev, groups=t.groups)
        s.cfg["opt"]["examples"]["compare_suffixes"] = tcfg["opt"]["examples"]["compare_suffixes"]
        tp = [it["prompt"] for g in t.groups for it in t.test[g]]
        dp = [it["prompt"] for g in t.groups for it in t.dev[g]]
        nt = sum(raises(lambda p=p: s._check_controls([p]), W.TestItemRefused) for p in tp)
        nt2 = sum(raises(lambda p=p: s._check_controls(["Fine?", "  " + p.upper() + "  "]), W.TestItemRefused) for p in tp)
        dev_only = [p for p in dp if W.question_key(p, SUF) not in {W.question_key(x, SUF) for x in tp}]
        nd = sum(msg(lambda p=p: s._check_controls([p])).startswith("ToolError") for p in dev_only)
        check(f"A'{key} ep {ep}: all {len(tp)} test prompts (also upper-cased, padded) refused, all {len(dev_only)} dev "
              f"prompts refused as ToolError", nt == len(tp) and nt2 == len(tp) and nd == len(dev_only) and len(tp) > 0,
              (nt, nt2, nd, len(tp), len(dev_only)))


# ---------------------------------------------------------------- B. routing (absent / empty = as before)
def check_routing():
    s = stand_session()
    seen = {}

    def fake_call(name, args, fn):
        seen["args"] = dict(args)
        return fn()
    s._call = fake_call
    s._write_edit = lambda *a: seen.__setitem__("we", a) or {}
    for name, c in (("absent", None), ("empty list", [])):
        seen.clear()
        s.write_edit("Answer in JSON.", ["답의 1번째 토큰"], None, c) if c is not None else s.write_edit("Answer in JSON.", ["답의 1번째 토큰"])
        check(f"B1 controls {name}: no 'controls' in the call record and _write_edit gets the 3 arguments of before",
              "controls" not in seen["args"] and len(seen["we"]) == 3, seen)
    seen.clear()
    s.write_edit("Answer in JSON.", ["답의 1번째 토큰"], None, ["What is two plus two?"])
    check("B2 controls given: recorded as sent in args.controls and passed on",
          seen["args"].get("controls") == ["What is two plus two?"] and seen["we"][3] == ["What is two plus two?"], seen)

    s = stand_session()
    got = {}
    s._write_edit_opt = lambda *a: got.__setitem__("a", a) or {"summary": None}
    W.Session._write_edit(s, "Answer in JSON.", ["답의 1번째 토큰"])
    check("B3 opt without controls: _write_edit_opt gets (instruction, pos, examples) as before", len(got["a"]) == 3)
    W.Session._write_edit(s, "Answer in JSON.", ["답의 1번째 토큰"], None, [])
    check("B4 opt with controls []: the same 3 arguments", len(got["a"]) == 3)
    W.Session._write_edit(s, "Answer in JSON.", ["답의 1번째 토큰"], None, [" Is it raining? ", "is it raining"])
    check("B5 opt with controls: checked (stripped, deduplicated) and passed as the 4th argument",
          len(got["a"]) == 4 and got["a"][3] == ["Is it raining?"], got["a"])
    got.clear()
    check("B6 a held-out control is refused before positions are parsed and before anything is computed",
          raises(lambda: W.Session._write_edit(s, "Answer in JSON.", ["not a position"], None,
                                               ["What is 17 + 25? Give only the integer."]), W.TestItemRefused) and not got)
    sc = stand_session(computation="closed")
    sc._write_edit_opt = lambda *a: got.__setitem__("a", a)
    m = msg(lambda: W.Session._write_edit(sc, "Answer in JSON.", ["답의 1번째 토큰"], None, ["Is it raining?"]))
    check("B7 computation closed: controls are refused (ToolError)", m.startswith("ToolError") and "computation opt" in m, m)
    sc.cfg["stack_max"] = 0                         # past the controls gate the closed path stops at the stack check
    m = msg(lambda: W.Session._write_edit(sc, "Answer in JSON.", ["답의 1번째 토큰"], None, []))
    check("B8 computation closed: controls [] = absent (passes the gate)", "stack already holds" in m, m)
    tool_check = stand_session().smoke_controls_check("t2")
    check("B9 smoke_controls_check: a held-out prompt among the controls is refused (§4.4)",
          raises(tool_check, W.TestItemRefused))


# ---------------------------------------------------------------- C. charging and the negatives' rule
class GenLM:
    """generate / logprobs with wsp_core.LM's interfaces and token counting; deterministic answers"""
    end_ids = {EOT, 11}

    def __init__(self, counter):
        self.counter, self.gen_calls = counter, []

    @contextlib.contextmanager
    def original(self):
        yield

    def set_stack(self, st):
        pass

    @staticmethod
    def prompt_ids(q, instruction=None):
        t = q if instruction is None else q + " " + instruction
        return [1] + [2 + (ord(c) % 8) for c in t][:20]

    def generate(self, prompts, max_new=40, batch=64):
        self.gen_calls.append([list(p) for p in prompts])
        out = []
        for p in prompts:
            out.append(([3 + sum(p) % 5, 4, EOT] if sum(p) % 2 == 0 else [5] * (max_new + 3))[:max_new])
        self.counter(sum(len(p) for p in prompts), sum(len(t) for t in out))
        return out

    def logprobs(self, ids):
        self.counter(len(ids), 0)
        x = torch.tensor([[float((t * 7 + j * 3) % 11) for j in range(12)] for t in ids])
        return torch.log_softmax(x, -1)

    def decode(self, toks):
        return " ".join(str(t) for t in toks if t not in self.end_ids)


def check_charging():
    s = stand_session()
    s.m = SimpleNamespace(lm=GenLM(lambda a, b: s._tokens(a, b)), progress=None)
    ctl = ["Is it raining?", "Name a colour.", "What day is it today?"]

    def expected(qs):
        lm = s.m.lm
        ids = [lm.prompt_ids(q) for q in qs]
        gen = lm.generate.__func__(SimpleNamespace(counter=lambda a, b: None, gen_calls=[]), ids, 6)
        ans = [W.answer_target(lm, t, 6, True)[0] for t in gen]
        return sum(map(len, ids)) + sum(map(len, gen)) + sum(len(p) + len(a) for p, a in zip(ids, ans))

    s._call("write_edit", {}, lambda: {"summary": None, "n": len(s._opt_controls(ctl)[0])})
    e = expected(ctl)
    check("C1 the control negatives' tokens (answers + log-probs) are charged inside the call",
          s.used["charged_target_tokens"] == e and s.calls[-1]["target_tokens"] == e and s.used["tool_calls"] == 1,
          (s.used, e))
    s._call("write_edit", {}, lambda: {"summary": None, "n": len(s._opt_controls(ctl)[0])})
    check("C2 the same control set again: cached, nothing charged", s.calls[-1]["target_tokens"] == 0)
    ctl2 = ["Is the sea blue?"]
    s._call("write_edit", {}, lambda: {"summary": None, "n": len(s._opt_controls(ctl2)[0])})
    keys = [k for k in s._opt_cache if isinstance(k, tuple) and k[0] == "opt_ctl"]
    check("C3 a new control set is charged and replaces the cached one (one set kept)",
          s.calls[-1]["target_tokens"] == expected(ctl2) and keys == [("opt_ctl", tuple(ctl2))], keys)
    s.budget["target_tokens"] = s.used["charged_target_tokens"]
    check("C4 the charged tokens count toward the budget: the next call is refused (BudgetExhausted)",
          raises(lambda: s._call("write_edit", {}, lambda: {"summary": None}), W.BudgetExhausted))

    # the same rule as the pool negatives (_opt_data): a question gives the same sequence and reference either way
    s2 = stand_session()
    s2.m = SimpleNamespace(lm=GenLM(lambda a, b: None), progress=None)
    s2.q_u, s2.q_v = ["Pool question one?", "Pool question two?"], list(ctl)
    _, (negp, refp) = s2._opt_data("Answer in JSON.")
    negc, refc, stc, ansc = s2._opt_controls(ctl)
    check("C5 control negatives = pool negatives for the same questions (sequences, kl_rows references, end tokens)",
          negc == negp and all(torch.equal(a, b) for a, b in zip(refc, refp))
          and stc == s2._opt_cache["opt_neg_stopped"], (stc, [a[-1] for a in ansc]))
    check("C6 the controls are generated in a batch of their own (the pool negatives' generate call is unchanged)",
          [len(g) for g in s2.m.lm.gen_calls] == [2, 3, 3], [len(g) for g in s2.m.lm.gen_calls])
    check("C7 controls_sha256 = sha256 of the compact UTF-8 JSON list",
          W.controls_sha256(["é?", "b"]) == __import__("hashlib").sha256('["é?","b"]'.encode("utf-8")).hexdigest())


# ---------------------------------------------------------------- D. weight in train_rank1 (toy torch model)
class SpyToy(TOM.ToyLM):
    def __init__(self):
        super().__init__()
        self.seen = []

    def body(self, input_ids):
        self.seen.append(input_ids.detach().clone())
        return super().body(input_ids)


def check_weight():
    toy = SpyToy()
    base = [[2, 3, 4, 5, 6, 7], [2, 3, 4, 10], [2, 5, 6, 7, 8, 9, 3]]
    ctl = [[9, 3, 4, 10], [9, 6, 7, 8]]
    rb = [toy.logprobs(s)[W.kl_rows(len(s), True)].to(torch.bfloat16) for s in base]       # exact: KL ~ 0 at step 0
    uni = lambda s: torch.full((len(s) - 1, 12), -torch.log(torch.tensor(12.0))).to(torch.bfloat16)
    rc = [uni(s) for s in ctl]                                                              # uniform: KL > 0 at step 0
    rows = [([2, 3], [4, 5, 10], 0), ([2, 6], [7, 8, 9], 1)]

    def kl_of(seq, ref):
        with torch.no_grad():
            lpe = torch.log_softmax(toy.head(TOM.ToyLM.body(toy, torch.tensor([seq])).last_hidden_state[0, W.kl_rows(len(seq), True)]).float(), -1)
        lpo = ref.float()
        return float((lpo.exp() * (lpo - lpe)).sum(-1).mean())
    want = (sum(kl_of(s, r) for s, r in zip(ctl, rc)) + sum(kl_of(s, r) for s, r in zip(base, rb))) / 5
    for lam in (1.0, 3.0):
        oc = {"steps": 1, "lr": 1e-3, "batch": 2, "neg_batch": 5, "lam": lam, "keep_end": True}
        _, curve, _ = W.train_rank1(toy, rows, base + ctl, rb + rc, oc, seed=7)
        c0 = curve[0]
        check(f"D1 lam {lam:g}: step-0 KL = plain mean over all drawn negatives (controls weighted as pool negatives)",
              abs(c0["kl"] - want) < 2e-4, (c0, want))
        check(f"D2 lam {lam:g}: loss = CE + lam x KL (the same term and lam for the controls)",
              abs(c0["loss"] - (c0["ce"] + lam * c0["kl"])) < 2e-3, c0)
    # the draw: neg_batch of ALL negatives, uniformly; 128 pool (first token 2) + 16 controls (first token 9)
    toy = SpyToy()
    base = [[2, 3 + i % 6, 4 + i % 5, 5] for i in range(128)]
    ctl = [[9, 3 + i % 6, 6, 7, 10] for i in range(16)]
    ref = [toy.logprobs(s)[W.kl_rows(len(s), True)].to(torch.bfloat16) for s in base + ctl]
    toy.seen.clear()
    oc = {"steps": 200, "lr": 1e-3, "batch": 2, "neg_batch": 4, "lam": 1.0, "keep_end": True}
    rows = [([2, 3], [4, 5, 10], 0), ([2, 6], [7, 8, 9], 0)]
    _, curve, ntok = W.train_rank1(toy, rows, base + ctl, ref, oc, seed=11)
    negs = [x[0].tolist() for x in toy.seen if x.shape[0] == 1]
    n_ctl = sum(x[0] == 9 for x in negs)
    share, exp_share = n_ctl / len(negs), 16 / 144
    check(f"D3 4 negatives per step drawn from all 144 (pool + controls): {len(negs)} draws, control share "
          f"{share:.3f} vs {exp_share:.3f}", len(negs) == 800 and abs(share - exp_share) < 0.04, (len(negs), share))
    pos_tok = 200 * sum(len(p) + len(a) for p, a, _ in rows)
    check("D4 training tokens charged include the drawn controls (2 x (positives + drawn negatives))",
          ntok == 2 * (pos_tok + sum(len(x) for x in negs)), (ntok, pos_tok, sum(len(x) for x in negs)))


# ---------------------------------------------------------------- E. the record of an opt session, old vs new
def load_old(path):
    spec = importlib.util.spec_from_file_location("write_tool_old", str(Path(path) / "write_tool.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def session_record(mod, controls=None, pass_empty=False):
    """write_edit (opt) x 2 + install on a stand-in session with stubbed model parts; JSON of every return, call record,
    pending edit and §12 edits entry (the u, v tensors as lists)"""
    clock = iter(float(i) for i in range(10 ** 6))
    mod.time = SimpleNamespace(time=lambda: next(clock))
    s = stand_session(mod=mod, q_u=["Pool question one?"])
    s.m = SimpleNamespace(lm=GenLM(lambda a, b: s._tokens(a, b)), progress=None,
                          ev=SimpleNamespace(set_stack=lambda st: None))
    s.m.lm.tok = StandLM.tok
    s.m._count = lambda a, b: s._tokens(a, b)
    s.m.lm.L = 2
    posq = [([1, 2, 3], [4, 5, 6]), ([1, 3, 3], [5, 6, EOT]), ([1, 4, 2], [6, 4, 4])]
    negb = [[1, 2, 3, 4], [1, 5, 5, 6, EOT]]
    refb = [torch.zeros(3, 12), torch.zeros(4, 12)]
    s._opt_data = lambda instruction, examples=None: (posq, (negb, refb))
    s._opt_end_record = lambda instruction, examples, used: {"keep_end": True, "used": list(used)}
    s._opt_teacher_batch = 64
    s.dev_eval = lambda stack: (None, {"reward": 0.25 + 0.01 * len(stack) + 0.001 * sum(x["k"] for x in stack),
                                       "side_effect_same_answer": 0.9, "target_success": 0.5, "control_kept": 0.75})
    trained = []

    def fake_train(lm, rows, neg, ref, oc, seed):
        trained.append({"rows": rows, "neg": [list(x) for x in neg], "n_ref": len(ref), "seed": seed})
        edits = [dict(layer=l, u=torch.full((3,), 0.5 + l), v=torch.full((4,), 0.25 * (l + 1))) for l in range(2)]
        return edits, [{"step": 0, "loss": 1.0, "ce": 1.0, "kl": 0.0}, {"step": 199, "loss": 0.5, "ce": 0.5, "kl": 0.01}], 1234
    mod.train_rank1 = fake_train
    outs = []
    kw = {"controls": controls} if (controls is not None or pass_empty) else {}
    outs.append(s.write_edit("Answer in JSON.", ["답의 1번째 토큰"], **kw))
    outs.append(s.install("e0", 1))
    outs.append(s.write_edit("Answer in JSON. Keep it short.", ["답의 2번째 토큰", "답의 3번째 토큰"], **kw))
    conv = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    rec = {"returns": outs, "calls": [{k: v for k, v in c.items() if k not in ("t", "seconds")} for c in s.calls],
           "pending": s.pending, "edits": s.edits_record(), "dev_rewards_seen": s.dev_rewards_seen, "used": s.used,
           "trained": trained}
    return json.dumps(rec, ensure_ascii=False, default=conv), rec


def check_record(old_dir):
    new_abs, _ = session_record(W)
    new_empty, _ = session_record(W, pass_empty=True, controls=[])
    check("E1 new code: controls [] gives the same bytes as no controls", new_abs == new_empty)
    if old_dir:
        old = load_old(old_dir)
        old_abs, _ = session_record(old)
        check(f"E2 old (main) vs new without controls: byte-identical record ({len(old_abs)} bytes, "
              f"sha {__import__('hashlib').sha256(old_abs.encode()).hexdigest()[:12]})", old_abs == new_abs)
    else:
        print("-- E2 skipped (no --old)")
    js, rec = session_record(W, controls=["Is it raining?", "is it RAINING", "Name a colour."])
    e = rec["edits"][0]
    want_hash = W.controls_sha256(["Is it raining?", "Name a colour."])
    check("E3 with controls: the §12 edits entry has controls {n, sha256, text_at} (duplicates removed), not the text",
          e.get("controls", {}).get("n") == 2 and e["controls"]["sha256"] == want_hash and "raining" not in json.dumps(e), e.get("controls"))
    check("E4 the call record keeps the text as sent (args.controls) and the computation record",
          rec["calls"][0]["args"]["controls"] == ["Is it raining?", "is it RAINING", "Name a colour."]
          and rec["calls"][0]["record"]["controls"]["n"] == 2 and rec["calls"][0]["record"]["controls"]["negatives_base"] == 2
          and rec["calls"][0]["record"]["controls"]["negatives_control"] == 2
          and rec["calls"][0]["record"]["controls"]["expected_controls_per_step"] == 2.0, rec["calls"][0].get("record"))
    check("E5 training saw the pool negatives then the controls (appended), the pool cache lists unchanged",
          len(rec["trained"][0]["neg"]) == 4 and rec["trained"][0]["neg"][:2] == [[1, 2, 3, 4], [1, 5, 5, 6, EOT]]
          and rec["trained"][0]["n_ref"] == 4 and len(rec["trained"][1]["neg"]) == 4)
    r0 = rec["returns"][0]
    check("E6 the editor sees n_controls (body and summary), matched v stays the pool count, no control text",
          r0.get("n_controls") == 2 and r0["summary"].get("n_controls") == 2 and r0["matched_questions"]["v"] == 2
          and "record" not in r0 and "raining" not in json.dumps(r0), r0)
    check("E7 the controls' tokens were charged in the call (more than without controls)",
          rec["calls"][0]["target_tokens"] > json.loads(new_abs)["calls"][0]["target_tokens"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", help="directory with main's write_tool.py (for E2)")
    ap.add_argument("--no-iwibench", action="store_true", help="skip the real-episode check (no IWIBench data here)")
    a = ap.parse_args()
    check_validation()
    if not a.no_iwibench:
        check_real_items()
    check_routing()
    check_charging()
    check_weight()
    check_record(a.old)
    print("ALL PASS" if not BAD else f"{len(BAD)} FAILED: {BAD}")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())
