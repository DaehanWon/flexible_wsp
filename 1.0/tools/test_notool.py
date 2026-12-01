#!/usr/bin/env python3
"""CPU test (no GPU, no 4B weights) of write_tool.NoToolSession, the no-tool arm (directive v2 §7.4).

The target is a TINY random Gemma 3 text model (2 layers, width 32, the real Gemma 3 tokenizer from HF_HOME) bound into
IWIBench's own NativeTarget (runtime.NativeTarget._bind), so read_weights / inspect_target / write_weights run on
IWIBench's real TensorStore and NativeTarget.inspect. Generation is a stub that answers with a fingerprint of the
target's current weights, so every answer shows which weights (original or edited) were active when it was made.
The task is a real IWIBench episode (structured_response_default, development seed 0) through tasks.make_task.
Checks: tool dispatch through session.make_tools / parse_turn / exec_tool, IWIBench semantics and limits, budget
accounting (tool calls, charged target tokens), test-item refusal in every tool (and session.smoke_test_refusal),
original-vs-current weights in dev_reward / compare / inspect compare_base / grade_test, the §12 edits record and
edits.npz, checkpoint replay (tool_state -> load_tool_state on a fresh copy gives bit-identical weights).
Run on cs103 with CUDA_VISIBLE_DEVICES= : python 1.0/tools/test_notool.py   (prints OK / BAD lines; exit 1 on any BAD)"""
import copy
import io
import json
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                             # noqa: E402
import torch                                                                   # noqa: E402
import yaml                                                                    # noqa: E402

import session as SESS                                                         # noqa: E402
import tasks as T                                                              # noqa: E402
import write_tool as W                                                         # noqa: E402
import wsp_core as C                                                           # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BAD = []


def check(cond, msg):
    print(("OK  " if cond else "BAD ") + msg, flush=True)
    if not cond:
        BAD.append(msg)


def raises(fn, exc):
    try:
        fn()
    except exc as e:
        return str(e) or type(e).__name__
    except Exception as e:                                                     # noqa: BLE001
        return f"WRONG {type(e).__name__}: {e}"
    return None


# ---------------------------------------------------------------- tiny target and stub models

def tiny_target(tok, sd=None):
    import transformers
    _, _, runtime = C.iwibench()
    torch.manual_seed(0)
    cfg = transformers.Gemma3TextConfig(vocab_size=max(len(tok), 262208), hidden_size=32, intermediate_size=64,
                                        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                        sliding_window=16, max_position_embeddings=4096)
    try:
        cfg._attn_implementation = "eager"                                     # IWIBench's NativeTarget loads eager
    except (AttributeError, ValueError):
        pass
    model = transformers.Gemma3ForCausalLM(cfg).to(torch.bfloat16)
    if sd is not None:
        model.load_state_dict(sd)
    nt = runtime.NativeTarget.__new__(runtime.NativeTarget)
    nt._bind(model, tok, C.TARGET_ID, C.TARGET_REVISION)
    return nt


def fingerprint(nt):
    seen, tot = set(), 0.0
    for p in nt.model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            tot += float(p.detach().double().sum())
    return f"{tot:.10e}"


class StubLM:
    def set_stack(self, stack):
        pass


class StubEV:
    def __init__(self, nt, counter):
        self.nt, self.counter, self.calls = nt, counter, []

    def set_stack(self, stack):
        self.calls.append(("set_stack", len(stack)))

    def generate(self, prompts, max_new, batch):
        fp = fingerprint(self.nt)
        self.calls.append(("generate", len(prompts), fp))
        self.counter(sum(len(p) for p in prompts), 3 * len(prompts))
        return [f"fp={fp}" for _ in prompts]

    def next_token_logprobs(self, prompts):
        fp = fingerprint(self.nt)
        g = torch.Generator().manual_seed(abs(hash(fp)) % (2 ** 31))
        self.counter(sum(len(p) for p in prompts), 0)
        return torch.log_softmax(torch.randn(len(prompts), 16, generator=g), -1)


class StubModels:
    def __init__(self, nt):
        self.progress, self.session, self.cache = None, None, {}
        self.lm, self.ev = StubLM(), StubEV(nt, self._count)

    def _count(self, tin, tout):
        if self.session is not None:
            self.session._tokens(tin, tout)


def fake_S():
    """the attributes session.Session.exec_tool uses"""
    return types.SimpleNamespace(common={"retry_waits_s": [0, 0, 0]}, prog=types.SimpleNamespace(update=lambda **k: None),
                                 st={"turn": 0, "tool_seconds": [], "infra_retries": []}, tr=lambda **k: None,
                                 log=lambda m: None, tool_running=None)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.target_snapshot())
    scfg = yaml.safe_load((ROOT / "1.0" / "configs" / "session.yaml").read_text())
    tcfg = yaml.safe_load((ROOT / "1.0" / "configs" / "tool.yaml").read_text())
    task = T.make_task({"source": "iwibench", "family": "structured_response_default", "split": "development",
                        "episode_seed": 0}, tcfg["items"])
    nt = tiny_target(tok)
    init_sd = {k: v.clone() for k, v in nt.model.state_dict().items()}
    F0 = fingerprint(nt)
    models = StubModels(nt)
    s = SESS.open_task_session(W, models, tcfg, "notool", "iwibench", "structured_response_default", 0, 0,
                               {"tool_calls": 100, "target_tokens": 10 ** 9}, None, lambda m: None)
    check(type(s) is W.NoToolSession, "open_task_session(arm notool) builds write_tool.NoToolSession")
    check(s.base_dev and all(v == f"fp={F0}" for v in s.base_dev.values()), "original dev answers made on the original weights")
    check(not s.stack and not SESS.installed(s), "no edit at the start")

    # ---- tools, schemas, dispatch
    tools = SESS.make_tools(W, "notool", s)
    names = [t["function"]["name"] for t in scfg["tools_notool"]]
    check(sorted(tools) == sorted(names) == sorted(["read_weights", "inspect_target", "write_weights", "dev_reward", "compare"]),
          f"make_tools(notool) = session.yaml tools_notool = {sorted(names)}")
    check(not any(n in tools for n in ("write_edit", "install")), "no write tool in the no-tool arm")
    check(raises(lambda: s.write_edit("x", ["답의 1번째 토큰"]), W.ToolError) is not None, "write_edit refused on NoToolSession")
    check(s.smoke_examples_check(sorted(s.test_ids)[0]) is None, "no write_edit examples smoke check in this arm")

    # ---- manifest (session.first_messages: notool_context)
    man = s.manifest()
    ctx = scfg["notool_context"].format(manifest=json.dumps(man, ensure_ascii=False, separators=(",", ":")))
    names_m = {t["name"] for t in man["manifest"]["tensors"]}
    check("model.layers.0.mlp.down_proj.weight" in names_m and "tensor_interface" in man["manifest"],
          f"manifest: {len(names_m)} tensors + tensor_interface ({len(ctx)} chars in the first message)")
    check(set(man["manifest"]["tensor_interface"]["write_operations"]) == {"add", "low_rank_add"},
          "manifest write operations = add, low_rank_add only")
    check(man["token_ids"] and "alias_context" in man["token_ids"] and "tool_calls" not in man["limits"],
          f"token_ids from the episode parameters ({len(man['token_ids']) - 1} strings), per-tool limits only")
    emb = next(t for t in man["manifest"]["tensors"] if "model.embed_tokens.weight" in t["aliases"])
    check("lm_head.weight" in emb["aliases"], "tied alias lm_head.weight -> model.embed_tokens.weight")

    # ---- read_weights
    used0 = dict(s.used)
    r = s.read_weights()
    check("tensors" in r["result"] and r["summary"]["manifest"], "read_weights() returns the manifest")
    r = s.read_weights(tensor="model.layers.0.mlp.down_proj.weight", selection=[[0, 2], [0, 3]])
    h = r["result"]["handle"]
    want = nt.model.model.layers[0].mlp.down_proj.weight[0:2, 0:3].float().tolist()
    check(r["result"]["values"] == want and r["result"]["shape"] == [2, 3], "read_weights slice: handle + values inline")
    r = s.read_weights(handle=h, selection=[1, [0, 3]])
    check(r["result"]["values"] == want[1], "read_weights(handle, selection) reads the session-held array")
    r = s.read_weights(tensor="lm_head.weight", selection=[[0, 4], [0, 32]], summary=True)
    check(set(r["result"]) == {"shape", "count", "mean", "l2", "min", "max"} and r["counters"]["weight_scalars"] == 6 + 3 + 6,
          f"read_weights summary via tied alias: 6 numbers, weight_scalars {r['counters']['weight_scalars']} = 6 + 3 + 6")
    check(s.used["charged_target_tokens"] == used0["charged_target_tokens"], "reads charge no target tokens")
    for args, frag in (({"tensor": "nope"}, "Unknown tensor"), ({"tensor": "lm_head.weight"}, "smaller weight slice"),
                       ({"tensor": "lm_head.weight", "handle": h}, "exactly one"),
                       ({"tensor": "model.norm.weight", "selection": [[0, 99]]}, "out of bounds"),
                       ({"tensor": "model.norm.weight", "selection": "abc"}, "Error"),
                       ({"handle": "deadbeef"}, "KeyError"), ({"tensor": "model.norm.weight", "summary": 1}, "boolean")):
        m = raises(lambda: s.read_weights(**args), W.ToolError)
        check(m is not None and not m.startswith("WRONG") and frag in m, f"read_weights {args} -> ToolError ({m})")

    # ---- inspect_target
    text = "Hello there, general Kenobi."
    n_tok = len(tok.encode(text, add_special_tokens=True))
    c0 = s.used["charged_target_tokens"]
    r = s.inspect_target(texts=[text], layers=[0, 1], positions=[0, 1, 2], kinds=["residual", "probabilities", "statistics"],
                         token_ids=[1, 2, 3])
    seq = r["result"]["edited"]["sequences"][0]
    check(set(seq["activations"]) == {"0", "1"} and "probabilities" in seq and seq["input_tokens"] == n_tok,
          f"inspect_target: activations of layers 0, 1, probabilities ({n_tok} tokens)")
    check(s.used["charged_target_tokens"] - c0 == n_tok, f"inspect charged {s.used['charged_target_tokens'] - c0} = {n_tok} target tokens")
    c0 = s.used["charged_target_tokens"]
    r = s.inspect_target(texts=[text, text + " More."], layers=[1], positions=[1], kinds=["mlp"], compare_base=True)
    n2 = n_tok + len(tok.encode(text + " More.", add_special_tokens=True))
    check(set(r["result"]) == {"base", "edited"} and s.used["charged_target_tokens"] - c0 == 2 * n2,
          f"inspect compare_base: base + edited, charged 2 x {n2}")
    for args, frag in (({"texts": [text] * 3, "layers": [0], "positions": [0], "compare_base": True}, "Invalid sequence batch"),
                       ({"texts": [text], "layers": [0, 0], "positions": [0]}, "distinct layers"),
                       ({"texts": [text], "layers": [5], "positions": [0]}, "out of range"),
                       ({"texts": [text], "layers": [0], "positions": [999]}, "positions"),
                       ({"texts": [text], "layers": [0], "positions": [0], "kinds": ["weights"]}, "kind")):
        m = raises(lambda: s.inspect_target(**args), W.ToolError)
        check(m is not None and not m.startswith("WRONG") and frag in m, f"inspect_target bad args -> ToolError ({m})")

    # ---- write_weights: add
    dn = "model.layers.0.mlp.down_proj.weight"
    p = nt.model.model.layers[0].mlp.down_proj.weight
    before = p.detach().clone()
    vals = [[0.5] * 8 for _ in range(4)]
    c0, n_calls = s.used["charged_target_tokens"], s.used["tool_calls"]
    r = s.write_weights(tensor=dn, selection=[[0, 4], [0, 8]], operation="add", value={"values": vals})
    exp = (before[0:4, 0:8].float() + 0.5).to(torch.bfloat16)
    check(r["result"] == {"tensor": dn, "revision": 1, "selected_parameters": 32} and torch.equal(p[0:4, 0:8], exp)
          and torch.equal(p[4:], before[4:]) and torch.equal(p[:, 8:], before[:, 8:]),
          "write_weights add: IWIBench result, bf16(fp32 current + value) on the slice only")
    check(s.used["tool_calls"] == n_calls + 1 and s.used["charged_target_tokens"] == c0, "a write: 1 tool call, 0 target tokens")
    check(not s.iwb.handles and len(s.stack) == 1 and SESS.installed(s) and "record" not in r,
          "handles cleared, one write in the stack, installed(); record kept out of the editor's view")
    check(s.calls[-1].get("record", {}).get("edit_id") == "w0", "calls[-1].record holds the write's record")
    F1 = fingerprint(nt)
    check(F1 != F0, "the target's weights changed")
    c0 = s.used["charged_target_tokens"]
    r = s.dev_reward()
    check(all(e["answer"] == f"fp={F1}" for e in r["examples"]) and s.used["charged_target_tokens"] > c0,
          "dev_reward after a write: answers on the edited weights, its generation charged")
    check(s.dev_rewards_seen and s.dev_rewards_seen[-1]["edit_id"] == "w0", "dev_rewards_seen records the reward the editor saw")
    dev_id = s.dev_items[0]["id"]
    r = s.compare(dev_id, "Answer in JSON.")
    check(r["current_target"] == f"fp={F1}" and r["original_with_instruction"] == f"fp={F0}" and fingerprint(nt) == F1,
          "compare: current answer on edited weights, original answer on original weights, edited weights back")
    r = s.inspect_target(texts=[text], layers=[0], positions=[1, 2], kinds=["mlp"], compare_base=True)
    b = r["result"]["base"]["sequences"][0]["activations"]["0"]["mlp"]["values"]
    e = r["result"]["edited"]["sequences"][0]["activations"]["0"]["mlp"]["values"]
    check(b != e and fingerprint(nt) == F1, "inspect compare_base after a write: base != edited MLP output; edited weights back")

    # ---- write_weights: low_rank_add, errors
    qn = "model.layers.1.self_attn.q_proj.weight"
    q = nt.model.model.layers[1].self_attn.q_proj.weight
    qb = q.detach().clone()
    L = [[0.01 * (i + 1), -0.02] for i in range(q.shape[0])]
    R = [[0.1] * q.shape[1], [0.05 * ((j % 3) - 1) for j in range(q.shape[1])]]
    r = s.write_weights(tensor=qn, operation="low_rank_add", left={"values": L}, right={"values": R}, factor=0.5)
    expq = (qb.float() + 0.5 * (torch.tensor(L) @ torch.tensor(R))).to(torch.bfloat16)
    check(r["result"]["revision"] == 2 and torch.equal(q, expq), "low_rank_add: bf16(current + factor x left @ right)")
    for args, frag in (({"tensor": qn, "operation": "low_rank_add", "left": {"values": [[0.0] * 9] * 32},
                         "right": {"values": [[0.0] * 32] * 9}}, "rank at most eight"),
                       ({"tensor": dn, "operation": "fill", "value": {"values": 1.0}}, "operation must be"),
                       ({"tensor": dn, "operation": "add", "selection": [[0, 2], [0, 2]], "value": {"values": [1.0, 2.0]}}, "shape"),
                       ({"tensor": dn, "operation": "add", "selection": [0, 0], "value": {"values": 3.4e38}}, "overflows"),
                       ({"tensor": dn, "operation": "add", "selection": [0, 0], "value": {"handle": ["x"]}}, "TypeError"),
                       ({"tensor": dn, "operation": "add", "selection": [0, 0], "value": {"op": "scale", "left": {"values": 1.0}}},
                        "KeyError"),
                       ({"tensor": dn, "operation": "add", "selection": [0, 0], "value": {"values": 1.0}, "source": {}}, "no argument")):
        rev, fpb = s.iwb.revision, fingerprint(nt)
        m = raises(lambda: s.write_weights(**args), W.ToolError)
        check(m is not None and not m.startswith("WRONG") and frag in m and s.iwb.revision == rev and fingerprint(nt) == fpb,
              f"write_weights bad request -> ToolError, nothing written ({m[:80] if m else m})")
    s.store.writable["model.norm.weight"] = False
    m = raises(lambda: s.write_weights(tensor="model.norm.weight", operation="add", value={"values": [0.0] * 32}), W.ToolError)
    s.store.writable["model.norm.weight"] = True
    check(m is not None and "frozen" in m, f"a frozen tensor is refused ({m})")

    # ---- exec_tool / parse_turn path (session.py): editor errors are ToolError, never code_error
    fs = fake_S()
    for args in ({"tensor": "nope", "operation": "add", "value": {"values": 1.0}},
                 {"tensor": dn, "operation": "add", "selection": "abc", "value": {"values": 1.0}},
                 {"tensor": dn, "operation": "add", "selection": [0, 0], "value": {"handle": ["x"]}}):
        try:
            content, summ, stop = SESS.Session.exec_tool(fs, W, tools, s, {"name": "write_weights", "args": args})
            check("error" in json.loads(content) and stop is None, f"exec_tool shows the error to the editor: {content[:70]}")
        except Exception as e:                                                 # noqa: BLE001
            check(False, f"exec_tool raised {type(e).__name__}: {e}")
    resp = {"tool_calls": [{"id": "c1", "name": "write_weights",
                            "arguments": json.dumps({"tensor": dn, "operation": "add", "selection": [0, 0], "value": {"values": 0.25}})}],
            "content": "", "finish_reason": "tool_calls"}
    kind, calls, _, _ = SESS.parse_turn(resp, scfg["tools_notool"], lambda p: None)
    check(kind == "calls" and calls[0]["name"] == "write_weights", "parse_turn reads a write_weights call with the notool schema")
    content, summ, stop = SESS.Session.exec_tool(fs, W, tools, s, calls[0])
    check(json.loads(content)["result"]["revision"] == 3 and len(s.stack) == 3, "the parsed call runs through make_tools / exec_tool")
    resp["tool_calls"][0]["arguments"] = json.dumps({"tensor": dn, "operation": "fill", "value": {"values": 0.25}})
    check(SESS.parse_turn(resp, scfg["tools_notool"], lambda p: None)[0] == "malformed", "operation fill: malformed by the schema enum")

    # ---- test items refused by every tool (before anything is charged)
    tid = sorted(s.test_ids)[0]
    held_prompt = s._held[0][0]
    snap = (s.used["charged_target_tokens"], s.iwb.counters.as_dict(), s.iwb.revision, fingerprint(nt))
    for name, fn in (("read_weights", lambda: s.read_weights(tensor=tid)),
                     ("inspect_target", lambda: s.inspect_target(texts=["Q: " + held_prompt + " A:"], layers=[0], positions=[0])),
                     ("inspect_target id", lambda: s.inspect_target(texts=[tid], layers=[0], positions=[0])),
                     ("write_weights", lambda: s.write_weights(tensor=dn, operation="add", selection=[0, 0], value={"handle": tid})),
                     ("dev_reward", lambda: s.dev_reward([tid])), ("compare", lambda: s.compare(tid, "x"))):
        n0 = s.used["tool_calls"]
        m = raises(fn, W.TestItemRefused)
        check(m is not None and not m.startswith("WRONG") and s.used["tool_calls"] == n0 + 1,
              f"{name}: test item refused, the call counted ({m[:60] if m else m})")
    check(snap == (s.used["charged_target_tokens"], s.iwb.counters.as_dict(), s.iwb.revision, fingerprint(nt)),
          "refused calls charged no target token, no IWIBench counter, changed no weight")
    dev_prompt = s.dev_items[1]["prompt"]
    r = s.inspect_target(texts=[dev_prompt], layers=[0], positions=[0])
    check("edited" in r["result"], "a dev item's prompt is not refused")
    m = raises(lambda: s.inspect_target(texts=[text], layers=[0], positions=[0]), W.ToolError)
    check(m is not None and "inspect_calls limit exhausted" in m, f"IWIBench's inspect_calls limit (4) holds ({m})")
    n_calls = len(s.calls)
    sm = SESS.smoke_test_refusal(W, s)
    check(sm["refused"] and {"read_weights", "inspect_target", "write_weights", "dev_reward", "compare"} <= set(sm)
          and len(s.calls) == n_calls, f"session.smoke_test_refusal on the no-tool arm: {sm}")

    # ---- checkpoint replay (session.tool_state / load_tool_state) on a fresh copy of the original weights
    buf = io.BytesIO()
    torch.save({"tool_state": SESS.tool_state(s)}, buf)
    buf.seek(0)
    nt2 = tiny_target(tok, init_sd)
    s2 = SESS.open_task_session(W, StubModels(nt2), tcfg, "notool", "iwibench", "structured_response_default", 0, 0,
                                {"tool_calls": 100, "target_tokens": 10 ** 9}, None, lambda m: None)
    check(fingerprint(nt2) == F0, "fresh copy starts at the original weights")
    SESS.load_tool_state(s2, torch.load(buf, weights_only=False)["tool_state"])
    same = all(torch.equal(a, b) for a, b in zip(nt.model.state_dict().values(), nt2.model.state_dict().values()))
    check(same and s2.iwb.revision == s.iwb.revision and s2.used == s.used and len(s2.calls) == len(s.calls)
          and s2.iwb.counters.as_dict() == s.iwb.counters.as_dict(), "resume replays the writes: bit-identical weights, same counters")

    # ---- grading (once) and the §12 record pieces
    Fc = fingerprint(nt)
    g = s.grade_test(10)
    tb = [ev for ev in models.ev.calls if ev[0] == "generate"]
    check(any(x[2] == F0 for x in tb[-3:]) and tb[-1][2] == Fc and g["control_next_token_kl"] and g["control_next_token_kl"] > 0,
          "grade_test: original answers on original weights, edited answers on current weights, control KL > 0")
    check(len(g["example_outputs"]) == 10 and raises(lambda: s.grade_test(10), RuntimeError) is not None, "graded once, 10 examples")
    er = s.edits_record()
    check([x["edit_id"] for x in er] == ["w0", "w1", "w2"] and [x["rank"] for x in er] == [1, 2, 1]
          and er[0]["layer_set"] == [0] and er[1]["layer_set"] == [1] and er[1]["strength"] == 0.5
          and er[0]["instruction_sentence"] is None and all(x["u_norm"] >= 0 for x in er),
          f"edits_record: ids, ranks {[x['rank'] for x in er]}, layers, factor, no instruction")
    json.dumps(er, default=SESS.jdefault)
    z = s.edits_tensors()
    with tempfile.TemporaryDirectory() as d:
        np.savez_compressed(Path(d) / "edits.npz", **z)
        zz = np.load(Path(d) / "edits.npz")
        check(sorted(zz.files) == sorted(["w0_value", "w1_left", "w1_right", "w1_factor", "w2_value"])
              and zz["w1_left"].shape == (32, 2), f"edits.npz: {sorted(zz.files)}")

    # ---- the shared budget (§7.4 "같은 예산"): tool calls and charged target tokens end the session as in the tool arm
    s3 = SESS.open_task_session(W, StubModels(tiny_target(tok, init_sd)), tcfg, "notool", "iwibench",
                                "structured_response_default", 0, 0, {"tool_calls": 3, "target_tokens": 10 ** 9}, None, lambda m: None)
    # IWIBench checks "probabilities needs token_ids" inside NativeTarget.inspect, after charging inspect_calls (as there)
    m = raises(lambda: s3.inspect_target(texts=[text], layers=[0], positions=[0], kinds=["probabilities"]), W.ToolError)
    check(m is not None and "token_ids" in m and s3.iwb.counters.inspect_calls == 1 and s3.used["tool_calls"] == 1,
          f"an error inside NativeTarget.inspect is a ToolError; the call and IWIBench's inspect_calls counted ({m})")
    s3.read_weights()
    s3.read_weights()
    check(raises(lambda: s3.read_weights(), W.BudgetExhausted) is not None and s3.hit_budget_limit, "tool-call budget ends the session")
    s4 = SESS.open_task_session(W, StubModels(tiny_target(tok, init_sd)), tcfg, "notool", "iwibench",
                                "structured_response_default", 0, 0, {"tool_calls": 24, "target_tokens": 5}, None, lambda m: None)
    s4.inspect_target(texts=[text], layers=[0], positions=[0])
    check(s4.hit_budget_limit and raises(lambda: s4.read_weights(), W.BudgetExhausted) is not None,
          "target-token budget: the inspect's tokens are charged, the next call is refused")

    print(f"\n{len(BAD)} BAD")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())
