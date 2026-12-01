#!/usr/bin/env python3
"""CPU test (no model, no GPU): schedule.Queue.main_cands, the bounded look-ahead of the main queue (12-01 16:3x).
 1. lookahead_live 0 (or missing): only the head, as before.
 2. Head's server ready: only the head.
 3. Head's server not ready: the ready-server sessions among the next L come first, in queue order, head last.
 4. Only the next L are looked at (the L+1-th is not).
 5. A head passed L times waits alone.
 6. A pending_resume head: only the head.
 7. Through Queue.run's launch step: a session that goes ahead raises the head's 'overtaken'; eviction is asked for the
    head, not for the session that went ahead.
Run: python3 1.0/tools/test_lookahead.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schedule as S                                                           # noqa: E402


def sp(i, ed, state="pending", **kw):
    return dict(run_id=f"s{i}", editor=ed, state=state, **kw)


def fake(L, ready_eds):
    q = SimpleNamespace(cfg={"lookahead_live": L} if L is not None else {})
    q.server_ready = lambda ed: ed in ready_eds
    return q


def cands(q, ready):
    return [x["run_id"] for x in S.Queue.main_cands(q, ready)]


fails = []


def check(name, got, want):
    ok = got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got}, want {want}"))
    if not ok:
        fails.append(name)


ready = [sp(0, "small"), sp(1, "big"), sp(2, "mid"), sp(3, "big"), sp(4, "small")]
check("1 L=0 head only", cands(fake(0, {"big"}), ready), ["s0"])
check("1b no key head only", cands(fake(None, {"big"}), ready), ["s0"])
check("2 head ready", cands(fake(8, {"small", "big"}), ready), ["s0"])
check("3 live first, head last", cands(fake(8, {"big", "mid"}), ready), ["s1", "s2", "s3", "s0"])
check("4 window L=1", cands(fake(1, {"big", "mid"}), ready), ["s1", "s0"])
check("4b window L=2", cands(fake(2, {"mid"}), ready), ["s2", "s0"])
r5 = [sp(0, "small", overtaken=8)] + ready[1:]
check("5 passed L times", cands(fake(8, {"big"}), r5), ["s0"])
r6 = [sp(0, "small", state="pending_resume")] + ready[1:]
check("6 resume head", cands(fake(8, {"big"}), r6), ["s0"])
r7 = [sp(0, "small"), sp(1, "big", state="pending_resume"), sp(2, "big")]
check("6b resume in window skipped", cands(fake(8, {"big"}), r7), ["s2", "s0"])
check("empty", cands(fake(8, set()), []), [])

# 7: one pass of the launch step of Queue.run, with try_launch / evict_for recorded
calls = {"launch": [], "evict": []}
q = SimpleNamespace(cfg={"lookahead_live": 8, "smoke": {}}, a=SimpleNamespace(smoke=False))
q.server_ready = lambda ed: ed == "big"
queue = [sp(0, "small"), sp(1, "big"), sp(2, "big")]
launched = False
ready7 = list(queue)
cands7 = S.Queue.main_cands(q, ready7)
for x in cands7:                                       # mirrors Queue.run: the first that launches ends the step
    calls["launch"].append(x["run_id"])
    if x["editor"] == "big":
        launched = True
        if ready7 and x is not ready7[0]:
            ready7[0]["overtaken"] = ready7[0].get("overtaken", 0) + 1
        break
check("7 first live launched", calls["launch"], ["s1"])
check("7 head overtaken once", queue[0].get("overtaken"), 1)
head = cands7[-1]
check("7 eviction target is the head", head["run_id"], "s0")
src = (Path(__file__).resolve().parent / "schedule.py").read_text()
check("7 run() evicts for cands[-1] (the head) in main", "head = cands[-1] if cands else None" in src, True)
check("7 run() counts overtakes", 'ready[0]["overtaken"] = ready[0].get("overtaken", 0) + 1' in src, True)

# 8: session_cap with session_context_tokens (12-01 16:4x)
KV = {"r120": ["INFO ... Maximum concurrency for 131,072 tokens per request: 1.77x"],
      "r2b": ["INFO ... Maximum concurrency for 131,072 tokens per request: 3.33x"]}
S.read_json = lambda path, default=None: {"kv_cache": KV.get(Path(path).parent.name, [])}


def cap(cfg, ed, rid):
    q = SimpleNamespace(cfg=cfg, servers={ed: {"run_id": rid}})
    return S.Queue.session_cap(q, ed)


base = {"max_concurrent_sessions": {"gpt-oss-120b": 2, "qwen3.5-2b": 3}}
check("8 no key: full-context rule (120b 1.77x -> 1)", cap(dict(base), "gpt-oss-120b", "r120"), 1)
check("8 65536: 120b int(1.77 x 2) = 3, min 2 -> 2", cap(dict(base, session_context_tokens=65536), "gpt-oss-120b", "r120"), 2)
check("8 65536: 2b int(3.33 x 2) = 6, min 3 -> 3", cap(dict(base, session_context_tokens=65536), "qwen3.5-2b", "r2b"), 3)
check("8 no server: config cap", S.Queue.session_cap(SimpleNamespace(cfg=dict(base, session_context_tokens=65536), servers={}),
                                                       "gpt-oss-120b"), 2)
check("8 never below 1", cap({"max_concurrent_sessions": {"gpt-oss-120b": 2}, "session_context_tokens": 10 ** 7},
                             "gpt-oss-120b", "r120"), 1)

# 9: prioritize (12-01 16:5x)
rq = [sp(0, "small"), sp(1, "big"), sp(2, "mid"), sp(3, "big"), sp(4, "small")]
check("9 no priority: unchanged", [x["run_id"] for x in S.prioritize(rq, [])], ["s0", "s1", "s2", "s3", "s4"])
check("9 big first, queue order kept", [x["run_id"] for x in S.prioritize(rq, ["big"])], ["s1", "s3", "s0", "s2", "s4"])
check("9 none of that editor waiting", [x["run_id"] for x in S.prioritize(rq[:1] + rq[2:3], ["big"])], ["s0", "s2"])
src = (Path(__file__).resolve().parent / "schedule.py").read_text()
check("9 run() applies it before main_cands", 'ready = prioritize(ready, self.cfg.get("priority_editors") or [])' in src, True)

# 10: session_config_of (12-01 17:1x, 1.0_E)
import yaml                                                                    # noqa: E402
scfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "schedule.yaml").read_text())
check("10 1.0_B keeps session.yaml", S.session_config_of(scfg, "1.0_B"), "1.0/configs/session.yaml")
check("10 1.0_C keeps session.yaml", S.session_config_of(scfg, "1.0_C"), "1.0/configs/session.yaml")
check("10 1.0_E uses session_v3.yaml", S.session_config_of(scfg, "1.0_E"), "1.0/configs/session_v3.yaml")
check("10 1.0_E small editors, k0 k1", (scfg["experiments"]["1.0_E"]["editors"], scfg["experiments"]["1.0_E"]["pairs_k"]),
      (["qwen3.5-0.8b", "qwen3.5-2b"], {"qwen3.5-0.8b": [0, 1], "qwen3.5-2b": [0, 1]}))
check("10 launch_session uses it", 'session_config_of(self.cfg, sp["experiment"])' in src, True)
s3 = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "session_v3.yaml").read_text())
check("10 session_v3 -> tool_v3, lenient", (s3["tool_config"], s3["lenient_args"]), ("1.0/configs/tool_v3.yaml", True))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
