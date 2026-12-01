#!/usr/bin/env python3
"""CPU test (no model, no GPU, no server): schedule.Queue session slots and server life while editor servers start,
serve and stop. nvidia-smi, run.py and the server processes are faked; every poll is one pass of Queue.run (dry_run).
 1. Incident 12-01 13:26 (1.0_smokeB_queue_v2): two editors' first sessions picked the same card; the slots were keyed
    by card, so the second overwrote the first and the next poll stopped the first editor's still-loading server.
 2. A slot that times out is released alone.
 3. Verifier 12-01 race: a cap-1 editor's session ends while its next one waits; the idle-server stop ran before the
    launch step and the next session was sent to the server it had just told to stop.
 4. A server told to stop takes no session and no second server of its editor starts beside it until it is gone.
 5. A server still loading holds its whole need on its card (vLLM takes the KV cache at the end of loading).
 6. Server ready but no room on its slot's card: the slot is kept until the card has room.
 7. Slot card not settled: the first session goes to another card and the slot is released.
 8-11. Idle servers, coordinator 12-01 "stop only when needed": (a) kept while room suffices, the editor's next session
    needs no reload; (b) memory short for the first candidate: ONE idle server (needed latest) is evicted, the card
    takes nothing until it is gone, then the session starts; also when the candidate's server has no room to start;
    (c) a server with a session running or a slot held is never evicted; (d) a server whose editor has nothing left
    is stopped at once.
 12. Simulation on the main-run config (configs/schedule.yaml placement, editors.yaml server needs, 30 shuffled
    sessions, servers and sessions taking memory over time): the 90% cap holds on every card in every poll, every
    session ends, no session meets a stopping server; prints mean concurrent sessions and server loads for main's rule,
    2d10520's rule and this rule.
Run: python3 1.0/tools/test_schedule_reserve.py"""
import contextlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                             # noqa: E402
import yaml                                                                    # noqa: E402

import schedule as S                                                           # noqa: E402

TOTAL = 81920                       # MiB of one card
NEED = 30 * 1024                    # one session (session_need_gib 30)
CAP = 0.9 * TOTAL                   # card_cap_fraction on an empty card
READY_LIMIT = 1800
A, B, C = "ed-a", "ed-b", "ed-c"
ALIVE = set()                       # run ids whose .lock PID counts as alive
FREE = {}                           # card uuid -> memory.free MiB (default: empty card)
S.lock_alive = lambda rid: rid in ALIVE
S.free_mib = lambda uuid: float(FREE.get(uuid, TOTAL))
S.current_code_hash = lambda: None                                             # run.py is never called


def setup(base, servers=None, session_cards=("GPU3",), util=None, caps=None, editors=(A, B), smoke=True):
    """a smoke queue with skip_ahead (as in 1.0_smokeB_queue_v2); default: A's server on GPU1, B's on GPU2, sessions on
    GPU3 only (an empty GPU3 holds two sessions under the 90% cap, not three); queue order e0 of each editor, then e1"""
    base.mkdir(parents=True)
    S.RUNS = base / "runs"
    ALIVE.clear()
    FREE.clear()
    ecfg = base / "editors.yaml"
    util = util or {A: 0.3, B: 0.5}
    ecfg.write_text(yaml.safe_dump({"common": {"server_ready_limit_s": READY_LIMIT},
                                    "editors": {e: {"gpu_memory_utilization": u} for e, u in util.items()}}))
    place = {"servers": servers or {A: "GPU1", B: "GPU2"}, "session_cards": list(session_cards)}
    cfg = {"editors_config": str(ecfg), "cards": {f"GPU{i}": f"u{i}" for i in range(1, 5)}, "card_total_mib": TOTAL,
           "card_cap_fraction": 0.9, "session_need_gib": NEED // 1024, "launch_settle_s": 600, "poll_s": 0,
           "max_concurrent_sessions": caps or {A: 2, B: 2}, "experiment": "1.0_B", "session_config": "x.yaml",
           "target": "t", "placement": place, "smoke": {"placement": place, "skip_ahead": True}}
    a = SimpleNamespace(smoke=smoke, dry_run=True, follow_pushes=False)      # dry_run: Queue.run makes one poll
    Q = S.Queue(a, cfg, base / "queue", {"git_commit": "TEST", "code_hash": "TEST"})
    Q.prog = base / "queue" / "progress.json"
    Q.launched = []
    Q.run_py = lambda args, rid: Q.launched.append((rid, args)) or 4242       # nothing is started
    queue = [S.spec("1.0_B", "tool", ed, {"task": "t", "episode_seed": i, "episode_id": f"e{i}", "seed": i, "k": i},
                    smoke=True) for i in (0, 1) for ed in editors]
    return Q, queue


def poll(Q, queue):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        Q.run(queue)
    return buf.getvalue()


def srv(Q, ed):
    return Q.servers[ed]["run_id"]


def set_server(Q, ed, state, alive=True):
    """the server run's server.json state, its lock, and run.py's manifest.json"""
    rid = srv(Q, ed)
    (S.RUNS / rid).mkdir(parents=True, exist_ok=True)
    S.write_json(S.RUNS / rid / "manifest.json", {"run_id": rid})
    S.write_json(S.RUNS / rid / "server.json", {"state": state})
    Q.servers[ed]["launched"] = time.time() - 300                              # past server_alive's 120 s grace
    (ALIVE.add if alive else ALIVE.discard)(rid)


def put(rid, name, obj):
    (S.RUNS / rid).mkdir(parents=True, exist_ok=True)
    S.write_json(S.RUNS / rid / name, obj)


def finish(sp):
    put(sp["run_id"], "result.json", {"status": "smoke"})


def stopped(Q, ed):
    return (S.RUNS / srv(Q, ed) / "stop").exists()


def sess(queue, ed, i):
    return [sp for sp in queue if sp["editor"] == ed][i]


def server_run_of(Q, sp):
    args = next(args for rid, args in Q.launched if rid == sp["run_id"])
    return args[args.index("--server-run") + 1]


def adopt(Q, ed, card, state="ready"):
    """a server of `ed` already up on `card` (as --adopt-servers would hand it over)"""
    Q.servers[ed] = {"run_id": f"srv-{ed}", "card": card, "launched": time.time() - 300}
    set_server(Q, ed, state)


def server_starts(Q):
    return [rid for rid, args in Q.launched if args[args.index("--kind") + 1] == "server"]


# ---------------------------------------------------------------- 12. simulation on the main-run config

class KeepQueue(S.Queue):
    """2d10520's rule (the docstring rule): an idle server stays while its editor has sessions waiting, never evicted"""
    def evict_for(self, sp, queue):
        return None


class StopQueue(S.Queue):
    """main's rule: a server is stopped as soon as no session of its editor runs and no slot is held (without main's
    race: here the stop comes after the launch step)"""
    def evict_for(self, sp, queue):
        return None

    def stop_idle(self, queue):
        running = {q["editor"] for q in queue if q["state"] == "running"}
        for ed in list(self.servers):
            if ed not in running and ed not in self.reserved and self.server_alive(ed):
                self.stop_server(ed)


# assumed server load times in polls of 20 s (weights first, KV cache at the end): 1-1.3 min small, 2 min 20b, 5 min 120b
LOAD_POLLS = {"qwen3.5-0.8b": 3, "qwen3.5-2b": 3, "qwen3.5-4b": 4, "gpt-oss-20b": 6, "gpt-oss-120b": 15}


PROFILES = {   # a session's memory in its polls after launch, as a fraction of session_need_gib, and whether it reports it
    "early": "60% in poll 1 (stage load), 100% from poll 2 (first editor turn); reports memory_reserved_gib_now",
    "late": "60%, then 45-55% from its first editor turn until poll 10, then its peak 100% (write_edit); reports it",
    "silent": "as late, but reports nothing (today's session.py: its Progress writes no memory_reserved_gib_now)",
}


def session_use(profile, age):
    if profile == "early":
        return 0.6 if age == 1 else 1.0
    return 0.6 if age == 1 else (0.45 + 0.1 * (age % 2) if age < 10 else 1.0)


def simulate(cls, base, n_pairs=6, limit=20000, profile="early"):
    """the 1.0_B queue of configs/schedule.yaml (main placement, strict queue order, five editors x n_pairs pairs,
    shuffled with order_seed) on fake cards whose memory.free is what the fake processes use: a server takes 40% of
    its need while loading and all of it when ready, and stops one poll after its stop file; a session's memory
    follows PROFILES[profile] (stage load in poll 1, the first editor turn from poll 2) and it ends after 30-90 polls
    (10-30 min, seeded). Returns the numbers per poll."""
    conf = S.ROOT / "1.0" / "configs"
    cfg = yaml.safe_load((conf / "schedule.yaml").read_text())
    base.mkdir(parents=True)
    S.RUNS = base / "runs"
    ALIVE.clear()
    FREE.clear()
    clock = [1.0e9]
    real_time = S.time
    S.time = SimpleNamespace(time=lambda: clock[0], sleep=lambda s: None)    # the queue's clock is the simulation's
    try:
        a = SimpleNamespace(smoke=False, dry_run=True, follow_pushes=False)
        Q = cls(a, cfg, base / "queue", {"git_commit": "SIM", "code_hash": "SIM"})
        Q.prog = base / "queue" / "progress.json"
        total = cfg["card_total_mib"]
        # 12-01 19:0x (main_13): the editors with sessions left at the hand-over (schedule.yaml plan.editors_left), else
        # all of 1.0_B (a plan's gpt-oss-120b and qwen3.5-2b have no session left and no room on the queue's card)
        editors = (cfg.get("plan") or {}).get("editors_left") or cfg["experiments"]["1.0_B"]["editors"]
        queue = [S.spec("1.0_B", "tool", ed, {"task": f"t{k}", "episode_seed": k, "episode_id": f"e{k}", "seed": k,
                                               "k": 0}, smoke=False)
                 for ed in editors for k in range(n_pairs)]
        queue = [queue[i] for i in np.random.default_rng(cfg["order_seed"]).permutation(len(queue)).tolist()]
        rng = np.random.default_rng(7)
        dur = {rid: int(rng.integers(30, 91)) for rid in sorted(sp["run_id"] for sp in queue)}
        procs, st = {}, {"loads": 0, "infra": 0, "max_frac": 0.0, "conc": []}

        def launch(args, rid):
            kind, ed = args[args.index("--kind") + 1], args[args.index("--editor") + 1]
            rd = S.RUNS / rid
            rd.mkdir(parents=True, exist_ok=True)
            S.write_json(rd / "manifest.json", {"run_id": rid})
            ALIVE.add(rid)
            p = {"kind": kind, "uuid": args[args.index("--gpus") + 1], "age": 0, "use": 0.0}
            if kind == "server":
                st["loads"] += 1
                S.write_json(rd / "server.json", {"state": "starting"})
                p.update(need=Q.server_need(ed), load=LOAD_POLLS[ed], state="starting")
            else:
                srv = args[args.index("--server-run") + 1]
                ok = srv in procs and procs[srv]["state"] == "ready" and not (S.RUNS / srv / "stop").exists()
                S.write_json(rd / "status.json", {"state": "running", "stage": "load"})
                p.update(need=cfg["session_need_gib"] * 1024, dur=dur.get(rid.removesuffix("_rq"), 60), ok=ok)
            procs[rid] = p
            return 4242
        Q.run_py = launch

        def tick():
            clock[0] += cfg["poll_s"]
            for rid, p in list(procs.items()):
                rd = S.RUNS / rid
                p["age"] += 1
                if p["kind"] == "server":
                    if p["state"] == "starting":
                        p["use"] = 0.4 * p["need"]
                        if p["age"] >= p["load"]:
                            p["state"], p["use"] = "ready", p["need"]
                            S.write_json(rd / "server.json", {"state": "ready"})
                    elif (rd / "stop").exists():
                        S.write_json(rd / "server.json", {"state": "stopped"})
                        ALIVE.discard(rid)
                        del procs[rid]
                elif not p["ok"]:                                  # sent to a server that is not serving
                    st["infra"] += 1
                    S.write_json(rd / "result.json", {"status": "infra_failed"})
                    ALIVE.discard(rid)
                    del procs[rid]
                else:
                    p["use"] = p["need"] * session_use(profile, p["age"])
                    if profile != "silent":
                        S.write_json(rd / "progress.json", {"memory_reserved_gib_now": p["use"] / 1024})
                    if p["age"] == 2:
                        S.write_json(rd / "status.json", {"state": "running", "stage": "turn 1: editor"})
                    if p["age"] >= p["dur"]:
                        S.write_json(rd / "result.json", {"status": "ok"})
                        S.write_json(rd / "status.json", {"state": "finished", "stage": "done"})
                        ALIVE.discard(rid)
                        del procs[rid]
            used = {}
            for p in procs.values():
                used[p["uuid"]] = used.get(p["uuid"], 0.0) + p["use"]
            for uuid in cfg["cards"].values():
                FREE[uuid] = total - used.get(uuid, 0.0)
                st["max_frac"] = max(st["max_frac"], used.get(uuid, 0.0) / total)
            st["conc"].append(sum(p["kind"] == "session" for p in procs.values()))

        final = ("done", "dropped", "infra_failed", "code_error")
        for n in range(limit):
            tick()
            poll(Q, queue)
            if all(sp["state"] in final for sp in queue):
                break
        st.update(polls=n + 1, finished=all(sp["state"] == "done" for sp in queue), sessions=len(queue),
                  evictions=Q.evictions, cap=cfg["card_cap_fraction"], hours=(n + 1) * cfg["poll_s"] / 3600,
                  mean_conc=float(np.mean(st["conc"])), editors=len({sp["editor"] for sp in queue}))
        return st
    finally:
        S.time = real_time


def main():
    results = []

    def check(name, fn):
        try:
            ok = bool(fn())
        except Exception as exc:
            ok, name = False, name + f" (raised {exc!r})"
        results.append(ok)
        print(f"{'ok ' if ok else 'BAD'} {name}")

    with tempfile.TemporaryDirectory() as td:
        print("-- 1. two editors' slots on one card (incident 13:26)")
        Q, queue = setup(Path(td) / "one")
        poll(Q, queue)
        check("poll 1: A's server starts with a slot on GPU3", lambda: {e: r["card"] for e, r in Q.reserved.items()} == {A: "GPU3"})
        check("the slot lasts the server's own ready limit + 120 s", lambda: Q.reserved[A]["until"] - time.time() > READY_LIMIT + 100)
        poll(Q, queue)
        check("poll 2: B's server starts with a slot on the same GPU3; A's slot is kept (was overwritten)",
              lambda: {e: r["card"] for e, r in Q.reserved.items()} == {A: "GPU3", B: "GPU3"} and set(Q.servers) == {A, B})
        check("held counts both slots: room on GPU3 for a third editor = cap - 2 sessions, and it gets no slot",
              lambda: Q.room("GPU3", "ed-c") == CAP - 2 * NEED and Q.pick_card("ed-c") is None)
        check("held leaves out the editor's own slot only", lambda: Q.room("GPU3", A) == CAP - NEED == Q.room("GPU3", B))
        check("queue.json 'reserved' is {editor: {card, mib, until}}",
              lambda: {e: (r["card"], r["mib"]) for e, r in
                       json.loads((Q.run_dir / "queue.json").read_text())["reserved"].items()} == {A: ("GPU3", NEED), B: ("GPU3", NEED)})
        set_server(Q, A, "loading")
        set_server(Q, B, "loading")
        log = poll(Q, queue)
        check("poll 3 (both servers still loading, 120 s grace over): neither server is stopped, both slots live",
              lambda: not stopped(Q, A) and not stopped(Q, B) and set(Q.reserved) == {A, B} and "stop " not in log)
        set_server(Q, B, "ready")
        poll(Q, queue)
        b0 = sess(queue, B, 0)
        check("poll 4 (B ready): B's first session takes its slot on GPU3; only B's slot is released, A's stays",
              lambda: b0["state"] == "running" and b0["card"] == "GPU3" and set(Q.reserved) == {A} and Q.reserved[A]["card"] == "GPU3")
        log = poll(Q, queue)
        check("poll 5 (A still loading): A's server is not stopped (its slot is live), B's is not (a session runs)",
              lambda: not stopped(Q, A) and not stopped(Q, B) and "stop " not in log)
        set_server(Q, A, "failed", alive=False)
        log = poll(Q, queue)
        check("poll 6 (A's server died): A's slot is released by itself; B's server is untouched",
              lambda: A not in Q.reserved and "reservation on GPU3 for ed-a released" in log and not stopped(Q, B))

        print("-- 2. one slot times out")
        Q, queue = setup(Path(td) / "two")
        poll(Q, queue)
        poll(Q, queue)
        set_server(Q, A, "loading")
        set_server(Q, B, "loading")
        (Q.reserved.get(A) or {})["until"] = time.time() - 1
        log = poll(Q, queue)
        check("timeout releases only A's slot; B's stays",
              lambda: set(Q.reserved) == {B} and "reservation on GPU3 for ed-a released" in log)
        check("neither server is stopped by the queue: both editors still have sessions waiting (A's own ready limit ends it)",
              lambda: not stopped(Q, A) and not stopped(Q, B))

        print("-- 3. cap-1 editor: one session ends while the next waits (verifier race)")
        Q, queue = setup(Path(td) / "race", caps={A: 1, B: 1})
        FREE["u2"] = 0.0                                                       # B's server never fits: B's sessions wait
        a0, a1 = sess(queue, A, 0), sess(queue, A, 1)
        poll(Q, queue)
        set_server(Q, A, "ready")
        poll(Q, queue)
        check("a0 runs on A's server (cap 1: a1 waits)", lambda: a0["state"] == "running" and a1["state"] == "pending")
        finish(a0)
        Q.last_launch.clear()                                                  # GPU3 settled
        log = poll(Q, queue)
        check("the poll that sees a0 done launches a1 on A's server and does not stop that server",
              lambda: a0["state"] == "done" and a1["state"] == "running" and server_run_of(Q, a1) == srv(Q, A)
              and not stopped(Q, A) and "stop " not in log)
        finish(a1)
        log = poll(Q, queue)
        check("once no A session is pending or running, A's idle server is stopped (B's sessions still wait)",
              lambda: a1["state"] == "done" and stopped(Q, A) and f"stop {srv(Q, A)}" in log
              and sess(queue, B, 0)["state"] == "pending")

        print("-- 4. a server told to stop")
        Q, queue = setup(Path(td) / "stopping", caps={A: 1, B: 1})
        FREE["u2"] = 0.0
        a0, a1 = sess(queue, A, 0), sess(queue, A, 1)
        poll(Q, queue)
        set_server(Q, A, "ready")
        poll(Q, queue)
        (S.RUNS / srv(Q, A) / "stop").write_text("x\n")                         # told to stop; server.json still ready
        finish(a0)
        Q.last_launch.clear()
        old, n = srv(Q, A), len(Q.launched)
        poll(Q, queue)
        check("a stopping server (server.json still ready) is not ready for a session; a1 waits",
              lambda: not Q.server_ready(A) and Q.server_stopping(A) and a1["state"] == "pending")
        check("no second A server starts beside the stopping one, no slot is taken",
              lambda: srv(Q, A) == old and len(Q.launched) == n and A not in Q.reserved)
        set_server(Q, A, "stopped", alive=False)
        Q.last_launch.clear()
        poll(Q, queue)
        check("once the old server is gone, a new A server starts with a slot",
              lambda: srv(Q, A) == old + "_2" and Q.reserved[A]["card"] == "GPU3")

        print("-- 5. a server still loading holds its whole need on its card")
        Q, queue = setup(Path(td) / "hold", servers={A: "GPU1", B: "GPU3"}, util={A: 0.3, B: 0.25}, editors=(B, A))
        bneed = 0.25 * TOTAL
        poll(Q, queue)                                                         # B's server starts on GPU3 with a slot there
        Q.servers[A] = {"run_id": "srvA", "card": "GPU1", "launched": time.time() - 300, "state": "ready"}
        set_server(Q, A, "ready")                                              # A: an adopted, ready server
        set_server(Q, B, "starting")
        Q.last_launch.clear()                                                  # launch_settle_s over, B still loading
        poll(Q, queue)
        check("while B's server loads on GPU3, room there for A = cap - B's slot - B's server need; no A session lands",
              lambda: Q.room("GPU3", A) == CAP - NEED - bneed and Q.room("GPU3", A) < NEED
              and all(sp["state"] == "pending" for sp in queue if sp["editor"] == A))
        set_server(Q, B, "ready")
        check("B ready: the hold is gone (memory.free shows the server now)", lambda: Q.room("GPU3", A) == CAP - NEED)
        poll(Q, queue)
        check("and B's first session takes its slot on GPU3 (no stall)",
              lambda: sess(queue, B, 0)["state"] == "running" and sess(queue, B, 0)["card"] == "GPU3" and B not in Q.reserved)
        Q, queue = setup(Path(td) / "hold2", servers={A: "GPU1", B: "GPU3"}, util={A: 0.3, B: 0.25}, editors=(B, A))
        poll(Q, queue)
        set_server(Q, B, "starting")
        check("(second queue) B's server loading on GPU3 holds its need there", lambda: Q.room("GPU3", A) == CAP - NEED - bneed)
        set_server(Q, B, "failed", alive=False)
        check("a loading server that dies holds nothing", lambda: Q.room("GPU3", A) == CAP - NEED)

        print("-- 6. server ready, no room on the slot's card")
        Q, queue = setup(Path(td) / "noroom")
        poll(Q, queue)
        set_server(Q, A, "ready")
        FREE["u3"] = 30000.0                                                   # something else took GPU3's memory
        poll(Q, queue)
        check("the first session waits and the slot is kept (server ready, not stopped)",
              lambda: sess(queue, A, 0)["state"] == "pending" and Q.reserved[A]["card"] == "GPU3" and not stopped(Q, A))
        FREE.pop("u3")
        poll(Q, queue)
        check("when GPU3 has room again the session takes the slot and the slot is released",
              lambda: sess(queue, A, 0)["state"] == "running" and sess(queue, A, 0)["card"] == "GPU3" and A not in Q.reserved)

        print("-- 7. slot card not settled")
        Q, queue = setup(Path(td) / "settle", session_cards=("GPU3", "GPU4"))
        poll(Q, queue)
        check("slot on GPU3 (tie: first card)", lambda: Q.reserved[A]["card"] == "GPU3")
        set_server(Q, A, "ready")
        Q.last_launch["GPU3"] = ("other-run", time.time())                     # a launch on GPU3 has not reported a stage
        poll(Q, queue)
        check("the first session goes to GPU4 and the GPU3 slot is released",
              lambda: sess(queue, A, 0)["state"] == "running" and sess(queue, A, 0)["card"] == "GPU4" and A not in Q.reserved)

        print("-- 8. (a) idle server kept while room suffices; (d) stopped at once when its editor has nothing left")
        Q, queue = setup(Path(td) / "keep", caps={A: 1, B: 1}, smoke=False)   # strict queue order a0 b0 a1 b1
        adopt(Q, A, "GPU1")
        adopt(Q, B, "GPU2")
        a0, b0, a1, b1 = queue
        poll(Q, queue)
        finish(a0)
        Q.last_launch.clear()
        log = poll(Q, queue)
        check("(a) a0 done, b0 starts; A's idle server (a1 waits) stays up",
              lambda: b0["state"] == "running" and not stopped(Q, A) and "evict" not in log and "stop " not in log)
        finish(b0)
        Q.last_launch.clear()
        poll(Q, queue)
        check("(a) a1 starts on the same A server, no server was (re)started",
              lambda: a1["state"] == "running" and server_run_of(Q, a1) == srv(Q, A) and server_starts(Q) == [])
        finish(a1)
        Q.last_launch.clear()
        log = poll(Q, queue)
        check("(d) nothing of A left: A's server is stopped in the same poll; B's (b1 just started) is not",
              lambda: stopped(Q, A) and f"stop {srv(Q, A)}" in log and b1["state"] == "running" and not stopped(Q, B))

        print("-- 9. (b) memory short: one idle server, the one needed latest, is evicted")
        Q, queue = setup(Path(td) / "evict", servers={A: "GPU3", B: "GPU3", C: "GPU1"}, util={A: 0.25, B: 0.2, C: 0.3},
                         caps={A: 1, B: 1, C: 1}, editors=(C, B, A), smoke=False)  # order c0 b0 a0 c1 b1 a1
        for ed, card in ((A, "GPU3"), (B, "GPU3"), (C, "GPU1")):
            adopt(Q, ed, card)
        FREE["u3"] = TOTAL - 0.45 * TOTAL - 10000                               # A's + B's servers + 10000 MiB of others
        c0 = sess(queue, C, 0)
        log = poll(Q, queue)
        check("c0 does not fit on GPU3 (room < one session) but would without one idle server",
              lambda: c0["state"] == "pending" and Q.room("GPU3", C) < NEED <= Q.room("GPU3", C) + 0.2 * TOTAL)
        check("A's server is evicted (A's next session a0 comes after B's b0; A is the bigger one), B's is not; "
              "log line as specified",
              lambda: stopped(Q, A) and not stopped(Q, B) and Q.evictions == 1 and Q.draining == {"GPU3": A}
              and f"evict {srv(Q, A)} (idle; {C} session needs GPU3)" in log)
        FREE["u3"] = TOTAL                                                       # even if memory.free looks free early
        log = poll(Q, queue)
        check("while the evicted server is still stopping: nothing starts on GPU3, nothing more is evicted",
              lambda: c0["state"] == "pending" and not stopped(Q, B) and Q.evictions == 1 and "evict" not in log)
        set_server(Q, A, "stopped", alive=False)
        FREE["u3"] = TOTAL - 0.2 * TOTAL - 10000
        poll(Q, queue)
        check("once it is gone, c0 starts on GPU3 (one eviction in all)",
              lambda: c0["state"] == "running" and c0["card"] == "GPU3" and Q.draining == {} and Q.evictions == 1)

        Q, queue = setup(Path(td) / "evict_srv", servers={A: "GPU3", C: "GPU3"}, session_cards=("GPU1",),
                         util={A: 0.5, C: 0.5}, caps={A: 1, C: 1}, editors=(C, A), smoke=False)
        adopt(Q, A, "GPU3")
        FREE["u3"] = TOTAL - 0.5 * TOTAL                                         # A's idle server
        log = poll(Q, queue)
        check("(b) no room to start C's server on its card: A's idle server there is evicted",
              lambda: C not in Q.servers and stopped(Q, A) and f"evict {srv(Q, A)} (idle; {C} session needs GPU3)" in log)
        set_server(Q, A, "stopped", alive=False)
        FREE.pop("u3")
        poll(Q, queue)
        check("(b) once it is gone, C's server starts on GPU3 with a slot on GPU1",
              lambda: srv(Q, C) in server_starts(Q) and Q.servers[C]["card"] == "GPU3" and Q.reserved[C]["card"] == "GPU1")

        print("-- 10. (c) a server with a session running or a slot held is never evicted")
        Q, queue = setup(Path(td) / "protect", servers={A: "GPU3", B: "GPU3", C: "GPU1"}, util={A: 0.25, B: 0.2, C: 0.3},
                         caps={A: 1, B: 1, C: 1}, editors=(C, A, B), smoke=False)  # order c0 a0 b0 ...
        for ed, card in ((A, "GPU3"), (B, "GPU3"), (C, "GPU1")):
            adopt(Q, ed, card)
        a0 = sess(queue, A, 0)
        a0.update(state="running", card="GPU3", launched_t=time.time())
        ALIVE.add(a0["run_id"])
        Q.reserved[B] = {"card": "GPU3", "mib": NEED, "until": time.time() + 3000}
        FREE["u3"] = TOTAL - 0.45 * TOTAL - NEED                                 # both servers + a0's session
        log = poll(Q, queue)
        check("c0 waits; A (a0 running) and B (slot held) are not evicted",
              lambda: sess(queue, C, 0)["state"] == "pending" and not stopped(Q, A) and not stopped(Q, B)
              and Q.evictions == 0 and "evict" not in log)

        print("-- 13. a running session holds what it may still take (session_need - memory_reserved_gib_now)")
        Q, queue = setup(Path(td) / "pending", caps={A: 1, B: 1})
        adopt(Q, A, "GPU1")
        adopt(Q, B, "GPU2")
        a0, b0 = sess(queue, A, 0), sess(queue, B, 0)
        poll(Q, queue)
        check("a0 just started and reports nothing: its whole need is held on GPU3",
              lambda: a0["state"] == "running" and a0["card"] == "GPU3" and Q.room("GPU3", B) == CAP - NEED)
        FREE["u3"] = TOTAL - 0.45 * NEED                                        # a0 holds 45% after its first editor turn
        put(a0["run_id"], "status.json", {"state": "running", "stage": "turn 1: editor"})
        Q.last_launch.clear()
        poll(Q, queue)
        check("by memory.free alone b0 would fit, but a0 may still grow to its need: b0 waits",
              lambda: b0["state"] == "pending" and Q.room("GPU3", B) == CAP - 0.45 * NEED - NEED < NEED <= CAP - 0.45 * NEED)
        put(a0["run_id"], "progress.json", {"memory_reserved_gib_now": 0.45 * NEED / 1024})
        poll(Q, queue)
        check("a0 reports its 45%: only the other 55% is held, b0 starts on GPU3",
              lambda: b0["state"] == "running" and b0["card"] == "GPU3")
        check("a session that ended (result) or whose process is gone holds nothing",
              lambda: (finish(a0), Q.session_pending(a0))[1] == 0.0
              and (b0.update(launched_t=time.time() - 300), Q.session_pending(b0))[1] == 0.0)

        print("-- 14. resume: on its manifest's card, against its original server; else the pair is dropped")
        Q, queue = setup(Path(td) / "resume", session_cards=("GPU3", "GPU4"), caps={A: 1, B: 1}, smoke=False)
        adopt(Q, A, "GPU1")                                                     # its run id: srv-ed-a
        a0 = sess(queue, A, 0)

        def to_resume(sp, server_run, uuid="u3"):
            rd = S.RUNS / sp["run_id"]
            rd.mkdir(parents=True, exist_ok=True)
            S.write_json(rd / "manifest.json", {"run_id": sp["run_id"], "gpus": [uuid],
                                                "job_args": ["--server-run", server_run, "--pair", "0"]})
            S.write_json(rd / "abort.json", {"reason": "InfraError after an edit was installed"})
            sp.update(state="pending_resume", resumed=True, card="GPU3", server_run=server_run)
        to_resume(a0, "srv-ed-a")
        FREE["u3"] = TOTAL - 50000                                              # GPU3 short; GPU4 empty
        poll(Q, queue)
        check("its card GPU3 has no room: it waits (not sent to GPU4, though pick_card would choose it); A's server kept",
              lambda: a0["state"] == "pending_resume" and Q.launched == [] and not stopped(Q, A))
        FREE.pop("u3")
        Q.servers[B] = {"run_id": "srv-ed-b", "card": "GPU3", "launched": time.time() - 300}
        set_server(Q, B, "ready")
        (S.RUNS / "srv-ed-b" / "stop").write_text("x\n")
        Q.draining["GPU3"] = B                                                  # B's evicted server still stopping there
        poll(Q, queue)
        check("GPU3 has room but is draining: it waits", lambda: a0["state"] == "pending_resume" and Q.launched == [])
        set_server(Q, B, "stopped", alive=False)
        poll(Q, queue)
        check("GPU3 free: resumed with run.py --resume on GPU3",
              lambda: a0["state"] == "running" and a0["card"] == "GPU3"
              and Q.launched == [(a0["run_id"], ["--resume", "--run-id", a0["run_id"]])])
        Q, queue = setup(Path(td) / "resume_gone", caps={A: 1, B: 1}, smoke=False)
        adopt(Q, A, "GPU1")
        a0 = sess(queue, A, 0)
        to_resume(a0, "1.0_BC_server_ed-a")                                     # an earlier A server, now gone
        log = poll(Q, queue)
        pairs = json.loads((Q.run_dir / "pairs.json").read_text())
        check("its original server is gone (A runs another one): not run again, state dropped with the reason, "
              "its pair dropped from every arm",
              lambda: a0["state"] == "dropped" and "1.0_BC_server_ed-a is gone" in a0["dropped_reason"]
              and "resume impossible" in log and Q.launched == [] and pairs["n_dropped"] == 1)
        Q, queue = setup(Path(td) / "resume_stopping", caps={A: 1, B: 1}, smoke=False)
        adopt(Q, A, "GPU1")
        a0 = sess(queue, A, 0)
        to_resume(a0, "srv-ed-a")
        (S.RUNS / "srv-ed-a" / "stop").write_text("x\n")                        # its server was told to stop
        poll(Q, queue)
        check("its original server is stopping: dropped too", lambda: a0["state"] == "dropped" and Q.launched == [])

        print("-- 15. slot-card path sees draining; a launch run.py did not start stays pending")
        Q, queue = setup(Path(td) / "slotdrain", session_cards=("GPU3", "GPU4"), caps={A: 1, B: 1}, smoke=False)
        adopt(Q, A, "GPU1")
        Q.servers[B] = {"run_id": "srv-ed-b", "card": "GPU3", "launched": time.time() - 300}
        set_server(Q, B, "ready")
        (S.RUNS / "srv-ed-b" / "stop").write_text("x\n")
        Q.draining["GPU3"] = B
        Q.reserved[A] = {"card": "GPU3", "mib": NEED, "until": time.time() + 3000}
        a0 = sess(queue, A, 0)
        poll(Q, queue)
        check("A's slot is on GPU3 but GPU3 is draining: a0 starts on GPU4",
              lambda: a0["state"] == "running" and a0["card"] == "GPU4" and A not in Q.reserved)
        Q, queue = setup(Path(td) / "notstarted", caps={A: 1, B: 1}, smoke=False)
        adopt(Q, A, "GPU1")
        Q.reserved[A] = {"card": "GPU3", "mib": NEED, "until": time.time() + 3000}
        a0 = sess(queue, A, 0)
        Q.run_py = lambda args, rid: None                                       # run.py was not started
        Q.a.dry_run = False
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                launched = Q.try_launch(a0)
        finally:
            Q.a.dry_run = True
        check("not marked running (no card, no launch time); A's slot is kept",
              lambda: launched is False and a0["state"] == "pending" and "card" not in a0 and "launched_t" not in a0
              and Q.reserved[A]["card"] == "GPU3" and "not launched" in buf.getvalue())

        print("-- 11. (e) + 12. simulation on configs/schedule.yaml (main placement, 30 shuffled sessions)")
        print(f"   {'session memory':8s} {'rule':30s} {'hours':>6s} {'mean conc':>9s} {'server loads':>12s} {'reloads':>7s} "
              f"{'evictions':>9s} {'infra':>5s} {'max card use':>12s}")
        for profile in PROFILES:
            rows = {}
            for name, cls in (("main: stop when nothing runs", StopQueue), ("2d10520: keep while waiting", KeepQueue),
                              ("new: keep, evict when needed", S.Queue)):
                try:
                    rows[name] = simulate(cls, Path(td) / f"sim_{profile}_{cls.__name__}", profile=profile)
                except Exception as exc:
                    rows[name] = {"error": repr(exc)}
            for name, r in rows.items():
                if "error" in r:
                    print(f"   {profile:8s} {name:30s} ERROR {r['error']}")
                    continue
                print(f"   {profile:8s} {name:30s} {r['hours']:6.2f} {r['mean_conc']:9.2f} {r['loads']:12d} "
                      f"{r['loads'] - r['editors']:7d} {r['evictions']:9d} {r['infra']:5d} {r['max_frac']:12.3f}")
            for name, r in rows.items():
                check(f"(e) {profile}, {name}: every session done, 90% cap held on every card in every poll, no session "
                      f"sent to a server that is not serving",
                      lambda r=r: r["finished"] and r["max_frac"] <= r["cap"] + 1e-9 and r["infra"] == 0)
        for p, txt in PROFILES.items():
            print(f"   {p}: {txt}")

    bad = results.count(False)
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
