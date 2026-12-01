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
import yaml                                                                    # noqa: E402

import schedule as S                                                           # noqa: E402

TOTAL = 81920                       # MiB of one card
NEED = 30 * 1024                    # one session (session_need_gib 30)
CAP = 0.9 * TOTAL                   # card_cap_fraction on an empty card
READY_LIMIT = 1800
A, B = "ed-a", "ed-b"
ALIVE = set()                       # run ids whose .lock PID counts as alive
FREE = {}                           # card uuid -> memory.free MiB (default: empty card)
S.lock_alive = lambda rid: rid in ALIVE
S.free_mib = lambda uuid: float(FREE.get(uuid, TOTAL))
S.current_code_hash = lambda: None                                             # run.py is never called


def setup(base, servers=None, session_cards=("GPU3",), util=None, caps=None, editors=(A, B)):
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
    a = SimpleNamespace(smoke=True, dry_run=True, follow_pushes=False)       # dry_run: Queue.run makes one poll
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


def finish(sp):
    (S.RUNS / sp["run_id"]).mkdir(parents=True, exist_ok=True)
    S.write_json(S.RUNS / sp["run_id"] / "result.json", {"status": "smoke"})


def stopped(Q, ed):
    return (S.RUNS / srv(Q, ed) / "stop").exists()


def sess(queue, ed, i):
    return [sp for sp in queue if sp["editor"] == ed][i]


def server_run_of(Q, sp):
    args = next(args for rid, args in Q.launched if rid == sp["run_id"])
    return args[args.index("--server-run") + 1]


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

    bad = results.count(False)
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
