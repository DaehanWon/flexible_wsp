#!/usr/bin/env python3
"""CPU test (no model, no GPU, no server): schedule.Queue session-slot reservations while editor servers start.
Incident 12-01 13:26 (1.0_smokeB_queue_v2): two editors' servers started close together and pick_card gave both first
sessions the same card. The reservations were keyed by card, so the second overwrote the first, and the next poll
stopped the first editor's still-loading server as idle ("no session running"). nvidia-smi, run.py and the server
processes are faked; every poll is one pass of Queue.run (dry_run).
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
A, B = "ed-a", "ed-b"
ALIVE = set()                       # run ids whose .lock PID counts as alive
S.lock_alive = lambda rid: rid in ALIVE
S.free_mib = lambda uuid: float(TOTAL)                                         # every card empty
S.current_code_hash = lambda: None                                             # run.py is never called


def setup(base):
    """a smoke queue with skip_ahead (as in 1.0_smokeB_queue_v2): A's server on GPU1, B's on GPU2, sessions on GPU3
    only; an empty GPU3 holds two sessions under the 90% cap, not three. Queue order a0, b0, a1, b1."""
    base.mkdir(parents=True)
    S.RUNS = base / "runs"
    ALIVE.clear()
    ecfg = base / "editors.yaml"
    ecfg.write_text(yaml.safe_dump({"common": {"server_ready_limit_s": 1800},
                                    "editors": {A: {"gpu_memory_utilization": 0.3}, B: {"gpu_memory_utilization": 0.5}}}))
    place = {"servers": {A: "GPU1", B: "GPU2"}, "session_cards": ["GPU3"]}
    cfg = {"editors_config": str(ecfg), "cards": {"GPU1": "u1", "GPU2": "u2", "GPU3": "u3"}, "card_total_mib": TOTAL,
           "card_cap_fraction": 0.9, "session_need_gib": NEED // 1024, "launch_settle_s": 600, "poll_s": 0,
           "max_concurrent_sessions": {A: 2, B: 2}, "experiment": "1.0_B", "session_config": "x.yaml", "target": "t",
           "placement": place, "smoke": {"placement": place, "skip_ahead": True}}
    a = SimpleNamespace(smoke=True, dry_run=True, follow_pushes=False)       # dry_run: Queue.run makes one poll
    Q = S.Queue(a, cfg, base / "queue", {"git_commit": "TEST", "code_hash": "TEST"})
    Q.prog = base / "queue" / "progress.json"
    Q.run_py = lambda args, rid: 4242                                          # nothing is started
    queue = [S.spec("1.0_B", "tool", ed, {"task": "t", "episode_seed": i, "episode_id": f"e{i}", "seed": i, "k": i},
                    smoke=True) for i in (0, 1) for ed in (A, B)]
    return Q, queue


def poll(Q, queue):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        Q.run(queue)
    return buf.getvalue()


def srv(Q, ed):
    return Q.servers[ed]["run_id"]


def set_server(Q, ed, state, alive=True):
    rid = srv(Q, ed)
    (S.RUNS / rid).mkdir(parents=True, exist_ok=True)
    S.write_json(S.RUNS / rid / "server.json", {"state": state})
    Q.servers[ed]["launched"] = time.time() - 300                              # past server_alive's 120 s grace
    (ALIVE.add if alive else ALIVE.discard)(rid)


def stopped(Q, ed):
    return (S.RUNS / srv(Q, ed) / "stop").exists()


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
        # ---- scenario 1: both first sessions pick GPU3; both servers load; B gets ready first; A's server dies
        Q, queue = setup(Path(td) / "one")
        poll(Q, queue)
        check("poll 1: A's server starts with a slot on GPU3", lambda: {e: r["card"] for e, r in Q.reserved.items()} == {A: "GPU3"})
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
        b0 = next(sp for sp in queue if sp["editor"] == B)
        check("poll 4 (B ready): B's first session takes its slot on GPU3; only B's slot is released, A's stays",
              lambda: b0["state"] == "running" and b0["card"] == "GPU3" and set(Q.reserved) == {A} and Q.reserved[A]["card"] == "GPU3")
        log = poll(Q, queue)
        check("poll 5 (A still loading): A's server is not stopped (its slot is live), B's is not (a session runs)",
              lambda: not stopped(Q, A) and not stopped(Q, B) and "stop " not in log)
        set_server(Q, A, "failed", alive=False)
        log = poll(Q, queue)
        check("poll 6 (A's server died): A's slot is released by itself; B's server is untouched",
              lambda: A not in Q.reserved and "reservation on GPU3 for ed-a released" in log and not stopped(Q, B))

        # ---- scenario 2: both slots on GPU3; A's slot times out (server_ready_limit_s) while B's does not
        Q, queue = setup(Path(td) / "two")
        poll(Q, queue)
        poll(Q, queue)
        set_server(Q, A, "loading")
        set_server(Q, B, "loading")
        (Q.reserved.get(A) or {})["until"] = time.time() - 1
        log = poll(Q, queue)
        check("timeout releases only A's slot; B's stays",
              lambda: set(Q.reserved) == {B} and "reservation on GPU3 for ed-a released" in log)
        check("after the timeout A's server (no session, no slot) is stopped; B's (slot live) is not",
              lambda: stopped(Q, A) and not stopped(Q, B))

    bad = results.count(False)
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
