#!/usr/bin/env python3
"""CPU test (no model, no GPU): a new queue taking over the runs of an earlier one (schedule.mark_started, Queue.requeue,
adopted_launched_t; 12-01 16:5x, 1.0_BC_main_2..6 each re-found the two 2B sessions killed at 16:17).
 1. A run that ended (status killed, no live lock) gets launched_t 0: room() does not count it (session_pending 0) and
    check_session settles it at the first poll (infra_failed + a pending <id>_rq).
 2. A run whose status is not final (none yet, or running) keeps launched_t now and counts its whole need.
 3. mark_started: result ok -> done; result infra_failed -> running (then requeued once, not taken as done);
    manifest only -> running; nothing -> pending.
 4. requeue when <id>_rq does not exist -> pending (as before).
 5. requeue when <id>_rq exists with result ok -> followed, done at the next check; never launched again.
 6. requeue when <id>_rq exists with result infra_failed -> followed, dropped (second failure).
 7. requeue when <id>_rq has a manifest only and ended (killed) -> followed, dropped; with abort.json -> pending_resume.
Run: python3 1.0/tools/test_schedule_adopt.py"""
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schedule as S                                                           # noqa: E402

CARDS = {"GPU2": "GPU-aaa", "GPU4": "GPU-bbb"}
fails = []


def check(name, got, want):
    ok = got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}, want {want!r}"))
    if not ok:
        fails.append(name)


def mk(rid, status=None, result=None, abort=False, card="GPU-bbb"):
    d = S.RUNS / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"gpus": [card], "job_args": ["--server-run", "srv1"]}))
    if status:
        (d / "status.json").write_text(json.dumps({"state": status}))
    if result:
        (d / "result.json").write_text(json.dumps({"status": result}))
    if abort:
        (d / "abort.json").write_text("{}")


def queue_obj(tmp):
    q = object.__new__(S.Queue)
    q.a = SimpleNamespace(dry_run=False, smoke=False)
    q.cfg = {"session_need_gib": 40}
    q.cards = CARDS
    q.launch_dir = tmp / "launch"
    q.launch_dir.mkdir(exist_ok=True)
    q.code_errors = []
    q.queue = []
    return q


def spec(rid):
    return {"run_id": rid, "experiment": "1.0_B", "arm": "tool", "editor": "qwen3.5-2b", "task": "t", "episode": 1,
            "seed": 1, "pair_k": 0, "state": "pending", "attempts": []}


with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    S.RUNS = tmp / "runs"
    S.RUNS.mkdir()
    q = queue_obj(tmp)

    # 1, 2: adopted_launched_t
    mk("dead", status="killed")
    mk("starting")                                   # manifest, no status yet
    mk("live", status="running")
    check("1 ended run -> launched_t 0", S.adopted_launched_t("dead"), 0.0)
    check("2 no status yet -> now", S.adopted_launched_t("starting") > time.time() - 5, True)
    check("2 status running -> now", S.adopted_launched_t("live") > time.time() - 5, True)

    # 3: mark_started
    mk("ok1", status="ok", result="ok")
    mk("inf1", status="failed", result="infra_failed")
    lst = [spec("ok1"), spec("inf1"), spec("dead"), spec("starting"), spec("never")]
    S.mark_started(lst, CARDS)
    check("3 result ok -> done", lst[0]["state"], "done")
    check("3 result infra_failed -> running", lst[1]["state"], "running")
    check("3 manifest, ended -> running, launched_t 0", (lst[2]["state"], lst[2]["launched_t"]), ("running", 0.0))
    check("3 manifest, card from manifest", lst[2]["card"], "GPU4")
    check("3 nothing -> pending", lst[4]["state"], "pending")
    q.queue = lst
    check("1 ended run counts no memory", q.session_pending(lst[2]), 0.0)
    check("2 starting run counts its whole need", q.session_pending(lst[3]), 40 * 1024.0)

    # 1 + 4: check_session on the ended original, no _rq yet -> infra_failed + pending _rq
    q.check_session(lst[2], lst)
    check("1 ended original -> infra_failed", lst[2]["state"], "infra_failed")
    check("4 its _rq is new and pending", (lst[3]["run_id"], lst[3]["state"], lst[3]["requeued"]), ("dead_rq", "pending", True))
    # 3: the infra_failed result is requeued, not taken as done
    q.check_session(lst[1], lst)
    rq = lst[lst.index(lst[1]) + 1]
    check("3 infra_failed original requeued", (lst[1]["state"], rq["run_id"], rq["state"]), ("infra_failed", "inf1_rq", "pending"))

    # 5: _rq already finished ok in an earlier queue
    mk("a", status="killed")
    mk("a_rq", status="ok", result="ok")
    l5 = S.mark_started([spec("a")], CARDS)
    q.check_session(l5[0], l5)
    check("5 _rq found and followed", (l5[1]["run_id"], l5[1]["state"], l5[1]["server_run"]), ("a_rq", "running", "srv1"))
    q.check_session(l5[1], l5)
    check("5 _rq done, not launched again", (l5[1]["state"], l5[1]["attempts"]), ("done", []))
    check("5 pair uses the _rq", S.pair_table(l5)["pairs"][0]["arms"]["1.0_B tool qwen3.5-2b"]["use"], "a_rq")

    # 6: _rq failed again on infrastructure in an earlier queue
    mk("b", status="killed")
    mk("b_rq", status="failed", result="infra_failed")
    l6 = S.mark_started([spec("b")], CARDS)
    q.check_session(l6[0], l6)
    q.check_session(l6[1], l6)
    check("6 _rq infra_failed again -> dropped", l6[1]["state"], "dropped")
    check("6 pair dropped", S.pair_table(l6)["n_dropped"], 1)

    # 7: _rq started by an earlier queue and killed without a result
    mk("c", status="killed")
    mk("c_rq", status="killed")
    l7 = S.mark_started([spec("c")], CARDS)
    q.check_session(l7[0], l7)
    check("7 ended _rq launched_t 0", l7[1]["launched_t"], 0.0)
    q.check_session(l7[1], l7)
    check("7 ended _rq without result -> dropped", l7[1]["state"], "dropped")
    mk("d", status="killed")
    mk("d_rq", status="crashed", abort=True)
    l7b = S.mark_started([spec("d")], CARDS)
    q.check_session(l7b[0], l7b)
    q.check_session(l7b[1], l7b)
    check("7 ended _rq with abort.json -> pending_resume", l7b[1]["state"], "pending_resume")

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
