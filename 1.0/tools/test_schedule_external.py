#!/usr/bin/env python3
"""CPU test (no model, no GPU, no server): schedule.Queue on a card shared with another launcher (12-01 17:1x, theo:
every card 70-86 GiB). schedule.yaml external_reserved_gib {card: GiB} keeps that much of the card for the other
launcher (the 1.0_A runner with --slots card:1: workers.need_gib 33 + margin_gib 10 = 43); room() is then the smaller of
the memory.free rule and a static budget (cap - external - what the queue holds there by its plan).
 1. No external reservation: room() is exactly the memory.free rule (unchanged behaviour).
 2. External 43 GiB, card empty (the A worker between two episodes): room = cap - 43 = 43 GiB, one session, not two.
 3. One session of ours running there: room = cap - 43 - 40 = 3 GiB, whatever memory.free says.
 4. Race, both launchers see the same empty card in the same poll: the queue may place one session (40) and the A
    runner may start its one worker (33, its rule memory.free >= 43); in every order the sum at peak is 73 <= cap 86.
 5. After the queue filled its budget, the A runner's own rule still lets its worker start (memory.free >= 43).
 6. Simulation on the real configs/schedule.yaml (its placement, editors.yaml server needs, priority, caps, look-ahead;
    the editors with sessions left (plan.editors_left, else the 1.0_B editors) x 6 pairs, shuffled) with a fake A runner
    on every external card (plan.external_workers workers, else one; a spawn when memory.free minus what its workers may
    still take >= 43 GiB, all its workers there past their first poll and 90 s after its last spawn; 33 GiB at peak,
    4-12 min per episode): in every poll every card stays under the 90% cap, every session ends, and the A runner is not
    starved. Prints per-card mean memory. Seed 11 starts from the main_12 -> main_13 hand-over servers.
 7. Every external card: its planned servers + its reservation fit the cap.
 8. The 17:32 order rule (legacy sessions on a card that becomes external).
 9. keep_room_for. 10. The plan sums per card (schedule.yaml plan). 11. The order key.
 12. (main_13) The cards handed to the 1.0_A runners: reservation = workers x worker GiB, under the cap, and the queue can
    place nothing there.
Run: python3 1.0/tools/test_schedule_external.py"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                             # noqa: E402
import yaml                                                                    # noqa: E402

import schedule as S                                                           # noqa: E402

GIB = 1024.0
ALIVE = set()
FREE = {}
S.lock_alive = lambda rid: rid in ALIVE
S.current_code_hash = lambda: None
fails = []


def check(name, got, want):
    ok = got == want if not callable(want) else want(got)
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}"))
    if not ok:
        fails.append(name)


def cfg_real():
    return yaml.safe_load((S.ROOT / "1.0" / "configs" / "schedule.yaml").read_text())


def mkq(base, cfg):
    S.RUNS = base / "runs"
    S.RUNS.mkdir(parents=True, exist_ok=True)
    a = SimpleNamespace(smoke=False, dry_run=True, follow_pushes=False)
    Q = S.Queue(a, cfg, base / "queue", {"git_commit": "T", "code_hash": "T"})
    Q.prog = base / "queue" / "progress.json"
    return Q


def running_session(Q, rid, card, now_gib=None):
    (S.RUNS / rid).mkdir(parents=True, exist_ok=True)
    ALIVE.add(rid)
    if now_gib is not None:                                         # what a live session reports (progress.json)
        S.write_json(S.RUNS / rid / "progress.json", {"memory_reserved_gib_now": now_gib})
    return {"run_id": rid, "state": "running", "card": card, "editor": "qwen3.5-2b", "launched_t": 0}


def unit(tmp):
    cfg = dict(cfg_real(), keep_room_for=[])                       # 1-5, 8: the external rule alone
    SN = cfg["session_need_gib"] * GIB
    total = cfg["card_total_mib"]
    cap = cfg["card_cap_fraction"] * total
    ext_cards = {c: g for c, g in (cfg.get("external_reserved_gib") or {}).items()}
    check("0 schedule.yaml names an external card", bool(ext_cards), True)
    # 1-5 and 8 test room() on a session card shared with one 1.0_A worker: the config's own such card (main_12: GPU1,
    # 32.2 GiB), else (main_13: the external cards GPU1-3 are not session cards) the same case made up on the first
    # session card, so these checks keep testing the mechanism whatever the placement; 7 and 12 check the real cards
    shared = [c for c in ext_cards if c in cfg["placement"]["session_cards"]]
    if shared:
        card = shared[0]
    else:
        card = cfg["placement"]["session_cards"][0]
        cfg = dict(cfg, external_reserved_gib=dict(ext_cards, **{card: 32.2}))
        print(f"   (1-5, 8: made-up shared card {card} with one 1.0_A worker, 32.2 GiB; the config's external cards "
              f"{sorted(ext_cards)} are not session cards)")
    ext = cfg["external_reserved_gib"][card] * GIB
    uuid = cfg["cards"][card]
    S.free_mib = lambda u: float(FREE.get(u, total))
    # 1
    c1 = dict(cfg, external_reserved_gib={})
    Q = mkq(tmp / "u1", c1)
    FREE[uuid] = total - 31 * GIB                                   # an A worker there
    check("1 no external: room = memory.free rule", round(Q.room(card)), round(min(total - 31 * GIB, cap - 31 * GIB)))
    # 2
    Q = mkq(tmp / "u2", cfg)
    FREE[uuid] = total
    check("2 empty card: room = cap - external", round(Q.room(card)), round(cap - ext))
    check("2 one session fits, two do not", (Q.room(card) >= SN, Q.room(card) >= 2 * SN), (True, False))
    # 3
    Q.queue = [running_session(Q, "s1", card)]
    FREE[uuid] = total - 26 * GIB                                   # the session holds 26 GiB now, A worker absent
    check("3 one session running: room = cap - external - one session", round(Q.room(card)), round(cap - ext - SN))
    # 4: race in one poll on an empty card, both orders
    for order in ("queue first", "A first"):
        Q = mkq(tmp / f"u4{order[0]}", cfg)
        FREE[uuid] = total
        placed = []
        for who in (("queue", "A") if order == "queue first" else ("A", "queue")):
            if who == "queue" and Q.room(card) >= SN:
                placed.append(SN / GIB)                                   # at its peak later
            if who == "A" and FREE[uuid] >= 43 * GIB:               # A reads the same stale memory.free
                placed.append(33)
        check(f"4 race ({order}): both start, peak sum {sum(placed)} GiB <= cap",
              (sorted(placed), sum(placed) * GIB <= cap), (sorted([33, SN / GIB]), True))
    # 5
    Q = mkq(tmp / "u5", cfg)
    Q.queue = [running_session(Q, "s5", card)]
    FREE[uuid] = total - SN                                         # our session at its full reservation
    check("5 queue at its budget: A's rule memory.free >= 43 still holds", FREE[uuid] >= 43 * GIB, True)
    check("5 and the queue takes nothing more there", Q.room(card) < SN, True)
    # 7 (12-01 17:3x, generic since 17:5x): every external card's planned servers + its external reservation fit the cap
    for c7, g7 in ext_cards.items():                                # the config's own external cards
        if c7 not in cfg_real()["placement"]["session_cards"] and not [e for e, c in cfg["placement"]["servers"].items() if c == c7]:
            check(f"7 {c7}: no server and no session of the queue there; external {g7} GiB fits the cap", g7 * GIB <= cap, True)
            continue
        eds = [e for e, c in cfg["placement"]["servers"].items() if c == c7]
        Q = mkq(tmp / f"u7{c7}", cfg)
        srv = sum(Q.server_need(e) for e in eds)
        check(f"7 {c7}: its servers {eds} ({srv / GIB:.1f} GiB) + external {g7} GiB fit the cap", srv + g7 * GIB <= cap, True)
    # 8 (incident 12-01 17:32): a card that becomes external while two sessions of ours placed before the change still run
    # there. The queue adds nothing (its share is already passed), but the A runner's own rule only reads memory.free: with
    # both sessions between peaks (2 x 29.5 GiB) it sees 36.6 GiB, with one at 24 GiB 42.2, near its 43; at 24.5 + 24.5 it
    # sees 46.6 >= 43 and starts a worker, and at their peaks (2 x 40) + 33 the card passes the cap. Hence the order rule:
    # start the external launcher on such a card only after this queue's sessions there have ended.
    Q = mkq(tmp / "u8", cfg)
    Q.queue = [running_session(Q, "l1", card), running_session(Q, "l2", card)]
    FREE[uuid] = total - 2 * 24.5 * GIB
    check("8 legacy sessions: the queue adds nothing on the card", Q.room(card) < 0, True)
    a_starts = FREE[uuid] >= 43 * GIB
    check("8 legacy sessions: the A rule alone would start a worker (the hazard)", a_starts, True)
    check("8 legacy sessions + that worker at their peaks pass the cap (so the order rule is needed)",
          2 * SN + 33 * GIB > cap, True)
    Q.queue = []                                                    # both ended: now the A worker may start
    FREE[uuid] = total
    check("8 after they end: queue share cap - external, A worker fits beside it", Q.room(card) + ext <= cap + 1 and SN / GIB + 33 <= cap / GIB, True)
    ALIVE.clear()
    FREE.clear()
    # 9 (12-01 17:5x): keep_room_for - while a kept editor's server is down its need stays held on its card
    cfg9 = cfg_real()
    SN9 = cfg9["session_need_gib"] * GIB
    for ed9 in cfg9.get("keep_room_for") or []:
        c9 = cfg9["placement"]["servers"][ed9]
        u9 = cfg9["cards"][c9]
        ext9 = float((cfg9.get("external_reserved_gib") or {}).get(c9) or 0) * GIB
        Q = mkq(tmp / f"u9{ed9}", cfg9)
        FREE.clear()
        kept = {e: Q.server_need(e) for e in cfg9["keep_room_for"] if cfg9["placement"]["servers"][e] == c9}
        other = "gpt-oss-120b"
        check(f"9 {ed9} down on {c9}: sessions of others see cap - external - kept {sum(kept.values()) / GIB:.1f} GiB",
              round(Q.room(c9, other)), round(cap - ext9 - sum(kept.values())))
        check(f"9 {ed9} down: its own server start does not hold its own need", round(Q.room(c9, ed9)), round(cap - ext9 - sum(v for e, v in kept.items() if e != ed9)))
        if c9 in cfg9["placement"]["session_cards"] and Q.room(c9, other) >= SN9:
            Q.queue = [running_session(Q, "k9", c9, now_gib=29.6)]   # one session there, as live sessions report
            FREE[u9] = total - 30 * GIB
            check(f"9 {ed9}: with a session of others on {c9} its server still starts", Q.fits(c9, kept[ed9], ed9), True)
        rid9 = f"srv-{ed9}"
        (S.RUNS / rid9).mkdir(parents=True, exist_ok=True)
        S.write_json(S.RUNS / rid9 / "server.json", {"state": "ready"})
        ALIVE.add(rid9)
        Q.servers[ed9] = {"run_id": rid9, "card": c9, "launched": 0}
        check(f"9 {ed9} live: its need is no longer held", round(Q.kept_for_servers(c9, other)), round(sum(v for e, v in kept.items() if e != ed9)))
        ALIVE.clear()
    ALIVE.clear()
    FREE.clear()


LOAD_POLLS = {"qwen3.5-0.8b": 3, "qwen3.5-2b": 3, "qwen3.5-4b": 4, "gpt-oss-20b": 6, "gpt-oss-120b": 15}


def simulate(base, n_pairs=6, limit=30000, seed=7, adopt=None):
    """the real config; fake processes take memory as in test_schedule_reserve (servers 40% while loading, sessions 60%
    in poll 1, 45-55% until poll 10, then 100% of session_need = 40 GiB, 30-90 polls); a fake A runner per external
    card (one worker: spawn when memory.free >= 43 GiB and >= 90 s since its last spawn; 60% then 100% of 33 GiB;
    12-36 polls per episode). adopt = {editor: card} of servers already up (as --adopt-servers)."""
    cfg = cfg_real()
    total = cfg["card_total_mib"]
    cap = cfg["card_cap_fraction"] * total
    base.mkdir(parents=True)
    S.RUNS = base / "runs"
    ALIVE.clear()
    FREE.clear()
    S.free_mib = lambda u: float(FREE.get(u, total))
    clock = [1.0e9]
    real_time = S.time
    S.time = SimpleNamespace(time=lambda: clock[0], sleep=lambda s: None)
    try:
        Q = mkq(base, cfg)
        plan = cfg.get("plan") or {}
        # main_13: the editors with sessions left at the hand-over (schedule.yaml plan.editors_left); else all of 1.0_B
        editors = plan.get("editors_left") or cfg["experiments"]["1.0_B"]["editors"]
        other = {c: float(g) for c, g in (plan.get("external_other") or {}).items()}   # a fixed outside load (1.1 M3)
        workers = {c: int((plan.get("external_workers") or {}).get(c, 0 if c in other else 1))
                   for c in (cfg.get("external_reserved_gib") or {})}
        queue = [S.spec("1.0_B", "tool", ed, {"task": f"t{k}", "episode_seed": k, "episode_id": f"e{k}", "seed": k, "k": 0},
                        smoke=False) for ed in editors for k in range(n_pairs)]
        queue = [queue[i] for i in np.random.default_rng(cfg["order_seed"]).permutation(len(queue)).tolist()]
        rng = np.random.default_rng(seed)
        dur = {sp["run_id"]: int(rng.integers(30, 91)) for sp in queue}
        procs = {}
        st = {"max_frac": {c: 0.0 for c in cfg["cards"]}, "used": {c: [] for c in cfg["cards"]}, "conc": [],
              "a_up": {c: 0 for c in (cfg.get("external_reserved_gib") or {})}, "infra": 0, "over": []}
        a_last = {c: -1e9 for c in st["a_up"]}
        for c, g in other.items():                                  # e.g. GPU4: M3's server + two sessions, all the time
            procs[f"other-{c}"] = {"kind": "other", "uuid": cfg["cards"][c], "age": 0, "use": g * GIB}
        for ed, card in (adopt or {}).items():                      # servers handed over, ready
            rid = f"srv-{ed}"
            (S.RUNS / rid).mkdir(parents=True, exist_ok=True)
            S.write_json(S.RUNS / rid / "server.json", {"state": "ready"})
            ALIVE.add(rid)
            Q.servers[ed] = {"run_id": rid, "card": card, "launched": clock[0] - 300}
            procs[rid] = {"kind": "server", "uuid": cfg["cards"][card], "age": 99, "use": Q.server_need(ed),
                          "need": Q.server_need(ed), "load": 0, "state": "ready"}

        def launch(args, rid):
            kind = args[args.index("--kind") + 1]
            rd = S.RUNS / rid
            rd.mkdir(parents=True, exist_ok=True)
            S.write_json(rd / "manifest.json", {"run_id": rid})
            ALIVE.add(rid)
            p = {"kind": kind, "uuid": args[args.index("--gpus") + 1], "age": 0, "use": 0.0}
            if kind == "server":
                ed = args[args.index("--editor") + 1]
                S.write_json(rd / "server.json", {"state": "starting"})
                p.update(need=Q.server_need(ed), load=LOAD_POLLS[ed], state="starting")
            else:
                srv = args[args.index("--server-run") + 1]
                ok = srv in procs and procs[srv]["state"] == "ready" and not (S.RUNS / srv / "stop").exists()
                S.write_json(rd / "status.json", {"state": "running", "stage": "load"})
                p.update(need=cfg["session_need_gib"] * GIB, dur=dur.get(rid.removesuffix("_rq"), 60), ok=ok)
            procs[rid] = p
            return 4242
        Q.run_py = launch

        def tick(n):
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
                elif p["kind"] == "other":
                    pass
                elif p["kind"] == "A":
                    p["use"] = 33 * GIB * (0.6 if p["age"] == 1 else 1.0)
                    if p["age"] >= p["dur"]:
                        del procs[rid]
                elif not p["ok"]:
                    st["infra"] += 1
                    S.write_json(rd / "result.json", {"status": "infra_failed"})
                    ALIVE.discard(rid)
                    del procs[rid]
                else:
                    age = p["age"]
                    p["use"] = p["need"] * (0.6 if age == 1 else (0.45 + 0.1 * (age % 2) if age < 10 else 1.0))
                    S.write_json(rd / "progress.json", {"memory_reserved_gib_now": p["use"] / GIB})
                    if age == 2:
                        S.write_json(rd / "status.json", {"state": "running", "stage": "turn 1: editor"})
                    if age >= p["dur"]:
                        S.write_json(rd / "result.json", {"status": "ok"})
                        S.write_json(rd / "status.json", {"state": "finished", "stage": "done"})
                        ALIVE.discard(rid)
                        del procs[rid]

            def used_now():
                u = {}
                for p in procs.values():
                    u[p["uuid"]] = u.get(p["uuid"], 0.0) + p["use"]
                return u
            # the fake A runner reads memory.free at the same moment as the queue (stale), its rule (run_1_0_A.run_stage):
            # fewer than its --slots workers on the card (plan.external_workers, else 1), every worker there past its
            # first poll, memory.free minus what they may still take >= 43 GiB, 90 s since its last spawn there
            u = used_now()
            for card in st["a_up"]:
                uuid = cfg["cards"][card]
                mine = [p for p in procs.values() if p["kind"] == "A" and p["uuid"] == uuid]
                settled = all(p["age"] >= 2 for p in mine)
                room = total - u.get(uuid, 0.0) - sum(33 * GIB - p["use"] for p in mine)
                if len(mine) < workers[card] and settled and room >= 43 * GIB and clock[0] - a_last[card] >= 90:
                    procs[f"A-{card}-{n}"] = {"kind": "A", "uuid": uuid, "age": 0, "use": 0.0,
                                              "dur": int(rng.integers(12, 37))}
                    a_last[card] = clock[0]
                st["a_up"][card] += bool(mine)
                st.setdefault("a_n", {}).setdefault(card, []).append(len(mine))
            u = used_now()
            for card, uuid in cfg["cards"].items():
                FREE[uuid] = total - u.get(uuid, 0.0)
                frac = u.get(uuid, 0.0) / total
                st["max_frac"][card] = max(st["max_frac"][card], frac)
                st["used"][card].append(u.get(uuid, 0.0) / GIB)
                if u.get(uuid, 0.0) > cap:
                    st["over"].append((n, card, round(u.get(uuid, 0.0) / GIB, 1)))
            st["conc"].append(sum(p["kind"] == "session" for p in procs.values()))

        final = ("done", "dropped", "infra_failed", "code_error")
        n = 0
        for n in range(limit):
            tick(n)
            with contextlib.redirect_stdout(io.StringIO()):
                Q.run(queue)
            if all(sp["state"] in final for sp in queue):
                break
        st.update(polls=n + 1, finished=all(sp["state"] == "done" for sp in queue), sessions=len(queue),
                  hours=(n + 1) * cfg["poll_s"] / 3600, mean_conc=float(np.mean(st["conc"])), cap=cfg["card_cap_fraction"])
        return st
    finally:
        S.time = real_time


def plan_sums(tmp):
    """10 (12-01 17:5x): the planned sum on every card of configs/schedule.yaml <= the 90% cap: its servers (all resident,
    editors.yaml gpu_memory_utilization x card) + its external reservation + the whole sessions that still fit beside them
    (session_need_gib each); prints the session slots per card. 11: the order key (first_sessions, then priority_editors,
    then queue order) on a made-up waiting list."""
    cfg = cfg_real()
    total = cfg["card_total_mib"]
    cap = cfg["card_cap_fraction"] * total
    Q = mkq(tmp / "p10", cfg)
    need = cfg["session_need_gib"] * GIB
    plan = cfg.get("plan") or {}
    check("10 schedule.yaml has a plan (editors_left, resident, session_slots, external_workers, worker_gib)",
          all(k in plan for k in ("editors_left", "resident", "session_slots", "external_workers", "worker_gib")), True)
    left = plan.get("editors_left") or list(cfg["placement"]["servers"])
    resident = set(plan.get("resident") or [])                      # the others come and go (evictable)
    check("10 plan.resident = keep_room_for (the servers whose room is held)", resident, set(cfg.get("keep_room_for") or []))
    slots = {}
    for c in cfg["cards"]:
        srv = sum(Q.server_need(e) for e, cc in cfg["placement"]["servers"].items() if cc == c and e in resident)
        ext = float((cfg.get("external_reserved_gib") or {}).get(c) or 0) * GIB
        n = int((cap - srv - ext) // need) if c in cfg["placement"]["session_cards"] else 0
        slots[c] = max(0, n)
        tot = srv + ext + slots[c] * need
        check(f"10 {c}: servers {srv / GIB:.1f} + external {ext / GIB:.1f} + {slots[c]} x {need / GIB:.0f} = {tot / GIB:.1f} <= cap {cap / GIB:.1f} GiB",
              tot <= cap, True)
    print(f"   session slots per card {slots} = {sum(slots.values())}")
    check(f"10 session slots = plan {plan.get('session_slots')}",
          {c: n for c, n in slots.items() if c in cfg["placement"]["session_cards"]}, plan.get("session_slots"))
    nr = [e for e in left if e not in resident]
    for e in nr:
        c = cfg["placement"]["servers"][e]
        res_c = sum(Q.server_need(r) for r in resident if cfg["placement"]["servers"][r] == c)
        check(f"10 {e} on {c} beside the resident servers ({res_c / GIB:.1f}) and one session fits "
              f"({Q.server_need(e) / GIB:.1f} + {need / GIB:.0f} = {(res_c + Q.server_need(e) + need) / GIB:.1f})",
              res_c + Q.server_need(e) + need <= cap, True)
    for c in {cfg["placement"]["servers"][e] for e in nr}:
        res_c = sum(Q.server_need(r) for r in resident if cfg["placement"]["servers"][r] == c)
        both = sum(Q.server_need(e) for e in nr if cfg["placement"]["servers"][e] == c)
        print(f"   {c}: all non-resident servers {[e for e in nr if cfg['placement']['servers'][e] == c]} together + resident "
              f"+ one session = {(both + res_c + need) / GIB:.1f} GiB ({'fits' if both + res_c + need <= cap else 'over the cap: they take turns (evict_for)'})")
    fs = cfg.get("first_sessions") or {}
    sp = lambda i, ed, arm, task: {"run_id": f"q{i}", "editor": ed, "arm": arm, "task": task}
    ready = [sp(0, "qwen3.5-0.8b", "tool", "counterfact_P131"), sp(1, "gpt-oss-120b", "tool", "counterfact_P30"),
             sp(2, "qwen3.5-2b", "tool", "counterfact_P36"), sp(3, "qwen3.5-2b", "notool", "ifeval_english_lowercase"),
             sp(4, "gpt-oss-120b", "notool", "counterfact_P131"), sp(5, "gpt-oss-120b", "tool", "counterfact_P131"),
             sp(6, "qwen3.5-2b", "tool", "counterfact_P131"), sp(7, "gpt-oss-120b", "tool", "counterfact_P19")]
    pe = cfg.get("priority_editors") or []
    got = [x["run_id"] for x in S.prioritize(ready, pe, fs)]
    firsts = {(str(e), str(a)) for e, a in fs.get("editor_arms") or []}
    lead = [x["run_id"] for x in ready if x["task"] in (fs.get("tasks") or []) and (x["editor"], x["arm"]) in firsts]
    pri = [x["run_id"] for x in ready if x["run_id"] not in lead and x["editor"] in pe]
    rest = [x["run_id"] for x in ready if x["run_id"] not in lead and x["run_id"] not in pri]
    check(f"11 first_sessions first (queue order inside), then {pe}, then the rest in queue order", got, lead + pri + rest)
    if fs:
        check("11 the first group here is q3, q5, q6", lead, ["q3", "q5", "q6"])
    else:
        check("11 no first_sessions in the config: no first group", lead, [])
    check("11 without first_sessions: as before (priority editors first)", [x["run_id"] for x in S.prioritize(ready, ["gpt-oss-120b"])],
          ["q1", "q4", "q5", "q7", "q0", "q2", "q3", "q6"])
    # 12 (12-01 19:0x, main_13): the cards handed to the 1.0_A runners. Each external card: the reservation is the
    # plan's workers x worker GiB, those workers fit the cap at their peaks in any order of spawns (each runner caps its
    # own workers there by --slots, so a race cannot add one more), and the queue can place nothing there (no server of
    # an editor with sessions left, not a session card, room() below one session even on an empty card)
    ew, wg = plan.get("external_workers") or {}, float(plan.get("worker_gib") or 0)
    eo = plan.get("external_other") or {}                         # 22:5x: GPU4 = 1.1 M3 (2B server + two sessions)
    for c, g in (cfg.get("external_reserved_gib") or {}).items():
        n, o = int(ew.get(c, 0)), float(eo.get(c, 0))
        check(f"12 {c}: external {g} GiB = {n} workers x {wg} GiB + other {o} GiB", abs(g - (n * wg + o)) < 0.05, True)
        check(f"12 {c}: its planned peak {n * wg + o:.1f} <= cap {cap / GIB:.1f} GiB", (n * wg + o) * GIB <= cap, True)
        check(f"12 {c}: no server of an editor with sessions left there",
              [e for e in left if cfg["placement"]["servers"][e] == c], [])
        if c not in cfg["placement"]["session_cards"]:
            FREE.clear()
            S.free_mib = lambda u: float(total)
            Q12 = mkq(tmp / f"p12{c}", cfg)
            check(f"12 {c}: not a session card, and room() on the empty card ({Q12.room(c) / GIB:.1f} GiB) < one session",
                  Q12.room(c) < need, True)


def main():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        unit(tmp)
        plan_sums(tmp)
        cfg = cfg_real()
        print("-- 6. simulation on configs/schedule.yaml: placement", cfg["placement"], "external",
              cfg.get("external_reserved_gib"), "caps", cfg["max_concurrent_sessions"])
        # seed 11: the servers live at the main_12 -> main_13 hand-over (--adopt-servers): 4b on GPU4 is kept; 2b on GPU2
        # and 120b on GPU3 have no session left and must be stopped at once so the A runners get those cards
        for seed, adopt in ((7, None), (11, {"qwen3.5-4b": "GPU1"})):     # 22:5x: main_13 adopts at most a 4b server on GPU1
            st = simulate(tmp / f"sim{seed}", seed=seed, adopt=adopt)
            means = {c: round(float(np.mean(v)), 1) for c, v in st["used"].items()}
            print(f"   seed {seed} adopt {adopt}: {st['sessions']} sessions in {st['hours']:.1f} h, mean concurrent "
                  f"{st['mean_conc']:.2f}, max card fraction {({c: round(f, 3) for c, f in st['max_frac'].items()})}, "
                  f"mean GiB {means}, A worker up {({c: round(v / st['polls'], 2) for c, v in st['a_up'].items()})}, "
                  f"mean A workers {({c: round(float(np.mean(v)), 2) for c, v in (st.get('a_n') or {}).items()})}")
            check(f"6 seed {seed}: 90% cap held on every card in every poll", st["over"], [])
            check(f"6 seed {seed}: every session done", st["finished"], True)
            check(f"6 seed {seed}: no session sent to a server that is not serving", st["infra"], 0)
            pw = (cfg.get("plan") or {}).get("external_workers") or {}
            po = (cfg.get("plan") or {}).get("external_other") or {}
            check(f"6 seed {seed}: A worker up >= 80% of the polls on every card with 1.0_A workers",
                  min((v / st["polls"] for c, v in st["a_up"].items() if int(pw.get(c, 0 if c in po else 1)) > 0),
                      default=1.0),
                  lambda x: x >= 0.8)
    print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
