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
    the 1.0_B editors x 6 pairs, shuffled) with a fake A runner on every external card (one worker, spawns when
    memory.free >= 43 GiB and 90 s after its last spawn, 33 GiB at peak, 4-12 min per episode): in every poll every card
    stays under the 90% cap, every session ends, and the A worker is not starved. Prints per-card mean memory.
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
    card = next(iter(ext_cards))
    ext = ext_cards[card] * GIB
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
    for c7, g7 in ext_cards.items():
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
        queue = [S.spec("1.0_B", "tool", ed, {"task": f"t{k}", "episode_seed": k, "episode_id": f"e{k}", "seed": k, "k": 0},
                        smoke=False) for ed in cfg["experiments"]["1.0_B"]["editors"] for k in range(n_pairs)]
        queue = [queue[i] for i in np.random.default_rng(cfg["order_seed"]).permutation(len(queue)).tolist()]
        rng = np.random.default_rng(seed)
        dur = {sp["run_id"]: int(rng.integers(30, 91)) for sp in queue}
        procs = {}
        st = {"max_frac": {c: 0.0 for c in cfg["cards"]}, "used": {c: [] for c in cfg["cards"]}, "conc": [],
              "a_up": {c: 0 for c in (cfg.get("external_reserved_gib") or {})}, "infra": 0, "over": []}
        a_last = {c: -1e9 for c in st["a_up"]}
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
            # the fake A runner reads memory.free at the same moment as the queue (stale), its rule: >= 43 GiB
            u = used_now()
            for card in st["a_up"]:
                uuid = cfg["cards"][card]
                mine = any(p["kind"] == "A" and p["uuid"] == uuid for p in procs.values())
                if not mine and total - u.get(uuid, 0.0) >= 43 * GIB and clock[0] - a_last[card] >= 90:
                    procs[f"A-{card}-{n}"] = {"kind": "A", "uuid": uuid, "age": 0, "use": 0.0,
                                              "dur": int(rng.integers(12, 37))}
                    a_last[card] = clock[0]
                st["a_up"][card] += mine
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
    slots = {}
    for c in cfg["cards"]:
        resident = set(cfg.get("keep_room_for") or []) | {"gpt-oss-120b"}     # the others come and go (evictable)
        srv = sum(Q.server_need(e) for e, cc in cfg["placement"]["servers"].items() if cc == c and e in resident)
        ext = float((cfg.get("external_reserved_gib") or {}).get(c) or 0) * GIB
        n = int((cap - srv - ext) // need) if c in cfg["placement"]["session_cards"] else 0
        slots[c] = max(0, n)
        tot = srv + ext + slots[c] * need
        check(f"10 {c}: servers {srv / GIB:.1f} + external {ext / GIB:.1f} + {slots[c]} x {need / GIB:.0f} = {tot / GIB:.1f} <= cap {cap / GIB:.1f} GiB",
              tot <= cap, True)
    print(f"   session slots per card {slots} = {sum(slots.values())}")
    check("10 session slots: GPU2 2, GPU4 2, GPU1 1 (+ the 1.0_A worker on GPU1: six heavy runs)", (slots.get("GPU2"), slots.get("GPU4"), slots.get("GPU1")), (2, 2, 1))
    for e in [e for e in cfg["placement"]["servers"] if e not in (cfg.get("keep_room_for") or []) and e != "gpt-oss-120b"]:
        c = cfg["placement"]["servers"][e]
        check(f"10 {e} on {c} beside one session fits ({Q.server_need(e) / GIB:.1f} + {need / GIB:.0f})", Q.server_need(e) + need <= cap, True)
    nr = [e for e in cfg["placement"]["servers"] if e not in (cfg.get("keep_room_for") or []) and e != "gpt-oss-120b"]
    c4 = {cfg["placement"]["servers"][e] for e in nr}
    for c in c4:
        both = sum(Q.server_need(e) for e in nr if cfg["placement"]["servers"][e] == c)
        check(f"10 all non-resident servers of {c} ({both / GIB:.1f}) + one session fit", both + need <= cap, True)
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
    check("11 the first group here is q3, q5, q6", lead, ["q3", "q5", "q6"])
    check("11 without first_sessions: as before (priority editors first)", [x["run_id"] for x in S.prioritize(ready, ["gpt-oss-120b"])],
          ["q1", "q4", "q5", "q7", "q0", "q2", "q3", "q6"])


def main():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        unit(tmp)
        plan_sums(tmp)
        cfg = cfg_real()
        print("-- 6. simulation on configs/schedule.yaml: placement", cfg["placement"], "external",
              cfg.get("external_reserved_gib"), "caps", cfg["max_concurrent_sessions"])
        for seed, adopt in ((7, None), (11, {"gpt-oss-120b": "GPU3", "qwen3.5-2b": "GPU2"})):
            st = simulate(tmp / f"sim{seed}", seed=seed, adopt=adopt)
            means = {c: round(float(np.mean(v)), 1) for c, v in st["used"].items()}
            print(f"   seed {seed} adopt {adopt}: {st['sessions']} sessions in {st['hours']:.1f} h, mean concurrent "
                  f"{st['mean_conc']:.2f}, max card fraction {({c: round(f, 3) for c, f in st['max_frac'].items()})}, "
                  f"mean GiB {means}, A worker up {({c: round(v / st['polls'], 2) for c, v in st['a_up'].items()})}")
            check(f"6 seed {seed}: 90% cap held on every card in every poll", st["over"], [])
            check(f"6 seed {seed}: every session done", st["finished"], True)
            check(f"6 seed {seed}: no session sent to a server that is not serving", st["infra"], 0)
            check(f"6 seed {seed}: A worker up >= 80% of the polls on every external card",
                  min((v / st["polls"] for v in st["a_up"].values()), default=1.0), lambda x: x >= 0.8)
    print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
