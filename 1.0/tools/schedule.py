#!/usr/bin/env python3
"""The 1.0_B + 1.0_C session queue on cs103 (directive v2 §9.1, §9.3, §9.4, §4.3, §4.5). Itself a run.py job:

  run.py --run-id 1.0_BC_queue --job 1.0/tools/schedule.py --config 1.0/configs/schedule.yaml --kind sweep --gpus none
         [--smoke] [-- --only-editors a,b] [--dry-run]

1. Session list: the cross product of configs/schedule.yaml `experiments` (arm, editors, which pairs) with the main
   pairs of the pair-list files in schedule.yaml `episodes` (IWIBench and the adapters, merged by pairlist.load; every
   task in them, nothing hard-coded): the pairs whose k is in schedule.yaml `main_pairs_k` (theo gpu-budget (나): k0..k3;
   pairlist.main_pairs, the same rule as the 1.0_A runner). 1.0_C uses those of them marked marked_1_0_C.
   --only-tasks keeps some tasks; schedule.yaml `source_hosts` refuses a queue holding a task source this host may not
   run (CounterFact: cs103 only).
   --smoke: n = 2 per editor and arm, one pair on each of schedule.yaml smoke.tasks (§4.4), status=smoke.
2. Order: shuffled with numpy default_rng(order_seed) (§9.1). In --smoke the order is grouped by editor (not a result;
   only a few cards are free) and servers come up group by group.
3. Placement (§4.3): editor servers on the cards of `placement.servers`, started when the first session needs them,
   each only if the card's memory.free >= gpu_memory_utilization x card memory; sessions on `placement.session_cards`,
   on the card with the most memory.free >= session_need_gib, one launch per card at a time (launch_settle_s).
   A server still loading counts its whole need on its card until it is ready or gone (vLLM takes its KV cache at
   the end of loading, so memory.free does not show it yet); a running session counts what it may still take
   (session_need minus its reported memory_reserved_gib_now; all of it while it reports none).
   Sessions launch strictly in queue order, except that a session whose editor already runs its cap of concurrent
   sessions (B5-1: schedule.yaml max_concurrent_sessions, lowered to the live server's KV capacity) lets the next one go.
4. Every session and server is its own run.py run (own ledger lines), started detached with this run's git commit and
   code hash. The queue never kills a session; watch.py handles stalls (§4.5).
5. Failures (§4.5): a session whose result.json says infra_failed is requeued ONCE as <run id>_rq (--requeued);
   a run that ended without result.json and has abort.json (crash after an edit was installed) is resumed once with
   run.py --resume (it only grades; on the card and against the editor server of its manifest, so only when that card
   has room and that server is still the live ready one; when that server is gone the session is not run again and
   its pair is dropped, reason kept); a run that ended without result.json and without abort.json counts as an
   infrastructure failure before any edit and is requeued once. A second infrastructure failure drops the pair.
   A result with status code_error (B5-3, a bug) is never requeued or dropped: the queue launches nothing more and
   stops once the running sessions end. pairs.json (B5-6) names, per pair and arm, the run whose result counts (the
   _rq run of a requeued pair) and lists the dropped pairs with their count.
6. Servers (checked after the launch step; coordinator 12-01 "stop only when needed"): a server whose editor has no
   session pending or running (and no slot) is stopped (stop file) at once. An idle server whose editor still has
   sessions waiting stays up, unless the first candidate session cannot start for memory on any card it may use: then
   ONE such idle server whose stopping makes room there is evicted (its editor's next waiting session furthest back in
   the queue first, then the smaller server need; never one with a session running or a slot held, never the
   candidate's own editor's), and that card takes no launch until the evicted server is gone. A server told to stop
   takes no new session, and no second server of its editor starts until it is gone.
7. An API editor (editors.yaml api: true, gpt-5; theo gpt-token (가)) has no server: it is always ready, never started,
   reserved, stopped or evicted; its sessions take a session card like any other and get --server-run api.
State: <run dir>/queue.json (rewritten every poll); --resume rebuilds it from the run folders.
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairlist as PL                                                          # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "1.0"
RUNS = V / "runs"
KST = dt.timezone(dt.timedelta(hours=9))


def now_kst():
    return dt.datetime.now(KST).isoformat(timespec="seconds")


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def current_code_hash():
    try:
        return subprocess.run([sys.executable, str(ROOT / "1.0" / "tools" / "run.py"), "--code-hash"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return None


def free_mib(uuid):
    out = subprocess.run(["nvidia-smi", f"--id={uuid}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout.strip()
    return float(out.splitlines()[0])


def lock_alive(rid):
    try:
        pid = int((RUNS / rid / ".lock").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    cmd = Path(f"/proc/{pid}/cmdline")
    return (not cmd.exists()) or b"run.py" in cmd.read_bytes()


def safe(s):
    return "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(s))


def manifest_card(rid, cards):
    """the card (a key of schedule.yaml cards) a run was started on: its manifest gpus, which run.py --resume reuses"""
    gpus = (read_json(RUNS / rid / "manifest.json", {}) or {}).get("gpus") or []
    return {u: c for c, u in cards.items()}.get(gpus[0]) if gpus else None


def manifest_server_run(rid):
    """the editor server run a session was started against: its manifest job_args --server-run, reused by --resume"""
    args = (read_json(RUNS / rid / "manifest.json", {}) or {}).get("job_args") or []
    return args[args.index("--server-run") + 1] if "--server-run" in args[:-1] else None


def adopted_launched_t(rid):
    """launched_t for a run that an earlier queue started (12-01 16:5x): now while it may still hold or take memory (its
    lock is alive, or its status is not final yet: it may still be starting), else 0. A run that already ended holds no
    memory, so room() must not count its session_need for 120 s (1.0_BC_main_6 at 16:48:37 evicted the idle gpt-oss-20b
    server for two sessions killed at 16:17), and check_session settles it at the first poll."""
    st = read_json(RUNS / rid / "status.json", {}) or {}
    return time.time() if (lock_alive(rid) or st.get("state") in (None, "running")) else 0.0


def mark_started(queue, cards):
    """a new queue's sessions that an earlier queue already started (found again by run id). A result that is not
    infra_failed -> done. A result infra_failed (12-01 16:5x: was taken as done, so its pair was never requeued and its
    failed result would have counted), or a manifest without a result -> running: check_session follows it (requeue once,
    resume, or drop by §4.5, the same as in the queue that started it)."""
    for sp in queue:
        res = read_json(RUNS / sp["run_id"] / "result.json")
        if isinstance(res, dict) and res.get("status") != "infra_failed":
            sp["state"] = "done"
        elif isinstance(res, dict) or (RUNS / sp["run_id"] / "manifest.json").exists():
            sp["state"] = "running"
            sp["launched_t"] = adopted_launched_t(sp["run_id"])
            sp["card"] = manifest_card(sp["run_id"], cards)       # room() counts what it may still take
    return queue


# ---------------------------------------------------------------- the session list

def session_list(cfg, epj, smoke):
    pairs = epj["pairs"]
    out = []
    if smoke:
        sm = cfg["smoke"]
        chosen = []
        for task in sm["tasks"]:
            ps = [p for p in pairs if p["task"] == task][:sm["pairs_per_task"]]
            if len(ps) < sm["pairs_per_task"]:                   # smoke only: a short family takes its eligible seeds
                el = (epj.get("calibration", {}).get(task, {}) or {}).get("eligible", [])
                ps += [{"task": task, "k": k, "episode_seed": e["seed"], "episode_id": e["episode_id"], "seed": k,
                        "smoke_fallback": True} for k, e in enumerate(el[:sm["pairs_per_task"] - len(ps)])]
            chosen += ps
        for exp, ex in cfg["experiments"].items():
            for ed in ex["editors"]:
                for p in chosen:
                    out.append(spec(exp, ex["arm"], ed, p, smoke=True))
        return out
    for exp, ex in cfg["experiments"].items():
        sel = pairs if ex["pairs"] == "all" else [p for p in pairs if p.get(ex["pairs"])]
        pks = pairs_k_of(cfg, exp)
        for ed in ex["editors"]:
            for p in sel:
                if pks is not None and int(p["k"]) not in pks[ed]:
                    continue                                    # theo power-alloc (가): this editor runs fewer pairs
                out.append(spec(exp, ex["arm"], ed, p, smoke=False))
    return out


def pairs_k_of(cfg, exp):
    """schedule.yaml experiments.<exp>.pairs_k (theo power-alloc (가) 12-01 14:51): {editor: [k, ...]} = the pair ks each
    editor runs per task (2B and 120b k0..k7, 20b and 4B k0..k1, 0.8B k0..k3); None = every kept k for every editor (the
    earlier behaviour). When given it must name every editor of the experiment, and every k must be in main_pairs_k."""
    ex = cfg["experiments"][exp]
    pk = ex.get("pairs_k")
    if pk is None:
        return None
    ks = {int(k) for k in cfg["main_pairs_k"]}
    out = {ed: {int(k) for k in v} for ed, v in pk.items()}
    if set(out) != set(ex["editors"]) or any(not v or not v <= ks for v in out.values()):
        sys.exit(f"schedule.yaml experiments.{exp}.pairs_k {pk}: must name exactly the editors {ex['editors']}, each with "
                 f"a non-empty list of ks inside main_pairs_k {sorted(ks)}")
    return out


def resume_problems(old, kept_pairs, only, smoke):
    """--resume rebuilds the queue from the old queue.json, so a queue built under another pair rule or task list would
    run sessions the current rule leaves out (verifier 12-01). Returns the problems (empty = the resume may go on):
    a non-smoke session whose (task, pair_k) is not a kept main pair (configs main_pairs_k); with --only-tasks, a
    session of a task outside that list (the list cannot change on a resume; it is then applied, not widened);
    a smoke flag different from the old queue's."""
    bad = []
    if bool(old.get("smoke")) != bool(smoke):
        bad.append(f"was built with smoke={bool(old.get('smoke'))}, this run has smoke={bool(smoke)}")
    sessions = old.get("sessions") or []
    if not smoke:
        keep = {(q["task"], int(q["k"])) for q in kept_pairs}
        out = sorted({(sp["task"], sp.get("pair_k")) for sp in sessions
                      if sp.get("pair_k") is None or (sp["task"], int(sp["pair_k"])) not in keep}, key=str)
        if out:
            bad.append(f"holds {len(out)} (task, pair k) outside main_pairs_k, e.g. {out[:3]}")
    if only is not None:
        extra = sorted({sp["task"] for sp in sessions} - set(only))
        if extra:
            bad.append(f"holds {len(extra)} task(s) outside --only-tasks, e.g. {extra[:5]}")
    return bad


def spec(exp, arm, editor, p, smoke):
    ep = p.get("episode_seed", p.get("episode"))
    rid = f"{exp}_{arm}_{safe(editor)}_{safe(p['task'])}_ep{ep}_s{p['seed']}"
    if p.get("split"):
        rid += f"_{safe(p['split'])[:4]}"
    return {"run_id": ("1.0_smoke_" + rid[4:]) if smoke else rid, "experiment": exp, "arm": arm, "editor": editor,
            "task": p["task"], "source": p.get("source"), "episode": ep, "episode_id": p.get("episode_id"), "seed": p["seed"], "pair_k": p.get("k"),
            "split": p.get("split"), "smoke": smoke, "state": "pending", "attempts": []}


# ---------------------------------------------------------------- the queue

class Queue:
    def __init__(self, a, cfg, run_dir, man):
        self.a, self.cfg, self.run_dir, self.man = a, cfg, run_dir, man
        self.ecfg = yaml.safe_load((ROOT / cfg["editors_config"]).read_text())
        self.place = cfg["smoke"]["placement"] if a.smoke else cfg["placement"]
        self.cards = cfg["cards"]
        self.total = cfg["card_total_mib"]
        self.launch_dir = run_dir / "launch"
        self.launch_dir.mkdir(parents=True, exist_ok=True)
        self.servers = {}                 # editor -> {run_id, card, state}
        # editor -> {card, mib, until}: the first session's slot, held while that editor's server starts. Keyed by
        # editor, not card: two editors may hold slots on one card (keyed by card, the second overwrote the first and
        # the first editor's loading server was stopped as idle; incident 12-01 13:26, 1.0_smokeB_queue_v2)
        self.reserved = {}
        self.last_launch = {}             # card -> (run_id, time)
        self.draining = {}                # card -> editor whose idle server was evicted there (no launch until gone)
        self.evictions = 0
        self.queue = []                   # the session list run() works on (room() counts its running sessions)
        self.code_errors = []             # B5-3: sessions that ended with status code_error (launching stops)
        self.prog = Path(os.environ.get("RUN_PROGRESS") or run_dir / "progress.json")

    def log(self, msg):
        print(f"[queue {now_kst()}] {msg}", flush=True)

    def identity(self):
        """(git commit, code hash) to start a run with. Normally this queue's own. With --follow-pushes, when someone
        pushed newer committed code (scripts/cs103.sh push10 records it in 1.0/ops/pushed.json), that commit and hash;
        otherwise None (launching pauses: run.py would refuse a stale hash)."""
        cur = current_code_hash()
        if not cur or cur == self.man["code_hash"] or self.a.dry_run:
            return self.man["git_commit"], self.man["code_hash"]
        pj = read_json(V / "ops" / "pushed.json", {}) or {}
        if self.a.follow_pushes and pj.get("code_hash") == cur and pj.get("commit"):
            return pj["commit"], cur
        return None

    def run_py(self, args, rid):
        ident = self.identity()
        if ident is None:
            self.log(f"not launching {rid}: server code changed since the queue started")
            return None
        cmd = [sys.executable, str(ROOT / "1.0" / "tools" / "run.py"), "--git-commit", ident[0],
               "--expect-code-hash", ident[1]] + args
        if self.a.dry_run:
            self.log("DRY " + " ".join(cmd))
            return None
        out = open(self.launch_dir / f"{rid}.out", "ab")
        p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        self.log(f"launched {rid} (pid {p.pid})")
        return p.pid

    # ---- servers
    def is_api(self, editor):
        """an API editor (editors.yaml api: true, gpt-5; theo gpt-token (가)): no server to start or stop, no GPU, so
        always ready, never in self.servers, never reserved or evicted; its sessions still take a session card"""
        return bool(self.ecfg["editors"][editor].get("api"))

    def server_ready(self, editor):
        if self.is_api(editor):
            return True
        s = self.servers.get(editor)
        if not s:
            return False
        info = read_json(RUNS / s["run_id"] / "server.json", {}) or {}
        s["state"] = info.get("state")
        # a server told to stop takes no new session: server.json still says ready while it shuts down (verifier 12-01)
        return info.get("state") == "ready" and lock_alive(s["run_id"]) and not (RUNS / s["run_id"] / "stop").exists()

    def server_live(self, editor):
        """the editor's server process may still hold memory on its card: not stopped or failed, and its lock alive (or
        launched under 120 s ago, before run.py wrote the lock)"""
        s = self.servers.get(editor)
        if not s:
            return False
        info = read_json(RUNS / s["run_id"] / "server.json", {}) or {}
        if info.get("state") in ("failed", "stopped"):
            return False
        return lock_alive(s["run_id"]) or time.time() - s.get("launched", 0) < 120

    def server_alive(self, editor):
        """live and not told to stop: starting or serving"""
        s = self.servers.get(editor)
        return self.server_live(editor) and not (RUNS / s["run_id"] / "stop").exists()

    def server_stopping(self, editor):
        """told to stop but still live (one stopped while loading finishes loading first): it still holds its memory"""
        s = self.servers.get(editor)
        return self.server_live(editor) and (RUNS / s["run_id"] / "stop").exists()

    def server_loading(self, editor):
        """live and not ready yet: vLLM takes its KV cache at the end of loading, so memory.free shows only part of it"""
        s = self.servers.get(editor)
        return self.server_live(editor) and (read_json(RUNS / s["run_id"] / "server.json", {}) or {}).get("state") != "ready"

    def server_need(self, editor):
        return self.ecfg["editors"][editor]["gpu_memory_utilization"] * self.total

    def session_cap(self, editor):
        """B5-1: at most this many concurrent sessions of one editor = min(schedule.yaml max_concurrent_sessions, the
        whole number of full-context sequences the live server's KV cache holds, from its vLLM log line 'Maximum
        concurrency for 131,072 tokens per request: X x'); never below 1"""
        cap = int(self.cfg["max_concurrent_sessions"][editor])
        # 12-01 16:4x (theo: GPU3 idle): the KV reading is per full 131,072-token request; schedule.yaml
        # session_context_tokens = T counts each session as T tokens instead (measured 12-01: the longest request of any
        # 120b session was 49,895 prompt tokens, tool sessions <= 15,785), so cap = int(X x 131,072 / T). vLLM pages
        # the KV cache: a rare longer pair is preempted and recomputed, not failed.
        per = float(self.cfg.get("session_context_tokens") or 131072)
        s = self.servers.get(editor)
        if s:
            info = read_json(RUNS / s["run_id"] / "server.json", {}) or {}
            for ln in info.get("kv_cache") or []:
                m = re.search(r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x", ln)
                if m:
                    full = float(m.group(1).replace(",", ""))
                    cap = min(cap, max(1, int(float(m.group(2)) * full / per)))
        return cap

    def running_of(self, editor, queue):
        return sum(sp["state"] == "running" and sp["editor"] == editor for sp in queue)

    def start_server(self, editor):
        """start the editor's server on its card if memory.free allows (§4.3); returns the run id or None"""
        s = self.servers.get(editor)
        if s and not s.get("counted"):
            info = read_json(RUNS / s["run_id"] / "server.json", {}) or {}
            if info.get("state") == "failed" or (info.get("state") != "stopped" and not lock_alive(s["run_id"])):
                self.log(f"server {s['run_id']} failed (state {info.get('state')})")
                s["failures"] = s.get("failures", 0) + 1
            s["counted"] = True
        if s and s.get("failures", 0) > 2:
            raise RuntimeError(f"editor server for {editor} failed 3 times")
        card = self.place["servers"][editor]
        need = self.server_need(editor)
        if not self.fits(card, need) or not self.card_settled(card) or card in self.draining:
            return None
        n = 1
        base = f"{'1.0_smoke' if self.a.smoke else '1.0_BC'}_server_{safe(editor)}"
        rid = base
        while (RUNS / rid / "manifest.json").exists():
            n += 1
            rid = f"{base}_{n}"
        args = ["--run-id", rid, "--job", "1.0/tools/editor_server.py", "--config", self.cfg["editors_config"],
                "--kind", "server", "--editor", editor, "--experiment", self.cfg["experiment"],
                "--gpus", self.cards[card]] + (["--smoke"] if self.a.smoke else [])
        if self.run_py(args, rid) is None and not self.a.dry_run:
            return None
        self.servers[editor] = {"run_id": rid, "card": card, "launched": time.time(), "state": "launched",
                                "failures": (s or {}).get("failures", 0)}
        self.last_launch[card] = (rid, time.time())
        self.log(f"server {rid} on {card} (need {need:.0f} MiB)")
        return rid

    def stop_server(self, editor, evict_for=None):
        s = self.servers.get(editor)
        if s and not (RUNS / s["run_id"] / "stop").exists():
            (RUNS / s["run_id"]).mkdir(parents=True, exist_ok=True)
            (RUNS / s["run_id"] / "stop").write_text(now_kst() + "\n")
            if evict_for:
                self.log(f"evict {s['run_id']} (idle; {evict_for[0]} session needs {evict_for[1]})")
            else:
                self.log(f"stop {s['run_id']} (no session of {editor} pending or running)")

    def stop_idle(self, queue):
        """theo 12-01 04:30 (no idle server holds a card): a server whose editor has no session pending or running and
        no slot held is stopped at once. An idle one whose editor still has sessions waiting stays (evict_for)."""
        busy = {sp["editor"] for sp in queue if sp["state"] in ("pending", "pending_resume", "running")}
        for ed in list(self.servers):
            if ed not in busy and ed not in self.reserved and self.server_alive(ed):
                self.stop_server(ed)

    def evict_for(self, sp, queue):
        """coordinator 12-01 ("stop only when needed"): the first candidate session `sp` cannot start for memory on any
        card it may use -> stop ONE idle server there (ready, no session of its editor running, no slot held, not sp's
        editor's) whose stopping makes room: room + its server_need >= what sp needs on that card (if no single one
        does, one of several idle ones on a card where all together would). Victim: the server whose editor's next
        waiting session is furthest back in the queue (needed latest), then the smaller server_need (cheaper reload).
        Nothing while any server is still stopping (one at a time); the card is draining (no launch) until the victim is
        gone. Returns the evicted editor or None."""
        ed = sp["editor"]
        if any(self.server_stopping(e) for e in self.servers):
            return None
        need = self.cfg["session_need_gib"] * 1024
        cards = self.place["session_cards"]
        if sp["state"] == "pending_resume":                     # a resume runs on its manifest's card only
            card = manifest_card(sp["run_id"], self.cards) or sp.get("card")
            if card not in self.cards or not self.server_ready(ed) or self.room(card, ed) >= need:
                return None
            targets = [(card, need, 0.0)]
        elif self.server_ready(ed):
            if any(self.room(c, ed) >= need for c in cards):
                return None                                     # room exists (a card may still be settling): wait
            targets = [(c, need, 0.0) for c in cards]
        elif self.server_alive(ed):
            return None                                         # its server is starting with a slot
        else:
            scard, sneed = self.place["servers"][ed], self.server_need(ed)
            plus = {c: (sneed if c == scard else 0.0) for c in cards}
            if self.room(scard, ed) < sneed:
                targets = [(scard, sneed, 0.0)]                 # no room to start its server
            elif any(self.room(c, ed, plus[c]) >= need for c in cards):
                return None
            else:
                targets = [(c, need, plus[c]) for c in cards]   # no room for its first session's slot
        first = {}                                              # editor -> queue position of its next waiting session
        for i, q in enumerate(queue):
            if q["state"] in ("pending", "pending_resume"):
                first.setdefault(q["editor"], i)
        # a session running, or one waiting to resume against its original server, keeps its editor's server
        running = {q["editor"] for q in queue if q["state"] in ("running", "pending_resume")}
        best = None
        for c, req, plus_c in targets:
            r = self.room(c, ed, plus_c)
            # 12-01 17:5x: a keep_room_for editor's server is never evicted (its room stays held when it is down, so
            # stopping it would free nothing and only cost a reload)
            idle = [e for e, s in self.servers.items() if s.get("card") == c and e != ed and e not in running
                    and e not in self.reserved and self.server_ready(e) and e not in (self.cfg.get("keep_room_for") or [])]
            if not idle or r + sum(self.server_need(e) for e in idle) < req:
                continue
            for e in idle:
                key = (r + self.server_need(e) >= req, first.get(e, len(queue)), -self.server_need(e))
                if best is None or key > best[0]:
                    best = (key, e, c)
        if best is None:
            return None
        _, e, c = best
        self.stop_server(e, evict_for=(ed, c))
        self.draining[c] = e
        self.evictions += 1
        return e

    # ---- sessions
    def card_settled(self, card):
        last = self.last_launch.get(card)
        if not last:
            return True
        rid, t = last
        if time.time() - t > self.cfg["launch_settle_s"]:
            return True
        st = read_json(RUNS / rid / "status.json", {}) or {}
        stage = str(st.get("stage") or "")
        return st.get("state") not in (None, "running") or (stage not in ("", "starting", "load", "start"))

    def session_pending(self, sp):
        """MiB a running session of ours may still take on its card (the rule of run_1_0_A.py pending_gib): its
        session_need minus what it holds now (memory_reserved_gib_now in its progress.json, else status.json), all of
        session_need while it reports none; 0 once it has a result or its process is gone. Its memory peak (write_edit)
        comes after the stage that settles the card (verifier 12-01: up to 1.255 of a card without this)."""
        rid = sp["run_id"]
        if not self.session_holds(sp):
            return 0.0
        need = self.cfg["session_need_gib"]
        for f in ("progress.json", "status.json"):
            now = (read_json(RUNS / rid / f, {}) or {}).get("memory_reserved_gib_now")
            if isinstance(now, (int, float)) and not isinstance(now, bool):
                return max(0.0, need - now) * 1024
        return need * 1024.0

    def room(self, card, editor=None, plus=0.0):
        """MiB this card can still take under the 90% cap (§4.3) from memory.free, minus slots reserved for other
        editors, the whole need of every server still loading on it (until ready or gone; conservative: the part it has
        already loaded is in memory.free too, per-process use is not queried), what each running session of ours on it
        may still take (session_pending) and `plus` MiB about to be placed"""
        free = free_mib(self.cards[card])
        held = sum(r["mib"] for e, r in self.reserved.items() if r["card"] == card and e != editor)
        held += sum(self.server_need(e) for e, s in self.servers.items() if s.get("card") == card and self.server_loading(e))
        held += sum(self.session_pending(sp) for sp in self.queue if sp["state"] == "running" and sp.get("card") == card)
        held += self.kept_for_servers(card, editor)
        dyn = min(free, self.cfg["card_cap_fraction"] * self.total - (self.total - free)) - held - plus
        ext = self.external_mib(card)
        if ext <= 0:
            return dyn
        # 12-01 17:1x (theo: every card 70-86 GiB): a card shared with another launcher (the 1.0_A runner, its workers
        # fixed by --slots) also has a static budget: the cap minus that launcher's reservation minus everything this
        # queue holds there by its plan. Both launchers read the same memory.free, but neither can pass its own share,
        # so in any order of launches the card stays under the cap (test_schedule_external.py).
        return min(dyn, self.cfg["card_cap_fraction"] * self.total - ext - self.own_mib(card, editor)
                   - self.kept_for_servers(card, editor) - plus)

    def kept_for_servers(self, card, editor=None):
        """schedule.yaml keep_room_for (12-01 17:5x): editors whose server must always be able to start on its card.
        While such a server is not live (not up, or gone), its need stays held on its placement card, so sessions do
        not fill the room it needs (17:3x-17:5x: with the 2b and 20b servers down the queue put two sessions on GPU2,
        6 GiB were left, the 2b server (14.3 GiB) could not start and the queue head, a 2B session, waited; nothing
        there could be evicted). Not held for the editor being placed itself (its own server start, or its session)."""
        keep = self.cfg.get("keep_room_for") or []
        return sum(self.server_need(e) for e in keep
                   if e != editor and self.place["servers"].get(e) == card and not self.server_live(e))

    def session_holds(self, sp):
        """a running session of ours may still hold memory: no result.json, and its lock alive or launched < 120 s ago"""
        rid = sp["run_id"]
        return not (RUNS / rid / "result.json").exists() and (lock_alive(rid) or time.time() - (sp.get("launched_t") or 0) < 120)

    def external_mib(self, card):
        """schedule.yaml external_reserved_gib (12-01 17:1x): MiB of this card kept for another launcher's processes
        (1.0_A runner workers: workers.need_gib + margin_gib each, times its --slots on the card); 0 = none"""
        return float((self.cfg.get("external_reserved_gib") or {}).get(card) or 0) * 1024

    def own_mib(self, card, editor=None):
        """what this queue holds or may still take on the card by its plan, not by memory.free: the need of every live
        server there (loading, serving or stopping), every slot reserved for another editor, and session_need for every
        running session there that may still hold memory"""
        own = sum(self.server_need(e) for e, s in self.servers.items() if s.get("card") == card and self.server_live(e))
        own += sum(r["mib"] for e, r in self.reserved.items() if r["card"] == card and e != editor)
        need = self.cfg["session_need_gib"] * 1024
        return own + sum(need for sp in self.queue
                         if sp["state"] == "running" and sp.get("card") == card and self.session_holds(sp))

    def fits(self, card, need, editor=None, plus=0.0):
        return self.room(card, editor, plus) >= need

    def pick_card(self, editor=None, plus=None):
        """the session card with the most room for one session (40 GiB); plus = {card: MiB} about to be placed"""
        best = None
        need = self.cfg["session_need_gib"] * 1024
        for card in self.place["session_cards"]:
            if not self.card_settled(card) or card in self.draining:
                continue
            r = self.room(card, editor, (plus or {}).get(card, 0.0))
            if r >= need and (best is None or r > best[1]):
                best = (card, r)
        return best

    def launch_session(self, sp, card, resume=False):
        rid = sp["run_id"]
        if resume:
            args = ["--resume", "--run-id", rid]
        else:
            args = ["--run-id", rid, "--job", "1.0/tools/session.py", "--config", self.cfg["session_config"],
                    "--kind", "session", "--experiment", sp["experiment"], "--arm", sp["arm"], "--editor", sp["editor"],
                    "--target", self.cfg["target"], "--task", sp["task"], "--episode", str(sp["episode"]),
                    "--seed", str(sp["seed"]), "--gpus", self.cards[card]] + (["--smoke"] if sp["smoke"] else [])
            args += ["--", "--server-run", "api" if self.is_api(sp["editor"]) else self.servers[sp["editor"]]["run_id"]]
            if sp.get("pair_k") is not None:
                args += ["--pair", str(sp["pair_k"])]
            if sp.get("split"):
                args += ["--split", sp["split"]]
            if sp.get("source"):
                args += ["--source", sp["source"]]
            if sp.get("requeued"):
                args += ["--requeued"]
        if self.run_py(args, rid) is None and not self.a.dry_run:
            self.log(f"{rid}: not launched (run.py not started); stays {sp['state']}")
            return False                                        # not running: check_session would follow it forever
        if not resume:
            sp["server_run"] = "api" if self.is_api(sp["editor"]) else self.servers[sp["editor"]]["run_id"]
        sp["state"] = "running"
        sp["card"] = card
        sp["attempts"].append({"at": now_kst(), "card": card, "resume": resume})
        self.last_launch[card] = (rid, time.time())
        return True

    def code_changed(self):
        """the server's 1.0/tools|configs|prereg differ from what this queue started with (someone pushed) and no
        committed identity can be followed: every run this queue launches would be refused by run.py
        (--expect-code-hash), so launching pauses"""
        changed = self.identity() is None
        if changed and not getattr(self, "paused_logged", False):
            cur = current_code_hash()
            self.log(f"PAUSED: server code hash {cur[:12]} differs from this queue's {self.man['code_hash'][:12]} "
                     f"(code was pushed after the queue started); start a new queue with --adopt-servers")
            self.paused_logged = True
        return changed

    def check_session(self, sp, queue):
        rid = sp["run_id"]
        if not (RUNS / rid / "manifest.json").exists() and time.time() - (sp.get("launched_t") or 0) > 90:
            out = self.launch_dir / f"{rid}.out"
            txt = out.read_text(errors="replace")[-600:] if out.exists() else ""
            if "refused" in txt:                                # run.py refused the launch: back to the queue
                sp["state"] = "pending"
                sp.setdefault("refusals", []).append({"at": now_kst(), "text": txt[-300:]})
                self.log(f"{rid}: launch refused ({txt.strip()[-200:]}); back to pending")
                return
        res = read_json(RUNS / rid / "result.json")
        if res:
            if res.get("status") == "code_error":              # B5-3: surfaced; never requeued or dropped
                sp["state"] = "code_error"
                self.code_errors.append({"run_id": rid, "at": now_kst(), "error": str(res.get("error") or "")[:500]})
                self.log(f"{rid}: CODE ERROR - the queue launches nothing more until it is fixed: "
                         f"{str(res.get('error') or '')[:200]}")
                return
            if res.get("status") == "infra_failed":
                if sp.get("requeued"):
                    sp["state"] = "dropped"                     # §4.5: the pair leaves every arm
                    self.log(f"{rid}: second infrastructure failure; pair dropped")
                else:
                    sp["state"] = "infra_failed"
                    self.requeue(sp, queue)
            else:
                sp["state"] = "done"
            return
        if lock_alive(rid) or (time.time() - (sp.get("launched_t") or 0) < 60):
            return
        st = read_json(RUNS / rid / "status.json", {}) or {}
        if st.get("state") in (None, "running"):
            return                                              # not started yet, or watch.py is on it
        if (RUNS / rid / "abort.json").exists() and not sp.get("resumed"):
            sp["resumed"] = True
            sp["state"] = "pending_resume"
            self.log(f"{rid}: ended after an edit was installed ({st.get('state')}); resume to grade")
            return
        if sp.get("requeued"):
            sp["state"] = "dropped"
            self.log(f"{rid}: ended without result twice; pair dropped")
            return
        sp["state"] = "infra_failed"
        self.log(f"{rid}: ended without result.json ({st.get('state')}, {st.get('reason')}); requeue once")
        self.requeue(sp, queue)

    def requeue(self, sp, queue):
        new = dict(sp, run_id=sp["run_id"] + "_rq", state="pending", requeued=True, attempts=[], resumed=False)
        rq = RUNS / new["run_id"]
        if (rq / "result.json").exists() or (rq / "manifest.json").exists():
            # 12-01 16:5x: a new queue builds its list from the original run ids only, so the requeued run may already
            # exist from an earlier queue. Starting it again is refused by run.py ("already has a manifest") and the
            # session would go between pending and refused for ever, holding a card's launch slot each time. Follow it
            # instead: check_session counts its result (done; infra_failed -> dropped, the second failure) or, once it
            # ended without one, resumes it once (abort.json) or drops the pair (§4.5).
            new.update(state="running", launched_t=adopted_launched_t(new["run_id"]),
                       card=manifest_card(new["run_id"], self.cards), server_run=manifest_server_run(new["run_id"]))
            self.log(f"{new['run_id']}: started by an earlier queue; following it")
        queue.insert(queue.index(sp) + 1, new)

    # ---- loop
    def try_launch(self, sp):
        """one placement step for this session; True when something was launched or reserved"""
        ed = sp["editor"]
        need = self.cfg["session_need_gib"] * 1024
        if sp["state"] == "pending_resume":
            return self.try_resume(sp)
        res_card = (self.reserved.get(ed) or {}).get("card")
        if self.server_ready(ed):
            if res_card and self.card_settled(res_card) and res_card not in self.draining and self.fits(res_card, need, ed):
                card = res_card
            else:
                pc = self.pick_card(ed)
                card = pc[0] if pc else None
            if card is None or not self.launch_session(sp, card):
                return False
            self.reserved.pop(ed, None)
            sp["launched_t"] = time.time()
            return True
        if self.server_alive(ed):
            return False                                        # starting; its slot is reserved
        if self.server_stopping(ed):
            return False                                        # its old server still shuts down: wait, no second one
        # no server: start it only together with a guaranteed session slot (theo 12-01 04:30: no idle server)
        scard = self.place["servers"][ed]
        pc = self.pick_card(ed, plus={scard: self.server_need(ed)})
        if pc is None or not self.fits(scard, self.server_need(ed), ed):
            return False
        if self.start_server(ed) is None:
            return False
        # until: the server's own ready limit (counted from its later start) + 120 s, so the slot outlives the server's wait
        self.reserved[ed] = {"card": pc[0], "mib": need,
                             "until": time.time() + self.ecfg["common"]["server_ready_limit_s"] + 120}
        self.log(f"slot on {pc[0]} reserved for the first {ed} session")
        return True

    def try_resume(self, sp):
        """§4.5: a session that ended after an edit was installed is resumed once (run.py --resume; it grades). run.py
        reuses its manifest: the same card (gpus) and the same editor server (--server-run). So it starts only on that
        card, once the card is settled, not draining and has room; and only while that server is still the live, ready
        server of its editor. If that server is gone (or the card is not one of this queue's), the session cannot be
        resumed: it is not run again (§4.5: no rerun after an installed edit) and its pair leaves every arm (state
        dropped, as a second infrastructure failure; the reason is kept in the session's queue entry)."""
        ed, rid = sp["editor"], sp["run_id"]
        orig = manifest_server_run(rid) or sp.get("server_run")
        cur = "api" if self.is_api(ed) else (self.servers.get(ed) or {}).get("run_id")   # gpt-5: no server (--server-run api)
        card = manifest_card(rid, self.cards) or sp.get("card")
        why = None
        if not orig or orig != cur or not self.server_ready(ed):
            why = f"its editor server {orig} is gone (live server of {ed}: {cur if self.server_ready(ed) else 'none'})"
        elif card not in self.cards:
            why = f"its card ({card}) is not one of this queue's cards"
        if why:
            sp["state"] = "dropped"
            sp["dropped_reason"] = f"resume impossible: {why}"
            self.log(f"{rid}: resume impossible: {why}; not run again (§4.5), pair dropped")
            return False
        need = self.cfg["session_need_gib"] * 1024
        if not self.card_settled(card) or card in self.draining or not self.fits(card, need, ed):
            return False
        if not self.launch_session(sp, card, resume=True):
            return False
        sp["launched_t"] = time.time()
        return True

    def main_cands(self, ready):
        """sessions to try this poll, in order; the queue head (ready[0]) is always the LAST one.
        12-01 16:3x (main run 1.0_BC_main_2 log): strict queue order made every session wait while the head's editor
        server started or was swapped in (1.5 to 4 min each, on GPU2 the small servers evict each other), so the
        bottleneck editor gpt-oss-120b (one session at a time) sat idle with a free slot. schedule.yaml
        lookahead_live = L > 0: while the head is a new session whose editor server is not ready, a session among the
        next L ready ones whose editor server IS ready may start first; the head can be overtaken at most L times in all
        (sp['overtaken']), then it waits alone as before. The §9.1 shuffle stays: no session moves more than L places
        ahead, and the order inside the window is kept. L = 0 (default) = the old strict order."""
        L = int(self.cfg.get("lookahead_live") or 0)
        if not ready:
            return []
        head = ready[0]
        if (L <= 0 or head["state"] != "pending" or self.server_ready(head["editor"])
                or head.get("overtaken", 0) >= L):
            return [head]
        live = [sp for sp in ready[1:L + 1] if sp["state"] == "pending" and self.server_ready(sp["editor"])]
        return live + [head]

    def run(self, queue):
        self.queue = queue
        while True:
            for sp in queue:
                if sp["state"] == "running":
                    self.check_session(sp, queue)
            now = time.time()
            for e in [e for e, r in self.reserved.items() if r["until"] < now or not self.server_alive(e)]:
                self.log(f"reservation on {self.reserved[e]['card']} for {e} released")
                self.reserved.pop(e)
            for c in [c for c, e in self.draining.items() if not self.server_live(e)]:
                self.draining.pop(c)                            # the evicted server is gone: the card takes launches
            waiting = [sp for sp in queue if sp["state"] in ("pending", "pending_resume")]
            cands, launched = [], False
            if waiting and not self.code_changed() and not self.code_errors:
                # B5-1: a session whose editor already runs its cap of sessions waits; the next session in queue order
                # may go first. That is the only skip: otherwise sessions still start strictly in queue order.
                ready = [sp for sp in waiting if self.running_of(sp["editor"], queue) < self.session_cap(sp["editor"])]
                ready = prioritize(ready, self.cfg.get("priority_editors") or [], self.cfg.get("first_sessions"))
                cands = ready if (self.a.smoke and self.cfg["smoke"].get("skip_ahead")) else self.main_cands(ready)
                for sp in cands:
                    if self.try_launch(sp):
                        launched = True
                        if ready and sp is not ready[0] and not (self.a.smoke and self.cfg["smoke"].get("skip_ahead")):
                            ready[0]["overtaken"] = ready[0].get("overtaken", 0) + 1
                            self.log(f"{sp['run_id']} went ahead of {ready[0]['run_id']} (its {ready[0]['editor']} "
                                     f"server is not ready; overtaken {ready[0]['overtaken']} of "
                                     f"{self.cfg.get('lookahead_live', 0)})")
                        break
            # after the launch step, so a server that just took a session (or will take the next one, e.g. a cap-1
            # editor between two sessions) is not stopped under it (verifier 12-01)
            self.stop_idle(queue)
            head = cands[-1] if cands else None                 # main_cands puts the queue head last
            if self.a.smoke and self.cfg["smoke"].get("skip_ahead"):
                head = cands[0] if cands else None
            if head and not launched and head["state"] in ("pending", "pending_resume"):
                self.evict_for(head, queue)                     # (not for one just dropped)
            final =("done", "dropped", "infra_failed", "code_error")
            done = sum(sp["state"] in final for sp in queue)
            write_json(self.run_dir / "queue.json", {"updated_at": now_kst(), "smoke": self.a.smoke, "sessions": queue,
                                                     "servers": self.servers, "reserved": self.reserved,
                                                     "draining": self.draining, "evictions": self.evictions,
                                                     "code_errors": self.code_errors,
                                                     "session_caps": {ed: self.session_cap(ed) for ed in self.servers}})
            write_json(self.run_dir / "pairs.json", pair_table(queue))
            p = {"stage": "queue" if not self.code_errors else "STOPPED: code_error", "k": done, "n": len(queue),
                 "last_progress_at": now_kst(), "errors": len(self.code_errors)}
            write_json(self.prog, p)
            if self.code_errors and not any(sp["state"] == "running" for sp in queue):
                self.log("stopping: a session ended with a code error (B5-3); nothing more is launched")
                for ed in list(self.servers):
                    self.stop_server(ed)
                break
            if all(sp["state"] in final for sp in queue):
                for ed in list(self.servers):
                    self.stop_server(ed)
                if all(not lock_alive(s["run_id"]) for s in self.servers.values()):
                    break
            if self.a.dry_run:
                break
            time.sleep(self.cfg["poll_s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--episodes", default=None, help="repo-relative pair-list file(s), comma-separated (default: schedule.yaml episodes)")
    ap.add_argument("--only-editors", default=None)
    ap.add_argument("--only-tasks", default=None, help="comma-separated task names and/or selection_summary.json paths (their "
                                                       "passing_tasks: the tasks that pass the 1.0_A condition); a name that "
                                                       "is no task with kept pairs stops the queue; on --resume it must cover "
                                                       "every task of the old queue")
    ap.add_argument("--follow-pushes", action="store_true",
                    help="smoke: start runs with newer pushed code (1.0/ops/pushed.json) instead of pausing")
    ap.add_argument("--adopt-servers", default=None, help="run id of an earlier queue whose live servers to use")
    ap.add_argument("--only-experiments", default=None, help="comma-separated keys of schedule.yaml experiments")
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    cfg = yaml.safe_load(Path(a.config).read_text())
    man = read_json(run_dir / "manifest.json", {}) or {}
    if not a.dry_run and not (man.get("git_commit") and man.get("code_hash")):
        sys.exit("start through run.py (the queue passes its git commit and code hash to every run it starts)")
    man.setdefault("git_commit", "DRY")
    man.setdefault("code_hash", "DRY")
    try:
        epj = PL.load(ROOT, a.episodes or cfg["episodes"])     # one or several pair lists, merged; never changed (§4.8)
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"pair list(s) {a.episodes or cfg['episodes']}: {type(e).__name__}: {e}")
    miss = PL.missing_ks(epj["pairs"], cfg["main_pairs_k"])
    if miss:
        sys.exit(f"pair list(s) {epj['files']}: tasks without every k of main_pairs_k {cfg['main_pairs_k']}: {miss}")
    pairs_all = len(epj["pairs"])
    epj["pairs"] = PL.main_pairs(epj["pairs"], cfg["main_pairs_k"])   # the same rule as run_1_0_A.py (1.0_A)
    all_tasks = {q["task"] for q in epj["pairs"]}             # --only-tasks may name only tasks with kept pairs
    only = None
    if a.only_tasks:                                            # task names and/or selection_summary.json (passing_tasks)
        try:
            only, _ = PL.parse_only_tasks(ROOT, a.only_tasks, all_tasks)
        except ValueError as e:
            sys.exit(str(e))
    # theo gpu-budget (가), verifier 12-01 (2nd): a main queue (not the smoke) runs only the tasks that passed the 1.0_A
    # condition, so it is never started without --only-tasks (the list or the selection_summary.json); a dry run only
    # previews and says so
    no_list = not a.smoke and only is None
    if no_list and not a.dry_run:
        sys.exit("refused: a main queue (not --smoke) needs --only-tasks (the tasks that passed the 1.0_A condition: names "
                 "or a selection_summary.json); without it every task with kept pairs would run")
    old = read_json(run_dir / "queue.json") if a.resume else None
    if old:
        bad = resume_problems(old, epj["pairs"], only, a.smoke)
        if bad:
            sys.exit("--resume refused: the old queue.json " + "; ".join(bad) + ". Start a new run (new --run-dir) "
                     "with the current pair rule instead (the finished runs are found again by run id).")
        queue = old["sessions"]
        for sp in queue:
            if sp["state"] == "running" and not lock_alive(sp["run_id"]) and not (RUNS / sp["run_id"] / "result.json").exists():
                pass                                            # check_session decides
    else:
        queue = session_list(cfg, epj, a.smoke)
        if a.only_experiments:
            keep = set(a.only_experiments.split(","))
            queue = [sp for sp in queue if sp["experiment"] in keep]
        if a.only_editors:
            keep = set(a.only_editors.split(","))
            queue = [sp for sp in queue if sp["editor"] in keep]
        if only is not None:
            queue = [sp for sp in queue if sp["task"] in set(only)]
        rng = np.random.default_rng(cfg["order_seed"])
        order = rng.permutation(len(queue)).tolist()
        queue = [queue[i] for i in order]
        if a.smoke and cfg["smoke"].get("group_by_editor"):
            eds = list(cfg["experiments"]["1.0_B"]["editors"])
            queue.sort(key=lambda sp: (eds.index(sp["editor"]), sp["arm"]))
        mark_started(queue, cfg["cards"])                       # started by an earlier queue: done, or followed
    Q = Queue(a, cfg, run_dir, man)
    if old:
        Q.servers = old.get("servers", {})
        for s in Q.servers.values():
            s.setdefault("launched", 0)
    if a.adopt_servers and not old:
        prev = read_json(RUNS / a.adopt_servers / "queue.json", {}) or {}
        for ed, sv in (prev.get("servers") or {}).items():
            if lock_alive(sv["run_id"]):
                sv.setdefault("launched", time.time())
                Q.servers[ed] = sv
                Q.log(f"adopted server {sv['run_id']} ({ed})")
    run_sources = sorted({sp.get("source") or "iwibench" for sp in queue})
    blocked = PL.blocked_sources(run_sources, cfg["source_hosts"])
    pk = {}                                                     # the pairs each experiment takes, per task
    pk_ed = {}                                                  # the pair ks each editor takes (theo power-alloc (가))
    for sp in queue:
        pk.setdefault(sp["experiment"], {}).setdefault(sp["task"], set()).add(sp["pair_k"])
        pk_ed.setdefault(f'{sp["experiment"]}/{sp["editor"]}', set()).add(sp["pair_k"])
    print(json.dumps({"sessions": len(queue), "by_editor_arm": count(queue), "first": [sp["run_id"] for sp in queue[:6]],
                      "max_concurrent_sessions": cfg["max_concurrent_sessions"],
                      "pairs": len({(sp["task"], str(sp["episode"]), str(sp["seed"]), sp.get("split")) for sp in queue}),
                      "episodes_files": epj["sha256"], "main_pairs_k": cfg["main_pairs_k"], "pairs_in_files": pairs_all,
                      "pairs_kept": len(epj["pairs"]), "resumed_queue": bool(old), "only_tasks": only,
                      "refused_when_launched_without_only_tasks": no_list,
                      "host": PL.this_host(), "run_sources": run_sources, "blocked_sources_on_this_host": blocked,
                      "pair_k_by_experiment_task": {e: {t: sorted(k for k in v if k is not None) for t, v in sorted(d.items())}
                                                    for e, d in pk.items()},
                      "pair_k_by_experiment_editor": {e: sorted(k for k in v if k is not None) for e, v in sorted(pk_ed.items())}},
                     indent=1), flush=True)
    if blocked and not a.dry_run:
        sys.exit(f"refused: host {PL.this_host()} may not run task source(s) {blocked} (schedule.yaml source_hosts "
                 f"{cfg['source_hosts']}); leave those tasks out with --only-tasks")
    Q.run(queue)
    print("[queue] QUEUE DONE", flush=True)
    return 0


def prioritize(ready, editors, first=None):
    """schedule.yaml priority_editors (12-01 16:5x, theo: GPU3 at 0%): the waiting sessions of these editors (under
    their cap) come first, each group in queue order (a stable sort). gpt-oss-120b is the bottleneck (its sessions
    alone take ~20 h) and its server holds a whole card that only computes while one of its sessions asks it to; with
    its sessions first, two of them run whenever a slot is free and the card stays busy. Empty list = queue order."""
    first = first or {}
    tasks = set(first.get("tasks") or [])
    pairs = {(str(e), str(a)) for e, a in (first.get("editor_arms") or [])}
    # 12-01 17:5x (main, for the midnight report): schedule.yaml first_sessions {tasks, editor_arms} - the waiting sessions
    # of those tasks and (editor, arm) pairs come before everything else (the P1 premise per task needs 120b and 2B
    # there first), then priority_editors, then the rest; each group keeps queue order (§9.1).
    def key(sp):
        if sp.get("task") in tasks and (sp["editor"], sp.get("arm")) in pairs:
            return (0, 0)                                    # the first group keeps queue order inside
        return (1, 0 if sp["editor"] in editors else 1)
    if not editors and not (tasks and pairs):
        return ready
    return sorted(ready, key=key)


def pair_table(queue):
    """B5-6, for the analysis: per pair (task, episode, seed, split) and arm key (experiment, arm, editor) the run whose
    result counts: the <id>_rq run when the original failed on infrastructure and was requeued (the infra_failed
    original is ignored), else the original. A pair in which any session was dropped (second infrastructure failure)
    is dropped from EVERY arm and every reference line (1.0_A's too); dropped_pairs lists them, n_dropped counts them."""
    pairs, dropped = {}, set()
    for sp in queue:
        # keyed on episode_id (as the session records and 1.0_A's reference lines are), the seed number only if absent
        pk = (sp["task"], str(sp.get("episode_id") or sp["episode"]), str(sp["seed"]), sp.get("split") or "")
        arm = f"{sp['experiment']} {sp['arm']} {sp['editor']}"
        ent = pairs.setdefault(pk, {}).setdefault(arm, {"use": None, "state": None, "ignored": []})
        if sp["state"] == "dropped":
            dropped.add(pk)
        if sp.get("requeued"):
            if ent["use"]:
                ent["ignored"].append(ent["use"])
            ent["use"], ent["state"] = sp["run_id"], sp["state"]
        elif ent["use"] is None or not ent["use"].endswith("_rq"):
            if sp["state"] == "infra_failed":
                ent["ignored"].append(sp["run_id"])
                ent["state"] = ent["state"] or "infra_failed"
            else:
                ent["use"], ent["state"] = sp["run_id"], sp["state"]
    rows = [{"task": k[0], "episode_id": k[1], "seed": k[2], "split": k[3] or None, "dropped": k in dropped,
             "arms": {a: (dict(v, use=None) if k in dropped else v) for a, v in arms.items()}}
            for k, arms in sorted(pairs.items())]
    return {"updated_at": now_kst(), "rule": pair_table.__doc__.strip(), "pairs": rows,
            "dropped_pairs": [list(k) for k in sorted(dropped)], "n_dropped": len(dropped)}


def count(queue):
    c = {}
    for sp in queue:
        k = f"{sp['experiment']} {sp['arm']} {sp['editor']}"
        c[k] = c.get(k, 0) + 1
    return c


if __name__ == "__main__":
    sys.exit(main())
