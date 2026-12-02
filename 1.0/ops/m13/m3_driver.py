#!/usr/bin/env python3
"""ops agent (12-01 22:4x, main: 1.1 M3 on one cs103 card at the main_12 -> main_13 boundary). Runs ON cs103, launched by
go.sh after main_13's launch10 has pushed the code (session_m3.py is not on cs103 before that).

What it does, in order (every run through 1.0/tools/run.py, so each has its manifest, ledger lines and code hash):
  1. one Qwen3.5-2B editor server on the given card (editors.yaml, as the queue starts it: 0.15 of the card, 14.3 GiB)
  2. the same 2B pairs as 1.0_B (from the main_12 queue.json: editor qwen3.5-2b, arm tool, experiment 1.0_B), in this
     order: output_code_remapping, ifeval_english_lowercase, ifeval_json_format, counterfact_P131 (8 each, pair k order);
     run id 1.1_M3_qwen3.5-2b_<task>_ep<e>_s<s>_test, job 1.0/tools/session_m3.py, experiment 1.1_M3, arm tool
  3. the first session alone: its result.json must have every top-level key a 1.0_B 2B result has (directive §12 record)
     and a final status; its peak memory (progress.json max_memory_reserved_gib) is printed. Anything else: stop here.
  4. the rest, at most 2 at a time: a session starts only when the card's memory.free minus what the running sessions
     may still take (33 GiB each minus what they hold now) keeps the card under 86.0 GiB with one more session (33), and
     240 s after the last launch or once it reported a stage past "load". A session that ends infra_failed is run once
     more as <run id>_r2 (not _rq: build_data.dropped_pairs would drop that pair from the 1.0 tests); a second
     failure is recorded and skipped.
  5. stop the server (its stop file) when every session has ended. State in tmp/ops_agent/m3_state.json each poll.
usage: m3_driver.py --uuid <card UUID> --commit <git commit> --code <code hash> [--queue 1.0_BC_main_12] [--dry-run]
       [--max 2]   (commit and code hash: the Mac's HEAD and `run.py --code-hash` right after the push, as launch10 uses)"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path("/data/daehan/Flexible_WSP")
RUNS = ROOT / "1.0" / "runs"
PY = str(ROOT / ".venv" / "bin" / "python")
TASKS = ["output_code_remapping", "ifeval_english_lowercase", "ifeval_json_format", "counterfact_P131"]
NEED, CAP, TOTAL = 33.0, 86.0, 97887 / 1024
STATE = ROOT / "tmp" / "ops_agent" / "m3_state.json"


def rj(p, d=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return d


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() + 9 * 3600)) + "+09:00"


def log(m):
    print(f"[m3 {now()}] {m}", flush=True)


def lock_alive(rid):
    try:
        pid = int((RUNS / rid / ".lock").read_text().split()[0])
        cmd = Path(f"/proc/{pid}/cmdline")
        return cmd.exists() and b"run.py" in cmd.read_bytes()
    except Exception:
        return False


def free_gib(uuid):
    try:
        o = subprocess.run(["nvidia-smi", f"--id={uuid}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        return float(o.splitlines()[0]) / 1024
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uuid", required=True)
    ap.add_argument("--queue", default="1.0_BC_main_12")
    ap.add_argument("--max", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--commit", default="DRY")
    ap.add_argument("--code", default="DRY")
    ap.add_argument("--tasks", default=",".join(TASKS), help="main 12-02 02:1x: a subset, so two drivers on two cards split the pairs")
    ap.add_argument("--tag", default="", help="suffix of this driver's state file and editor server run id")
    ap.add_argument("--smoke-prefix", default="1.1_M3smoke_", help="run id prefix of the smoke sessions (a restarted driver: a new one)")
    # main 12-02 05:0x (independent review 04:5x item 1): the cards M3 leaves are filled by the same interface with another
    # editor on the same pairs (e.g. Qwen3.5-0.8B, experiment 1.1_M3_e08, run prefix 1.1_M3e08). The pairs stay the 2B pairs
    # of 1.0_B (--pairs-editor), so every reference column (1.0 2B, 120b, v4, M3) is on the same pairs. Defaults = M3.
    ap.add_argument("--editor", default="qwen3.5-2b", help="editor model of the sessions and of the editor server")
    ap.add_argument("--pairs-editor", default="qwen3.5-2b", help="whose 1.0_B tool sessions give the pair list")
    ap.add_argument("--experiment", default="1.1_M3")
    # main 12-02 05:3x (direction review: the same tool for the large editor): gpt-oss-120b's server takes 80.3 GiB of a card
    # (editors.yaml), so its sessions run on another card; default = the sessions' card, as for the 2B
    ap.add_argument("--server-uuid", default=None, help="card of the editor server (default: --uuid)")
    ap.add_argument("--run-prefix", default="1.1_M3", help="run ids <prefix>_<editor>_<task>_ep<e>_s<s>_test, server <prefix>_server_<editor>")
    # main 12-02 05:5x (M3p = the editor's sentence + the v7 tool procedure, branch daehanwon/1.1-m3p): the sessions may run
    # from a separate code folder inside the project folder (code/m3p_a827dab: its own 1.0/tools, configs, prereg; 1.0/runs,
    # 1.0/cost, data and model_params.json are links to the project's), so the frozen main code is not touched. The run.py of
    # that folder is used and its code hash is checked. Defaults = the main folder and session_m3.py (M3, e120, e08).
    ap.add_argument("--tree", default="", help="code folder relative to the project folder (default: the project folder)")
    ap.add_argument("--job", default="1.0/tools/session_m3.py", help="session job script (M3p: 1.0/tools/session_m3p.py)")
    # main 12-02 22:0x (M3p8 / M3p9 on the five final-check pairs where v8's dev reward < 0.5, plan "사전 등록 보강: 작은
    # 편집자(2B)를 v8이 약한 다섯 짝에만"): explicit pairs fam:episode:seed:source instead of the 1.0_B queue; empty = as before
    ap.add_argument("--pairs", default="", help="fam:episode:seed:source,... (overrides --queue/--tasks)")
    a = ap.parse_args()
    TREE = ROOT / a.tree if a.tree else ROOT
    global STATE
    if a.tag:
        STATE = STATE.with_name(f"m3_state_{a.tag}.json")
    run_tasks = [t for t in a.tasks.split(",") if t]
    chash = subprocess.run([PY, str(TREE / "1.0/tools/run.py"), "--code-hash"], capture_output=True, text=True,
                           cwd=str(TREE)).stdout.strip()
    if not a.dry_run and (a.code != chash or not (TREE / a.job).exists()):
        sys.exit(f"refused: given code hash {a.code} vs server code {chash} ({TREE}), {a.job} present: "
                 f"{(TREE / a.job).exists()} (start after the push)")
    commit, code = a.commit, a.code
    q = rj(RUNS / a.queue / "queue.json", {}) or {}
    src = [s for s in q.get("sessions", []) if s["editor"] == a.pairs_editor and s["arm"] == "tool"
           and s["experiment"] == "1.0_B" and s["task"] in run_tasks and not s["run_id"].endswith("_rq")]
    src.sort(key=lambda s: (TASKS.index(s["task"]), s.get("pair_k") if s.get("pair_k") is not None else 99))
    ref_keys = set((rj(RUNS / "1.0_B_tool_qwen3.5-2b_output_code_remapping_ep9_s0_test" / "result.json", {}) or {}))
    specs = [{"run_id": f"{a.run_prefix}_{a.editor}_{s['task']}_ep{s['episode']}_s{s['seed']}_test", "task": s["task"],
              "episode": s["episode"], "seed": s["seed"], "pair_k": s.get("pair_k"), "source": s.get("source"),
              "state": "pending"} for s in src]
    if a.pairs:
        specs = []
        for item in [x for x in a.pairs.split(",") if x]:
            fam, ep, sd, srcname = item.split(":")
            specs.append({"run_id": f"{a.run_prefix}_{a.editor}_{fam}_ep{ep}_s{sd}_test", "task": fam, "episode": int(ep),
                          "seed": int(sd), "pair_k": None, "source": srcname, "state": "pending"})
    log(f"{len(specs)} sessions: " + ", ".join(f"{t} {sum(x['task'] == t for x in specs)}"
                                               for t in sorted({x['task'] for x in specs})))

    def run_py(args, rid):
        cmd = [PY, str(TREE / "1.0/tools/run.py"), "--git-commit", commit, "--expect-code-hash", code] + args
        if a.dry_run:
            log("DRY " + " ".join(cmd))
            return True
        (STATE.parent).mkdir(parents=True, exist_ok=True)
        out = open(STATE.parent / f"m3_{rid}.out", "ab")
        p = subprocess.Popen(cmd, cwd=str(TREE), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        log(f"launched {rid} (pid {p.pid})")
        return True

    n = 1
    base = f"{a.run_prefix}_server_{a.editor}" + (f"_{a.tag}" if a.tag else "")
    srv = base
    while (RUNS / srv / "manifest.json").exists() and not a.dry_run:
        n += 1
        srv = f"{base}_{n}"
    run_py(["--run-id", srv, "--job", "1.0/tools/editor_server.py", "--config", "1.0/configs/editors.yaml", "--kind",
            "server", "--editor", a.editor, "--experiment", a.experiment, "--gpus", a.server_uuid or a.uuid], srv)

    def sess_args(sp):
        return ["--run-id", sp["run_id"], "--job", a.job, "--config", "1.0/configs/session.yaml",
                "--kind", "session", "--experiment", a.experiment, "--arm", "tool", "--editor", a.editor,
                "--target", "google/gemma-3-4b-it", "--task", sp["task"], "--episode", str(sp["episode"]),
                "--seed", str(sp["seed"]), "--gpus", a.uuid, "--", "--server-run", srv, "--split", "test"] \
            + (["--pair", str(sp["pair_k"])] if sp.get("pair_k") is not None else []) \
            + (["--source", sp["source"]] if sp.get("source") else [])
    if a.dry_run:
        for sp in specs[:2]:
            run_py(sess_args(sp), sp["run_id"])
        log(f"dry run: server {srv}, reference record keys {len(ref_keys)}")
        return 0
    t0 = time.time()
    while (rj(RUNS / srv / "server.json", {}) or {}).get("state") != "ready":
        st = (rj(RUNS / srv / "server.json", {}) or {}).get("state")
        if st == "failed" or time.time() - t0 > 1800:
            sys.exit(f"server {srv} not ready ({st}) after {time.time() - t0:.0f} s")
        time.sleep(20)
    log(f"server {srv} ready after {time.time() - t0:.0f} s")
    last = [0.0, None]

    def settled():
        if not last[1]:
            return True
        st = rj(RUNS / last[1] / "status.json", {}) or {}
        return time.time() - last[0] > 240 or str(st.get("stage") or "") not in ("", "starting", "load", "start")

    def peak_of(rid):
        """main 12-02 03:5x: the session's progress.json has max_memory_allocated_gib and memory_reserved_gib_now, not
        max_memory_reserved_gib (the first smokes logged 'peak reserved None GiB', and the first-session gate below would
        have stopped the driver on a peak that is not a number). The largest of the memory numbers it does write."""
        pg = rj(RUNS / rid / "progress.json", {}) or {}
        nums = [pg.get(k) for k in ("max_memory_reserved_gib", "max_memory_allocated_gib", "memory_reserved_gib_now")]
        nums = [x for x in nums if isinstance(x, (int, float))]
        return max(nums) if nums else None

    def holds(sp):
        """GiB a running session may still take: 33 minus what it holds now (progress.json), all 33 if unknown"""
        nowr = (rj(RUNS / sp["run_id"] / "progress.json", {}) or {}).get("memory_reserved_gib_now")
        return max(0.0, NEED - nowr) if isinstance(nowr, (int, float)) else NEED

    def check(sp):
        res = rj(RUNS / sp["run_id"] / "result.json")
        if res:
            if res.get("status") == "infra_failed" and not sp.get("requeued"):
                # main 12-01 23:2x: "_r2", never "_rq". build_data.dropped_pairs drops a pair from EVERY 1.0 column
                # when a run id ending in _rq fails on infrastructure, without looking at the experiment; a 1.1_M3
                # failure must not remove pairs from the 1.0 tests.
                specs.insert(specs.index(sp) + 1, dict(sp, run_id=sp["run_id"] + "_r2", state="pending", requeued=True))
                sp["state"] = "infra_failed"
            else:
                sp["state"] = "done" if res.get("status") != "infra_failed" else "dropped"
            return
        if not lock_alive(sp["run_id"]) and time.time() - sp.get("t", 0) > 180:
            sp["state"] = "ended_without_result"

    def write_state(note=""):
        STATE.write_text(json.dumps({"updated_at": now(), "server": srv, "note": note, "sessions": specs}, indent=1))
    # 2b. main 12-02 01:2x (theo "퀄리티도 제대로", p.md §4.4 smoke n=2): two smoke sessions first (run.py --smoke,
    # status smoke, left out of every analysis), one code-remapping pair and one CounterFact P131 pair; then wait for
    # main's flag tmp/ops_agent/m3_smoke_ok, written only after main read their records (the editor's rule sentences,
    # the generated questions and controls, the answers). No real session starts before that.
    smoke = [sp for sp in specs if sp["task"] == "output_code_remapping"][:1] + \
            [sp for sp in specs if sp["task"] == "ifeval_json_format"][:1] + \
            [sp for sp in specs if sp["task"] == "counterfact_P131"][:1]     # JSON added 12-02 02:2x (review: the
            # generation defect showed on a format rule): a smoke covers code, JSON and CounterFact
    # main 12-02 03:3x (after the first smoke: a session runs its whole budget, about 1.5 h, so two smokes in a row hold a
    # card for 3 h): the smokes start together (server 14.3 + 2 x 33 GiB <= 86), 150 s apart, and are waited for together.
    # --smoke-prefix: a restarted driver must not reuse the run ids of the smokes of the driver it replaces.
    flag = ROOT / "tmp" / "ops_agent" / (f"m3_smoke_ok_{a.tag}" if a.tag else "m3_smoke_ok")   # review 02:3x: one flag per driver
    if flag.exists():
        log(f"{flag} exists: the smokes were read by main already, none is run again")
        smoke = []
    # 12-02 05:3x: at most --max smokes at a time (a driver with all four tasks has three smokes: 3 x 33 GiB would pass the cap)
    for c0 in range(0, len(smoke), max(1, a.max)):
        chunk, rids = smoke[c0:c0 + max(1, a.max)], []
        for sp in chunk:
            rid = sp["run_id"].replace(f"{a.run_prefix}_", a.smoke_prefix, 1)
            run_py(["--smoke"] + sess_args(dict(sp, run_id=rid)), rid)
            rids.append(rid)
            if sp is not chunk[-1]:
                time.sleep(150)
        for rid in rids:
            t1 = time.time()
            while not (RUNS / rid / "result.json").exists() and (lock_alive(rid) or time.time() - t1 < 180):
                time.sleep(30)
                write_state(f"smoke {rid}")
            r = rj(RUNS / rid / "result.json", {}) or {}
            peak = peak_of(rid)
            log(f"smoke {rid}: status {r.get('status')}, test {r.get('test_reward')}, format_errors {r.get('format_errors')}, "
                f"peak reserved {peak} GiB, missing keys {sorted(ref_keys - set(r))}")
    log(f"smoke done; waiting for {flag}")
    t1 = time.time()
    while not flag.exists():
        if time.time() - t1 > 6 * 3600:
            (RUNS / srv / "stop").write_text(now() + " m3_driver: no smoke OK flag in 6 h\n")
            sys.exit(3)
        write_state("waiting for main's smoke OK flag")
        time.sleep(60)
    log("smoke OK flag seen")
    # 3. the first session alone, then its record and peak memory
    first = specs[0]
    run_py(sess_args(first), first["run_id"])
    first["state"], first["t"] = "running", time.time()
    last[:] = [time.time(), first["run_id"]]
    while first["state"] == "running":
        time.sleep(30)
        check(first)
        write_state("first session")
    res = rj(RUNS / first["run_id"] / "result.json", {}) or {}
    peak = peak_of(first["run_id"])
    missing = sorted(ref_keys - set(res))
    log(f"first session {first['run_id']}: state {first['state']}, status {res.get('status')}, test_reward "
        f"{res.get('test_reward')}, peak reserved {peak} GiB, record keys missing vs 1.0_B: {missing}")
    if first["state"] != "done" or missing or not isinstance(peak, (int, float)) or peak > NEED:
        write_state(f"STOPPED after the first session: state {first['state']}, missing {missing}, peak {peak}")
        (RUNS / srv / "stop").write_text(now() + " m3_driver: stopped after the first session\n")
        sys.exit(2)
    # 4. the rest, at most --max at a time
    while True:
        for sp in specs:
            if sp["state"] == "running":
                check(sp)
        running = [s for s in specs if s["state"] == "running"]
        pend = [s for s in specs if s["state"] == "pending"]
        if not pend and not running:
            break
        room = min(free_gib(a.uuid), CAP - (TOTAL - free_gib(a.uuid))) - sum(holds(s) for s in running)
        if pend and len(running) < a.max and room >= NEED and settled():
            sp = pend[0]
            run_py(sess_args(sp), sp["run_id"])
            sp["state"], sp["t"] = "running", time.time()
            last[:] = [time.time(), sp["run_id"]]
        write_state()
        time.sleep(20)
    (RUNS / srv / "stop").write_text(now() + " m3_driver: all sessions ended\n")
    write_state("all sessions ended, server stopped")
    log("done: " + ", ".join(f"{k} {sum(s['state'] == k for s in specs)}" for k in ("done", "dropped", "ended_without_result")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
