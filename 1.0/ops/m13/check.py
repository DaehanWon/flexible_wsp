#!/usr/bin/env python3
"""ops agent, read only (12-01 19:xx, main_13 hand-over; main 19:1x: D on GPU2-3 at once, R on GPU1 after cf5's last
worker). usage: check.py <queue run id> [cf5 run id] [D run id]. Prints one JSON line:
 boundary    the queue has no gpt-oss-120b or qwen3.5-2b session pending, waiting to resume or running, and none that a
             fresh queue (main_13, which rebuilds the list from run ids) would bring back: a session without a final
             result whose _rq run has no result either (fresh_queue_risk)
 cards       per GPU1-3: the queue's running sessions there (no result.json yet), live editor servers there,
             memory.used GiB (nvidia-smi by UUID), clear = none of them and < 2 GiB used
 cf5         the old CounterFact runner: its run.py wrapper alive, each worker finished or not and its sessions without
             a result (the worker that keeps going after its wrapper ended finishes its episode group)
 d_conflict  of those, the sessions runner D would run in its first stages (selection, position answer, validation)
             of its seven tasks: D starts only when this is empty (no session run twice at once)
 d_later     those D runs only in its last stage (tool only, random search): they must be done before D's stage 'main'
 clear_D     boundary and GPU2 and GPU3 clear and no d_conflict
 clear_M3    boundary and GPU4 clear (12-01 22:5x: GPU4 goes to 1.1 M3)
 clear_Q13   GPU1 clear and cf5's wrapper gone and every cf5 worker finished (main_13 then starts on GPU1)
 q13_state   1.0_BC_main_13's run state (status.json), when it exists; runner R starts on GPU1 after it is not running
 clear_R     q13 ended (state not running) and GPU1 clear and cf5 done
 d_stage     runner D's stage (status.json), when a D run id is given"""
import json, subprocess, sys, time
from pathlib import Path
R = Path("/data/daehan/Flexible_WSP/1.0/runs")
CARDS = {"GPU1": "GPU-50776127-27b1-9aa1-3419-85b292da4f04", "GPU2": "GPU-37da427c-e23c-7d0f-9283-075083ce9ac9",
         "GPU3": "GPU-a7b392fa-70f7-934d-38c5-898360e57d31", "GPU4": "GPU-6c3df329-6760-6320-4613-e6a25973be69"}
D_TASKS = {"counterfact_P131", "counterfact_P19", "counterfact_P27", "counterfact_P30", "counterfact_P364",
           "counterfact_P495", "counterfact_P138"}
qid = sys.argv[1]
cf5 = sys.argv[2] if len(sys.argv) > 2 else "1.0_A_main_cf5"
did = sys.argv[3] if len(sys.argv) > 3 else None


def rj(p, d=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return d


def lock_alive(rid):
    """schedule.lock_alive: the run's .lock PID is alive and is a run.py"""
    try:
        pid = int((R / rid / ".lock").read_text().split()[0])
        cmd = Path(f"/proc/{pid}/cmdline")
        return cmd.exists() and b"run.py" in cmd.read_bytes()
    except Exception:
        return False


def final(rid):
    r = rj(R / rid / "result.json")
    return isinstance(r, dict) and r.get("status") != "infra_failed"


q = rj(R / qid / "queue.json", {}) or {}
ss = q.get("sessions") or []
left = {}
for s in ss:
    if s["state"] in ("pending", "pending_resume", "running"):
        left.setdefault(s["editor"], {}).setdefault(s["state"], 0)
        left[s["editor"]][s["state"]] += 1
# a fresh queue (mark_started + check_session) starts something for an original session without a final result when
# its _rq run has no result and either the original left an abort.json (resume: the 'resumed' flag of the old queue
# is not carried over) or no _rq run exists (requeue)
risk = [s["run_id"] for s in ss if s["editor"] in ("gpt-oss-120b", "qwen3.5-2b") and not s["run_id"].endswith("_rq")
        and not final(s["run_id"]) and not (R / (s["run_id"] + "_rq") / "result.json").exists()
        and ((R / s["run_id"] / "abort.json").exists() or not (R / (s["run_id"] + "_rq") / "manifest.json").exists())]
boundary = not any(e in left for e in ("gpt-oss-120b", "qwen3.5-2b")) and not risk
cards = {}
for c, u in CARDS.items():
    try:
        out = subprocess.run(["nvidia-smi", f"--id={u}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        mem = round(float(out.splitlines()[0]) / 1024, 1)
    except Exception:
        mem = None
    sess = [s["run_id"] for s in ss if s["state"] == "running" and s.get("card") == c
            and not (R / s["run_id"] / "result.json").exists()]
    srv = []
    for ed, sv in (q.get("servers") or {}).items():
        st = (rj(R / sv["run_id"] / "server.json", {}) or {}).get("state")
        if sv.get("card") == c and st not in ("failed", "stopped") and lock_alive(sv["run_id"]):
            srv.append(f"{ed}:{sv['run_id']}:{st}")
    cards[c] = {"sessions": sess, "servers": srv, "mem_gib": mem,
                "clear": not sess and not srv and mem is not None and mem < 2.0}
ja = (rj(R / cf5 / "manifest.json", {}) or {}).get("job_args") or []
sd = Path(ja[ja.index("--sessions-dir") + 1]) if "--sessions-dir" in ja[:-1] else R / cf5 / "sessions"
wk, rem = [], []
for f in sorted((R / cf5 / "workers").glob("*.specs.json")):
    wid = f.name[:-len(".specs.json")]
    pr = rj(R / cf5 / "workers" / f"{wid}.progress.json", {}) or {}
    sids = [x["sid"] for x in (rj(f, []) or [])]
    todo = [x for x in sids if not (sd / x / "result.json").exists()]
    fin = pr.get("stage") == "done" or not todo
    if not fin:
        wk.append({"worker": wid, "stage": str(pr.get("stage"))[:70], "remaining": todo})
        rem += todo
cf5_alive = lock_alive(cf5)
first_arm = lambda sid: sid.startswith(("sel__", "val__")) or sid.endswith("__position_oracle")
d_conflict = [x for x in rem if x.split("__")[1] in D_TASKS and first_arm(x)]
d_later = [x for x in rem if x.split("__")[1] in D_TASKS and not first_arm(x)]
out = {"at": time.strftime("%H:%M:%S", time.gmtime(time.time() + 9 * 3600)), "queue": qid, "boundary": boundary,
       "left": left, "fresh_queue_risk": risk[:6], "cards": cards, "cf5_wrapper_alive": cf5_alive,
       "cf5_unfinished_workers": wk, "d_conflict": d_conflict, "d_later": d_later,
       "clear_D": boundary and cards["GPU2"]["clear"] and cards["GPU3"]["clear"] and not d_conflict,
       "clear_M3": boundary and cards["GPU4"]["clear"],
       "clear_Q13": cards["GPU1"]["clear"] and not cf5_alive and not wk}
q13 = rj(R / "1.0_BC_main_13" / "status.json", {}) or {}
out["q13_state"] = q13.get("state")
out["clear_R"] = bool(q13) and q13.get("state") not in ("running", None) and not lock_alive("1.0_BC_main_13") \
    and out["clear_Q13"]
if did:
    st = rj(R / did / "status.json", {}) or {}
    out["d_stage"] = st.get("stage")
    out["d_state"] = st.get("state")
print(json.dumps(out, ensure_ascii=False))
