#!/usr/bin/env python3
"""ops agent, read only (12-01 19:xx, main_13): is the stage boundary reached, and are GPU1-3 clear for the 1.0_A
CounterFact runners? usage: m13_check.py <queue run id> [cf5 run id]
 boundary : the queue has no gpt-oss-120b or qwen3.5-2b session pending, waiting to resume, or running
 clear    : no running session of the queue on GPU1-3 (no result.json yet), no live editor server on GPU1-3, the
            1.0_A_main_cf5 workers finished (every progress file 'done' or its sessions all have result.json), and each
            card's memory.used < 2 GiB (nvidia-smi by UUID, GPU1-3 only)
Prints one JSON line."""
import json, subprocess, sys, time
from pathlib import Path
P = Path("/data/daehan/Flexible_WSP")
R = P / "1.0" / "runs"
CARDS = {"GPU1": "GPU-50776127-27b1-9aa1-3419-85b292da4f04", "GPU2": "GPU-37da427c-e23c-7d0f-9283-075083ce9ac9",
         "GPU3": "GPU-a7b392fa-70f7-934d-38c5-898360e57d31"}
qid = sys.argv[1]
cf5 = sys.argv[2] if len(sys.argv) > 2 else "1.0_A_main_cf5"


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


q = rj(R / qid / "queue.json", {}) or {}
ss = q.get("sessions") or []
left = {}
for s in ss:
    if s["state"] in ("pending", "pending_resume", "running"):
        left.setdefault(s["editor"], {}).setdefault(s["state"], 0)
        left[s["editor"]][s["state"]] += 1
boundary = not any(e in left for e in ("gpt-oss-120b", "qwen3.5-2b"))
run_on = [{"run_id": s["run_id"], "editor": s["editor"], "card": s.get("card")} for s in ss
          if s["state"] == "running" and s.get("card") in CARDS and not (R / s["run_id"] / "result.json").exists()]
srv_on = []
for ed, sv in (q.get("servers") or {}).items():
    st = (rj(R / sv["run_id"] / "server.json", {}) or {}).get("state")
    live = st not in ("failed", "stopped") and lock_alive(sv["run_id"])
    if sv.get("card") in CARDS and live:
        srv_on.append({"editor": ed, "run_id": sv["run_id"], "card": sv.get("card"), "state": st,
                       "stop_file": (R / sv["run_id"] / "stop").exists()})
wk = []
for f in sorted((R / cf5 / "workers").glob("*.specs.json")):
    wid = f.name[:-len(".specs.json")]
    pr = rj(R / cf5 / "workers" / f"{wid}.progress.json", {}) or {}
    sids = [x["sid"] for x in (rj(f, []) or [])]
    ja = (rj(R / cf5 / "manifest.json", {}) or {}).get("job_args") or []
    sd = Path(ja[ja.index("--sessions-dir") + 1]) if "--sessions-dir" in ja[:-1] else R / cf5 / "sessions"
    done = sum((sd / x / "result.json").exists() for x in sids)
    pf = R / cf5 / "workers" / f"{wid}.progress.json"
    age = time.time() - pf.stat().st_mtime if pf.exists() else None
    finished = pr.get("stage") == "done" or done == len(sids)
    wk.append({"worker": wid, "stage": str(pr.get("stage"))[:60], "done": f"{done}/{len(sids)}", "finished": finished,
               "progress_age_min": round(age / 60, 1) if age is not None else None})
mem = {}
for c, u in CARDS.items():
    try:
        out = subprocess.run(["nvidia-smi", f"--id={u}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        mem[c] = round(float(out.splitlines()[0]) / 1024, 1)
    except Exception:
        mem[c] = None
cf5_driver = lock_alive(cf5)
clear = boundary and not run_on and not srv_on and all(w["finished"] for w in wk) and not cf5_driver \
    and all(v is not None and v < 2.0 for v in mem.values())
print(json.dumps({"at": time.strftime("%H:%M:%S", time.gmtime(time.time() + 9 * 3600)), "queue": qid, "boundary": boundary, "left": left,
                  "queue_sessions_on_gpu1_3": run_on, "servers_on_gpu1_3": srv_on, "cf5_driver_alive": cf5_driver,
                  "cf5_workers": wk[-3:], "mem_used_gib": mem, "clear_for_refs": clear}, ensure_ascii=False))
