#!/usr/bin/env python3
"""ops agent (main_13 hand-over, after main_12's wrapper ended, so main_12 starts nothing new): editor servers main_13
must not adopt as they are. (a) A small server live on GPU1-3 (0.8b, 4b or 20b) with sessions of its editor still to
come would be adopted there and keep that card from the CounterFact runners. (b) The qwen3.5-4b server main_12 started
at gpu_memory_utilization 0.22 (21.0 GiB): adopted on GPU4 it leaves room for one 4B session, not two (21.0 + 2 x 33 =
87.0 > 86.0); main_13 starts its own at 0.20. Each is stopped the queue's way (its stop file) only when no session of
its editor is running on it, so none is cut. (c) The gpt-oss-120b (GPU3) and qwen3.5-2b (GPU2) servers: no session of
theirs is left at the boundary, so they go now (what main_13's stop_idle would do a few minutes later) and runner D
gets GPU2-3 sooner. Prints one line per server: GONE, KEEP (a session runs: try again), STOP, or WOULD STOP (without --do), then DONE.
usage: smallsrv.py <old queue run id> [--do]"""
import json, sys, time
from pathlib import Path
R = Path("/data/daehan/Flexible_WSP/1.0/runs")
q = json.loads((R / sys.argv[1] / "queue.json").read_text())
do = "--do" in sys.argv
for ed, sv in (q.get("servers") or {}).items():
    if sv.get("card") not in ("GPU1", "GPU2", "GPU3") and ed not in ("qwen3.5-4b", "gpt-oss-120b", "qwen3.5-2b"):
        continue
    sj = R / sv["run_id"] / "server.json"
    st = (json.loads(sj.read_text()) if sj.exists() else {}).get("state")
    if st in ("failed", "stopped") or (R / sv["run_id"] / "stop").exists():
        print("GONE", ed, sv["run_id"], st)
        continue
    busy = [s["run_id"] for s in q["sessions"] if s["editor"] == ed and s["state"] == "running"
            and not (R / s["run_id"] / "result.json").exists()]
    if busy:
        print("KEEP", ed, sv["run_id"], sv.get("card"), "sessions running:", busy)
    elif do:
        (R / sv["run_id"] / "stop").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + " ops: main_13 hand-over\n")
        print("STOP", ed, sv["run_id"], sv.get("card"))
    else:
        print("WOULD STOP", ed, sv["run_id"], sv.get("card"))
print("DONE")                                    # the caller tells a full answer from a cut connection
