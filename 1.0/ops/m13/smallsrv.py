#!/usr/bin/env python3
"""ops agent (main_13 hand-over, after main_12's wrapper ended, so main_12 starts nothing new): every editor server
main_12 left live is stopped the queue's way (its stop file), each only when no session of its editor is running on it,
so none is cut. Why all (12-01 22:5x plan): GPU2-3 go to runner D, GPU4 to 1.1 M3 (its own 2B server), and main_13
starts the servers it needs on GPU1 itself (the 4b one at 0.20; main_12's 4b ran at 0.22, which would leave room for
one 4B session instead of two). Prints one line per server: GONE, KEEP (a session runs: try again), STOP, or WOULD STOP
(without --do), then DONE. usage: smallsrv.py <old queue run id> [--do]"""
import json, sys, time
from pathlib import Path
R = Path("/data/daehan/Flexible_WSP/1.0/runs")
q = json.loads((R / sys.argv[1] / "queue.json").read_text())
do = "--do" in sys.argv
for ed, sv in (q.get("servers") or {}).items():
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
