#!/usr/bin/env python3
"""ops agent (main_13 hand-over, after main_12's wrapper ended): a small editor server that main_12 left live on GPU1-3
with sessions of its editor still to come would be adopted there by main_13 and keep that card from the CounterFact
runners. Write its stop file (the queue's own way) when no session of its editor is running, so none is cut; main_13
then starts that editor's server on GPU4 (its placement) when one of its sessions leads. 120b and 2b servers are left to
main_13's stop_idle (no session left). Prints one line per server. usage: m13_smallsrv.py <old queue run id> [--do]"""
import json, sys, time
from pathlib import Path
R = Path("/data/daehan/Flexible_WSP/1.0/runs")
q = json.loads((R / sys.argv[1] / "queue.json").read_text())
do = "--do" in sys.argv
for ed, sv in (q.get("servers") or {}).items():
    if sv.get("card") not in ("GPU1", "GPU2", "GPU3") or ed in ("gpt-oss-120b", "qwen3.5-2b"):
        continue
    sj = R / sv["run_id"] / "server.json"
    st = (json.loads(sj.read_text()) if sj.exists() else {}).get("state")
    if st in ("failed", "stopped"):
        print("GONE", ed, sv["run_id"], st)
        continue
    busy = [s["run_id"] for s in q["sessions"] if s["editor"] == ed and s["state"] == "running"
            and not (R / s["run_id"] / "result.json").exists()]
    if busy:
        print("KEEP", ed, sv["run_id"], sv["card"], "sessions running:", busy)
    elif do:
        (R / sv["run_id"] / "stop").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + " ops: main_13 hand-over\n")
        print("STOP", ed, sv["run_id"], sv["card"])
    else:
        print("WOULD STOP", ed, sv["run_id"], sv["card"])
