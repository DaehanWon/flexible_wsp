#!/usr/bin/env python3
"""Print a JSON list of recent 1.1 runs from one runs folder (read only).

Used by publish_profile.sh for the public dashboard. It reads only status.json files; it lists no processes.
Runs either locally (penguin) or on cs103 through `ssh cs103 'cd <runs> && python3 - <host>' < this file`.

    python3 profile_snapshot.py [HOST] [RUNS_DIR]
"""
import glob
import json
import os
import sys
import time

host = sys.argv[1] if len(sys.argv) > 1 else "?"
runs = sys.argv[2] if len(sys.argv) > 2 else "."
KEEP = ("run_id", "state", "stage", "k", "n", "errors", "started_at", "updated_at", "smoke", "attempt")
now = time.time()
out = []
for f in glob.glob(os.path.join(runs, "1.1_*", "status.json")):
    try:
        age = now - os.path.getmtime(f)
        if age > 36 * 3600:
            continue
        with open(f) as fh:
            s = json.load(fh)
    except Exception:
        continue
    row = {k: s.get(k) for k in KEEP}
    row["run_id"] = row["run_id"] or os.path.basename(os.path.dirname(f))
    row["host"] = host
    row["age_s"] = int(age)
    out.append(row)
print(json.dumps(out, ensure_ascii=False))
