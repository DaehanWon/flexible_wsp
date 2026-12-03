"""p.md §4.6 manual check: for each session record (path to result.json), 10 answers drawn at random (numpy seed 20261205
plus the session id) from its target outputs and control outputs together, each beside the original model's answer."""
import json, sys, zlib
import numpy as np

for f in sys.argv[1:]:
    d = json.load(open(f))
    sid = d.get("session_id") or d.get("run_id")
    td = d.get("test_detail") or {}
    grp = {k: (v.get("successes"), v.get("count"), v.get("base_successes")) for k, v in (td.get("by_group") or {}).items()}
    items = [("T", x) for x in (d.get("test_target_outputs") or [])] + \
            [("C:" + str(x.get("group", ""))[:7], x) for x in (d.get("example_outputs") or []) if x.get("group") != "targets"]
    rng = np.random.default_rng(20261205 + zlib.crc32(str(sid).encode()) % 100000)
    pick = rng.choice(len(items), min(10, len(items)), replace=False) if items else []
    print("=" * 100)
    print(sid, "| test", round(d.get("test_reward") or 0, 3), "| groups", json.dumps(grp), "| rule", repr((d.get("detail") or {}).get("rule", ""))[:90])
    for i in sorted(pick):
        k, x = items[i]
        print(f"  {k:9s} ok={str(x.get('success'))[:1]} | Q {str(x.get('question'))[-70:]!r} | ORIG {str(x.get('original_output'))[:45]!r} | EDIT {str(x.get('output'))[:70]!r}")
