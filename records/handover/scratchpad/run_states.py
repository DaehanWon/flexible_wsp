import json, glob, os, re, sys, collections
# compact state of 1.1 runs (run from the runs folder). Prints every run whose name matches one of the prefixes below,
# every run started on 12-03 from 11:00 KST, and a per-state count for the rescoring runs (1.1_CFP_*).
PREFIX = ("1.1_V9NL412_", "1.1_FRESH2", "1.1_BEH", "1.1_ZSRE", "1.1_MSCALE", "1.1_GENEVAL", "1.1_V9CF", "1.1_V9NLP",
          "1.1_CF16", "1.1_AEFIX_P3s", "1.1_V9Fn_P3s", "1.1_V9GD", "1.1_V9NLR2", "1.1_V9NLE", "1.1_V9NLNS", "1.1_V9NLns")
rows, cfp = [], collections.Counter()
cfp_recent = []
for d in sorted(glob.glob("1.1_*")):
    f = os.path.join(d, "status.json")
    if not os.path.isfile(f):
        continue
    try:
        s = json.load(open(f))
    except Exception as e:
        rows.append((d, "unreadable", "", "", "", "")); continue
    st = s.get("state"); k, n = s.get("k"), s.get("n")
    start = s.get("started_at") or ""; end = s.get("finished_at") or ""
    if d.startswith("1.1_CFP_"):
        cfp[st] += 1
        if start >= "2026-12-03T11:00":
            cfp_recent.append((d, st, k, n, start[11:16], end[11:16]))
        continue
    if d.startswith(PREFIX) or start >= "2026-12-03T11:00":
        rows.append((d, st, k, n, start[5:16], end[11:16], s.get("errors"), s.get("max_memory_allocated_gib")))
for r in rows:
    print(*r, sep=" | ")
print("CFP total by state:", dict(cfp))
for r in cfp_recent:
    print("CFP", *r, sep=" | ")
