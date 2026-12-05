#!/usr/bin/env python3
"""Fill the README template's placeholders from requirements.json: python3 fill_readme.py README.md requirements.json OUT"""
import json
import sys

tpl, req, out = open(sys.argv[1]).read(), json.load(open(sys.argv[2])), sys.argv[3]


def table(rows):
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


m = req["minimum"]
body = (table(req["stages"]) + "\n\nSecondary storage (disk):\n\n" + table(req["disk"]) +
        f"\n\nTo run every stage: at least **{m['host_ram_gib']} GiB of RAM**, **{m['gpu_gib']} GiB of accelerator memory** "
        f"and **{m['disk_gb']} GB of free disk**.")
s = tpl.replace("__REQ_TABLE__", body).replace("__GPU_HOURS__", req["gpu_hours"])
assert "__" not in s.replace("__init__", ""), "unfilled placeholder"
open(out, "w").write(s)
print("wrote", out)
