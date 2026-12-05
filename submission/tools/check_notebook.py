#!/usr/bin/env python3
"""Checks on the executed submission notebook: no errors, every code cell ran, English only, no internal names or paths."""
import json
import re
import sys

nb = json.load(open(sys.argv[1]))
problems = []
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    if c["cell_type"] == "code":
        if c.get("execution_count") is None:
            problems.append(f"cell {i} not executed")
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                problems.append(f"cell {i} error {o.get('ename')}: {o.get('evalue')}")
    text = src + "".join("".join(o.get("text", "")) if isinstance(o.get("text"), (str, list)) else ""
                         for o in c.get("outputs", []))
    if re.search(r"[가-힣ㄱ-ㆎ]", text):
        problems.append(f"cell {i} has Korean text")
    for pat in (r"\bv9\w*", r"\bGSCALE\b", r"\bRMA\w*", r"\bKLD\b", r"\bMM2B?\b", r"/data/", r"/home/", r"cs103", r"bengio",
                r"\b143\.248\.", r"\bGPU\b", r"\bI_N\d", r"\bII_N\d", r"daehan", r"minjunjee"):
        if re.search(pat, src):
            problems.append(f"cell {i} source matches {pat!r}")
size = len(json.dumps(nb))
print(f"cells {len(nb['cells'])}, size {size / 1024:.0f} KiB")
if size > 950 * 1024:
    problems.append("notebook larger than 950 KiB (the repo's pre-commit hook rejects files over 1 MB)")
if problems:
    print("PROBLEMS:\n  " + "\n  ".join(problems))
    sys.exit(1)
print("check ok")
