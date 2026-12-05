#!/usr/bin/env python3
"""Checks on the executed submission notebook: no errors, every code cell ran, English only, no internal names or paths."""
import io
import json
import re
import sys
import tokenize

nb = json.load(open(sys.argv[1]))
problems = []
MAX_KIB = float(sys.argv[2]) if len(sys.argv) > 2 else 950
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    if src.startswith("#@title Bundled source code"):          # the bundled code: base64 only
        if c.get("execution_count") is None:
            problems.append(f"cell {i} not executed")
        continue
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
    if c["cell_type"] == "code" and any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(
            "\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("!", "%")))).readline)):
        problems.append(f"cell {i} has a comment")
    pats = [r"\bv9\w*", r"\bGSCALE\b", r"\bRMA\w*", r"\bKLD\b", r"\bMM2B?\b", r"/data/", r"/home/", r"cs103", r"bengio",
            r"\b143\.248\.", r"\bI_N\d", r"\bII_N\d", r"daehan", r"minjunjee"]
    if c["cell_type"] == "markdown":
        pats.append(r"\bGPU\b")                                       # no hardware in the text cells
    for pat in pats:
        if re.search(pat, src):
            problems.append(f"cell {i} source matches {pat!r}")
size = len(json.dumps(nb))
print(f"cells {len(nb['cells'])}, size {size / 1024:.0f} KiB")
if size > MAX_KIB * 1024:
    problems.append(f"notebook larger than {MAX_KIB:.0f} KiB")
if problems:
    print("PROBLEMS:\n  " + "\n  ".join(problems))
    sys.exit(1)
print("check ok")
