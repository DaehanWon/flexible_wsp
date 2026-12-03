# cs103, cwd code/mergescale_04533e6, the project venv, NO GPU: every entry of the 36 cases goes through the tool's own
# stack_check.load_sessions (result status, edits.npz rank-1 stack, strength_k vs s{i}_scale) and draw_bundles-style kind check
import glob
import json
import sys

sys.path.insert(0, "1.0/tools")
import stack_check as S  # noqa: E402

ents = {"l412": sorted(p.split("/runs/")[1].replace("/sessions/", "/") for p in glob.glob("1.0/runs/1.1_V9NL412_F*/sessions/*")),
        "l34": sorted(p.split("/runs/")[1].replace("/sessions/", "/") for p in glob.glob("1.0/runs/1.1_V9Fn_cf[1-9]/sessions/*"))}
for m, es in ents.items():
    sel, skipped = S.load_sessions(es, [])
    lay = sorted({tuple(sorted(e["layer"] for e in edits)) for s in sel for edits, _ in s["stack"]})
    print(m, "entries", len(es), "loaded", len(sel), "skipped", [(x["entry"], x["reason"]) for x in skipped],
          "layer sets", [(l[0], l[-1], len(l)) for l in lay], "n_stack", sorted({len(s["stack"]) for s in sel}),
          "unused_keys", sorted({k for s in sel for k in s["edit_info"]["unused_keys"]}),
          "tasks", len({s["task"] for s in sel}))
