#!/usr/bin/env python3
"""Collect FLOPs inputs of every 1.0 / 1.1 session run, per (run, arm, split). Read only, standard library.

Run where the runs live (cs103: `ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 - .' < this`,
penguin: `python3 flops_collect.py /home/penguin/Flexible_WSP/1.0/runs`). Prints one JSON object.

For each session result.json (1.1: <run>/sessions/*/result.json; 1.0: <run>/result.json, one session per run) it reads
  cost.target_tokens_in/out, cost.target_flops, cost.editor_flops, cost.gpu_hours_target/editor, cost.wall_clock_s
  tool_calls[*].target_tokens and name   -> tokens spent by the method's own tool calls (making the edit)
The rest of the session's target tokens (session start: original model's dev answers; test scoring) is "common".
1.0 arms are written "<arm>:<editor>" so that editors stay apart.
Runs without sessions (merge runs etc.) are listed with the token/cost keys their result.json has.
"""
import glob
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
out = {"sessions": {}, "other_runs": {}, "per_session": {}}


def load(f):
    try:
        return json.load(open(f))
    except Exception:
        return None


for rd in sorted(glob.glob(os.path.join(root, "1.1_*")) + glob.glob(os.path.join(root, "1.0_*"))):
    run = os.path.basename(rd)
    sess = glob.glob(os.path.join(rd, "sessions", "*", "result.json"))
    one = False
    if not sess and os.path.exists(os.path.join(rd, "result.json")):
        d0 = load(os.path.join(rd, "result.json"))
        if isinstance(d0, dict) and isinstance(d0.get("cost"), dict) and "target_flops" in d0["cost"]:
            sess, one = [os.path.join(rd, "result.json")], True
    if sess:
        for f in sess:
            d = load(f)
            if not isinstance(d, dict):
                continue
            c = d.get("cost") or {}
            by_tool = {}
            for t in d.get("tool_calls") or []:
                if isinstance(t, dict):
                    n = t.get("name") or "?"
                    by_tool[n] = by_tool.get(n, 0) + int(t.get("target_tokens") or 0)
            arm = str(d.get("arm"))
            if run.startswith("1.0_") and d.get("editor"):
                arm = f"{arm}:{d.get('editor')}"
            key = "|".join([run, arm, str(d.get("split")), str(d.get("status"))])
            a = out["sessions"].setdefault(key, {"n": 0, "tok_in": 0, "tok_out": 0, "target_flops": 0, "editor_flops": 0,
                                                 "gpu_h": 0.0, "wall_s": 0.0, "tool_tokens": 0, "by_tool": {},
                                                 "editor": d.get("editor"), "tasks": set()})
            a["n"] += 1
            a["tok_in"] += int(c.get("target_tokens_in") or 0)
            a["tok_out"] += int(c.get("target_tokens_out") or 0)
            a["target_flops"] += int(c.get("target_flops") or 0)
            a["editor_flops"] += int(c.get("editor_flops") or 0)
            a["gpu_h"] += float(c.get("gpu_hours_target") or 0) + float(c.get("gpu_hours_editor") or 0)
            a["wall_s"] += float(c.get("wall_clock_s") or 0)
            a["tool_tokens"] += sum(by_tool.values())
            for k, v in by_tool.items():
                a["by_tool"][k] = a["by_tool"].get(k, 0) + v
            sid = run if one else os.path.basename(os.path.dirname(f))
            out["per_session"][run + "/" + sid] = [
                arm, str(d.get("split")), str(d.get("status")), sum(by_tool.values()),
                int(c.get("editor_flops") or 0), int(c.get("target_tokens_in") or 0) + int(c.get("target_tokens_out") or 0)]
            a["tasks"].add(str(d.get("task")))
    else:
        f = os.path.join(rd, "result.json")
        d = load(f) if os.path.exists(f) else None
        if isinstance(d, dict):
            keep = {}

            def walk(o, p):
                if isinstance(o, dict):
                    for k, v in o.items():
                        q = p + "." + k if p else k
                        if any(s in k.lower() for s in ("token", "flop", "gpu_hours", "n_rules", "timing", "steps")):
                            if not isinstance(v, (dict, list)) or len(json.dumps(v)) < 400:
                                keep[q] = v
                        if isinstance(v, dict) and len(p.split(".")) < 2:
                            walk(v, q)
            walk(d, "")
            out["other_runs"][run] = keep
for a in out["sessions"].values():
    a["tasks"] = len(a["tasks"])
print(json.dumps(out, ensure_ascii=False))
