#!/usr/bin/env python3
"""1.1-v9gatedz copy (12-05 03:2x) of 1.1-gscalefix's gscalefix_resolve.py (9852c66) + source gcrdz = 1.1-v9gatedz's
v9_gate_crdz_auto (run commit b20846f) trained by 1.1_SC_gc_crdz_<short>; everything else unchanged.
1.1-gscalefix copy (12-05 02:5x) of 1.0/ops/m13/gscale_resolve.py with one more source arm, gcn = 1.1-v9gatecn's
v9_gate_cn_auto (run commit 58428de) trained by the job lines 1.1_SC_gc_cn_<short> (named so the launcher sizes them as the
1.1_SC_gc_* lines, 36 GiB); gc / lora unchanged. Used on 1.1/prereg/gscalefix/gstack_scale_<b>.gcn.json:
  ssh cs103 'cd /data/daehan/Flexible_WSP && .venv/bin/python -I - 1.1/prereg/gscalefix/gstack_scale_I_N20.gcn.json gcn \
      --write 1.1/prereg/gscalefix/resolved/gstack_scale_I_N20.gcn.json' < 1.1/variants/1.1-gscalefix/1.0/ops/gscalefix_resolve.py
Original text below.
1.1 GSCALE (draft helper, 12-04): fill the "train" slots of ONE source arm (gc or lora) of a registered scale bundle with the
1.1_SC_<src>_<short>_<episode>_<seed> session that trained it. CPU only, reads cs103's 1.0/runs; writes nothing unless
--write. Every other field of the registered file is kept byte for byte in meaning (keys, order, the other arms' sources).
A slot is filled only by exactly one session that: is in run 1.1_SC_<src>_<short>_<e>_<s> (scale_bundles.py's naming) whose
status.json state is ok, session status ok, split test, task / episode / seed = the key, edits.npz present, arm v9_gate_cheap_auto (gc) or lora_ours_ref with lr 2e-4 and
accum 2 (lora), run commit 46a94a8 (gc) / 3c2af4b (lora), gpu_type RTX PRO 6000, not a smoke run.
  python3 -I - <registered bundle json> <gc|lora> [--write <out json>]   (stdin = this file; run in /data/daehan/Flexible_WSP)
Prints one JSON line {complete, filled, missing, failed_runs, sha256_registered, out}; exit 0 when complete, 3 otherwise.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("GSCALE_ROOT", "/data/daehan/Flexible_WSP"))   # GSCALE_ROOT: a test tree
ARM = {"gc": "v9_gate_cheap_auto", "lora": "lora_ours_ref", "gcn": "v9_gate_cn_auto",
       "gcrdz": "v9_gate_crdz_auto"}                                  # 1.1-v9gatedz stage 2 (12-05 03:2x): + gcrdz
COMMIT = {"gc": "46a94a8", "lora": "3c2af4b", "gcn": "58428de", "gcrdz": "b20846f"}
RUN_SRC = {"gc": "gc", "lora": "lora", "gcn": "gc_cn", "gcrdz": "gc_crdz"}   # 1.1_SC_<RUN_SRC>_<short>


def short(k):
    t, e, s = k.split(":")
    return f"{t.replace('counterfact_', 'cf').replace('resistance_to_false_suggestions', 'rfs')}_{e}_{s}"


def read(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                                  # noqa: BLE001
        return None


def find(src, key):
    t, e, s = key.split(":")
    run = f"1.1_SC_{RUN_SRC[src]}_{short(key)}"
    rd = ROOT / "1.0" / "runs" / run
    st, man = read(rd / "status.json") or {}, read(rd / "manifest.json") or {}
    state = st.get("state")
    if state in ("failed", "killed"):
        return None, {"run": run, "state": state}
    if state != "ok":                                                  # not finished yet (or not started)
        return None, None
    if man.get("smoke") or "RTX PRO 6000" not in str(st.get("gpu_type")) or not str(man.get("git_commit") or "").startswith(COMMIT[src]):
        return None, ({"run": run, "state": state, "gpu": st.get("gpu_type"), "commit": str(man.get("git_commit"))[:7]}
                      if state == "ok" else None)
    hits = []
    for sd in sorted((rd / "sessions").glob("*")) if (rd / "sessions").is_dir() else []:
        r = read(sd / "result.json") or {}
        if r.get("status") != "ok" or r.get("split") != "test" or r.get("arm") != ARM[src] or not (sd / "edits.npz").exists():
            continue
        if (r.get("task"), int(r.get("episode", -1)), int(r.get("seed", -1))) != (t, int(e), int(s)):
            continue
        if src == "lora":
            hp = ((r.get("detail") or {}).get("lora") or {}).get("hp") or {}
            if hp.get("lr") is None or abs(float(hp["lr"]) - 2e-4) > 1e-12 or int(hp.get("accum") or 1) != 2:
                continue
        c = r.get("cost") or {}
        hits.append({"run": run, "session": sd.name, "commit": str(man.get("git_commit"))[:7], "test_reward": r.get("test_reward"),
                     "gpu_hours_target": c.get("gpu_hours_target"), "target_flops": c.get("target_flops")})
    if len(hits) == 1:
        return hits[0], None
    return None, ({"run": run, "state": state, "sessions_matching": len(hits)} if state == "ok" else None)


def main():
    args = [a for a in sys.argv[1:] if a != "-"]
    path, src = Path(args[0]), args[1]
    out = Path(args[args.index("--write") + 1]) if "--write" in args else None
    if src not in ARM:
        sys.exit(f"source arm {src!r} ({', '.join(ARM)})")
    raw = path.read_bytes()
    d = json.loads(raw)
    filled, missing, bad = 0, [], []
    for r in d["rules"]:
        if r["sources"].get(src) != "train":
            continue
        hit, why = find(src, r["key"])
        if hit:
            r["sources"][src] = hit
            filled += 1
        else:
            missing.append(r["key"])
            if why:
                bad.append(why)
    complete = not missing
    d["resolved"] = {"from": str(path), "sha256_registered": hashlib.sha256(raw).hexdigest(), "source_arm": src,
                     "filled": filled, "by": "1.0/ops/m13/gscale_resolve.py",
                     "rule": "only this source arm's \"train\" slots are filled, each by its 1.1_SC_ session (checks in the file)"}
    text = json.dumps(d, indent=1)
    if complete and out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    print(json.dumps({"bundle": d["name"], "source": src, "complete": complete, "filled": filled, "missing": len(missing),
                      "missing_keys": missing[:10], "failed_or_odd_runs": bad[:10],
                      "sha256_registered": d["resolved"]["sha256_registered"],
                      "out": str(out) if (complete and out) else None,
                      "sha256_out": hashlib.sha256(text.encode()).hexdigest() if complete else None}))
    return 0 if complete else 3


if __name__ == "__main__":
    sys.exit(main())
