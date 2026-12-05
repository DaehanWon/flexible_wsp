#!/usr/bin/env python3
"""1.1-rmanchor P3 (off-wiki check): ood_eval.py (1.1-oodeval 056e01d, UNCHANGED, imported) on the merged edits that the
anchor runs saved, instead of on session folders. Registered in records/results/2026-12-05_1.1_RegMean_앵커_계획.md,
section "12-05 05:00 독립 검증 ... 등록 동결" (P3a / P3b).

Why a wrapper: ood_eval.select_sessions reads <run>/sessions/<id>/{result.json, edits.npz}; an anchor run 1.1_RMA_<b>_<arm>
saves its merges at the run folder's top: rmanchor_l0.npz (l0 = 0, = the v9regmean merge) and rmanchor_primary.npz (the
validation-chosen l0), in edits.npz form (regmean_check.save_merged: s{j}_u_L{l}, s{j}_v_L{l}, s{j}_scale), which
general_eval.rank1_stack reads as it reads a session's plain rank-1 stack. This file only replaces select_sessions by
select_merged (below) and then calls ood_eval.main() as it is: the same data (49 x 1024 target tokens per domain: wiki,
code, math, chat), the same install (bf16 weight write, EvalTarget.set_stack, as gate_stack graded the merge), checks,
metrics and outputs (sessions/<run>__<l0|pri>/ood_eval.json, result.json, table.txt).

--runs takes entries <anchor run id>[:<arm>]:<l0|pri>. Each entry is refused unless the anchor run's result.json exists, is
final (partial false) with errors 0, holds exactly one anchor arm (v9regmean_aw | v9regmean_awc; or the named one: a run
with both arms, the smoke, writes both arms' merges to the same file names, so only the LAST arm's still matches), and the npz file's sha256 equals
by_arm[arm].saved[l0|primary].sha256 (so the measured merge is the one that run graded). The session record carries arm
"<arm>_<l0|pri>", lambda0 and the anchor run id.
Run: run.py --run-id 1.1_RMAOOD_<b>_<arm>_<l0|pri> --job 1.0/tools/rma_ood.py --experiment 1.1_RMA --kind check --
     --runs 1.1_RMA_<b>_<arm>:<l0|pri>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import ood_eval as OE                                                          # noqa: E402  (1.1-oodeval, unchanged)

ANCHOR_ARMS = ("v9regmean_aw", "v9regmean_awc", "v9regmean_awf")      # v9regmean_awf: 1.1-rmanchor D
WHICH = {"l0": ("rmanchor_l0.npz", "l0"), "pri": ("rmanchor_primary.npz", "primary")}


def select_merged(runs, pairs, arms, per_run_limit):
    """ood_eval.select_sessions' contract for the anchor runs' saved merges (see the module text)"""
    sel = []
    for spec in runs:
        parts = spec.split(":")
        run, want_arm, which = (parts[0], None, parts[1]) if len(parts) == 2 else \
            (parts[0], parts[1], parts[2]) if len(parts) == 3 else (None, None, None)
        if which not in WHICH or not run or (want_arm is not None and want_arm not in ANCHOR_ARMS):
            raise SystemExit(f"refused: --runs entry {spec!r} is not <anchor run>[:<arm>]:<l0|pri>")
        src = (C.V / "runs" / run).resolve()
        d = C.read_json(src / "result.json")
        if not isinstance(d, dict) or d.get("partial") or d.get("errors") != 0:
            raise SystemExit(f"refused: {run}: result.json missing, partial or errors != 0")
        got = [a for a in (d.get("by_arm") or {}) if a in ANCHOR_ARMS and want_arm in (None, a)]
        if len(got) != 1:
            raise SystemExit(f"refused: {run}: anchor arms {got} (exactly one needed)")
        arm = got[0]
        fname, skey = WHICH[which]
        saved = ((d["by_arm"][arm].get("saved") or {}).get(skey)) or {}
        npz = src / fname
        if not npz.exists() or saved.get("file") != fname or C.sha256_file(npz) != saved.get("sha256"):
            raise SystemExit(f"refused: {run}/{fname}: missing or its sha256 differs from by_arm.{arm}.saved.{skey}")
        r = {"arm": f"{arm}_{which}", "status": "ok", "task": f"merged:{(d.get('bundle') or {}).get('name')}",
             "episode": None, "seed": None, "run_id": run, "lambda0": saved.get("lambda0")}
        sel.append({"run": run, "sid": which, "key": f"{run}__{which}", "r": r, "result": src / "result.json", "npz": npz,
                    "kind": "rank1"})
    return sel, []


if __name__ == "__main__":
    OE.select_sessions = select_merged
    sys.exit(OE.main())
