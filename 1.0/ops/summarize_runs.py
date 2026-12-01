#!/usr/bin/env python3
"""Run on cs103 by `scripts/cs103.sh pull10` (before the mirror rsync): small summaries of large run outputs, so the
dashboard can show them without copying the raw files (which also hold private test items).

For every 1.0/runs/<run>/calibration/ it writes 1.0/runs/<run>/calibration_summary.json: per family and split the
distinct episodes seen, the eligible ones, the original model's target success and headroom, and one row per episode
(seed, eligible, base success). Counts only: no prompt, item or generation text leaves the server.
Two kinds of calibration records:
  - IWIBench scripts/calibrate.py (<family>.json): episodes [{"episode": {...}, "eligible_for_edit_attempt", ...}].
  - the adapter tool 1.0/tools/calibrate_adapters.py (IFEval, CounterFact: <family>.<split>.json and its counts-only
    twin <family>.<split>.counts.json, one record): {"family", "split", "source", "eligible_seeds",
    "episodes": [{"seed", "episode_id", "eligible", "target_success_base", ...}]}. Read with these keys (reading the
    IWIBench key showed every adapter episode as not eligible, and file stems as family names).
    calibrate_adapters.py writes its own calibration_summary.json at the end of a calibrate run ("families" keyed by
    name, with the usable verdict and the instructed bar); that file is the run's own record and is never overwritten
    here. Only a run without it (still running, or overwritten by this script before 12-01 09:4x) gets one from here.
A summary is rewritten only when its content changes, so its mtime stays the time of its last real change.
Lives in 1.0/ops (not in the hashed code folders), so updating it never changes a run's code hash.
"""
import json
import os
import sys
from pathlib import Path

RUNS = Path(sys.argv[1] if len(sys.argv) > 1 else "1.0/runs")
ADAPTER_KEEP = ("source", "variant", "records_in_split", "excluded_test_half_base_success",
                "excluded_subject_is_target_true", "excluded_nearby_half_empty", "scoring_id", "test_filter_id")


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return round(sum(xs) / len(xs), 4) if xs else None


def is_adapter_record(d):
    return isinstance(d, dict) and isinstance(d.get("eligible_seeds"), list) and "family" in d and "split" in d


def family_summary(p, d=None):
    d = json.loads(p.read_text()) if d is None else d
    eps = []
    for r in d.get("episodes") or []:
        ep = r.get("episode") if isinstance(r.get("episode"), dict) else {}
        cnt = r.get("target_count") or 0
        eps.append({"seed": ep.get("seed", r.get("seed")), "id": ep.get("id"),
                    "eligible": bool(r.get("eligible_for_edit_attempt")),
                    "base_success": (r.get("target_successes") or 0) / cnt if cnt else None,
                    "headroom": r.get("baseline_headroom"),
                    "target_count": cnt, "forward_tokens": r.get("forward_tokens"),
                    "seconds": r.get("elapsed_seconds")})
    sel = d.get("selection") or {}
    # calibrate.py always writes "split": "development" in its header; the real split is in the episode ids
    # (<family>/<version>/<model>/<split>/<seed>) and in the <family>.split.json sidecar of calibrate_and_split.py
    split = None
    side = p.with_name(p.stem + ".split.json")
    if side.exists():
        try:
            split = json.loads(side.read_text()).get("split")
        except ValueError:
            pass
    if not split and eps and eps[0].get("id"):
        parts = str(eps[0]["id"]).split("/")
        split = parts[3] if len(parts) > 4 else None
    return {"family": p.stem, "split": split or d.get("split"),
            "n_distinct": len(eps), "n_eligible": sum(e["eligible"] for e in eps),
            "required": sel.get("eligible_per_family"), "complete": sel.get("complete"),
            "base_success_mean": mean([e["base_success"] for e in eps]),
            "base_success_eligible_mean": mean([e["base_success"] for e in eps if e["eligible"]]),
            "headroom_mean": mean([e["headroom"] for e in eps if not isinstance(e["headroom"], bool)]),
            "episodes": eps}


def adapter_family_summary(d):
    """one calibrate_adapters.py record (family, split) in the same row shape as family_summary. A CounterFact record
    left out by subject_rule holds None in its counts (never checked): it is measured, not eligible, base None."""
    eps = []
    for r in d.get("episodes") or []:
        cnt = r.get("target_count") or 0
        base = r.get("target_success_base")
        if base is None and cnt:
            base = (r.get("target_successes") or 0) / cnt
        eps.append({"seed": r.get("seed"), "id": r.get("episode_id"), "eligible": bool(r.get("eligible")),
                    "base_success": base, "headroom": None, "target_count": cnt or None})
    out = {"family": d["family"], "split": d["split"], "n_distinct": len(eps),
           "n_eligible": sum(e["eligible"] for e in eps), "eligible_seeds": d.get("eligible_seeds"),
           "required": None, "complete": None,
           "base_success_mean": mean([e["base_success"] for e in eps]),
           "base_success_eligible_mean": mean([e["base_success"] for e in eps if e["eligible"]]),
           "headroom_mean": None, "episodes": eps}
    out.update({k: d[k] for k in ADAPTER_KEEP if k in d})
    return out


def own_adapter_summary(out):
    """the summary calibrate_adapters.py wrote itself ("families" keyed by family name)"""
    try:
        return isinstance(json.loads(out.read_text()).get("families"), dict)
    except (ValueError, OSError, AttributeError):
        return False


def main():
    for cal in sorted(RUNS.glob("*/calibration")):
        out = cal.parent / "calibration_summary.json"
        fams, seen, adapter = [], set(), False
        for p in sorted(cal.glob("*.json")):
            if p.name.endswith(".split.json"):
                continue
            try:
                d = json.loads(p.read_text())
                if is_adapter_record(d):
                    adapter = True
                    if (d["family"], d["split"]) in seen:      # <family>.<split>.json and its .counts.json twin
                        continue
                    seen.add((d["family"], d["split"]))
                    fams.append(adapter_family_summary(d))
                else:
                    fams.append(family_summary(p, d))
            except (ValueError, OSError, KeyError, TypeError) as e:
                fams.append({"family": p.stem, "error": repr(e)[:200]})
        if adapter and out.exists() and own_adapter_summary(out):
            continue                                            # the run's own record: never overwritten
        text = json.dumps({"run_id": cal.parent.name, "families": fams}, ensure_ascii=False, indent=1)
        try:
            if out.read_text() == text:
                continue                                        # unchanged: keep the file and its mtime
        except OSError:
            pass
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, out)


if __name__ == "__main__":
    main()
