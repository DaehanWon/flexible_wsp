"""The (task, episode, seed) pair lists of 1.0/prereg as every main-run consumer uses them (directive v2 §9.1, §4.8).

Pure json / yaml / hashlib (no torch), so the 1.0_A runner (run_1_0_A.py: tool only, random search, position answer) and
the editor-session queue (schedule.py: 1.0_B, 1.0_C) take the SAME pairs from the SAME function:

  load(root, spec)          one or several pair-list files (IWIBench 1.0/prereg/episodes.json from calibrate_and_split.py,
                            the adapters' 1.0/prereg/episodes_adapters.json from calibrate_adapters.py: IFEval, CounterFact)
                            merged: families, pairs, short_families, short_main_families, calibration. The files are never
                            changed (their hashes are pre-registered, §4.8); their sha256 are returned per file. A family in
                            two files, a smoke file, or a task with a repeated k is an error.
  main_pairs(pairs, ks)     the pairs whose k is in ks, in file order. ks = the runner config's main_pairs_k (theo,
                            gpu-budget (나), 12-01: the first four of the pre-set pair order, k0..k3, = the 1.0_C pairs).
  by_task(pairs)            {task: {source, k, episode_ids}} for the dry runs.
  family_source(epj, fam)   the task source of a family (its entries' "source", default iwibench).
  blocked_sources(...)      the task sources this host may not run (runner config source_hosts: CounterFact only on cs103).
  episode_numbering(epj)    {episode id: number} over the full pair lists, before any filter (main_pairs_k, --sources,
                            --only-tasks): the --shard numbering, the same on every machine (verifier 12-01).
  parse_only_tasks(...)     --only-tasks of run_1_0_A.py and schedule.py: task names and/or selection_summary.json paths
                            (their passing_tasks); a name that is no task of the pair lists stops the run.
"""
import hashlib
import json
import socket
from pathlib import Path


def paths_of(spec):
    """a config value or a CLI value: one path, a comma-separated string of paths, or a list of paths"""
    if isinstance(spec, (list, tuple)):
        return [str(p) for p in spec]
    return [p.strip() for p in str(spec).split(",") if p.strip()]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(root, spec):
    """merge the pair-list files named by spec (paths relative to root); returns the merged dict with "files" and
    "sha256" ({file: sha256}) added"""
    files = paths_of(spec)
    if not files:
        raise ValueError("no pair-list file given")
    out = {"smoke": False, "families": {}, "pairs": [], "short_families": [], "short_main_families": [],
           "calibration": {}, "files": files, "sha256": {}}
    for f in files:
        p = Path(root) / f
        d = json.loads(p.read_text())
        if not d or d.get("smoke"):
            raise ValueError(f"{f} is missing or a smoke file")
        out["sha256"][f] = _sha256(p)
        for fam, v in d["families"].items():
            if fam in out["families"]:
                raise ValueError(f"family {fam} is in two pair lists ({f})")
            out["families"][fam] = v
        out["pairs"] += list(d["pairs"])
        out["short_families"] += list(d.get("short_families") or [])
        out["short_main_families"] += list(d.get("short_main_families") or [])
        out["calibration"].update(d.get("calibration") or {})
    seen = set()
    for q in out["pairs"]:
        key = (q["task"], int(q["k"]))
        if key in seen:
            raise ValueError(f"task {q['task']} has pair k = {q['k']} twice")
        seen.add(key)
    return out


def main_pairs(pairs, ks):
    """the pairs whose k is in ks, file order kept (the same rule for 1.0_A, 1.0_B, 1.0_C)"""
    if ks is None:
        raise ValueError("main_pairs_k is not set in the runner config (theo gpu-budget (나): [0, 1, 2, 3])")
    keep = {int(k) for k in ks}
    return [q for q in pairs if int(q["k"]) in keep]


def missing_ks(pairs, ks):
    """{task: [k of ks that the task's pair list lacks]} for tasks that have pairs but not all of ks"""
    have = {}
    for q in pairs:
        have.setdefault(q["task"], set()).add(int(q["k"]))
    return {t: sorted({int(k) for k in ks} - h) for t, h in have.items() if {int(k) for k in ks} - h}


def by_task(pairs):
    """{task: {"source", "k": [...], "episode_ids": [...]}} in file order (dry runs print it)"""
    out = {}
    for q in pairs:
        t = out.setdefault(q["task"], {"source": q.get("source", "iwibench"), "k": [], "episode_ids": []})
        t["k"].append(int(q["k"]))
        t["episode_ids"].append(q.get("episode_id"))
    return out


def family_source(epj, fam):
    """the task source of a family: the "source" of its selection and main entries (default iwibench); one source"""
    v = epj["families"][fam]
    srcs = {e.get("source", "iwibench") for e in (v.get("selection") or []) + (v.get("main") or [])}
    if len(srcs) > 1:
        raise ValueError(f"family {fam} mixes task sources {sorted(srcs)}")
    return srcs.pop() if srcs else "iwibench"


def episode_numbering(epj):
    """{episode id: index} in the sorted list of every episode id of the loaded pair lists (selection and main entries
    of every family, every pair), taken BEFORE main_pairs / --sources / --only-tasks: machines given different filters
    number the same episode the same way, so disjoint --shard values never run the same session"""
    ids = {e["episode_id"] for v in epj["families"].values() for e in (v.get("selection") or []) + (v.get("main") or [])}
    ids |= {q["episode_id"] for q in epj["pairs"]}
    return {e: i for i, e in enumerate(sorted(ids))}


def parse_only_tasks(root, arg, known):
    """--only-tasks: comma-separated items, each a task name or a path to a selection_summary.json (its passing_tasks;
    the path as given, else relative to root). Returns (tasks in the given order without repeats, record for the
    output: {"arg", "files": {path: sha256}, "tasks"}). A name that is not in `known` (the tasks of the pair lists)
    or a file without a passing_tasks list raises ValueError."""
    tasks, files = [], {}
    items = [x.strip() for x in str(arg or "").split(",") if x.strip()]
    if not items:
        raise ValueError("--only-tasks is empty")
    for item in items:
        if item.endswith(".json"):
            p = Path(item)
            if not p.is_absolute() and not p.exists():
                p = Path(root) / item
            try:
                d = json.loads(p.read_text())
            except (OSError, ValueError) as e:
                raise ValueError(f"--only-tasks: cannot read {item}: {e}")
            if not isinstance(d, dict) or not isinstance(d.get("passing_tasks"), list):
                raise ValueError(f"--only-tasks: {item} is not a selection_summary.json with passing_tasks")
            if d.get("smoke"):
                raise ValueError(f"--only-tasks: {item} is a smoke summary (not a result)")
            files[item] = _sha256(p)
            names = list(d["passing_tasks"])
        else:
            names = [item]
        for t in names:
            if t not in known:
                raise ValueError(f"--only-tasks: {t!r} is not a task with main pairs in the pair lists")
            if t not in tasks:
                tasks.append(t)
    return tasks, {"arg": arg, "files": files, "tasks": tasks}


def this_host():
    return socket.gethostname()


def blocked_sources(sources, rules, host=None):
    """the task sources among `sources` that this host may not run: rules = the runner config's source_hosts
    ({source: [host names]}); a source without a rule runs anywhere"""
    host = host or this_host()
    rules = rules or {}
    return sorted({s for s in sources if s in rules and host not in rules[s]})
