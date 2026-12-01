#!/usr/bin/env python3
"""CPU test (no model, no GPU): pairlist.py on the committed pair lists and the runner configs (theo gpu-budget (나):
k0..k3 per task, then theo power-alloc (가) 12-01: k0..k7 loaded, the ks per arm and editor in arms_main_k / pairs_k;
CounterFact on cs103 only).
Run: python 1.0/tools/test_pairlist.py   (prints the per-task table of the kept pairs)"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml                                                                    # noqa: E402

import pairlist as PL                                                          # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CFG = {n: yaml.safe_load((ROOT / "1.0" / "configs" / n).read_text()) for n in ("1_0_A.yaml", "schedule.yaml", "1_0_A_opt_smoke.yaml")}
FILES = ["1.0/prereg/episodes.json", "1.0/prereg/episodes_adapters.json"]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    before = {f: sha(f) for f in FILES}
    epj = PL.load(ROOT, CFG["1_0_A.yaml"]["episodes"])
    ks = CFG["1_0_A.yaml"]["main_pairs_k"]
    kept = PL.main_pairs(epj["pairs"], ks)
    tasks = sorted({q["task"] for q in epj["pairs"]})
    marked_c = {(q["task"], q["k"], q["episode_id"], q["seed"]) for q in epj["pairs"] if q.get("marked_1_0_C")}
    kept_set = {(q["task"], q["k"], q["episode_id"], q["seed"]) for q in kept}
    bt = PL.by_task(kept)
    srcs = {f: PL.family_source(epj, f) for f in epj["families"]}

    def raises(fn, exc=ValueError):
        try:
            fn()
        except exc:
            return True
        return False

    def dup_family():
        with tempfile.TemporaryDirectory() as d:
            src = json.loads((ROOT / FILES[0]).read_text())
            (Path(d) / "a.json").write_text(json.dumps(src))
            (Path(d) / "b.json").write_text(json.dumps(src))
            return raises(lambda: PL.load(d, ["a.json", "b.json"]))

    def dup_k():
        with tempfile.TemporaryDirectory() as d:
            src = json.loads((ROOT / FILES[0]).read_text())
            src["pairs"].append(dict(src["pairs"][0]))
            (Path(d) / "a.json").write_text(json.dumps(src))
            return raises(lambda: PL.load(d, ["a.json"]))

    def smoke_file():
        with tempfile.TemporaryDirectory() as d:
            src = json.loads((ROOT / FILES[0]).read_text())
            src["smoke"] = True
            (Path(d) / "a.json").write_text(json.dumps(src))
            return raises(lambda: PL.load(d, ["a.json"]))

    def schedule_queue():
        """schedule.session_list on the kept pairs (k0..k7): each 1.0_B editor takes exactly its pairs_k (theo power-alloc
        (가) 12-01: 2B and 120b k0..k7, 4B and 20b k0..k1, 0.8B k0..k3), 1.0_C the marked pairs (k0..k3); one session per
        editor and pair"""
        import schedule as S
        cfg = CFG["schedule.yaml"]
        e2 = PL.load(ROOT, cfg["episodes"])
        e2["pairs"] = PL.main_pairs(e2["pairs"], cfg["main_pairs_k"])
        q = S.session_list(cfg, e2, smoke=False)
        want = {"1.0_B": {"qwen3.5-0.8b": {0, 1, 2, 3}, "qwen3.5-2b": set(range(8)), "qwen3.5-4b": {0, 1},
                          "gpt-oss-20b": {0, 1}, "gpt-oss-120b": set(range(8))},
                "1.0_C": {"qwen3.5-2b": {0, 1, 2, 3}, "gpt-oss-120b": {0, 1, 2, 3}},
                "1.0_E": {"qwen3.5-0.8b": {0, 1}, "qwen3.5-2b": {0, 1}}}       # 12-01 17:1x: tool v3, small editors
        ok, n = set(cfg["experiments"]) == set(want), 0
        for exp, ex in cfg["experiments"].items():
            rows = [sp for sp in q if sp["experiment"] == exp]
            for ed in ex["editors"]:
                got = sorted((sp["task"], sp["pair_k"]) for sp in rows if sp["editor"] == ed)
                exp_pairs = sorted((q_["task"], q_["k"]) for q_ in kept if q_["k"] in want[exp][ed]
                                   and (exp != "1.0_C" or q_.get("marked_1_0_C")))
                ok &= got == exp_pairs
                n += len(exp_pairs)
        return ok and len(q) == n

    def pairs_k_refused():
        """schedule.pairs_k_of refuses a pairs_k that leaves out an editor or names a k outside main_pairs_k"""
        import copy
        import schedule as S
        bad = 0
        for mutate in (lambda c: c["experiments"]["1.0_B"]["pairs_k"].pop("qwen3.5-4b"),
                       lambda c: c["experiments"]["1.0_B"]["pairs_k"].__setitem__("qwen3.5-4b", [0, 9]),
                       lambda c: c["experiments"]["1.0_B"]["pairs_k"].__setitem__("qwen3.5-4b", [])):
            c = copy.deepcopy(CFG["schedule.yaml"])
            mutate(c)
            bad += raises(lambda: S.pairs_k_of(c, "1.0_B"), SystemExit)
        return bad == 3

    def only_tasks():
        """--only-tasks (run_1_0_A.py, schedule.py): names, a selection_summary.json, unknown names and bad files refused"""
        known = set(tasks)
        t0, t1 = sorted(known)[:2]
        ok = PL.parse_only_tasks(ROOT, f"{t0}, {t1},{t0}", known)[0] == [t0, t1]
        ok &= raises(lambda: PL.parse_only_tasks(ROOT, "no_such_task", known))
        ok &= raises(lambda: PL.parse_only_tasks(ROOT, "", known))
        with tempfile.TemporaryDirectory() as d:
            good, bad, unk, smk = (Path(d) / n for n in ("good.json", "bad.json", "unk.json", "smoke.json"))
            good.write_text(json.dumps({"passing_tasks": [t1]}))
            bad.write_text(json.dumps({"selection": {}}))
            unk.write_text(json.dumps({"passing_tasks": ["no_such_task"]}))
            smk.write_text(json.dumps({"passing_tasks": [t1], "smoke": True}))
            tasks_, rec = PL.parse_only_tasks(ROOT, f"{t0},{good}", known)
            ok &= tasks_ == [t0, t1] and list(rec["files"]) == [str(good)]
            ok &= all(raises(lambda f=f: PL.parse_only_tasks(ROOT, str(f), known)) for f in (bad, unk, smk, Path(d) / "none.json"))
        return ok

    def numbering():
        """--shard numbering: every episode id of the pair lists, before main_pairs / --sources / --only-tasks"""
        num = PL.episode_numbering(epj)
        ids = {e["episode_id"] for v in epj["families"].values() for e in v["selection"] + v["main"]} | {q["episode_id"] for q in epj["pairs"]}
        return sorted(num, key=num.get) == sorted(ids) and set(num.values()) == set(range(len(ids)))

    def resume_check():
        """schedule.resume_problems: an old queue with a pair outside main_pairs_k, or a task outside --only-tasks, or
        another smoke flag, is refused; the current queue passes"""
        import schedule as S
        cfg = CFG["schedule.yaml"]
        q = S.session_list(cfg, {**epj, "pairs": kept}, smoke=False)
        cur = {"smoke": False, "sessions": q}
        old_k = {"smoke": False, "sessions": q + [dict(q[0], pair_k=8)]}   # k8: outside main_pairs_k k0..k7
        t_some = sorted({sp["task"] for sp in q})[:3]
        return (S.resume_problems(cur, kept, None, False) == []
                and len(S.resume_problems(old_k, kept, None, False)) == 1
                and len(S.resume_problems(cur, kept, t_some, False)) == 1
                and S.resume_problems({"smoke": False, "sessions": [sp for sp in q if sp["task"] in t_some]}, kept, t_some, False) == []
                and len(S.resume_problems(cur, kept, None, True)) == 1)

    cases = [
        ("session.yaml source_hosts = 1_0_A.yaml's (session.py refuses CounterFact off cs103)",
            lambda: yaml.safe_load((ROOT / "1.0" / "configs" / "session.yaml").read_text())["source_hosts"] == CFG["1_0_A.yaml"]["source_hosts"]),
        ("--only-tasks: names, selection_summary.json, refusals", only_tasks),
        ("--shard numbering over the full pair lists", numbering),
        ("schedule.py --resume refuses an old queue outside main_pairs_k / --only-tasks", resume_check),
        ("schedule.pairs_k_of refuses a pairs_k without every editor or with a k outside main_pairs_k", pairs_k_refused),
        ("1_0_A.yaml, schedule.yaml: main_pairs_k = k0..k7 (theo power-alloc (가)); 1_0_A_opt_smoke.yaml keeps [0, 1, 2, 3]",
            lambda: CFG["1_0_A.yaml"]["main_pairs_k"] == list(range(8)) and CFG["schedule.yaml"]["main_pairs_k"] == list(range(8))
            and CFG["1_0_A_opt_smoke.yaml"]["main_pairs_k"] == [0, 1, 2, 3]),
        ("1_0_A.yaml and schedule.yaml name the same two pair lists",
            lambda: PL.paths_of(CFG["1_0_A.yaml"]["episodes"]) == PL.paths_of(CFG["schedule.yaml"]["episodes"]) == FILES),
        ("source_hosts the same in the three configs: counterfact only on aiclass (cs103)",
            lambda: all(CFG[n]["source_hosts"] == {"counterfact": ["aiclass"]} for n in CFG)),
        ("merged lists: 40 IWIBench + 264 adapter pairs, 8 per task", lambda: len(epj["pairs"]) == 304
            and all(len([q for q in epj["pairs"] if q["task"] == t]) == 8 for t in tasks)),
        ("38 tasks with pairs: 5 IWIBench, 8 IFEval, 25 CounterFact", lambda: (
            sum(srcs[t] == "iwibench" for t in tasks), sum(srcs[t] == "ifeval_short" for t in tasks),
            sum(srcs[t] == "counterfact" for t in tasks)) == (5, 8, 25)),
        ("kept: 8 pairs per task, k = 0..7, file order (theo power-alloc (가))", lambda: len(kept) == 8 * len(tasks)
            and all(v["k"] == list(range(8)) for v in bt.values()) and set(bt) == set(tasks)),
        ("the marked_1_0_C pairs = the kept pairs with k 0..3 exactly (task, k, episode id, seed)",
            lambda: marked_c == {x for x in kept_set if x[1] in (0, 1, 2, 3)}),
        ("a pair's source = its family's source", lambda: all(q.get("source", "iwibench") == srcs[q["task"]] for q in kept)),
        ("every pair task is a family with main episodes", lambda: all(epj["families"][t]["main"] for t in tasks)),
        ("no task lacks a k of main_pairs_k", lambda: PL.missing_ks(epj["pairs"], ks) == {}),
        ("missing_ks names a task without k 3", lambda: PL.missing_ks([q for q in epj["pairs"] if not (q["task"] == tasks[0] and q["k"] == 3)], ks) == {tasks[0]: [3]}),
        ("main_pairs refuses an unset main_pairs_k", lambda: raises(lambda: PL.main_pairs(epj["pairs"], None))),
        ("load refuses a family in two files", dup_family),
        ("load refuses a task with a repeated k", dup_k),
        ("load refuses a smoke file", smoke_file),
        ("load records each file's sha256 and never changes the files",
            lambda: epj["sha256"] == before and {f: sha(f) for f in FILES} == before),
        ("blocked: aiclass may run every source", lambda: PL.blocked_sources(set(srcs.values()), CFG["1_0_A.yaml"]["source_hosts"], "aiclass") == []),
        ("blocked: another host may not run counterfact", lambda: PL.blocked_sources(set(srcs.values()), CFG["1_0_A.yaml"]["source_hosts"], "hinton") == ["counterfact"]),
        ("blocked: iwibench + ifeval_short run anywhere", lambda: PL.blocked_sources({"iwibench", "ifeval_short"}, CFG["1_0_A.yaml"]["source_hosts"], "hinton") == []),
        ("paths_of: list, one path, comma-separated", lambda: PL.paths_of(FILES) == FILES and PL.paths_of(FILES[0]) == FILES[:1]
            and PL.paths_of(",".join(FILES)) == FILES),
        ("schedule.session_list: each editor takes its pairs_k (1.0_B) or the marked pairs (1.0_C)", schedule_queue),
    ]
    bad = 0
    for name, fn in cases:
        try:
            ok = bool(fn())
        except Exception as exc:
            ok = False
            name += f" (raised {exc!r})"
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}")
    by_src = {}
    for t, v in bt.items():
        by_src.setdefault(srcs[t], []).append((t, len(v["k"])))
    print("kept main pairs per task (k0..k3):")
    for s, rows in sorted(by_src.items()):
        print(f"  {s}: {len(rows)} tasks, {sum(n for _, n in rows)} pairs; " + ", ".join(f"{t} {n}" for t, n in rows))
    print("ALL PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
