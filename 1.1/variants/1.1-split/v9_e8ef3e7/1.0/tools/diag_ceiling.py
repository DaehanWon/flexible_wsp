#!/usr/bin/env python3
"""Reference line "the rule in the prompt" (main 12-02 14:2x; ledger kind=check, no edit, not an arm).

What a weight edit replaces is putting the rule text into every prompt. This job measures that alternative on the SAME
test items and with the SAME grading as an edit (tasks.Task.reward: gain on the targets x retention of the controls):
  everywhere    the rule joined to every test prompt, targets and controls alike (what "always prepend the rule" does)
  targets_only  the rule joined to the target prompts only; the controls keep the original model's own answers (the best
                an in-context rule could do if it were applied only where it belongs)
The rule is the text every arm of the final check gets (--rule-source description: the task description, or its first
sentence when the description is over the instruction cap). Nothing is trained and nothing is installed; the test items
are read only for grading, as Session.grade_test reads them.

  run.py --job 1.0/tools/diag_ceiling.py --experiment 1.1_M1 --kind check -- --pairs family:episode:seed,...
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402
import run_1_1_auto as A                                                       # noqa: E402


def one(spec, models, W, tcfg, budget, log):
    task = T.make_task(spec["task_ref"], tcfg["items"])
    s = W.Session(models, tcfg, task, spec["seed"], budget, log=log)
    ntok = lambda t: len(s.m.lm.tok(t, add_special_tokens=False).input_ids)
    desc = " ".join(str(getattr(task, "description", "") or "").split())
    rule, src = (desc, "description") if desc and ntok(desc) <= tcfg["opt"]["max_instruction_tokens"] else (task.default_sentence, "sentence")
    items = task.items("test")
    base = s._original_answers("test", items, None)
    inst = s._original_answers("test", items, rule)
    tids = {it["id"] for it in task.test[task.target_group]}
    mixed = {i: (inst[i] if i in tids else base[i]) for i in base}
    out = {"family": spec["task_ref"]["family"], "episode": spec["task_ref"]["episode_seed"], "seed": spec["seed"], "rule_source": src}
    for name, ans in (("everywhere", inst), ("targets_only", mixed)):
        r = task.reward(task.test, base, ans)
        out[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("reward", "gain", "target_success", "target_success_base", "control_kept")}
        log(f"{name}: {out[name]}")
    out["target_answers_head"] = [{"q": it["prompt"][:160], "plain": base[it["id"]][:120], "with_rule": inst[it["id"]][:120]} for it in task.test[task.target_group][:3]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--split", default="test", choices=["test", "development"])   # 1.1-split (12-03): episodes of that benchmark split; session names <split[:3]><ep> (tes / dev)
    args, _ = ap.parse_known_args([a for a in sys.argv[1:] if a != "--"])
    import write_tool as W
    run_dir = Path(args.run_dir)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget = dict(tcfg["budget"])
    specs = []
    for p in args.pairs.split(","):
        fam, ep, sd = p.split(":")
        specs.append({"seed": int(sd), "task_ref": {"source": A.source_of(fam), "family": fam, "split": args.split, "episode_seed": int(ep)}})
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"])) if os.environ.get("RUN_PROGRESS") else None
    C.apply_gpu_cap()
    if prog:
        prog.update(stage="load", n=len(specs), k=0)
    models = W.Models(progress=prog)
    results = []
    for i, spec in enumerate(specs):
        tag = f"{spec['task_ref']['family']}:{spec['task_ref']['episode_seed']}"
        if prog:
            prog.update(stage=f"ceiling {tag}", k=i, last_progress_at=C.now_kst())
        log = lambda m, tag=tag: print(f"[{tag}] {m}", flush=True)
        try:
            results.append(one(spec, models, W, tcfg, budget, log))
        except Exception as e:
            import traceback
            log(f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}")
            results.append({"family": spec["task_ref"]["family"], "episode": spec["task_ref"]["episode_seed"], "error": f"{type(e).__name__}: {e}"})
        models.cache.clear()
        C.write_json(run_dir / "diag_ceiling.json", {"pairs": results})
        if prog:
            prog.update(k=i + 1, last_progress_at=C.now_kst())
    if prog:
        prog.update(stage="done", k=len(specs), last_progress_at=C.now_kst())


if __name__ == "__main__":
    main()
