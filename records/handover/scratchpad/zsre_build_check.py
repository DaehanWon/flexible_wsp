# Server-side, no model: draw the 48 zsRE pairs (tasks.zsre_pair_list) and build every episode the runs will build
# (make_task as run_1_1_auto does, baseline_memit.requested_rewrite as alphaedit_plain05_ref does), and record v9's
# subject reading (run_1_1_auto.rule_subject with the description, the dev targets and every dev control) for review.
# Run from inside code/zsre_<sha7>; prints one JSON object.
import json
import sys

sys.path.insert(0, "1.0/tools")
import wsp_core as C                     # noqa: E402
import tasks as T                        # noqa: E402
import run_1_1_auto as A                 # noqa: E402
import baseline_memit as BM              # noqa: E402

pl = T.zsre_pair_list()
tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
diag = []
for rec in pl["records"]:
    fam, ep, sd = rec["pair"].split(":")
    task = T.make_task({"source": A.source_of(fam), "family": fam, "split": "test", "episode_seed": int(ep)}, tcfg["items"])
    rr = BM.requested_rewrite(task)
    desc = " ".join(str(task.description).split())
    n_desc = len(desc)
    tg = [it["prompt"] for it in task.dev[task.target_group]]
    ctl = [it["prompt"] for g in task.control_groups for it in task.dev.get(g, [])]
    subj = A.rule_subject(desc, tg, ctl)
    diag.append({"pair": rec["pair"], "task_id": task.task_id, "source": task.source, "max_new_tokens": task.max_new_tokens,
                 "dev": {g: len(v) for g, v in task.dev.items()}, "test": {g: len(v) for g, v in task.test.items()},
                 "test_items": [it["id"] for it in task.items("test") if not it["id"].startswith(("arith", "fact", "copy"))][:4],
                 "default_sentence": task.default_sentence, "description_chars": n_desc,
                 "memit_prompt": rr["prompt"], "memit_subject": rr["subject"], "memit_target_new": rr["target_new"],
                 "dataset_subject": task.ep["subject"], "v9_rule_subject": subj,
                 "v9_subject_is_dataset_subject": subj == task.ep["subject"]})
print(json.dumps({"pairs": pl, "diag": diag,
                  "summary": {"n": len(diag), "v9_subject_equal": sum(d["v9_subject_is_dataset_subject"] for d in diag),
                              "v9_subject_none": sum(d["v9_rule_subject"] is None for d in diag)}}, ensure_ascii=False))
