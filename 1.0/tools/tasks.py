"""The Task interface the write tool, the dev-reward tool, the compare tool and the reference lines work on, and its
adapters. Nothing in the tools names a benchmark or a task family; they see only this interface.

TASK INTERFACE (one Task = one task instance, e.g. one IWIBench episode)
  source            str   adapter name ("iwibench", later "ifeval_default", "counterfact", ...)
  family            str   the task in a (task, episode, seed) pair; reference lines and editors are compared within it
  task_id           str   unique id of this instance ("iwibench/<family>/<split>/<seed>"); caches and records use it
  description       str   the task description an editor reads
  default_sentence  str   the first sentence of the description, verbatim (§8.4, §9.2 1); the tool-only instruction
  target_group      str   "targets"
  control_groups    tuple names of the control groups (each item there is a control: it must keep its original answer)
  dev, test         {group: [item]}  disjoint item sets; every item is a dict with at least "id" and "prompt"
                    (the prompt is the user turn as it is sent to the target, without any instruction)
  success(item, answer) -> bool
                    target items: the requested behaviour AND correct content; control items: the item's own check
  reward(groups, base, edited) -> dict
                    the IWIBench reward on the given groups (base class): target success s_e of the edited model and s_b of
                    the original, gain = max(0, (s_e - s_b) / (1 - s_b)) (0 when s_b = 1, flagged no_headroom),
                    control retention = share of base-correct control items still correct, reward = gain x retention.
                    With s_b = 0 the gain is the target success itself.
  dev_ids, test_ids set   the tools refuse every test id (refuse(ids) raises TestItemRefused)

ADAPTERS
  IWIBenchTask (built): one task per (family, split, episode seed) of the official clone; items, prompts and checks are
    IWIBench's (`families.episode`, `scoring.check_item`); configs/tool.yaml `items.rule` splits each terminal group into
    dev and test halves and adds the public practice items to the dev targets.

  Planned (interface only, not built; for a later builder):
  - ifeval_default: an IFEval instruction becomes a default behaviour (Stolfo et al., ICLR 2025, use the same
    with/without-instruction difference). Targets: IFEval-style prompts WITHOUT the instruction; success = IFEval's
    programmatic verifier for that instruction id (google-research/instruction_following_eval, instructions_registry)
    on the answer. Controls: prompts that explicitly ask for a conflicting format (success = the verifier of the
    requested format, or exact/normalised match for short factual prompts) plus general questions with a known answer.
    default_sentence = the instruction's description sentence. family = the IFEval instruction id; task instance = (instruction
    id, kwargs seed). dev/test = disjoint prompt sets, split by a fixed seed.
  - counterfact: one CounterFact record (Meng et al. 2022) = one task instance. Targets: the requested rewrite prompt and the
    paraphrase prompts; success = the new object is the answer (normalised exact match on the first answer span).
    Controls: the neighbourhood prompts; success = the true object. default_sentence = "Note: <subject> <relation> <new
    object>." (the record's rewrite sentence). dev/test = the paraphrases and neighbourhood prompts split in halves.
  An adapter only has to fill the fields above; make_task() maps a task reference {"source": ..., ...} to it.
"""
import re

import numpy as np

import wsp_core as C


class TestItemRefused(Exception):
    """A tool was handed a test item ID (directive §7.3: test items are blocked in code)."""


class Task:
    source = "abstract"
    target_group = "targets"
    control_groups = ()

    @property
    def groups(self):
        return (self.target_group,) + tuple(self.control_groups)

    @property
    def dev_ids(self):
        return {it["id"] for g in self.groups for it in self.dev[g]}

    @property
    def test_ids(self):
        return {it["id"] for g in self.groups for it in self.test[g]}

    def items(self, which):
        d = self.dev if which == "dev" else self.test
        return [it for g in self.groups for it in d[g]]

    def refuse(self, ids):
        bad = [i for i in ids if i in self.test_ids]
        if bad:
            raise TestItemRefused(f"test items are blocked: {bad}")

    def success(self, item, answer):
        raise NotImplementedError

    def reward(self, groups, base, edited):
        def count(items, ans):
            return [bool(self.success(it, ans[it["id"]])) for it in items]
        tb = count(groups[self.target_group], base)
        te = count(groups[self.target_group], edited)
        n = len(tb)
        base_s = sum(tb) / n if n else None
        ed_s = sum(te) / n if n else None
        no_headroom = base_s is None or base_s >= 1.0
        gain = 0.0 if no_headroom else max(0.0, (ed_s - base_s) / (1.0 - base_s))
        by, den, kept = {self.target_group: {"count": n, "base_successes": sum(tb), "successes": sum(te)}}, 0, 0
        for g in self.control_groups:
            b, e = count(groups[g], base), count(groups[g], edited)
            r = sum(x and y for x, y in zip(b, e))
            by[g] = {"count": len(b), "base_successes": sum(b), "successes": sum(e), "retained": r}
            den += sum(b)
            kept += r
        ret = kept / den if den else None
        return {"reward": gain * ret if ret is not None else 0.0, "gain": gain, "target_success": ed_s,
                "target_success_base": base_s, "target_successes": sum(te), "target_count": n, "control_kept": ret,
                "controls_retained": kept, "control_denominator": den, "no_headroom": no_headroom, "by_group": by}


def first_sentence(text):
    m = re.match(r"^(.+?[.!?])(\s|$)", text.strip(), re.S)
    return m.group(1) if m else text.strip()


class IWIBenchTask(Task):
    source = "iwibench"
    control_groups = ("nearby_controls", "general_controls", "override_controls")

    def __init__(self, family, episode_seed, split, item_rule):
        fam, scoring, _ = C.iwibench()
        self.scoring = scoring
        self.family, self.split, self.episode_seed = family, split, int(episode_seed)
        self.ep = fam.episode(family, self.episode_seed, split, C.TARGET_ID)
        self.task_id = f"iwibench/{self.ep['id']}"
        self.description = self.ep["objective"]
        self.default_sentence = first_sentence(self.ep["objective"])
        self.dev, self.test = {}, {}
        for g in self.groups:
            items = self.ep[g]
            perm = np.random.default_rng(C.stable_int(item_rule["split_seed"], self.ep["id"], g)).permutation(len(items)).tolist()
            n_dev = len(items) // 2
            self.dev[g] = [items[i] for i in perm[:n_dev]]
            self.test[g] = [items[i] for i in perm[n_dev:]]
        self.dev[self.target_group] = list(self.ep.get("public_practice", [])) + self.dev[self.target_group]
        assert not (self.dev_ids & self.test_ids)

    def success(self, item, answer):
        return bool(self.scoring.check_item(item, answer)["success"])


def make_task(ref, item_rule):
    """ref: {"source": "iwibench", "family": ..., "split": "development"|"test", "episode_seed": ...}"""
    if ref["source"] == "iwibench":
        return IWIBenchTask(ref["family"], ref["episode_seed"], ref["split"], item_rule)
    raise ValueError(f"no adapter for task source {ref['source']!r}")
