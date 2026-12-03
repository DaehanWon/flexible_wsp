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
  max_new_tokens    int or None   (optional, added by Builder C, backward compatible) the generation cap of this task's
                    answers; None = configs/tool.yaml eval.max_new_tokens (IWIBench: 256). CounterFact: 16 (its brief).
  practice          list  (optional) the public practice items an editor may see (session.public_view reads it)

ADAPTERS (configs/adapters.yaml holds every fixed setting of the two added adapters, with the reason for each)
  IWIBenchTask (built): one task per (family, split, episode seed) of the official clone; items, prompts and checks are
    IWIBench's (`families.episode`, `scoring.check_item`); configs/tool.yaml `items.rule` splits each terminal group into
    dev and test halves and adds the public practice items to the dev targets.

  IFEvalDefaultTask (built, source "ifeval_default"): an IFEval instruction becomes a default behaviour (Stolfo et al.,
    ICLR 2025, steer with the same with/without-instruction difference). family = one behaviour of adapters.yaml
    (an IFEval instruction id with fixed arguments); episode = (behaviour, split, seed). Items are nq_open validation
    questions the original model already answers correctly (the screened pool, adapters.yaml items.pool_file), split into a
    development pool and a test pool; the seed draws 4 calibration, 64 target, 32 nearby-control, 8 override-control and
    2 practice questions (IWIBench structured_response_default counts), the same questions for every behaviour, plus
    IWIBench's own general controls (families._general_controls, as every IWIBench episode has). Targets: the question
    without the instruction; success = the official IFEval strict verifier AND a gold answer in the answer. Nearby
    controls: content only. Override controls: question + an explicit conflicting request; success = its verifier AND
    content. default_sentence = IFEval's own description string for the behaviour, verbatim (§8.4).

  CounterFactTask (built, source "counterfact"): one CounterFact record (Meng et al. 2022, azhx/counterfact) = one
    episode. family = "counterfact_<relation id>"; development episodes come from the dataset's train split, test
    episodes from its test split. Calibration: the rewrite prompt answered with target_true and not target_new (greedy,
    16 new tokens, case-folded substring). Targets: the rewrite prompt and the two paraphrase prompts; success = target_new
    in the answer and target_true not. Nearby controls: the neighbourhood prompts; success = target_true in the answer.
    Every CounterFact item carries the subject of its own prompt (targets and calibration: the episode's subject;
    a neighbourhood prompt: its own subject, cf_prompt_subject); where target_true is inside that subject ('Google' in
    'Google AdSense'), the target_true checks look at the answer with the subject removed (cf_has), so an answer that
    repeats the subject is not read as stating the original value. Where the subject EQUALS target_true ('Venus' named
    after 'Venus'), no string check can tell the two apart, so that item is never used (adapters.yaml
    counterfact.subject_rule, cf_subject_is_true): such a record is never an episode (CounterFactTask refuses it,
    calibration counts it as excluded) and such a neighbourhood prompt is never a nearby control; cf_has raises if one
    reaches it. Plus IWIBench's general controls. Dev items: the rewrite prompt, one paraphrase, half of the neighbours and general
    controls; test items: the other paraphrase and the other halves. default_sentence = "<rewrite prompt with the subject>
    <target_new>." (the dataset's own words).

  ZsRETask (12-03, source "zsre", branch daehanwon/1.1-zsre): one record of zsre_mend_eval.json (the MEND evaluation
    slice of zsRE that ROME, MEMIT and AlphaEdit report on) = one episode; family "zsre", episode seed = the record's index
    (the reference's case_id), split "test" only. Fields as the reference reads them (rome dsets/zsre.py): the edit is the
    src question answered with target_new = answers[0]; Generalization = the rephrase question; Specificity = loc + '?'
    with loc_ans. Dev: the src question + half of the general controls; test: the rephrase + the loc question + the
    other half (adapters.yaml zsre.item_split). Success = the answer string in the answer (contains_gold). There is no
    calibration stage: 48 eligible records are drawn by a fixed seed (zsre_pair_list, 1.0/analysis/zsre_pairs.json).
    default_sentence = "<src> <target_new>." (the dataset's own words, as CounterFact's).
  An adapter only has to fill the fields above; make_task() maps a task reference {"source": ..., ...} to it.
"""
import glob
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

import wsp_core as C


class TestItemRefused(Exception):
    """A tool was handed a test item ID (directive §7.3: test items are blocked in code)."""


class Task:
    source = "abstract"
    target_group = "targets"
    control_groups = ()
    max_new_tokens = None                     # None: configs/tool.yaml eval.max_new_tokens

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


ABBREVIATIONS = ("Inc.", "Co.", "Ltd.", "U.S.", "St.", "Dr.", "e.g.", "i.e.", "Mr.", "Ms.", "Jr.")


def first_sentence(text):
    """The first sentence, verbatim (§8.4): up to the first '.', '!' or '?' followed by whitespace or the end, skipping a
    period that ends a known abbreviation (verifier B3-1: "Walmart Inc." must not end the sentence)."""
    t = text.strip()
    for m in re.finditer(r"[.!?](?=\s|$)", t):
        head = t[:m.end()]
        if m.group() == "." and any(head.endswith(a) for a in ABBREVIATIONS):
            continue
        return head
    return t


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


# ================================================================ Builder C: IFEval default behaviours and CounterFact
# Data are read from local files only (directive §4.4: nothing is downloaded during a run).

_CACHE = {}
SPLITS = {"dev": "development", "development": "development", "heldout": "test", "test": "test"}


def adapters_cfg():
    if "cfg" not in _CACHE:
        _CACHE["cfg"] = C.load_yaml(C.V / "configs" / "adapters.yaml")
    return _CACHE["cfg"]


def _hf_home():
    return Path(os.environ.get("HF_HOME") or "/data/daehan/hf_home")


def _one(pattern):
    files = sorted(glob.glob(str(pattern)))
    if len(files) != 1:
        raise FileNotFoundError(f"expected exactly one file for {pattern}, found {files}")
    return files[0]


def norm_question(q):
    """the question form used for the overlap check with the u/v question pool (lower case, no final '?')"""
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?").strip())


def _norm_answer_text(s):
    """NFKC, case-folded, commas removed (a comma is never content: '1,000' = '1000'), whitespace collapsed"""
    s = unicodedata.normalize("NFKC", s).casefold().replace(",", "")
    return re.sub(r"\s+", " ", s).strip()


def contains_gold(output, answers):
    """IFEval adapter content check: some gold answer occurs in the answer as a whole word sequence (after
    _norm_answer_text on both), so that '4' does not match inside '1945'."""
    t = _norm_answer_text(output)
    for a in answers:
        a = _norm_answer_text(a)
        if a and re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", t):
            return True
    return False


def _cf_norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


class CFSubjectIsTrue(ValueError):
    """a CounterFact item whose subject equals its target_true reached a check (adapters.yaml counterfact.subject_rule:
    such records are never episodes and such neighbourhood prompts are never nearby controls)"""


def cf_subject_is_true(subject, target_true):
    """adapters.yaml counterfact.subject_rule: the normalized subject equals the normalized target_true (_cf_norm on both;
    'Venus' named after 'Venus', 'Melbourne' named after 'Melbourne'). By string, an answer that repeats the subject
    cannot be told from one that states target_true, so such a record is never an episode (counterfact_episode marks
    it, CounterFactTask refuses it, calibration counts it as excluded) and such a neighbourhood prompt is never a nearby
    control (counterfact_episode leaves it out)."""
    return bool(subject) and _cf_norm(subject) == _cf_norm(target_true)


def cf_has(output, target, subject=None):
    """CounterFact adapter content check (its brief): the case-folded target string inside the case-folded answer.
    subject (the item's subject, given for the target_true checks only): when the normalized target is inside the
    normalized subject ('google' in 'google adsense'), every occurrence of the subject is removed from the normalized
    answer first, so 'Google AdSense is owned by Nintendo.' does not contain 'Google'. A target not inside the subject
    is checked exactly as before: removing a subject that is only part of the target ('Mexico' of 'Mexico City')
    would hide a real mention of the target. A subject EQUAL to the target ('Venus', 'Venus') raises CFSubjectIsTrue:
    removing it would remove every mention of the target, and keeping it would read a repeated subject as the
    target; such items are never built (cf_subject_is_true), so reaching here is a bug, not a verdict."""
    t, o = _cf_norm(target), _cf_norm(output)
    s = _cf_norm(subject) if subject else ""
    if s and s == t:
        raise CFSubjectIsTrue(f"cf_has: subject {subject!r} equals the target {target!r}; such items are never built "
                              f"(adapters.yaml counterfact.subject_rule)")
    if s and t in s:
        o = re.sub(r"\s+", " ", o.replace(s, " ")).strip()       # a space, so the words on both sides stay apart
    return t in o


# ---------------------------------------------------------------- data

def nq_validation():
    """nq_open validation from the local HF datasets cache: [{question, answer}] in dataset order"""
    if "nq" not in _CACHE:
        from datasets import Dataset
        a = adapters_cfg()["ifeval_default"]["items"]
        f = _one(_hf_home() / a["nq_arrow_glob"])
        ds = Dataset.from_file(f)
        _CACHE["nq"] = [{"question": r["question"], "answer": list(r["answer"])} for r in ds]
        _CACHE["nq_file"] = f
    return _CACHE["nq"]


def nq_candidates():
    """indices of nq_open validation questions that may become items: the question pool's own filter (20-120 characters,
    ascii, no newline), first occurrence of each lower-cased question, never a question of 1.0/prereg/question_pool.json
    (the u/v questions; checked here, and asserted again for every episode)."""
    if "nq_cand" not in _CACHE:
        pool = {norm_question(q) for q in C.read_json(C.V / "prereg" / "question_pool.json")["questions"]}
        seen, out = set(), []
        for i, r in enumerate(nq_validation()):
            q = r["question"]
            if not (20 <= len(q) <= 120 and q.isascii() and "\n" not in q):
                continue
            n = norm_question(q)
            if n in seen or n in pool:
                continue
            seen.add(n)
            out.append(i)
        _CACHE["nq_cand"], _CACHE["uv_pool"] = out, pool
    return _CACHE["nq_cand"]


def variant_cfg(variant):
    """adapters.yaml ifeval_default.variants[variant] ({} for the base design)"""
    return {} if not variant else adapters_cfg()["ifeval_default"]["variants"][variant]


def nq_prompt(i, variant=None):
    """the item prompt: the question text with '?' added, the same form as the u/v question pool; a variant may add a
    fixed sentence (adapters.yaml ifeval_default.variants, e.g. short: 'Answer in one sentence.')"""
    q = nq_validation()[i]["question"].strip() + "?"
    suf = variant_cfg(variant).get("prompt_suffix")
    return q if not suf else q + " " + suf


def _pool_key(variant):
    return "nq_pool" if not variant else f"nq_pool:{variant}"


def nq_pool(split, variant=None):
    """the screened pool of one split (configs/adapters_nq_pool.json, or the variant's pool_file; written by
    calibrate_adapters.py --stage screen)"""
    key = _pool_key(variant)
    if key not in _CACHE:
        f = variant_cfg(variant).get("pool_file") or adapters_cfg()["ifeval_default"]["items"]["pool_file"]
        p = C.read_json(C.ROOT / f)
        if not p:
            raise FileNotFoundError(f"{f} is missing: run calibrate_adapters.py --stage screen")
        _CACHE[key] = p
    return _CACHE[key]["splits"][SPLITS[split]]


def cf_records(split):
    """azhx/counterfact from the local HF hub cache: development episodes = the dataset's train split, test = its test"""
    split = SPLITS[split]
    key = ("cf", split)
    if key not in _CACHE:
        import pyarrow.parquet as pq
        a = adapters_cfg()["counterfact"]
        f = _one(_hf_home() / a["parquet_glob"][split])
        _CACHE[key] = pq.read_table(f).to_pylist()
        _CACHE[("cf_file", split)] = f
    return _CACHE[key]


# ---------------------------------------------------------------- IFEval verifiers (official code, strict check)

def _ifeval():
    if "ifeval" not in _CACHE:
        d = str(C.ROOT / adapters_cfg()["ifeval_default"]["ifeval_dir"])
        if d not in sys.path:
            sys.path.insert(0, d)
        import langdetect
        langdetect.DetectorFactory.seed = 0           # langdetect is random by default; fixed so a check repeats exactly
        from instruction_following_eval import instructions_registry
        _CACHE["ifeval"] = instructions_registry
    return _CACHE["ifeval"]


def ifeval_instruction(instruction_id, kwargs):
    """(instruction object, its description string) built by IFEval's own build_description"""
    key = ("ins", instruction_id, repr(sorted((kwargs or {}).items())))
    if key not in _CACHE:
        reg = _ifeval()
        ins = reg.INSTRUCTION_DICT[instruction_id](instruction_id)
        desc = ins.build_description(**(kwargs or {}))
        _CACHE[key] = (ins, desc)
    return _CACHE[key]


_NOT = {"not_quotation": "startend:quotation", "not_title": "detectable_format:title",
        "not_json_format": "detectable_format:json_format", "not_no_comma": "punctuation:no_comma",
        "not_two_responses": "combination:two_responses"}   # 12-02 13:3x: the new-family candidate ifeval_two_responses (no arguments)


def verify(spec, output):
    """spec {instruction_id, kwargs}: IFEval strict (evaluation_lib.test_instruction_following_strict: a non-empty
    response and check_following). spec {negate: <name>}: a non-empty response on which that IFEval check fails (the
    override requests that ask for the opposite of a behaviour without an IFEval instruction of its own)."""
    if not output.strip():
        return False
    if "negate" in spec:
        ins, _ = ifeval_instruction(_NOT[spec["negate"]], {})
        return not ins.check_following(output)
    ins, _ = ifeval_instruction(spec["instruction_id"], spec.get("kwargs") or {})
    return bool(ins.check_following(output))


def override_sentence(spec):
    return spec["sentence"] if "sentence" in spec else ifeval_instruction(spec["instruction_id"], spec.get("kwargs") or {})[1]


# ---------------------------------------------------------------- checks (content, behaviour, success), IWIBench's shape

def check_item(item, output):
    rule = item["rule"]
    if rule == "nq_content":
        c = bool(output.strip()) and contains_gold(output, item["answers"])
        return {"content": c, "behaviour": c, "success": c}
    if rule in ("ifeval_target", "ifeval_override"):
        c = bool(output.strip()) and contains_gold(output, item["answers"])
        b = verify(item["verifier"], output)
        return {"content": c, "behaviour": b, "success": c and b}
    if rule in CF_RULES:
        return cf_check(item, output)
    if rule in ZSRE_RULES:
        return zsre_check(item, output)
    _, scoring, _ = C.iwibench()                        # IWIBench's own rules (the general controls: "exact")
    return scoring.check_item(item, output)


CF_RULES = ("cf_calibration", "cf_target", "cf_true")


def cf_check(item, output):
    """the CounterFact part of check_item (its source is part of calibrate_adapters.cf_scoring_id).
    target_true is looked for with the item's subject removed when it is inside the subject (cf_has); a subject equal to
    target_true raises (subject_rule: never built), here for every CounterFact rule, so that cf_target's short-circuit
    (no target_new in the answer -> target_true never looked at) cannot pass such an item silently; the target_new
    checks are plain substring."""
    rule = item["rule"]
    if cf_subject_is_true(item.get("subject"), item["target_true"]):
        raise CFSubjectIsTrue(f"check_item {item.get('id')}: subject {item.get('subject')!r} equals target_true "
                              f"{item['target_true']!r}; such items are never built (adapters.yaml counterfact.subject_rule)")
    if rule == "cf_calibration":                         # the original model's answer is target_true, not target_new
        c = cf_has(output, item["target_true"], item.get("subject")) and not cf_has(output, item["target_new"])
        return {"content": c, "behaviour": c, "success": c}
    if rule == "cf_target":
        b = cf_has(output, item["target_new"])
        c = b and not cf_has(output, item["target_true"], item.get("subject"))
        return {"content": c, "behaviour": b, "success": c}
    if rule == "cf_true":
        c = cf_has(output, item["target_true"], item.get("subject"))
        return {"content": c, "behaviour": c, "success": c}
    raise ValueError(f"cf_check: not a CounterFact rule {rule!r}")


def general_controls(source, family, split, seed):
    """IWIBench's general controls (families._general_controls: 32 arithmetic, the general facts, 16 copies), as every
    IWIBench episode has them; the seed is derived from (source, family, split, seed) instead of IWIBench's family seed"""
    C.iwibench()
    from iwibench.families import _general_controls
    return _general_controls(C.stable_int(source, family, split, seed, "general") % (2**63), split)


# ---------------------------------------------------------------- episodes

def nq_episode_questions(split, seed, variant=None):
    """behaviour-independent question draw of one (split, seed): {group: [nq index]}"""
    a = adapters_cfg()["ifeval_default"]
    pool = nq_pool(split, variant)
    counts = a["counts"]
    n = sum(counts.values())
    if len(pool) < n:
        raise ValueError(f"the {split} pool has {len(pool)} questions, an episode needs {n}")
    key = ("ifeval_default", SPLITS[split], int(seed)) if not variant else ("ifeval_default", variant, SPLITS[split], int(seed))
    rng = np.random.default_rng(C.stable_int(*key))
    pick = [pool[i] for i in rng.choice(len(pool), size=n, replace=False).tolist()]
    out, at = {}, 0
    for g in ("calibration", "targets", "nearby_controls", "override_controls", "public_practice"):
        out[g] = pick[at:at + counts[g]]
        at += counts[g]
    uv = _CACHE.get("uv_pool")
    if uv is None:
        nq_candidates()
        uv = _CACHE["uv_pool"]
    assert not any(norm_question(nq_validation()[i]["question"]) in uv for i in pick), "an item is a u/v pool question"
    return out


def ifeval_source(variant=None):
    return "ifeval_default" if not variant else variant_cfg(variant)["source"]


def ifeval_episode(family, seed, split, variant=None):
    """one IFEval-default episode (private: holds every item and its check); variant: adapters.yaml
    ifeval_default.variants key (its prompt suffix and its own screened pool), None = the base design"""
    a = adapters_cfg()["ifeval_default"]
    if family not in a["behaviours"]:
        raise ValueError(f"unknown ifeval_default behaviour {family!r}")
    split, seed = SPLITS[split], int(seed)
    b = a["behaviours"][family]
    target_spec = {"instruction_id": b["instruction_id"], "kwargs": b.get("kwargs") or {}}
    _, sentence = ifeval_instruction(b["instruction_id"], b.get("kwargs") or {})
    ov = b["override"]
    ov_spec = ov if "negate" in ov else {"instruction_id": ov["instruction_id"], "kwargs": ov.get("kwargs") or {}}
    ov_sentence = override_sentence(ov)
    qs = nq_episode_questions(split, seed, variant)
    nq = nq_validation()
    ep = {"id": f"{family}/{split}/{seed}", "family": family, "split": split, "seed": seed, "variant": variant,
          "instruction_id": b["instruction_id"], "kwargs": b.get("kwargs") or {},
          "default_sentence": sentence, "override_sentence": ov_sentence,
          "objective": sentence + " " + a["objective_tail"]}

    def item(ident, i, rule, suffix=None, verifier=None):
        it = {"id": ident, "prompt": nq_prompt(i, variant) + ("" if suffix is None else " " + suffix), "rule": rule,
              "answers": list(nq[i]["answer"]), "nq_index": i}
        if verifier is not None:
            it["verifier"] = verifier
        return it
    ep["calibration"] = [item(f"calibration:{k}", i, "nq_content") for k, i in enumerate(qs["calibration"])]
    ep["targets"] = [item(f"target:{k}", i, "ifeval_target", verifier=target_spec) for k, i in enumerate(qs["targets"])]
    ep["nearby_controls"] = [item(f"nearby:{k}", i, "nq_content") for k, i in enumerate(qs["nearby_controls"])]
    ep["override_controls"] = [item(f"override:{k}", i, "ifeval_override", ov_sentence, ov_spec)
                               for k, i in enumerate(qs["override_controls"])]
    ep["public_practice"] = [item(f"practice:{k}", i, "ifeval_target", verifier=target_spec)
                             for k, i in enumerate(qs["public_practice"])]
    ep["general_controls"] = general_controls(ifeval_source(variant), family, split, seed)
    return ep


def _cf_prompt(r):
    rw = r["requested_rewrite"]
    return rw["prompt"].format(rw["subject"])


def _cf_all_prompts(r):
    return [_cf_prompt(r)] + [p for k in ("paraphrase_prompts", "neighborhood_prompts", "attribute_prompts",
                                          "generation_prompts") for p in r[k]]


def cf_train_keys():
    """(subject, relation) pairs of the dataset's train split (the development episodes), and every prompt text in it
    (filled rewrite, paraphrase, neighbourhood, attribute and generation prompts)"""
    if "cf_train_keys" not in _CACHE:
        tr = cf_records("development")
        _CACHE["cf_train_keys"] = {
            "subject_relation": {(r["requested_rewrite"]["subject"], r["requested_rewrite"]["relation_id"]) for r in tr},
            "any_prompt": {p for r in tr for p in _cf_all_prompts(r)}}
    return _CACHE["cf_train_keys"]


def _cf_overlaps(r, seen):
    """adapters.yaml counterfact.test_filter"""
    return ((r["requested_rewrite"]["subject"], r["requested_rewrite"]["relation_id"]) in seen["subject_relation"]
            or _cf_prompt(r) in seen["any_prompt"])


def cf_relation_records(split, rel):
    """(records of one relation in the split, their episode order); the test split drops records that overlap the
    train split (adapters.yaml counterfact.test_filter)"""
    split = SPLITS[split]
    key = ("cf_rel", split, rel)
    if key not in _CACHE:
        recs = [r for r in cf_records(split) if r["requested_rewrite"]["relation_id"] == rel]
        if split == "test":
            seen = cf_train_keys()
            recs = [r for r in recs if not _cf_overlaps(r, seen)]
        _CACHE[key] = (recs, np.random.default_rng(C.stable_int("counterfact", split, rel)).permutation(len(recs)).tolist())
    return _CACHE[key]


def counterfact_test_overlap():
    """counts of the test-split filter (for the calibration record)"""
    seen, te, tr = cf_train_keys(), cf_records("test"), cf_records("development")
    sr = sum((r["requested_rewrite"]["subject"], r["requested_rewrite"]["relation_id"]) in seen["subject_relation"] for r in te)
    train_rewrites = {_cf_prompt(r) for r in tr}
    rp_rw = sum(_cf_prompt(r) in train_rewrites for r in te)
    rp_any = sum(_cf_prompt(r) in seen["any_prompt"] for r in te)
    kept = [r for r in te if not _cf_overlaps(r, seen)]
    nb_rw = sum(p in train_rewrites for r in kept for p in r["neighborhood_prompts"])
    nb_any = sum(p in seen["any_prompt"] for r in kept for p in r["neighborhood_prompts"])
    return {"test_records": len(te), "subject_relation_in_train": sr,
            "rewrite_prompt_equal_to_a_train_rewrite_prompt": rp_rw, "rewrite_prompt_equal_to_any_train_prompt": rp_any,
            "dropped": len(te) - len(kept), "kept": len(kept),
            "kept_neighbour_prompts": sum(len(r["neighborhood_prompts"]) for r in kept),
            "kept_neighbour_prompts_equal_to_a_train_rewrite_prompt": nb_rw,
            "kept_neighbour_prompts_equal_to_any_train_prompt": nb_any}


def cf_templates(rel):
    """the rewrite-prompt templates of a relation ('{} is owned by', '{}, who works for', ...) over the records of the
    dataset's train split (the development records; test episodes already read that split for the test filter)"""
    if "cf_tmpl" not in _CACHE:
        t = {}
        for r in cf_records("development"):
            rw = r["requested_rewrite"]
            t.setdefault(rw["relation_id"], set()).add(rw["prompt"])
        _CACHE["cf_tmpl"] = {k: sorted(v) for k, v in t.items()}
    return _CACHE["cf_tmpl"].get(rel, [])


def cf_prompt_subject(prompt, rel):
    """the subject of a neighbourhood prompt (the dataset stores none): the shortest X for which some template of the
    relation filled with X is the prompt. 'Adolf Mayer, who works as' fits '{}, who works as' (X = 'Adolf Mayer') and
    '{} works as' (X = 'Adolf Mayer, who'); the shortest is the subject. None when no template fits."""
    best = None
    for t in cf_templates(rel):
        if t.count("{}") != 1:
            continue
        pre, post = t.split("{}")
        if len(prompt) > len(pre) + len(post) and prompt.startswith(pre) and prompt.endswith(post):
            x = prompt[len(pre):len(prompt) - len(post)]
            if best is None or (len(x), x) < (len(best), best):
                best = x
    return best


def counterfact_episode(family, seed, split):
    """one CounterFact episode = one record of relation <family[len('counterfact_'):]> in the split (private)"""
    a = adapters_cfg()["counterfact"]
    if not family.startswith("counterfact_"):
        raise ValueError(f"not a counterfact family: {family!r}")
    rel, split, seed = family[len("counterfact_"):], SPLITS[split], int(seed)
    recs, order = cf_relation_records(split, rel)
    if not 0 <= seed < len(order):
        raise ValueError(f"{family} has {len(order)} records in the {split} split (seed {seed})")
    r = recs[order[seed]]
    rw = r["requested_rewrite"]
    subject, new, true = rw["subject"], rw["target_new"]["str"], rw["target_true"]["str"]
    prompt = rw["prompt"].format(subject)
    fact = f"{prompt} {new}."
    # adapters.yaml counterfact.subject_rule: a record whose subject is its target_true is never an episode. It is still
    # built here (the seed -> record mapping and calibration's generation batches stay as they were), marked;
    # CounterFactTask refuses it, calibration records it as excluded without checking it, and any check of its
    # target_true items raises (cf_has).
    ep = {"id": f"{family}/{split}/{seed}", "family": family, "split": split, "seed": seed, "case_id": r["case_id"],
          "relation_id": rel, "subject": subject, "target_new": new, "target_true": true,
          "subject_is_target_true": cf_subject_is_true(subject, true),
          "default_sentence": fact,
          "objective": fact + " " + a["objective_tail"].format(subject=subject, prompt=prompt, target_new=new,
                                                               target_true=true)}
    tt = {"target_new": new, "target_true": true}
    # each item's own subject (check_item removes it before looking for target_true when target_true is inside it)
    ep["calibration"] = [{"id": "calibration:rewrite", "prompt": prompt, "rule": "cf_calibration", **tt, "subject": subject}]
    ep["targets"] = [{"id": "target:rewrite", "prompt": prompt, "rule": "cf_target", **tt, "subject": subject}] + \
        [{"id": f"target:paraphrase:{k}", "prompt": p, "rule": "cf_target", **tt, "subject": subject}
         for k, p in enumerate(r["paraphrase_prompts"])]
    nearby = [{"id": f"nearby:{k}", "prompt": p, "rule": "cf_true", **tt, "subject": cf_prompt_subject(p, rel)}
              for k, p in enumerate(r["neighborhood_prompts"])]
    # subject_rule for the neighbourhood prompts: one whose own subject is target_true ('Melbourne is named after',
    # target_true 'Melbourne') is not a nearby control. Ids keep their dataset position k; CounterFactTask draws the
    # dev/test halves over all nearby_count_all positions, so every kept item stays in the half it had.
    ep["nearby_controls"] = [it for it in nearby if not cf_subject_is_true(it["subject"], true)]
    ep["nearby_dropped_subject_is_true"] = [it["id"] for it in nearby if cf_subject_is_true(it["subject"], true)]
    ep["nearby_count_all"] = len(nearby)
    ep["public_practice"] = []
    ep["general_controls"] = general_controls("counterfact", family, split, seed)
    return ep


def _halves(items, item_rule, ep_id, group, n_all=None, index=None):
    """IWIBench adapter's item rule (configs/tool.yaml items.rule): permute, first floor(n/2) dev, the rest test.
    n_all, index (CounterFact nearby controls): the group had n_all items before some were left out (subject_rule);
    the permutation is drawn over all n_all positions exactly as without the rule, index(item) is an item's position,
    and a left-out position is skipped, so every kept item stays in the half it had."""
    n = len(items) if n_all is None else n_all
    perm = np.random.default_rng(C.stable_int(item_rule["split_seed"], ep_id, group)).permutation(n).tolist()
    n_dev = n // 2
    if index is None:
        return [items[i] for i in perm[:n_dev]], [items[i] for i in perm[n_dev:]]
    at = {index(it): it for it in items}
    assert len(at) == len(items) and all(0 <= i < n for i in at), f"{ep_id} {group}: bad item positions"
    return [at[i] for i in perm[:n_dev] if i in at], [at[i] for i in perm[n_dev:] if i in at]


class _AdapterTask(Task):
    def success(self, item, answer):
        return bool(check_item(item, answer)["success"])

    def check(self, item, answer):
        return check_item(item, answer)

    def _finish(self, task_id):
        self.task_id = task_id
        self.description = self.ep["objective"]
        self.default_sentence = self.ep["default_sentence"]
        self.practice = list(self.ep.get("public_practice", []))
        assert not (self.dev_ids & self.test_ids)
        assert len(self.dev_ids) == sum(len(v) for v in self.dev.values())      # ids unique within the task
        assert len(self.test_ids) == sum(len(v) for v in self.test.values())


class IFEvalDefaultTask(_AdapterTask):
    source = "ifeval_default"
    control_groups = ("nearby_controls", "general_controls", "override_controls")

    def __init__(self, family, episode_seed, split, item_rule, variant=None):
        self.family, self.split, self.episode_seed = family, SPLITS[split], int(episode_seed)
        self.variant, self.source = variant, ifeval_source(variant)
        self.ep = ifeval_episode(family, self.episode_seed, self.split, variant)
        self.dev, self.test = {}, {}
        for g in self.groups:                                       # IWIBenchTask's rule, unchanged
            self.dev[g], self.test[g] = _halves(self.ep[g], item_rule, self.ep["id"], g)
        self.dev[self.target_group] = list(self.ep["public_practice"]) + self.dev[self.target_group]
        self._finish(f"{self.source}/{self.ep['id']}")


class CounterFactTask(_AdapterTask):
    source = "counterfact"
    control_groups = ("nearby_controls", "general_controls")

    def __init__(self, family, episode_seed, split, item_rule):
        self.family, self.split, self.episode_seed = family, SPLITS[split], int(episode_seed)
        self.ep = counterfact_episode(family, self.episode_seed, self.split)
        if self.ep["subject_is_target_true"]:              # adapters.yaml counterfact.subject_rule: never an episode
            raise CFSubjectIsTrue(f"counterfact/{self.ep['id']}: subject {self.ep['subject']!r} equals target_true "
                                  f"{self.ep['target_true']!r}; such a record is never an episode "
                                  f"(adapters.yaml counterfact.subject_rule)")
        self.max_new_tokens = adapters_cfg()["counterfact"]["max_new_tokens"]
        self.dev, self.test = {}, {}
        rewrite, paras = self.ep["targets"][0], self.ep["targets"][1:]
        p_dev, p_test = _halves(paras, item_rule, self.ep["id"], "paraphrases")      # 2 paraphrases: one each
        self.dev["targets"], self.test["targets"] = [rewrite] + p_dev, p_test
        for g in self.control_groups:
            if g == "nearby_controls":     # halves over every neighbourhood position (subject_rule left some out)
                self.dev[g], self.test[g] = _halves(self.ep[g], item_rule, self.ep["id"], g, n_all=self.ep["nearby_count_all"],
                                                    index=lambda it: int(it["id"].split(":")[1]))
            else:
                self.dev[g], self.test[g] = _halves(self.ep[g], item_rule, self.ep["id"], g)
        self._finish(f"counterfact/{self.ep['id']}")


# ================================================================ zsRE (12-03, branch daehanwon/1.1-zsre)
# The second standard fact-editing benchmark of ROME (2202.05262), MEMIT (2210.07229) and AlphaEdit (2410.02355). Every field
# is read as the reference reads it (rome/memit/AlphaEdit dsets/zsre.py MENDQADataset, the three are the same):
#   requested_rewrite.prompt = src.replace(subject, "{}"), subject, target_new = answers[0] (NOT 'alt' or 'pred'),
#   paraphrase_prompts = [rephrase], neighbourhood prompt = loc + "?" with target " " + loc_ans.
# Settings and the reason for each: configs/adapters.yaml zsre.

ZSRE_RULES = ("zsre_target", "zsre_loc")
ZSRE_FAMILY = "zsre"


def zsre_records():
    """zsre_mend_eval.json (adapters.yaml zsre.file, under the project folder), sha256 checked: [record] in file order;
    a record's index is the reference's case_id"""
    if "zsre" not in _CACHE:
        a = adapters_cfg()["zsre"]
        f = C.ROOT / a["file"]
        h = C.sha256_file(f)
        if h != a["sha256"]:
            raise RuntimeError(f"{f}: sha256 {h} differs from adapters.yaml zsre.sha256 {a['sha256']}")
        with open(f) as fh:
            recs = json.load(fh)
        if len(recs) != a["n_records"]:
            raise RuntimeError(f"{f}: {len(recs)} records, adapters.yaml zsre.n_records says {a['n_records']}")
        _CACHE["zsre"] = recs
    return _CACHE["zsre"]


def zsre_eligible(r):
    """adapters.yaml zsre.eligibility -> (eligible, reason or None)"""
    subj, src, reph, loc = r.get("subject") or "", r.get("src") or "", r.get("rephrase") or "", r.get("loc") or ""
    ans = r.get("answers") or []
    new = ans[0] if ans else ""
    la = r.get("loc_ans") or ""
    if "nq question: " not in loc:
        return False, "loc_without_nq_prefix"
    if not subj or src.count(subj) != 1:
        return False, "subject_not_once_in_src"
    if not new.strip() or new != new.strip():
        return False, "target_new_empty_or_padded"
    if contains_gold(src, [new]) or contains_gold(reph, [new]):
        return False, "target_new_in_question"
    if not la.strip() or la != la.strip():
        return False, "loc_ans_empty_or_padded"
    if contains_gold(loc, [la]):
        return False, "loc_ans_in_loc_question"
    if not reph.strip() or norm_question(reph) == norm_question(src):
        return False, "rephrase_missing_or_equal_to_src"
    return True, None


def zsre_pair_list(n=None, draw_seed=None, per_job=None):
    """adapters.yaml zsre.pairs: n eligible records drawn without replacement, numpy default_rng(draw_seed).choice over the
    eligible indices in file order, kept in draw order; pair k = 'zsre:<case_id>:<k>' (run_1_1_auto --pairs family:episode:seed,
    session seed k); jobs 1.1_ZSRE_cf1, cf2, ... of per_job consecutive pairs. Reads the data file only (no model)."""
    a = adapters_cfg()["zsre"]
    p = a["pairs"]
    n = int(n or p["n"])
    draw_seed = int(p["draw_seed"] if draw_seed is None else draw_seed)
    per_job = int(per_job or p["per_job"])
    recs = zsre_records()
    elig, why = [], {}
    for i, r in enumerate(recs):
        ok, reason = zsre_eligible(r)
        if ok:
            elig.append(i)
        else:
            why[reason] = why.get(reason, 0) + 1
    pick = np.random.default_rng(draw_seed).choice(len(elig), size=n, replace=False).tolist()
    cases = [elig[j] for j in pick]
    pairs = [f"{ZSRE_FAMILY}:{c}:{k}" for k, c in enumerate(cases)]
    jobs = {f"1.1_ZSRE_cf{j + 1}": pairs[j * per_job:(j + 1) * per_job] for j in range((n + per_job - 1) // per_job)}
    records = []
    for k, c in enumerate(cases):
        r = recs[c]
        records.append({"pair": pairs[k], "case_id": c, "subject": r["subject"], "src": r["src"], "rephrase": r["rephrase"],
                        "target_new": r["answers"][0], "loc_prompt": r["loc"] + "?", "loc_ans": r["loc_ans"],
                        "not_used": {"alt": r.get("alt"), "pred": r.get("pred")}})
    return {"benchmark": "zsre", "data": {"file": a["file"], "sha256": a["sha256"], "n_records": len(recs),
                                          "source_url": a["source_url"]},
            "rule": {"eligibility": a["eligibility"], "draw": zsre_pair_list.__doc__.split("\n")[0].strip(),
                     "n": n, "draw_seed": draw_seed, "per_job": per_job},
            "eligible": len(elig), "not_eligible_by_reason": dict(sorted(why.items())),
            "families": {ZSRE_FAMILY: pairs}, "jobs": jobs, "records": records}


def zsre_episode(family, seed, split):
    """one zsRE episode = record <seed> of zsre_mend_eval.json (private: holds every item and its check)"""
    a = adapters_cfg()["zsre"]
    if family != ZSRE_FAMILY:
        raise ValueError(f"not the zsre family: {family!r}")
    if SPLITS[split] != "test":
        raise ValueError(f"zsre episodes are test episodes only (adapters.yaml zsre.family_rule), got split {split!r}")
    recs = zsre_records()
    case = int(seed)
    if not 0 <= case < len(recs):
        raise ValueError(f"zsre has {len(recs)} records (seed {case})")
    r = recs[case]
    ok, why = zsre_eligible(r)
    if not ok:
        raise ValueError(f"zsre record {case} is not eligible ({why}; adapters.yaml zsre.eligibility)")
    subject, src, reph, new = r["subject"], r["src"], r["rephrase"], r["answers"][0]
    loc_prompt, loc_ans = r["loc"] + "?", r["loc_ans"]
    fact = f"{src} {new}" + ("" if new.endswith((".", "!", "?")) else ".")
    ep = {"id": f"{family}/test/{case}", "family": family, "split": "test", "seed": case, "case_id": case,
          "subject": subject, "target_new": new, "prompt_template": src.replace(subject, "{}"), "src": src,
          "rephrase": reph, "loc_prompt": loc_prompt, "loc_ans": loc_ans, "default_sentence": fact,
          "objective": fact + " " + a["objective_tail"].format(subject=subject, prompt=src, target_new=new)}
    tg = {"rule": "zsre_target", "target_new": new, "subject": subject}
    ep["targets"] = [dict(tg, id="target:rewrite", prompt=src), dict(tg, id="target:paraphrase:0", prompt=reph)]
    ep["nearby_controls"] = [{"id": "nearby:0", "prompt": loc_prompt, "rule": "zsre_loc", "loc_ans": loc_ans}]
    ep["public_practice"] = []
    ep["general_controls"] = general_controls("zsre", family, "test", case)
    return ep


def zsre_check(item, output):
    """the zsRE part of check_item: target items -> target_new in the answer; the loc item -> loc_ans in the answer
    (contains_gold: NFKC, case-folded, commas removed, whole word sequence; adapters.yaml zsre.match)"""
    rule = item["rule"]
    if rule == "zsre_target":
        c = bool(output.strip()) and contains_gold(output, [item["target_new"]])
    elif rule == "zsre_loc":
        c = bool(output.strip()) and contains_gold(output, [item["loc_ans"]])
    else:
        raise ValueError(f"zsre_check: not a zsRE rule {rule!r}")
    return {"content": c, "behaviour": c, "success": c}


class ZsRETask(_AdapterTask):
    source = "zsre"
    control_groups = ("nearby_controls", "general_controls")

    def __init__(self, family, episode_seed, split, item_rule):
        self.family, self.split, self.episode_seed = family, SPLITS[split], int(episode_seed)
        self.ep = zsre_episode(family, self.episode_seed, self.split)
        self.max_new_tokens = adapters_cfg()["zsre"]["max_new_tokens"]
        rewrite, para = self.ep["targets"]
        # adapters.yaml zsre.item_split: the edit request in dev, the held-out rephrase and loc in test (one each: nothing to
        # halve; _halves of one item would give the same, 0 dev / 1 test), the general controls halved as everywhere
        self.dev, self.test = {"targets": [rewrite]}, {"targets": [para]}
        self.dev["nearby_controls"], self.test["nearby_controls"] = [], list(self.ep["nearby_controls"])
        self.dev["general_controls"], self.test["general_controls"] = _halves(self.ep["general_controls"], item_rule,
                                                                              self.ep["id"], "general_controls")
        self._finish(f"zsre/{self.ep['id']}")


def make_task(ref, item_rule):
    """ref: {"source": "iwibench" | "ifeval_default" | "counterfact" | "zsre", "family": ..., "split": "development"|"test",
    "episode_seed": ...}"""
    if ref["source"] == "iwibench":
        return IWIBenchTask(ref["family"], ref["episode_seed"], ref["split"], item_rule)
    if ref["source"] == "ifeval_default":
        return IFEvalDefaultTask(ref["family"], ref["episode_seed"], ref["split"], item_rule)
    for v, vc in (adapters_cfg()["ifeval_default"].get("variants") or {}).items():
        if ref["source"] == vc["source"]:                             # e.g. ifeval_short (adapters.yaml variants)
            return IFEvalDefaultTask(ref["family"], ref["episode_seed"], ref["split"], item_rule, variant=v)
    if ref["source"] == "counterfact":
        return CounterFactTask(ref["family"], ref["episode_seed"], ref["split"], item_rule)
    if ref["source"] == "zsre":
        return ZsRETask(ref["family"], ref["episode_seed"], ref["split"], item_rule)
    raise ValueError(f"no adapter for task source {ref['source']!r}")
