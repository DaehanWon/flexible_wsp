#!/usr/bin/env python3
"""CPU unit test (no model, data only) of diag_opt_adapters --nearby-neg (NN_RULE): on the development episodes the
CounterFact diagnostics use (P17, P103, P176 at seed 0, P19 at seed 15) it chooses N = 16 nearby negatives and checks
  - 16 chosen, one per subject, no repeated prompt text, none from the episode's own record or a record whose subject
    is its target_true, every subject found, the tier flag equal to "record target_true = the episode's";
  - tier 1 first: the number with the episode's target_true = min(16, subjects available in tier 1);
  - overlap 0 with the scored items (nn_overlap), and the filter's blocked sets contain every prompt text and subject the
    recount looks at (so 0 holds by construction, not by luck);
  - the same call twice gives the same list; training seed 1 gives another order;
  - the recount is not vacuous: a planted dev nearby control and a planted pre-registered test prompt are counted, and a
    non-zero recount makes nearby_negatives refuse; too large an N and a non-CounterFact task are refused.
It also prints, per relation, a reference-memory estimate for the 16 extra KL negatives (diag_opt.train keeps the
original model's log-probabilities of every negative on the GPU in bf16: (prompt + answer - 1) x vocab x 2 bytes), from
the target's tokenizer and chat template when they are in the local cache (skipped otherwise).
Run on cs103 with the GPUs hidden: CUDA_VISIBLE_DEVICES= HF_HOME=/data/daehan/hf_home python 1.0/tools/test_nearby_neg.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_opt as O                                                           # noqa: E402
import diag_opt_adapters as D                                                  # noqa: E402
import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

N = 16
CASES = ["cf_P17_eb_ans", "cf_P103_eb_ans", "cf_P176_eb_ans", "cf_P19_eb_ans"]
BAD = []


def check(name, ok, detail=""):
    print(f"{'ok ' if ok else 'BAD'} {name}" + (f": {detail}" if detail else ""))
    if not ok:
        BAD.append(name)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc as e:
        return str(e)[:160]
    return None


def memory_estimate(sel):
    """bytes of the reference log-probabilities of the selected negatives at the full answer cap (an upper bound)"""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(C.TARGET_ID, local_files_only=True)
    except Exception as e:                                                     # noqa: BLE001
        return None, f"tokenizer not available ({type(e).__name__})"
    vocab = 262208                                         # Gemma 3 4B IT text vocabulary (lm head rows)
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(C.TARGET_ID, local_files_only=True)
        vocab = int(getattr(getattr(cfg, "text_config", cfg), "vocab_size"))
    except Exception:                                                          # noqa: BLE001
        pass
    lens = []
    for x in sel:
        s = tok.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False, add_generation_prompt=True)
        lens.append(len(tok(s, add_special_tokens=False).input_ids))
    b = sum((n + O.NEG_TOK - 1) * vocab * 2 for n in lens)
    return b, f"prompt tokens {min(lens)}-{max(lens)}, vocab {vocab}"


def main():
    acfg = C.load_yaml(C.V / "configs" / "1_0_A.yaml")
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    summary = {}
    for key in CASES:
        task = D.make_task(tcfg, key)
        print(f"--- {key}: {task.task_id} subject {task.ep['subject']!r} target_true {task.ep['target_true']!r} "
              f"target_new {task.ep['target_new']!r}")
        r = D.nearby_negatives(task, N, 0)
        sel = r["selected"]
        own = D.cf_episode_record(task)
        recs = {x["case_id"]: x for x in T.cf_relation_records(task.split, task.ep["relation_id"])[0]}
        cand = r["candidates"]
        check(f"{key} 16 chosen", r["n_selected"] == N == len(sel), str(r["n_selected"]))
        check(f"{key} one per subject", len({D._ns(x["subject"]) for x in sel}) == N)
        check(f"{key} no repeated prompt", len({D._np(x["prompt"]) for x in sel}) == N)
        check(f"{key} none from the episode's record", all(x["case_id"] != own["case_id"] for x in sel))
        check(f"{key} subject never the episode's", all(D._ns(x["subject"]) != D._ns(task.ep["subject"]) for x in sel))
        check(f"{key} every subject found", all(x["subject"] for x in sel))
        check(f"{key} no record with subject = its target_true",
              not any(T.cf_subject_is_true(recs[x["case_id"]]["requested_rewrite"]["subject"],
                                           recs[x["case_id"]]["requested_rewrite"]["target_true"]["str"]) for x in sel))
        check(f"{key} no prompt with subject = its record's target_true",
              not any(T.cf_subject_is_true(x["subject"], x["target_true"]) for x in sel))
        check(f"{key} tier flag = record target_true equals the episode's",
              all(x["same_target_true"] == (D._ns(recs[x["case_id"]]["requested_rewrite"]["target_true"]["str"])
                                            == D._ns(task.ep["target_true"])) for x in sel))
        want_same = min(N, cand["subjects_same_target_true"])
        check(f"{key} tier 1 first", r["same_target_true"] == want_same,
              f"{r['same_target_true']} with the episode's target_true, want min(16, {cand['subjects_same_target_true']})")
        check(f"{key} tier 1 before tier 2 in the list",
              [x["same_target_true"] for x in sel] == sorted([x["same_target_true"] for x in sel], reverse=True))
        check(f"{key} overlap 0", r["overlap"]["total"] == 0, json.dumps({k: v for k, v in r["overlap"].items()
                                                                          if k != "test_episodes_checked"}))
        # the filter's blocked sets contain everything the recount looks at (0 by construction)
        bp, bs = D.nn_blocked(task, own)
        ep_items = [it for part in (task.dev, task.test) for items in part.values() for it in items]
        te_items = []
        for s in D.prereg_test_seeds(task.family):
            e = T.counterfact_episode(task.family, s, "test")
            te_items += e["calibration"] + e["targets"] + e["nearby_controls"] + e["general_controls"] + [{"subject": e["subject"]}]
        miss_p = [it["prompt"] for it in ep_items + te_items if it.get("prompt") and D._np(it["prompt"]) not in bp]
        miss_s = [it["subject"] for it in ep_items + te_items if it.get("subject") and D._ns(it["subject"]) not in bs]
        check(f"{key} blocked sets cover the recount", not miss_p and not miss_s,
              f"missing prompts {miss_p[:3]}, subjects {miss_s[:3]}")
        check(f"{key} pre-registered test episodes checked", len(r["overlap"]["test_episodes_checked"]) >= 8,
              str(len(r["overlap"]["test_episodes_checked"])))
        r2 = D.nearby_negatives(task, N, 0)
        check(f"{key} same call, same list", [x["prompt"] for x in r2["selected"]] == [x["prompt"] for x in sel])
        r1 = D.nearby_negatives(task, N, 1)
        check(f"{key} training seed 1 gives another order", [x["prompt"] for x in r1["selected"]] != [x["prompt"] for x in sel])
        # the recount is not vacuous
        nb = task.dev["nearby_controls"][0] if task.dev["nearby_controls"] else None
        if nb is not None:
            o = D.nn_overlap([{"prompt": nb["prompt"], "subject": nb["subject"]}], task)
            check(f"{key} planted dev nearby control counted", o["episode_prompt"] == 1 and o["episode_subject"] == 1, str(o["total"]))
        ts0 = D.prereg_test_seeds(task.family)[0]
        e0 = T.counterfact_episode(task.family, ts0, "test")
        o = D.nn_overlap([{"prompt": e0["targets"][0]["prompt"], "subject": e0["subject"]}], task)
        check(f"{key} planted test target counted", o["test_prompt"] == 1 and o["test_subject"] == 1, str(o["total"]))
        keep = D.nn_overlap
        D.nn_overlap = lambda sel_, task_: {"total": 1}
        try:
            msg = raises(lambda: D.nearby_negatives(task, N, 0))
        finally:
            D.nn_overlap = keep
        check(f"{key} non-zero recount refused", msg is not None, msg or "")
        msg = raises(lambda: D.nearby_negatives(task, 10 ** 6, 0))
        check(f"{key} too large N refused", msg is not None, msg or "")
        mem, how = memory_estimate(sel)
        summary[key] = {"task_id": task.task_id, "n": r["n_selected"], "same_target_true": r["same_target_true"],
                        "other_target_true": r["other_target_true"], "by_kind": r["by_kind"],
                        "candidates": {k: v for k, v in cand.items() if k != "dropped"}, "dropped": cand["dropped"],
                        "overlap": {k: v for k, v in r["overlap"].items() if k != "test_episodes_checked"},
                        "test_episodes_checked": len(r["overlap"]["test_episodes_checked"]),
                        "ref_memory_16_extra_negatives_gib": round(mem / 2**30, 3) if mem else None,
                        "ref_memory_note": how,
                        "first_5": [(x["prompt"], x["subject"], x["target_true"], x["kind"]) for x in sel[:5]]}
    t = D.make_task(tcfg, "lowercase")
    msg = raises(lambda: D.nearby_negatives(t, N, 0))
    check("non-CounterFact task refused", msg is not None, msg or "")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"{'ALL OK' if not BAD else 'FAILED: ' + ', '.join(BAD)}")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())
