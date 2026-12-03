#!/usr/bin/env python3
"""12-03 AEFIX diagnostic (branch daehanwon/1.1-aefix; not an arm, nothing is graded): after the install fix
(baseline_memit.MO_ARMS) the request prompt reaches target_new, yet some CounterFact paraphrases still prefer the old
object. Where is that lost? For each pair, in the reference code's plain-text form (cf_prob_rescore format A: BOS + prompt,
' ' + target; margin = mean log p(new) - mean log p(true) over the target tokens), every item (the rewrite prompt and the
record's paraphrase prompts) is scored three ways:
  orig      the original weights
  values    the down_proj values of the first joint fit (baseline_memit.compute_mo, the *_mo_plain_ref setting) added
            by hooks at the item's OWN last subject token, no weight change: what the value optimisation itself reached
  install   the edit written by baseline_memit.build_edit_mo (the arm's own code, float32 build model with bf16-rounded
            weights), one row per method
plus, per layer, v . k at the item's own key (the share of the layer's delta the install writes in that context) next to
v . k at the mean key (the arm's write_fraction).
Reading: 'values' already < 0 -> the paraphrase is outside what the value optimisation reached (method level);
'values' > 0 but 'install' < 0 -> the write does not carry to that context (key level).
Run: run.py --run-id <id> --job 1.0/tools/aefix_paraphrase_check.py --kind check -- --pairs fam:ep:seed,... [--methods
alphaedit,memit]. Output: $RUN_DIR/paraphrase_check.json (rewritten after every pair)."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import tasks as T                                                              # noqa: E402
import baseline_memit as BM                                                    # noqa: E402

ARM = "alphaedit_mo_plain_ref"          # the setting (ARM_HP) of the plain-text MO arms; both methods share it


def item_seq(lm, prompt, subject):
    """build_seq('raw') of a record prompt with its LAST occurrence of the subject as '{}' (None if not found)"""
    i = prompt.rfind(subject)
    if i < 0:
        return None
    tmpl = prompt[:i] + "{}" + prompt[i + len(subject):]
    if tmpl.count("{") != 1 or tmpl.count("}") != 1:
        return None
    return BM.build_seq(lm, "raw", "{}", tmpl, subject)


def mean_lp(lm, seq, tids, deltas=None):
    ids = list(seq["ids"]) + list(tids)
    hooks = []
    if deltas:
        for l, d in deltas.items():
            def mh(mod, inp, out, d=d):
                out = out.clone()
                out[0, seq["si"]] += d.to(out.dtype).to(out.device)
                return out
            hooks.append(lm.mlp_out[l].register_forward_hook(mh))
    try:
        with torch.no_grad():
            hs = lm.body(input_ids=torch.tensor([ids], device=lm.device), use_cache=False).last_hidden_state[0]
    finally:
        for h in hooks:
            h.remove()
    n = len(seq["ids"])
    lp = BM._logprobs(lm, hs[n - 1:n - 1 + len(tids)], BM._softcap(lm))
    return float(lp[torch.arange(len(tids), device=lp.device), torch.tensor(list(tids), device=lp.device)].mean())


def margin(lm, seq, true_ids, new_ids, deltas=None):
    return round(mean_lp(lm, seq, new_ids, deltas) - mean_lp(lm, seq, true_ids, deltas), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", action="append", default=[])
    ap.add_argument("--config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--methods", default="alphaedit,memit")
    args, _ = ap.parse_known_args([a for a in sys.argv[1:] if a != "--"])
    out_dir = Path(os.environ.get("RUN_DIR") or args.run_dir[0])
    prog = C.Progress()
    C.apply_gpu_cap(print)
    lm = C.LM(counter=prog.tokens)
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    BM.HP.update(BM.ARM_HP[ARM])
    count = lambda tin, tout=0: prog.tokens(tin, tout)
    pairs = [p for p in args.pairs.split(",") if p]
    rows = []
    for j, p in enumerate(pairs):
        fam, ep, sd = p.split(":")
        task = T.make_task({"source": "counterfact", "family": fam, "split": "test", "episode_seed": int(ep)}, tcfg["items"])
        rr = BM.requested_rewrite(task)
        recs, order = T.cf_relation_records(task.ep["split"], task.ep["relation_id"])
        rec = recs[order[task.ep["seed"]]]
        subj, tok = rr["subject"], lm.tok
        true_ids = list(tok(" " + rr["target_true"].strip(), add_special_tokens=False).input_ids)
        new_ids = list(tok(" " + rr["target_new"].strip(), add_special_tokens=False).input_ids)
        items = [("rewrite", BM.fill_template(rr["prompt"], subj)[0])] + [("paraphrase", q) for q in rec["paraphrase_prompts"]]
        seqs = [(kind, q, item_seq(lm, q, subj)) for kind, q in items]
        layers = BM.edit_layers()
        lm.set_stack([])
        ctx, _ = BM.context_templates(lm, count)
        rw = [BM.build_seq(lm, "raw", c, rr["prompt"], subj, rr["target_new"]) for g in ctx for c in g]
        kl = BM.build_seq(lm, "raw", "{}", BM.HP["kl_prompt"], subj)
        deltas, fit, _, _ = BM.compute_mo(lm, rw, kl, layers, count, BM.HP["v_num_grad_steps"])
        row = {"pair": p, "subject": subj, "target_true": rr["target_true"], "target_new": rr["target_new"],
               "fit_steps": fit["steps_run"], "fit_last": {k: fit["last"].get(k) for k in ("loss", "nll")}, "items": []}
        for kind, q, s in seqs:
            if s is None:
                row["items"].append({"kind": kind, "prompt": q, "skipped": "subject not found once"})
                continue
            row["items"].append({"kind": kind, "prompt": q, "orig": margin(lm, s, true_ids, new_ids),
                                 "values": margin(lm, s, true_ids, new_ids, deltas)})
        for method in [m for m in args.methods.split(",") if m]:
            sess = SimpleNamespace(m=SimpleNamespace(lm=lm, _count=lambda a, b=0: prog.tokens(a, b)), task=task)
            edits, brec = BM.build_edit_mo(sess, method, "raw", print)
            lm.set_stack([(edits, 1.0)])
            for it, (kind, q, s) in zip(row["items"], seqs):
                if s is None:
                    continue
                it[f"install_{method}"] = margin(lm, s, true_ids, new_ids)
                cp = BM.capture(lm, s["ids"], s["si"], layers, count)
                it[f"write_{method}"] = [round(float(e["v"].to(lm.device) @ cp[e["layer"]]["k"].to(lm.device)), 4)
                                         for e in edits]
            row[f"write_mean_key_{method}"] = [L["write_fraction_v_dot_k"] for L in brec["layers"]]
            row[f"request_nll_{method}"] = brec["request_prompt_target_nll"]
            lm.set_stack([])
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        C.write_json(out_dir / "paraphrase_check.json", {"tool": "aefix_paraphrase_check", "arm_setting": ARM,
                                                         "created_at": C.now_kst(), "rows": rows})
        prog.update(stage=p, k=j + 1, n=len(pairs), last_progress_at=C.now_kst())
    prog.update(stage="done", last_progress_at=C.now_kst())
    return 0


if __name__ == "__main__":
    sys.exit(main())
