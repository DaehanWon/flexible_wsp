#!/usr/bin/env python3
"""1.1-mm2: job lines (1.0/ops/m13/v9_cs103.jobs format) and the stacking bundle files of the second target, from the
pre-registered picks (1.1/prereg/range_suite_mm2.json). No GPU, no ssh. Prints the lines; writes the bundle files.

  python3 1.1/variants/1.1-mm2/mm2_jobs.py --commit <full sha> --hashes tr=<h>,lora=<h>,ev=<h>,st=<h> [--write-bundles]

Groups, each behind its own closed flag (orchestrator 12-05: baselines first):
  a  mm2_single_ok        single edits on the picked pairs, one seed: v9_auto, v9_gate_cheap_auto (code/mm2tr), lora_ours_ref
                          lr 2e-4 accum 2 (code/mm2lora); one run per family and arm
  a2 mm2_single_eval_ok   general_eval (rank-1: v9, gc; LoRA: general_eval_lora.py) and ood_eval (gc with --gate-check, v9, lora)
  b  mm2_stack_train_ok   v9_auto and lora_ours_ref for the bundle keys that are not pairs
  b2 mm2_stack_ok         gate_stack arms v9, v9regmean, lora2, lora2rm on the N7 and N20 bundle files
  c  mm2_gate_stack_ok    v9_gate_cheap_auto for the bundle keys that are not pairs + gate_stack arm v9gatec (N7, N20);
                          opened only if the user asks (the final gate method will be trained on this model instead)
Training lines come before evaluation lines (the launcher stops a round at the first line it cannot place).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ABBR = {"output_code_remapping": "ocr", "terminology_preference": "tp", "default_response_language": "drl",
        "factual_update": "fu", "resistance_to_false_suggestions": "rfs", "ifeval_end_checker": "iec",
        "ifeval_keywords_existence": "ikw", "ifeval_no_comma": "inc", "ifeval_quotation": "iqt",
        "ifeval_response_language_de": "ide", "ifeval_title": "itl"}
REMOTE_PREREG = "/data/daehan/Flexible_WSP/1.1/prereg/mm2"
LORA_ARGS = "--lora-lr 2e-4 --lora-accum 2"


def short(fam):
    return ABBR.get(fam) or fam.replace("counterfact_", "cf")


def sid(arm, key):
    fam, ep, sd = key.split(":")
    if arm == "lora_ours_ref":
        return f"m1lora_oursd__{fam}__tes{ep}__s{sd}__lora_ours_ref__lr0.0002"
    return f"m1v9d__{fam}__tes{ep}__s{sd}__{arm}"


def by_family(keys):
    out = {}
    for k in keys:
        out.setdefault(k.split(":")[0], []).append(k)
    return out


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", required=True)
    ap.add_argument("--hashes", required=True)
    ap.add_argument("--prereg", default=str(ROOT / "1.1" / "prereg" / "range_suite_mm2.json"))
    ap.add_argument("--write-bundles", action="store_true")
    a = ap.parse_args()
    c, c7 = a.commit, a.commit[:7]
    H = dict(x.split("=") for x in a.hashes.split(","))
    pr = json.loads(Path(a.prereg).read_text())
    pairs = [p["key"] for p in pr["pairs"]]
    b20 = [p["key"] for p in pr["bundle_I_N20"]]
    b7 = [p["key"] for p in pr["bundle_I_N7"]]
    extra = [k for k in b20 if k not in pairs]
    tree = {"tr": f"code/mm2tr_{c7}", "lora": f"code/mm2lora_{c7}", "ev": f"code/mm2ev_{c7}", "st": f"code/mm2st_{c7}"}

    def line(name, flag, t, args):
        return f"{name} | {flag} | {tree[t]} | {c} | {H[t]} | --run-id {name} {args}"

    L = [f"# 12-05 1.1 MM2 둘째 대상 모델 Qwen2.5-3B-Instruct(계획 records/results/2026-12-05_1.1_둘째_모델_계획.md, prereg "
         f"1.1/prereg/range_suite_mm2.json), code/mm2*_{c7}. 문은 모두 닫힘: a mm2_single_ok → a2 mm2_single_eval_ok → "
         f"b mm2_stack_train_ok → b2 mm2_stack_ok; c mm2_gate_stack_ok는 사용자가 원할 때만."]
    runs = {"v9": [], "gc": [], "lora": []}
    fams = by_family(pairs)
    for arm, tag, t, extra_args in (("v9_auto", "v9", "tr", ""), ("v9_gate_cheap_auto", "gc", "tr", ""),
                                    ("lora_ours_ref", "lora", "lora", " " + LORA_ARGS)):
        for fam, ks in fams.items():
            name = f"1.1_MM2_{tag}_{short(fam)}"
            runs[tag].append((name, ks))
            L.append(line(name, "mm2_single_ok", t, f"--job 1.0/tools/run_1_1_auto.py --experiment 1.1_MM2 --kind sweep -- "
                                                       f"--arms {arm} --rule-source description{extra_args} --pairs {','.join(ks)}"))
    ge = {}
    for tag, arm, job in (("v9", "v9_auto", "general_eval.py"), ("gc", "v9_gate_cheap_auto", "general_eval.py"),
                          ("lora", "lora_ours_ref", "general_eval_lora.py")):
        rr = [n for n, _ in runs[tag]]
        names = []
        for i, part in enumerate(chunks(rr, 6)):
            name = f"1.1_MM2_GENEVAL_{tag}_{'abcdef'[i]}"
            names.append(name)
            L.append(line(name, "mm2_single_eval_ok", "ev", f"--job 1.0/tools/{job} --experiment 1.1_MM2 --kind check -- "
                                                            f"--runs {','.join(part)} --arms {arm}"))
        ge[tag] = names
    for tag, arm, gc in (("gc", "v9_gate_cheap_auto", " --gate-check"), ("v9", "v9_auto", ""), ("lora", "lora_ours_ref", "")):
        name = f"1.1_MM2_OOD_{tag}"
        L.append(line(name, "mm2_single_eval_ok", "ev", f"--job 1.0/tools/ood_eval.py --experiment 1.1_MM2 --kind check -- "
                                                        f"--runs {','.join(n for n, _ in runs[tag])} --arms {arm}{gc} "
                                                        f"--geneval-ref {','.join(ge[tag])}"))
    # b: the bundle keys outside the pairs
    srcrun = {}
    for tag in ("v9", "gc", "lora"):
        for n, ks in runs[tag]:
            for k in ks:
                srcrun[(tag, k)] = n
    for arm, tag, t, extra_args, flag in (("v9_auto", "v9", "tr", "", "mm2_stack_train_ok"),
                                          ("lora_ours_ref", "lora", "lora", " " + LORA_ARGS, "mm2_stack_train_ok"),
                                          ("v9_gate_cheap_auto", "gc", "tr", "", "mm2_gate_stack_ok")):
        for i, part in enumerate(chunks(extra, 5)):
            name = f"1.1_MM2_{tag}_bundle_{'abcdef'[i]}"
            for k in part:
                srcrun[(tag, k)] = name
            L.append(line(name, flag, t, f"--job 1.0/tools/run_1_1_auto.py --experiment 1.1_MM2 --kind sweep -- "
                                         f"--arms {arm} --rule-source description{extra_args} --pairs {','.join(part)}"))
    arm_of = {"v9": "v9_auto", "gc": "v9_gate_cheap_auto", "lora": "lora_ours_ref"}
    bundles = {}
    for n, keys in (("N7", b7), ("N20", b20)):
        bundles[n] = {"name": f"gstack_mm2_I_{n}", "chain": "I (mm2)", "n": len(keys), "target": pr.get("target"),
                      "built_by": "1.1-mm2 mm2_jobs.py from 1.1/prereg/range_suite_mm2.json",
                      "rules": [{"key": k, "kind": "fact" if k.startswith("counterfact_") else "behaviour",
                                 "sources": {tag: {"run": srcrun[(tag, k)], "session": sid(arm_of[tag], k), "commit": c7}
                                             for tag in ("v9", "gc", "lora")}} for k in keys]}
        for arm, flag in (("v9", "mm2_stack_ok"), ("v9regmean", "mm2_stack_ok"), ("lora2", "mm2_stack_ok"),
                          ("lora2rm", "mm2_stack_ok"), ("v9gatec", "mm2_gate_stack_ok")):
            name = f"1.1_MM2_GSCALE_{n}_{arm}"
            L.append(line(name, flag, "st", f"--job 1.0/tools/gate_stack.py --experiment 1.1_MM2 --kind check -- --arms {arm} "
                                            f"--bundle-file {REMOTE_PREREG}/gstack_mm2_I_{n}.json"))
    # order: training first (a, b, c train), then evaluation
    train = [x for x in L[1:] if "run_1_1_auto.py" in x]
    evals = [x for x in L[1:] if "run_1_1_auto.py" not in x]
    print("\n".join([L[0]] + train + evals))
    if a.write_bundles:
        d = ROOT / "1.1" / "prereg" / "mm2"
        d.mkdir(parents=True, exist_ok=True)
        for n, b in bundles.items():
            (d / f"gstack_mm2_I_{n}.json").write_text(json.dumps(b, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
