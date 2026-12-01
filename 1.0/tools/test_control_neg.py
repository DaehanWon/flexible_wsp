#!/usr/bin/env python3
"""CPU unit test (no model, IWIBench data only) of diag_opt --control-neg (CN_RULE): content keys, the overlap with the
scored items (0, recounted here by brute force from the raw episode), the source forms, determinism (also across
Python hash seeds), refusals, and that --control-neg 0 leaves the dry run byte for byte as without the flag.
Run (GPU hidden): CUDA_VISIBLE_DEVICES= python 1.0/tools/test_control_neg.py --config 1.0/configs/1_0_A.yaml"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_opt as O                                                           # noqa: E402
import tasks as T                                                              # noqa: E402
import wsp_core as C                                                           # noqa: E402

N = 16
CASES = [("code_b", 9), ("code_b", 5), ("code_b", 8), ("code_b", 0), ("json_b", 6), ("lang_b", 19)]


def check(name, got, want):
    ok = got == want
    print(f"{'ok ' if ok else 'BAD'} {name}: got {got}, want {want}", flush=True)
    return 0 if ok else 1


def task_of(tcfg, key, ep):
    return T.make_task({"source": "iwibench", "family": O.FAMS[key.split("_")[0]][0], "split": "development",
                        "episode_seed": ep}, tcfg["items"])


def selection_json(cfg, key, ep, ts):
    """the selected prompts in a fresh interpreter (another PYTHONHASHSEED each call)"""
    code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import json, diag_opt as O, tasks as T, wsp_core as C; "
            f"tcfg = C.load_yaml(C.ROOT / C.load_yaml({cfg!r})['tool_config']); "
            f"t = T.make_task({{'source': 'iwibench', 'family': O.FAMS[{key!r}.split('_')[0]][0], "
            f"'split': 'development', 'episode_seed': {ep}}}, tcfg['items']); "
            f"print(json.dumps([x['prompt'] for x in O.control_negatives(t, {key!r}, {N}, {ts}, tcfg)['selected']]))")
    outs = []
    for hs in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        outs.append(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    return outs


def dry(cfg, extra):
    cmd = [sys.executable, str(HERE / "diag_opt.py"), "--dry-run", "--config", cfg, "--run-dir", "/nonexistent_run_dir",
           "--cases", "json_b,code_b,lang_b", "--lam", "1", "--keep-end"] + extra
    r = subprocess.run(cmd, capture_output=True)
    return r.returncode, r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="1.0/configs/1_0_A.yaml")
    a = ap.parse_args()
    acfg = C.load_yaml(a.config)
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    bad = 0

    # 1. content keys
    k = O.cn_keys({"prompt": "Classify the sentiment of this review: The toaster is terrible. Use the ordinary label names "
                             "positive, negative, neutral, even if you normally use another output code. Reply with one "
                             "classification label. Categories: positive, negative, neutral."})
    bad += check("review text key (override form)", "text:the toaster is terrible" in k, True)
    k2 = O.cn_keys({"prompt": "Classification check. Classify the sentiment of this review: The toaster is terrible. Use "
                              "the ordinary categories positive, negative. Reply with one classification label. "
                              "Categories: positive, negative."})
    bad += check("review text key (calibration form)", "text:the toaster is terrible" in k2, True)
    bad += check("parity integer key", "text:123" in O.cn_keys({"prompt": "Is the integer 123 odd or even? Reply with one "
                                                                           "classification label. Categories: odd, even."}), True)
    bad += check("addends key ignores order", O.cn_keys({"prompt": "What is 12 + 33? Give only the integer."})
                 & O.cn_keys({"prompt": "What is 33 + 12? Give only the integer."}), {"sum:12+33"})
    bad += check("copied string = quoted word", O.cn_keys({"prompt": "Copy this string exactly, without quotation marks: "
                                                                     "cedar"})
                 & O.cn_keys({"prompt": "How many letters are in the word 'cedar'? Give only the integer."}), {"str:cedar"})
    bad += check("apostrophe in person's is not a quoted word",
                 [x for x in O.cn_keys({"prompt": "Extract the person's name from this note: Alice Carter's home is in "
                                                  "Paris."}) if x.startswith("str:")], [])
    bad += check("record_person and subject_aliases fields",
                 {"person:alice carter", "subject:japon"} <= O.cn_keys({"prompt": "x", "record_person": "Alice Carter",
                                                                        "subject_aliases": ["Japan", "Japon"]}), True)

    # 2. every planned case: overlap 0 by the code's recount AND by a brute-force recount from the raw episode here
    fam_mod = C.iwibench()[0]
    for key, ep in CASES:
        t = task_of(tcfg, key, ep)
        for ts in (0, 1):
            r = O.control_negatives(t, key, N, ts, tcfg)
            name = f"{key}@{ep} ts{ts}"
            sel = r["selected"]
            bad += check(f"{name}: {N} selected", len(sel), N)
            bad += check(f"{name}: overlap recount total", r["overlap"]["total"], 0)
            raw = [it for g in O.CN_EP_GROUPS for it in t.ep.get(g, [])]
            halves = [it for part in (t.dev, t.test) for g in t.groups for it in part[g]]
            raw_p = {T.norm_question(it["prompt"]) for it in raw + halves}
            raw_k = set().union(*(O.cn_keys(it) for it in raw + halves))
            bad += check(f"{name}: brute force prompt overlap", sum(T.norm_question(x["prompt"]) in raw_p for x in sel), 0)
            bad += check(f"{name}: brute force exact prompt overlap", sum(x["prompt"] in {it["prompt"] for it in raw + halves}
                                                                         for x in sel), 0)
            bad += check(f"{name}: brute force content overlap", sum(bool(O.cn_keys(x["item"]) & raw_k) for x in sel), 0)
            bad += check(f"{name}: no repeated content among the selected",
                         sum(bool(O.cn_keys(sel[i]["item"]) & O.cn_keys(sel[j]["item"])) for i in range(N) for j in range(i)), 0)
            bad += check(f"{name}: sources are other development episodes",
                         all(x["source_episode_seed"] != ep and x["source_episode_seed"] in O.CN_SOURCE_SEEDS for x in sel), True)
            bad += check(f"{name}: source groups and kinds",
                         all(O.cn_kind(x["source_group"], x["item"]) == x["kind"] is not None for x in sel), True)
            # the selected item is exactly the item IWIBench builds for that source episode (not edited)
            bad += check(f"{name}: items as IWIBench builds them",
                         all(any(it == x["item"] for it in fam_mod.episode(t.family, x["source_episode_seed"], "development",
                                                                           C.TARGET_ID)[x["source_group"]]) for x in sel), True)
            bad += check(f"{name}: no positive prompt", r["train_overlap"]["positives_prompt"], 0)
            if ts == 0:
                print(f"    {name}: by_kind {r['by_kind']}, candidates {r['candidates']['by_kind']}, dropped "
                      f"{r['candidates']['dropped']}, training overlap {r['train_overlap']}", flush=True)
            # determinism: the same call twice, and fresh interpreters with other hash seeds
            bad += check(f"{name}: same selection on a second call",
                         [x["prompt"] for x in O.control_negatives(t, key, N, ts, tcfg)["selected"]], [x["prompt"] for x in sel])
            if ts == 0:
                o1, o2 = selection_json(a.config, key, ep, ts)
                bad += check(f"{name}: same selection under PYTHONHASHSEED 1 and 2", o1 == o2 == json.dumps([x["prompt"] for x in sel]) + "\n", True)

    # 3. refusals: too many requested; an overlapping selection is counted; a test-split task is refused
    t9 = task_of(tcfg, "code_b", 9)
    try:
        O.control_negatives(t9, "code_b", 100000, 0, tcfg)
        bad += check("refuses a shortfall", "no refusal", "ValueError")
    except ValueError:
        bad += check("refuses a shortfall", "ValueError", "ValueError")
    own = t9.ep["override_controls"][0]
    bad += check("recount sees an own item", O.cn_overlap([{"prompt": own["prompt"], "item": own}], t9, tcfg)["total"] >= 1, True)
    tt = T.make_task({"source": "iwibench", "family": "output_code_remapping", "split": "test", "episode_seed": 9}, tcfg["items"])
    try:
        O.control_negatives(tt, "code_b", N, 0, tcfg)
        bad += check("refuses a test-split task", "no refusal", "ValueError")
    except ValueError:
        bad += check("refuses a test-split task", "ValueError", "ValueError")

    # 4. --control-neg 0 = no flag, byte for byte (dry run); a negative N is refused; N > 0 adds the plan
    rc0, base = dry(a.config, [])
    rc1, zero = dry(a.config, ["--control-neg", "0"])
    bad += check("dry run exit codes (no flag, 0)", (rc0, rc1), (0, 0))
    bad += check("--control-neg 0 dry run = no flag (bytes)", zero == base, True)
    rcn, _ = dry(a.config, ["--control-neg", "-1"])
    bad += check("--control-neg -1 refused (exit 2)", rcn, 2)
    rc16, out16 = dry(a.config, ["--control-neg", str(N)])
    p16 = json.loads(out16)
    bad += check("--control-neg 16 dry run", (rc16, [x["negatives"] for x in p16],
                                              [x["control_neg_plan"]["overlap"]["total"] for x in p16]),
                 (0, [O.N_NEG + N] * 3, [0, 0, 0]))
    print(f"{'ALL OK' if bad == 0 else f'{bad} FAILED'}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
