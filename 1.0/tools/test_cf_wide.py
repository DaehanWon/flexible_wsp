#!/usr/bin/env python3
"""CPU unit test (no model, data only) of diag_opt_adapters' CounterFact keys for any relation (CF_KEY_RE, case_spec):
  - every key of CASES resolves exactly as listed (source, family, seed, mode, E_VARIANT) and keeps its seed and task;
  - a key of CASES with @<seed> keeps its mode and variant and takes that seed; a seed outside the selection list, and
    @<seed> with a different --episode, are refused (ValueError); the same seed twice is accepted;
  - every CounterFact family of 1.0/prereg/episodes_adapters.json resolves for every mode and variant, its default seed is
    the first selection seed, its relation has a name, and its first selection episode builds: the case-(e) instruction
    and every eb question carry the relation name and subject (no '{' left), eb questions are not empty and overlap
    no dev/test item;
  - unknown keys and relations without a name are refused (KeyError), and main() refuses them before any model (exit 2);
  - the four names of the earlier runs are unchanged.
Run on cs103 with the GPUs hidden: CUDA_VISIBLE_DEVICES= HF_HOME=/data/daehan/hf_home python 1.0/tools/test_cf_wide.py"""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_opt_adapters as D                                                  # noqa: E402
import wsp_core as C                                                           # noqa: E402

BAD = []


def check(name, ok, detail=""):
    print(f"{'ok ' if ok else 'BAD'} {name}" + (f": {detail}" if detail else ""))
    if not ok:
        BAD.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc as e:
        return str(e)[:160]
    return None


def main_exit(argv):
    """diag_opt_adapters.main() with argv; (exit code, printed text)"""
    keep, buf = sys.argv, io.StringIO()
    sys.argv = ["diag_opt_adapters.py", *argv]
    try:
        with contextlib.redirect_stdout(buf):
            rc = D.main()
    finally:
        sys.argv = keep
    return rc, buf.getvalue()


def main():
    acfg = C.load_yaml(C.V / "configs" / "1_0_A.yaml")
    tcfg = C.load_yaml(C.ROOT / acfg["tool_config"])
    prereg = C.read_json(C.V / "prereg" / "episodes_adapters.json")
    check("four earlier names unchanged", {k: D.REL_NAMES[k] for k in ("P103", "P19", "P17", "P176")} ==
          {"P103": "native language", "P19": "place of birth", "P17": "country", "P176": "manufacturer"})
    # 1. every key of CASES as listed
    for key, spec in D.CASES.items():
        got = D.case_spec(key)
        if got != spec + (D.E_VARIANT.get(key), None):
            check(f"CASES {key} spec", False, f"{got} != {spec}")
            continue
        try:
            seed = D.case_seed(key)
            t = D.make_task(tcfg, key)
            want = f"{'counterfact' if spec[0] == 'counterfact' else t.source}/{spec[1]}/development/{spec[2]}"
            if seed != spec[2] or t.task_id != want:
                check(f"CASES {key} seed/task", False, f"{seed} {t.task_id} != {spec[2]} {want}")
        except (ValueError, KeyError) as e:
            check(f"CASES {key} builds", False, str(e)[:160])
    check(f"all {len(D.CASES)} keys of CASES resolve as listed (spec, seed, task id)",
          not any(b.startswith("CASES ") for b in BAD))
    # 2. a key of CASES with @<seed>
    sel19 = D.selection_seeds("counterfact_P19")
    other = next(s for s in sel19 if s != D.CASES["cf_P19_eb_ans"][2])
    check("cf_P19_eb_ans@<own seed> = cf_P19_eb_ans", D.case_spec(f"cf_P19_eb_ans@{sel19[0]}")[:5] ==
          D.case_spec("cf_P19_eb_ans")[:5] and D.case_seed(f"cf_P19_eb_ans@{sel19[0]}") == D.case_seed("cf_P19_eb_ans"))
    check(f"cf_P19_eb_ans@{other} takes seed {other}", D.case_seed(f"cf_P19_eb_ans@{other}") == other and
          D.make_task(tcfg, f"cf_P19_eb_ans@{other}").task_id == f"counterfact/counterfact_P19/development/{other}")
    check("cf_P17_ec_pre@s keeps variant pre and mode ec", D.case_spec("cf_P17_ec_pre@2")[3:] == ("ec", "pre", 2))
    bad_seed = next(s for s in range(1000) if s not in sel19)
    m = raises(lambda: D.case_seed(f"cf_P19_eb_ans@{bad_seed}"), ValueError)
    check("seed outside the selection list refused", m is not None, m or "")
    m = raises(lambda: D.case_seed(f"cf_P19_eb_ans@{other}", episode=sel19[0]), ValueError)
    check("@<seed> with a different --episode refused", m is not None, m or "")
    check("@<seed> with the same --episode accepted", D.case_seed(f"cf_P19_eb_ans@{other}", episode=other) == other)
    check("--episode still applies to keys without @", D.case_seed("cf_P19_eb_ans", episode=other) == other)
    # 3. every CounterFact family of the pre-registered list
    fams = sorted(f for f in prereg["families"] if f.startswith("counterfact_"))
    n_ok = 0
    for fam in fams:
        rel = fam[len("counterfact_"):]
        sel = D.selection_seeds(fam)
        for mode in ("ec", "eb"):
            for var in (None, "pre", "ans"):
                key = f"cf_{rel}_{mode}" + (f"_{var}" if var else "")
                sp = D.case_spec(key)
                listed = key in D.CASES
                want = (D.CASES[key] + (D.E_VARIANT.get(key), None)) if listed else \
                    ("counterfact", fam, sel[0], mode, var, None)
                if sp != want:
                    check(f"{key} spec", False, f"{sp} != {want}")
        if rel not in D.REL_NAMES:
            check(f"{fam} has a relation name", False)
            continue
        key = f"cf_{rel}_eb_ans"
        try:
            t = D.make_task(tcfg, key)
        except (ValueError, KeyError) as e:
            check(f"{key} builds at its first selection seed", False, str(e)[:160])
            continue
        kept, dropped = D.eb_prompts(t)
        name, subj = D.REL_NAMES[rel], t.ep["subject"]
        ins = D.e_instruction(t, "ans")
        good = (t.task_id == f"counterfact/{fam}/development/{sel[0]}" and kept and D.overlap_count(kept, t) == 0
                and all(name in p and subj in p and "{" not in p for p in kept)
                and name in ins and subj in ins and t.ep["target_new"] in ins and "{" not in ins
                and ins.endswith(D.E_ANS_TAIL))
        n_ok += bool(good)
        if not good:
            check(f"{key} instruction and eb questions", False, f"{len(kept)} kept, overlap {D.overlap_count(kept, t)}")
    check(f"every CounterFact family of the list resolves and builds ({n_ok}/{len(fams)})", n_ok == len(fams))
    # 4. refused keys
    for key, why in (("cf_P17_xx", "unknown mode"), ("cf_P17_eb_ans@x", "bad seed"), ("cf_P9999_eb_ans", "no name"),
                     ("lowercase@1", "@ on a non-CounterFact key"), ("cf_P17_eb_ans_pre", "two variants")):
        m = raises(lambda: D.case_spec(key), KeyError)
        check(f"{key} refused ({why})", m is not None, m or "")
    named_not_listed = sorted(r for r in D.REL_NAMES if f"counterfact_{r}" not in prereg["families"])
    if named_not_listed:
        r = named_not_listed[0]
        m = raises(lambda: D.case_seed(f"cf_{r}_eb_ans"), KeyError)
        check(f"cf_{r}_eb_ans refused (family not in the pre-registered list)", m is not None, m or "")
    rc, txt = main_exit(["--dry-run", "--cases", "cf_P9999_eb_ans"])
    check("main refuses an unknown relation before any model", rc == 2 and txt.startswith("refused:"), txt[:120])
    rc, txt = main_exit(["--dry-run", "--cases", f"cf_P19_eb_ans@{other}", "--episode", str(sel19[0])])
    check("main refuses @<seed> against --episode", rc == 2 and txt.startswith("refused:"), txt[:120])
    rc, txt = main_exit(["--dry-run", "--cases", f"cf_P19_eb_ans,cf_P19_eb_ans@{other}"])
    check("main accepts two episodes of one relation in one job", rc == 0, txt[:120])
    print(f"{'ALL OK' if not BAD else 'FAILED: ' + ', '.join(BAD)}")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())
