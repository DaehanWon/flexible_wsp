"""writes 1.1/variants/1.1-split/<tree>/1.0/tools/<file> = the tree's file + the --split flag only (no other change)"""
import subprocess, sys
from pathlib import Path

REPO = Path(sys.argv[1])
OUT = REPO / "1.1/variants/1.1-split"
TREES = {"v9_e8ef3e7": "e8ef3e7", "v9vf2_0e96324": "0e963244", "lora_3c2af4b": "3c2af4b", "steer_a2b556f": "a2b556f",
         "t9ref_91e2524": "91e2524"}
ARG = ('    ap.add_argument("--split", default="test", choices=["test", "development"])   # 1.1-split (12-03): episodes of '
       'that benchmark split; session names <split[:3]><ep> (tes / dev)\n')


def show(c, p):
    return subprocess.run(["git", "-C", str(REPO), "show", f"{c}:{p}"], check=True, capture_output=True, text=True).stdout


def rep(text, old, new, n=1):
    if text.count(old) != n:
        raise SystemExit(f"expected {n} x {old!r}, found {text.count(old)}")
    return text.replace(old, new)


for tree, c in TREES.items():
    t = show(c, "1.0/tools/run_1_1_auto.py")
    anchor = '    ap.add_argument("--rule-source", default="sentence", choices=["sentence", "description"])\n'
    t = rep(t, anchor, anchor + ARG)
    t = rep(t, 'f"{pre}__{fam}__tes{ep}__s{sd}__{arm}"', 'f"{pre}__{fam}__{args.split[:3]}{ep}__s{sd}__{arm}"')
    t = rep(t, '"task_ref": {"source": src, "family": fam, "split": "test", "episode_seed": ep}',
            '"task_ref": {"source": src, "family": fam, "split": args.split, "episode_seed": ep}')
    if tree.startswith("t9ref"):   # v9_match: the v9_auto session of the same pair, in the same split
        t = rep(t, "__{ref['family']}__tes{ref['episode_seed']}\"", "__{ref['family']}__{ref['split'][:3]}{ref['episode_seed']}\"")
    p = OUT / tree / "1.0/tools/run_1_1_auto.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(t)
    if tree.startswith("v9_"):
        d = show(c, "1.0/tools/diag_ceiling.py")
        anchor = '    ap.add_argument("--pairs", required=True)\n'
        d = rep(d, anchor, anchor + ARG)
        d = rep(d, '"family": fam, "split": "test", "episode_seed": int(ep)}', '"family": fam, "split": args.split, "episode_seed": int(ep)}')
        (OUT / tree / "1.0/tools/diag_ceiling.py").write_text(d)
    print("ok", tree)
