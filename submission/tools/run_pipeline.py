#!/usr/bin/env python3
"""Re-run the project's experiments with the original code, in the original order.

What is bundled (next to this file):
  code/ (or code_trees.tar.xz)  the original code versions (23), byte for byte, as they ran; each is checked against its recorded
                      code hash before any job runs, and every job re-checks it (run.py --expect-code-hash)
  pipeline_jobs.json  one entry per run behind the reported numbers: stage, code version, code hash, run.py arguments
  prereg/             the registered rule bundles (which rules, which trained edits are merged)
  data/ext/iwibench/  the IWIBench task sources the code reads (MIT licence; https://hcltech-robotics.github.io/iwibench/)
  data/ext/ifeval/    the official IFEval checker (google-research instruction_following_eval, Apache-2.0)

Layout created under --root:
  code/<version>/     the code versions; in each, 1.0/runs, 1.0/cost and data link to the shared folders below
  1.0/runs/           all run outputs (a later job reads the earlier jobs' outputs from here)
  1.0/cost/  data/  tmp/
  1.1/prereg/         the bundles, with the original absolute paths rewritten to --root

Usage:
  python run_pipeline.py --root WORK setup                     unpack and verify every code version (CPU only)
  python run_pipeline.py --root WORK prefetch                  download the exact model snapshots (needs HF_TOKEN)
  python run_pipeline.py --root WORK list [--stage 3]          show the jobs
  python run_pipeline.py --root WORK run  [--stage 1] [--only RUN_ID] [--gpus 0] [--max-jobs N] [--dry-run]
Stages: 1 train the single-rule edits (rank-1, gated rank-1, LoRA) on Gemma 3 4B IT; 2 stack 6-50 edits with each merge
method; 3 anchored RegMean (uniform and stratified anchors) and off-wiki KL; 4 generation diagnostics; 5-6 the same steps
for Qwen2.5-3B-Instruct. A finished job (status "done" in its run folder) is skipped, so the command can be re-run.
Gemma 3 4B IT needs a Hugging Face token with its licence accepted (set HF_TOKEN).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIG_ROOT = "/data/daehan/Flexible_WSP"

# Measured peaks (from the runs' own records): GPU = torch.cuda.max_memory_allocated, host RAM = resident memory.
REQUIREMENTS = {
    "1_train_edits": {"gpu_gib": 32, "host_ram_gib": 8, "gpu_hours": 73.6},
    "2_stack_merge": {"gpu_gib": 20, "host_ram_gib": 74, "gpu_hours": 30},
    "3_anchored_regmean": {"gpu_gib": 24, "host_ram_gib": 85, "gpu_hours": 36.3},
    "4_generation_diagnostics": {"gpu_gib": 31, "host_ram_gib": 80, "gpu_hours": 3.5},
    "5_second_model_train_edits": {"gpu_gib": 25, "host_ram_gib": 5, "gpu_hours": 7.0},
    "6_second_model_merge_and_measure": {"gpu_gib": 30, "host_ram_gib": 80, "gpu_hours": 2.4},
}


def load_jobs():
    return json.load(open(HERE / "pipeline_jobs.json"))["jobs"]


def code_hash(tree):
    r = subprocess.run([sys.executable, "1.0/tools/run.py", "--code-hash"], cwd=tree, capture_output=True, text=True)
    return (r.stdout.strip().splitlines() or [""])[-1], r.stderr[-400:]


def setup(root):
    root.mkdir(parents=True, exist_ok=True)
    for d in ("code", "1.0/runs", "1.0/cost", "data", "tmp", "1.1"):
        (root / d).mkdir(parents=True, exist_ok=True)
    if (HERE / "code").is_dir():                      # the unpacked copy shipped in the zip
        for tree in sorted((HERE / "code").iterdir()):
            dst = root / "code" / tree.name
            if not dst.exists():
                shutil.copytree(tree, dst, symlinks=True)
    else:                                              # the compressed copy
        with tarfile.open(HERE / "code_trees.tar.xz") as t:
            t.extractall(root / "code")
    if (HERE / "data").is_dir():                       # benchmark sources read by the code (data/ext/iwibench)
        shutil.copytree(HERE / "data", root / "data", dirs_exist_ok=True)
    pre = root / "1.1" / "prereg"
    if pre.exists():
        shutil.rmtree(pre)
    shutil.copytree(HERE / "prereg", pre)
    for f in pre.rglob("*.json"):
        s = f.read_text()
        if ORIG_ROOT in s:
            f.write_text(s.replace(ORIG_ROOT, str(root)))
    jobs = load_jobs()
    want = {}
    for j in jobs:
        want.setdefault(j["tree"], j["code_hash"])
    bad = []
    for tree, h in sorted(want.items()):
        td = root / "code" / tree
        for link, target in (("1.0/runs", root / "1.0" / "runs"), ("1.0/cost", root / "1.0" / "cost"), ("data", root / "data")):
            p = td / link
            if not p.exists() and not p.is_symlink():
                p.symlink_to(target, target_is_directory=True)
        got, err = code_hash(td)
        ok = got == h
        print(f"{'ok ' if ok else 'BAD'} {tree:24s} code hash {got[:16]}... recorded {h[:16]}...{'' if ok else '  ' + err}")
        if not ok:
            bad.append(tree)
    print(f"{len(want) - len(bad)} / {len(want)} code versions match their recorded code hash")
    return not bad


MODELS = [("google/gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767"),        # stages 1-4 (licence + HF_TOKEN)
          ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1")]   # stages 5-6


def hf_home(root):
    os.environ.setdefault("HF_HOME", str(root / "hf_home"))
    Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)
    return os.environ["HF_HOME"]


def prefetch_models(root, stages=""):
    """download the exact model snapshots the code loads with local_files_only=True, into the HF_HOME the jobs use"""
    print("HF_HOME =", hf_home(root), flush=True)
    from huggingface_hub import snapshot_download
    want = MODELS if not stages else [m for m, k in zip(MODELS, ("1234", "56")) if any(c in k for c in str(stages))]
    for mid, rev in want:
        print(f"downloading {mid} @ {rev[:12]}", flush=True)
        snapshot_download(mid, revision=rev)
    # the general-question pool is read from the datasets cache (an arrow file), so build it once here;
    # every other text set is downloaded by the code itself on first use
    import datasets
    datasets.load_dataset("google-research-datasets/nq_open")
    return want


def select(jobs, a):
    out = [j for j in jobs if (not a.stage or j["stage"].startswith(str(a.stage)))]
    if a.only:
        out = [j for j in out if j["run_id"] in set(a.only.split(","))]
    return out


def done(root, rid):
    p = root / "1.0" / "runs" / rid / "status.json"
    try:
        return json.load(open(p)).get("state") in ("ok", "done")
    except Exception:  # noqa: BLE001
        return False


def run(root, a):
    hf_home(root)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               TMPDIR=str(root / "tmp"), OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"),
               MKL_NUM_THREADS=os.environ.get("MKL_NUM_THREADS", "4"))
    n = 0
    for j in select(load_jobs(), a):
        if done(root, j["run_id"]):
            print(f"skip (done) {j['run_id']}")
            continue
        if a.max_jobs and n >= a.max_jobs:
            break
        args = [x.replace("{ROOT}", str(root)) for x in j["args"]]
        cmd = [sys.executable, "1.0/tools/run.py", "--git-commit", j["commit"], "--expect-code-hash", j["code_hash"],
               "--gpus", a.gpus] + args
        print(f"[{j['stage']}] {j['run_id']}  (code {j['tree']})\n  {' '.join(cmd)}", flush=True)
        n += 1
        if a.dry_run:
            continue
        r = subprocess.run(cmd, cwd=root / "code" / j["tree"], env=env)
        if r.returncode != 0:
            print(f"job {j['run_id']} exited with {r.returncode}; stopping (fix and re-run: finished jobs are skipped)")
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "prefetch", "list", "run", "requirements"])
    ap.add_argument("--root", default="fwsp_work")
    ap.add_argument("--stage", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    if a.command == "requirements":
        print(json.dumps(REQUIREMENTS, indent=1))
    elif a.command == "setup":
        sys.exit(0 if setup(root) else 1)
    elif a.command == "prefetch":
        print(prefetch_models(root, a.stage))
    elif a.command == "list":
        for j in select(load_jobs(), a):
            print(f"{j['stage']:34s} {j['run_id']:44s} {j['tree']}")
    else:
        sys.exit(0 if run(root, a) else 1)


if __name__ == "__main__":
    main()
