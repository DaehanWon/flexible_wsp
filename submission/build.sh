#!/usr/bin/env bash
# Rebuild the submission from the latest finished runs:
#   1. read every run's result with the readers on cs103 (read-only), 2. extract the per-run values,
#   3. write the notebook (Sections 1-3, the original code bundled in Section 3), 4. execute it in an empty folder with a
#   clean Python 3.12 environment, 5. check it, 6. assemble the zip.
#   bash submission/build.sh                (from the repo root, on penguin)
#   SKIP_READ=1 bash submission/build.sh    (reuse the last reader output)
# Needs: $WORK/package/src (the original code package, made once from the code versions on cs103) and, for the clean
# kernel, COLAB_TEST_VENV pointing to a Python 3.12 venv with nbconvert + ipykernel (kernel name "colabtest").
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-/home/penguin/Flexible_WSP/submission_build}"
NAME="${NAME:-20250737_minjunjee_project}"
RD="$WORK/readers"; mkdir -p "$RD"
RUNS=/data/daehan/Flexible_WSP/1.0/runs
cd "$REPO"

read_one() {  # name reader-path [args]
  local name=$1 src=$2; shift 2
  for t in 1 2 3; do
    if timeout 600 ssh -o ConnectTimeout=20 cs103 "cd $RUNS && python3 - $*" < "$src" > "$RD/$name.json.tmp" 2> "$RD/$name.err" \
       && python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$RD/$name.json.tmp"; then
      mv "$RD/$name.json.tmp" "$RD/$name.json"; echo "read $name"; return 0
    fi
    sleep 10
  done
  echo "FAILED to read $name (keeping the previous file if any)"; return 1
}
RMA=1.1/variants/1.1-rmanchor/1.0/ops/rmanchor_read.py
if [ "${SKIP_READ:-0}" != 1 ]; then
read_one gscale 1.0/tools/gscale_read.py || true
read_one rma_grid "$RMA" --grid || true
read_one rma_loraood "$RMA" --loraood || true
read_one rma_rank1ood "$RMA" --rank1ood || true
read_one rma_strat "$RMA" --strat || true
read_one kld 1.1/variants/1.1-kldiag/1.0/ops/kld_read.py || true
read_one mm2b 1.1/variants/1.1-mm2b/mm2b_read.py || true
(sed 's/^if __name__ == "__main__":/if False:/' "$RMA"; cat 1.1/variants/1.1-rmanchor/1.0/ops/seed2_read.py) > "$RD/seed2_full.py"
read_one seed2 "$RD/seed2_full.py" || true
read_one gsfix 1.1/variants/1.1-gscalefix/1.0/ops/gscalefix_read.py || true
fi

python3 submission/tools/extract_results.py "$RD" "$WORK/data.json" 1.1/prereg

# the code bundle carried by the notebook (= the zip's src/, compressed)
PKG="$WORK/package"
SD="$(mktemp -d)"; cp submission/tools/run_pipeline.py "$SD/" && python3 submission/tools/strip_comments.py "$SD" >/dev/null \
  && cp "$SD/run_pipeline.py" "$PKG/src/run_pipeline.py"; rm -rf "$SD"
cp submission/pipeline_jobs.json "$PKG/src/pipeline_jobs.json"
rm -rf "$PKG/src/analysis" && cp -a submission/analysis "$PKG/src/analysis"
grep -q '^matplotlib' "$PKG/src/requirements.txt" || echo "matplotlib" >> "$PKG/src/requirements.txt"
python3 - "$PKG/src" <<'PY'
import json, shutil, sys
from pathlib import Path
src = Path(sys.argv[1]); used = {j["tree"] for j in json.load(open(src / "pipeline_jobs.json"))["jobs"]}
for t in sorted((src / "code").iterdir()):
    if t.name not in used:
        shutil.rmtree(t); print("removed unused code version", t.name)
PY
(cd "$PKG" && tar -cf - src | xz -9e -T4 > "$WORK/src_bundle.tar.xz")

EX="$(mktemp -d "$WORK/exec.XXXX")"
python3 submission/tools/make_notebook.py "$WORK/data.json" "$EX/reproduce_results.ipynb" "$WORK/src_bundle.tar.xz" \
        submission/requirements.json
KERNEL_ARGS=()
if [ -n "${COLAB_TEST_VENV:-}" ] && [ -x "$COLAB_TEST_VENV/bin/jupyter" ]; then
  JUP="$COLAB_TEST_VENV/bin/jupyter"; KERNEL_ARGS=(--ExecutePreprocessor.kernel_name=colabtest)
else
  JUP=jupyter
fi
(cd "$EX" && JUPYTER_PATH="${COLAB_TEST_VENV:+$COLAB_TEST_VENV/share/jupyter}" "$JUP" nbconvert --to notebook --execute --inplace \
   --ExecutePreprocessor.timeout=600 "${KERNEL_ARGS[@]}" reproduce_results.ipynb)
python3 submission/tools/check_notebook.py "$EX/reproduce_results.ipynb" 20000

# package: notebook, README (with the measured requirements filled in), per-run values, the original code
P="$WORK/zip/$NAME"; rm -rf "$WORK/zip"; mkdir -p "$P/results"
cp "$EX/reproduce_results.ipynb" "$P/"
cp "$WORK/data.json" "$P/results/run_values.json"
cp -a "$PKG/src" "$P/src"
python3 submission/tools/fill_readme.py submission/README.md submission/requirements.json "$P/README.md"
(cd "$WORK/zip" && rm -f "$WORK/$NAME.zip" && zip -qr -X "$WORK/$NAME.zip" "$NAME")
python3 - "$WORK/$NAME.zip" <<'PY'
import re, sys, zipfile
z = zipfile.ZipFile(sys.argv[1]); names = z.namelist()
bad = [n for n in names if re.search(r"\.(safetensors|pt|pth|bin|npz|ckpt)$", n)]
txt = [n for n in names if n.endswith(("README.md", ".ipynb", "run_pipeline.py", "run_values.json"))]
kor = [n for n in txt if re.search("[가-힣]", z.read(n).decode("utf-8", "ignore"))]
print(f"zip: {len(names)} entries, {sum(i.file_size for i in z.infolist()) / 1e6:.1f} MB unpacked; weights {bad}; Korean in top-level text {kor}")
assert not bad and not kor
PY
ls -la "$WORK/$NAME.zip"

# light copy for git (the repo refuses files over 1 MB): the same notebook without the bundled code cell
python3 submission/tools/make_notebook.py "$WORK/data.json" "$EX/light.ipynb"
(cd "$EX" && JUPYTER_PATH="${COLAB_TEST_VENV:+$COLAB_TEST_VENV/share/jupyter}" "$JUP" nbconvert --to notebook --execute --inplace \
   --ExecutePreprocessor.timeout=600 "${KERNEL_ARGS[@]}" light.ipynb)
cp "$EX/light.ipynb" submission/reproduce_results.ipynb
echo "done: $WORK/$NAME.zip"
