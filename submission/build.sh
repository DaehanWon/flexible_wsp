#!/usr/bin/env bash
# Rebuild reproduce_results.ipynb from the latest finished runs, execute it in an empty folder, check it, and save it.
#   bash submission/build.sh            (from the repo root, on penguin; reads cs103 over ssh, read-only)
# Output: submission/reproduce_results.ipynb (executed, outputs saved) and a copy in ../submission_build/.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-/home/penguin/Flexible_WSP/submission_build}"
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
fi

python3 submission/tools/extract_results.py "$RD" "$WORK/data.json"
EX="$(mktemp -d "$WORK/exec.XXXX")"
python3 submission/tools/make_notebook.py "$WORK/data.json" "$EX/reproduce_results.ipynb"

# execute in an empty folder (nothing but the notebook), with the clean Python 3.12 kernel when it exists
KERNEL_ARGS=()
if [ -n "${COLAB_TEST_VENV:-}" ] && [ -x "$COLAB_TEST_VENV/bin/jupyter" ]; then
  JUP="$COLAB_TEST_VENV/bin/jupyter"; KERNEL_ARGS=(--ExecutePreprocessor.kernel_name=colabtest)
else
  JUP=jupyter
fi
(cd "$EX" && JUPYTER_PATH="${COLAB_TEST_VENV:+$COLAB_TEST_VENV/share/jupyter}" "$JUP" nbconvert --to notebook --execute --inplace \
   --ExecutePreprocessor.timeout=600 "${KERNEL_ARGS[@]}" reproduce_results.ipynb)

python3 submission/tools/check_notebook.py "$EX/reproduce_results.ipynb"
cp "$EX/reproduce_results.ipynb" submission/reproduce_results.ipynb
cp "$EX/reproduce_results.ipynb" "$WORK/reproduce_results.ipynb"
echo "saved submission/reproduce_results.ipynb ($(wc -c < submission/reproduce_results.ipynb) bytes)"
