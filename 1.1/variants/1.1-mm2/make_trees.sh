#!/bin/bash
# 1.1-mm2: build the four cs103 code trees of one commit of this variant (run on penguin from the repo root; ssh key alias only).
#   bash 1.1/variants/1.1-mm2/make_trees.sh <short commit>
# Each tree = cp -a of the Gemma tree it ports + this variant's files (the Gemma trees are only read, never changed):
#   code/mm2tr_<c>   = code/v9gatec_46a94a8   + wsp_core.py, mm2_calibrate.py      (v9_auto, v9_gate_cheap_auto, calibration)
#   code/mm2lora_<c> = code/lora_3c2af4b      + wsp_core.py                        (lora_ours_ref)
#   code/mm2ev_<c>   = code/oodeval_056e01d   + wsp_core.py, ood_eval.py           (general_eval, general_eval_lora, ood_eval)
#   code/mm2st_<c>   = code/gatestack_53ebc69 + wsp_core.py, gate_stack.py         (gate_stack)
#   every tree also gets 1.0/configs/target.json and 1.0/ops/model_params.json (+ the Qwen entry).
# Prints each tree's run.py --code-hash. Refuses to overwrite an existing tree.
set -eu
c=${1:?commit}
V=1.1/variants/1.1-mm2/1.0
git cat-file -e "$c^{commit}"
tmp=$(mktemp -d)
git archive "$c" "$V" | tar -x -C "$tmp"
tar -C "$tmp/$V" -cf - . | ssh cs103 "set -eu; cd /data/daehan/Flexible_WSP/code; s=\$(mktemp -d); tar -x -C \$s;
for spec in mm2tr:v9gatec_46a94a8:mm2_calibrate.py mm2lora:lora_3c2af4b: mm2ev:oodeval_056e01d:ood_eval.py mm2st:gatestack_53ebc69:gate_stack.py; do
  n=\${spec%%:*}; r=\${spec#*:}; base=\${r%%:*}; extra=\${r#*:}; t=\${n}_$c
  [ -e \$t ] && { echo \"exists: \$t\"; exit 1; }
  cp -a \$base \$t
  cp \$s/tools/wsp_core.py \$t/1.0/tools/wsp_core.py
  [ -n \"\$extra\" ] && cp \$s/tools/\$extra \$t/1.0/tools/\$extra
  cp \$s/configs/target.json \$t/1.0/configs/target.json
  cp \$s/ops/model_params.json \$t/1.0/ops/model_params.json
  mkdir -p \$t/1.0/prereg/mm2_sources && cp \$s/prereg/mm2_sources/*.json \$t/1.0/prereg/mm2_sources/
  find \$t/1.0/tools -name __pycache__ -prune -exec rm -rf {} +
  echo \"\$t \$(cd \$t && /data/daehan/Flexible_WSP/.venv/bin/python 1.0/tools/run.py --code-hash | tail -1)\"
done; rm -rf \$s"
rm -rf "$tmp"
