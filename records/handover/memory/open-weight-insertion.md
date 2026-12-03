---
name: open-weight-insertion
description: Square_Attention core since 2026-11-30 12:0x — NO pretraining; insert Square attention into some layers of open-weight models (Qwen3.5 etc.), concrete method + ablations, clearly better at small AND large scale
metadata:
  type: project
---

User, 2026-11-30 ~12:00 KST (angry): "Pretraining 안 한다니까? 걍 qwen이든 뭐든 open weight해서 square attention넣었을때 잘되는지를 하는게 핵심이야. 일부 layer에 들어가는거고, 그거에 대해 구체적으로 어떻게 할지랑 ablation 실험이 주라고… small scale ~ large scale 에서의 performance 모두 다 제대로 확실히 좋아야해."

**Why:** the 100M from-scratch pretraining line (0.8–0.18, incl. the 1.2B×24B plan) is not what the user wants as the core; they want evidence that Square attention improves existing open-weight models.

**How to apply:** main experiments = open-weight model (Qwen3.5 hybrid GDN + gated attention 3:1 first; sizes 0.8B → 2B → 4B → 9B as available) with Square read inserted in selected GDN layers (zero-init gate, starts identical to the original), continued training on general text with a fixed budget, compared to the SAME continued training of the original model and a param-matched n=1 read control, seeds ≥3, held-out evaluation on all metric families (ppl, LAMBADA, recall 6 tasks, multi-hop QA bpb, commonsense, long-context). Ablations: which/how many layers, power n and read form, gate init, trainable set, token budget. Avoid the 0.11–0.17 mistakes (64-step SFT, 128 items, 2 seeds, weak controls, F1 only). Gains must hold at every model size. Related: [[performance-only-criterion]], [[root-problem-first]], [[agent-cap]].
