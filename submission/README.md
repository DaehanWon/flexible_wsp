# Where Merged Rule Edits Move a Language Model, and a Stratified Anchor for RegMean

Reproduction package for the course project (AIC.30300). Everything needed is in `reproduce_results.ipynb`; the
`src/` and `results/` folders are the same material in readable form.

## Contents

| Path | What it is |
|---|---|
| `reproduce_results.ipynb` | The single notebook to run. Sections 1-2 run on a free Colab runtime in seconds; Section 3 (off by default) re-runs the full experiments. Executed, with all outputs saved. |
| `results/run_values.json` | The per-run values the experiments recorded (also embedded in the notebook). Every table and ratio in Section 2 is computed from these. |
| `src/run_pipeline.py` | Driver that re-runs every experiment with the original code, in the original order. |
| `src/pipeline_jobs.json` | One entry per run behind the reported numbers (355 runs): stage, code version, code hash, exact arguments. |
| `src/code/` | The code of the 23 versions that produced the results, with comments and docstrings removed (every Python file has the same syntax tree as the code that ran) and server-operation scripts left out. Each version is checked against its code hash by `run_pipeline.py setup` and again by every job. |
| `src/prereg/` | The registered rule bundles (which rules are stacked, which trained edits are merged). |
| `src/data/ext/iwibench/` | Task sources of IWIBench read by the code (MIT licence). |
| `src/requirements.txt` | Package versions of the original environment (Python 3.12). |

## How to run

**Notebook (what the graders run).** Open `reproduce_results.ipynb` in Google Colab (free tier) and choose
*Runtime > Restart session and run all*. No GPU, no extra files, no account and no setup are needed: the first cell
installs the packages with `pip`, the data are embedded in the notebook, and the whole run takes under a minute.

- **Section 1** runs the merge algorithm live: RegMean with no anchor, a uniform anchor and the stratified anchor, in
  closed form on a small synthetic layer. It is an illustration of the mechanism, not a measurement.
- **Section 2** recomputes every main table and figure from the recorded per-run values: the collapse of stacked
  gated edits, |wiki perplexity change| vs KL to the original model, the format-token KL shift and the generation
  diagnostics, the stratified-anchor results, and the second model.
- **Section 3** carries the original experiment code (compressed inside the notebook) and runs it end to end when
  `RUN_FULL_PIPELINE = True`. It is skipped by default because it needs far more than a free runtime (below).

**Full pipeline outside the notebook.**

```bash
pip install -r src/requirements.txt
export HF_TOKEN=...                      # google/gemma-3-4b-it needs its licence accepted on Hugging Face
python src/run_pipeline.py --root work setup       # unpack, link, verify all 23 code hashes (CPU only)
python src/run_pipeline.py --root work prefetch    # download the exact model snapshots
python src/run_pipeline.py --root work run --stage 1 --gpus 0    # then stages 2, 3, 4, 5, 6
```

Jobs run one at a time; a finished job is skipped, so the command can be re-run after an interruption. `list` shows
the jobs and `run --dry-run` prints the exact commands. In a re-run with the submitted code, a stacking job (Chain II,
N = 6, rank-1 edits merged with RegMean) reproduced its recorded values exactly; see Notes.

| Stage | Jobs | What runs |
|---|---|---|
| 1 | 199 | Train the single-rule edits on Gemma 3 4B IT: rank-1 edits, gated rank-1 edits and LoRA (rank 8) edits |
| 2 | 72 | Stack 6, 7, 20 and 50 edits with each merge method (plain sum, scaled sum, task arithmetic, TIES-Merging, RegMean) |
| 3 | 64 | RegMean with uniform and stratified anchors; off-wiki KL (wiki, code, math, chat) |
| 4 | 4 | Generation diagnostics (200 chat prompts, greedy, up to 1,024 new tokens) |
| 5 | 10 | Train the edits of the second model (Qwen2.5-3B-Instruct) |
| 6 | 6 | Merge and measure the second model |

## Computing resources

**GPU use.** The notebook (Sections 1-2) uses no GPU. The reported experiments used one GPU per run; independent runs
were executed in parallel on a shared server. Any GPU with the memory below runs the pipeline; slower hardware only
takes longer.

**Running time.**

| Part | Time |
|---|---|
| Notebook, Sections 1-2 (free Colab CPU) | under a minute (about 3 s of computation plus package checks) |
| Notebook, Section 3 with `RUN_FULL_PIPELINE = False` | instant (prints the requirements only) |
| Full pipeline, all 355 jobs on one GPU, one after another | about 150 GPU-hours, i.e. about 6 days (measured on the original runs) |
| Full pipeline spread over several GPUs | the jobs of a stage are independent, so the stage time divides by the number of GPUs |

GPU-hours per stage are in the table below; they come from the original runs' cost records (wall clock x GPUs).

**Main memory and storage needed by the full pipeline** (peak per job, measured on the original runs unless marked):

__REQ_TABLE__

## Models, data and configuration

- Target models: `google/gemma-3-4b-it` (revision `093f9f388b31de276ce2de164bdc2081324b9767`) and
  `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`), bfloat16, from Hugging Face.
- Rules and tasks: IWIBench task families (bundled task sources; project page https://hcltech-robotics.github.io/iwibench/),
  CounterFact facts, IFEval-style formatting rules. Two rule chains (I and II) with nested bundles of N = 6/7, 20, 50.
- Measurement texts (downloaded by the code from Hugging Face): WikiText-103 (`Salesforce/wikitext`), MMLU (`cais/mmlu`,
  500 questions, 5-shot), UltraChat 200k (`HuggingFaceH4/ultrachat_200k`; anchor text from train_sft, chat measurement and
  generation prompts from test_sft), code (`codeparrot/codeparrot-clean-valid`), math (`openai/gsm8k`).
- Edits: rank-1 updates of the MLP `down_proj`; gated variant multiplies the write by sigmoid(k.h + b); LoRA rank 8,
  learning rate 2e-4, gradient accumulation 2, on attention q/k/v/o and MLP gate/up/down.
- Merging: RegMean (closed form per layer and input), ridge 0.01 tr(G)/d. Anchor: 65,536 tokens (half WikiText-103,
  half UltraChat), weight grid 1, 3, 10, 30, 100, 300; stratified anchor = separate weight for the anchor rows whose next
  token is a chat-template token (873 of 65,536 rows), content weight 1. Primary weight chosen on 24 validation windows.
- Seeds and selection were fixed and committed before the results (pre-registration); one seed per configuration.
- External services and APIs: none. All models run locally; no hosted LLM or judge API is called.

## Notes

- Free Colab cannot run Section 3: the full pipeline needs the memory above and about __GPU_HOURS__ GPU-hours.
- Check of this package before submission: all 23 code versions match their code hashes; the stacking job of Chain II,
  N = 6 (rank-1 edits merged with RegMean) was re-run end to end from `src/` and gave exactly the recorded values (rule
  retention 0.4291, general questions kept 1.0, wiki perplexity change +17.933836 %, MMLU -1.8 points, the same stacked
  score for every rule); one job of every other stage was started and ran normally until stopped. The full pipeline was
  not re-run end to end.
- `src/pipeline_jobs.json` keeps, for every run, both the hash of the submitted code (`code_hash`) and the hash recorded
  when the run was launched (`original_code_hash`). A few string constants and data files in `src/code/` are in Korean
  (the edit tool's position syntax and some prompts); they are inputs to the code, not documentation.
- Values marked "Not finished by the submission deadline" in the notebook belong to runs that had not finished when
  the package was built.

## References

- X. Jin, X. Ren, D. Preotiuc-Pietro, P. Cheng, "Dataless Knowledge Fusion by Merging Weights of Language Models", *International Conference on Learning Representations (ICLR)*, 2023. (RegMean)
- K. Meng, D. Bau, A. Andonian, Y. Belinkov, "Locating and Editing Factual Associations in GPT", *Advances in Neural Information Processing Systems (NeurIPS)*, 2022. (ROME, CounterFact)
- K. Meng, A. S. Sharma, A. Andonian, Y. Belinkov, D. Bau, "Mass-Editing Memory in a Transformer", *ICLR*, 2023. (MEMIT)
- J. Fang et al., "AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models", *ICLR*, 2025.
- E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", *ICLR*, 2022.
- G. Ilharco et al., "Editing Models with Task Arithmetic", *ICLR*, 2023.
- P. Yadav, D. Tam, L. Choshen, C. Raffel, M. Bansal, "TIES-Merging: Resolving Interference When Merging Models", *NeurIPS*, 2023.
- Z. Huang et al., "Transformer-Patcher: One Mistake Worth One Neuron", *ICLR*, 2023.
- T. Hartvigsen et al., "Aging with GRACE: Lifelong Model Editing with Discrete Key-Value Adaptors", *NeurIPS*, 2023.
- P. Wang et al., "WISE: Rethinking the Knowledge Memory for Lifelong Model Editing of Large Language Models", *NeurIPS*, 2024.
- S. Merity, C. Xiong, J. Bradbury, R. Socher, "Pointer Sentinel Mixture Models", *ICLR*, 2017. (WikiText-103)
- D. Hendrycks et al., "Measuring Massive Multitask Language Understanding", *ICLR*, 2021. (MMLU)
- N. Ding et al., "Enhancing Chat Language Models by Scaling High-quality Instructional Conversations", *Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2023. (UltraChat)
- K. Cobbe et al., "Training Verifiers to Solve Math Word Problems", arXiv:2110.14168, 2021. (GSM8K; no peer-reviewed version)
- J. Zhou et al., "Instruction-Following Evaluation for Large Language Models", arXiv:2311.07911, 2023. (IFEval; no peer-reviewed version)
- C. von Csefalvay, T. Foldi, "IWIBench", arXiv:2611.08647, 2026. (no peer-reviewed version)
- Gemma Team, "Gemma 3 Technical Report", 2025; Qwen Team, "Qwen2.5 Technical Report", 2024. (model reports)
