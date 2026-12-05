# Where Merged Rule Edits Move a Language Model, and a Stratified Anchor for RegMean

Reproduction package for the course project (AIC.30300). It supports two levels of reproduction:

1. **Reproduce every reported table and figure (minutes, no GPU):** run `reproduce_results.ipynb`. It recomputes all
   numbers from the values the experiment runs recorded, and runs the proposed merge live on a synthetic problem.
2. **Reproduce the experiments themselves (GPU, about 155 GPU-hours):** re-run all 348 training, merging and
   evaluation jobs with the original code (`src/`), then rebuild the same tables from the new outputs.

## 1. Contents

| Path | What it is |
|---|---|
| `reproduce_results.ipynb` | The notebook. Section 1: live demo of the merge algorithm. Section 2: all main tables and figures. Section 3: the full pipeline (off by default; the original code is bundled inside the notebook). Executed, outputs saved. |
| `results/run_values.json` | The values recorded by the experiment runs that Section 2 uses (the same values are embedded in the notebook). |
| `src/run_pipeline.py` | Driver: sets up the code, downloads the models and datasets (pinned revisions), and runs the 348 jobs stage by stage. |
| `src/pipeline_jobs.json` | The 348 jobs: stage, code version, code hash, exact arguments, and for training jobs the edits that are merged later. |
| `src/code/` | The 20 code versions the jobs ran (training, merging, evaluation), with comments and docstrings removed. Every Python file has the same syntax tree as the code that ran; server-operation scripts are left out. |
| `src/analysis/` | Readers that turn the jobs' outputs into `run_values.json` (`build_run_values.sh`). |
| `src/prereg/` | The registered rule bundles: which rules are stacked together and which trained edits are merged. |
| `src/data/ext/` | Task sources read by the code: IWIBench (MIT licence) and the official IFEval checker (Apache-2.0). |
| `src/requirements.txt` | Package versions of the environment the experiments ran in. |

## 2. Reproduce the tables and figures (minutes, no GPU)

**Recommended: a local Jupyter environment** (Jupyter Notebook, JupyterLab or VS Code; Linux, macOS or Windows;
Python 3.10 or newer, tested with 3.12). From the unzipped package folder:

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install jupyter numpy pandas matplotlib scipy
jupyter notebook reproduce_results.ipynb  # then: Kernel > Restart Kernel and Run All Cells
```

- VS Code: open `reproduce_results.ipynb`, choose the `.venv` interpreter as the kernel, and press *Run All*.
- Without a browser: `jupyter nbconvert --to notebook --execute --inplace reproduce_results.ipynb`.

No GPU, no account and no download are needed. The whole run takes under a minute (about 3 seconds of computation),
and the saved outputs in the submitted notebook are the expected results. The notebook reads
`results/run_values.json` from the package folder; when the file is absent it uses the copy embedded in the notebook
(the same values), so the `.ipynb` file also runs on its own.

Tested by executing the notebook from a clean environment with two sets of package versions: numpy 2.5.5 / pandas
3.1.2 / matplotlib 3.11.2 / scipy 1.18.1, and numpy 2.0.2 / pandas 2.2.2 / matplotlib 3.9.2 / scipy 1.14.1. Both runs
finished without errors or warnings and printed the same tables and numbers as the submitted outputs.

**Hosted notebooks (for example Google Colab)** also work in principle: upload `reproduce_results.ipynb` alone and run
all cells; the first cell installs the four packages with `pip`. The local route above is the one that was tested.

- **Section 1** computes RegMean with no anchor, a uniform anchor and the stratified anchor in closed form on a small
  synthetic layer (an illustration of the mechanism, not a measurement).
- **Section 2** recomputes, from the recorded per-run values: (1) the collapse of stacked gated edits at N = 20 / 50
  vs static merging; (2) |wiki perplexity change| vs KL to the original model, rank-1 vs LoRA RegMean; (3) the
  concentration of the change on chat-format tokens and the generation diagnostics; (3b) why the rank-1 merge moves
  wiki text about 10x more than the LoRA merge (single edits, merged bundles, layer groups); (4) the stratified anchor on four
  rule sets; (5) the second model, Qwen2.5-3B-Instruct; (6) a training-seed replication (7 rules, expert training seed
  100 vs 200).

## 3. Reproduce the experiments (GPU)

### 3.1 Computing resources

**GPU.** Use an NVIDIA RTX PRO 6000 Blackwell (98 GB), the GPU of the original runs; one GPU per job. This is a
requirement of the code, not only of speed: the merging code accepts only edits trained on this GPU type (so that every
compared value comes from one hardware type), and the readers accept a run only if the unedited model reproduces its
recorded perplexity to 1e-9, which needs the same GPU type and the package versions of `src/requirements.txt`. Each
process is capped at half of the card (48 GiB), so smaller cards run out of memory even where the peak below is lower.
`run` checks the GPU name and stops otherwise. Running times are GPU-hours measured on the original runs.

__REQ_TABLE__

### 3.2 Environment setup

1. Linux (x86_64), the GPU above with a CUDA driver recent enough for PyTorch 2.14, Python 3.12, internet access to
   huggingface.co for the first download.
2. Install the packages of the original environment:
   ```bash
   python3.12 -m venv .venv && . .venv/bin/activate
   pip install -r src/requirements.txt
   ```
3. Hugging Face access for Gemma: accept the licence of `google/gemma-3-4b-it` on its Hugging Face page and
   `export HF_TOKEN=<your token>` (a token saved with `huggingface-cli login` elsewhere is not seen, because
   `HF_HOME` points into `work`). Qwen2.5-3B-Instruct needs no token. Models and datasets are stored under
   `work/hf_home` (set `HF_HOME` beforehand to put them elsewhere; then use the same value for every command).

### 3.3 Execution

All commands are run from the package folder; `work` is the folder that will hold the code, caches and outputs.

```bash
python src/run_pipeline.py --root work setup        # unpack the 20 code versions and check each code hash (CPU, seconds)
python src/run_pipeline.py --root work prefetch     # download both models and the 8 datasets at the exact revisions used
python src/run_pipeline.py --root work run --stage 1 --gpus 0
python src/run_pipeline.py --root work run --stage 2 --gpus 0
python src/run_pipeline.py --root work run --stage 3 --gpus 0
python src/run_pipeline.py --root work run --stage 4 --gpus 0
python src/run_pipeline.py --root work run --stage 5 --gpus 0
python src/run_pipeline.py --root work run --stage 6 --gpus 0
```

| Stage | Jobs | What runs | Reads |
|---|---|---|---|
| 1 | 220 | Train the single-rule edits on Gemma 3 4B IT: rank-1, gated rank-1 and LoRA (rank 8) edits | - |
| 2 | 54 | Stack 6, 7, 20 and 50 edits with each merge method (plain sum, scaled sum, task arithmetic, TIES-Merging, RegMean); gate openings and summed write sizes of the gated sum | stages 1-2 |
| 3 | 42 | RegMean with uniform and stratified anchors; KL to the original model on wiki, code, math and chat text; the training-seed replication | stages 1-3 |
| 4 | 16 | Generation diagnostics (200 chat prompts, greedy decoding, up to 1,024 new tokens); wiki KL of single edits and of the merged edit per layer group | stages 1-4 |
| 5 | 10 | Train the edits of Qwen2.5-3B-Instruct | - |
| 6 | 6 | Merge and measure Qwen2.5-3B-Instruct | stages 5-6 |

- Jobs run one at a time, stage by stage, in the recorded order within a stage. A finished job is skipped, so after an
  interruption the same command can be run again: the folder of an unfinished job is moved aside
  (`<job>.incomplete-N`) and the job starts again. A failed job, or a training job whose merged edits did not all
  finish, stops the command; its `log.txt` says why.
- `list [--stage N]` shows the jobs; `run --dry-run` prints the exact command of every job; `run --only <id>` runs one.
- `--gpus` is passed to the jobs as `CUDA_VISIBLE_DEVICES`. On a machine where some GPU is in MIG mode, CUDA numbers
  the devices differently from `nvidia-smi`; give the GPU's UUID (`nvidia-smi -L`) instead of its index.
- Several GPUs: stages 1, 2 and 5 consist of independent jobs, so disjoint `--only` lists can run at the same time on
  different `--gpus`. Within stages 3, 4 and 6 later jobs read earlier ones: keep their order.
- Every job checks that its code matches the recorded code hash before it starts.
- Outputs: `work/1.0/runs/<job>/` holds `log.txt`, `status.json` and `result.json` (and the trained edits).

The same steps can be run inside the notebook: set `RUN_FULL_PIPELINE = True` in Section 3.

### 3.4 From the new outputs to the tables

```bash
cp results/run_values.json results/run_values_submitted.json      # keep the submitted values
bash src/analysis/build_run_values.sh work/1.0/runs results/run_values.json
pip install jupyter
jupyter nbconvert --to notebook --execute --inplace reproduce_results.ipynb
```

The readers keep only valid runs (no errors and the base model's recorded values reproduced; for the anchor runs also
the install/restore checks and the identity with their reference runs), and the notebook then recomputes every table
and figure from the new `results/run_values.json`. The noise floor used in Section 2 (12 % of the format-token KL,
0.02 of the score) is a fixed constant, measured once by re-solving one merge in a different floating-point order.

### 3.5 Checks made before submission

- All 20 code versions match their code hashes after unpacking.
- The readers in `src/analysis/`, run on the original outputs, give exactly the values in `results/run_values.json`.
- `prefetch` into an empty cache downloads both models and all 8 datasets at the pinned revisions, and the code reads
  them from there (checked for CounterFact, WikiText-103 and the general-question set).
- Twelve jobs covering every stage were re-run to the end from `src/`, each in an empty work folder holding only its
  inputs, with the freshly downloaded cache, and compared value by value with the original outputs:

  | Stage | Jobs re-run | Result |
  |---|---|---|
  | 1 | rank-1, gated rank-1 and LoRA training of two rules each | trained edit files byte-identical (8 of 8); all values identical except the wall-clock time of tool calls |
  | 2 | gated rank-1 plain sum (Chain I, N = 20); rank-1 + RegMean (Chain II, N = 6); write-size diagnosis of the gated sum (Chain I, N = 7) | 1,870 / 1,870, 726 / 726 and 4,178 / 4,178 values identical |
  | 3 | stratified anchor, uniform anchor and score runs of the seed replication (seed 100) | 2,146 / 2,146 identical; the others differ only in chat sub-group summaries, by at most 9e-14 |
  | 4 | generation diagnostics (Chain I, N = 20) | identical except chat sub-group summaries (at most 8e-14); generation statistics identical |
  | 5 | Qwen2.5-3B-Instruct training (4 rules) | trained edit files byte-identical (4 of 4) |
  | 6 | Qwen2.5-3B-Instruct LoRA + RegMean (N = 20) | 1,968 / 1,968 values identical |

- The notebook was executed from a fresh Python 3.12 environment (no packages installed beforehand) both alone and
  inside the package folder; its outputs equal the submitted ones. Section 3 was run with `RUN_FULL_PIPELINE = True`
  from the notebook alone: it unpacked the code, checked the resources, verified the code hashes, downloaded the
  models and datasets, and started the first job.
- The full pipeline (all 348 jobs) was not re-run before the deadline.

## 4. Models, data and configuration

- Target models: `google/gemma-3-4b-it` (revision `093f9f388b31de276ce2de164bdc2081324b9767`) and
  `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`), bfloat16.
- Rules: IWIBench task families (behaviour rules), IFEval formatting rules, CounterFact facts. Two rule chains (I and
  II) with nested bundles of N = 6 or 7, 20 and 50 rules, drawn with a fixed seed and registered before the results.
- Measurement texts, downloaded from Hugging Face by the code: WikiText-103 (`Salesforce/wikitext`), MMLU (`cais/mmlu`,
  500 questions, 5-shot), UltraChat 200k (`HuggingFaceH4/ultrachat_200k`: anchor text from `train_sft`, chat
  measurement and generation prompts from `test_sft`), code (`codeparrot/codeparrot-clean-valid`), math
  (`openai/gsm8k`), general questions (`google-research-datasets/nq_open`), CounterFact (`azhx/counterfact`), IFEval
  (`google/IFEval`).
- Edits: rank-1 updates of the MLP `down_proj`; the gated variant multiplies the write by sigmoid(k.h + b); LoRA rank
  8, learning rate 2e-4, gradient accumulation 2, on attention q/k/v/o and MLP gate/up/down.
- Merging: RegMean, closed form per layer and input, ridge 0.01 tr(G)/d. Anchor: 65,536 tokens (half WikiText-103,
  half UltraChat); weight grid 1, 3, 10, 30, 100, 300, chosen on 24 validation windows. Stratified anchor: a separate
  weight for the anchor rows whose next token is a chat-template token (873 of 65,536 rows); content weight 1.
- One training seed per configuration, except the seed replication (Section 2, Part 6: the 7-rule bundle of chain I
  with expert training seed 100 and 200); selection rules and predictions were committed before the results.
- External services and APIs: none. All models run locally; no hosted model or judge API is called.

## 5. Notes

- `src/pipeline_jobs.json` records, for every job, the hash of the submitted code (`code_hash`) and the hash recorded
  when the job was launched (`original_code_hash`).
- A few string constants and data files in `src/code/` are in Korean (the edit tool's position syntax and some
  prompts); they are inputs to the code.
- Some stage-1 jobs also trained edit variants that are not merged (comparisons from the method's development); they
  are kept so that each job runs with its original arguments.

## 6. References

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
- T. Kwiatkowski et al., "Natural Questions: A Benchmark for Question Answering Research", *Transactions of the Association for Computational Linguistics (TACL)*, 2019. (NQ)
- K. Cobbe et al., "Training Verifiers to Solve Math Word Problems", arXiv:2110.14168, 2021. (GSM8K; no peer-reviewed version)
- J. Zhou et al., "Instruction-Following Evaluation for Large Language Models", arXiv:2311.07911, 2023. (IFEval; no peer-reviewed version)
- C. von Csefalvay, T. Foldi, "IWIBench", arXiv:2611.08647, 2026. (no peer-reviewed version)
- Gemma Team, "Gemma 3 Technical Report", 2025; Qwen Team, "Qwen2.5 Technical Report", 2024. (model reports)
