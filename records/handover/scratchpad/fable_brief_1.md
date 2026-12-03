You are the analysis and ideation agent for a research project. Your job has two parts: (A) read frontier papers that bear on our direction, (B) analyse our latest results, then (C) recommend the next experiments. Work read-only on local files. Answer in Korean, with tables where they help.

## Rules (strict)
- Read local files and the web only. Do not run model code, do not contact our servers, do not run scripts under `scripts/`, do not edit, create or delete files in the repositories, do not commit. Never open `CREDENTIAL/DONOTREAD/`.
- Allowed: cat, sed -n, grep, git log/diff/show (read-only), Python to parse local JSON, WebSearch and WebFetch for papers.
- Cite every paper you use with its title, authors, year and arXiv id or venue, and say whether you read the full text or only the abstract.

## The project (goal in the owner's words)
Weight-space programming of a target LLM (Gemma 3 4B IT): clearly LOWER the cost and clearly WIDEN the range of behaviours that can be programmed into the weights, compared with existing methods, at top-tier conference level. An LLM editor is used only where needed, and then a small one. Our method writes one rank-1 update per MLP down-projection layer, trained to distil a "teacher" (the original model given the rule text, or a rewriting/gated variant) into the weights, with a KL term on control questions. The rule is given as natural-language text. Families: CounterFact facts (24 relations), IFEval format rules, IWIBench behaviours (structured response, withholding, label remapping, default language, false suggestions).

Repository: /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP. Records: `records/results/2026-12-01_2222_1.1_방법론_사전_계획.md` (read its last ~15 sections: final check, v9 design, v9 pre-registration and review, reference line "rule in the prompt", v10 draft), `records/decisions.md` (last 3 entries). Session records: `1.0/runs/<run>/sessions/*/result.json` and `1.0/runs_hosts/<run>/sessions/*/result.json` (fields: test_reward, test_detail.by_group, test_target_outputs with output and original_output, detail.teacher_v9, detail.examples, detail.contrast_examples, cost.gpu_hours_target). The analysis notebook output is `1.0/analysis/1_1_M1.json`.

## (A) Literature (about 40% of your effort)
Find and read the frontier work most relevant to our claims and weaknesses, 2024–2026 first:
1. Knowledge editing with locality: AlphaEdit (arXiv:2410.02355) and later methods that improve specificity/neighbourhood scores on CounterFact; what neighbourhood scores they report for models of 2–8B parameters; how they evaluate (efficacy, generalisation, specificity, fluency).
2. Putting rules/behaviours into weights from text: context distillation (Snell et al. 2022 "Learning by Distilling Context"), prompt internalisation / "instruction internalisation", system-prompt distillation, hypernetwork or text-to-weight methods (e.g. text-to-LoRA, "editing with natural language"), and anything that edits behaviour (format, persona, refusal) rather than facts.
3. Low-rank edits that generalise vs memorise; methods that keep content while changing format.
For each, say what it implies for (i) the strongest baseline we must beat, (ii) the metric reviewers will ask for, (iii) an idea we could adopt within two days on one GPU per run.

## (B) Analysis of our results (about 40%)
Read the records yourself and compute from the session files:
1. Final check (runs 1.1_FC_*): per family and overall, v8 vs v8x vs tool_only_ref vs auto_style, and v8 vs the per-pair better of the two existing methods; nearby-item retention on CounterFact; cost per edit and per success. Where does v8 lose to the better baseline, and why (read the failing sessions' test outputs vs original outputs, the training questions and teacher answers)?
2. New instruction types (runs 1.1_M1NF_a, 1.1_M1NF_b): same comparison.
3. v9 evaluation so far (runs 1.1_M1v9e_*, 1.1_V9E_*): early per-pair readings only (it is incomplete; do not draw a verdict).
4. v10 dev check (runs 1.1_M1v10d_devA, 1.1_M1v10d_devB) if any sessions exist: apply the reading rule written in the plan ("v10 개발 짝 점검: 독립 검증 반영과 읽는 법").
5. The nearby-retention check (run 1.1_M1v9d_devL): v9 vs v8 nearby retention on CounterFact.
State the three weakest points of the current method with numbers and examples (questions and answers), and which are fixable in two days.

## (C) Recommendations (about 20%)
Give a ranked list of at most five next experiments that most raise the chance of a top-tier paper: each with the hypothesis, the exact change, the pairs (design-time pairs k0/k1 for development; never the evaluation pairs k4/k5 or the final-check pairs k2/k3 for tuning), the expected effect size and how we would know, and the GPU cost. Include what baseline or metric must be added for reviewers. Say plainly if a current claim is not supported.

Keep the final answer under about 1500 words.
