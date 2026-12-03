"""Writes the job lines of the v9-vs-v8 evaluation from 1.0/analysis/v9_eval_pairs.json (no model code; run on the Mac).
  python3 make_v9_eval_jobs.py <repo> <v9 commit (full)> <v9 code hash> <cs103 code folder>
Prints: (1) lines for 1.0/ops/m13/mlml_queue_g.jobs (4 jobs x 8 non-CounterFact pairs, MLML), (2) lines for
1.0/ops/m13/v9_cs103.jobs (6 jobs x 8 CounterFact pairs, cs103). Gate flag of every job: v9_ok."""
import json
import sys

repo, commit, chash, tree = sys.argv[1:5]
P = json.load(open(f"{repo}/1.0/analysis/v9_eval_pairs.json"))
ARMS = "v9_auto,v9x_auto,v8_auto,v8x_auto,tool_only_ref"
fam = P["families"]
MLML = [("default_response_language", "ifeval_end_checker", "ifeval_keywords_existence", "ifeval_postscript"),
        ("ifeval_no_comma", "ifeval_quotation", "resistance_to_false_suggestions", "ifeval_number_words_lt"),
        ("ifeval_response_language_de", "ifeval_title", "selective_factual_withholding", "ifeval_keyword_frequency"),
        ("structured_response_default", "ifeval_bullet_lists", "ifeval_response_language_pt", "ifeval_two_responses")]
seen = [f for g in MLML for f in g]
noncf = [f for f in fam if not f.startswith("counterfact_")]
assert sorted(seen) == sorted(noncf) and len(seen) == 16, (sorted(set(noncf) - set(seen)), sorted(set(seen) - set(noncf)))
print("# ---- MLML (append to 1.0/ops/m13/mlml_queue_g.jobs)")
for i, g in enumerate(MLML, 1):
    pairs = ",".join(p for f in g for p in fam[f])
    assert len(pairs.split(",")) == 8
    print(f"1.1_M1v9e_{i} | v9_ok | Flexible_WSP_v9 | {commit} | --mem 64G --time 12:00:00 --cpus 8 -- --run-id 1.1_M1v9e_{i} "
          f"--experiment 1.1_M1 --kind sweep --job 1.0/tools/run_1_1_auto.py -- --arms {ARMS} --rule-source description --pairs {pairs}")
cf = [f for f in fam if f.startswith("counterfact_")]
assert len(cf) == 24
print("# ---- cs103 (append to 1.0/ops/m13/v9_cs103.jobs)")
for i in range(6):
    g = cf[i * 4:(i + 1) * 4]
    pairs = ",".join(p for f in g for p in fam[f])
    assert len(pairs.split(",")) == 8
    print(f"1.1_V9E_cf{i + 1} | v9_ok | {tree} | {commit} | {chash} | --run-id 1.1_V9E_cf{i + 1} --job 1.0/tools/run_1_1_auto.py "
          f"--experiment 1.1_M1 --kind sweep -- --arms {ARMS} --rule-source description --pairs {pairs}")
