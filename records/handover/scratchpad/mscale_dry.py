# CPU-only dry check of regmean_check.py --scale helpers in the staged code folder (no model, no GPU)
import collections, json, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "1.0/tools")
import regmean_check as R
import stack_check as S
import wsp_core as C
import torch
assert not torch.cuda.is_available()
pool = C.read_json(S.project_path(R.POOL_DEFAULT))
sel, skipped = S.load_sessions([x["entry"] for x in pool["sessions"]], [])
print("pool loaded", len(sel), "skipped", len(skipped), dict(collections.Counter(R.kind5(s["task"]) for s in sel)))
kinds_pool = {x["entry"]: x["kind"] for x in pool["sessions"]}
print("kind mismatches", [s["entry"] for s in sel if kinds_pool[s["entry"]] != R.kind5(s["task"])])
print("rule text missing", [s["entry"] for s in sel if not R.rule_texts(s)])
print("multi-entry rules", [(s["session_id"], len(s["stack"]), len(R.rule_texts(s))) for s in sel if len(s["stack"]) > 1])
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(C.target_snapshot(), local_files_only=True)
plain = len(C._prompt_ids_v5(type("X", (), {"tokenizer": tok})(), "Q?"))
print("plain template tokens for 'Q?':", plain)
out = {}
for n in (8, 32, 64):
    B = R.draw_bundles(sel, n, [0, 1, 2])
    for seed, inc in B.items():
        st = R.system_text(inc)
        ids = R.chat_ids_fn(tok, st)("Q?")
        ok = R.PROMPT_HEADER[:40] in tok.decode(ids)
        out[(n, seed)] = [s["session_id"] for s in inc]
        print(f"N {n} seed {seed}: prompt tokens {len(ids)} (prefix ~{len(ids) - plain}), chars {len(st)}, kinds "
              f"{dict(collections.Counter(R.kind5(s['task']) for s in inc))}, header kept {ok}, unique {len(set(out[(n, seed)]))}")
for seed in (0, 1, 2):
    print("nested", seed, out[(8, seed)] == out[(32, seed)][:4] + out[(32, seed)][9:13] if False else
          set(out[(8, seed)]) <= set(out[(32, seed)]) <= set(out[(64, seed)]))
u32 = set().union(*[set(out[(32, s)]) for s in (0, 1, 2)])
u64 = set().union(*[set(out[(64, s)]) for s in (0, 1, 2)])
print("union sizes N32 3 bundles", len(u32), "N64 3 bundles", len(u64))
print("--- N 8 seed 0 system prompt ---")
print(R.system_text(R.draw_bundles(sel, 8, [0])[0])[:2500])
# reading functions on synthetic rows
random.seed(0)
def row(sid, kind, tr, solo):
    return {"session_id": sid, "kind": kind, "test_reward": tr, "retention_test": (tr / solo) if solo else None,
            "target_success": tr, "general_kept": 0.98, "control_kept": 0.95, "control_next_token_kl": 0.1,
            "solo": {"test_reward": solo, "target_success": solo, "general_kept": 0.99, "control_kept": 0.96}, "variant": "v"}
bundles = []
for seed in (0, 1, 2):
    rows = {r: [] for r in R.ROLES}
    for i in range(32):
        solo = random.choice([0.0, 0.9, 1.0])
        for r, f in (("solo", 1.0), ("regmean", 0.8), ("ties", 0.5), ("ta", 0.4), ("prompt", 0.9)):
            rows[r].append(row(f"r{i}", "fact" if i % 3 else "withholding", solo * f * random.uniform(0.8, 1.0), solo))
    cost = {"by_batch": {"1": {"prompt_cached_over_merged": 1.1, "prompt_nocache_over_merged": 1.6},
                         "4": {"prompt_cached_over_merged": 1.5, "prompt_nocache_over_merged": 3.2}},
            "main": {"batch": "1", "prompt_cached_over_merged": 1.1}, "prefix_tokens": 2600,
            "prefix_kv_cache_gib": 0.1, "prefix_kv_full_length_gib": 0.33}
    b = {"N": 32, "seed": seed, "reading": R.bundle_reading(rows, cost), "cost": cost,
         "test_summary": {r: R.summarize_test(rows[r]) for r in R.ROLES}}
    bundles.append(b)
rd = R.scale_reading(bundles)
print(R.scale_table(bundles, rd))
print(json.dumps(rd)[:1500])
