import sys, json, re, ast, hashlib
sys.path.insert(0, '1.0/tools')
import wsp_core as C
import tasks as T

d = T.zsre_pair_list()
print("JOBS_SHA", hashlib.sha256(json.dumps(d["jobs"], sort_keys=True).encode()).hexdigest())
print("ELIG", d["eligible"], d["not_eligible_by_reason"])
src = open('1.0/tools/run_1_1_auto.py').read()
tree = ast.parse(src)
ns = {"re": re}
for node in tree.body:
    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) in ("SUBJ_JOIN", "SUBJ_TOKEN") for t in node.targets):
        exec(compile(ast.Module([node], []), "x", "exec"), ns)
    if isinstance(node, ast.FunctionDef) and node.name == "rule_subject":
        exec(compile(ast.Module([node], []), "x", "exec"), ns)
rule_subject = ns["rule_subject"]
items_rule = C.load_yaml(C.V / "configs" / "tool.yaml")["items"]
bad = 0
for p in d["families"]["zsre"]:
    fam, case, k = p.split(":")
    t = T.make_task({"source": "zsre", "family": fam, "split": "test", "episode_seed": int(case)}, items_rule)
    dev = {g: len(t.dev[g]) for g in t.groups}
    test = {g: len(t.test[g]) for g in t.groups}
    desc = " ".join(str(t.description).split())
    tg = [it["prompt"] for it in t.dev["targets"]]
    ctl = [it["prompt"] for g in t.control_groups for it in t.dev.get(g, [])]
    subj = rule_subject(desc, tg, ctl)
    true = t.ep["subject"]
    flag = "" if subj == true else "  <-- SUBJ"
    if subj != true:
        bad += 1
    leak = [it["id"] for it in t.items("dev") if it["prompt"] in (t.ep["rephrase"], t.ep["loc_prompt"])]
    print(p, "dev", dev, "test", test, "maxnew", t.max_new_tokens, "subj", repr(subj), "true", repr(true), "leak", leak, flag)
print("WRONG_SUBJ", bad)
t0 = T.make_task({"source": "zsre", "family": "zsre", "split": "test", "episode_seed": 4620}, items_rule)
print("DESC", t0.description)
print("DEFAULT", t0.default_sentence)
print("TEST_IDS", sorted(t0.test_ids)[:6], len(t0.test_ids), "DEV_IDS", sorted(t0.dev_ids)[:6], len(t0.dev_ids))
