import sys, json, re
sys.path.insert(0, "1.0/tools")
import tasks as T
P = json.load(open(sys.argv[1]))["pairs"] if len(sys.argv) > 1 else None
def has_words(text, phrase):
    t, p = T._cf_norm(str(text)), T._cf_norm(str(phrase))
    return bool(p) and re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", t) is not None
dev = T.cf_records("development"); test = T.cf_records("test")
print("dev records", len(dev), "test records", len(test))
dev_case = {r["case_id"] for r in dev}
tot_ok = 0
for pr in P:
    fam, ep, sd = pr.split(":")
    e = T.counterfact_episode(fam, int(ep), "test")
    rel, old, subj = e["relation_id"], e["target_true"], e["subject"]
    items = e["calibration"] + e["targets"] + e["nearby_controls"] + e["general_controls"]
    subs = {T._cf_norm(it["subject"]) for it in items if it.get("subject")} | {T._cf_norm(subj)}
    texts = [it["prompt"] for it in items]
    recs = [r["requested_rewrite"] for r in dev if r["requested_rewrite"]["relation_id"] == rel
            and T._cf_norm(r["requested_rewrite"]["target_true"]["str"]) == T._cf_norm(old)]
    ex = {"eq_sub": 0, "eq_old": 0, "named": 0, "dup": 0, "multi_slot": 0}
    seen = set(); ok = []
    nb_subj = {T._cf_norm(it["subject"]) for it in e["nearby_controls"] if it.get("subject")}
    nb_hit = 0
    for rw in recs:
        if rw["prompt"].count("{}") != 1:
            ex["multi_slot"] += 1; continue
        name = rw["subject"]; n = T._cf_norm(name)
        if n in nb_subj: nb_hit += 1
        if not n or n in seen: ex["dup"] += 1; continue
        seen.add(n)
        if n in subs: ex["eq_sub"] += 1; continue
        if T.cf_subject_is_true(name, old): ex["eq_old"] += 1; continue
        if any(has_words(name, x) or has_words(x, name) for x in subs) or any(has_words(t, name) for t in texts):
            ex["named"] += 1; continue
        ok.append(rw["prompt"].format(name))
    # exact text overlap of admitted statements with any test-episode item prompt
    tx = {T._cf_norm(t) for t in texts}
    ov = sum(T._cf_norm(s) in tx for s in ok)
    tot_ok += len(ok)
    print(f"{pr:26s} rel={rel:6s} old={old[:18]:18s} case={e['case_id']} in_dev={e['case_id'] in dev_case} "
          f"recs={len(recs):4d} admit={len(ok):4d} nb_subj_in_recs={nb_hit} text_overlap={ov} ex={ex}")
print("total admitted", tot_ok)
