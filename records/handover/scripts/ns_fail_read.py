import json, glob, collections
n_shown = 0; kinds = collections.Counter(); fails = collections.Counter(); subj_overlap = collections.Counter()
for f in sorted(glob.glob("1.1_CFP_1.1_V9NDE_cf*/sessions/*/cf_prob.json")):
    d = json.load(open(f))
    if d.get("status") != "ok": continue
    for it in d["items"]:
        kinds[it["kind"]] += 1
        if not it.get("in_test") or it["kind"] != "neighbour": continue
        pre = it["pre"]["B"]["margin"]; post = it["post"]["B"]["margin"]
        if pre < 0 and post > 0:
            fails["flipped"] += 1
            same_word = any(w in it["prompt"] for w in d["subject"].split() if len(w) > 3)
            subj_overlap[same_word] += 1
            if n_shown < 12:
                n_shown += 1
                print(f"[{d['relation_id']}] edit: {d['subject']} : {d['target_true']} -> {d['target_new']} | neighbour: {it['prompt']!r} | margin pre {pre:+.2f} post {post:+.2f}")
        elif pre < 0:
            fails["kept"] += 1
        else:
            fails["already_wrong"] += 1
print("kinds", dict(kinds)); print("test neighbours", dict(fails)); print("neighbour prompt shares a subject word", dict(subj_overlap))
