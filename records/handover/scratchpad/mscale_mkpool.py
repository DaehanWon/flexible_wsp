import json, sys, collections, hashlib
inv = json.load(open(sys.argv[1]))          # every session on cs103 (mscale_inv.json)
keep = json.load(open(sys.argv[2]))         # mscale_keep.json
out_path = sys.argv[3]
def kind(t):
    t = str(t)
    return ('fact' if t.startswith('counterfact_') else 'withholding' if t == 'selective_factual_withholding' else
            'structured' if t == 'structured_response_default' else 'format' if t.startswith('ifeval_') else 'other')
v9 = [x for x in inv if str(x['arm'] or '').startswith('v9')]
g34 = [x for x in v9 if x['npz'] and x['status'] == 'ok' and x['nlayers'] == [34] and 'v9nL' not in str(x['arm'])]
dev5 = [x for x in g34 if (x['dev'] or 0) >= 0.5 and x['test'] is not None]
excluded = [
    {"task": "ifeval_end_checker", "episode": 0, "reason": "global rule: a fixed closing phrase on every answer (16-rule exclusion, 12-03 05:02)"},
    {"task": "ifeval_response_language_de", "episode": 0, "reason": "global rule: every answer in German (16-rule exclusion, 12-03 05:02)"},
    {"task": "ifeval_keywords_existence", "episode": 0, "reason": "global rule: puts 'case' and 'restaurant' into every answer; contradicts the exact-answer rules (withholding phrase, JSON only) by definition (same criterion as the closing phrase)"},
]
for ep in (0, 3, 9, 21):
    excluded.append({"task": "structured_response_default", "episode": ep, "reason": "structured response with other key names for the same request than the kept case 15 (16-rule exclusion: contradictory keys); case 15 kept as in the 16-rule set"})
sess = []
for x in sorted(keep, key=lambda x: (x['task'], int(x['ep']), x['sid'])):
    sess.append({"entry": f"{x['run']}/{x['sid']}", "kind": kind(x['task']), "task": x['task'], "episode": x['ep'],
                 "episode_id": x['eid'], "arm": x['arm'], "commit": x['commit'], "dev_reward_final": x['dev'],
                 "recorded_test_reward": x['test'], "sessions_same_episode_dev_ge_0.5": x['n_alt'],
                 "rule_text_sha256": hashlib.sha256(' '.join(i or '' for i in x['instr']).encode()).hexdigest()[:16]})
pool = {
    "what": "1.1 merge-scale candidate pool (regmean_check.py --scale), fixed before any bundle result",
    "prereg": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, '12-03 10:32 방향 점검(독립, 10:27) 반영', section 3",
    "built_from": "every 1.0/runs/*/sessions/* on cs103 read 12-03 10:3x KST (result.json + edits.npz names)",
    "filters": [
        f"v9-family arm (arm starts with 'v9'): {len(v9)} sessions",
        f"status ok, edits.npz present, every stack entry on 34 layers (Gemma 3 4B; the second model's 32-layer sessions and v9nL left out), layer_set all: {len(g34)}",
        f"dev_reward_final >= 0.5 and a recorded test grading: {len(dev5)}",
        "one session per episode (same target = same subject and fact): the highest dev reward, ties -> arm v9_auto, v9x_auto, v9f_auto, then (arm, run, session id): "
        f"{len({x['eid'] for x in dev5})} episodes",
        "global or contradictory rules left out (the 16-rule criterion): see excluded",
        "no two fact edits share a subject (checked on the rule text 'complete prompts about <subject>'); a fact edit that names a withheld country's capital or the country itself (P159:11 Stockholm, P17:18 Ireland, P276:2 Vienna, P495:28 Austria) edits another subject, so it is kept",
    ],
    "counts": dict(collections.Counter(s['kind'] for s in sess)),
    "n": len(sess),
    "n_128_possible": len(sess) >= 128,
    "excluded": excluded,
    "sessions": sess,
}
json.dump(pool, open(out_path, 'w'), ensure_ascii=False, indent=1)
print(pool['counts'], pool['n'], pool['filters'])
