# M3_TESTS (pooled, one-sided 95% lower bound = 5th percentile of the cluster bootstrap; the 1.0 P1 pooling)
def bench(t):
    return 'IFEval' if t.startswith('ifeval_') else 'CounterFact' if t.startswith('counterfact_') else 'IWIBench'
def pooled(d):
    by_b = {}
    for t, x in d.items():
        by_b.setdefault(bench(t), []).append(x.mean())
    return float(np.mean([np.mean(v) for v in by_b.values()])) if by_b else float('nan')
def boot(d, n=NB, seed=SEED):
    rng = np.random.default_rng(seed)
    ts = list(d)
    out = np.empty(n)
    for i in range(n):
        out[i] = pooled({t: d[t][rng.integers(0, len(d[t]), len(d[t]))] for t in ts})
    return out
def pooled_test(A, B, thr):
    d = paired(A, B)
    if not d:
        return {'n_pairs': 0, 'verdict': '아직 짝 없음'}
    lo = float(np.percentile(boot(d), 5))
    loo = []
    for t in d:
        for i in range(len(d[t])):
            dd = {u: (np.delete(x, i) if u == t else x) for u, x in d.items()}
            dd = {u: x for u, x in dd.items() if len(x)}
            if dd:
                loo.append(float(np.percentile(boot(dd), 5)))
    n = sum(len(x) for x in d.values())
    return {'n_pairs': n, 'pairs_per_task': {t: len(x) for t, x in d.items()},
            'per_task': {t: {'n': len(x), 'mean': round(float(x.mean()), 4), 'ci95': task_ci(x) if len(x) >= 2 else None} for t, x in d.items()},
            'pooled': round(pooled(d), 4), 'lower95': round(lo, 4), 'threshold': thr, 'holds': bool(lo > thr),
            'loo_lower95_min': round(min(loo), 4) if loo else None, 'loo_lower95_max': round(max(loo), 4) if loo else None,
            'loo_verdict_flips': sum((l > thr) != (lo > thr) for l in loo),
            'single_pair_tasks': [t for t, x in d.items() if len(x) == 1]}
M3T = {k: v['test'] for k, v in M3.items()}
PLANNED_M3 = 32                                   # m3_driver: 8 pairs each of 4 tasks (the 1.0_B 2B pairs)
# 1.0_A tool-only first; the replica arm tool_only_ref (run_1_1_auto, same Session, sentence, position and pick) only where
# 1.0_A has no record (code ep6 s6); the filled pairs are listed in the output
TOOL_FILLED = dict(ref.get('tool_only', {}))
tool_filled_from_ref = sorted('|'.join(k) for k in T('tool_only_ref') if k not in TOOL_FILLED)
for k, v in T('tool_only_ref').items():
    TOOL_FILLED.setdefault(k, v)
m3_tests = {
    'H-M3a (M3 − 2B+1.0도구, 기준 하한 > 0)': pooled_test(M3T, ref.get('qwen2b', {}), 0.0),
    'H-M3b (M3 − 120b+1.0도구, 기준 하한 > −0.10)': pooled_test(M3T, ref.get('oss120b', {}), -0.10),
    'H-M3c (M3 − M1 auto_rule, 기준 하한 > 0)': pooled_test(M3T, T('auto_rule'), 0.0),
    "H-M3c′ (M3 − M1 v3_both, 기준 하한 > 0)": pooled_test(M3T, T('v3_both'), 0.0),
    "H-M3c″ (M3 − M1 v4, 맞춘 대조, 기준 하한 > 0)": pooled_test(M3T, T('v4_form_ctrl'), 0.0),   # 12-02 01:1x prereg, before any M3 result
    # 12-02 03:0x (review 3: L3 'small editor below tool-only' needs a criterion fixed before results): promoted from exploratory
    # to pre-registered, before any M3 result; judged only when complete (all 32 M3 pairs have a tool-only value)
    'H-M3d (M3 − 도구만, 같은 짝, 기준 하한 > 0)': pooled_test(M3T, TOOL_FILLED, 0.0),
}
m1_pooled = {f'탐색: {arm} − {col}': pooled_test(T(arm), ref.get(col, {}), thr)
             for arm in ('auto_rule', 'auto_style', 'v3_both', 'v4_form_ctrl') if arm in M1
             for col, thr in (('tool_only', 0.0), ('oss120b', -0.10), ('qwen2b', 0.0))}
# diagnostics the plan asks for, M3 next to 1.0 2B on the same pairs
def raw_diag(rows):
    rows = list(rows)
    if not rows:
        return None
    return {'sessions': len(rows), 'format_errors_mean': round(float(np.mean([r.get('format_errors') or 0 for r in rows])), 2),
            'with_installed_edit': sum(1 for r in rows if r.get('final_edit_id') or r.get('final_edit')),
            'gpu_h_mean': round(float(np.mean([((r.get('cost') or {}).get('gpu_hours_editor') or 0) + ((r.get('cost') or {}).get('gpu_hours_target') or 0)
                                               if 'cost' in r else (r.get('gpu_h') or 0) for r in rows])), 4)}
# review 02:2x: H-M3c'' is judged only when the matched pairs are complete (32 = 8 per task); before that it is interim
_c2 = m3_tests.get("H-M3c″ (M3 − M1 v4, 맞춘 대조, 기준 하한 > 0)") or {}
_c2['complete'] = _c2.get('n_pairs') == 32 and all(v == 8 for v in (_c2.get('pairs_per_task') or {}).values()) and len(_c2.get('pairs_per_task') or {}) == 4
_d = m3_tests.get('H-M3d (M3 − 도구만, 같은 짝, 기준 하한 > 0)') or {}
_d['complete'] = _d.get('n_pairs') == 32 and len(_d.get('pairs_per_task') or {}) == 4 and all(v == 8 for v in (_d.get('pairs_per_task') or {}).values())
m3_diag = {'M3': raw_diag(M3.values()), '1.0 2B (같은 짝)': raw_diag(ref_raw.get('qwen2b', {}).get(k) for k in M3 if k in ref_raw.get('qwen2b', {})),
           'status': {s: sum(1 for r in m3_all if r['status'] == s) for s in sorted({str(r['status']) for r in m3_all})},
           'n_with_test': len(M3), 'planned': PLANNED_M3, 'complete': len(M3) >= PLANNED_M3}
m3_rows = {f'{k[0]}|{k[1]}|{k[2]}': dict({kk: vv for kk, vv in r.items() if kk not in ('started', 'tools')},
                                         n_write_rule=sum(1 for n in r['tools'] if n == 'write_rule'),
                                         qwen2b=ref.get('qwen2b', {}).get(k), oss120b=ref.get('oss120b', {}).get(k), tool_only=ref.get('tool_only', {}).get(k),
                                         m1_auto_rule=T('auto_rule').get(k), m1_v3_both=T('v3_both').get(k), m1_v4=T('v4_form_ctrl').get(k)) for k, r in sorted(M3.items())}
# v4 prereg (12-02 00:0x): H-v4a per task v4 − v3s (tests['v4_form_ctrl_minus_v3_both']); H-v4b pooled v4 − 120b > −0.10;
# with them the general-control retention of each arm on the same pairs (the selectivity v4 targets)
def gen_kept(arm):
    out_ = {}
    for f in files:
        if 'smoke' in f:
            continue
        d = json.load(open(f))
        if d.get('arm') != arm or d.get('status') != 'ok' or d.get('test_reward') is None: continue
        g = ((d.get('test_detail') or {}).get('by_group') or {}).get('general_controls') or {}
        if g.get('base_successes'):
            out_[(bd.task_key(d['task']), ep_of(d['episode']), str(d['seed']))] = g['successes'] / g['base_successes']
    return out_
v4 = {'H-v4b (v4 − 120b+1.0도구, 기준 하한 > −0.10)': pooled_test(T('v4_form_ctrl'), ref.get('oss120b', {}), -0.10),
      'general_kept_mean': {arm: (round(float(np.mean(list(gen_kept(arm).values()))), 3) if gen_kept(arm) else None)
                            for arm in ('auto_rule', 'auto_style', 'v3_both', 'v4_form_ctrl')},
      'chosen': {s: sum(1 for f in files if 'smoke' not in f and (lambda d: d.get('arm') == 'v4_form_ctrl' and (d.get('detail') or {}).get('chosen') == s)(json.load(open(f)))) for s in ('generated', 'pool')}}
out = {'plan_sha256_16_now': plan_sha, 'plan_sha256_16_first': '39b52737fef91699', 'tests': tests, 'diagnostics': diag, 'rows': rows,
       'm1_pooled_exploratory': m1_pooled, 'v4': v4, 'M3': {'tests': m3_tests, 'diagnostics': m3_diag, 'rows': m3_rows},
       'excluded_m1_files': m1_excluded, 'm1_duplicates': m1_dups, 'm3_duplicates': m3_dups,
       'note': '판정은 M3 32짝이 다 찬 뒤의 값만 쓴다(complete). 그 전 값은 중간값이다.'}
(R10 / 'analysis' / '1_1_M1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({'M3': {'tests': {k: {kk: v.get(kk) for kk in ('n_pairs', 'pooled', 'lower95', 'holds', 'loo_verdict_flips')} for k, v in m3_tests.items()},
                         'diagnostics': m3_diag},
                  'm1_pooled': {k: {kk: v.get(kk) for kk in ('n_pairs', 'pooled', 'lower95', 'holds')} for k, v in m1_pooled.items()}}, ensure_ascii=False, indent=1))
