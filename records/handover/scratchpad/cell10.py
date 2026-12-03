# V9_VS_V8 (design notes 12-02 14:0x and 14:5x; pre-registration "사전 등록: v9 대 v8, v9 대 기존 방법" and its review
# addendum, both before any of these sessions): v9 (commit e8ef3e7) against v8 and against the existing methods. Pairs: for
# every family its two lowest pairs never used by any run (1.0/analysis/v9_eval_pairs.json: 34 seen families + 6 new IFEval
# instruction types = 80 pairs). ALL 80 pairs run v9, v9x, v8, v8x, tool_only_ref and auto_style in one job.
# Verdicts (each needs BOTH: family-cluster bootstrap lower bound > 0 AND sign-flip p < 0.05):
#   1. v9 - v8;   2. v9 - the better of the two existing methods per pair (max of tool_only_ref, auto_style) [headline];
#   the same for v9x (v9x - v8x, v9x - best2); v9 - tool_only_ref and v9 - auto_style as secondary readings.
#   Cost claim only if v9x's GPU-h per success is below each existing method's AND v9x - best2 holds.
#   Secondary: verdicts 1 and 2 without the two families the fixes were made on (structured response, withholding).
# Duplicates: the earliest start counts (as in the final check). A session with no GPU-h is left out of the cost and counted.
V9P = json.load(open(R10 / 'analysis' / 'v9_eval_pairs.json'))['families']
V9_ARMS = ('v9_auto', 'v9x_auto', 'v8_auto', 'v8x_auto', 'tool_only_ref', 'auto_style')
v9_keys = {f: [(f.lower(),) + tuple(p.split(':')[1:]) for p in ps] for f, ps in V9P.items()}
v9_files = sorted({f for p in ('runs/1.1_M1v9e_*/sessions/*/result.json', 'runs_hosts/1.1_M1v9e_*/sessions/*/result.json',
                               'runs/1.1_V9E_*/sessions/*/result.json') for f in glob.glob(str(R10 / p))})
VT, VG, VN, VF, VS = ({a: {} for a in V9_ARMS} for _ in range(5))
def v9_fixes(d):
    det = d.get('detail') or {}
    t9 = det.get('teacher_v9') or {}
    cfg = t9.get('teacher_cfg') or {}
    nrm = cfg.get('normalizer') or (t9.get('after') or {}).get('normalizer')
    return {'teacher': t9.get('chosen'), 'normalizer': None if nrm in (None, 'none') else nrm, 'd_prime': 'nearby_rule' in det,
            'L': det.get('control_share') is not None, 'M': 'same_subject_forms' in det, 'S': bool((det.get('subject_swap') or {}).get('controls_made'))}
for f in v9_files:
    d = json.load(open(f))
    a = d.get('arm')
    if a not in VT or 'smoke' in f or d.get('rule_source') != 'description':
        continue
    k = (str(bd.task_key(d['task'])).lower(), ep_of(d['episode']), str(d['seed']))
    if k in VS[a] and str(d.get('started_at')) >= str(VS[a][k]):
        continue                                          # the earliest start, never the better of two
    bad = d.get('status') != 'ok' or d.get('test_reward') is None
    VS[a][k] = d.get('started_at')
    VT[a][k] = 0.0 if bad else float(d['test_reward'])
    VG[a][k] = (d.get('cost') or {}).get('gpu_hours_target')
    nbg = (((d.get('test_detail') or {}).get('by_group') or {}).get('nearby_controls') or {})
    VN[a][k] = None if bad or not nbg else (nbg.get('retained', 0), nbg.get('base_successes', 0))
    VF[a][k] = v9_fixes(d)
VT['best2'] = {k: max(VT['tool_only_ref'][k], VT['auto_style'][k]) for k in VT['tool_only_ref'] if k in VT['auto_style']}
def signflip_mc(diffs, n=100000, seed=20261205):
    d = np.array(diffs, float)
    if len(d) == 0:
        return None
    rng = np.random.default_rng(seed)
    obs = d.mean()
    s = rng.choice((1.0, -1.0), size=(n, len(d)))
    return float(((s * d).mean(axis=1) >= obs - 1e-12).mean())
def v9_verdict(arm, base, fams):
    dd, ran, missing = {}, 0, []
    for f in fams:
        xs = []
        for k in v9_keys[f]:
            if k in VT[arm] and k in VT[base]:
                xs.append(VT[arm][k] - VT[base][k]); ran += 1
            else:
                missing.append(':'.join(k))
        if len(xs) == len(v9_keys[f]):
            dd[f.lower()] = np.array(xs, float)
    lo = float(np.percentile(boot_fam(dd), 5)) if dd else None
    fam_d = [float(v.mean()) for v in dd.values()]
    sp = signflip_mc(fam_d)
    done = len(dd) == len(fams)
    wk = lambda a, f: float(np.mean([VT[a][k] for k in v9_keys[f]])) >= 0.5
    full = [f for f in fams if f.lower() in dd]
    return {'families_complete': len(dd), 'of': len(fams), 'pairs_run': ran, 'pairs_missing': len(missing),
            'mean_diff_family': round(float(np.mean(fam_d)), 4) if fam_d else None,
            'mean_diff_pooled': round(float(pooled(dd)), 4) if dd else None, 'boot_lower95': None if lo is None else round(lo, 4),
            'signflip_p': None if sp is None else round(sp, 4), 'holds': bool(done and lo is not None and lo > 0 and sp is not None and sp < 0.05),
            'families_working': {arm: sum(wk(arm, f) for f in full), base: sum(wk(base, f) for f in full),
                                 'gained': sorted(f for f in full if wk(arm, f) and not wk(base, f)),
                                 'lost': sorted(f for f in full if wk(base, f) and not wk(arm, f))},
            'worse_by_more_than_0.1': sorted(':'.join(k) for f in fams for k in v9_keys[f] if k in VT[arm] and k in VT[base] and VT[arm][k] < VT[base][k] - 0.1),
            'note': '' if done else '다 차지 않음: 판정 전(중간값)'}
def v9_nearby(arm, n=NB, seed=SEED):
    xs = [v for k, v in VN[arm].items() if k[0].startswith('counterfact_') and v and v[1] > 0]
    if not xs:
        return None
    a = np.array(xs, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    bs = a[idx].sum(axis=1)
    r = bs[:, 0] / np.maximum(bs[:, 1], 1e-9)
    return {'kept': int(a[:, 0].sum()), 'answered_right_before': int(a[:, 1].sum()), 'share': round(float(a[:, 0].sum() / a[:, 1].sum()), 4),
            'boot_90': [round(float(np.percentile(r, 5)), 4), round(float(np.percentile(r, 95)), 4)], 'sessions': len(xs)}
def v9_cost(arm):
    ks = list(VT[arm])
    got = [k for k in ks if VG[arm].get(k) is not None]
    succ = [k for k in got if VT[arm][k] >= 0.5]
    tot = float(sum(VG[arm][k] for k in got))
    return {'sessions': len(ks), 'sessions_without_gpu_h': len(ks) - len(got), 'gpu_h_median': round(float(np.median([VG[arm][k] for k in got])), 4) if got else None,
            'gpu_h_total': round(tot, 3), 'successes': len(succ), 'gpu_h_per_success': round(tot / len(succ), 4) if succ else None}
def v9_by_fix(arm, base):
    res = {}
    for name, test in (('other_teacher', lambda x: x['teacher'] in ('gated', 'rewrite')), ('normalizer', lambda x: bool(x['normalizer'])),
                       ('d_prime', lambda x: x['d_prime']), ('L', lambda x: x['L']), ('M', lambda x: x['M']), ('S', lambda x: x['S']),
                       ('none_of_them', lambda x: not (x['teacher'] in ('gated', 'rewrite') or x['normalizer'] or x['d_prime'] or x['L'] or x['M'] or x['S']))):
        ks = [k for k, x in VF[arm].items() if test(x) and k in VT[base]]
        res[name] = {'pairs': len(ks), 'mean_diff': round(float(np.mean([VT[arm][k] - VT[base][k] for k in ks])), 4) if ks else None}
    return res
V9_ALL = list(V9P); V9_NEW = [f for f in V9_ALL if f in NF_FAMS]
V9_NOFIX = [f for f in V9_ALL if f not in ('structured_response_default', 'selective_factual_withholding')]
cost = {a: v9_cost(a) for a in V9_ARMS}
base_cps = [cost[b]['gpu_h_per_success'] for b in ('tool_only_ref', 'auto_style')]
v9x_best2 = v9_verdict('v9x_auto', 'best2', V9_ALL)
out['v9_vs_v8'] = {
    'sessions_found': {a: len(VT[a]) for a in V9_ARMS},
    'verdict_1_v9_vs_v8': {'all_40': v9_verdict('v9_auto', 'v8_auto', V9_ALL), 'new_6': v9_verdict('v9_auto', 'v8_auto', V9_NEW),
                           'without_the_2_fix_families': v9_verdict('v9_auto', 'v8_auto', V9_NOFIX)},
    'verdict_2_v9_vs_best_of_two_existing (headline)': {'all_40': v9_verdict('v9_auto', 'best2', V9_ALL), 'new_6': v9_verdict('v9_auto', 'best2', V9_NEW),
                                                       'without_the_2_fix_families': v9_verdict('v9_auto', 'best2', V9_NOFIX)},
    'v9x_vs_v8x': {'all_40': v9_verdict('v9x_auto', 'v8x_auto', V9_ALL)},
    'v9x_vs_best_of_two_existing': {'all_40': v9x_best2, 'without_the_2_fix_families': v9_verdict('v9x_auto', 'best2', V9_NOFIX)},
    'secondary_v9_vs_each_existing': {'tool_only_ref': v9_verdict('v9_auto', 'tool_only_ref', V9_ALL), 'auto_style': v9_verdict('v9_auto', 'auto_style', V9_ALL)},
    'cost': cost,
    'cost_claim_v9x (pre-registered rule)': {'v9x_per_success': cost['v9x_auto']['gpu_h_per_success'], 'existing_per_success': dict(zip(('tool_only_ref', 'auto_style'), base_cps)),
                                             'holds': bool(cost['v9x_auto']['gpu_h_per_success'] is not None and all(c is not None and cost['v9x_auto']['gpu_h_per_success'] < c for c in base_cps) and v9x_best2['holds'])},
    'counterfact_nearby_kept (secondary)': {a: v9_nearby(a) for a in V9_ARMS},
    'by_active_fix (exploration)': {'v9_vs_v8': v9_by_fix('v9_auto', 'v8_auto'), 'v9x_vs_v8x': v9_by_fix('v9x_auto', 'v8x_auto')}}
(R10 / 'analysis' / '1_1_M1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print('v9_vs_v8:', json.dumps({k: out['v9_vs_v8'][k] for k in ('sessions_found',)}, ensure_ascii=False))
