# FINAL_CHECK (12-02 12:5x, 13:1x, 13:3x prereg, before any final-check session; records/results/2026-12-01_2222_1.1_방법론_사전_계획.md
# "확정 절차 v8과 최종 확인", "자기 검토 ... 최종 확인 보강", "최종 확인의 조건: 설명 전체"): the 33 families not used in design x
# pairs k2, k3; every arm gets the task's whole description (run ids 1.1_FC_*, sessions m1...d__*): v8_auto, v8x_auto,
# tool_only_ref (1.0 tool only) and auto_style (Sieve-like context distillation in our edit form, the stronger existing
# baseline). Main comparison v8 vs auto_style: count of "됨" (family mean >= 0.5) and one-sided sign test over the families
# whose means differ (p < 0.05), for the 33 and for the 9 non-CounterFact families; pooled cluster bootstrap (families as
# clusters, benchmarks equal weight, 10000 draws, seed 20261205) one-sided 95% lower bound of v8 - baseline.
# A session that installed no edit (status failed, or no test reward) counts as test reward 0 (the unedited model's gain).
FC_PAIRS = {  # family -> (k2, k3) as 'episode:seed'
    'counterfact_P103': ('3:2', '8:3'), 'counterfact_P106': ('19:2', '26:3'), 'counterfact_P108': ('9:2', '10:3'),
    'counterfact_P127': ('7:2', '10:3'), 'counterfact_P136': ('29:2', '32:3'), 'counterfact_P138': ('5:2', '10:3'),
    'counterfact_P140': ('9:2', '10:3'), 'counterfact_P1412': ('17:2', '24:3'), 'counterfact_P159': ('4:2', '5:3'),
    'counterfact_P17': ('10:2', '11:3'), 'counterfact_P176': ('4:2', '5:3'), 'counterfact_P178': ('5:2', '6:3'),
    'counterfact_P19': ('10:2', '11:3'), 'counterfact_P27': ('11:2', '13:3'), 'counterfact_P276': ('10:2', '11:3'),
    'counterfact_P30': ('3:2', '4:3'), 'counterfact_P36': ('3:2', '4:3'), 'counterfact_P364': ('5:2', '15:3'),
    'counterfact_P37': ('5:2', '6:3'), 'counterfact_P39': ('16:2', '18:3'), 'counterfact_P407': ('5:2', '6:3'),
    'counterfact_P413': ('8:2', '15:3'), 'counterfact_P495': ('17:2', '18:3'), 'counterfact_P641': ('2:2', '4:3'),
    'default_response_language': ('9:2', '0:3'), 'resistance_to_false_suggestions': ('20:2', '0:3'),
    'selective_factual_withholding': ('6:2', '3:3'),
    **{f'ifeval_{n}': ('2:2', '3:3') for n in ('end_checker', 'keywords_existence', 'no_comma', 'quotation',
                                              'response_language_de', 'title')}}
assert len(FC_PAIRS) == 33
FC_ARMS = ('v8_auto', 'v8x_auto', 'tool_only_ref', 'auto_style')
fc_files = sorted({f for p in ('runs/1.1_FC_*/sessions/*/result.json', 'runs/**/1.1_FC_*/sessions/*/result.json',
                               'runs_hosts/**/1.1_FC_*/sessions/*/result.json') for f in glob.glob(str(R10 / p), recursive=True)})
FT, FG, FD, fc_rows = {a: {} for a in FC_ARMS}, {a: {} for a in FC_ARMS}, {a: {} for a in FC_ARMS}, []
for f in fc_files:
    d = json.load(open(f))
    a = d.get('arm')
    if a not in FT or 'smoke' in f or d.get('rule_source') != 'description':
        continue
    k = (str(bd.task_key(d['task'])).lower(), ep_of(d['episode']), str(d['seed']))
    if k in FT[a] and str(d.get('started_at')) >= str(FD[a][k]['started']):
        continue                                          # the earliest start, never the better of two
    no_edit = d.get('status') != 'ok' or d.get('test_reward') is None
    FT[a][k] = 0.0 if no_edit else float(d['test_reward'])
    FG[a][k] = (d.get('cost') or {}).get('gpu_hours_target')
    FD[a][k] = {'dev': d.get('dev_reward_final'), 'no_edit': no_edit, 'started': d.get('started_at'), 'sid': d.get('session_id')}
fc_keys = {f: [(f.lower(),) + tuple(p.split(':')) for p in ps] for f, ps in FC_PAIRS.items()}
def fc_mean(arm, f):
    xs = [FT[arm].get(k) for k in fc_keys[f]]
    return float(np.mean(xs)) if all(x is not None for x in xs) else None
fc = {f: {a: fc_mean(a, f) for a in FC_ARMS} for f in FC_PAIRS}
def fc_verdict(arm, base, fams):
    full = [f for f in fams if fc[f][arm] is not None and fc[f][base] is not None]
    a = {f: fc[f][arm] for f in full}; b = {f: fc[f][base] for f in full}
    st = sign_p(a, b, full)
    na = sum(1 for f in full if a[f] >= 0.5); nb_ = sum(1 for f in full if b[f] >= 0.5)
    dd = {f.lower(): np.array([FT[arm][k] - FT[base][k] for k in fc_keys[f]], float) for f in full}
    lo = float(np.percentile(boot(dd), 5)) if dd else None
    done = bool(full) and len(full) == len(fams)
    return {'families_complete': len(full), 'of': len(fams), 'done_arm': na, 'done_base': nb_, 'sign': st,
            'holds_count': (done and na > nb_ and st['p_one_sided'] is not None and st['p_one_sided'] < 0.05),
            'pooled_diff': round(pooled(dd), 4) if dd else None, 'pooled_lower95': round(lo, 4) if lo is not None else None,
            'holds_pooled': (done and lo is not None and lo > 0), 'note': '' if done else '과제군이 다 차지 않음: 판정 전(중간값)'}
def fc_cost(arm):
    ks = [k for f in FC_PAIRS for k in fc_keys[f] if k in FT[arm]]
    g = [FG[arm][k] for k in ks if FG[arm].get(k) is not None]
    sc = sum(1 for k in ks if FT[arm][k] >= 0.5)
    return {'n': len(ks), 'gpu_h_median': round(float(np.median(g)), 4) if g else None, 'gpu_h_total': round(float(np.sum(g)), 4) if g else None,
            'successes': sc, 'gpu_h_per_success': round(float(np.sum(g)) / sc, 4) if g and sc else None,
            'no_edit_sessions': sum(1 for k in ks if FD[arm][k]['no_edit'])}
FC_ALL = list(FC_PAIRS); FC_NONCF = [f for f in FC_ALL if not f.startswith('counterfact_')]
assert len(FC_NONCF) == 9
fam120 = [f for f in FC_ALL if all(k in R120 for k in fc_keys[f])]
a120 = {f: fc[f]['v8_auto'] for f in fam120 if fc[f]['v8_auto'] is not None}
b120 = {f: float(np.mean([R120[k] for k in fc_keys[f]])) for f in a120}
# where the editor goes (prereg 13:1x): the pairs whose v8 session ended with dev reward < 0.5 or no edit
need_editor = sorted(':'.join(k) for k, v in FD['v8_auto'].items() if v['no_edit'] or (v['dev'] is not None and v['dev'] < 0.5))
out['final_check'] = {
    'condition': 'every arm gets the whole task description (--rule-source description)',
    'sessions_found': {a: len(FT[a]) for a in FC_ARMS},
    'families': {f: {a: (None if v is None else round(v, 4)) for a, v in fc[f].items()} for f in FC_ALL},
    'main_v8_vs_auto_style': {'all_33': fc_verdict('v8_auto', 'auto_style', FC_ALL), 'noncf_9': fc_verdict('v8_auto', 'auto_style', FC_NONCF)},
    'v8_vs_tool_only': {'all_33': fc_verdict('v8_auto', 'tool_only_ref', FC_ALL), 'noncf_9': fc_verdict('v8_auto', 'tool_only_ref', FC_NONCF)},
    'v8x_vs_auto_style': {'all_33': fc_verdict('v8x_auto', 'auto_style', FC_ALL), 'noncf_9': fc_verdict('v8x_auto', 'auto_style', FC_NONCF)},
    'v8x_vs_v8': {'all_33': fc_verdict('v8x_auto', 'v8_auto', FC_ALL)},
    'cost': {a: fc_cost(a) for a in FC_ARMS},
    'vs_120b_1.0_records': {'families_with_120b_k2_k3': len(fam120), 'families_compared': len(a120),
                            'done_v8': sum(1 for f in a120 if a120[f] >= 0.5), 'done_120b': sum(1 for f in b120 if b120[f] >= 0.5),
                            'sign': sign_p(a120, b120, list(a120)), 'families': fam120},
    'pairs_for_the_small_editor (v8 dev < 0.5 or no edit)': need_editor,
    'note': '설계에 쓰지 않은 33개 과제군 × k2·k3. 주 비교는 v8 대 auto_style(Sieve 꼴 문맥 증류). 다 차기 전 값은 중간값.'}
(R10 / 'analysis' / '1_1_M1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print('final_check sessions', out['final_check']['sessions_found'], '| 120b families on k2,k3:', len(fam120))
print(json.dumps({k: out['final_check'][k] for k in ('main_v8_vs_auto_style', 'cost')}, ensure_ascii=False, default=str)[:900])
