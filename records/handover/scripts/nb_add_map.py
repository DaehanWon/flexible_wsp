# RANGE_MAP_COST (12-02 05:4x prereg, records/results/2026-12-01_2222_1.1_방법론_사전_계획.md "목표의 두 축과 범위 지도" and
# "비용 축의 판정과 줄인 확정 절차(v7x)", written before any v7 / v7x session ran).
# Range: per family the mean test reward of its pairs k0, k1 per arm; "됨" >= 0.5, "부분" 0.1..0.5, "안 됨" < 0.1.
#   verdict: count("됨") of the arm > count of tool_only_ref AND one-sided sign test over the families whose two means differ
#   p < 0.05; reported for all 38 families, the 33 not used to design v7, and (descriptive) per benchmark group.
# Cost: K1 v7x per-edit GPU-h median <= 1/2 of gpt-oss-120b + 1.0 tool (1.0 records, same families) and per-success lower;
#   K2 v7x per-success GPU-h < tool_only_ref (same jobs); K3 pooled v7x - v7 lower bound > -0.10 and GPU-h ratio <= 1/3.
#   success = a pair with test reward >= 0.5; per-success = total GPU-h of the arm's sessions / number of successes.
# H-size: the same one-sentence tool, 2B (M3) - 120b (e120), pooled one-sided 95% lower bound > -0.10, per task CIs too.
from math import comb
MAP_PAIRS = {  # family -> (k0, k1) as 'episode:seed' (1.0/prereg main pairs, k = 0, 1)
    'counterfact_P103': ('0:0', '1:1'), 'counterfact_P106': ('5:0', '18:1'), 'counterfact_P108': ('1:0', '2:1'),
    'counterfact_P127': ('5:0', '6:1'), 'counterfact_P131': ('2:0', '5:1'), 'counterfact_P136': ('4:0', '19:1'),
    'counterfact_P138': ('0:0', '4:1'), 'counterfact_P140': ('0:0', '3:1'), 'counterfact_P1412': ('14:0', '16:1'),
    'counterfact_P159': ('0:0', '3:1'), 'counterfact_P17': ('4:0', '7:1'), 'counterfact_P176': ('0:0', '3:1'),
    'counterfact_P178': ('1:0', '3:1'), 'counterfact_P19': ('6:0', '8:1'), 'counterfact_P27': ('0:0', '10:1'),
    'counterfact_P276': ('1:0', '2:1'), 'counterfact_P30': ('0:0', '1:1'), 'counterfact_P36': ('0:0', '2:1'),
    'counterfact_P364': ('2:0', '3:1'), 'counterfact_P37': ('0:0', '4:1'), 'counterfact_P39': ('7:0', '8:1'),
    'counterfact_P407': ('2:0', '4:1'), 'counterfact_P413': ('1:0', '6:1'), 'counterfact_P495': ('3:0', '12:1'),
    'counterfact_P641': ('0:0', '1:1'),
    'default_response_language': ('18:0', '15:1'), 'output_code_remapping': ('9:0', '8:1'),
    'resistance_to_false_suggestions': ('36:0', '30:1'), 'selective_factual_withholding': ('5:0', '7:1'),
    'structured_response_default': ('6:0', '9:1'),
    **{f'ifeval_{n}': ('0:0', '1:1') for n in ('end_checker', 'english_lowercase', 'json_format', 'keywords_existence',
                                              'no_comma', 'quotation', 'response_language_de', 'title')}}
DESIGN = {'output_code_remapping', 'ifeval_json_format', 'ifeval_english_lowercase', 'structured_response_default', 'counterfact_p131'}
assert len(MAP_PAIRS) == 38
MAP_ARMS = ('v7_auto', 'v7x_auto', 'tool_only_ref')
def keyl(k):
    return (str(k[0]).lower(), str(k[1]), str(k[2]))
GH = {a: {keyl(k): v for k, v in per_session(a, lambda d: (d.get('cost') or {}).get('gpu_hours_target')).items()} for a in MAP_ARMS}
TS = {a: {keyl(k): v for k, v in T(a).items()} for a in MAP_ARMS}
def fam_mean(arm, fam):
    xs = [TS[arm].get((fam.lower(),) + tuple(p.split(':'))) for p in MAP_PAIRS[fam]]
    return (float(np.mean(xs)), True) if all(x is not None for x in xs) else ((float(np.mean([x for x in xs if x is not None])), False) if any(x is not None for x in xs) else (None, False))
def grade(m):
    return None if m is None else '됨' if m >= 0.5 else '부분' if m >= 0.1 else '안 됨'
def sign_p(a, b, fams):
    pos = sum(1 for f in fams if a[f] > b[f]); neg = sum(1 for f in fams if a[f] < b[f]); n = pos + neg
    return {'pos': pos, 'neg': neg, 'n': n, 'p_one_sided': (sum(comb(n, i) for i in range(pos, n + 1)) / 2 ** n) if n else None}
rmap = {f: {a: dict(zip(('mean', 'complete'), fam_mean(a, f))) for a in MAP_ARMS} for f in MAP_PAIRS}
for f in rmap:
    for a in MAP_ARMS:
        rmap[f][a]['grade'] = grade(rmap[f][a]['mean'])
def range_verdict(arm, fams):
    full = [f for f in fams if rmap[f][arm]['complete'] and rmap[f]['tool_only_ref']['complete']]
    a = {f: rmap[f][arm]['mean'] for f in full}; b = {f: rmap[f]['tool_only_ref']['mean'] for f in full}
    na = sum(1 for f in full if rmap[f][arm]['grade'] == '됨'); nb = sum(1 for f in full if rmap[f]['tool_only_ref']['grade'] == '됨')
    st = sign_p(a, b, full)
    return {'families_complete': len(full), 'of': len(fams), 'done_arm': na, 'done_tool_only': nb, 'sign': st,
            'holds': (len(full) == len(fams) and na > nb and st['p_one_sided'] is not None and st['p_one_sided'] < 0.05) if full else None,
            'note': '' if len(full) == len(fams) else '과제군이 다 차지 않음: 판정 전(중간값)'}
ALL = list(MAP_PAIRS); UNSEEN = [f for f in ALL if f.lower() not in DESIGN]
GROUPS = {g: [f for f in ALL if bench(f.lower()) == g] for g in ('IWIBench', 'IFEval', 'CounterFact')}
out['range_map'] = {
    'families': rmap,
    'verdict': {arm: {'all_38': range_verdict(arm, ALL), 'unseen_33': range_verdict(arm, UNSEEN)} for arm in ('v7_auto', 'v7x_auto')},
    'by_group_descriptive': {g: {a: {'됨': sum(1 for f in fs if rmap[f][a]['grade'] == '됨'), '부분': sum(1 for f in fs if rmap[f][a]['grade'] == '부분'),
                                     '안 됨': sum(1 for f in fs if rmap[f][a]['grade'] == '안 됨'), 'measured': sum(1 for f in fs if rmap[f][a]['mean'] is not None)}
                                 for a in MAP_ARMS} for g, fs in GROUPS.items()},
    'unseen_count': len(UNSEEN)}
# cost
def arm_cost(arm, keys):
    g = [GH[arm][k] for k in keys if GH[arm].get(k) is not None]
    s = sum(1 for k in keys if TS[arm].get(k) is not None and TS[arm][k] >= 0.5)
    return {'n': len(g), 'gpu_h_median': round(float(np.median(g)), 4) if g else None, 'gpu_h_total': round(float(np.sum(g)), 4) if g else None,
            'successes': s, 'gpu_h_per_success': round(float(np.sum(g)) / s, 4) if g and s else None}
map_keys = {(f.lower(),) + tuple(p.split(':')) for f, ps in MAP_PAIRS.items() for p in ps}
both_x = sorted(k for k in map_keys if k in TS['v7x_auto'] and k in TS['tool_only_ref'])
fams17 = {keyl(k)[0] for k in ref.get('oss120b', {})} & {f.lower() for f in MAP_PAIRS}
def raw_gh(r):
    c = (r or {}).get('cost') or {}
    v = (c.get('gpu_hours_editor') or 0) + (c.get('gpu_hours_target') or 0)
    return v or None
o120 = [(keyl(k), raw_gh(ref_raw['oss120b'][k]), ref['oss120b'][k]) for k in ref.get('oss120b', {}) if keyl(k)[0] in fams17]
g120 = [g for _, g, _ in o120 if g is not None]; s120 = sum(1 for _, _, t in o120 if t >= 0.5)
c120 = {'families': len(fams17), 'sessions': len(o120), 'gpu_h_median': round(float(np.median(g120)), 4) if g120 else None,
        'successes': s120, 'gpu_h_per_success': round(float(np.sum(g120)) / s120, 4) if g120 and s120 else None,
        'note': '1.0 기록(cs103 카드). 120b는 따로 80 GiB 서버 카드가 필요하다.'}
x17 = sorted(k for k in TS['v7x_auto'] if k in map_keys and k[0] in fams17)
cx17 = arm_cost('v7x_auto', x17)
cx, cr = arm_cost('v7x_auto', both_x), arm_cost('tool_only_ref', both_x)
both7 = sorted(k for k in map_keys | set(TS['v7_auto']) if k in TS['v7_auto'] and k in TS['v7x_auto'])
c7, c7x = arm_cost('v7_auto', both7), arm_cost('v7x_auto', both7)
k3t = pooled_test({k: TS['v7x_auto'][k] for k in both7}, {k: TS['v7_auto'][k] for k in both7}, -0.10) if both7 else {'verdict': '아직 짝 없음'}
ratio = (c7x['gpu_h_total'] / c7['gpu_h_total']) if c7['gpu_h_total'] and c7x['gpu_h_total'] else None
out['cost_K'] = {
    'K1_vs_120b': {'v7x_on_120b_families': cx17, 'oss120b_1.0': c120,
                   'holds': (cx17['gpu_h_median'] is not None and c120['gpu_h_median'] is not None and cx17['gpu_h_median'] <= c120['gpu_h_median'] / 2
                             and cx17['gpu_h_per_success'] is not None and c120['gpu_h_per_success'] is not None and cx17['gpu_h_per_success'] < c120['gpu_h_per_success']),
                   'card_note': 'v7x: IWIBench·IFEval은 MLML A6000, CounterFact는 cs103. 120b: cs103.'},
    'K2_vs_tool_only': {'pairs': len(both_x), 'v7x': cx, 'tool_only_ref': cr,
                        'holds': (cx['gpu_h_per_success'] is not None and (cr['gpu_h_per_success'] is None or cx['gpu_h_per_success'] < cr['gpu_h_per_success']))
                                 if cx['successes'] else False,
                        'note': '도구만의 성공이 0이면 성공당 비용은 무한대로 본다.'},
    'K3_v7x_vs_v7': {'pairs': len(both7), 'test': k3t, 'gpu_h_ratio_total': round(ratio, 4) if ratio else None,
                     'holds': (k3t.get('holds') is True and ratio is not None and ratio <= 1 / 3)}}
# H-size: the same one-sentence tool, 2B (M3) - 120b (e120)
e120 = {}
for f in sorted({f for p in ['runs/1.1_M3e120*/result.json', 'runs_hosts/**/1.1_M3e120*/result.json'] for f in glob.glob(str(R10 / p), recursive=True)}):
    d = json.load(open(f))
    if d.get('experiment') != '1.1_M3_e120' or 'smoke' in str(d.get('run_id') or '') or d.get('test_reward') is None:
        continue
    k = (bd.task_key(d['task']), ep_of(d.get('episode_id') or d.get('episode')), str(d['seed']))
    if k not in e120 or str(d.get('started_at')) < str(e120[k]['started']):
        e120[k] = {'test': d['test_reward'], 'started': d.get('started_at')}
A2 = {k: v['test'] for k, v in M3.items()}; B120 = {k: v['test'] for k, v in e120.items()}
out['H_size'] = {'pairs': len(set(A2) & set(B120)), 'pooled': pooled_test(A2, B120, -0.10) if set(A2) & set(B120) else {'verdict': '아직 짝 없음'},
                 'per_task': table(A2, B120), 'rule': '과제의 95% 구간이 0 아래면 그 과제는 "크기 차이가 남는다"'}
(R10 / 'analysis' / '1_1_M1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print(json.dumps({'range_verdict': out['range_map']['verdict'], 'by_group': out['range_map']['by_group_descriptive'],
                  'K': {k: {kk: vv for kk, vv in v.items() if kk in ('holds', 'pairs')} for k, v in out['cost_K'].items()},
                  'oss120b_ref': c120, 'H_size_pairs': out['H_size']['pairs']}, ensure_ascii=False, default=str)[:2500])
