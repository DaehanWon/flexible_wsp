import json, glob, os, re, sys
from math import comb
import numpy as np
R = '/data/daehan/Flexible_WSP/1.0/runs'
FAMS = ['P103', 'P106', 'P108', 'P127', 'P136', 'P138', 'P140', 'P1412', 'P159', 'P17', 'P176', 'P178',
        'P19', 'P27', 'P276', 'P30', 'P36', 'P364', 'P37', 'P39', 'P407', 'P413', 'P495', 'P641']   # FC_PAIRS order in 1_1_M1.ipynb
FC_PAIRS = {'P103': ('3:2', '8:3'), 'P106': ('19:2', '26:3'), 'P108': ('9:2', '10:3'), 'P127': ('7:2', '10:3'),
            'P136': ('29:2', '32:3'), 'P138': ('5:2', '10:3'), 'P140': ('9:2', '10:3'), 'P1412': ('17:2', '24:3'),
            'P159': ('4:2', '5:3'), 'P17': ('10:2', '11:3'), 'P176': ('4:2', '5:3'), 'P178': ('5:2', '6:3'),
            'P19': ('10:2', '11:3'), 'P27': ('11:2', '13:3'), 'P276': ('10:2', '11:3'), 'P30': ('3:2', '4:3'),
            'P36': ('3:2', '4:3'), 'P364': ('5:2', '15:3'), 'P37': ('5:2', '6:3'), 'P39': ('16:2', '18:3'),
            'P407': ('5:2', '6:3'), 'P413': ('8:2', '15:3'), 'P495': ('17:2', '18:3'), 'P641': ('2:2', '4:3')}
KEYS = [(f, *map(int, p.split(':'))) for f in FAMS for p in FC_PAIRS[f]]
# cross-check against the MEMIT job argv
argv_pairs = set()
for run in ['1.1_MEMIT_FC_c051', '1.1_MEMIT_FC_c052']:
    a = json.load(open(f'{R}/{run}/status.json'))['job_argv']
    for x in a[a.index('--pairs') + 1].split(','):
        t, e, s = x.split(':'); argv_pairs.add((t.replace('counterfact_', ''), int(e), int(s)))
assert argv_pairs == set(KEYS), (sorted(argv_pairs ^ set(KEYS)))
ARMS = ['v8_auto', 'v8x_auto', 'tool_only_ref', 'auto_style', 'memit_chat05_ref', 'alphaedit_chat05_ref']
RUNS = {a: ['1.1_FC_cf1', '1.1_FC_cf2', '1.1_FC_cf3', '1.1_FC_cf4', '1.1_FC_cf5', '1.1_FC_cf5b', '1.1_FC_cf6'] for a in ARMS[:4]}
RUNS.update({a: ['1.1_MEMIT_FC_c051', '1.1_MEMIT_FC_c052'] for a in ARMS[4:]})
D = {a: {} for a in ARMS}
other = []
for a in ARMS:
    for run in RUNS[a]:
        for f in glob.glob(f'{R}/{run}/sessions/*/result.json'):
            d = json.load(open(f))
            if d.get('arm') != a or d.get('rule_source') != 'description' or 'smoke' in f:
                continue
            t = str(d['task']).replace('counterfact_', '')
            k = (t, int(str(d['episode']).split('/')[-1]), int(d['seed']))
            if k not in set(KEYS):
                continue
            if k in D[a] and str(d.get('started_at')) >= str(D[a][k]['started_at']):
                continue
            d['_run'] = run
            D[a][k] = d
# any other session (any run) of any arm on these keys, for the "ours" search
pat = re.compile(r'__counterfact_(P\d+)__tes(\d+)__s(\d+)__(.+)$')
for dd in glob.glob(f'{R}/*/sessions/*'):
    m = pat.search(os.path.basename(dd))
    if m and (m.group(1), int(m.group(2)), int(m.group(3))) in set(KEYS) and dd.split('/')[-3] not in sum(RUNS.values(), []):
        other.append((dd.split('/')[-3], m.group(4)))
def tr(d):
    return 0.0 if (d.get('status') != 'ok' or d.get('test_reward') is None) else float(d['test_reward'])
T = {a: {k: tr(D[a][k]) for k in D[a]} for a in ARMS}
out = {'n_sessions': {a: len(D[a]) for a in ARMS}, 'other_runs_on_keys': sorted(set(other))}
# per arm summary
summ = {}
for a in ARMS:
    ks = [k for k in KEYS if k in D[a]]
    tts = [D[a][k].get('test_target_success') for k in ks]
    bg = [((D[a][k].get('test_detail') or {}).get('by_group') or {}) for k in ks]
    def agg(g, field):
        return sum((b.get(g) or {}).get(field, 0) for b in bg)
    gh = [(D[a][k].get('cost') or {}).get('gpu_hours_target') for k in ks]
    fl = [(D[a][k].get('cost') or {}).get('target_flops') for k in ks]
    ghb = [((D[a][k].get('detail') or {}).get('cost_parts') or {}).get('gpu_hours_edit_build') for k in ks]
    succ = sum(1 for k in ks if T[a][k] >= 0.5)
    noedit = sum(1 for k in ks if D[a][k].get('status') != 'ok' or D[a][k].get('test_reward') is None)
    fm = {f: float(np.mean([T[a][(f, *map(int, p.split(':')))] for p in FC_PAIRS[f]])) for f in FAMS if all((f, *map(int, p.split(':'))) in T[a] for p in FC_PAIRS[f])}
    summ[a] = {'n': len(ks), 'no_edit': noedit, 'mean_test': round(float(np.mean([T[a][k] for k in ks])), 4),
               'target_success_mean': round(float(np.mean([x or 0 for x in tts])), 4),
               'pairs_test_ge_0.5': succ, 'families_done_ge_0.5': sum(1 for v in fm.values() if v >= 0.5), 'families_n': len(fm),
               'test_control_kept_mean': round(float(np.mean([D[a][k].get('test_control_kept') or 0 for k in ks])), 4),
               'nearby_retained/base': (agg('nearby_controls', 'retained'), agg('nearby_controls', 'base_successes')),
               'nearby_success/count': (agg('nearby_controls', 'successes'), agg('nearby_controls', 'count')),
               'general_retained/base': (agg('general_controls', 'retained'), agg('general_controls', 'base_successes')),
               'gpu_h_median': round(float(np.median(gh)), 4), 'gpu_h_mean': round(float(np.mean(gh)), 4), 'gpu_h_total': round(float(np.sum(gh)), 3),
               'gpu_h_edit_build_median': (round(float(np.median([x for x in ghb if x is not None])), 4) if any(x is not None for x in ghb) else None),
               'flops_median_e15': round(float(np.median(fl)) / 1e15, 4), 'flops_total_e15': round(float(np.sum(fl)) / 1e15, 3),
               'gpu_h_per_success': (round(float(np.sum(gh)) / succ, 4) if succ else None),
               'flops_per_success_e15': (round(float(np.sum(fl)) / 1e15 / succ, 3) if succ else None),
               'kl_median': round(float(np.median([D[a][k].get('control_next_token_kl') or 0 for k in ks])), 5),
               'runs': sorted({D[a][k]['_run'] for k in ks})}
    summ[a]['_fm'] = fm
out['summary'] = {a: {k: v for k, v in s.items() if k != '_fm'} for a, s in summ.items()}
# verdicts: family-cluster bootstrap (one benchmark -> resample the 24 families), sign test over families with different means
SEED, NB = 20261205, 10000
def boot_fam(dd):
    rng = np.random.default_rng(SEED)
    v = np.array([float(np.mean(x)) for x in dd.values()], float)
    o = np.empty(NB)
    for i in range(NB):
        o[i] = v[rng.integers(0, len(v), len(v))].mean()
    return o
def verdict(A, B):
    fa, fb = summ[A]['_fm'], summ[B]['_fm']
    full = [f for f in FAMS if f in fa and f in fb]
    dd = {f: np.array([T[A][(f, *map(int, p.split(':')))] - T[B][(f, *map(int, p.split(':')))] for p in FC_PAIRS[f]]) for f in full}
    lo = float(np.percentile(boot_fam(dd), 5))
    pos = sum(1 for f in full if fa[f] > fb[f]); neg = sum(1 for f in full if fa[f] < fb[f]); n = pos + neg
    p = sum(comb(n, i) for i in range(pos, n + 1)) / 2 ** n if n else None
    ppos = sum(1 for k in KEYS if T[A][k] > T[B][k]); pneg = sum(1 for k in KEYS if T[A][k] < T[B][k])
    na = sum(1 for f in full if fa[f] >= 0.5); nb = sum(1 for f in full if fb[f] >= 0.5)
    return {'families': len(full), 'fam_win': pos, 'fam_tie': len(full) - n, 'fam_loss': neg, 'sign_p_one_sided': p,
            'pair_win': ppos, 'pair_tie': len(KEYS) - ppos - pneg, 'pair_loss': pneg,
            'mean_diff': round(float(np.mean([float(np.mean(x)) for x in dd.values()])), 4), 'lower95_one_sided': round(lo, 4),
            'done_A': na, 'done_B': nb, 'holds': bool(lo > 0 and p is not None and p < 0.05)}
out['verdicts'] = {f'{A} - {B}': verdict(A, B) for A, B in [('v8_auto', 'memit_chat05_ref'), ('v8_auto', 'alphaedit_chat05_ref'),
                                                          ('v8x_auto', 'memit_chat05_ref'), ('v8x_auto', 'alphaedit_chat05_ref'),
                                                          ('alphaedit_chat05_ref', 'memit_chat05_ref'),
                                                          ('tool_only_ref', 'memit_chat05_ref'), ('auto_style', 'memit_chat05_ref'),
                                                          ('tool_only_ref', 'alphaedit_chat05_ref'), ('auto_style', 'alphaedit_chat05_ref')]}
# per family table
out['families'] = {f: {a: round(summ[a]['_fm'].get(f, float('nan')), 3) for a in ARMS} for f in FAMS}
# relation names
out['relation_prompt'] = {}
for f in FAMS:
    k = (f, *map(int, FC_PAIRS[f][0].split(':')))
    b = ((D['memit_chat05_ref'][k].get('detail') or {}).get('baseline') or {}).get('requested_rewrite') or {}
    out['relation_prompt'][f] = b.get('prompt')
# MEMIT/AlphaEdit diagnostics
diag = {}
for a in ARMS[4:]:
    zs, nl, lay, mom = [], [], [], []
    for k in KEYS:
        b = (D[a][k].get('detail') or {}).get('baseline') or {}
        z = b.get('z_opt') or {}
        zs.append(z)
        nl.append(b.get('request_prompt_target_nll') or {})
        for L in b.get('layers') or []:
            lay.append(L)
        mom.append((b.get('mom2') or {}).get('computed_now'))
    ratio = [z['z_err_after_install'] / z['delta_norm'] for z in zs if z.get('delta_norm')]
    diag[a] = {'stop_reason': {r: sum(1 for z in zs if z.get('stop_reason') == r) for r in {z.get('stop_reason') for z in zs}},
               'delta_norm_median': round(float(np.median([z.get('delta_norm') for z in zs])), 1),
               'z_err_after_over_delta_median': round(float(np.median(ratio)), 3),
               'nll_before_median': round(float(np.median([x.get('before') for x in nl if x.get('before') is not None])), 2),
               'nll_after_median': round(float(np.median([x.get('after_install') for x in nl if x.get('after_install') is not None])), 2),
               'layer_req_over_postnorm_median': round(float(np.median([L['z_err'] / L['post_norm_out_norm'] for L in lay if L.get('post_norm_out_norm')])), 3),
               'layer_moved_over_postnorm_median': round(float(np.median([L['moved_norm'] / L['post_norm_out_norm'] for L in lay if L.get('post_norm_out_norm') and L.get('moved_norm') is not None])), 3),
               'layer_moved_cos_median': round(float(np.median([L['moved_cos_requested'] for L in lay if L.get('moved_cos_requested') is not None])), 3),
               'mom2_computed_now': sum(1 for m in mom if m)}
out['diag'] = diag
# test answers for reading
rows = []
for k in KEYS:
    r = {'key': f'{k[0]} ep{k[1]} s{k[2]}'}
    for a in ['v8_auto', 'memit_chat05_ref', 'alphaedit_chat05_ref']:
        tto = (D[a][k].get('test_target_outputs') or [{}])[0]
        r[a] = {'test': T[a][k], 'q': tto.get('question'), 'out': (tto.get('output') or '')[:220], 'orig': (tto.get('original_output') or '')[:220], 'succ': tto.get('success')}
    b = ((D['memit_chat05_ref'][k].get('detail') or {}).get('baseline') or {}).get('requested_rewrite') or {}
    r['new'], r['true'], r['subject'] = b.get('target_new'), b.get('target_true'), b.get('subject')
    rows.append(r)
out['rows'] = rows
# v8 sessions where test was 0 to note
json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
