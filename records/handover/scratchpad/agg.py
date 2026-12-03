import json, glob, statistics as st, collections
R = '/data/daehan/Flexible_WSP/1.0/runs'
med = lambda x: st.median(x) if x else None
mean = lambda x: sum(x) / len(x) if x else None
V9RUN = lambda r: r.startswith('1.1_V9E_cf') or r.startswith('1.1_M1v9d_') or r == '1.1_M1fast_B'
ARMS = [
    ('v9', lambda r, a: a == 'v9_auto' and V9RUN(r)),
    ('v9x', lambda r, a: a == 'v9x_auto' and (V9RUN(r) or r == '1.1_M1fast_A')),
    ('v9f', lambda r, a: a == 'v9f_auto'),
    ('v9g', lambda r, a: a == 'v9g_auto'),
    ('v9g0', lambda r, a: a == 'v9g0_auto'),
    ('v9g40', lambda r, a: a == 'v9g40_auto'),
    ('v9r', lambda r, a: a == 'v9r_auto'),
    ('v9r0', lambda r, a: a == 'v9r0_auto'),
    ('lora_cd', lambda r, a: a == 'lora_cd_ref' and r == '1.1_LORA_lr2e4'),
    ('lora_ours', lambda r, a: a == 'lora_ours_ref' and r == '1.1_LORA_lr2e4'),
    ('memit_chat', lambda r, a: a == 'memit_chat_ref' and r == '1.1_MEMIT_cfg'),
    ('memit_chatw', lambda r, a: a == 'memit_chatw_ref' and r == '1.1_MEMIT_cfg'),
    ('memit_chat05', lambda r, a: a == 'memit_chat05_ref' and r in ('1.1_MEMIT_cfg', '1.1_MEMIT_FC_c051')),
    ('alpha_chat', lambda r, a: a == 'alphaedit_chat_ref' and r == '1.1_MEMIT_cfg'),
    ('alpha_chatw', lambda r, a: a == 'alphaedit_chatw_ref' and r == '1.1_MEMIT_cfg'),
    ('alpha_chat05', lambda r, a: a == 'alphaedit_chat05_ref' and r in ('1.1_MEMIT_cfg', '1.1_MEMIT_FC_c051')),
    ('tool_only', lambda r, a: a == 'tool_only_ref' and r.startswith('1.1_V9E_cf')),
    ('v8', lambda r, a: a == 'v8_auto' and r.startswith('1.1_V9E_cf')),
]
rows = collections.defaultdict(list)
splits = collections.Counter(); miss = collections.Counter(); perTok = collections.Counter()
for f in sorted(glob.glob(R + '/1.1_*/sessions/*/result.json')):
    run = f.split('/')[-4]
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if d.get('status') != 'ok':
        continue
    for name, pred in ARMS:
        if pred(run, str(d.get('arm'))):
            c = d.get('cost') or {}
            det = d.get('detail') or {}
            key = (d.get('task'), str(d.get('episode_id', d.get('episode'))), d.get('seed'))
            fl = c.get('target_flops'); ti = c.get('target_tokens_in'); to = c.get('target_tokens_out')
            if fl is None: miss[name] += 1
            elif ti is not None and (ti + to) > 0: perTok[(name, round(fl / (ti + to) / 1e9, 4))] += 1
            splits[(name, d.get('split'))] += 1
            rows[name].append(dict(run=run, key=key, fl=fl, ti=ti, to=to, gh=c.get('gpu_hours_target'), wall=c.get('wall_clock_s'),
                                   test=d.get('test_reward'), dev=d.get('dev_reward_final'), tsucc=d.get('test_target_success'),
                                   ckept=d.get('test_control_kept'), cp=det.get('cost_parts'), chosen=det.get('chosen'),
                                   lora=det.get('lora'), ef=c.get('editor_flops'), sid=d.get('session_id')))
print('SPLITS', dict(splits)); print('MISSING_FLOPS', dict(miss)); print('FLOPS_PER_TOKEN_1e9', dict(perTok))
print('\nTABLE arm n medFLOPs(1e15) medTin medTout medGPUh meanTest medTest meanDev')
for name, _ in ARMS:
    L = rows[name]
    if not L: print(name, 0); continue
    print(name, len(L), round(med([x['fl'] for x in L if x['fl']]) / 1e15, 3), med([x['ti'] for x in L]), med([x['to'] for x in L]),
          round(med([x['gh'] for x in L]), 4), round(mean([x['test'] for x in L if x['test'] is not None]), 3),
          round(med([x['test'] for x in L if x['test'] is not None]), 3),
          round(mean([x['dev'] for x in L if x['dev'] is not None]), 3), 'runs', dict(collections.Counter(x['run'] for x in L)))

def by_key(L):
    m = collections.defaultdict(list)
    for x in L: m[x['key']].append(x)
    return m

def matched(name, ref):
    A, B = by_key(rows[name]), by_key(rows[ref])
    ks = sorted(set(A) & set(B), key=str)
    if not ks: print('  ', name, 'vs', ref, ': no matched pairs'); return
    rf, rg, dt, at, bt = [], [], [], [], []
    for k in ks:
        af = med([x['fl'] for x in A[k]]); bf = med([x['fl'] for x in B[k]])
        ag = med([x['gh'] for x in A[k]]); bg = med([x['gh'] for x in B[k]])
        a_t = mean([x['test'] for x in A[k]]); b_t = mean([x['test'] for x in B[k]])
        rf.append(af / bf); rg.append(ag / bg); dt.append(a_t - b_t); at.append(a_t); bt.append(b_t)
    print('  ', name, 'vs', ref, 'n_pairs', len(ks), 'FLOPs ratio med', round(med(rf), 3), 'min', round(min(rf), 3), 'max', round(max(rf), 3),
          '| GPUh ratio med', round(med(rg), 3), 'min', round(min(rg), 3), 'max', round(max(rg), 3),
          '| test', round(mean(at), 3), 'vs', round(mean(bt), 3), 'diff', round(mean(dt), 3),
          '| lower FLOPs in', sum(r < 1 for r in rf), 'lower GPUh in', sum(r < 1 for r in rg), 'both', sum(a < 1 and b < 1 for a, b in zip(rf, rg)))
    if len(ks) <= 16:
        for k, a, b, c in zip(ks, rf, rg, dt): print('      ', k[0], 'ep' + k[1], 's' + str(k[2]), 'F', round(a, 2), 'G', round(b, 2), 'dTest', round(c, 3))
    else:
        print('      tasks:', dict(collections.Counter(k[0] for k in ks)))

print('\nMATCHED vs v9')
for name, _ in ARMS:
    if name != 'v9' and rows[name]: matched(name, 'v9')
print('\nMATCHED vs lora_cd')
for name, _ in ARMS:
    if name != 'lora_cd' and rows[name]: matched(name, 'lora_cd')
print('\nMATCHED vs v9x'); [matched(n, 'v9x') for n in ('v9f', 'v9g', 'v9g0', 'v9g40', 'lora_cd', 'memit_chat05', 'alpha_chat05')]
print('\nMATCHED v9g vs v9g0 / v9r vs v9r0 / memit05 vs v8'); matched('v9g', 'v9g0'); matched('v9g40', 'v9g0'); matched('v9r', 'v9r0')

print('\nLORA detail')
for name in ('lora_cd', 'lora_ours'):
    for x in rows[name]:
        cp = x['cp'] or {}; tot = x['ti'] + x['to']
        tt, tc = cp.get('train_tokens_total'), cp.get('train_tokens_to_chosen_step')
        ch = x['chosen']; lo = x['lora']
        print(name, x['key'], 'test', x['test'], 'dev', x['dev'], 'gh', x['gh'], 'tokens', x['ti'], x['to'], 'train_tok', tt, tc,
              'share_train', round(tt / tot, 3) if tt else None, 'tokens_to_chosen', tot - tt + tc if tt else None,
              'ratio_to_chosen', round((tot - tt + tc) / tot, 3) if tt else None,
              'gh_parts', {k: cp.get(k) for k in ('prepare_s', 'data_s', 'training_s_total', 'training_s_to_chosen_step', 'dev_evals_s_total')})
        print('    chosen', json.dumps(ch)[:400]); print('    lora', json.dumps(lo)[:500])

print('\nMEMIT detail (cost_parts medians)')
for name in ('memit_chat', 'memit_chatw', 'memit_chat05', 'alpha_chat', 'alpha_chatw', 'alpha_chat05'):
    L = rows[name]
    if not L: continue
    print(name, 'edit_build_s med', med([(x['cp'] or {}).get('edit_build_s') for x in L]), 'mom2 computed in', sum(bool((x['cp'] or {}).get('mom2_computed_this_session')) for x in L),
          'mom2_s', [(x['cp'] or {}).get('mom2_s_this_session') for x in L][:8], 'tasks', dict(collections.Counter(x['key'][0] for x in L)))
    print('    chosen ex', json.dumps(L[0]['chosen'])[:300])

print('\nPER-TASK for v9/v9x/v9g/lora/memit05: task -> n, medFLOPs1e15, medGPUh, meanTest')
for name in ('v9', 'v9x', 'v9f', 'v9g', 'v9g0', 'v9g40', 'v9r', 'v9r0', 'lora_cd', 'lora_ours', 'memit_chat05', 'alpha_chat05'):
    m = collections.defaultdict(list)
    for x in rows[name]: m[x['key'][0]].append(x)
    for t, L in sorted(m.items()):
        print(name, t, len(L), round(med([x['fl'] for x in L]) / 1e15, 3), round(med([x['gh'] for x in L]), 4), round(mean([x['test'] for x in L if x['test'] is not None]), 3))
