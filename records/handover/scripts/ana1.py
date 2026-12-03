import json, glob, os, subprocess, statistics as st
from math import comb
os.chdir('/data/daehan/Flexible_WSP/1.0/runs')
print(subprocess.run(['date'], capture_output=True, text=True, env={'TZ': 'Asia/Seoul'}).stdout.strip())

def load(runs):
    out = []
    for r in runs:
        for f in glob.glob(r + '/sessions/*/result.json'):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            if d.get('status') != 'ok' or d.get('split') != 'test':
                continue
            c = d.get('cost') or {}
            out.append(dict(run=r, arm=d['arm'], task=d['task'], ep=d['episode'], seed=d['seed'],
                            key=(d['task'], d['episode'], d['seed']), test=d.get('test_reward'),
                            ts=d.get('test_target_success'), ck=d.get('test_control_kept'),
                            gpu=(c.get('gpu_hours_target') or 0) + (c.get('gpu_hours_editor') or 0),
                            fl=((c.get('target_flops') or 0) + (c.get('editor_flops') or 0)) / 1e15,
                            dev=d.get('dev_reward_final'), detail=d.get('detail') or {}))
    return out

def table(rows):
    T = {}
    for x in rows:
        T.setdefault(x['key'], {}).setdefault(x['arm'], []).append(x)
    return T

def mean(v):
    return sum(v) / len(v) if v else float('nan')

def sign_p(w, l):
    n = w + l
    if n == 0:
        return float('nan')
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n

# ---------------- MEMIT final comparison ----------------
M = load(['1.1_MEMIT_FC_c051', '1.1_MEMIT_FC_c052'])
O = load(sorted(glob.glob('1.1_V9E_cf*')) + sorted(glob.glob('1.1_FC_cf*')))
TM = table(M)
TO = {}
for x in O:
    src = 'FC' if x['run'].startswith('1.1_FC_') else 'V9E'
    TO.setdefault(x['key'], {}).setdefault(x['arm'] + '@' + src, []).append(x)
print('\n== MEMIT final comparison: sessions', len(M), 'pairs', len(TM))
for arm in ['memit_chat05_ref', 'alphaedit_chat05_ref']:
    xs = [x for x in M if x['arm'] == arm]
    succ = sum(1 for x in xs if x['test'] >= 0.5)
    g = sum(x['gpu'] for x in xs); fl = sum(x['fl'] for x in xs)
    print(arm, 'n', len(xs), 'mean test %.3f' % mean([x['test'] for x in xs]), 'succ', succ,
          'ts %.3f' % mean([x['ts'] for x in xs]), 'ck %.3f' % mean([x['ck'] for x in xs if x['ck'] is not None]),
          'med gpu %.4f' % st.median([x['gpu'] for x in xs]), 'med fl %.3f' % st.median([x['fl'] for x in xs]),
          'tot gpu %.3f' % g, 'gpu/succ', (g / succ if succ else 'inf'), 'fl/succ', (fl / succ if succ else 'inf'))
for ours in ['v9_auto@V9E', 'v9x_auto@V9E', 'v8_auto@V9E', 'v8x_auto@V9E', 'v8_auto@FC', 'v8x_auto@FC', 'tool_only_ref@FC']:
    for arm in ['memit_chat05_ref', 'alphaedit_chat05_ref']:
        keys = [k for k in TM if arm in TM[k] and ours in TO.get(k, {})]
        w = l = t = 0
        fam = {}
        for k in keys:
            a = mean([x['test'] for x in TM[k][arm]]); b = mean([x['test'] for x in TO[k][ours]])
            if b > a + 1e-9: w += 1
            elif a > b + 1e-9: l += 1
            else: t += 1
            fam.setdefault(k[0], []).append((b, a))
        fw = fl_ = ft = 0
        for f, v in fam.items():
            b = mean([p[0] for p in v]); a = mean([p[1] for p in v])
            if b > a + 1e-9: fw += 1
            elif a > b + 1e-9: fl_ += 1
            else: ft += 1
        ob = [mean([x['test'] for x in TO[k][ours]]) for k in keys]
        oa = [mean([x['test'] for x in TM[k][arm]]) for k in keys]
        og = [mean([x['gpu'] for x in TO[k][ours]]) for k in keys]
        of = [mean([x['fl'] for x in TO[k][ours]]) for k in keys]
        ag = [mean([x['gpu'] for x in TM[k][arm]]) for k in keys]
        af = [mean([x['fl'] for x in TM[k][arm]]) for k in keys]
        osucc = sum(1 for v in ob if v >= 0.5); asucc = sum(1 for v in oa if v >= 0.5)
        print('%-16s vs %-22s pairs %2d  ours %.3f (succ %d)  theirs %.3f (succ %d)  pair W/L/T %d/%d/%d  fam W/L/T %d/%d/%d p_fam %.5f  ours med gpu %.4f fl %.3f | theirs med gpu %.4f fl %.3f | ours gpu/succ %.4f fl/succ %.3f | theirs gpu/succ %s' % (
            ours, arm, len(keys), mean(ob), osucc, mean(oa), asucc, w, l, t, fw, fl_, ft, sign_p(fw, fl_),
            st.median(og) if og else float('nan'), st.median(of) if of else float('nan'),
            st.median(ag) if ag else float('nan'), st.median(af) if af else float('nan'),
            sum(og) / osucc if osucc else float('nan'), sum(of) / osucc if osucc else float('nan'),
            ('%.4f' % (sum(ag) / asucc)) if asucc else 'inf'))
# MEMIT vs AlphaEdit control kept on succeeded
for arm in ['memit_chat05_ref', 'alphaedit_chat05_ref']:
    xs = [x for x in M if x['arm'] == arm and x['test'] >= 0.5]
    print('succeeded', arm, [(x['task'], x['ep'], x['seed'], x['test'], x['ck']) for x in xs])
# our neighbour kept on same pairs
for ours in ['v9_auto@V9E', 'v8_auto@FC']:
    ks = [k for k in TM if ours in TO.get(k, {})]
    print('ctrl kept', ours, '%.3f' % mean([mean([x['ck'] for x in TO[k][ours] if x['ck'] is not None]) for k in ks]))
for arm in ['memit_chat05_ref', 'alphaedit_chat05_ref']:
    print('ctrl kept', arm, '%.3f' % mean([x['ck'] for x in M if x['arm'] == arm and x['ck'] is not None]))

# ---------------- V9E overall ----------------
V = load(sorted(glob.glob('1.1_V9E_cf*')))
TV = table(V)
arms6 = ['v9_auto', 'v9x_auto', 'v8_auto', 'v8x_auto', 'tool_only_ref', 'auto_style']
full = [k for k in TV if all(a in TV[k] for a in arms6)]
print('\n== V9E sessions', len(V), 'pairs with all six', len(full))
for a in arms6:
    vals = [mean([x['test'] for x in TV[k][a]]) for k in full]
    print(a, 'mean %.3f' % mean(vals), 'succ %d/%d' % (sum(1 for v in vals if v >= 0.5), len(vals)),
          'med gpu %.4f' % st.median([mean([x['gpu'] for x in TV[k][a]]) for k in full]),
          'med fl %.3f' % st.median([mean([x['fl'] for x in TV[k][a]]) for k in full]))

# ---------------- design-pair checks ----------------
D = load(['1.1_M1fast_A', '1.1_M1fast_B', '1.1_M1v9g_A', '1.1_M1v9g_B', '1.1_M1v9r_A', '1.1_M1v9r_B',
          '1.1_M1v10d_cfA', '1.1_M1v10d_cfB', '1.1_M1v9d_devL', '1.1_LORA_lr2e4', '1.1_MEMIT_cfg'])
TD = table(D)
print('\n== design-pair sessions', len(D))
arms = sorted(set(x['arm'] for x in D))
for a in arms:
    xs = [x for x in D if x['arm'] == a]
    print('%-24s n %2d mean %.3f med gpu %.4f med fl %.3f runs %s' % (a, len(xs), mean([x['test'] for x in xs]),
          st.median([x['gpu'] for x in xs]), st.median([x['fl'] for x in xs]), sorted(set(x['run'] for x in xs))))
def pair(a, b):
    ks = [k for k in TD if a in TD[k] and b in TD[k]]
    if not ks:
        return
    va = [mean([x['test'] for x in TD[k][a]]) for k in ks]; vb = [mean([x['test'] for x in TD[k][b]]) for k in ks]
    ga = [mean([x['gpu'] for x in TD[k][a]]) for k in ks]; gb = [mean([x['gpu'] for x in TD[k][b]]) for k in ks]
    fa = [mean([x['fl'] for x in TD[k][a]]) for k in ks]; fb = [mean([x['fl'] for x in TD[k][b]]) for k in ks]
    both = sum(1 for i in range(len(ks)) if ga[i] < gb[i] and fa[i] < fb[i])
    print('%-14s vs %-14s pairs %d  test %.3f vs %.3f  gpu ratio med %.2f  fl ratio med %.2f  both-lower %d/%d  keys %s' % (
        a, b, len(ks), mean(va), mean(vb), st.median([ga[i] / gb[i] for i in range(len(ks))]),
        st.median([fa[i] / fb[i] for i in range(len(ks))]), both, len(ks),
        ['%s:%s:%s=%.2f/%.2f' % (k[0].replace('counterfact_', '').replace('ifeval_', ''), k[1], k[2], va[i], vb[i]) for i, k in enumerate(ks)]))
for a in ['v9g_auto', 'v9g0_auto', 'v9g40_auto', 'v9f_auto', 'v9r_auto', 'v9r0_auto', 'v9x_auto']:
    for b in ['v9_auto', 'v9x_auto', 'lora_cd_ref']:
        if a != b:
            pair(a, b)
pair('v9r_auto', 'v9r0_auto')
# v9g detail: chosen path
for x in D:
    if x['arm'] == 'v9g_auto':
        dd = x['detail']
        ks = [k for k in dd.keys()][:40]
        print('v9g', x['task'], x['ep'], x['seed'], 'test %.3f gpu %.4f fl %.3f' % (x['test'], x['gpu'], x['fl']), 'detail keys', ks)
        break
