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
for ours in ['v8_auto@FC', 'v8x_auto@FC']:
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

# family-level: v9 / v9x / v8x from the v9 evaluation (seeds 4,5; other examples of the same relation) vs MEMIT/AlphaEdit
V = load(sorted(glob.glob('1.1_V9E_cf*')))
print('\n== family-level, V9E (other examples) vs MEMIT FC')
for ours in ['v9_auto', 'v9x_auto', 'v8x_auto']:
    for arm in ['memit_chat05_ref', 'alphaedit_chat05_ref']:
        fo = {}; fm = {}
        for x in V:
            if x['arm'] == ours: fo.setdefault(x['task'], []).append(x['test'])
        for x in M:
            if x['arm'] == arm: fm.setdefault(x['task'], []).append(x['test'])
        fams = sorted(set(fo) & set(fm))
        w = sum(1 for f in fams if mean(fo[f]) > mean(fm[f]) + 1e-9); l = sum(1 for f in fams if mean(fm[f]) > mean(fo[f]) + 1e-9)
        print('%-9s vs %-22s families %d  ours %.3f theirs %.3f  W/L/T %d/%d/%d p %.6f' % (ours, arm, len(fams), mean([mean(fo[f]) for f in fams]), mean([mean(fm[f]) for f in fams]), w, l, len(fams) - w - l, sign_p(w, l)))
st_ = json.load(open('1.1_MEMIT_FC_c052/status.json'))
print('c052', st_['state'], st_['k'], st_['n'], st_['updated_at'])
