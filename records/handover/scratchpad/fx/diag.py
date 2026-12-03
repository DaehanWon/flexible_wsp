import sys, runpy, io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    g = runpy.run_path('../../tmp/frontier_check/frontier.py')
import numpy as np
S1, VT, v9_keys, FAM_BENCH = g['S1'], g['VT'], g['v9_keys'], g['FAM_BENCH']
pooled, boot_fam, signflip_mc, compare = g['pooled'], g['boot_fam'], g['signflip_mc'], g['compare']
FAMS40, FAMS38 = g['FAMS40'], g['FAMS38']
def dd_of(A, B, fams, keys=v9_keys):
    dd = {}
    for f in fams:
        ks = keys[f]
        if all(k in A and k in B for k in ks):
            dd[f] = np.array([A[k]-B[k] for k in ks])
    return dd
def sf_weighted(dd, n=100000, seed=20261205):
    fams = list(dd); d = np.array([dd[f].mean() for f in fams]); b = [FAM_BENCH[f] for f in fams]
    ub = sorted(set(b), key=b.index); W = np.zeros(len(fams))
    for x in ub:
        idx = [i for i in range(len(fams)) if b[i]==x]
        for i in idx: W[i] = 1/len(idx)/len(ub)
    rng = np.random.default_rng(seed); s = rng.choice((1.0,-1.0), size=(n,len(d)))
    obs = (W*d).sum()
    return float((((s*d)*W).sum(axis=1) >= obs-1e-12).mean())
print('--- sign-flip: simple vs benchmark-weighted statistic')
for nm,a,b,fams in (('v9-v8 40','v9_auto','v8_auto',FAMS40),('v9x-v8x 40','v9x_auto','v8x_auto',FAMS40),('v9-v8 38','v9_auto','v8_auto',FAMS38),('v9-best2 40','v9_auto','best2',FAMS40)):
    dd = dd_of(VT[a],VT[b],fams)
    print(nm, 'simple', signflip_mc([v.mean() for v in dd.values()]), 'weighted', sf_weighted(dd), '| sorted-order simple', signflip_mc([dd[f].mean() for f in sorted(dd)]))
    print('   LB V9P order', round(float(np.percentile(boot_fam(dd),5)),4), 'sorted', round(float(np.percentile(boot_fam({f:dd[f] for f in sorted(dd)}),5)),4))
print('--- best2 variants')
VTa = {k: VT['tool_only_ref'][k] for k in VT['tool_only_ref']}
fb = {k: max(VT['tool_only_ref'][k], VT['auto_style'].get(k, -1)) for k in VT['tool_only_ref']}
bad = {k for k,r in S1['auto_style'].items() if r['bad']}
ok_as = {k:v for k,v in VT['auto_style'].items() if k not in bad}
fb2 = {k: max(VT['tool_only_ref'][k], ok_as.get(k,-1)) for k in VT['tool_only_ref']}
for nm, B in (('fallback to tool_only when auto_style not run', fb), ('failed auto_style ignored + fallback', fb2)):
    for a in ('v9_auto','v9x_auto'):
        for fams, fn in ((FAMS40,'40'),(FAMS38,'38')):
            dd = dd_of(VT[a], B, fams)
            print(nm, a, fn, len(dd), round(pooled(dd),4), 'LB', round(float(np.percentile(boot_fam(dd),5)),4), 'p', signflip_mc([v.mean() for v in dd.values()]))
print('--- auto_style cost with ok sessions only')
gh_ok = sum(r['gpu_h'] for r in S1['auto_style'].values() if not r['bad']); gh_all = sum(r['gpu_h'] for r in S1['auto_style'].values())
print('all', gh_all, gh_all/9, 'ok', gh_ok, gh_ok/9, 'failed gpu_h', [ (':'.join(k), r['gpu_h']) for k,r in S1['auto_style'].items() if r['bad']])
print('--- section 2: one shared random stream across comparisons')
T2d, fam20 = g['T2d'], g['fam20']
rng = np.random.default_rng(20261205)
def boot_shared(dd, rng, n=10000):
    vs=[np.array([float(np.mean(x)) for x in dd.values()])]
    return np.array([np.mean([v[rng.integers(0,len(v),len(v))].mean() for v in vs]) for _ in range(n)])
for nm,a,b in (('v8-LoRA','v8_auto','lora_cd_ref'),('v8x-LoRA','v8x_auto','lora_cd_ref'),('tool-LoRA','tool_only_ref','lora_cd_ref'),('LoRA-MEMIT','lora_cd_ref','memit_chat05_ref')):
    dd = dd_of(T2d[a], T2d[b], list(fam20), fam20)
    print(nm, 'own seed', round(float(np.percentile(boot_fam(dd),5)),4), 'shared stream', round(float(np.percentile(boot_shared(dd, rng),5)),4))
rng = np.random.default_rng(20261205)
for nm,a,b in (('v8x-LoRA first','v8x_auto','lora_cd_ref'),):
    dd = dd_of(T2d[a], T2d[b], list(fam20), fam20)
    print(nm, round(float(np.percentile(boot_shared(dd, rng),5)),4))
# pair-level bootstrap for comparison
for nm,a,b in (('v8-LoRA','v8_auto','lora_cd_ref'),('v8x-LoRA','v8x_auto','lora_cd_ref')):
    ks=[k for f in fam20 for k in fam20[f]]; d=np.array([T2d[a][k]-T2d[b][k] for k in ks]); r=np.random.default_rng(20261205)
    print(nm,'pair bootstrap', round(float(np.percentile(d[r.integers(0,len(d),size=(10000,len(d)))].mean(axis=1),5)),4))
