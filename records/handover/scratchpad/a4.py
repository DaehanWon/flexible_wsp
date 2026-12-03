import sys; sys.path.insert(0,'/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad')
from load import *
S=[d for d in load() if d.get('status')=='ok' and not d['_noscore'] and d['_grp'] in('FC','M1NF')]
idx={}
for d in S: idx[(d['_grp'],d['_host'],d['task'],d['episode'],d['seed'],d['arm'])]=d
KS=[-3,-2,-1,0,1,2,3,4]
def near(d):
    g=((d.get('test_detail') or {}).get('by_group') or {}).get('nearby_controls')
    return (g.get('retained',0),g.get('base_successes',0)) if g else (0,0)
def fin_ce(d):
    e=d['edits'][-1]; cv=e['fit']['loss_curve']; return mean([p['ce'] for p in cv[-2:]]), mean([p['kl'] for p in cv[-2:]])
rows=[]
for (grp,h,t,e,s,arm),d in idx.items():
    if arm!='v8_auto': continue
    x=idx.get((grp,h,t,e,s,'v8x_auto'))
    if not x: continue
    b=[idx.get((grp,h,t,e,s,a)) for a in('tool_only_ref','auto_style')]
    bb=max([o['test_reward'] or 0 for o in b if o] or [float('nan')])
    ws=d['detail']['write_summaries']; g=ws.get('generated'); p=ws.get('pool')
    xs=x['detail']['write_summaries']; xg=xs.get('generated') or xs.get('pool')
    r=dict(grp=grp,src=d['task_source'],task=t,ep=e,v8=d['test_reward'] or 0,v8x=x['test_reward'] or 0,base=bb,
           v8t=d['test_target_success'],v8xt=x['test_target_success'],v8c=d['test_control_kept'],v8xc=x['test_control_kept'],
           chosen=d['detail']['chosen'],k8=d['edits'][-1]['strength_k'],kx=x['edits'][-1]['strength_k'],
           n8=(g or {}).get('n_examples'),nx=(xs.get('generated') or {}).get('n_examples'),
           dev8=d['dev_reward_final'],devx=x['dev_reward_final'],
           gdev8=max(g['dev_rewards']) if g else None, gdev8_012=max(g['dev_rewards'][3:6]) if g else None, gdev8_m1_2=max(g['dev_rewards'][2:6]) if g else None,
           gdev8_k0=g['dev_rewards'][3] if g else None,
           near8=near(d),nearx=near(x),ce8=fin_ce(d),cex=fin_ce(x),xchosen=x['detail'].get('chosen'))
    rows.append(r)
def summ(name,rs):
    if not rs: print(name,'n 0'); return
    n=len(rs)
    print(f"{name}: n {n} | test v8 {mean([r['v8'] for r in rs]):.3f} v8x {mean([r['v8x'] for r in rs]):.3f} diff {mean([r['v8']-r['v8x'] for r in rs]):+.3f} | base(better) {mean([r['base'] for r in rs]):.3f} | target v8 {mean([r['v8t'] for r in rs]):.3f} v8x {mean([r['v8xt'] for r in rs]):.3f} | ctrl kept v8 {mean([r['v8c'] for r in rs]):.3f} v8x {mean([r['v8xc'] for r in rs]):.3f} | nearby kept v8 {sum(r['near8'][0] for r in rs)}/{sum(r['near8'][1] for r in rs)} v8x {sum(r['nearx'][0] for r in rs)}/{sum(r['nearx'][1] for r in rs)} | dev v8 {mean([r['dev8'] for r in rs]):.3f} v8x {mean([r['devx'] for r in rs]):.3f}")
for key in (('M1NF','ifeval_short'),('FC','ifeval_short'),('FC','iwibench'),('FC','counterfact')):
    rs=[r for r in rows if (r['grp'],r['src'])==key]
    print('\n#####',key)
    summ('all',rs)
    summ('  v8 chose generated',[r for r in rs if r['chosen']=='generated'])
    summ('  v8 chose pool',[r for r in rs if r['chosen']=='pool'])
    summ('  v8 chose generated & k in 0..2',[r for r in rs if r['chosen']=='generated' and r['k8'] in(0,1,2)])
    summ('  v8 chose generated & k<0 or >2',[r for r in rs if r['chosen']=='generated' and r['k8'] not in(0,1,2)])
    g=[r for r in rs if r['gdev8'] is not None]
    print(f"  DEV decomposition (n {len(g)}): v8 final {mean([r['dev8'] for r in g]):.3f} | v8 generated only, 8 strengths {mean([r['gdev8'] for r in g]):.3f} | generated, k -1..2 {mean([r['gdev8_m1_2'] for r in g]):.3f} | generated, k 0..2 {mean([r['gdev8_012'] for r in g]):.3f} | generated k=0 only {mean([r['gdev8_k0'] for r in g]):.3f} | v8x actual {mean([r['devx'] for r in g]):.3f}")
    print(f"  examples trained v8 {mean([r['n8'] for r in rs]):.0f} v8x {mean([r['nx'] for r in rs]):.0f}; final CE v8 {mean([r['ce8'][0] for r in rs]):.3f} v8x {mean([r['cex'][0] for r in rs]):.3f}; final KL v8 {mean([r['ce8'][1] for r in rs]):.3f} v8x {mean([r['cex'][1] for r in rs]):.3f}")
    print('  installed k v8',dict(sorted(collections.Counter(r['k8'] for r in rs).items())),'v8x',dict(sorted(collections.Counter(r['kx'] for r in rs).items())))
    if key[1]!='counterfact':
        for r in sorted(rs,key=lambda r:(r['task'],r['ep'])):
            print(f"    {r['task'][:32]:32} ep{r['ep']:<3} v8 {r['v8']:.2f} (t {r['v8t']:.2f} c {r['v8c']:.2f}; {r['chosen'][:4]} k{r['k8']:+d} n{r['n8']} dev {r['dev8']:.2f} gdev {r['gdev8']}) | v8x {r['v8x']:.2f} (t {r['v8xt']:.2f} c {r['v8xc']:.2f}; k{r['kx']:+d} n{r['nx']} dev {r['devx']:.2f}) | base {r['base']:.2f}")
# CF: v8x target vs control vs nearby
print('\n### CounterFact FC: by installed k of v8x')
rs=[r for r in rows if r['src']=='counterfact']
for k in (0,1,2): summ(f'  v8x k={k}',[r for r in rs if r['kx']==k])
