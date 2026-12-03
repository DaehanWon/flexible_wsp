import json,glob,os,collections,statistics as st
R='/data/daehan/Flexible_WSP/1.0/runs'
rows=[]
for f in sorted(glob.glob(R+'/1.1*/sessions/*/result.json')):
    try: r=json.load(open(f))
    except Exception: continue
    arm=r.get('arm') or ''
    if r.get('status')!='ok' or not any(arm.startswith(p) for p in ('v7','v8','v9','v10','auto_style','tool_only')): continue
    run=f.split('/')[-4]
    calls=r.get('tool_calls') or []
    wes=[c for c in calls if c['name']=='write_edit' and isinstance(c.get('returned_summary'),dict)]
    if not wes: continue
    wall=r['budget_used']['wall_clock_s']
    dev=tr=te=ct=0.0; nk=0; perk=[]
    for c in wes:
        t=c['returned_summary'].get('timing_s') or {}
        for k,v in t.items():
            if k.startswith('dev_k'): dev+=v; nk+=1; perk.append(v)
            elif k=='train': tr+=v
            elif k=='teacher_and_negatives': te+=v
            elif k=='controls': ct+=v
    last=calls[-1]; post=wall-(last['t']+last['seconds'])
    inst=[c for c in calls if c['name']=='install']
    ck=inst[-1]['args']['k'] if inst else None
    eid=inst[-1]['args']['edit_id'] if inst else None
    w=[c for c in wes if c['returned_summary'].get('edit_id')==eid]
    s=w[0]['returned_summary'] if w else None
    rows.append(dict(run=run,arm=arm,task=r.get('task'),src=r.get('task_source'),wall=wall,dev=dev,tr=tr,te=te,ct=ct,nk=nk,nw=len(wes),pre=wes[0]['t'],post=post,
        ck=ck,dr=s and s['dev_rewards'],se=s and s.get('side_effect'),test=r.get('test_reward'),devf=r.get('dev_reward_final'),
        sp=(r.get('detail') or {}).get('strength_pick',{}).get('rule'),nd=(r.get('dev_detail_final') or {}).get('target_count'),
        ndc=(r.get('dev_detail_final') or {}).get('control_denominator'),perk=perk,
        lc=[(e.get('fit') or {}).get('loss_curve') for e in r.get('edits') or []][-1:] ))
def grp(key,title,flt=lambda x:True):
    print('==',title)
    g=collections.defaultdict(list)
    for x in rows:
        if flt(x): g[key(x)].append(x)
    print('group | n | wall | pre-write | teacher+ctrl | train | dev(all k) | post(test) | dev share mean / max | s per k | n k evals | n writes')
    for k,v in sorted(g.items(),key=str):
        m=lambda a:sum(x[a] for x in v)/len(v)
        sh=[x['dev']/x['wall'] for x in v]
        pk=[p for x in v for p in x['perk']]
        print(k,'|',len(v),'|',round(m('wall')),'|',round(m('pre')),'|',round(m('te')+m('ct')),'|',round(m('tr')),'|',round(m('dev'),1),'|',round(m('post')),'|',f"{100*sum(sh)/len(sh):.1f}% / {100*max(sh):.1f}%",'|',round(sum(pk)/max(1,len(pk)),2),'|',round(m('nk'),1),'|',round(m('nw'),2))
grp(lambda x:x['arm'],'by arm, all 1.1 runs')
V9=lambda x:x['arm'].startswith('v9') or x['arm'].startswith('v10')
grp(lambda x:(x['run'][:11],x['arm']),'v9/v10 arms by run group',V9)
grp(lambda x:(x['src'],x['task'][:28] if x['src']!='counterfact' else 'cf'),'v9/v10 by task',V9)
tot=lambda a,f: sum(x[a] for x in rows if f(x))
print('v9/v10 totals: wall',round(tot('wall',V9)),'dev',round(tot('dev',V9)),'share',round(100*tot('dev',V9)/tot('wall',V9),2),'% train share',round(100*tot('tr',V9)/tot('wall',V9),1),'pre',round(100*tot('pre',V9)/tot('wall',V9),1),'te+ct',round(100*(tot('te',V9)+tot('ct',V9))/tot('wall',V9),1),'post',round(100*tot('post',V9)/tot('wall',V9),1),'n',sum(1 for x in rows if V9(x)))
print('dev sizes (targets, control denom):',collections.Counter((x['src'],x['nd'],x['ndc']) for x in rows if V9(x)).most_common(12))
print('pick rules:',collections.Counter((x['arm'],x['sp']) for x in rows if V9(x)))
KS=[-3,-2,-1,0,1,2,3,4]
vv=[x for x in rows if V9(x) and x['dr'] and len(x['dr'])==8 and x['ck'] is not None]
print('n v9 with 8 ks',len(vv))
print('chosen k hist',sorted(collections.Counter(x['ck'] for x in vv).items()))
print('argmax-dev k (first) hist',sorted(collections.Counter(KS[x['dr'].index(max(x['dr']))] for x in vv).items()))
print('n ks tied at max:',sorted(collections.Counter(sum(1 for d in x['dr'] if d>=max(x['dr'])-1e-9) for x in vv).items()))
print('chosen == argmax set member:',sum(1 for x in vv if x['dr'][KS.index(x['ck'])]>=max(x['dr'])-1e-9),'/',len(vv))
for sub in ([0,1,2],[0,1,2,3],[1,2],[-1,0,1,2,3],[2],[1],[0],[0,2],[1,3],[0,2,4]):
    loss=[x['dr'][KS.index(x['ck'])]-max(x['dr'][KS.index(k)] for k in sub) for x in vv]
    inn=sum(1 for x in vv if x['ck'] in sub)
    print('grid',sub,'chosen k inside:',inn,'/',len(vv),'| mean dev loss vs chosen',round(sum(loss)/len(loss),4),'| sessions losing >0.02:',sum(1 for l in loss if l>0.02),'| worst',round(max(loss),3))
print('mean dev reward by k',[round(sum(x['dr'][i] for x in vv)/len(vv),3) for i in range(8)])
print('mean side_effect by k',[round(sum((x['se'][i] or 0) for x in vv)/len(vv),3) for i in range(8)])
# unimodality
def unimodal(d):
    i=d.index(max(d)); return all(d[j]<=d[j+1]+1e-9 for j in range(i)) and all(d[j]>=d[j+1]-1e-9 for j in range(i,len(d)-1))
print('dev curve single-peaked:',sum(unimodal(x['dr']) for x in vv),'/',len(vv))
# training-end loss (k=0 only) vs chosen k
import math
pts=[(x['lc'][0][-1]['ce'],x['lc'][0][-1]['kl'],x['ck'],x['dr'][3]) for x in vv if x['lc'] and x['lc'][0]]
def corr(a,b):
    ma,mb=sum(a)/len(a),sum(b)/len(b); sa=math.sqrt(sum((i-ma)**2 for i in a)); sb=math.sqrt(sum((i-mb)**2 for i in b)); return sum((i-ma)*(j-mb) for i,j in zip(a,b))/(sa*sb) if sa*sb else None
print('n with loss curve',len(pts),'corr(final ce, chosen k)',corr([p[0] for p in pts],[p[2] for p in pts]),'corr(final kl, chosen k)',corr([p[1] for p in pts],[p[2] for p in pts]),'corr(final ce, dev@k0)',corr([p[0] for p in pts],[p[3] for p in pts]))
by=collections.defaultdict(list)
for p in pts: by[p[2]].append(p)
for k,v in sorted(by.items()): print(' chosen k',k,'n',len(v),'mean final ce',round(sum(p[0] for p in v)/len(v),3),'mean final kl',round(sum(p[1] for p in v)/len(v),3))
print('test reward by chosen k',{k:(len(v),round(sum(v)/len(v),3)) for k,v in sorted(collections.defaultdict(list,{k:[x['test'] for x in vv if x['ck']==k and x['test'] is not None] for k in set(x['ck'] for x in vv)}).items())})
print('example rows:')
for x in vv[:6]: print(x['run'],x['arm'],x['task'],x['wall'],x['dev'],x['ck'],x['dr'],x['se'],x['test'])
