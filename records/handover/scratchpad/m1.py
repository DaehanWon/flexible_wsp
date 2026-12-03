import json,glob,os,collections,statistics as st,sys
base=sys.argv[1]
rows=[]
for f in glob.glob(base+'/1.1_M1v9e_*/sessions/*/result.json'):
    try: d=json.load(open(f))
    except Exception: continue
    c=d.get('cost') or {}
    rows.append(dict(run=f.split('/')[-4],arm=d.get('arm'),task=d.get('task'),src=d.get('task_source'),ep=d.get('episode'),seed=d.get('seed'),tr=d.get('test_reward') or 0.0,g=c.get('gpu_hours_target') or 0,status=d.get('status'),fin=d.get('finished_at')))
print(base,'sessions',len(rows),'last finish',max([r['fin'] for r in rows if r['fin']] or ['-']), collections.Counter(r['run'] for r in rows))
arms=['v9_auto','v9x_auto','v8_auto','v8x_auto','tool_only_ref','auto_style']
print('arms seen',collections.Counter(r['arm'] for r in rows)); print('errors',[(r['arm'],r['task'],r['ep']) for r in rows if r['status']!='ok'])
bp=collections.defaultdict(dict)
for r in rows: bp[(r['task'],r['ep'],r['seed'])][r['arm']]=r
full=[k for k,v in bp.items() if all(a in v for a in arms)]
print('pairs any',len(bp),'complete',len(full),'families complete',len(set(k[0] for k in full)))
m=lambda x: round(sum(x)/len(x),3) if x else None
for a in arms:
    rs=[bp[k][a] for k in full]
    print(a,'n',len(rs),'mean_tr',m([r['tr'] for r in rs]),'succ>=0.5',sum(1 for r in rs if r['tr']>=0.5),'medGPUh(other card)',round(st.median([r['g'] for r in rs]),4) if rs else None)
fam=collections.defaultdict(lambda: collections.defaultdict(list))
for k in full:
    for a in arms: fam[k[0]][a].append(bp[k][a]['tr'])
for f in sorted(fam):
    v=fam[f]; print('  %-40s n=%d '%(f,len(v['v9_auto']))+' '.join('%s=%.2f'%(a.replace('_auto','').replace('_ref',''),sum(v[a])/len(v[a])) for a in arms))
def cmp(x,yf,name):
    w=l=t=0;ds=[]
    for f,v in fam.items():
        xv=sum(v[x])/len(v[x]);yv=yf(v);ds.append(xv-yv)
        if xv>yv+1e-9:w+=1
        elif xv<yv-1e-9:l+=1
        else:t+=1
    print('family',name,'win',w,'loss',l,'tie',t,'meandiff',m(ds),'nfam',len(ds))
fm=lambda a:(lambda v:sum(v[a])/len(v[a]))
best=lambda v:max(fm('tool_only_ref')(v),fm('auto_style')(v))
cmp('v9_auto',fm('v8_auto'),'v9-v8');cmp('v9_auto',best,'v9-best2');cmp('v9x_auto',best,'v9x-best2');cmp('v8_auto',best,'v8-best2');cmp('v9x_auto',fm('v9_auto'),'v9x-v9')
print('incomplete pairs:',[(k,sorted(v.keys())) for k,v in bp.items() if k not in full][:12])
