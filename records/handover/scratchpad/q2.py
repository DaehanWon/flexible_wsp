import json,glob,os,collections,subprocess,statistics as st
R='/data/daehan/Flexible_WSP/1.0/runs'
print(subprocess.run('TZ=Asia/Seoul date',shell=True,capture_output=True,text=True).stdout.strip())
def load(pat):
    out=[]
    for f in glob.glob(f'{R}/{pat}/sessions/*/result.json'):
        try: j=json.load(open(f))
        except Exception: continue
        if j.get('status')!='ok' or j.get('split')!='test': continue
        out.append(j)
    return out
def key(j): return (j['task'],j['episode'],j['seed'])
def gh(j):
    c=j.get('cost') or {}
    return c.get('gpu_hours_target')
def table(name,rows):
    by=collections.defaultdict(dict)
    for j in rows: by[j['arm']][key(j)]=j
    print('==',name)
    for a,d in sorted(by.items()):
        t=[x['test_reward'] or 0 for x in d.values()]
        g=[gh(x) for x in d.values() if gh(x) is not None]
        print(f'  {a}: n={len(t)} test_mean={st.mean(t):.3f} works={sum(v>=0.5 for v in t)} gh_med={st.median(g) if g else None}')
    return by
m=table('MEMIT_FC',load('1.1_MEMIT_FC_c05*'))
fc=table('FC_cf (final check, CounterFact)',load('1.1_FC_cf*'))
v9=table('V9E_cf',load('1.1_V9E_cf*'))
ours={}
for src in (fc,v9):
    for a,d in src.items():
        for k,j in d.items(): ours.setdefault(a,{})[k]=j
for ma,md in m.items():
    for oa in sorted(ours):
        ks=[k for k in md if k in ours[oa]]
        if not ks: continue
        a=[md[k]['test_reward'] or 0 for k in ks]; b=[ours[oa][k]['test_reward'] or 0 for k in ks]
        w=sum(y>x for x,y in zip(a,b)); l=sum(y<x for x,y in zip(a,b))
        fam=collections.defaultdict(list)
        for k,x,y in zip(ks,a,b): fam[k[0]].append(y-x)
        fw=sum(st.mean(v)>0 for v in fam.values()); fl=sum(st.mean(v)<0 for v in fam.values())
        print(f'PAIR {ma} vs {oa}: n={len(ks)} base={st.mean(a):.3f} ours={st.mean(b):.3f} pair win:loss={w}:{l} families={len(fam)} fam win:loss={fw}:{fl}')
g=table('v9g A/B',load('1.1_M1v9g_*'))
table('v9r A/B',load('1.1_M1v9r_*'))
table('fast A/B',load('1.1_M1fast_*'))
for d in ('1.1_STACK_check9','1.1_SLEEP_decide','1.1_M1v9g_A','1.1_M1v9g_B','1.1_V9E_cf5','1.1_V9E_cf6','1.1_MEMIT_FC_c052','1.1_M1v9r_B','1.1_M1fast_B'):
    try:
        p=json.load(open(f'{R}/{d}/progress.json')); print(d,'progress',{k:v for k,v in p.items() if not isinstance(v,(list,dict))})
    except Exception as e: print(d,'no progress',e)
print(sorted(x for x in os.listdir(R) if x.startswith('1.1_') and any(s in x for s in ('RANGE','STEER','T2','CONS','LORA_FC','v9gp','v9p','v9r2','M3ref','SLEEP'))))
try:
    s=json.load(open(f'{R}/1.1_STACK_check9/stack_check.json'))
    print('STACK keys',list(s.keys()))
    for k,v in s.items():
        if not isinstance(v,(list,dict)) or len(json.dumps(v))<600: print(' ',k,json.dumps(v,ensure_ascii=False)[:600])
except Exception as e: print('stack',e)
