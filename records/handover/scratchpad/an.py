import json,glob,os,statistics as st,subprocess
from collections import defaultdict
R='/data/daehan/Flexible_WSP/1.0/runs/'
print('NOW',subprocess.run('TZ=Asia/Seoul date',shell=True,capture_output=True,text=True).stdout.strip())
def load(pats):
    D=defaultdict(list)
    for p in pats:
        for f in glob.glob(R+p+'/sessions/*/result.json'):
            try: r=json.load(open(f))
            except Exception as e: continue
            if r.get('status')!='ok' or r.get('split')!='test' or r.get('test_reward') is None: continue
            c=r['cost']
            D[(r['arm'],(r['task'],r['episode'],r['seed']))].append(dict(t=r['test_reward'],g=c['gpu_hours_target'],f=c['target_flops']/1e15,run=r['run_id'],dev=r.get('dev_reward_final'),
               nb=(r['test_detail']['by_group'].get('nearby_controls') or {}),tt=r.get('test_target_success'),fin=r.get('finished_at')))
    return D
def arms(D): return sorted({a for a,_ in D})
def pairs(D,a): return {p for (x,p) in D if x==a}
def one(D,a,p): return D[(a,p)][-1]
def summ(D,a,ps=None):
    ps=sorted(ps if ps is not None else pairs(D,a))
    if not ps: return 'n=0'
    v=[one(D,a,p) for p in ps]
    t=[x['t'] for x in v]
    return 'n=%d mean=%.3f ok=%d/%d medGPUh=%.4f medFLOP=%.3f sumGPUh=%.3f sumFLOP=%.2f'%(len(t),st.mean(t),sum(x>=0.5 for x in t),len(t),st.median(x['g'] for x in v),st.median(x['f'] for x in v),sum(x['g'] for x in v),sum(x['f'] for x in v))
def cmp(DA,a,DB,b):
    ps=sorted(pairs(DA,a)&pairs(DB,b))
    if not ps: print('   ',a,'vs',b,'common=0'); return
    ta=[one(DA,a,p)['t'] for p in ps]; tb=[one(DB,b,p)['t'] for p in ps]
    w=sum(x>y+1e-9 for x,y in zip(ta,tb)); l=sum(y>x+1e-9 for x,y in zip(ta,tb))
    fam=defaultdict(lambda:[[],[]])
    for p,x,y in zip(ps,ta,tb): fam[p[0]][0].append(x); fam[p[0]][1].append(y)
    fw=sum(st.mean(v[0])>st.mean(v[1])+1e-9 for v in fam.values()); fl=sum(st.mean(v[1])>st.mean(v[0])+1e-9 for v in fam.values())
    ga=[one(DA,a,p) for p in ps]; gb=[one(DB,b,p) for p in ps]
    rg=st.median(x['g']/y['g'] for x,y in zip(ga,gb)); rf=st.median(x['f']/y['f'] for x,y in zip(ga,gb))
    both=sum(x['g']<y['g'] and x['f']<y['f'] for x,y in zip(ga,gb))
    print('    %s vs %s: common=%d mean %.3f vs %.3f | ok %d vs %d | pair W/T/L(%s) %d/%d/%d | family(%d) W/L %d/%d | medratio GPUh %.3f FLOP %.3f | both-lower %d/%d'%(a,b,len(ps),st.mean(ta),st.mean(tb),sum(x>=.5 for x in ta),sum(x>=.5 for x in tb),a,w,len(ps)-w-l,l,len(fam),fw,fl,rg,rf,both,len(ps)))
print('===== MEMIT final comparison')
M=load(['1.1_MEMIT_FC_c05*']); FC=load(['1.1_FC_cf*']); V=load(['1.1_V9E_cf*'])
for a in arms(M):
    print(a,summ(M,a)); 
    for run in ['1.1_MEMIT_FC_c051','1.1_MEMIT_FC_c052']:
        ps=[p for p in pairs(M,a) if one(M,a,p)['run']==run]; print('   ',run,summ(M,a,ps))
    nb=[one(M,a,p)['nb'] for p in pairs(M,a)]
    print('    nearby retained %d / base %d'%(sum(x.get('retained',0) for x in nb),sum(x.get('base_successes',0) for x in nb)))
    for b in ['v8_auto','v8x_auto','tool_only_ref','auto_style']: cmp(FC,b,M,a)
    for b in ['v9_auto','v9x_auto']: cmp(V,b,M,a)
print('  FC arms on memit-pair set (both memit arms done):')
both=pairs(M,'memit_chat05_ref')&pairs(M,'alphaedit_chat05_ref')
for b in arms(FC): print('   ',b,summ(FC,b,pairs(FC,b)&both))
for a in arms(M): print('   ',a,summ(M,a,both&pairs(FC,'v8_auto')))
for b in ['v8_auto','v8x_auto']:
    nb=[one(FC,b,p)['nb'] for p in pairs(FC,b)&both]; print('    ',b,'nearby retained %d / base %d'%(sum(x.get('retained',0) for x in nb),sum(x.get('base_successes',0) for x in nb)))
# cost per success
for D,a in [(M,'memit_chat05_ref'),(M,'alphaedit_chat05_ref'),(FC,'v8_auto'),(FC,'v8x_auto')]:
    ps=pairs(D,a)&both&pairs(FC,'v8_auto'); v=[one(D,a,p) for p in ps]; s=sum(x['t']>=.5 for x in v)
    print('    per-success %s: n=%d succ=%d GPUh/succ=%s FLOP/succ=%s'%(a,len(v),s,('%.3f'%(sum(x['g'] for x in v)/s)) if s else 'inf',('%.2f'%(sum(x['f'] for x in v)/s)) if s else 'inf'))
print('===== V9E (six-arm complete pairs)')
A6=['v9_auto','v9x_auto','v8_auto','v8x_auto','tool_only_ref','auto_style']
c6=set.intersection(*[pairs(V,a) for a in A6]); print('complete pairs',len(c6),'families',len({p[0] for p in c6}))
for a in A6:
    print(a,'all:',summ(V,a),'| complete:',summ(V,a,c6))
    nb=[one(V,a,p)['nb'] for p in c6]; print('    nearby retained %d / base %d'%(sum(x.get('retained',0) for x in nb),sum(x.get('base_successes',0) for x in nb)))
cmp(V,'v9_auto',V,'v8x_auto'); cmp(V,'v9_auto',V,'tool_only_ref'); cmp(V,'v9_auto',V,'auto_style'); cmp(V,'v9x_auto',V,'v9_auto')
print('===== design-pair arms')
Dn=load(['1.1_M1v9g_*','1.1_M1v9r_*','1.1_M1fast_*','1.1_M1v9d_devL','1.1_M1v10d_cf[AB]','1.1_LORA_lr2e4'])
for a in arms(Dn): print(a,summ(Dn,a))
for a,b in [('v9g_auto','v9_auto'),('v9g_auto','v9x_auto'),('v9g0_auto','v9g_auto'),('v9g40_auto','v9g_auto'),('v9g_auto','lora_cd_ref'),('v9x_auto','lora_cd_ref'),('v9_auto','lora_cd_ref'),('v9r_auto','v9r0_auto'),('v9r_auto','v9_auto'),('v9f_auto','v9x_auto'),('v9f_auto','v9_auto'),('v9x_auto','v9_auto'),('lora_ours_ref','lora_cd_ref')]:
    cmp(Dn,a,Dn,b)
for a in ['v9g_auto','v9g0_auto','v9g40_auto','v9r_auto','v9r0_auto']:
    for p in sorted(pairs(Dn,a)):
        x=one(Dn,a,p); print('   ',a,p,'test %.3f dev %s GPUh %.3f FLOP %.3f'%(x['t'],x['dev'],x['g'],x['f']))
print('===== progress')
for d in sorted(glob.glob(R+'1.1_*')):
    try:
        s=json.load(open(d+'/status.json'))
        if s.get('state')=='running' or (s.get('updated_at','')>'2026-12-02T23:30'): print(os.path.basename(d),s.get('state'),s.get('k'),'/',s.get('n'),'start',s.get('started_at'),'upd',s.get('updated_at'))
    except Exception as e: pass
print('===== stack')
s=json.load(open(R+'1.1_STACK_check9/stack_check.json'))
for k in s:
    if k not in('sessions','args','rows','script_sha256'): print(k,'=',json.dumps(s[k],ensure_ascii=False)[:1500])
print('===== sleep evidence')
e=json.load(open(R+'1.1_SLEEP_decide/evidence.json'))
def show(d,depth=0,pre=''):
    for k,v in d.items():
        if isinstance(v,dict) and depth<1: print(pre+k+':'); show(v,depth+1,pre+'  ')
        else: print(pre+k,'=',json.dumps(v,ensure_ascii=False)[:700])
show(e)
d=json.load(open(R+'1.1_SLEEP_decide/decisions.json'))
for name,dd in d['deciders'].items():
    print('DECIDER',name,'rank',dd.get('rank'),dd.get('rank_why',''))
    for r in dd['rules']: print('   ',r['id'],r['session_id'].split('__')[1],r['action'],r['weight'],r.get('source'),'|',r.get('why') or r.get('reason'))
