import sys,random,json,glob,datetime as dt; sys.path.insert(0,'/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad')
from load import *
S=[d for d in load() if d.get('status')=='ok']
KS=[-3,-2,-1,0,1,2,3,4]
print('=== 1 rescue rate: generated best dev < 0.75 (v8+v9 full sweeps), or no generated edit')
R1=collections.defaultdict(lambda:[0,0,0])
for d in S:
    if d['arm'] not in('v8_auto','v9_auto'): continue
    ws=d['detail'].get('write_summaries') or {}
    k=d['task_source']; R1[k][0]+=1
    if 'generated' not in ws: R1[k][2]+=1
    elif ws['generated']['best_dev_reward']<0.75: R1[k][1]+=1
for k,v in R1.items(): print(k,'n',v[0],'gen dev<0.75',v[1],'no generated edit',v[2],f'-> pool written share {(v[1]+v[2])/v[0]:.2f}')
print('\n=== 2 hill-climb sweep from k=0 (0,1 then improving direction, stop at first drop; range -2..2 and -3..4)')
for lo,hi in ((-2,2),(-3,4)):
    H=collections.defaultdict(lambda:[0,0,0,0.0,0.0,0])
    for d in S:
        ws=d['detail'].get('write_summaries') or {}
        for name,sm in ws.items():
            dr=sm['dev_rewards']
            if len(dr)!=8: continue
            r=dict(zip(KS,dr)); t=sm['timing_s']
            ev=[0,1]
            if r[1]>r[0]:
                k=2
                while k<=hi:
                    ev.append(k)
                    if r[k]<r[k-1]: break
                    k+=1
            else:
                k=-1
                while k>=lo:
                    ev.append(k)
                    if r[k]<r[k+1]: break
                    k-=1
            best=max(dr); key=(d['task_source'],name)
            H[key][0]+=1
            H[key][1]+= (max(r[k] for k in ev)>=best-1e-9)
            inst=d['edits'][-1]['strength_k'] if d['detail'].get('chosen')==name else None
            if inst is not None:
                H[key][5]+=1; H[key][2]+=(inst in ev)
            H[key][3]+=len(ev); H[key][4]+=sum(t.get(f'dev_k{k}',0) for k in ev)
    for k in sorted(H):
        v=H[k]; print((lo,hi),k,'n',v[0],'reaches global best dev',v[1],'| installed k evaluated',v[2],'/',v[5],'| mean evals',round(v[3]/v[0],2),'mean sweep s',round(v[4]/v[0],1))
print('\n=== 3 one-subject rules: form-bound questions that name the subject / used for training')
F=collections.defaultdict(list)
for d in S:
    sf=d['detail'].get('subject_filter') or {}
    if sf.get('subject'):
        F[(d['arm'],d['task_source'])].append((sf['form_questions_naming_it'],sf['kept_after_contrast'],sf['to_controls'],d['detail']['generation']['n_lines_pos'],len(d['detail'].get('examples') or [])))
for k in sorted(F): r=F[k]; print(k,'n',len(r),'form lines',round(mean([x[3] for x in r]),1),'naming subject',round(mean([x[0] for x in r]),1),'kept for training',round(mean([x[1] for x in r]),1),'sent to controls',round(mean([x[2] for x in r]),1),'examples',round(mean([x[4] for x in r]),1))
ns=collections.Counter((d['arm'],d['task_source'],bool((d['detail'].get('subject_filter') or {}).get('subject'))) for d in S if d['detail'].get('subject_filter'))
print('subject found:',dict(ns))
print('\n=== 4 rewrites needed? best of rule+fixed frames >= 0.9 on dev targets')
W4=collections.defaultdict(lambda:[0,0,0,0])
for d in S:
    ti=d['detail'].get('teacher_instruction')
    if not ti or d['arm'] not in('v8_auto','v9_auto'): continue
    sc=ti['dev_instructed_success']; nr=ti.get('n_rewrites_parsed',0); nfix=len(sc)-1-nr
    m=max(sc[:1+nfix]); key=d['task_source']; W4[key][0]+=1
    if m>=0.9:
        W4[key][1]+=1; W4[key][2]+=(ti['chosen_index']>nfix)
    else: W4[key][3]+=(max(sc)>m+1e-9)
for k,v in W4.items(): print(k,'n',v[0],'rule+fixed>=0.9 (skip rewrites):',v[1],'of those a rewrite was still chosen:',v[2],'| below 0.9 and a rewrite improves:',v[3],'of',v[0]-v[1])
print('\n=== 5 job start -> first session start (model load etc.), and jobs per GPU overlap')
R='/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0'
jobs=[]
for base in('runs','runs_hosts'):
    for mf in glob.glob(f'{R}/{base}/1.1_*/manifest.json'):
        run=mf.split('/')[-2]
        if not run.startswith(PRE): continue
        try: m=json.load(open(mf)); stt=json.load(open(mf.replace('manifest','status')))
        except Exception: continue
        ss=sorted([d for d in S if d['_run']==run],key=lambda d:d['started_at'])
        if not ss: continue
        t0=dt.datetime.fromisoformat(m['attempts'][-1]['started_at']); t1=dt.datetime.fromisoformat(ss[0]['started_at'])
        fin=stt.get('finished_at') or stt.get('updated_at')
        gaps=[(dt.datetime.fromisoformat(b['started_at'])-dt.datetime.fromisoformat(a['finished_at'])).total_seconds() for a,b in zip(ss,ss[1:])]
        jobs.append((run,base,(t1-t0).total_seconds(),len(m['attempts']),tuple(m.get('gpus') or []),t0,dt.datetime.fromisoformat(fin) if fin else None,stt.get('gpu_util_mean'),stt.get('gpu_type'),mean(gaps) if gaps else None,len(ss)))
for j in sorted(jobs):
    ov=sum(1 for o in jobs if o is not j and set(o[4])&set(j[4]) and o[6] and j[6] and o[5]<j[6] and j[5]<o[6])
    print(j[0],j[1],'attempts',j[3],'load->first session s',round(j[2]),'| overlapping listed jobs on same gpu',ov,'| util',j[7],j[8],'| mean gap between sessions',None if j[9] is None else round(j[9],1),'| sessions',j[10])
print('\n=== 6 paired v8 - v8x test reward (sign-flip permutation, two-sided)')
SS=[d for d in S if not d['_noscore'] and d['_grp'] in('FC','M1NF')]
idx={(d['_grp'],d['_host'],d['task'],d['episode'],d['seed'],d['arm']):d for d in SS}
def perm(x,n=20000):
    random.seed(0); m=abs(sum(x)/len(x)); c=0
    for _ in range(n):
        s=sum(v if random.random()<0.5 else -v for v in x)/len(x)
        c+= abs(s)>=m-1e-12
    return c/n
for grp,src in (('M1NF','ifeval_short'),('FC','ifeval_short'),('FC','counterfact'),('FC','iwibench')):
    for fld in('test_reward','test_target_success','test_control_kept'):
        x=[(d[fld] or 0)-(idx[k[:5]+('v8x_auto',)][fld] or 0) for k,d in idx.items() if k[5]=='v8_auto' and k[0]==grp and d['task_source']==src and k[:5]+('v8x_auto',) in idx]
        print(grp,src,fld,'n',len(x),f'mean diff {sum(x)/len(x):+.3f} p {perm(x):.3f}')
x=[(d['test_reward'] or 0)-(idx[k[:5]+('v8x_auto',)]['test_reward'] or 0) for k,d in idx.items() if k[5]=='v8_auto' and d['task_source']=='ifeval_short' and k[:5]+('v8x_auto',) in idx]
print('IFEval pooled (NF+FC) n',len(x),f'mean diff {sum(x)/len(x):+.3f} p {perm(x):.3f}')
print('\n=== 7 train seconds per step; tokens per session')
T7=collections.defaultdict(list); TK=collections.defaultdict(list)
for d in S:
    for name,sm in (d['detail'].get('write_summaries') or {}).items():
        e=[e for e in d['edits']]
        st=40 if d['arm'] in('v8x_auto','v9x_auto') else 200
        T7[(d['_host'],d['task_source'],st)].append(sm['timing_s']['train']/st)
    TK[(d['arm'],d['task_source'])].append((d['cost']['target_tokens_in']+d['cost']['target_tokens_out'],d['cost']['target_tokens_out'],d['budget_used']['target_tokens']))
for k in sorted(T7): print(k,len(T7[k]),f'{mean(T7[k]):.2f} s/step (med {med(T7[k]):.2f})')
for k in sorted(TK): print(k,len(TK[k]),'tokens in+out',round(mean([x[0] for x in TK[k]])),'out',round(mean([x[1] for x in TK[k]])),'charged',round(mean([x[2] for x in TK[k]])))
