import json,glob,os,statistics as st,subprocess,collections
R='/data/daehan/Flexible_WSP/1.0/runs'
print('NOW', subprocess.run("TZ=Asia/Seoul date '+%m-%d %H:%M KST'",shell=True,capture_output=True,text=True).stdout.strip())
rows=[]
runinfo={}
for rd in sorted(glob.glob(R+'/1.1_*')):
    run=os.path.basename(rd)
    sd=glob.glob(rd+'/sessions/*/')
    fs=glob.glob(rd+'/sessions/*/result.json')
    if not sd and not fs: continue
    st_=[];fn=[]
    for f in fs:
        try: d=json.load(open(f))
        except Exception as e: continue
        c=d.get('cost') or {}
        td=d.get('test_detail') or {}; bg=(td.get('by_group') or {})
        nb=bg.get('nearby_controls') or {}
        det=d.get('detail') or {}
        rows.append(dict(run=run,arm=d.get('arm'),task=d.get('task'),src=d.get('task_source'),ep=d.get('episode'),seed=d.get('seed'),
            tr=d.get('test_reward'),ts=d.get('test_target_success'),ck=d.get('test_control_kept'),dev=d.get('dev_reward_final'),
            g=(c.get('gpu_hours_target') or 0),ge=(c.get('gpu_hours_editor') or 0),status=d.get('status'),
            nb_base=nb.get('base_successes'),nb_ret=nb.get('retained'),kl=d.get('control_next_token_kl'),
            s=d.get('started_at'),f=d.get('finished_at'),det=det,wall=(c.get('wall_clock_s'))))
        if d.get('started_at'): st_.append(d['started_at'])
        if d.get('finished_at'): fn.append(d['finished_at'])
    runinfo[run]=(len(fs),len(sd),min(st_)[5:16] if st_ else '-',max(fn)[5:16] if fn else '-')
print('== RUNS (results, session dirs, first start, last finish) recent')
for r,v in runinfo.items():
    if v[3]>='12-02T20' or v[0]<v[1]: print(r,v)
def R0(x): return 0.0 if x is None else x
def med(x): return round(st.median(x),4) if x else None
def mean(x): return round(sum(x)/len(x),3) if x else None
def key(r): return (r['task'],r['ep'],r['seed'])
# ---- V9E
print('== V9E CounterFact evaluation')
E=[r for r in rows if r['run'].startswith('1.1_V9E_cf')]
arms=['v9_auto','v9x_auto','v8_auto','v8x_auto','tool_only_ref','auto_style']
bp=collections.defaultdict(dict)
for r in E: bp[key(r)][r['arm']]=r
full=[k for k,v in bp.items() if all(a in v for a in arms)]
print('pairs any',len(bp),'pairs complete(6 arms)',len(full),'families',len(set(k[0] for k in full)))
for a in arms:
    rs=[bp[k][a] for k in full]
    al=[r for r in E if r['arm']==a]
    succ=sum(1 for r in rs if R0(r['tr'])>=0.5)
    nbb=sum(r['nb_base'] or 0 for r in rs); nbr=sum(r['nb_ret'] or 0 for r in rs)
    print(a,'n_all',len(al),'n_full',len(rs),'mean_tr',mean([R0(r['tr']) for r in rs]),'succ>=0.5',succ,'tgt',mean([R0(r['ts']) for r in rs]),'ctl',mean([R0(r['ck']) for r in rs]),
      'medGPUh',med([r['g'] for r in rs]),'GPUh/succ',round(sum(r['g'] for r in rs)/succ,3) if succ else None,'nearby',nbr,'/',nbb,'err',sum(1 for r in al if r['status']!='ok'),'medKL',med([r['kl'] for r in rs if r['kl'] is not None]))
fam=collections.defaultdict(lambda: collections.defaultdict(list))
for k in full:
    for a in arms: fam[k[0]][a].append(R0(bp[k][a]['tr']))
def cmpf(x,yfun,name):
    w=l=t=0;ds=[]
    for f,v in fam.items():
        xv=sum(v[x])/len(v[x]); yv=yfun(v); ds.append(xv-yv)
        if xv>yv+1e-9:w+=1
        elif xv<yv-1e-9:l+=1
        else:t+=1
    print('family cmp',name,'win',w,'loss',l,'tie',t,'meandiff',mean(ds),'nfam',len(ds))
fm=lambda a:(lambda v:sum(v[a])/len(v[a]))
cmpf('v9_auto',fm('v8_auto'),'v9-v8'); cmpf('v9x_auto',fm('v9_auto'),'v9x-v9')
best=lambda v:max(sum(v['tool_only_ref'])/len(v['tool_only_ref']),sum(v['auto_style'])/len(v['auto_style']))
cmpf('v9_auto',best,'v9-best2'); cmpf('v9x_auto',best,'v9x-best2'); cmpf('v8_auto',best,'v8-best2')
# ---- design pairs
print('== DESIGN pairs')
src={'v9_auto':['1.1_M1v10d_cfA','1.1_M1v10d_cfB','1.1_M1fast_B'],'v9x_auto':['1.1_M1fast_A','1.1_M1fast_B'],'v9f_auto':['1.1_M1fast_A','1.1_M1fast_B'],
 'v9r_auto':['1.1_M1v9r_A','1.1_M1v9r_B'],'v9r0_auto':['1.1_M1v9r_A','1.1_M1v9r_B'],
 'v9g_auto':['1.1_M1v9g_A','1.1_M1v9g_B'],'v9g0_auto':['1.1_M1v9g_A','1.1_M1v9g_B'],'v9g40_auto':['1.1_M1v9g_A','1.1_M1v9g_B'],
 'v9p_auto':['1.1_M1v9p_A','1.1_M1v9p_B'],'v9gp_auto':['1.1_M1v9p_A','1.1_M1v9p_B'],
 'lora_cd_ref':['1.1_LORA_lr2e4','1.1_LORA_design11'],'lora_ours_ref':['1.1_LORA_lr2e4'],
 'steer_edit_ref':['1.1_STEER_A','1.1_STEER_B'],'steer_diffmean_ref':['1.1_STEER_A','1.1_STEER_B'],
 'memit_chat05_ref':['1.1_MEMIT_cfg'],'alphaedit_chat05_ref':['1.1_MEMIT_cfg'],'memit_chat_ref':['1.1_MEMIT_cfg'],'alphaedit_chat_ref':['1.1_MEMIT_cfg'],'memit_chatw_ref':['1.1_MEMIT_cfg'],'alphaedit_chatw_ref':['1.1_MEMIT_cfg']}
D=collections.defaultdict(dict)
for r in rows:
    if r['arm'] in src and r['run'] in src[r['arm']]: D[key(r)][r['arm']]=r
for k in sorted(D):
    print(k)
    for a,r in D[k].items():
        x=''
        if r['arm'].startswith('v9r'):
            v=r['det'].get('v9r') or {}
            x=' rounds=%s stop=%s'%(len(v.get('stack') or []),str(v.get('stop_reason'))[:60])
        if r['arm'] in('v9p_auto','v9gp_auto'): x=' tp='+json.dumps(r['det'].get('timing_prepare'))[:300]
        if r['det'].get('pool_skipped') is not None: x+=' pool='+str(r['det'].get('pool_skipped'))[:40]
        print('   %-22s tr=%s tgt=%s ctl=%s dev=%s gpuh=%.4f nb=%s/%s st=%s%s'%(a,r['tr'],r['ts'],None if r['ck'] is None else round(r['ck'],3),None if r['dev'] is None else round(r['dev'],3),r['g'],r['nb_ret'],r['nb_base'],r['status'],x))
def matched(a,b,filt=None,label=''):
    ks=[k for k in D if a in D[k] and b in D[k] and (filt is None or filt(k))]
    if not ks: print('matched',a,b,label,'n=0'); return
    print('matched %s vs %s %s n=%d  mean_tr %s vs %s | medGPUh %s vs %s | wins %d losses %d'%(a,b,label,len(ks),mean([R0(D[k][a]['tr']) for k in ks]),mean([R0(D[k][b]['tr']) for k in ks]),med([D[k][a]['g'] for k in ks]),med([D[k][b]['g'] for k in ks]),
      sum(1 for k in ks if R0(D[k][a]['tr'])>R0(D[k][b]['tr'])+1e-9),sum(1 for k in ks if R0(D[k][a]['tr'])<R0(D[k][b]['tr'])-1e-9)))
cf=lambda k:k[0].startswith('counterfact'); ncf=lambda k:not cf(k)
for a,b in [('v9x_auto','v9_auto'),('v9f_auto','v9_auto'),('v9f_auto','v9x_auto'),('v9r_auto','v9_auto'),('v9r_auto','v9r0_auto'),('v9r0_auto','v9_auto'),('v9r_auto','v9x_auto'),
            ('v9_auto','lora_cd_ref'),('v9x_auto','lora_cd_ref'),('v9f_auto','lora_cd_ref'),('v9r_auto','lora_cd_ref'),('lora_ours_ref','lora_cd_ref'),('v9_auto','lora_ours_ref'),
            ('v9g_auto','v9_auto'),('v9g0_auto','v9_auto'),('v9g40_auto','v9_auto'),('v9g_auto','v9x_auto'),('v9g_auto','lora_cd_ref'),('v9gp_auto','v9_auto'),('v9p_auto','v9_auto'),('v9gp_auto','lora_cd_ref'),
            ('v9_auto','steer_edit_ref'),('v9_auto','steer_diffmean_ref'),('v9x_auto','steer_edit_ref'),
            ('v9_auto','memit_chat05_ref'),('v9_auto','alphaedit_chat05_ref'),('v9x_auto','memit_chat05_ref'),('v9x_auto','alphaedit_chat05_ref')]:
    matched(a,b); matched(a,b,cf,'[CF]'); matched(a,b,ncf,'[nonCF]')
# ---- LoRA cost three readings
print('== LoRA cost readings (lr 2e-4 runs incl. later ones)')
for r in rows:
    if r['arm'] in('lora_cd_ref','lora_ours_ref') and r['run']!='1.1_LORA_lr1e3':
        cp=r['det'].get('cost_parts') or {}; lo=r['det'].get('lora') or {}
        ch=(lo.get('chosen') or {}); cks=lo.get('checkpoints') or []
        de=cp.get('dev_evals_s') or []
        full_=r['g']; tt=cp.get('gpu_hours_training_total'); tc=cp.get('gpu_hours_training_to_chosen_step')
        if tt is None: print(r['run'],r['arm'],key(r),'no cost_parts'); continue
        ki=ch.get('k'); step=ch.get('step')
        later=sum(de[(ki+1):])/3600 if ki is not None else 0
        tochosen=full_-tt+tc-later
        tochosen_audit=full_-tt+tc
        short=full_-tt*0.5-sum(de[5:])/3600 if (step or 999)<=200 else full_
        lc=lo.get('loss_curve') or []
        print('%s %-14s %s tr=%s dev=%s step=%s full=%.4f short200=%.4f tochosen=%.4f (audit-formula %.4f) arm_h=%s ce25_last=%s restore=%s'%(r['run'],r['arm'],key(r),r['tr'],None if r['dev'] is None else round(r['dev'],3),step,full_,short,tochosen,tochosen_audit,cp.get('gpu_hours_arm'),(lc[-1].get('ce_mean25') if lc else None),(lo.get('hook_check') or {}).get('restore_max_abs_diff_vs_before_training')))
# ---- MEMIT cfg
print('== MEMIT_cfg by arm')
M=[r for r in rows if r['run']=='1.1_MEMIT_cfg']
for a in sorted(set(r['arm'] for r in M)):
    rs=[r for r in M if r['arm']==a]
    print(a,'n',len(rs),'target_succ_sum',sum(R0(r['ts']) for r in rs),'mean_tr',mean([R0(r['tr']) for r in rs]),'nearby',sum(r['nb_ret'] or 0 for r in rs),'/',sum(r['nb_base'] or 0 for r in rs),'medGPUh',med([r['g'] for r in rs]),[(r['task'],r['ep'],r['tr']) for r in rs])
# ---- other finished runs generic
print('== OTHER runs generic per arm')
for pre in ['1.1_RANGE_','1.1_MEMIT_FC_','1.1_LORA_FC','1.1_LORA_design11','1.1_STEER_','1.1_T2_','1.1_M3pref','1.1_M1v9g_','1.1_M1v9p_']:
    rs=[r for r in rows if r['run'].startswith(pre)]
    by=collections.defaultdict(list)
    for r in rs: by[(r['run'],r['arm'])].append(r)
    for k,v in sorted(by.items(),key=lambda kv:(kv[0][0],str(kv[0][1]))):
        print(k,'n',len(v),'mean_tr',mean([R0(r['tr']) for r in v]),'tgt',mean([R0(r['ts']) for r in v]),'medGPUh',med([r['g'] for r in v]),'nearby',sum(r['nb_ret'] or 0 for r in v),'/',sum(r['nb_base'] or 0 for r in v),[(r['task'][-28:],r['ep'],r['seed'],None if r['tr'] is None else round(r['tr'],3),round(r['g'],3)) for r in v])
print('== compact status')
for rd in sorted(glob.glob(R+'/1.1_*')):
    p=rd+'/status.json'
    if os.path.exists(p):
        try: d=json.load(open(p))
        except: continue
        if (d.get('updated_at') or '')>='2026-12-02T23:30':
            print(os.path.basename(rd),d.get('state'),'|',d.get('stage'),'| k/n',d.get('k'),d.get('n'),'| start',(d.get('started_at') or '')[5:16],'upd',(d.get('updated_at') or '')[5:16],'| gT',d.get('gpu_hours_target'),'gE',d.get('gpu_hours_editor'))
    rp=rd+'/result.json'
    if 'M3p' in rd and os.path.exists(rp):
        d=json.load(open(rp)); c=d.get('cost') or {}
        if d.get('task'): print('   M3 result',os.path.basename(rd),'tr',d.get('test_reward'),'gT',c.get('gpu_hours_target'),'gE',c.get('gpu_hours_editor'))
p=R+'/1.1_STACK_check9/stack_check.json'
if os.path.exists(p):
    d=json.load(open(p)); print('STACK keys',list(d.keys()))
    for k in ['summary','verdict','solo','solo_reproduction','by_n','retention']:
        if k in d: print('STACK',k,json.dumps(d[k],ensure_ascii=False)[:2500])
for g in ['/1.1_T2*/*.json','/1.1_RANGE_prompt*/diag_ceiling.json']:
    for p in glob.glob(R+g):
        if p.endswith('status.json') or p.endswith('manifest.json') or p.endswith('progress.json'): continue
        print(p[len(R):],open(p).read()[:1500])
print('NOW2', subprocess.run("TZ=Asia/Seoul date '+%m-%d %H:%M KST'",shell=True,capture_output=True,text=True).stdout.strip())
