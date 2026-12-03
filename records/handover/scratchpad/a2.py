import sys; sys.path.insert(0,'/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad')
from load import *
S=[d for d in load() if d.get('status')=='ok']
# ---------- (a) loss curves: use tool_calls records? curves only for installed edits (edits[].fit.loss_curve)
print('=== (a) loss curves of installed edits: mean CE / KL at steps, by arm-type & source')
C=collections.defaultdict(list)
for d in S:
    for e in d.get('edits') or []:
        cv=(e.get('fit') or {}).get('loss_curve')
        if not cv: continue
        kind=(e['fit'].get('positives')=='examples') and 'gen' or 'pool'
        steps=cv[-1]['step']
        C[(d['task_source'],kind,steps)].append((cv,d))
for k in sorted(C):
    cvs=[c for c,_ in C[k]]
    stepsl=sorted({p['step'] for c in cvs for p in c})
    print(k,'n',len(cvs))
    print('  step :',' '.join(f'{s:>6}' for s in stepsl))
    for fld in('ce','kl'):
        print(f'  {fld} mean:',' '.join(f"{mean([p[fld] for c in cvs for p in c if p['step']==s]):6.3f}" for s in stepsl))
        print(f'  {fld} med :',' '.join(f"{med([p[fld] for c in cvs for p in c if p['step']==s]):6.3f}" for s in stepsl))
    # first step where ce<=thr and stays (all later points <= 2*thr)
    for thr in (0.1,0.05,0.02):
        fs=[]
        for c in cvs:
            f=None
            for i,p in enumerate(c):
                if p['ce']<=thr: f=p['step']; break
            fs.append(f)
        ok=[f for f in fs if f is not None]
        print(f'  first step CE<={thr}: reached {len(ok)}/{len(fs)}; median {med(ok)}; p90 {sorted(ok)[int(0.9*(len(ok)-1))] if ok else None}; max {max(ok) if ok else None}')
    # late-window mean vs mid-window: ce at mean(steps 40-60) vs mean(steps 150-200)
    if stepsl[-1]>=199:
        a=[mean([p['ce'] for p in c if 40<=p['step']<=60]) for c in cvs]; b=[mean([p['ce'] for p in c if 80<=p['step']<=120]) for c in cvs]; z=[mean([p['ce'] for p in c if p['step']>=150]) for c in cvs]
        ka=[mean([p['kl'] for p in c if 40<=p['step']<=60]) for c in cvs]; kb=[mean([p['kl'] for p in c if 80<=p['step']<=120]) for c in cvs]; kz=[mean([p['kl'] for p in c if p['step']>=150]) for c in cvs]
        print(f'  CE window means: 40-60 {mean(a):.3f} | 80-120 {mean(b):.3f} | 150-200 {mean(z):.3f} ;  KL: {mean(ka):.3f} | {mean(kb):.3f} | {mean(kz):.3f}')
# ---------- (b) strengths
print('\n=== (b) strength sweep: dev-best k and installed k')
B=collections.defaultdict(collections.Counter); P=collections.defaultdict(collections.Counter)
sub=collections.defaultdict(lambda:[0,0,0,0,0])
for d in S:
    ws=d['detail'].get('write_summaries') or {}
    ch=d['detail'].get('chosen')
    ks_full=[-3,-2,-1,0,1,2,3,4]
    for name,sm in ws.items():
        B[(d['arm'],d['task_source'],name)][sm['best_k']]+=1
    if ch and d.get('edits'):
        k=d['edits'][-1]['strength_k']
        P[(d['arm'],d['task_source'])][k]+=1
        sm=ws[ch]; dr=sm['dev_rewards']
        if len(dr)==8:
            # would restricting sweep change the installed k's dev reward?
            key=(d['arm'],d['task_source'])
            sub[key][0]+=1
            best=max(dr)
            for i,subset in enumerate(([0,1,2],[-1,0,1,2],[-1,0,1],[0,1])):
                bs=max(dr[ks_full.index(x)] for x in subset)
                if bs>=best-1e-9 and k in subset: sub[key][i+1]+=1
for k in sorted(B): print('dev-best',k,dict(sorted(B[k].items())))
for k in sorted(P): print('installed',k,dict(sorted(P[k].items())))
print('full sweeps: n | installed k inside subset AND subset reaches the best dev reward: [0,1,2] | [-1..2] | [-1,0,1] | [0,1]')
for k in sorted(sub): print(k,sub[k])
# dev reward at each k (mean) for 8-k sweeps, generated edit
print('mean dev reward by k (generated edit, full sweeps)')
M=collections.defaultdict(list)
for d in S:
    sm=(d['detail'].get('write_summaries') or {}).get('generated')
    if sm and len(sm['dev_rewards'])==8: M[d['task_source']].append(sm['dev_rewards'])
for k in M: print(k,len(M[k]),[round(mean([r[i] for r in M[k]]),2) for i in range(8)])
# ---------- (c) questions generated vs used
print('\n=== (c) questions: asked/generated -> prefilter -> contrast kept -> used(examples); controls')
Q=collections.defaultdict(list)
for d in S:
    de=d['detail']; g=de.get('generation')
    if not g or 'n_contrast_kept' not in de: continue
    ws=de.get('write_summaries') or {}
    ne=(ws.get('generated') or {}).get('n_examples')
    Q[(d['arm'],d['task_source'])].append((g['n_lines_pos'],de.get('n_after_prefilter'),de.get('n_contrast_kept_form'),(de.get('same_subject') or {}).get('lines'),(de.get('prefix_variants') or {}).get('asked'),de['n_contrast_kept'],len(de.get('examples') or []),ne,g['n_lines_neg'],g.get('n_lines_near'),len(de.get('controls') or []), (de.get('nearby_controls') or {}).get('unchanged_kept')))
print('arm source n | form lines, after prefilter, contrast kept(form), same-subject lines, prefix asked, contrast kept total, examples, n_examples trained | ctrl lines, near lines, controls used, near kept')
for k in sorted(Q):
    r=Q[k]; print(k,len(r),'|',' '.join(f'{mean([x[i] for x in r]):.0f}' for i in range(8)),'|',' '.join(f'{mean([x[i] for x in r]):.0f}' for i in range(8,12)))
# ---------- (d) teacher selection
print('\n=== (d) teacher: v8 instruction pick (chosen_index) and v9 teacher choice')
T=collections.defaultdict(collections.Counter); T9=collections.defaultdict(collections.Counter)
for d in S:
    ti=d['detail'].get('teacher_instruction')
    if ti:
        n=len(ti['candidates']); ci=ti['chosen_index']; nr=ti.get('n_rewrites_parsed',0)
        kind='rule(0)' if ci==0 else ('rewrite' if ci<=nr else 'fixed/arrow frame')
        sc=ti['dev_instructed_success']
        T[(d['arm'],d['task_source'])][kind]+=1
        T[(d['arm'],d['task_source'])]['rule already best' if sc[0]>=max(sc)-1e-9 else 'rule not best']+=1
        fx=sc[nr+1:]; 
        T[(d['arm'],d['task_source'])]['best reachable by rule+fixed only' if max([sc[0]]+fx)>=max(sc)-1e-9 else 'needs a rewrite']+=1
    t9=d['detail'].get('teacher_v9')
    if t9:
        chg=(t9['after']['candidate']!=t9['v8_choice']['candidate'])
        T9[(d['arm'],d['task_source'])][f"chosen={t9['chosen']},norm={t9['after']['normalizer']},cand_changed={chg},modes_scored={t9['modes'] is not None}"]+=1
for k in sorted(T): print(k,dict(T[k]))
for k in sorted(T9): print('v9',k,dict(T9[k]))
