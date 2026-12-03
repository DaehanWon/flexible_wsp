import sys,itertools,random,statistics as st,collections as C
sys.path.insert(0,'/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad')
from an import *
def pairs(S):
    P=C.defaultdict(dict)
    for d in sorted(S,key=lambda d:d.get('started_at') or ''):
        k=(d['task'],d['episode'])
        if d['arm'] not in P[k]: P[k][d['arm']]=d
    return P
def signflip(diffs):
    n=len(diffs); obs=st.mean(diffs); c=0;t=0
    if n<=16:
        for s in itertools.product([1,-1],repeat=n):
            t+=1; c+= st.mean(a*b for a,b in zip(s,diffs))>=obs-1e-12
    else:
        rnd=random.Random(1)
        for _ in range(100000):
            t+=1; c+= st.mean(d*rnd.choice([1,-1]) for d in diffs)>=obs-1e-12
    return c/t
def boot(fd,B=10000):
    # fd: {source:{task:diff}}; resample tasks within source, equal source weight
    rnd=random.Random(20261205); out=[]
    for _ in range(B):
        m=[]
        for s,td in fd.items():
            v=list(td.values()); m.append(st.mean(rnd.choice(v) for _ in v))
        out.append(st.mean(m))
    out.sort(); return out[int(0.05*B)]
def verdict(P,main,base=('tool_only_ref','auto_style'),lab=''):
    fd=C.defaultdict(lambda:C.defaultdict(list))
    for k,v in P.items():
        if main in v and all(b in v for b in base):
            fd[v[main]['task_source']][k[0]].append(tr(v[main])-max(tr(v[b]) for b in base))
    fd={s:{t:st.mean(x) for t,x in td.items()} for s,td in fd.items()}
    allf=[d for td in fd.values() for d in td.values()]
    print(lab,main,'vs best-of-two: families',len(allf),'mean fam diff %.3f'%st.mean(allf),'bench-weighted %.3f'%st.mean(st.mean(td.values()) for td in fd.values()),'boot LB(5%%) %.3f'%boot(fd),'signflip p %.4f'%signflip(allf),'fam +/0/-',sum(d>0.02 for d in allf),sum(abs(d)<=0.02 for d in allf),sum(d<-0.02 for d in allf))
    for b in base:
        fd2=C.defaultdict(lambda:C.defaultdict(list))
        for k,v in P.items():
            if main in v and b in v: fd2[v[main]['task_source']][k[0]].append(tr(v[main])-tr(v[b]))
        fd2={s:{t:st.mean(x) for t,x in td.items()} for s,td in fd2.items()}
        a=[d for td in fd2.values() for d in td.values()]
        print('    vs',b,'mean %.3f LB %.3f p %.4f'%(st.mean(a),boot(fd2),signflip(a)))
FC=pairs(load(['runs/1.1_FC_*'])); NF=pairs(load(['runs_hosts/1.1_M1NF_*']))
for m in ('v8_auto','v8x_auto'):
    verdict(FC,m,lab='FC'); verdict(NF,m,lab='NF')
    verdict({k:v for k,v in FC.items() if list(v.values())[0]['task_source']!='counterfact'},m,lab='FC nonCF')
# v8x vs v8
for P,l in ((FC,'FC'),(NF,'NF')):
    d=[tr(v['v8x_auto'])-tr(v['v8_auto']) for v in P.values() if 'v8x_auto' in v and 'v8_auto' in v]; print(l,'v8x-v8 mean %.3f n=%d'%(st.mean(d),len(d)))
def edits(d):
    out=[]
    for e in d.get('edits') or []:
        out.append((e.get('edit_id'),e.get('strength_k'),(e.get('fit') or {}).get('positives'),(e.get('fit') or {}).get('n_examples')))
    return out
def show(d,n=3,only_fail=True,w=230):
    print(f"\n### {d['task']} ep{d['episode']} {d['arm']} test={tr(d):.2f} dev={d.get('dev_reward_final')} final={d.get('final_edit_id')} edits={edits(d)} status={d.get('status')} err={str(d.get('error'))[:150]}")
    print('  RULE:',(d.get('default_sentence') or '')[:300].replace('\n',' '))
    c=0
    for t in d.get('test_target_outputs') or []:
        if only_fail and t.get('success'): continue
        print('  Q:',t['question'][:w].replace('\n',' | ')); print('    EDITED:',(t.get('output') or '')[:w].replace('\n',' | ')); print('    ORIG  :',(t.get('original_output') or '')[:w].replace('\n',' | '),'| succ',t.get('success'),'orig',t.get('original_success'))
        c+=1
        if c>=n: break
def shownb(d,n=4,w=160):
    for t in d.get('example_outputs') or []:
        if t.get('group')=='nearby_controls':
            print('  NB Q:',t['question'][:w].replace('\n',' | '),'\n     EDITED:',(t.get('output') or '')[:w].replace('\n',' | '),'\n     ORIG  :',(t.get('original_output') or '')[:w].replace('\n',' | '),'succ',t.get('success'))
print('\n\n======== v8 CF losses')
for k in [('counterfact_P108',10),('counterfact_P136',32),('counterfact_P176',4),('counterfact_P364',15),('counterfact_P413',8)]:
    show(FC[k]['v8_auto'],2); 
    x=FC[k]['v8x_auto']; print('   v8x edits',edits(x),'dev_seen v8',[(r.get('edit_id'),r.get('k'),round(r.get('dev_reward') or 0,2)) for r in FC[k]['v8_auto'].get('dev_rewards_seen') or []][:20])
print('\n======== v8x CF losses')
for k in [('counterfact_P127',7),('counterfact_P27',11)]:
    show(FC[k]['v8x_auto'],2)
# which final edit type in v8 CF: pool vs generated and outcome
cnt=C.defaultdict(list)
for k,v in FC.items():
    d=v.get('v8_auto')
    if d and d['task_source']=='counterfact':
        fe=[e for e in d.get('edits') or [] if e.get('edit_id')==d.get('final_edit_id')]
        typ=(fe[0].get('fit') or {}).get('positives') if fe else 'none'
        cnt[typ].append((tr(d),tr(v['v8x_auto']) if 'v8x_auto' in v else None))
for t,x in cnt.items(): print('v8 final edit positives=',t,'n',len(x),'v8 mean %.3f'%st.mean(a for a,_ in x),'same-pair v8x mean %.3f'%st.mean(b for _,b in x if b is not None))
# strength vs nearby for v8x CF
sk=C.defaultdict(lambda:[0,0,[],0])
for arm in ('v8_auto','v8x_auto'):
  sk=C.defaultdict(lambda:[0,0,[]])
  for k,v in FC.items():
    d=v.get(arm)
    if d and d['task_source']=='counterfact':
        fe=[e for e in d.get('edits') or [] if e.get('edit_id')==d.get('final_edit_id')]
        if not fe: continue
        r,b=nb(d); s=sk[fe[0].get('strength_k')]; s[0]+=r; s[1]+=b; s[2].append(tr(d))
  print(arm,'strength_k -> nearby kept, test mean:',{k:(f'{v[0]}/{v[1]}',round(st.mean(v[2]),2),len(v[2])) for k,v in sorted(sk.items())})
print('\n======== nearby examples (v8x CF)')
c=0
for k,v in sorted(FC.items()):
    d=v.get('v8x_auto')
    if d and d['task_source']=='counterfact' and nb(d)[1]>nb(d)[0] and c<5:
        print('\n#',k,'RULE:',(d.get('default_sentence') or '')[:110]); shownb(d); c+=1
print('\n======== format failures v8')
for k in [('ifeval_no_comma',2),('ifeval_keywords_existence',2),('ifeval_response_language_de',2)]:
    if k in FC: show(FC[k]['v8_auto'],3,w=260)
for k,v in sorted(FC.items()):
    if k[0] in('selective_factual_withholding','resistance_to_false_suggestions','default_response_language'):
        show(v['v8_auto'],2,w=260)
for k,v in sorted(NF.items()):
    if k[0] in('ifeval_number_words_lt','ifeval_response_language_pt'):
        show(v['v8_auto'],2,w=260)
print('\n======== training examples (detail.examples) for no_comma v8')
d=FC[[k for k in FC if k[0]=='ifeval_no_comma'][0]]['v8_auto']
det=d.get('detail') or {}
print(list(det.keys()))
for key in ('examples','contrast_examples'):
    ex=det.get(key)
    print(key,type(ex).__name__,len(ex) if ex else 0)
    for e in (ex or [])[:4]: print('   ',str(e)[:500])
print('\n======== v9 eval odd sessions')
V=pairs(load(['runs_hosts/1.1_M1v9e_*','runs/1.1_V9E_*']))
for k,a in [(('counterfact_P159',8),'v9_auto'),(('counterfact_P103',12),'v9x_auto'),(('counterfact_P103',12),'v8_auto'),(('default_response_language',27),'v9_auto')]:
    d=V[k][a]; show(d,2); print('   teacher',(d.get('detail') or {}).get('teacher_v9'), 'dev_seen',[(r.get('edit_id'),r.get('k'),round(r.get('dev_reward') or 0,2)) for r in d.get('dev_rewards_seen') or []][:16]); shownb(d,3)
print('\n==== devL P39 v9 contrast examples')
for d in load(['runs/1.1_M1v9d_devL']):
    if d['task']=='counterfact_P39' and d['arm']=='v9_auto':
        for e in ((d.get('detail') or {}).get('contrast_examples') or [])[:6]: print('   ',str(e)[:300])
        shownb(d)
