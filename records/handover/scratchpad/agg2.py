import json,collections,statistics as st
ok=json.load(open('/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad/ok.json'))
fam=lambda d: {'counterfact':'CF','ifeval_short':'IFE','iwibench':'IWI'}.get(d.get('task_source'))
mean=lambda x: round(sum(x)/len(x),3) if x else None
med=lambda x: round(st.median(x),2) if x else None
T=lambda d: not d['_notest']
# (c) generated vs used
print('== questions: asked lines pos / after contrast / used examples / controls ; by arm-version,fam (all groups)')
Q=collections.defaultdict(list)
for d in ok:
    de=d['detail']; g=de.get('generation')
    if not g or 'write_summaries' not in de: continue
    w=de['write_summaries'].get('generated')
    ss=de.get('same_subject') or {}; pv=de.get('prefix_variants') or {}
    Q[(d['arm'],fam(d))].append((g['n_lines_pos'],g['n_lines_neg'],g.get('n_lines_near',0),ss.get('lines',0),pv.get('asked',0),de.get('n_contrast_kept_form'),de.get('n_contrast_kept'),w['n_examples'] if w else 0,len(de.get('controls') or [])))
print('cols: pos_lines neg_lines near_lines same_subj_lines prefix_asked kept_form kept_total used_examples controls')
for k,v in sorted(Q.items()): print(k,len(v),[med([x[i] for x in v if x[i] is not None]) for i in range(9)])
# (d) teacher selection
print('\n== teacher pick: n candidates, share chosen_index!=0, cand0 dev success vs chosen')
TP=collections.defaultdict(list)
for d in ok:
    ti=d['detail'].get('teacher_instruction')
    if not ti: continue
    s=ti['dev_instructed_success']; ci=ti['chosen_index']
    TP[(d['arm'].split('_')[0],fam(d))].append((len(s),ci!=0,s[0],s[ci],ti.get('n_dev_target_items')))
for k,v in sorted(TP.items()): print(k,len(v),'ncand',med([x[0] for x in v]),'changed',mean([x[1] for x in v]),'cand0',mean([x[2] for x in v]),'chosen',mean([x[3] for x in v]),'gain>=0.25 share',mean([x[3]-x[2]>=0.25 for x in v]),'ndev',med([x[4] for x in v]))
print('v9 teacher_v9 chosen:',collections.Counter((fam(d),d['detail']['teacher_v9'].get('chosen')) for d in ok if d['detail'].get('teacher_v9')))
# (f) pool
print('\n== pool: built / chosen, by grp arm fam')
P=collections.defaultdict(lambda:[0,0,0])
for d in ok:
    ws=d['detail'].get('write_summaries')
    if not ws: continue
    p=P[(d['_grp'],d['arm'],fam(d))]; p[0]+=1; p[1]+='pool' in ws and 'generated' in ws; p[2]+=d['detail'].get('chosen')=='pool'
for k,v in sorted(P.items()): print(k,v)
# pool chosen in v8 FC: dev gen vs pool, test v8 vs v8x on same pair
idx={}
for d in ok:
    if T(d): idx[(d['_grp'],d['task'],d['episode'],d['seed'],d['arm'])]=d
print('\n== FC+M1NF v8 vs v8x pairs')
rows=[]
def near(d):
    g=(d.get('test_detail') or {}).get('by_group',{}).get('nearby_controls')
    return (g.get('retained',0),g.get('base_successes',0)) if g else (0,0)
for (grp,task,ep,seed,arm),d in idx.items():
    if arm!='v8_auto' or grp not in('FC','M1NF'): continue
    x=idx.get((grp,task,ep,seed,'v8x_auto'))
    if not x: continue
    rows.append((grp,fam(d),d,x))
def summ(name,rs):
    if not rs: return
    a=[r[2] for r in rs]; b=[r[3] for r in rs]
    f=lambda L,k: mean([z[k] for z in L if z.get(k) is not None])
    na=[near(z) for z in a]; nb=[near(z) for z in b]
    print(name,len(rs),'| v8 test',f(a,'test_reward'),'tgt',f(a,'test_target_success'),'ctrl',f(a,'test_control_kept'),'near',sum(x[0] for x in na),'/',sum(x[1] for x in na),'succ',sum(z['test_reward']>=0.5 for z in a),
          '| v8x test',f(b,'test_reward'),'tgt',f(b,'test_target_success'),'ctrl',f(b,'test_control_kept'),'near',sum(x[0] for x in nb),'/',sum(x[1] for x in nb),'succ',sum(z['test_reward']>=0.5 for z in b),
          '| kl v8',f(a,'control_next_token_kl'),'v8x',f(b,'control_next_token_kl'))
for g in ('FC','M1NF'):
    for fm in ('CF','IFE','IWI'):
        summ(g+' '+fm,[r for r in rows if r[0]==g and r[1]==fm])
summ('nonCF all',[r for r in rows if r[1]!='CF'])
print('\n-- v8 by chosen source (FC), with same-pair v8x')
for fm in ('CF','IFE','IWI'):
    for src in ('generated','pool'):
        summ(f'{fm} v8 chose {src}',[r for r in rows if r[0]=='FC' and r[1]==fm and r[2]['detail'].get('chosen')==src])
print('\n-- v8 pool-chosen sessions: dev of generated vs pool')
for r in rows:
    d=r[2]
    if d['detail'].get('chosen')=='pool':
        ws=d['detail']['write_summaries']
        print(r[0],r[1],d['task'],d['episode'],'gen dev',ws['generated']['best_dev_reward'] if 'generated' in ws else None,'pool dev',ws['pool']['best_dev_reward'],'v8 test',round(d['test_reward'],2),'v8x test',round(r[3]['test_reward'],2))
print('\n-- per-pair nonCF: v8 vs v8x details')
for r in sorted(rows,key=lambda r:(r[1],r[2]['task'])):
    if r[1]=='CF': continue
    a,b=r[2],r[3]
    wa=a['detail']['write_summaries']; wb=b['detail']['write_summaries']
    ka=[e for e in a['edits'] if e['edit_id']==a['final_edit_id']][0]; kb=[e for e in b['edits'] if e['edit_id']==b['final_edit_id']][0]
    print(r[0],r[1],a['task'][:28],a['episode'],'| v8',a['detail'].get('chosen')[:3],'k',ka['strength_k'],'nex',ka['fit'].get('n_examples'),'ce',ka['fit']['loss_curve'][-1]['ce'],'kl',ka['fit']['loss_curve'][-1]['kl'],'dev',round(a['dev_reward_final'],2),'T',round(a['test_reward'],2),round(a['test_target_success'],2),round(a['test_control_kept'],2),
      '| v8x k',kb['strength_k'],'nex',kb['fit'].get('n_examples'),'ce',kb['fit']['loss_curve'][-1]['ce'],'kl',kb['fit']['loss_curve'][-1]['kl'],'dev',round(b['dev_reward_final'],2),'T',round(b['test_reward'],2),round(b['test_target_success'],2),round(b['test_control_kept'],2), 'v8 gen dev@k0..2',(wa.get('generated') or {}).get('dev_rewards',[None]*8)[3:6])
# CF nearby by k and by arm
print('\n== FC CF nearby retention by arm and installed k; and by final KL tercile')
N=collections.defaultdict(lambda:[0,0,0,0])
for d in ok:
    if d['_grp']!='FC' or fam(d)!='CF': continue
    e=[e for e in d['edits'] if e['edit_id']==d['final_edit_id']][0]
    r,b=near(d); n=N[(d['arm'],d['detail'].get('chosen','-'),min(max(e['strength_k'],-1),2))]; n[0]+=r; n[1]+=b; n[2]+=1; n[3]+=d['test_reward']>=0.5
for k,v in sorted(N.items()): print(k,'near',v[0],'/',v[1],'n',v[2],'succ',v[3])
# rule lengths, tokens
print('\n== rule length chars (detail.rule) by fam; target tokens in/out by arm (FC)')
R=collections.defaultdict(list)
for d in ok:
    if d['_grp']=='FC' and d['arm']=='v8_auto': R[fam(d)].append(len(d['detail']['rule']))
for k,v in R.items(): print(k,len(v),'median',st.median(v),'min',min(v),'max',max(v))
TK=collections.defaultdict(list)
for d in ok:
    if d['_grp']=='FC': TK[(d['arm'],fam(d))].append((d['cost']['target_tokens_in'],d['cost']['target_tokens_out'],d['cost']['target_flops']))
for k,v in sorted(TK.items()): print(k,[int(st.median([x[i] for x in v])) for i in range(3)])
# cost per edit / per success FC overall
print('\n== FC cost per edit and per success (success=test>=0.5), all and by fam')
for arm in ('v8_auto','v8x_auto','tool_only_ref','auto_style'):
    for fm in (None,'CF','IFE','IWI'):
        L=[d for d in ok if d['_grp']=='FC' and d['arm']==arm and (fm is None or fam(d)==fm)]
        g=[d['cost']['gpu_hours_target'] for d in L]; s=sum(d['test_reward']>=0.5 for d in L)
        print(arm,fm,len(L),'med',round(st.median(g),3),'mean',mean(g),'succ',s,'per succ',round(sum(g)/max(s,1),3))
# session-level kl vs steps: v8 gen KL final vs v8x
