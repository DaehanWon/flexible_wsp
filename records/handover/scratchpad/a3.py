import sys; sys.path.insert(0,'/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad')
from load import *
S=[d for d in load() if d.get('status')=='ok']
print('=== (c) questions: generated -> used; controls')
Q=collections.defaultdict(list)
for d in S:
    de=d['detail']; g=de.get('generation') or {}
    if 'n_contrast_kept' not in de or 'n_lines_pos' not in g: continue
    ws=de.get('write_summaries') or {}
    ne=(ws.get('generated') or {}).get('n_examples')
    Q[(d['arm'],d['task_source'])].append((g.get('n_lines_pos'),de.get('n_after_prefilter'),de.get('n_contrast_kept_form'),(de.get('same_subject') or {}).get('lines'),(de.get('prefix_variants') or {}).get('asked'),de['n_contrast_kept'],len(de.get('examples') or []),ne,g.get('n_lines_neg'),g.get('n_lines_near'),len(de.get('controls') or []), (de.get('nearby_controls') or {}).get('unchanged_kept'), (ws.get('generated') or {}).get('matched',[None])[0]))
print('arm source n | form lines, after prefilter, contrast kept(form), same-subject lines, prefix asked, contrast kept total, examples, n_examples, matched(trained) | ctrl lines, near lines, controls used, near kept')
for k in sorted(Q):
    r=Q[k]; print(k,len(r),'|',' '.join(f'{mean([x[i] for x in r]):.0f}' for i in (0,1,2,3,4,5,6,7,12)),'|',' '.join(f'{mean([x[i] for x in r]):.0f}' for i in range(8,12)), '| min examples',min(x[6] for x in r),'max',max(x[6] for x in r))
print('\n=== (d) teacher')
T=collections.defaultdict(collections.Counter); T9=collections.defaultdict(collections.Counter)
for d in S:
    ti=d['detail'].get('teacher_instruction')
    if ti and 'candidates' in ti:
        ci=ti['chosen_index']; nr=ti.get('n_rewrites_parsed',0); sc=ti['dev_instructed_success']; n=len(sc)
        nfix=n-1-nr   # fixed frames come right after the rule (index 1..nfix) per pick_instruction order [rule]+extra+lines (dedup may shift)
        kind='rule(0)' if ci==0 else ('fixed frame' if ci<=nfix else 'rewrite')
        key=(d['arm'],d['task_source'])
        T[key]['chosen:'+kind]+=1
        T[key]['rule already best' if sc[0]>=max(sc)-1e-9 else 'rule not best']+=1
        T[key]['rule+fixed reach best' if max(sc[:1+nfix])>=max(sc)-1e-9 else 'only a rewrite reaches best']+=1
        T[key]['n']+=1; T[key]['ncand_sum']+=n; T[key]['ndev_t_sum']+=ti.get('n_dev_target_items',0)
    t9=d['detail'].get('teacher_v9')
    if t9:
        chg=(t9['after']['candidate']!=t9['v8_choice']['candidate'])
        T9[(d['arm'],d['task_source'])][f"chosen={t9['chosen']},norm={t9['after']['normalizer']},cand_changed={chg},modes_scored={t9['modes'] is not None}"]+=1
for k in sorted(T): print(k,dict(T[k]))
for k in sorted(T9): print('v9',k,dict(T9[k]))
# paired prep cost v9 - v8 and v9x - v8x on the same pair/host
print('\n=== paired pre (first write start) : v9 vs v8, v9x vs v8x, same host+pair')
idx={}
for d in S: idx[(d['_host'],d['task'],d['episode'],d['seed'],d['arm'])]=d
for a,b in (('v9_auto','v8_auto'),('v9x_auto','v8x_auto'),('v8_auto','v8x_auto'),('v8x_auto','auto_style')):
    D=collections.defaultdict(list)
    for (h,t,e,s,arm),d in idx.items():
        if arm==a and (h,t,e,s,b) in idx:
            o=idx[(h,t,e,s,b)]
            t9=d['detail'].get('teacher_v9') or {}
            D[(h,d['task_source'],'modes' if t9.get('modes') else 'nomodes')].append((d['tool_calls'][0]['t'],o['tool_calls'][0]['t']))
    for k in sorted(D): print(a,'vs',b,k,len(D[k]),f"pre {mean([x[0] for x in D[k]]):.0f} vs {mean([x[1] for x in D[k]]):.0f}  diff {mean([x[0]-x[1] for x in D[k]]):+.0f}")
# pool: chosen source and skipped
print('\n=== pool edit: chosen source in v8; pool written in v9')
P=collections.Counter()
for d in S:
    if d['arm'] in('v8_auto','v9_auto'):
        ws=d['detail'].get('write_summaries') or {}
        P[(d['arm'],d['task_source'],'chosen='+str(d['detail'].get('chosen')),'pool_written' if 'pool' in ws and 'generated' in ws else ('pool_only' if 'pool' in ws else 'gen_only'))]+=1
for k in sorted(P): print(k,P[k])
# v8: generated dev reward distribution when pool chosen; dev margin
print('\n v8: when pool chosen, generated dev vs pool dev (dev margins)')
for d in S:
    if d['arm']=='v8_auto' and d['detail'].get('chosen')=='pool' and 'generated' in (d['detail'].get('write_summaries') or {}):
        ws=d['detail']['write_summaries']
        print('  ',d['_run'],d['task'],d['episode'],'gen dev',ws['generated']['best_dev_reward'],'pool dev',ws['pool']['best_dev_reward'],'test',None if d['_noscore'] else round(d.get('test_reward') or 0,3))
