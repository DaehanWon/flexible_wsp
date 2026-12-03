import sys; sys.path.insert(0,'/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad')
from load import *
S=[d for d in load() if d.get('status')=='ok']
# reference base-dev time per pair & host: tool_only_ref first call t ; post of ref
ref={}
for d in S:
    if d['arm']=='tool_only_ref':
        ref[(d['_host'],d['task'],d['episode'],d['seed'])]=(d['tool_calls'][0]['t'], stages(d)['post'])
G=collections.defaultdict(list)
for d in S:
    G[(d['_host'],d['arm'],d['task_source'])].append(d)
cols=['wall','pre','basedev','prep','generated_teach','generated_ctrl','generated_train','generated_dev','pool_teach','pool_ctrl','pool_train','pool_dev','post','other']
print('host arm source n gpu_h | '+' '.join(cols)+' | npool')
for k in sorted(G):
    rows=[]
    for d in G[k]:
        o=stages(d)
        r=ref.get((d['_host'],d['task'],d['episode'],d['seed']))
        o['basedev']=r[0] if r else None
        o['prep']=(o['pre']-r[0]) if r else None
        acc=o['pre']+o['post']+sum(o.get(n+s,0) for n in('generated','pool') for s in('_teach','_ctrl','_train','_dev'))
        o['other']=o['wall']-acc
        o['haspool']=1 if 'pool_total' in o and 'generated_total' in o else 0
        rows.append(o)
    gh=mean([d['cost']['gpu_hours_target'] for d in G[k]])
    print(k[0],k[1],k[2],len(rows),f'{gh:.3f}','|',' '.join(f"{mean([r.get(c,0) if c not in('basedev','prep') else r.get(c) for r in rows]):.0f}" for c in cols),'|',sum(r['haspool'] for r in rows))
# per family within iwibench/ifeval for cs103 FC
print('\n--- by task (cs103, FC n1/n2 + hosts NF) wall means')
G2=collections.defaultdict(list)
for d in S:
    if d['task_source']!='counterfact': G2[(d['_host'],d['task'],d['arm'])].append(d['cost']['wall_clock_s'])
for k in sorted(G2): print(k,len(G2[k]),f'{mean(G2[k]):.0f}')
# dev sweep per-k seconds by source/host
print('\n--- per-k dev seconds (generated edit) by host/source/arm-k')
K=collections.defaultdict(list)
for d in S:
    for name,sm in (d['detail'].get('write_summaries') or {}).items():
        for kk,v in (sm.get('timing_s') or {}).items():
            if kk.startswith('dev_k'): K[(d['_host'],d['task_source'],name,int(kk[5:]))].append(v)
for k in sorted(K): print(k,len(K[k]),f'mean {mean(K[k]):.1f} med {med(K[k]):.1f} max {max(K[k]):.1f}')
