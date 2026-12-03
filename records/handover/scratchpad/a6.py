import sys; sys.path.insert(0,'/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad')
from load import *
S=[d for d in load() if d.get('status')=='ok']
for thr in (0.75,0.5,0.3):
    R=collections.defaultdict(lambda:[0,0,0,0])
    for d in S:
        if d['arm']!='v8_auto': continue
        ws=d['detail'].get('write_summaries') or {}
        if 'generated' not in ws or 'pool' not in ws: continue
        g=ws['generated']['best_dev_reward']; p=ws['pool']['best_dev_reward']; k=d['task_source']
        R[k][0]+=1
        if g<thr:
            R[k][1]+=1; R[k][2]+=(p>g+1e-9)
        else: R[k][3]+=(p>g+1e-9)
    for k,v in R.items(): print('thr',thr,k,'v8 sessions with both edits',v[0],'| gen dev < thr',v[1],'of which pool dev higher',v[2],'| gen dev >= thr but pool dev higher',v[3])
# v8 IFEval: pool minus generated best dev
x=[(d['detail']['write_summaries']['pool']['best_dev_reward']-d['detail']['write_summaries']['generated']['best_dev_reward']) for d in S if d['arm']=='v8_auto' and d['task_source']=='ifeval_short' and len(d['detail'].get('write_summaries') or {})==2]
print('IFEval v8 pool-gen dev: n',len(x),'mean',round(mean(x),3),'max',round(max(x),3))
# stage means for arms on cs103 only, counterfact & ifeval, incl. medians of wall
for arm in('v8_auto','v8x_auto','v9_auto','v9x_auto','tool_only_ref','auto_style'):
    for src in('counterfact','ifeval_short','iwibench'):
        for host in('cs103','a6000'):
            w=[d['cost']['wall_clock_s'] for d in S if d['arm']==arm and d['task_source']==src and d['_host']==host]
            if w: print(arm,src,host,'n',len(w),'wall mean',round(mean(w)),'med',round(med(w)),'gpu_h',round(mean(w)/3600,3))
