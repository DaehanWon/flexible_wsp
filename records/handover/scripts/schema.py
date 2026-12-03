import json,sys,glob,os
R='/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0'
def show(o,ind=0,maxd=5):
    if ind>maxd: return
    if isinstance(o,dict):
        for k,v in o.items():
            s=''
            if isinstance(v,(str,int,float,bool)) or v is None: s=repr(v)[:140]
            elif isinstance(v,list): s=f'list[{len(v)}] '+(repr(v)[:160] if v and not isinstance(v[0],dict) else '')
            print('  '*ind+f'{k}: {type(v).__name__} {s}')
            if isinstance(v,dict): show(v,ind+1,maxd)
            elif isinstance(v,list) and v and isinstance(v[0],dict): show(v[0],ind+1,maxd)
# counts
import collections
cnt=collections.Counter()
for base in ('runs','runs_hosts'):
    for f in glob.glob(f'{R}/{base}/1.1_*/sessions/*/result.json'):
        run=f.split('/')[-4]
        if not any(run.startswith(p) for p in ('1.1_FC_','1.1_M1NF_','1.1_M1v9d_','1.1_M1v9e_','1.1_V9E_')): continue
        try: d=json.load(open(f))
        except Exception as e: print('ERR',f,e); continue
        cnt[(base,run,d.get('arm'),d.get('task_source'),d.get('status'))]+=1
for k,v in sorted(cnt.items()): print(v,k)
want={'v8_auto':None,'v9_auto':None,'v8x_auto':None}
for base in ('runs','runs_hosts'):
    for f in sorted(glob.glob(f'{R}/{base}/1.1_*/sessions/*/result.json')):
        run=f.split('/')[-4]
        if not any(run.startswith(p) for p in ('1.1_FC_','1.1_M1v9d_')): continue
        d=json.load(open(f))
        a=d.get('arm')
        if a in want and want[a] is None and d.get('status')=='ok': want[a]=(f,d)
for a,(f,d) in want.items():
    print('=====',a,f)
    print('top keys',list(d.keys()))
    print('tool_calls:',[(c['name'],c.get('seconds'),c.get('target_tokens')) for c in d['tool_calls']])
    print('budget',d['budget_used'],'cost',d['cost'],d['started_at'],d['finished_at'])
    dd=dict(d['detail'])
    show(dd,1,4 if a!='v9_auto' else 5)
