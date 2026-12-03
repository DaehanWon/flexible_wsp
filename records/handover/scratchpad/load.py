import json,glob,collections,statistics as st
R='/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0'
PRE=('1.1_FC_','1.1_M1NF_','1.1_M1v9d_','1.1_M1v9e_','1.1_V9E_')
CLEAN=('1.1_M1v9e_','1.1_V9E_')   # test scores must not be used
def load():
    S=[]
    for base,host in (('runs','cs103'),('runs_hosts','a6000')):
        for f in sorted(glob.glob(f'{R}/{base}/1.1_*/sessions/*/result.json')):
            run=f.split('/')[-4]
            if not run.startswith(PRE): continue
            try: d=json.load(open(f))
            except Exception: continue
            d['_host']=host; d['_run']=run; d['_grp']=run.split('_')[1]; d['_noscore']=run.startswith(CLEAN); d['_f']=f
            S.append(d)
    return S
def stages(d):
    """seconds per stage from the record"""
    tc=[c for c in d['tool_calls']]
    wall=d['cost']['wall_clock_s']
    w=[c for c in tc if c['name']=='write_edit']
    o={'wall':wall,'pre':tc[0]['t'] if tc else None}
    last=tc[-1]; o['post']=wall-(last['t']+last['seconds'])
    ws=(d['detail'].get('write_summaries') or ({'pool':d['detail']['write_summary']} if d['detail'].get('write_summary') else {}))
    for name,sm in ws.items():
        t=sm.get('timing_s') or {}
        o[name+'_teach']=t.get('teacher_and_negatives',0); o[name+'_ctrl']=t.get('controls',0); o[name+'_train']=t.get('train',0)
        o[name+'_dev']=sum(v for k,v in t.items() if k.startswith('dev_k')); o[name+'_total']=t.get('total',0)
        o[name+'_ndev']=sum(1 for k in t if k.startswith('dev_k'))
    o['writes']=sum(c['seconds'] for c in w); o['nwrites']=len(w)
    return o
def mean(x):
    x=[v for v in x if v is not None]
    return sum(x)/len(x) if x else float('nan')
def med(x):
    x=[v for v in x if v is not None]
    return st.median(x) if x else float('nan')
