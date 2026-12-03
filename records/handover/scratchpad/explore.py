import json,glob,os
R='/data/daehan/Flexible_WSP/1.0/runs/'
def show(d,depth=0,maxd=2,pre=''):
    for k,v in d.items():
        if k in('tool_calls','transcript'): print(pre+k,'<skipped>'); continue
        if isinstance(v,dict) and depth<maxd:
            print(pre+k+':'); show(v,depth+1,maxd,pre+'  ')
        else:
            s=json.dumps(v,ensure_ascii=False); print(pre+k,'=',s[:160])
for pat in ['1.1_MEMIT_FC_c051/sessions/*memit_chat05_ref','1.1_FC_cf1/sessions/*','1.1_M1v9g_A/sessions/*v9g_auto','1.1_V9E_cf1/sessions/*v9_auto']:
    fs=sorted(glob.glob(R+pat+'/result.json'))
    print('#####',pat,len(fs))
    if fs:
        print(fs[0]); show(json.load(open(fs[0])))
for d in ['1.1_FC_cf1','1.1_FC_cf5b','1.1_FC_n1','1.1_V9E_cf1']:
    fs=sorted(glob.glob(R+d+'/sessions/*'))
    arms={}
    for f in fs:
        a=os.path.basename(f).split('__')[-1]; arms[a]=arms.get(a,0)+1
    print(d,arms)
print(open(R+'1.1_STACK_check9/stack_check.json').read()[:3000])
