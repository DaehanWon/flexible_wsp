import json,glob,os,collections
B='/data/daehan/Flexible_WSP/1.0/runs/'
c=collections.Counter()
for r in ['1.1_FC_cf1','1.1_FC_cf2','1.1_FC_cf3','1.1_FC_cf4','1.1_FC_cf5b','1.1_FC_cf6','1.1_MEMIT_FC_c051','1.1_M1v10d_cfA','1.1_M1v10d_cfB','1.1_M1v10d_cfW','1.1_V9E_cf1','1.1_LORA_lr1e3','1.1_M1v9d_devL','1.1_M1fast_A','1.1_M1v9r_A','1.1_M1v9g_A','1.1_FC_n1']:
    ss=sorted(os.listdir(B+r+'/sessions')) if os.path.isdir(B+r+'/sessions') else []
    meths=collections.Counter(s.split('__')[-1] for s in ss)
    cf=sum('counterfact' in s for s in ss)
    print(r,len(ss),'cf',cf,dict(meths))
# structure
p=sorted(glob.glob(B+'1.1_FC_cf1/sessions/*counterfact*/result.json'))[0]
d=json.load(open(p))
print(p)
def show(x,pre='',depth=0):
    if depth>3: return
    if isinstance(x,dict):
        for k,v in x.items():
            t=type(v).__name__
            ln=len(v) if hasattr(v,'__len__') and not isinstance(v,str) else ''
            print('  '*depth+pre+k,t,ln, (repr(v)[:80] if not isinstance(v,(dict,list)) else ''))
            if isinstance(v,dict): show(v,'',depth+1)
            elif isinstance(v,list) and v and isinstance(v[0],dict) and depth<3:
                print('  '*(depth+1)+'[0] keys:',list(v[0].keys())[:20])
show(d)
