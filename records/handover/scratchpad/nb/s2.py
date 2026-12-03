import json,glob
B='/data/daehan/Flexible_WSP/1.0/runs/'
for pat in ['1.1_FC_cf1/sessions/*v8_auto/result.json','1.1_V9E_cf1/sessions/*v9_auto/result.json','1.1_M1v10d_cfA/sessions/*v10_auto/result.json']:
    p=sorted(glob.glob(B+pat))[0]
    d=json.load(open(p))
    print('=====',p)
    def show(x,depth=0,maxd=4):
        if depth>maxd: return
        if isinstance(x,dict):
            for k,v in x.items():
                ln=len(v) if hasattr(v,'__len__') and not isinstance(v,str) else ''
                print('  '*depth+k,type(v).__name__,ln,(repr(v)[:110] if not isinstance(v,(dict,list)) else (repr(v)[:110] if isinstance(v,list) and v and not isinstance(v[0],(dict,list)) else '')))
                if isinstance(v,dict): show(v,depth+1,maxd)
                elif isinstance(v,list) and v and isinstance(v[0],dict):
                    print('  '*(depth+1)+'[0]:',repr(v[0])[:300])
    show(d['detail'])
    print('edits:',json.dumps(d['edits'])[:800])
    print('dev_rewards_seen',d['dev_rewards_seen'][:12])
