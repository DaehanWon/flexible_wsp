import json, glob, os, collections
R='1.0/runs'
def show(d, depth=0, maxd=2, pre=''):
    if isinstance(d, dict):
        for k,v in d.items():
            if isinstance(v,(dict,)) and depth<maxd:
                print(pre+str(k)+':{'); show(v,depth+1,maxd,pre+'  '); 
            elif isinstance(v,list):
                print(pre+str(k)+': list[%d] %s'%(len(v), (json.dumps(v[0])[:150] if v else '')))
            else:
                print(pre+str(k)+': '+json.dumps(v,default=str)[:150])
for pat in ['1.1_V9E_cf1/sessions/*/result.json','mlml_bengio/1.1_M1v9e_1/sessions/*/result.json']:
    fs=sorted(glob.glob(os.path.join(R,pat)))
    print('#####',pat,len(fs))
    if fs:
        d=json.load(open(fs[0])); print(fs[0]); show(d,0,1)
        td=d.get('test_detail') or {}
        print('test_detail keys', list(td.keys()))
        print('by_group', json.dumps(td.get('by_group'))[:800])
        print('cost', d.get('cost'))
# counts per run
for g in ['1.1_V9E_cf*','mlml_bengio/1.1_M1v9e_*','1.1_FC_cf*','1.1_MEMIT_FC_c05*','mlml_bengio/1.1_M1LORA_FC_cf','1.1_M1v10d_cf*','1.1_M1v9n*','1.1_V9NE_cf*','1.1_V9NDE_cf*','1.1_RANGE_*','mlml_bengio/1.1_M1v9e_3']:
    for d in sorted(glob.glob(os.path.join(R,g))):
        fs=glob.glob(d+'/sessions/*/result.json')
        c=collections.Counter()
        for f in fs:
            x=json.load(open(f)); c[(x.get('arm'),x.get('status'),x.get('rule_source'),x.get('task_source'))]+=1
        print(d, len(fs), os.listdir(d)[:12], dict(c))
