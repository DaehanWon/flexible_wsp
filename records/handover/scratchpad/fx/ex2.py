import json, glob, os, collections
R='1.0/runs'
def keys(d, pre='', depth=0, maxd=3):
    if isinstance(d, dict):
        for k,v in list(d.items())[:40]:
            if isinstance(v, dict) and depth<maxd:
                print(pre+str(k)+': {'+str(len(v))+'}'); keys(v, pre+'  ', depth+1, maxd)
            elif isinstance(v, list):
                print(pre+str(k)+': list[%d] %s'%(len(v), json.dumps(v[0],default=str)[:200] if v else ''))
            else:
                print(pre+str(k)+': '+json.dumps(v,default=str)[:160])
print('#### LORA')
fs=sorted(glob.glob(R+'/mlml_bengio/1.1_M1LORA_FC_cf/sessions/*/result.json'))
d=json.load(open(fs[0])); print(fs[0]); print({k:d.get(k) for k in ('arm','task','episode','seed','status','test_reward','test_target_success','test_control_kept','cost','started_at','rule_source')})
for f in fs: 
    d=json.load(open(f)); print(os.path.basename(os.path.dirname(f)), d['task'], d['episode'], d['seed'], d.get('test_reward'))
print('#### MEMIT FC')
fs=sorted(glob.glob(R+'/1.1_MEMIT_FC_c051/sessions/*/result.json'))
d=json.load(open(fs[0])); print(fs[0]); print({k:d.get(k) for k in ('arm','task','episode','seed','status','test_reward','test_target_success','test_control_kept','cost','started_at')})
print([ (json.load(open(f))['task'], json.load(open(f))['episode'], json.load(open(f))['seed']) for f in fs][:48])
print('#### FC_cf1 keys')
fs=sorted(glob.glob(R+'/1.1_FC_cf*/sessions/*/result.json'))
c=collections.Counter((json.load(open(f))['task'], json.load(open(f))['episode'], json.load(open(f))['seed']) for f in fs if '1.1_FC_cf5/' not in f)
print(len(c), sorted(c.items()))
print('#### CFP')
ds=sorted(glob.glob(R+'/1.1_CFP_*'))
for dd in ds:
    print(dd, os.listdir(dd)[:10], len(glob.glob(dd+'/sessions/*/cf_prob.json')))
fs=sorted(glob.glob(R+'/1.1_CFP_1.1_FC_cf1/sessions/*/cf_prob.json'))
if fs:
    d=json.load(open(fs[0])); print(fs[0]); keys(d)
fs=sorted(glob.glob(R+'/1.1_CFP_1.1_MEMIT_FCp_1/sessions/*/cf_prob.json'))
if fs:
    d=json.load(open(fs[0])); print(fs[0]); keys(d, maxd=2)
