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
def nb(d):
    bg=((d.get('test_detail') or {}).get('by_group') or {})
    n=bg.get('nearby_controls') or {}; g=bg.get('general_controls') or {}
    return (n.get('retained'), n.get('base_successes'), g.get('retained'), g.get('base_successes'))
for g in ['1.1_M1v10d_cf*','1.1_M1v9n*','1.1_V9NE_cf*','1.1_V9NDE_cf*','1.1_RANGE_*']:
    for dd in sorted(glob.glob(os.path.join(R,g))):
        for f in sorted(glob.glob(dd+'/sessions/*/result.json')):
            d=json.load(open(f))
            print(os.path.basename(dd), d.get('arm'), d.get('task'), d.get('episode'), d.get('seed'), d.get('status'), round(d.get('test_reward') or -1,3), d.get('test_target_success'), nb(d), d.get('started_at'), (d.get('cost') or {}).get('gpu_hours_target'))
for f in ['1.1_RANGE_prompt/diag_ceiling.json','1.1_RANGE_prompt_srd/diag_ceiling.json']:
    d=json.load(open(os.path.join(R,f))); print('####',f); keys(d, maxd=1)
    for p in d.get('pairs',[]): print({k:(v if not isinstance(v,dict) else {kk:vv for kk,vv in v.items() if kk in ('reward','target_success','control_kept')}) for k,v in p.items() if k not in ('items','outputs')})
for f in glob.glob(R+'/1.1_REGMEAN_check8b/*.json')+glob.glob(R+'/1.1_CONS_*/consolidate_check.json'):
    print('####',f); d=json.load(open(f)); keys(d, maxd=2)
