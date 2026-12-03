import json,glob,os,collections
R='/data/daehan/Flexible_WSP/1.0/runs'
runs=sorted(d for d in os.listdir(R) if d.startswith('1.1'))
print(runs)
arms=collections.Counter()
for f in glob.glob(R+'/1.1*/sessions/*/result.json'):
    try: r=json.load(open(f))
    except Exception as e: continue
    arms[(f.split('/')[-4], r.get('arm'), r.get('status'))]+=1
for k,v in sorted(arms.items()): print(k,v)
def show(o,ind=0,depth=4,maxl=6):
    if isinstance(o,dict):
        for k,v in list(o.items())[:40]:
            if isinstance(v,(dict,list)) and depth>0:
                print(' '*ind+str(k)+': '+type(v).__name__+'['+str(len(v))+']'); show(v,ind+2,depth-1)
            else: print(' '*ind+str(k)+': '+str(v)[:160])
    elif isinstance(o,list):
        for v in o[:2]:
            if isinstance(v,(dict,list)) and depth>0: print(' '*ind+'-'); show(v,ind+2,depth-1)
            else: print(' '*ind+'- '+str(v)[:160])
f=R+'/1.1_V9E_cf1/sessions/m1v9d__counterfact_P103__tes12__s5__v9_auto/result.json'
r=json.load(open(f))
for k in ('example_outputs','test_target_outputs','test_detail'): r.pop(k,None)
show(r,depth=6)
print('---transcript')
for l in open(f.replace('result.json','transcript.jsonl')):
    c=json.loads(l); print(c['name'], c['seconds'], list(c.keys()), list((c.get('record') or {}).keys()), json.dumps(c.get('returned_summary'))[:600])
