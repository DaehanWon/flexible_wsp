import json,glob,os,collections,subprocess
R='/data/daehan/Flexible_WSP/1.0/runs'
print(subprocess.run('TZ=Asia/Seoul date',shell=True,capture_output=True,text=True).stdout.strip())
for d in sorted(os.listdir(R)):
    if not d.startswith('1.1_') or '_M3' in d or 'MAPcf' in d: continue
    n=len(glob.glob(f'{R}/{d}/sessions/*/result.json'))
    extra=[f for f in os.listdir(f'{R}/{d}') if f.endswith('.json')][:4]
    print(d,n,extra)
def walk(o,p=''):
    if isinstance(o,dict):
        for k,v in o.items():
            yield from walk(v,p+'/'+k)
    else: yield p,o
fs=glob.glob(f'{R}/1.1_MEMIT_FC_c051/sessions/*/result.json')
j=json.load(open(fs[0]))
print('KEYS',list(j.keys()))
for p,v in walk(j):
    if any(s in p.lower() for s in ('reward','method','status','split','task','episode','seed','arm')) and not isinstance(v,(list,)) and len(str(v))<80 and p.count('/')<=3: print(p,v)
