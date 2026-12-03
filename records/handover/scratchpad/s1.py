import json,glob,os
R='/data/daehan/Flexible_WSP/1.0/runs/'
def walk(o,p='',d=0):
    if isinstance(o,dict):
        for k,v in o.items():
            walk(v,p+'.'+str(k),d+1)
    elif isinstance(o,list):
        if o and isinstance(o[0],(dict,list)) :
            print(p,'[list n=%d]'%len(o)); walk(o[0],p+'[0]',d+1)
        else:
            print(p,'=',str(o)[:160])
    else:
        print(p,'=',str(o)[:160])
for f in [R+'1.1_M1v9g_B/sessions/m1v9gd__ifeval_no_comma__tes0__s0__v9g_auto/result.json']:
    j=json.load(open(f)); walk(j)
print('=====LORA')
fs=sorted(glob.glob(R+'1.1_LORA_lr2e4/sessions/*/result.json'))
print(fs)
j=json.load(open(fs[0])); walk(j)
for r in ['1.1_M1v9g_A','1.1_M1v9g_B','1.1_M1fast_B']:
    print('=====',r)
    for n in ['progress.json','status.json','config.yaml','log.txt']:
        print('--',n); print(open(R+r+'/'+n).read()[-3000:])
