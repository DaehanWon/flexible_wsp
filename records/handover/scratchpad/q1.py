import json,glob,os
R="/data/daehan/Flexible_WSP/1.0/runs"
runs=sorted(glob.glob(R+"/1.1_*"))
for r in runs:
    n=len(glob.glob(r+"/sessions/*/result.json"))
    print(os.path.basename(r),n)
def show(o,d=0,mx=3,pre=""):
    if isinstance(o,dict):
        for k,v in o.items():
            t=type(v).__name__
            s=(json.dumps(v,ensure_ascii=False)[:160] if not isinstance(v,(dict,list)) or d>=mx else "")
            print("  "*d+str(k),t,(len(v) if isinstance(v,(list,dict)) else ""),s)
            if d<mx: show(v,d+1,mx)
    elif isinstance(o,list) and o:
        show(o[0],d+1,mx)
for pat in ["1.1_M1v9g_A","1.1_M1v9g_B"]:
    fs=sorted(glob.glob(R+"/"+pat+"/sessions/*/result.json"))
    fs=[f for f in fs if "v9g_" in f] or fs
    if fs:
        print("=====",fs[0]); show(json.load(open(fs[0])),0,4)
