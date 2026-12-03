import json, glob, os
root = "/work/daehan/Flexible_WSP/1.0/runs"
def cut(s, n=130): return repr(str(s).replace("\n", " ")[:n])
for d in sorted(glob.glob(root + "/1.1_MRANGE2_*/sessions/*")):
    p = d + "/result.json"
    if not os.path.exists(p): print("..", os.path.basename(d), "no result"); continue
    r = json.load(open(p))
    print("==", d.split("/runs/")[1][-80:], "status", r.get("status"), "test", r.get("test_reward"), "dev", r.get("dev_reward_final"))
    for e in (r.get("test_target_outputs") or [])[:2]:
        print("   TEST Q:", cut(e.get("question"), 110)); print("     OUT:", cut(e.get("output"))); 
    ctl = [x for x in (r.get("example_outputs") or []) if "control" in str(x.get("group"))][:1]
    for e in ctl: print("   CTL", e.get("group"), cut(e.get("question"), 80), "OUT:", cut(e.get("output"), 80), "succ", e.get("success"))
