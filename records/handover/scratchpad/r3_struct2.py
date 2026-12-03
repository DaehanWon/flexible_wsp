import json, glob, os, sys
# read-only: structure of the strength gate record, cf_prob.json, cf_gate.json
def show(o, ind=0, maxd=4, maxk=40, maxl=2):
    pad = "  " * ind
    if isinstance(o, dict):
        for k, v in list(o.items())[:maxk]:
            if isinstance(v, (dict, list)) and ind < maxd:
                print(pad + str(k) + ": " + type(v).__name__ + "(" + str(len(v)) + ")")
                show(v, ind + 1, maxd, maxk, maxl)
            else:
                print(pad + str(k) + ": " + json.dumps(v, ensure_ascii=False)[:200])
    elif isinstance(o, list):
        for v in o[:maxl]:
            if isinstance(v, (dict, list)) and ind < maxd:
                print(pad + "- " + type(v).__name__ + "(" + str(len(v)) + ")")
                show(v, ind + 1, maxd, maxk, maxl)
            else:
                print(pad + "- " + json.dumps(v, ensure_ascii=False)[:200])
d = "1.0/runs/1.1_V9NE_cf1/sessions/m1v9nm2d__counterfact_P103__tes12__s5__v9nm2_auto"
r = json.load(open(os.path.join(d, "result.json")))
print("== detail.v9n.strength_gate")
show(r["detail"]["v9n"].get("strength_gate"), 1, 4)
print("== detail keys", list(r["detail"].keys()))
for k in ["strength_pick", "pick9", "few", "noisy", "test_nearby_outputs"]:
    if k in r["detail"]:
        print("== detail." + k)
        show(r["detail"][k], 1, 3)
print("== top keys", list(r.keys()))
for k in r.keys():
    if "output" in k or "nearby" in k:
        print("==", k, type(r[k]).__name__, len(r[k]) if hasattr(r[k], "__len__") else "")
        show(r[k], 1, 2, 40, 6)
for run in ["1.1_CFP_1.1_V9E_cf1", "1.1_CFH_V9E_cf1", "1.1_REGMEAN_check8b", "1.1_M1v9r2_A", "1.1_T2_smoke", "1.1_RANGE_v9_sfw"]:
    p = os.path.join("1.0/runs", run)
    print("##", run, sorted(os.listdir(p))[:20])
    sp = os.path.join(p, "sessions")
    if os.path.isdir(sp):
        ss = sorted(os.listdir(sp))
        print("   sessions", len(ss), ss[:3])
        if ss:
            print("   files", sorted(os.listdir(os.path.join(sp, ss[0]))))
for f in ["1.0/runs/1.1_CFP_1.1_V9E_cf1/sessions", "1.0/runs/1.1_CFH_V9E_cf1/sessions"]:
    ss = sorted(os.listdir(f))
    for s in ss[:1]:
        for fn in sorted(os.listdir(os.path.join(f, s))):
            if fn.endswith(".json"):
                print("#### ", f, s, fn, os.path.getsize(os.path.join(f, s, fn)))
                show(json.load(open(os.path.join(f, s, fn))), 1, 3, 30, 2)
