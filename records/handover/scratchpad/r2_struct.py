import json, glob, os, sys
# read-only: print the structure of one session's result.json and sibling files
def show(o, ind=0, maxd=4):
    pad = "  " * ind
    if isinstance(o, dict):
        for k, v in list(o.items())[:45]:
            if isinstance(v, (dict, list)) and ind < maxd:
                print(pad + str(k) + ": " + type(v).__name__ + "(" + str(len(v)) + ")")
                show(v, ind + 1, maxd)
            else:
                print(pad + str(k) + ": " + json.dumps(v, ensure_ascii=False)[:160])
    elif isinstance(o, list):
        for v in o[:2]:
            if isinstance(v, (dict, list)) and ind < maxd:
                print(pad + "- " + type(v).__name__ + "(" + str(len(v)) + ")")
                show(v, ind + 1, maxd)
            else:
                print(pad + "- " + json.dumps(v, ensure_ascii=False)[:160])
d = "1.0/runs/1.1_V9NE_cf1/sessions/m1v9nm2d__counterfact_P103__tes12__s5__v9nm2_auto"
print("FILES", sorted(os.listdir(d)))
for f in sorted(os.listdir(d)):
    p = os.path.join(d, f)
    print("  ", f, os.path.getsize(p))
r = json.load(open(os.path.join(d, "result.json")))
show(r, 0, 3)
