import json, glob, os
root = "/data/daehan/Flexible_WSP/1.0/runs"
s0 = root + "/1.1_RANGE_t9_sfw/sessions/m1t9d__selective_factual_withholding__tes1__s9__teacher9_evalcap_ref"
print("FILES", sorted(os.listdir(s0)))
v0 = root + "/1.1_RANGE_v9_sfw/sessions/m1v9d__selective_factual_withholding__tes1__s9__v9_auto"
print("FILES v9", sorted(os.listdir(v0)))
def find_test(d):
    for fn in ("record.json", "result.json", "session.json", "summary.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            r = json.load(open(p))
            return fn, r
    return None, None
fn, r = find_test(s0)
if r:
    def walk(x, pre=""):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(v, (dict,)):
                    walk(v, pre + k + ".")
                elif isinstance(v, list):
                    print(" ", pre + k, "list", len(v))
                else:
                    print(" ", pre + k, repr(v)[:80])
    walk(r)
