import json, glob, os
root = "/data/daehan/Flexible_WSP/1.0/runs"
fs = sorted(glob.glob(root + "/1.1_V9Fd5_cf1/sessions/*/result.json"))
print(len(fs), fs[:2])
r = json.load(open(fs[0]))
print(list(r.keys()))
for k, v in r.items():
    if isinstance(v, list) and v and isinstance(v[0], dict):
        print(k, len(v), list(v[0].keys()))
    if isinstance(v, dict):
        print(k, "dict", list(v.keys())[:25])
