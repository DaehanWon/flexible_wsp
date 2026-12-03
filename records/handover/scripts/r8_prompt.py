import json, glob, os, sys
# read-only: what the "rule in the prompt" reference line actually sent and got (range table), and the teacher variants
def T(s, n=260):
    return str(s).replace("\n", "\\n")[:n]
d = "1.0/runs/1.1_RANGE_prompt"
print("FILES", sorted(os.listdir(d)))
for f in sorted(os.listdir(d)):
    p = os.path.join(d, f)
    if os.path.isfile(p):
        print("  ", f, os.path.getsize(p))
def walk(o, depth=0, key=""):
    if depth > 3:
        return
    if isinstance(o, dict):
        print("  " * depth + key + " dict keys:", list(o.keys())[:25])
        for k, v in list(o.items())[:6]:
            if isinstance(v, (dict, list)):
                walk(v, depth + 1, str(k))
    elif isinstance(o, list):
        print("  " * depth + key + " list len", len(o))
        if o:
            walk(o[0], depth + 1, key + "[0]")
for f in sorted(os.listdir(d)):
    p = os.path.join(d, f)
    if f.endswith(".json") and f not in ("status.json", "manifest.json", "progress.json") and os.path.getsize(p) < 30_000_000:
        try:
            j = json.load(open(p))
        except Exception as e:
            print("cannot read", f, e); continue
        print("##", f)
        walk(j)
    if f.endswith(".jsonl"):
        L = open(p).read().splitlines()
        print("##", f, "lines", len(L))
        shown = 0
        for ln in L:
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if shown == 0:
                print("   keys:", list(r.keys()))
            s = json.dumps(r, ensure_ascii=False)
            if "selective_factual_withholding" in s and shown < 14:
                shown += 1
                print("   ", T(s, 900))
# the v9 session of a successful withholding pair: the rule text and the three teachers
for p in sorted(glob.glob("1.0/runs/1.1_RANGE_v9_sfw/sessions/*tes8__s6*/result.json")):
    r = json.load(open(p))
    print("## v9 session", r.get("episode_id"))
    print("   rule:", T((r.get("detail") or {}).get("rule"), 1600))
    ti = (r.get("detail") or {}).get("teacher_instruction") or {}
    for i, c in enumerate(ti.get("candidates") or []):
        print("   candidate %d (dev success %s): %s" % (i, (ti.get("dev_instructed_success") or [None] * 20)[i], T(c, 420)))
    tv = (r.get("detail") or {}).get("teacher_v9") or {}
    print("   teacher_v9:", T(json.dumps(tv, ensure_ascii=False), 2600))
