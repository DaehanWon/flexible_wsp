import json, glob, sys
d = glob.glob(sys.argv[1])[0]
r = json.load(open(d + "/result.json"))
td = r.get("test_detail") or {}
print("keys", list(td.keys())[:12])
items = td.get("items") or td.get("per_item") or []
print("n items", len(items))
for it in items:
    g = it.get("group"); sc = it.get("score", it.get("reward"))
    if g in ("nearby_controls",) or (sc is not None and sc < 1):
        print(g, sc, "| Q:", str(it.get("prompt") or it.get("question"))[:110].replace("\n"," "), "| A:", str(it.get("output") or it.get("answer"))[:90].replace("\n"," "))
