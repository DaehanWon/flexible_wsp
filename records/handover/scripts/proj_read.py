import json, glob
# Read paraphrase items that pass as graded (lin) but fail after neighbour-direction removal (proj), format B; and
# neighbour test items that proj fixes. Prints prompt text, subject, margins.
n_show = 0
for f in sorted(glob.glob("1.1_CFS_V9NDE_cf*/sessions/*/cf_gate.json")):
    d = json.load(open(f))
    v = d.get("variants") or {}
    if "lin" not in v or "proj" not in v:
        continue
    cfp = f.replace("1.1_CFS_", "1.1_CFP_1.1_").replace("cf_gate.json", "cf_prob.json")
    try:
        items = {it["id"]: it for it in json.load(open(cfp)).get("items") or []}
    except Exception:
        items = {}
    for iid, kr in (d.get("key_ratios") or {}).items():
        items.setdefault(iid, {}).update({"kind": kr.get("kind"), "in_test": kr.get("in_test"), "id": iid})
    ml, mp = v["lin"]["margins"], v["proj"]["margins"]
    lost = [i for i in ml if i in mp and items.get(i, {}).get("kind") == "paraphrase" and ml[i]["B"] > 0 and mp[i]["B"] <= 0]
    gained = [i for i in ml if i in mp and items.get(i, {}).get("kind") == "neighbour" and items[i].get("in_test")
              and ml[i]["B"] <= 0 and mp[i]["B"] > 0]
    rw = [it for it in items.values() if it.get("kind") == "rewrite"]
    if not lost:
        continue
    print("==", f.split("/")[-2], "| subject:", d.get("subject"), "| new:", d.get("target_new"), "| true:", d.get("target_true"))
    if rw:
        print("  rewrite:", rw[0].get("prompt", "")[:120], "| lin", round(ml[rw[0]["id"]]["B"], 2), "proj", round(mp[rw[0]["id"]]["B"], 2))
    for i in lost[:2]:
        print("  PS lost:", items[i].get("prompt", "")[-140:], "| lin", round(ml[i]["B"], 2), "proj", round(mp[i]["B"], 2))
    for i in gained[:2]:
        print("  NS fixed:", items[i].get("prompt", "")[-120:], "| lin", round(ml[i]["B"], 2), "proj", round(mp[i]["B"], 2))
    print("  proj rec:", json.dumps((d.get("proj") or {}).get("proj"))[:200])
    n_show += 1
    if n_show >= 6:
        break
if n_show == 0:
    k = sorted(glob.glob("1.1_CFS_V9NDE_cf*/sessions/*/cf_gate.json"))[0]
    d = json.load(open(k)); print(list(d.keys())); print(json.dumps((d.get("items") or [{}])[0])[:400])
