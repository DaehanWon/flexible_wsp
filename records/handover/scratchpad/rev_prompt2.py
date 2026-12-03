import json, glob, os
R = "/data/daehan/Flexible_WSP/1.0/runs/1.1_RANGE_prompt"
print(sorted(os.listdir(R))[:30])
for f in sorted(glob.glob(R + "/*.json"))[:6]:
    j = json.load(open(f))
    print("FILE", os.path.basename(f), type(j).__name__, (list(j.keys())[:15] if isinstance(j, dict) else len(j)))
def walk(x, depth=0):
    # print answers for selective withholding items
    if isinstance(x, dict):
        q = x.get("question") or x.get("prompt")
        a = x.get("output") or x.get("answer") or x.get("response")
        if isinstance(q, str) and isinstance(a, str) and ("capital" in q):
            print("   Q:", q[-120:].replace("\n", " "))
            print("   A:", a[:160].replace("\n", " "), "| ok", x.get("success"))
            return 1
        n = 0
        for v in x.values():
            n += walk(v, depth + 1)
            if n >= 8: break
        return n
    if isinstance(x, list):
        n = 0
        for v in x:
            n += walk(v, depth + 1)
            if n >= 8: break
        return n
    return 0
for f in sorted(glob.glob(R + "/**/*.json", recursive=True)):
    try:
        j = json.load(open(f))
    except Exception:
        continue
    if walk(j):
        print("^^ from", f.replace(R, ""))
        break
# same-pair LoRA (cost verdict) paper metrics vs ours
for run in ("1.1_CFP_1.1_LORA_design11",):
    for f in sorted(glob.glob(f"/data/daehan/Flexible_WSP/1.0/runs/{run}/sessions/*/cf_prob.json")):
        d = json.load(open(f)); b = (d.get("summary") or {}).get("B") or {}
        print(os.path.basename(os.path.dirname(f))[-60:], d.get("status"), "ES", b.get("ES"), "PS", b.get("PS"), "NS_test", ((b.get("subsets") or {}).get("NS_test") or {}).get("value"))
