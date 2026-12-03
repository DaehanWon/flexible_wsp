import json, glob, os, re
root = "/data/daehan/Flexible_WSP/1.0/runs"
rows = {}
for run in ("1.1_M1v9pq_A", "1.1_M1v9pq_B"):
    for d in glob.glob(f"{root}/{run}/sessions/*"):
        p = os.path.join(d, "result.json")
        if not os.path.exists(p): continue
        r = json.load(open(p))
        if r.get("status") != "ok": continue
        m = re.search(r"__(counterfact_P\d+__tes\d+__s\d+)__(\w+)$", os.path.basename(d))
        if not m: continue
        c = r.get("cost") or {}
        rows.setdefault(m.group(2), {})[m.group(1)] = (r.get("test_reward"), c.get("target_flops"), c.get("gpu_hours_target"), c.get("wall_clock_s"), c.get("target_tokens_in"))
# v9 on the same pairs from any run
v9 = {}
for d in glob.glob(f"{root}/*/sessions/*__v9_auto"):
    m = re.search(r"__(counterfact_P\d+__tes\d+__s\d+)__v9_auto$", os.path.basename(d))
    p = os.path.join(d, "result.json")
    if m and os.path.exists(p):
        r = json.load(open(p))
        if r.get("status") == "ok":
            c = r.get("cost") or {}
            v9.setdefault(m.group(1), (r.get("test_reward"), c.get("target_flops"), c.get("gpu_hours_target"), c.get("wall_clock_s"), d.split("/runs/")[1].split("/")[0]))
lora = {}
for d in glob.glob(f"{root}/*/sessions/*lora_cd_ref*"):
    m = re.search(r"__(counterfact_P\d+__tes\d+__s\d+)__lora_cd_ref", os.path.basename(d))
    p = os.path.join(d, "result.json")
    if m and os.path.exists(p):
        r = json.load(open(p))
        if r.get("status") == "ok":
            c = r.get("cost") or {}
            lora.setdefault(m.group(1), (r.get("test_reward"), c.get("target_flops"), c.get("gpu_hours_target")))
pairs = sorted(set().union(*[set(v) for v in rows.values()]))
print("pairs", len(pairs))
for arm in sorted(rows):
    v = rows[arm]
    ks = [k for k in pairs if k in v]
    f = [v[k][1] for k in ks if v[k][1]]; g = [v[k][2] for k in ks if v[k][2]]; t = [v[k][0] for k in ks if v[k][0] is not None]
    print(f"{arm:12s} n {len(ks)} reward {sum(t)/len(t):.3f} flops {sum(f)/len(f):.2e} gpuh {sum(g)/len(g):.4f}")
ks = [k for k in pairs if k in v9]
print(f"v9 same pairs n {len(ks)} reward {sum(v9[k][0] for k in ks)/max(1,len(ks)):.3f} flops {sum(v9[k][1] or 0 for k in ks)/max(1,len(ks)):.2e} gpuh {sum(v9[k][2] or 0 for k in ks)/max(1,len(ks)):.4f} runs {sorted(set(v9[k][4] for k in ks))[:4]}")
ks = [k for k in pairs if k in lora]
print(f"lora_cd same pairs n {len(ks)} reward {sum(lora[k][0] for k in ks)/max(1,len(ks)):.3f} flops {sum(lora[k][1] or 0 for k in ks)/max(1,len(ks)):.2e} gpuh {sum(lora[k][2] or 0 for k in ks)/max(1,len(ks)):.4f}")
# paired per arm vs v9 on shared pairs
for arm in sorted(rows):
    ks = [k for k in pairs if k in rows[arm] and k in v9]
    if ks:
        print(f"  {arm} vs v9 on {len(ks)}: reward {sum(rows[arm][k][0] - v9[k][0] for k in ks)/len(ks):+.3f}  flops ratio {sum(rows[arm][k][1] for k in ks)/max(1,sum(v9[k][1] or 0 for k in ks)):.2f}")
