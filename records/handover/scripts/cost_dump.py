import json, glob, os, re, sys
root = sys.argv[1]
for d in glob.glob(root + "/1.1_*RANGE*/sessions/*"):
    p = os.path.join(d, "result.json")
    if not os.path.exists(p): continue
    try: r = json.load(open(p))
    except Exception: continue
    if r.get("status") != "ok": continue
    m = re.search(r"__(selective_factual_withholding|structured_response_default|resistance_to_false_suggestions)__tes(\d+)__s(\d+)__(\w+?)(__lr[\d.]+)?$", os.path.basename(d))
    if not m: continue
    c = r.get("cost") or {}
    det = r.get("detail") or {}
    npar = None
    for k in ("n_params", "trainable_params", "lora_params", "edit_params"):
        if isinstance(det.get(k), (int, float)): npar = det.get(k)
    lc = det.get("lora") if isinstance(det.get("lora"), dict) else {}
    for k in ("n_params", "trainable_params", "params"):
        if isinstance(lc.get(k), (int, float)): npar = lc.get(k)
    print("\t".join(str(x) for x in (m.group(1), m.group(2), m.group(3), m.group(4), r.get("test_reward"), c.get("target_flops"), c.get("gpu_hours_target"), c.get("wall_clock_s"), npar)))
