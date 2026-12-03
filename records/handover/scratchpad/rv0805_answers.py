import json, glob, os
root = "/data/daehan/Flexible_WSP/1.0/runs"
def show(pattern, k=2, n=2, w=260):
    ds = sorted(glob.glob(root + "/" + pattern), key=os.path.getmtime, reverse=True)[:k]
    for d in ds:
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            print("##", d.split("/runs/")[1], "no result"); continue
        r = json.load(open(p))
        print("##", d.split("/runs/")[1], "| status", r.get("status"), "| test", r.get("test_reward"), "| tgt", r.get("test_target_success"), "| ctl", r.get("test_control_kept"), "| kl", r.get("control_next_token_kl"))
        print("   rule:", str(r.get("default_sentence") or (r.get("detail") or {}).get("rule"))[:200])
        outs = r.get("test_target_outputs") or []
        for o in outs[:n]:
            print("   T>", json.dumps(o, ensure_ascii=False)[:w])
        ex = r.get("example_outputs") or []
        for o in ex[:1]:
            print("   E>", json.dumps(o, ensure_ascii=False)[:w])
show("1.1_RANGE_v9_rfs/sessions/*tes14*", 1, 3)
show("1.1_RANGE_v9_rfs/sessions/*tes6__*", 1, 2)
show("1.1_RANGE_t9_rfs/sessions/*tes14*", 1, 2)
show("1.1_RANGE_v9_sfw/sessions/*tes0__*", 1, 2)
show("1.1_RANGE_t9_sfw/sessions/*tes0__*", 1, 2)
show("1.1_RANGE_v9_srd/sessions/*", 1, 2)
show("1.1_T2_A/sessions/*", 1, 2)
show("1.1_M3p9e_qwen3.5-2b_*_test/sessions/*", 2, 2)
show("1.1_M3p9e_qwen3.5-2b_*_test", 2, 2)
show("1.1_V9Fn_cf1/sessions/*", 1, 2)
show("1.1_ICE48_1/sessions/*", 1, 2)
