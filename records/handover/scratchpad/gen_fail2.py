import json, glob, os
for sd in sorted(glob.glob("1.1_FRESH2_v9vf2_c/sessions/*")):
    d = json.load(open(os.path.join(sd, "result.json")))
    print("==", os.path.basename(sd).split("__", 1)[1], "test", d.get("test_reward"), "target", d.get("test_target_success"), "kept", json.dumps(d.get("test_control_kept"))[:300], "KL", d.get("control_next_token_kl"))
    ex = d.get("example_outputs") or []
    from collections import Counter
    print("   example groups:", dict(Counter((e.get("group"), bool(e.get("success"))) for e in ex)))
    for e in ex:
        if not e.get("success") or "general" in str(e.get("group")):
            print("   [%s ok=%s] Q: %s | A: %s | 원래: %s" % (e.get("group"), e.get("success"), str(e.get("question"))[:90].replace("\n", " "), str(e.get("output"))[:150].replace("\n", " "), str(e.get("original_output"))[:80].replace("\n", " ")))
    for k in ("dev_detail_final", "test_detail", "test_groups", "test_detail_final"):
        if k in d: print("   ", k, json.dumps(d[k], ensure_ascii=False)[:500])
