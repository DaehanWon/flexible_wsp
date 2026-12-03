import json, glob, os
for pat in ("*counterfact_P106__tes50__s7__v9n_auto", "*counterfact_P1412__tes49__s6__v9n_auto"):
    for d in glob.glob("/data/daehan/Flexible_WSP/1.0/runs/1.1_V9Fn_cf*/sessions/" + pat):
        r = json.load(open(os.path.join(d, "result.json")))
        det = r.get("detail") or {}
        tv = det.get("teacher_v9") or {}
        v9n = det.get("v9n") or {}
        print("==", os.path.basename(d)[-45:], "test", r.get("test_reward"), "dev", r.get("dev_reward_final"))
        print("   rule:", str(det.get("rule"))[:160])
        print("   teacher chosen", tv.get("chosen"), "| modes", {k: (v or {}).get("dev_success") for k, v in (tv.get("modes") or {}).items() if isinstance(v, dict) and "dev_success" in v})
        print("   edits", [(e.get("strength_k"), round(e.get("strength") or 0, 2)) for e in (r.get("edits") or [])][:4], "| chosen_edit", det.get("chosen_edit"))
        sg = v9n.get("strength_gate") or {}
        print("   gate:", json.dumps(sg)[:300])
        for e in (r.get("test_target_outputs") or [])[:2]:
            print("   TEST Q:", str(e.get("question"))[:90].replace("\n", " "), "=>", repr(str(e.get("output") or e.get("answer"))[:90]))
        for e in (r.get("example_outputs") or [])[:3]:
            print("   ex:", str(e.get("question") or e.get("prompt"))[:70].replace("\n", " "), "=>", repr(str(e.get("output") or e.get("answer"))[:70]))
