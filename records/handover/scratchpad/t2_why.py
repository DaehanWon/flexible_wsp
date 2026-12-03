import json, glob, os
for d in sorted(glob.glob("/data/daehan/Flexible_WSP/1.0/runs/1.1_T2_A/sessions/*selective*")):
    r = json.load(open(os.path.join(d, "result.json")))
    det = r.get("detail") or {}
    tv = det.get("teacher_v9") or {}
    modes = {k: (v or {}).get("dev_success") for k, v in (tv.get("modes") or {}).items() if isinstance(v, dict) and "dev_success" in v}
    ti = det.get("teacher_instruction") or {}
    print("==", os.path.basename(d)[-45:], "test", r.get("test_reward"), "dev_final", r.get("dev_reward_final"))
    print("   teacher chosen", tv.get("chosen"), "modes dev", modes, "| instr dev succ", (ti.get("dev_instructed_success") or [])[:6])
    print("   chosen_edit", det.get("chosen_edit"), "| edits", [(e.get("strength_k"), round(e.get("strength") or 0, 2)) for e in (r.get("edits") or [])][:4])
    for e in (r.get("example_outputs") or [])[:4]:
        print("   ex:", str(e.get("question") or e.get("prompt"))[:80].replace("\n", " "), "=>", repr(str(e.get("output") or e.get("answer"))[:80]))
    tg = (tv.get("modes") or {}).get("gated") or {}
    print("   gated head", str(tg.get("head"))[:200])
