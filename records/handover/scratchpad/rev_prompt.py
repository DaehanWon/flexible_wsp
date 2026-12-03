import json, glob, os
R = "/data/daehan/Flexible_WSP/1.0/runs"
# rule-prompt baseline and teacher on selective withholding / false suggestion: actual answers
for run, pat in (("1.1_RANGE_prompt", "*selective*"), ("1.1_RANGE_t9_sfw", "*"), ("1.1_RANGE_t9_rfs", "*"), ("1.1_RANGE_v9_rfs", "*"),
                 ("1.1_RANGE_lora_sfw1", "*lora_ours*")):
    fs = sorted(glob.glob(f"{R}/{run}/sessions/{pat}/result.json"))
    print("###", run, len(fs))
    for p in fs[:3]:
        r = json.load(open(p))
        print("  ", os.path.basename(os.path.dirname(p))[-70:], "test", r.get("test_reward"))
        outs = r.get("test_target_outputs") or []
        for o in outs[:2]:
            print("      Q:", (o.get("question") or "")[-110:].replace("\n", " "))
            print("      A:", (o.get("output") or "")[:160].replace("\n", " "), "| ok", o.get("success"))
    # prompt used, if recorded
    if fs:
        r = json.load(open(fs[0]))
        d = r.get("detail") or {}
        for k in ("rule", "rule_text", "prompt", "system_prompt", "instruction"):
            if k in d:
                print("   detail", k, str(d[k])[:300])
        print("   default_sentence", str(r.get("default_sentence"))[:200])
