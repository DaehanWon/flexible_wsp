import json, glob, os
B = "/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0/"
ps = []
for root in ("runs", "runs_hosts"):
    for pat in ("*counterfact_P103__tes0__s0__*", "*counterfact_P36__tes2__s1__*"):
        ps += glob.glob(B + root + "/*/sessions/" + pat + "/result.json")
for p in sorted(ps):
    run = p.split("/sessions/")[0].split("/")[-1]
    if run.startswith("1.1_M1v9e_") or run.startswith("1.1_V9E_"):
        print("SKIP (evaluation, not read):", run); continue
    d = json.load(open(p))
    bg = d["test_detail"]["by_group"]
    nb = bg.get("nearby_controls", {})
    gc = bg.get("general_controls", {})
    e = [x for x in d.get("edits", []) if x.get("edit_id") == d.get("final_edit_id")]
    k = e[0].get("strength_k") if e else None
    print("%-22s %-16s %-18s ep%s s%s | test %.3f tgt %s/%s | nearby base %s ret %s | gen %s/%s | ckl %.4g | gpu_h %.4f | k=%s | fin %s | commit-ver %s | status %s" % (run, d["arm"], d["task"], d["episode"], d["seed"], d["test_reward"], bg["targets"]["successes"], bg["targets"]["count"], nb.get("base_successes"), nb.get("retained"), gc.get("retained"), gc.get("base_successes"), d.get("control_next_token_kl") or float("nan"), d["cost"]["gpu_hours_target"], k, d.get("finished_at"), d.get("version"), d.get("status")))
    for t in d.get("test_target_outputs", []):
        print("      TGT OUT: %r | ORIG: %r | succ %s" % (t["output"][:110], t["original_output"][:60], t["success"]))
