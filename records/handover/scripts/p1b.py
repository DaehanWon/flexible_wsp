import json, glob, os
R = "/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0/runs/1.1_MEMIT_smoke"
for p in sorted(glob.glob(R + "/sessions/*/result.json")):
    d = json.load(open(p))
    b = d["detail"]["baseline"]
    print("=" * 90)
    print(d["arm"], d["task"], "ep", d["episode"], "seed", d["seed"], "| test_reward", d["test_reward"], "| ckl", d["control_next_token_kl"], "| gpu_h", d["cost"]["gpu_hours_target"], "wall", d["cost"]["wall_clock_s"])
    print(" by_group", json.dumps(d["test_detail"]["by_group"]))
    print(" dev_final", json.dumps(d["dev_detail_final"].get("by_group")), "dev_reward", d["dev_reward_final"])
    z = b["z_opt"]
    lc = z["loss_curve"]
    print(" z_opt: init_norm %.0f delta %.1f clamp %.0f (delta/clamp %.3f, delta/init %.3f) steps %d first_nll %.3f last_nll %.4f last_kl %.4f z_err_after_install %.1f (err/delta %.2f)" % (z["init_norm"], z["delta_norm"], z["clamp_norm"], z["delta_norm"]/z["clamp_norm"], z["delta_norm"]/z["init_norm"], z["steps_run"], lc[0]["nll"], lc[-1]["nll"], lc[-1]["kl"], z["z_err_after_install"], z["z_err_after_install"]/z["delta_norm"]))
    print(" z_opt other keys:", [k for k in z if k not in ("loss_curve",)])
    print(" baseline keys:", list(b.keys()))
    for L in b["layers"]:
        print("  L", json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in L.items() if k != "eig_quantiles"}))
    print("  eigq L4:", b["layers"][0].get("eig_quantiles"))
    for k in b:
        if k not in ("z_opt", "layers", "hparams", "hparams_alphaedit", "mom2", "context_templates", "requested_rewrite", "method", "prompt_format"):
            print("  baseline.", k, ":", json.dumps(b[k], ensure_ascii=False)[:1500])
    for tc in d["tool_calls"]:
        print("  tool:", tc["name"], json.dumps(tc.get("returned_summary"), ensure_ascii=False)[:3500])
    print(" cost_parts", json.dumps(d["detail"]["cost_parts"]))
    print(" mom2 computed_now", b["mom2"]["computed_now"], "seconds", b["mom2"]["seconds"], "n_tokens", b["mom2"]["n_tokens"])
    for t in d["test_target_outputs"]:
        print("  TGT Q:", repr(t["question"]), "\n      OUT:", repr(t["output"]), "\n      ORIG:", repr(t["original_output"]), "succ", t["success"])
    for t in d["example_outputs"]:
        if t["group"] != "general_controls":
            print("  EX[%s] %s Q: %r\n      OUT: %r\n      ORIG: %r succ %s" % (t["group"], t["item_id"], t["question"], t["output"], t["original_output"], t["success"]))
    print(" n example_outputs", len(d["example_outputs"]), "groups", {g: sum(1 for t in d["example_outputs"] if t["group"] == g) for g in set(t["group"] for t in d["example_outputs"])})
    # general controls changed
    for t in d["example_outputs"]:
        if t["group"] == "general_controls" and t["output"] != t["original_output"]:
            print("  GEN changed:", repr(t["question"]), repr(t["output"]), repr(t["original_output"]), t["success"])
    print(" dev_detail_final keys:", list(d["dev_detail_final"].keys()))
import glob
print(open(R + "/status.json").read()[:800])
print(open(R + "/manifest.json").read()[:2500])
