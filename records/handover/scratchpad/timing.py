import json, glob, sys
base = "/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP/1.0/runs/mlml_bengio/"
files = sorted(glob.glob(base + "1.1_M1v4_a2/sessions/*/result.json") + glob.glob(base + "1.1_M1v4_b2/sessions/*/result.json"))
print("n files", len(files))
for f in files:
    r = json.load(open(f))
    d = r.get("detail", {})
    print("=====", f.split("sessions/")[1].split("/")[0])
    print(" status", r.get("status"), "test", r.get("test_reward"), "chosen", d.get("chosen"),
          "gpu_h", r["cost"]["gpu_hours_target"], "wall", r["cost"]["wall_clock_s"])
    gen = d.get("generation", {})
    print(" gen lines pos/neg", gen.get("n_lines_pos"), gen.get("n_lines_neg"), "gen_tokens", gen.get("gen_tokens"),
          "n_after_prefilter", d.get("n_after_prefilter"), "n_contrast_kept", d.get("n_contrast_kept"),
          "examples", len(d.get("examples", [])), "controls", len(d.get("controls", [])))
    ws = d.get("write_summaries", {})
    for name, s in ws.items():
        t = s.get("timing_s", {})
        devk = sum(v for k, v in t.items() if k.startswith("dev_k"))
        k34 = sum(v for k, v in t.items() if k in ("dev_k3", "dev_k4"))
        km3 = t.get("dev_k-3", 0)
        print("  ", name, "teacher", t.get("teacher_and_negatives"), "controls", t.get("controls"), "train", t.get("train"),
              "devk_sum", round(devk, 1), "k3+k4", round(k34, 1), "k-3", km3, "total", t.get("total"),
              "best_k", s.get("best_k"), "best_dev", s.get("best_dev_reward"), "dev_rewards", s.get("dev_rewards"))
        print("     timing", t)
    # tool call times
    for c in r.get("tool_calls", []):
        print("   call", c.get("name"), "t", c.get("t"), "sec", c.get("seconds"), "tok", c.get("target_tokens"))
    for e in r.get("edits", []):
        fit = e.get("fit", {})
        lc = fit.get("loss_curve")
        if lc:
            first_below = next((p["step"] for p in lc if p["ce"] < 0.02), None)
            print("   edit", e.get("edit_id"), "k", e.get("k"), "ce<0.02 first step", first_below,
                  "curve ce", [(p["step"], p["ce"]) for p in lc][:12])
    print(" dev_rewards_seen edits:", sorted({x["edit_id"] for x in r.get("dev_rewards_seen", [])}))
    # first-step ce<0.02 for both candidates via tool_calls? only installed edit has fit
