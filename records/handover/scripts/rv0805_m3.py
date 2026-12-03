import json, glob, os, re
for d in sorted(glob.glob("1.1_M3p9e_qwen3.5-2b_*_test")):
    p = d + "/result.json"
    if not os.path.exists(p):
        pr = {}
        try:
            pr = json.load(open(d + "/progress.json"))
        except Exception:
            pass
        print(d, "running", {k: pr.get(k) for k in list(pr)[:6]}); continue
    r = json.load(open(p))
    c = r.get("cost") or {}
    print(d, "| arm", r.get("arm"), "| test", r.get("test_reward"), "tgt", r.get("test_target_success"), "ctl", r.get("test_control_kept"), "| gpuh_t", c.get("gpu_hours_target"), "gpuh_e", c.get("gpu_hours_editor"), "| calls", len(r.get("tool_calls") or []))
    task = r.get("task"); ep = r.get("episode"); seed = r.get("seed")
    # same task/episode by editor-free v9 anywhere
    for q in glob.glob(f"*/sessions/*{task}*ep{ep}*") + glob.glob(f"*/sessions/*{task}__tes{ep}__s{seed}__v9_auto"):
        rp = q + "/result.json"
        if os.path.exists(rp):
            x = json.load(open(rp))
            if x.get("status") == "ok":
                print("     same-task", q[:110], x.get("arm"), x.get("test_reward"))
