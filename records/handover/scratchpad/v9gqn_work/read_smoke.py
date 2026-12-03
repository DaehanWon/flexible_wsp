import glob
import json
import sys

run = sys.argv[1]
files = sorted(glob.glob(f"{run}/sessions/*/result.json"))
for g in sys.argv[2:]:
    files += sorted(glob.glob(g))
for f in files:
    r = json.load(open(f))
    d = r.get("detail") or {}
    print("==", f.split("/")[-2], "status", r.get("status"), "err", str(r.get("error"))[:300])
    c = r.get("cost") or {}
    print(" test_reward", r.get("test_reward"), "test_target_success", r.get("test_target_success"),
          "test_control_kept", r.get("test_control_kept"), "dev_reward_final", r.get("dev_reward_final"))
    print(" target_flops", c.get("target_flops"), "wall_clock_s", c.get("wall_clock_s"), "tokens", c.get("target_tokens_in"),
          c.get("target_tokens_out"), "gpu_hours_target", c.get("gpu_hours_target"))
    mems = []

    def findmem(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "max_memory_reserved_gib" and isinstance(v, (int, float)):
                    mems.append(v)
                findmem(v)
        elif isinstance(o, list):
            for v in o:
                findmem(v)
    findmem(r.get("tool_calls"))
    findmem(d)
    print(" max_memory_reserved_gib (write_edit calls)", mems)
    td = r.get("test_detail") or {}
    bg = td.get("by_group") if isinstance(td, dict) else None
    print(" test by_group", {g: ({k: v for k, v in x.items() if not isinstance(v, (dict, list))} if isinstance(x, dict) else x)
                             for g, x in (bg or {}).items()})

    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                q = f"{p}.{k}" if p else k
                kl = k.lower()
                if any(x in kl for x in ("wall", "flops", "memory", "mem_", "peak", "reward", "target_tokens")) \
                        and not isinstance(v, (dict, list)):
                    if not q.startswith("detail.write_summaries") and "candidates" not in q and "dev_rewards" not in q:
                        print("  ", q, "=", v)
                walk(v, q)
    walk({k: v for k, v in r.items() if k != "detail"})
    v9n = d.get("v9n") or {}
    print(" v9n.applies", v9n.get("applies"), "dataset_records_used", v9n.get("dataset_records_used"),
          "held_out_for_gate", v9n.get("held_out_for_gate"), "controls_leading", v9n.get("controls_leading"),
          "passed_screen", v9n.get("passed_screen"), "screen_dataset", v9n.get("screen_dataset"))
    sg = v9n.get("strength_gate")
    print(" strength_gate present", sg is not None, {k: ({kk: vv for kk, vv in (v or {}).items()
                                                        if kk in ("n", "need", "retention", "passed", "picked_k", "v9_pick_k", "seconds", "error")}
                                                       if isinstance(v, dict) else v) for k, v in (sg or {}).items()})
    print(" installed", v9n.get("installed"))
    print(" v9gq", d.get("v9gq"))
    tp = d.get("timing_prepare") or {}
    print(" timing_prepare tokens_reread", tp.get("tokens_reread"), "reread_calls", tp.get("reread_calls"),
          "prepare_total_s", tp.get("prepare_total_s"), "prepare_other_s", tp.get("prepare_other_s"),
          "tokens_not_rerun", tp.get("tokens_not_rerun"), "pool hit", (tp.get("pool_controls") or {}).get("hit"))
    print(" chosen", d.get("chosen"), "strength_pick", d.get("strength_pick"))
    ws = d.get("write_summaries") or {}
    print(" write_summaries", {k: {kk: v.get(kk) for kk in ("best_k", "best_dev_reward", "dev_rewards", "timing_s")} for k, v in ws.items()})
    print(" frame_variants", {k: v for k, v in (d.get("frame_variants") or {}).items() if k in ("frames", "made", "asked", "added")})
    for tc in r.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        rec = tc.get("record") or {}
        res = tc.get("returned_summary") or {}
        ws = rec.get("warm_start") or {}
        print("  call", tc.get("name"), "n_examples", res.get("n_examples"), "n_controls", res.get("n_controls"),
              "dev_rewards", res.get("dev_rewards"), "best_k", res.get("best_k"),
              "warm", {k: (str(ws.get(k))[:120]) for k in ("alpha", "skipped", "ce_before", "ce_after")},
              "two_stage", rec.get("strength_two_stage"), "ctrl", {k: (rec.get("controls") or {}).get(k) for k in
                                                                  ("n", "negatives_base", "negatives_control", "expected_controls_per_step")})
for f in sorted(glob.glob(f"{run}/*.json"))[:10]:
    print("run file", f)
