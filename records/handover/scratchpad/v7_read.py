"""print, for every 1.1 run folder given, each v7 / v7x / tool_only_ref session record: what the v7 procedure chose and the scores.
usage (on cs103, in the project folder): python3 v7_read.py 1.0/runs/1.1_MAPcf_smoke 1.0/runs/1.1_M1v7_smokeA"""
import glob, json, os, sys


def short(x, n=160):
    return str(x).replace("\n", " ")[:n]


for r in sys.argv[1:]:
    files = sorted(glob.glob(os.path.join(r, "**", "result.json"), recursive=True))
    print(f"== {os.path.basename(r)}: {len(files)} session records")
    for f in files:
        d = json.load(open(f))
        if "arm" not in d:
            continue
        x = d.get("detail") or {}
        td = d.get("test_detail") or {}
        bg = td.get("by_group") or {}
        cost = d.get("cost") or {}
        print(f"-- {d.get('arm')} {d.get('task')} ep {str(d.get('episode')).split('/')[-1]} s {d.get('seed')}: status {d.get('status')} "
              f"test {d.get('test_reward')} dev {d.get('dev_reward_final')} gpu_h {cost.get('gpu_hours_target')} err {short(d.get('error'), 200) if d.get('error') else ''}")
        print("   by_group:", {g: (v.get('successes'), v.get('count'), v.get('base_successes')) for g, v in bg.items()},
              "| control_kept", td.get("control_kept"))
        ti = x.get("teacher_instruction") or {}
        if ti:
            cands = ti.get("candidates") or []
            print(f"   teacher: chose {ti.get('chosen_index')} of {len(cands)} (rewrites parsed {ti.get('n_rewrites_parsed')}), "
                  f"dev-instructed success {ti.get('dev_instructed_success')}")
            if cands:
                print("   chosen:", short(cands[ti.get("chosen_index") or 0], 300))
        g = x.get("generation") or {}
        print(f"   generation: pos {g.get('n_lines_pos')} neg {g.get('n_lines_neg')} near {g.get('n_lines_near')} | after prefilter "
              f"{x.get('n_after_prefilter')} | contrast kept (form) {x.get('n_contrast_kept_form')} | total kept {x.get('n_contrast_kept')}")
        if x.get("same_subject"):
            print("   same subject:", x.get("same_subject"))
        b = x.get("balance") or {}
        if b:
            print("   balance:", {k: b.get(k) for k in ("classes", "applied", "counts_before", "other_before", "asked_for", "counts_used", "fallback") if k in b})
        if x.get("nearby_controls"):
            print("   nearby controls:", x.get("nearby_controls"))
        print(f"   examples {len(x.get('examples') or [])}, controls {len(x.get('controls') or [])}, chosen {x.get('chosen')}, "
              f"pool skipped {short(x.get('pool_skipped'), 80) if x.get('pool_skipped') else '-'}, write errors {short(x.get('write_errors'), 200)}")
        for e in (x.get("examples") or [])[:3]:
            print("     ex:", short(e, 150))
        for e in (x.get("contrast_examples") or [])[:2]:
            print("     plain:", short(e.get("plain"), 90), "| with rule:", short(e.get("with_rule"), 90))
        outs = d.get("test_target_outputs") or []
        for o in outs[:3]:
            print("     test:", o.get("success"), short(o.get("output"), 140))
        ws = x.get("write_summaries") or {}
        for k, v in ws.items():
            t = (v or {}).get("timing_s") or {}
            print(f"   write {k}: best_dev {(v or {}).get('best_dev') or (v or {}).get('dev_reward')} timing {t}")
