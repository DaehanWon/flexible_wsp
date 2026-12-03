import json, glob, os
root = "/data/daehan/Flexible_WSP/1.0/runs/1.1_RANGE_v9_rfs/sessions"
for d in sorted(glob.glob(root + "/*")):
    p = os.path.join(d, "result.json")
    if not os.path.exists(p): print(os.path.basename(d)[-60:], "no result"); continue
    r = json.load(open(p))
    det = r.get("detail") or {}
    tv = det.get("teacher_v9") or {}
    eds = r.get("edits") or []
    print(os.path.basename(d)[-50:], "| test", round(r.get("test_reward") or 0, 3), "dev", round(r.get("dev_reward_final") or 0, 3) if r.get("dev_reward_final") is not None else None,
          "| teacher chosen", tv.get("chosen"), "dev_succ", {k: (v or {}).get("dev_success") for k, v in (tv.get("modes") or {}).items() if isinstance(v, dict) and "dev_success" in v},
          "| chosen_edit", det.get("chosen_edit") or det.get("chosen"), "| edits", [(e.get("strength_k"), round(e.get("strength") or 0, 2)) for e in eds][:3])
    td = r.get("test_detail") or {}
    bg = td.get("by_group") or {}
    print("     targets", bg.get("targets"), "| gen", (bg.get("general_controls") or {}).get("retained"), "/", (bg.get("general_controls") or {}).get("base_successes"))
    ex = (r.get("test_target_outputs") or [])[:2]
    for e in ex:
        print("     Q:", str(e.get("question"))[:110].replace("\n", " "), "=>", repr(str(e.get("output") or e.get("answer"))[:120]))
