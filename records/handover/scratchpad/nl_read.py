import json, glob, sys
for run in sys.argv[1:]:
    for d in sorted(glob.glob(run + "/sessions/*")):
        try: r = json.load(open(d + "/result.json"))
        except Exception: continue
        ed = r.get("edits") or []
        ls = [e.get("layer_set") for e in ed]
        det = r.get("detail") or {}
        lf = det.get("loss_first_last") or (ed[0].get("loss_first_last") if ed else None)
        sc = det.get("chosen_scale") or det.get("scale_k") or (ed[0].get("scale") if ed else None)
        bg = (r.get("test_detail") or {}).get("by_group") or {}
        nb = bg.get("nearby_controls") or {}
        print(run, d.split("__")[-3:], "dev", round(r.get("dev_reward_final") or 0, 3), "test", round(r.get("test_reward") or 0, 3), "layers", str(ls)[:40], "loss", lf, "scale", sc, "nb", f"{nb.get('retained')}/{nb.get('base_successes')}", "ndet", [k for k in det.keys()][:14])
