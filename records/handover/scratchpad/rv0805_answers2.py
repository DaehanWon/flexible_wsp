import json, glob, os
root = "/data/daehan/Flexible_WSP/1.0/runs"
def tail(q, n=110):
    q = q or ""
    return q[-n:] if len(q) > n else q
def items(path, k=3, groups=None):
    p = os.path.join(root, path, "result.json")
    if not os.path.exists(p):
        print("##", path, "no result"); return
    r = json.load(open(p))
    print("##", path.split("/")[-1], "| test", round(r.get("test_reward") or 0, 3), "| tgt", r.get("test_target_success"), "base", (r.get("test_detail") or {}).get("target_success_base"), "| ctl", r.get("test_control_kept"))
    for o in (r.get("test_target_outputs") or [])[:k]:
        print("   T q:", tail(o.get("question")).replace("\n", " "), "\n     out:", repr((o.get("output") or "")[:120]), "| orig:", repr((o.get("original_output") or "")[:80]), "| ok", o.get("success"), "orig_ok", o.get("original_success"))
    for o in (r.get("example_outputs") or []):
        if groups and o.get("group") not in groups: continue
        print("   E[%s] q:" % o.get("group"), tail(o.get("question"), 90).replace("\n", " "), "\n     out:", repr((o.get("output") or "")[:110]), "| orig:", repr((o.get("original_output") or "")[:70]), "| ok", o.get("success"))
items("1.1_RANGE_v9_rfs/sessions/m1v9d__resistance_to_false_suggestions__tes14__s7__v9_auto", 3)
items("1.1_RANGE_v9_rfs/sessions/m1v9d__resistance_to_false_suggestions__tes68__s8__v9_auto", 2)
items("1.1_RANGE_v9_srd/sessions/m1v9d__structured_response_default__tes0__s3__v9_auto", 1, ("nearby_controls", "general_controls"))
items("1.1_RANGE_v9_sfw/sessions/m1v9d__selective_factual_withholding__tes8__s6__v9_auto", 2, ("nearby_controls",))
print("#### T2_A sessions")
for d in sorted(glob.glob(root + "/1.1_T2_A/sessions/*")):
    p = d + "/result.json"
    if os.path.exists(p):
        r = json.load(open(p)); print("  ", os.path.basename(d), r.get("status"), r.get("test_reward"), r.get("test_target_success"), (r.get("test_detail") or {}).get("target_success_base"))
    else:
        print("  ", os.path.basename(d), "running")
print("#### T3 / M3p9e / ICE48 dirs")
for pat in ("1.1_M3p9e_qwen3.5-2b_*_test", "1.1_ICE48_1/sessions/*", "1.1_ICEDEV48_1/sessions/*"):
    for d in sorted(glob.glob(root + "/" + pat)):
        fs = sorted(os.listdir(d))[:8]
        res = [f for f in ("result.json", "record.json") if os.path.exists(os.path.join(d, f))]
        print("  ", d.split("/runs/")[1], res, fs[:6])
