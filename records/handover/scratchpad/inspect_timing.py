import json

for p in ["1.0/runs/1.1_M1fast_B/sessions/m1v9d__ifeval_no_comma__tes0__s0__v9_auto/result.json",
          "1.0/runs/1.1_M1v9d_devL/sessions/m1v9d__counterfact_P39__tes7__s0__v9_auto/result.json"]:
    r = json.load(open(p))
    print("==", p.split("/")[4], "dev items", {g: v.get("count") for g, v in (r["dev_detail_final"].get("by_group") or {}).items()})
    for c in r.get("tool_calls") or []:
        if c.get("name") != "write_edit":
            continue
        rec = c.get("record") or {}
        summ = c.get("returned_summary") or {}
        t = rec.get("timing_s") or summ.get("timing_s") or {}
        print(" write_edit seconds", c.get("seconds"), "timing", json.dumps(t)[:600])
    print(" keys of a write_edit record:", sorted((next((c for c in r["tool_calls"] if c.get("name") == "write_edit"), {}).get("record") or {}).keys())[:20])
    print(" summary keys:", sorted((next((c for c in r["tool_calls"] if c.get("name") == "write_edit"), {}).get("returned_summary") or {}).keys())[:30])
