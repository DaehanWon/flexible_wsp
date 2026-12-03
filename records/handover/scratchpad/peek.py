import json, glob, sys
st = json.load(open(f"1.0/runs/{sys.argv[1]}/status.json"))
print("status keys:", sorted(st.keys()))
print({k: v for k, v in st.items() if "mem" in k.lower() or "gib" in k.lower() or "peak" in k.lower()})
for p in sorted(glob.glob(f"1.0/runs/{sys.argv[1]}/sessions/*/result.json")):
    r = json.load(open(p)); d = r.get("detail") or {}; tv = d.get("teacher_v9") or {}
    print(p.split("/")[-2][-40:], "mode", tv.get("chosen"), "cfg", tv.get("teacher_cfg"), "edit", d.get("chosen"),
          "test", r.get("test_reward"), "wall", (r.get("cost") or {}).get("wall_clock_s"),
          "ntest", (r.get("test_detail") or {}).get("target_count"), (r.get("test_detail") or {}).get("control_denominator"))
