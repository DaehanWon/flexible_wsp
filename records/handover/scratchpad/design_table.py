import json, glob, sys
# Design-pair check (8 pairs = runs *_A + *_B): test targets, nearby (neighbour) retention, general kept, test reward, per variant
runs = sys.argv[1:] or ["1.1_M1v9n", "1.1_M1v9nm2", "1.1_M1v9nm3", "1.1_M1v9nm5", "1.1_M1v9nm4"]
if len(sys.argv) > 1 and sys.argv[1] == "keys":
    f = sorted(glob.glob("1.1_M1v9nm3_A/sessions/*/result.json"))[0]
    d = json.load(open(f))
    print(json.dumps(d["test_detail"])[:1500])
    sys.exit()
for pre in runs:
    rows = []
    for half in ("A", "B"):
        for f in sorted(glob.glob(f"{pre}_{half}/sessions/*/result.json")):
            d = json.load(open(f))
            if d.get("status") not in (None, "ok", "done"):
                continue
            td = d.get("test_detail") or {}
            bg = td.get("by_group") or {}
            tg = bg.get("targets") or {}
            nb = bg.get("nearby_controls") or {}
            gc = bg.get("general_controls") or {}
            rows.append((d["session_id"], tg.get("successes"), tg.get("count"), nb.get("retained"), nb.get("base_successes"),
                         gc.get("retained"), gc.get("base_successes"), d.get("test_reward")))
    if not rows:
        print(pre, "no sessions"); continue
    s = lambda i: sum((r[i] or 0) for r in rows)
    print(f"{pre:14s} sessions {len(rows)}  targets {s(1)}/{s(2)}  neighbours {s(3)}/{s(4)}  general {s(5)}/{s(6)}  test {sum(r[7] or 0 for r in rows)/len(rows):.3f}")
