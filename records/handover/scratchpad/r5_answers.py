import json, glob, os, sys
# read-only: print actual model answers (failures first) from recent sessions
def T(s, n=170):
    s = str(s).replace("\n", "\\n")
    return s[:n]
def sess(run_glob, arm=None):
    out = []
    for p in sorted(glob.glob("1.0/runs/" + run_glob + "/sessions/*/result.json")):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        if arm and r.get("arm") != arm:
            continue
        out.append((r, p))
    return out
def show_targets(r, tag):
    print("  [%s] %s ep%s s%s arm=%s test=%.2f tgt=%s dev=%.2f k=%s" % (tag, r.get("task"), r.get("episode"), r.get("seed"), r.get("arm"),
          r.get("test_reward") or 0, r.get("test_target_success"), r.get("dev_reward_final") or 0,
          [e.get("strength_k") for e in (r.get("edits") or []) if e.get("edit_id") == r.get("final_edit_id")]))
    for t in (r.get("test_target_outputs") or [])[:3]:
        print("     Q:", T(t.get("question"), 200))
        print("     edited :", T(t.get("output")), "| ok=", t.get("success"))
        print("     original:", T(t.get("original_output"), 110))
    for t in (r.get("example_outputs") or []):
        if t.get("group") != "general_controls":
            print("     [%s] Q: %s" % (t.get("group"), T(t.get("question"), 120)))
            print("        edited: %s | orig: %s | ok=%s" % (T(t.get("output"), 110), T(t.get("original_output"), 80), t.get("success")))
print("#### A. v9nm2 evaluation sessions whose test target failed, with the v9 partner")
V9 = {(r.get("task"), r.get("episode"), r.get("seed")): r for r, p in sess("1.1_V9E_cf*", "v9_auto")}
n = 0
for r, p in sess("1.1_V9NE_cf*", "v9nm2_auto"):
    if (r.get("test_target_success") or 0) < 1.0:
        show_targets(r, "v9nm2")
        o = V9.get((r.get("task"), r.get("episode"), r.get("seed")))
        if o:
            show_targets(o, "v9   ")
        g = ((r.get("detail") or {}).get("v9n") or {}).get("strength_gate") or {}
        for name, gg in g.items():
            if isinstance(gg, dict):
                pk = str(gg.get("picked_k"))
                ans = (gg.get("answers") or {}).get(pk) or []
                print("     gate held-out neighbours at picked k=%s (%s):" % (pk, T(gg.get("why"), 150)))
                for a in ans[:4]:
                    print("        -", T(a, 110))
        n += 1
print("#### B. v9nm2 sessions that lost test neighbours: gate answers at the picked k and one step above")
m = 0
for r, p in sess("1.1_V9NE_cf*", "v9nm2_auto"):
    g = (r.get("test_detail") or {}).get("by_group", {}).get("nearby_controls", {})
    if g.get("base_successes", 0) - g.get("retained", 0) >= 2 and m < 4:
        m += 1
        v = (r.get("detail") or {}).get("v9n") or {}
        print("  %s ep%s s%s: test neighbours kept %s of %s; edit %s: %s -> %s ; names passed %s" % (r.get("task"), r.get("episode"), r.get("seed"), g.get("retained"), g.get("base_successes"), T(v.get("subject"), 40), v.get("old"), v.get("new"), v.get("passed_screen")))
        print("     training neighbour statements:", [T(x.get("statement"), 60) for x in (v.get("train") or [])[:4]])
        for name, gg in (v.get("strength_gate") or {}).items():
            if isinstance(gg, dict):
                pk = gg.get("picked_k")
                for kk in (pk, (pk or 0) + 1):
                    ans = (gg.get("answers") or {}).get(str(kk)) or []
                    print("     held-out at k=%s:" % kk, [T(a, 70) for a in ans[:5]])
        for t in (r.get("example_outputs") or []):
            if t.get("group") != "general_controls":
                print("     [%s] Q: %s | edited: %s | orig: %s | ok=%s" % (t.get("group"), T(t.get("question"), 90), T(t.get("output"), 90), T(t.get("original_output"), 60), t.get("success")))
print("#### C. range table (selective withholding) failures and one success")
for r, p in sess("1.1_RANGE_v9_sfw"):
    if (r.get("test_reward") or 0) < 0.5 or r.get("episode") == 8:
        show_targets(r, "v9 sfw")
        tv = (r.get("detail") or {}).get("teacher_v9") or {}
        print("     teacher chosen:", tv.get("chosen"), "| modes:", T(json.dumps(tv.get("modes"), ensure_ascii=False), 420))
print("#### D. second model smoke (Qwen3.5-4B)")
for r, p in sess("1.1_T2_smoke"):
    show_targets(r, "T2")
print("#### E. failure-collect-replay v9r2: sessions under 0.5")
for r, p in sess("1.1_M1v9r2_A"):
    if (r.get("test_reward") or 0) < 0.5:
        show_targets(r, "v9r2")
        pp = os.path.join(os.path.dirname(p), "probes.jsonl")
        if os.path.exists(pp):
            L = open(pp).read().splitlines()
            print("     probes.jsonl lines:", len(L))
            for ln in L[:3]:
                print("       ", T(ln, 300))
print("#### F. same-pair AlphaEdit / MEMIT plain (chat generation test), first failures")
c = 0
for r, p in sess("1.1_MEMIT_V9Ep_*"):
    if (r.get("test_target_success") or 0) < 1.0 and c < 4:
        c += 1
        show_targets(r, "memit/alpha")
print("#### G. structured response (range table): two sessions")
for r, p in sess("1.1_RANGE_v9_srd")[:2]:
    show_targets(r, "v9 srd")
