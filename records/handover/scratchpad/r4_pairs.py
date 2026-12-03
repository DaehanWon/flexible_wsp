import json, glob, os, sys
# read-only: paired table v9nm2 / v9n vs v9 on the 48 evaluation pairs (string-based scores from result.json)
def load(run_glob):
    out = {}
    for p in sorted(glob.glob("1.0/runs/" + run_glob + "/sessions/*/result.json")):
        try:
            r = json.load(open(p))
        except Exception as e:
            continue
        key = (r.get("task"), r.get("episode"), r.get("seed"))
        out.setdefault(r.get("arm"), {})[key] = (r, p)
    return out
E = load("1.1_V9E_cf*")
N = load("1.1_V9NE_cf*")
D = load("1.1_V9NDE_cf*")
def nb(r):
    g = (r.get("test_detail") or {}).get("by_group", {}).get("nearby_controls", {})
    return g.get("base_successes", 0), g.get("retained", 0), g.get("count", 0)
def k_of(r):
    e = r.get("edits") or []
    fid = r.get("final_edit_id")
    for x in e:
        if x.get("edit_id") == fid:
            return x.get("strength_k")
    return None
def gate(r):
    v = (r.get("detail") or {}).get("v9n") or {}
    sg = v.get("strength_gate") or {}
    res = []
    for name, g in sg.items():
        if isinstance(g, dict):
            res.append("%s:n%s need%s pass=%s pick%s v9pick%s ret=%s" % (name[:3], g.get("n"), g.get("need"), g.get("passed"), g.get("picked_k"), g.get("v9_pick_k"),
                       ",".join("%s:%s" % (a, b) for a, b in (g.get("retention") or {}).items())))
    return v.get("passed_screen"), v.get("kept_for_training"), v.get("held_out"), " | ".join(res)
for label, X, arm in (("v9nm2", N, "v9nm2_auto"), ("v9n", D, "v9n_auto")):
    A = X.get(arm, {})
    B = E.get("v9_auto", {})
    print("=====", label, "finished", len(A))
    tot = dict(n=0, tr_new=0.0, tr_old=0.0, ts_new=0.0, ts_old=0.0, nb_base=0, nb_new=0, nb_old=0, gh_new=0.0, gh_old=0.0, samek=0, gatepass=0, fewnames=0)
    for key in sorted(A.keys()):
        r, p = A[key]
        if key not in B:
            print("  no v9 partner", key)
            continue
        o, _ = B[key]
        b1, r1, c1 = nb(r)
        b0, r0, c0 = nb(o)
        ps, kt, ho, gs = gate(r)
        k1, k0 = k_of(r), k_of(o)
        tot["n"] += 1
        tot["tr_new"] += r.get("test_reward") or 0; tot["tr_old"] += o.get("test_reward") or 0
        tot["ts_new"] += r.get("test_target_success") or 0; tot["ts_old"] += o.get("test_target_success") or 0
        tot["nb_base"] += b1; tot["nb_new"] += r1; tot["nb_old"] += r0
        tot["gh_new"] += (r.get("cost") or {}).get("gpu_hours_target") or 0; tot["gh_old"] += (o.get("cost") or {}).get("gpu_hours_target") or 0
        tot["samek"] += int(k1 == k0)
        tot["gatepass"] += int("pass=True" in gs)
        tot["fewnames"] += int((ps or 0) < 8)
        print("  %-18s ep%-3s s%s | test %.2f vs %.2f | tgt %s vs %s | nb base %d(v9 %d) kept %d vs %d | k %s vs %s | dev %.2f vs %.2f | names %s tr%s ho%s | %s" % (
            key[0].replace("counterfact_", ""), key[1], key[2], r.get("test_reward") or 0, o.get("test_reward") or 0,
            r.get("test_target_success"), o.get("test_target_success"), b1, b0, r1, r0, k1, k0,
            r.get("dev_reward_final") or 0, o.get("dev_reward_final") or 0, ps, kt, ho, gs[:150]))
    n = max(tot["n"], 1)
    print("  TOTAL n=%d test %.3f vs %.3f | tgt %.3f vs %.3f | nb kept %d vs %d of %d | gpu-h %.3f vs %.3f | same k %d | gate passed %d | names<8 %d" % (
        tot["n"], tot["tr_new"] / n, tot["tr_old"] / n, tot["ts_new"] / n, tot["ts_old"] / n, tot["nb_new"], tot["nb_old"], tot["nb_base"],
        tot["gh_new"] / n, tot["gh_old"] / n, tot["samek"], tot["gatepass"], tot["fewnames"]))
