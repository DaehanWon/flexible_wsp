import json, glob, os, re, sys
# read-only: how many model-listed neighbour names contain the old answer or share a word with the edited subject,
# and how the held-out gate retention at the installed strength compares with the test neighbours
def norm(s):
    return re.sub(r"\s+", " ", str(s).casefold()).strip()
def words(s):
    return set(w for w in re.findall(r"[^\W\d_]+", norm(s)) if len(w) >= 3)
STOP = set("the of and for von van der del la le de di da al el bin ibn".split())
def load(run_glob, arm):
    out = []
    for p in sorted(glob.glob("1.0/runs/" + run_glob + "/sessions/*/result.json")):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        if r.get("arm") == arm:
            out.append(r)
    return out
for label, rg, arm in (("v9nm2 (model-listed names only)", "1.1_V9NE_cf*", "v9nm2_auto"), ("v9n (dataset records first)", "1.1_V9NDE_cf*", "v9n_auto")):
    tot = dict(names=0, has_old=0, share=0, either=0, gen=0, data=0, sess=0)
    hold_kept = hold_n = test_kept = test_base = 0
    rows = []
    for r in load(rg, arm):
        v = (r.get("detail") or {}).get("v9n") or {}
        if not v.get("applies"):
            continue
        old, subj = v.get("old"), v.get("subject")
        sw = words(subj) - STOP
        names = (v.get("train") or []) + (v.get("held_out_items") or [])
        a = b = c = 0
        for x in names:
            nm = x.get("name")
            ho = norm(old) in norm(nm)
            sh = bool((words(nm) - STOP) & sw)
            a += ho; b += sh; c += (ho or sh)
            tot["gen"] += x.get("source", "").startswith("generated"); tot["data"] += x.get("source") == "dataset"
        tot["names"] += len(names); tot["has_old"] += a; tot["share"] += b; tot["either"] += c; tot["sess"] += 1
        g = (r.get("test_detail") or {}).get("by_group", {}).get("nearby_controls", {})
        sg = v.get("strength_gate") or {}
        hk = hn = None
        for name, gg in sg.items():
            if isinstance(gg, dict) and gg.get("n"):
                hk = (gg.get("retention") or {}).get(str(gg.get("picked_k")))
                hn = gg.get("n")
        if hn:
            hold_kept += hk or 0; hold_n += hn
            test_kept += g.get("retained", 0); test_base += g.get("base_successes", 0)
        rows.append("%s ep%s old=%s subj=%s | names %d: contain old %d, share a word with subject %d | held-out kept %s/%s at installed k | test neighbours kept %s/%s | e.g. %s" % (
            str(r.get("task")).replace("counterfact_", ""), r.get("episode"), old, str(subj)[:28], len(names), a, b, hk, hn, g.get("retained"), g.get("base_successes"),
            "; ".join(str(x.get("name"))[:26] for x in names[:4])))
    print("=====", label, "sessions with the neighbour step:", tot["sess"])
    for x in rows:
        print("  ", x[:330])
    n = max(tot["names"], 1)
    print("  TOTAL names %d (generated %d, dataset %d): contain the old answer %d (%.0f%%), share a word with the subject %d (%.0f%%), either %d (%.0f%%)" % (
        tot["names"], tot["gen"], tot["data"], tot["has_old"], 100.0 * tot["has_old"] / n, tot["share"], 100.0 * tot["share"] / n, tot["either"], 100.0 * tot["either"] / n))
    print("  held-out neighbours kept at the installed strength: %d/%d = %.2f ; test neighbours kept in the same sessions: %d/%d = %.2f" % (
        hold_kept, hold_n, hold_kept / max(hold_n, 1), test_kept, test_base, test_kept / max(test_base, 1)))
