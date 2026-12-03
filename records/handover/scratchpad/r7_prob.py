import json, glob, os, sys
# read-only: paper-style probability scores from cf_prob.json files (format B = chat template)
def load(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if d.get("status") != "ok":
            continue
        out.append(d)
    return out
def nb_stats(d, fmt="B"):
    # neighbour items of the TEST half: kept by the paper rule (lp_true > lp_new), and how much lp_true itself fell
    n = keep = big_drop_kept = 0
    drops = []
    for it in d.get("items", []):
        if it.get("kind") not in ("neighbour", "neighbor", "neighbourhood", "neighborhood"):
            continue
        if not it.get("in_test") or it.get("dropped"):
            continue
        try:
            pt, pn = it["post"][fmt]["lp_true"]["mean"], it["post"][fmt]["lp_new"]["mean"]
            bt = it["pre"][fmt]["lp_true"]["mean"]
        except Exception:
            continue
        n += 1
        k = pt > pn
        keep += k
        drops.append(bt - pt)
        if k and (bt - pt) > 2.3:
            big_drop_kept += 1
    return n, keep, big_drop_kept, drops
kinds = set()
for d in load("1.0/runs/1.1_CFP_1.1_V9E_cf1/sessions/*/cf_prob.json")[:3]:
    for it in d.get("items", []):
        kinds.add(it.get("kind"))
print("item kinds:", kinds)
def agg(label, ds):
    N = K = BD = 0
    es = ps = 0.0
    m = 0
    alld = []
    for d in ds:
        s = (d.get("summary") or {}).get("B") or {}
        n, k, bd, dr = nb_stats(d)
        N += n; K += k; BD += bd; alld += dr
        if s.get("ES") is not None:
            es += s.get("ES") or 0; ps += s.get("PS") or 0; m += 1
    alld.sort()
    med = alld[len(alld) // 2] if alld else None
    print("%-34s sessions %3d | ES %.2f PS %.2f | test-half neighbours %4d: kept by the paper rule %.2f | kept by the rule but log p(old) fell >2.3 nats: %d (%.0f%% of kept) | median fall of log p(old) %.2f" % (
        label, len(ds), es / max(m, 1), ps / max(m, 1), N, K / max(N, 1), BD, 100.0 * BD / max(K, 1), med if med is not None else float("nan")))
V = {}
for d in load("1.0/runs/1.1_CFP_1.1_V9E_cf*/sessions/*/cf_prob.json"):
    V.setdefault(d.get("arm"), []).append(d)
for arm in ("v9_auto", "v9x_auto", "v8_auto", "v8x_auto", "tool_only_ref"):
    agg("V9E " + arm, V.get(arm, []))
M = {}
for d in load("1.0/runs/1.1_CFP_1.1_MEMIT_FCp_1/sessions/*/cf_prob.json"):
    M.setdefault(d.get("arm"), []).append(d)
for arm, ds in M.items():
    agg("FCp " + str(arm), ds)
# paired: v9n (dataset neighbours) vs v9 on the same pairs, where the rescoring exists
def keyof(d):
    return (d.get("task"), d.get("episode"), d.get("seed"))
v9 = {keyof(d): d for d in V.get("v9_auto", [])}
for tag, pat in (("v9n (dataset neighbours)", "1.0/runs/1.1_CFP_1.1_V9NDE_cf*/sessions/*/cf_prob.json"), ("v9nm2 (names only)", "1.0/runs/1.1_CFP_1.1_V9NE_cf*/sessions/*/cf_prob.json")):
    ds = load(pat)
    pairs = [(d, v9[keyof(d)]) for d in ds if keyof(d) in v9]
    print("== paired", tag, "rescored sessions", len(ds), "with a v9 partner", len(pairs))
    if not pairs:
        continue
    tn = tk = to = 0
    es1 = es0 = ps1 = ps0 = 0.0
    win = lose = 0
    rows = []
    for a, b in pairs:
        n1, k1, _, _ = nb_stats(a)
        n0, k0, _, _ = nb_stats(b)
        tn += n1; tk += k1; to += k0
        sa, sb = a["summary"]["B"], b["summary"]["B"]
        es1 += sa.get("ES") or 0; es0 += sb.get("ES") or 0; ps1 += sa.get("PS") or 0; ps0 += sb.get("PS") or 0
        win += k1 > k0; lose += k1 < k0
        rows.append("%s ep%s: neighbours kept %d vs %d of %d | ES %.0f vs %.0f | PS %.1f vs %.1f" % (str(a.get("task")).replace("counterfact_", ""), a.get("episode"), k1, k0, n1, sa.get("ES") or 0, sb.get("ES") or 0, sa.get("PS") or 0, sb.get("PS") or 0))
    for r in rows:
        print("    ", r)
    m = len(pairs)
    print("   TOTAL pairs %d: test-half neighbour score (paper rule) %.3f vs v9 %.3f (%d vs %d of %d) | pairs better:worse %d:%d | ES %.2f vs %.2f | PS %.2f vs %.2f" % (
        m, tk / max(tn, 1), to / max(tn, 1), tk, to, tn, win, lose, es1 / m, es0 / m, ps1 / m, ps0 / m))
