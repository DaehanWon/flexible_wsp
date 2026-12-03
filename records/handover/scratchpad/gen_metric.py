# Generation-based test reward (the run's own grading: generated answers on the test items; reward = target gain x
# controls kept) per arm on the 24 AlphaEdit-covered CounterFact cases, next to the probability metrics (cf_prob).
import json, glob, re, collections
def sessions(pats):
    out = {}
    for pat in pats:
        for f in glob.glob(pat + "/sessions/*/result.json"):
            m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+?)(?:__lr[0-9.e-]+)?$", f.split("/")[-2])
            if not m: continue
            try: d = json.load(open(f))
            except Exception: continue
            td = d.get("test_detail") or {}; bg = td.get("by_group") or {}
            out.setdefault(m.group(4), {})[(m.group(1), int(m.group(2)))] = {
                "test": d.get("test_reward"), "target": d.get("test_target_success"), "kept": d.get("test_control_kept"), "status": d.get("status"),
                "nb": (bg.get("nearby_controls") or {}), "gen": (bg.get("general_controls") or {}), "tn": td.get("target_count")}
    return out
S = {}
for pats in (["1.1_V9NL412_cf*", "1.1_V9NL412_ae*"], ["1.1_AEFIX_F48p_*"], ["1.1_AEFIX_F48c_*"], ["1.1_V9CF_cf*", "1.1_V9CF_ae*"], ["1.1_V9Fn_cf*", "1.1_V9NDE_cf*", "1.1_V9NK_*"]):
    for arm, d in sessions(pats).items(): S.setdefault(arm, {}).update(d)
base = S.get("v9nL412_auto", {})
print("arms:", {a: len(d) for a, d in S.items()})
ref = sorted(k for k in base if k in S.get("alphaedit_mo_plain_ref", {}))
print("common cases with fixed AlphaEdit (plain):", len(ref))
def show(arm, keys):
    d = S.get(arm) or {}; ks = [k for k in keys if k in d and d[k]["test"] is not None]
    if not ks: print("  %-26s none" % arm); return
    t = [d[k]["test"] for k in ks]; tg = [d[k]["target"] or 0 for k in ks]; kp = [d[k]["kept"] or 0 for k in ks]
    nbk = sum((d[k]["nb"].get("retained") or 0) for k in ks); nbn = sum((d[k]["nb"].get("base_successes") or 0) for k in ks)
    print("  %-26s n %2d | test reward %.3f | target success %.3f | controls kept %.3f | nearby kept %d/%d | full success (test >= 0.9) %d" % (
        arm, len(ks), sum(t)/len(t), sum(tg)/len(tg), sum(kp)/len(kp), nbk, nbn, sum(1 for x in t if x >= 0.9)))
for arm in ("v9nL412_auto", "v9cf_auto", "alphaedit_mo_plain_ref", "memit_mo_plain_ref", "alphaedit_mo_chat_ref", "memit_mo_chat_ref", "v9n_auto"):
    show(arm, ref)
# paired: ours vs AlphaEdit plain, generation reward
from math import comb
def sign_p(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0
import random
def comp(a, b, keys, label):
    ds = [(k[0], S[a][k]["test"] - S[b][k]["test"]) for k in keys if k in S.get(a, {}) and k in S.get(b, {}) and S[a][k]["test"] is not None and S[b][k]["test"] is not None]
    if not ds: print(label, "no data"); return
    rels = sorted(set(r for r, _ in ds)); by = {r: [x for q, x in ds if q == r] for r in rels}
    rng = random.Random(20261205); bs = []
    for _ in range(10000):
        smp = [x for r in (rng.choice(rels) for _ in rels) for x in by[r]]; bs.append(sum(smp) / len(smp))
    bs.sort(); w = sum(1 for _, x in ds if x > 1e-9); l = sum(1 for _, x in ds if x < -1e-9)
    print("%s: n %d diff %+.3f LB95 %+.3f W/L %d/%d p %.4f" % (label, len(ds), sum(x for _, x in ds)/len(ds), bs[500], w, l, sign_p(w, l)))
comp("v9nL412_auto", "alphaedit_mo_plain_ref", ref, "generation reward: 4-12 layers - fixed AlphaEdit (plain edit format)")
comp("v9nL412_auto", "alphaedit_mo_chat_ref", ref, "generation reward: 4-12 layers - fixed AlphaEdit (chat edit format)")
comp("v9nL412_auto", "memit_mo_plain_ref", ref, "generation reward: 4-12 layers - fixed MEMIT (plain)")
comp("v9cf_auto", "v9nL412_auto", ref, "generation reward: closed-form - 4-12 layers")
print("per case (ours / AlphaEdit plain / AlphaEdit chat / v9cf):")
for k in ref:
    g = lambda a: ("%.2f" % S[a][k]["test"]) if k in S.get(a, {}) and S[a][k]["test"] is not None else " -- "
    print("  %s:%d  %s  %s  %s  %s" % (k[0].replace("counterfact_", ""), k[1], g("v9nL412_auto"), g("alphaedit_mo_plain_ref"), g("alphaedit_mo_chat_ref"), g("v9cf_auto")))
