import json, glob, re, random
from math import comb
def load(pats, arm=None):
    out = {}
    for pat in pats:
        for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
            m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", f.split("/")[-2])
            if not m or (arm and m.group(4) != arm): continue
            d = json.load(open(f))
            if d.get("status") != "ok": continue
            if (((d.get("sanity") or {}).get("reproduction") or {}).get("match_rate") or 0) < 0.9: continue
            s = (d.get("summary") or {}).get("B") or {}
            out[(m.group(1), int(m.group(2)))] = {"ES": s.get("ES"), "PS": s.get("PS"), "NS": ((s.get("subsets") or {}).get("NS_test") or {}).get("value")}
    return out
def hm(e):
    xs = [e["ES"], e["PS"], e["NS"]]
    return 0.0 if any(x is None or x <= 0 for x in xs) else 3 / sum(1 / x for x in xs)
def sign_p(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0
def load2(pats, arm):
    out = {}
    for pat in pats:
        for f in glob.glob(pat + "/sessions/*/cf_prob.json"):
            m = re.match(r"\w+?__(counterfact_P\d+)__tes(\d+)__s(\d+)__(\w+)$", f.split("/")[-2])
            if not m or m.group(4) != arm: continue
            d = json.load(open(f))
            if d.get("status") != "ok": continue
            out[(m.group(1), int(m.group(2)))] = d
    return out
nl = load(["1.1_CFP_1.1_V9NL412_cf*", "1.1_CFP_1.1_V9NL412_ae*"], "v9nL412_auto")
ae = load(["1.1_CFP_1.1_AEFIX_F48p_*"], "alphaedit_mo_plain_ref")
nlr = load2(["1.1_CFP_1.1_V9NL412_cf*", "1.1_CFP_1.1_V9NL412_ae*"], "v9nL412_auto")
keys = sorted(k for k in nl if k in ae)
print("case | ours ES PS NS | AE ES PS NS")
for k in keys:
    a, b = nl[k], ae[k]
    flag = ("NS-" if b["NS"] - a["NS"] > 1e-9 else "") + (" PS+" if a["PS"] - b["PS"] > 1e-9 else "") + (" PS-" if b["PS"] - a["PS"] > 1e-9 else "")
    print(f"{k[0]}:{k[1]} | {a['ES']:.2f} {a['PS']:.2f} {a['NS']:.2f} | {b['ES']:.2f} {b['PS']:.2f} {b['NS']:.2f} | {flag}")
k0 = keys[0]; d = nlr[k0]
print("cf_prob keys:", list(d.keys())); s = (d.get("summary") or {}).get("B") or {}
print("summary.B keys:", list(s.keys())); print("subsets:", json.dumps(s.get("subsets"), ensure_ascii=False)[:600])
for k in keys:
    a, b = nl[k], ae[k]
    if b["NS"] - a["NS"] > 1e-9:
        d = nlr[k]; s = (d.get("summary") or {}).get("B") or {}
        print("== NS loss", k, json.dumps({kk: s.get(kk) for kk in s if kk not in ("subsets",)}, ensure_ascii=False)[:500])
        for kk in ("case", "requested_rewrite", "rewrite", "neighborhood_prompts", "items"):
            if kk in d: print("  ", kk, json.dumps(d[kk], ensure_ascii=False)[:700])
