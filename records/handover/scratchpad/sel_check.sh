cd /data/daehan/Flexible_WSP && python3 - <<'PY'
import json, glob, zipfile, re, collections
P = set("counterfact_P103:11:4,counterfact_P103:12:5,counterfact_P106:30:4,counterfact_P106:38:5,counterfact_P108:12:4,counterfact_P108:18:5,counterfact_P127:11:4,counterfact_P127:12:5,counterfact_P136:60:4,counterfact_P136:75:5,counterfact_P138:16:4,counterfact_P138:17:5,counterfact_P140:11:4,counterfact_P140:16:5,counterfact_P1412:25:4,counterfact_P1412:39:5".split(","))
jobs = {"nl": ["1.1_V9NL412_cf1","1.1_V9NL412_cf2","1.1_V9NDE_cf1","1.1_V9NDE_cf2"], "ae": ["1.1_AEFIX_F48p_1","1.1_AEFIX_F48p_2"], "aec": ["1.1_AEFIX_F48c_1","1.1_AEFIX_F48c_2"]}
for j, runs in jobs.items():
    cnt = collections.Counter(); cases = collections.defaultdict(set); info = collections.Counter()
    for run in runs:
        for rp in sorted(glob.glob(f"1.0/runs/{run}/sessions/*/result.json")):
            r = json.load(open(rp))
            try: ck = f"{r.get('task')}:{int(r.get('episode'))}:{int(r.get('seed'))}"
            except Exception: ck = None
            if ck not in P: continue
            npz = rp.replace("result.json", "edits.npz")
            try:
                names = [n[:-4] for n in zipfile.ZipFile(npz).namelist()]
            except Exception as e:
                names = ["ERR"]
            ls = sorted({int(m.group(2)) for n in names for m in [re.match(r"s(\d+)_u_L(\d+)$", n)] if m})
            ns = len([n for n in names if re.match(r"s\d+_scale$", n)])
            arm = r.get("arm")
            cnt[(run, arm)] += 1; cases[arm].add(ck)
            info[(arm, f"L{ls[0] if ls else None}-L{ls[-1] if ls else None} n{len(ls)} stack{ns}", r.get("status"))] += 1
    print("==", j)
    for k, v in sorted(cnt.items()): print("  ", k, v)
    for a, s in cases.items(): print("   cases", a, len(s), "missing", sorted(P - s)[:4])
    for k, v in sorted(info.items(), key=str): print("   ", k, v)
PY
