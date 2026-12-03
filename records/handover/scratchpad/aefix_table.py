"""old vs new per pair (run on cs103 from /data/daehan/Flexible_WSP/1.0/runs): python3 - <new_run> <old_run> <fmt_tag>
fmt_tag: chat (old c051 arms *_chat05_ref) or plain (old FCp_1 arms *_plain05_ref)"""
import glob
import json
import sys

new, old, tag = sys.argv[1], sys.argv[2], sys.argv[3]
oldtag = {"chat": "chat05", "plain": "plain05"}[tag]


def load(run, sid):
    try:
        r = json.load(open(f"{run}/sessions/{sid}/result.json"))
    except FileNotFoundError:
        return None, None
    try:
        c = json.load(open(f"1.1_CFP_{run}/sessions/{sid}/cf_prob.json"))
    except FileNotFoundError:
        c = None
    return r, c


def fmt(r, c):
    if r is None:
        return "missing"
    b = (r.get("detail") or {}).get("baseline") or {}
    n = b.get("request_prompt_target_nll") or {}
    z = b.get("z_opt") or {}
    s = ""
    if c:
        B, A = c["summary"]["B"], c["summary"]["A"]
        s = (f"B ES {B['ES']:.0f} PS {B['PS']:.2f} NS {B['NS']:.2f} NSt {B['subsets']['NS_test']['value']} | "
             f"A ES {A['ES']:.0f} PS {A['PS']:.2f} NS {A['NS']:.2f} | {c['status']}")
    else:
        s = "no CFP"
    return (f"nll {n.get('before')}->{n.get('after_install')} zerr/req {z.get('z_err_after_install')}/{z.get('delta_norm')} "
            f"| {s} | str {r.get('test_target_success')}/{r.get('test_control_kept')}")


agg = {}
for p in sorted(glob.glob(f"{new}/sessions/*/result.json")):
    sid = p.split("/")[2]
    r, c = load(new, sid)
    arm = r["arm"]
    method = arm.split("_")[0]
    osid = sid.replace(f"{method}_mo_{tag}d__", f"{method}_{oldtag}d__").replace(f"{method}_mo_{tag}_ref", f"{method}_{oldtag}_ref")
    ro, co = load(old, osid)
    pair = sid.split("__")[1] + ":" + sid.split("__")[2][3:] + ":" + sid.split("__")[3][1:]
    print(f"{method:9} {pair:24} NEW {fmt(r, c)}")
    print(f"{'':9} {'':24} OLD {fmt(ro, co)}")
    for tagx, cc in (("new", c), ("old", co)):
        if cc:
            a = agg.setdefault((method, tagx), {"ES": [], "PS": [], "NS": [], "ESA": [], "PSA": []})
            a["ES"].append(cc["summary"]["B"]["ES"]); a["PS"].append(cc["summary"]["B"]["PS"])
            a["NS"].append(cc["summary"]["B"]["NS"]); a["ESA"].append(cc["summary"]["A"]["ES"])
            a["PSA"].append(cc["summary"]["A"]["PS"])
for k, a in sorted(agg.items()):
    print(k, {m: round(sum(v) / len(v), 3) for m, v in a.items() if v}, "n", len(a["ES"]))
try:
    s = json.load(open(f"1.1_CFP_{new}/cf_prob_summary.json"))
    print("CFP summary status", s["status_counts"], "warnings", s["warnings"], "mem", s["max_memory_allocated_gib"])
except FileNotFoundError:
    print("no CFP summary yet")
