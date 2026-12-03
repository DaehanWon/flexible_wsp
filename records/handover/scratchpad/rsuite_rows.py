# Prints one JSON line per session of the behaviour range suite (runs 1.1_RS_*, 1.1_MRS_*, 1.1_RS2_*), on whichever
# server it is run (cwd = 1.0/runs or 1.0/runs/mlml). Read-only. Used by rsuite_verdict.py.
# 15:1x fix (30-min check 15:00): smoke/trial runs are skipped (1.1_RS2_smoke reused a wave-2 episode key); each row
# carries the hardware ("mlml" for 1.1_MRS_*, else "cs103") and, for a failed session, its failure text.
import json, glob, os, re
for f in sorted(glob.glob("1.1_RS_*/sessions/*/result.json") + glob.glob("1.1_MRS_*/sessions/*/result.json") + glob.glob("1.1_RS2_*/sessions/*/result.json")):
    sid = f.split("/")[-2]; run = f.split("/")[0]
    if re.search(r"(smoke|trial)", run, re.I): continue
    m = re.match(r"\w+?__([A-Za-z_0-9]+?)__(tes|dev)(\d+)__s(\d+)__(.+)$", sid)
    if not m: continue
    try: d = json.load(open(f))
    except Exception as e:
        print(json.dumps({"run": run, "sid": sid, "error": "unreadable"})); continue
    arm = d.get("arm") or m.group(5).split("__")[0]
    lr = None
    mm = re.search(r"__lr([0-9.e-]+)$", sid)
    if mm: lr = mm.group(1)
    td = d.get("test_detail") or {}
    g = ((td.get("by_group") or {}).get("general_controls") or {})
    nb = ((td.get("by_group") or {}).get("nearby_controls") or {})
    c = d.get("cost") or {}
    err = None
    if d.get("status") not in (None, "ok"):
        err = " | ".join(str(d.get(k))[:200] for k in ("error", "failure", "failure_reason", "exception", "reason", "note") if d.get(k)) or "(no failure text in result.json)"
    row = {"run": run, "sid": sid, "hw": ("mlml" if run.startswith("1.1_MRS_") else "cs103"), "family": m.group(1), "split": ("test" if m.group(2) == "tes" else "development"), "ep": int(m.group(3)), "seed": int(m.group(4)), "arm": arm, "lr": lr, "second_try": len(d.get("edits") or []) > 1, "n_edits": len(d.get("edits") or []),
           "status": d.get("status"), "failure": err, "test": d.get("test_reward"), "target": d.get("test_target_success"),
           "target_base": td.get("target_success_base"), "target_n": td.get("target_count"),
           "kept": d.get("test_control_kept"), "gen_n": g.get("count"), "gen_base": g.get("base_successes"), "gen_kept": g.get("retained"),
           "nb_n": nb.get("count"), "nb_base": nb.get("base_successes"), "nb_kept": nb.get("retained"),
           "no_headroom": td.get("no_headroom"), "kl": d.get("control_next_token_kl"),
           "cost": {k: v for k, v in c.items() if isinstance(v, (int, float, str)) or v is None},
           "edits": [{k: e.get(k) for k in ("form", "kind", "layers", "trained_values", "rank") if k in e} for e in (d.get("edits") or [])][:2]}
    print(json.dumps(row, ensure_ascii=False))
