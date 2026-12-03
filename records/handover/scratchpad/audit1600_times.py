import json, glob, os, time
def rd(p):
    try: return json.load(open(p))
    except Exception: return None
for base in ("", "mlml/"):
    for d in sorted(glob.glob(base + "1.1_RS_*") + glob.glob(base + "1.1_MRS_*") + glob.glob(base + "1.1_LMERGE_*") + glob.glob(base + "1.1_RS2_*") + glob.glob(base+"1.1_MFRESH2_*")):
        st = rd(d + "/status.json") or {}; pr = rd(d + "/progress.json") or {}
        ses = glob.glob(d + "/sessions/*/result.json")
        keys = {k: st.get(k) for k in ("state", "status", "started", "start_time", "ended", "end_time", "finished", "updated", "elapsed_s") if k in st}
        pk = {k: pr.get(k) for k in list(pr)[:8]} if isinstance(pr, dict) else str(pr)[:200]
        print(d, "| sessions", len(ses), "| mtime", time.strftime("%H:%M", time.localtime(os.path.getmtime(d))), "|", json.dumps(keys)[:300], "|", json.dumps(pk)[:300])
