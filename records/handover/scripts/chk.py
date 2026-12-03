import json, glob, os, math, hashlib
import numpy as np
for n in (1, 2, 3):
    src = f"1.0/runs/1.1_V9NDE_cf{n}"; out = f"1.0/runs/1.1_CFP_1.1_V9NDE_cf{n}"
    print("==", src, "real", os.path.realpath(src), "| out real", os.path.realpath(out))
    for rp in sorted(glob.glob(src + "/sessions/*/result.json")):
        sid = os.path.basename(os.path.dirname(rp)); r = json.load(open(rp)); d = r.get("detail") or {}
        v = d.get("v9n") or {}; inst = v.get("installed")
        npz = os.path.dirname(rp) + "/edits.npz"; sc = None; sha = None
        if os.path.exists(npz):
            z = np.load(npz); sc = {k: float(np.asarray(z[k]).reshape(())) for k in z.files if k.endswith("_scale")}
            sha = hashlib.sha256(open(npz, "rb").read()).hexdigest()
        cp = f"{out}/sessions/{sid}/cf_prob.json"; c = json.load(open(cp)) if os.path.exists(cp) else None
        ch = d.get("chosen")
        print(sid, "| arm", r.get("arm"), "| chosen", json.dumps(ch)[:160], "| installed", json.dumps(inst)[:200],
              "| final_edit", r.get("final_edit_id"), "| npz scales", sc, "log2", {k: round(math.log2(x), 3) for k, x in (sc or {}).items() if x > 0},
              "| CFP", None if c is None else (c["status"], c["edit_info"]["scales"], c["edit_info"]["n_stack"], c["edit_info"]["unused_keys"],
              "sha_same", c["edits_npz_sha256"] == sha, "repro", c["sanity"]["reproduction"]["n_match"], c["sanity"]["reproduction"]["n_compared"],
              "restore", c["sanity"]["restore"]["ok"], c["warnings"], "src", c["source_result"]))
    s = json.load(open(out + "/cf_prob_summary.json"))
    print("SUMMARY", s["status_counts"], s["excluded_mismatch"], s["errors_without_result"], s["warnings"], s["n_skipped"], s["source_run"], {a: (b["n_sessions"], b["B"]["ES"], b["B"]["PS"], b["B"]["NS"]) for a, b in s["by_arm"].items()})
    print(open(out + "/skipped.jsonl").read()[:500])
print("v9n keys sample:", json.dumps(v)[:1500])
