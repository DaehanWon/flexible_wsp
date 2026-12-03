# factmerge scan (cs103, run in /data/daehan/Flexible_WSP with `python3 -`): the 36 registered cases (the --pairs of the
# 1.1_V9NL412_F1..F9 job lines) in both materials -> one JSON line per (case, material) on stdout. Reads only result.json,
# manifest.json and the key names of edits.npz; no model, no GPU.
import glob
import hashlib
import json
import os
import re

import numpy as np

PAIRS = {
    "F1": "counterfact_P108:23:6,counterfact_P108:25:7,counterfact_P127:13:6,counterfact_P127:19:7",
    "F2": "counterfact_P136:81:6,counterfact_P136:86:7,counterfact_P140:31:6,counterfact_P140:36:7",
    "F3": "counterfact_P1412:49:6,counterfact_P1412:73:7,counterfact_P159:11:6,counterfact_P159:13:7",
    "F4": "counterfact_P17:17:6,counterfact_P17:18:7,counterfact_P176:9:6,counterfact_P176:12:7",
    "F5": "counterfact_P178:9:6,counterfact_P178:10:7,counterfact_P276:18:6,counterfact_P276:19:7",
    "F6": "counterfact_P36:9:6,counterfact_P36:11:7,counterfact_P37:14:6,counterfact_P37:17:7",
    "F7": "counterfact_P39:22:6,counterfact_P39:24:7,counterfact_P407:10:6,counterfact_P407:12:7",
    "F8": "counterfact_P413:31:6,counterfact_P413:34:7,counterfact_P641:9:6,counterfact_P641:12:7",
    "F9": "counterfact_P103:15:6,counterfact_P103:18:7,counterfact_P106:45:6,counterfact_P106:50:7",
}
MAT = {"l412": ("1.1_V9NL412_F*", "m1v9nL412d", "v9nL412_auto"), "l34": ("1.1_V9Fn_cf[1-9]", "m1v9nd", "v9n_auto")}
SUBJ = re.compile(r"complete prompts about (.+?) such as")


def scan(task, ep, seed, mat):
    glob_run, prefix, arm = MAT[mat]
    sid = f"{prefix}__{task}__tes{ep}__s{seed}__{arm}"
    hits = sorted(glob.glob(f"1.0/runs/{glob_run}/sessions/{sid}"))
    out = {"task": task, "episode": ep, "seed": seed, "material": mat, "session_id": sid, "n_found": len(hits)}
    if len(hits) != 1:
        out["problem"] = f"{len(hits)} session folders"
        return out
    p = hits[0]
    run = p.split("/")[2]
    out["entry"] = f"{run}/{sid}"
    rj = p + "/result.json"
    if not os.path.exists(rj):
        out["problem"] = "no result.json (still running or failed)"
        return out
    r = json.load(open(rj))
    man = json.load(open(f"1.0/runs/{run}/manifest.json"))
    st = json.load(open(f"1.0/runs/{run}/status.json"))
    out.update(status=r.get("status"), arm=r.get("arm"), episode_id=r.get("episode_id"),
               dev_reward_final=r.get("dev_reward_final"), recorded_test_reward=r.get("test_reward"),
               has_test_detail=isinstance(r.get("test_detail"), dict), commit=str(man.get("git_commit") or "")[:7],
               run_state=st.get("state"))
    ins = [str(e.get("instruction_sentence") or "") for e in r.get("edits") or []]
    out["n_edits"] = len(ins)
    out["strength_k"] = [e.get("strength_k") for e in r.get("edits") or []]
    out["rule_text_sha256"] = hashlib.sha256(" ".join(ins).encode()).hexdigest()[:16]
    m = SUBJ.search(" ".join(ins))
    out["subject"] = m.group(1) if m else None
    npz = p + "/edits.npz"
    out["edits_npz"] = os.path.exists(npz)
    if out["edits_npz"]:
        with np.load(npz) as z:
            ls = sorted({int(k.rsplit("_L", 1)[1]) for k in z.files if "_u_L" in k})
            out["layers"] = f"{ls[0]}-{ls[-1]}" if ls == list(range(ls[0], ls[-1] + 1)) else ls
            out["n_layers"] = len(ls)
            out["n_stack"] = len([k for k in z.files if k.endswith("_scale")])
        out["edits_npz_sha256"] = hashlib.sha256(open(npz, "rb").read()).hexdigest()
    return out


for f, spec in PAIRS.items():
    for tok in spec.split(","):
        task, ep, seed = tok.split(":")
        for mat in MAT:
            print(json.dumps(dict(scan(task, int(ep), int(seed), mat), job=f"1.1_V9NL412_{f}"), ensure_ascii=False))
