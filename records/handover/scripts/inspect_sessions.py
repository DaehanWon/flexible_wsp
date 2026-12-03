import glob, json, os
import numpy as np

rows = []
for rp in sorted(glob.glob("1.0/runs/*/sessions/*v9_auto/result.json")):
    run = rp.split("/")[2]
    if run.startswith("1.1_V9E"):
        continue
    r = json.load(open(rp))
    d = r.get("dev_detail_final") or {}
    man = json.load(open(f"1.0/runs/{run}/manifest.json"))
    ed = r.get("edits") or []
    rows.append({"run": run, "sid": rp.split("/")[4], "commit": (man.get("git_commit") or "")[:7], "status": r.get("status"),
                 "task": r.get("task"), "source": r.get("task_source"), "ep": r.get("episode"), "seed": r.get("seed"),
                 "episode_id": r.get("episode_id"), "dev": r.get("dev_reward_final"), "dev_ts": d.get("target_success"),
                 "dev_ck": d.get("control_kept"), "test": r.get("test_reward"), "n_edits": len(ed),
                 "k": [e.get("strength_k") for e in ed], "chosen": (r.get("detail") or {}).get("chosen"),
                 "by_group": {g: v for g, v in (d.get("by_group") or {}).items()},
                 "n_dev_seen": len(r.get("dev_rewards_seen") or []), "wall": (r.get("cost") or {}).get("wall_clock_s"),
                 "finished": r.get("finished_at")})
for x in rows:
    print(json.dumps(x, ensure_ascii=False))

print("=== npz equality for pairs present in two runs")
by = {}
for x in rows:
    by.setdefault(x["sid"], []).append(x["run"])
for sid, runs in sorted(by.items()):
    if len(runs) < 2:
        continue
    zs = [np.load(f"1.0/runs/{r}/sessions/{sid}/edits.npz") for r in runs]
    keys = [sorted(z.files) for z in zs]
    same_keys = keys[0] == keys[1]
    maxdiff = None
    if same_keys:
        maxdiff = max(float(np.abs(zs[0][k].astype(np.float64) - zs[1][k].astype(np.float64)).max()) for k in keys[0])
    print(sid, runs, "same_keys", same_keys, "n_keys", len(keys[0]), "max_abs_diff", maxdiff)
z = np.load(f"1.0/runs/{rows[0]['run']}/sessions/{rows[0]['sid']}/edits.npz")
print("example keys", sorted(z.files)[:4], len(z.files), {k: (z[k].shape, str(z[k].dtype)) for k in sorted(z.files)[:3]})
print("scale", float(z["s0_scale"]))
