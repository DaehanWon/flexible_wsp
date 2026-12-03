import json, sys, copy
S = sys.argv[1]; V = sys.argv[2]
rows = [json.loads(l) for l in open(S + "/rows_1510.jsonl")]
def find(fam, arm, lr=None):
    return [r for r in rows if r["family"] == fam and r["arm"] == arm and (lr is None or r["lr"] == lr)]
base_v9 = find("output_code_remapping", "v9_auto"); base_l = find("output_code_remapping", "lora_ours_ref", "0.0002")
print("ocr v9", [(r["ep"], r["seed"], r["test"]) for r in base_v9], "lora2e-4", [(r["ep"], r["seed"], r["test"]) for r in base_l])
def mk(arm, ep, seed, test, gk=32, lr=None, status="ok", run="T", failure=None):
    return {"run": run, "sid": "x", "hw": "cs103", "family": "output_code_remapping", "split": "test", "ep": ep, "seed": seed, "arm": arm, "lr": lr,
            "second_try": False, "n_edits": 1, "status": status, "failure": failure, "test": test, "kept": gk / 32, "gen_n": 32, "gen_base": 32, "gen_kept": gk, "cost": {}}
extra = []
for ep, sd in ((15, 100), (12, 101)):
    extra += [mk("steer_edit_ref", ep, sd, 0.3, run="1.1_RS_steer_ocr"), mk("steer_diffmean_ref", ep, sd, 0.85, gk=30, run="1.1_RS_steer_ocr"),
              mk("lora_ours_ref", ep, sd, 0.9, lr="0.001", run="1.1_MRS_lora1e3_ocr")]
def dump(name, rs):
    with open(V + "/" + name, "w") as f:
        for r in rs: f.write(json.dumps(r) + "\n")
dump("t1_one_complete.jsonl", rows + extra)
# t2: one steering session is a method failure
e2 = copy.deepcopy(extra); e2[1].update(status="failed", test=None, failure="method: no direction")
dump("t2_failed.jsonl", rows + e2)
# t3: OOM failure first, then a successful rerun with a later run name (same key)
e3 = copy.deepcopy(extra); oom = copy.deepcopy(e3[1]); oom.update(status="failed", test=None, failure="CUDA out of memory", run="1.1_RS_steer_ocr")
ok = copy.deepcopy(e3[1]); ok["run"] = "1.1_RS_steer_ocr_r2"
e3[1] = oom; e3.append(ok)
dump("t3_oom_then_rerun.jsonl", rows + e3)
# t4: 1e-3 learning rate spelled as in the sid if the launcher wrote 1e-3
e4 = copy.deepcopy(extra)
for r in e4:
    if r["lr"] == "0.001": r["lr"] = "1e-3"
dump("t4_lr_1e-3.jsonl", rows + e4)
# t5: OOM only (no rerun yet)
e5 = copy.deepcopy(extra); e5[1].update(status="failed", test=None, failure="CUDA out of memory")
dump("t5_oom_only.jsonl", rows + e5)
