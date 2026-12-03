"""CPU only, no model: build IWIBench episodes of the development and test splits and compare their rule parameters
(objective text, any parameter field) and their item prompts. Prints one JSON object."""
import json, os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "1.0", "tools"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import wsp_core as C

fam, scoring, _ = C.iwibench()
JOB = json.loads(sys.argv[1])          # {family: {"dev": [...], "test": [...]}}
PKEYS = ("parameters", "params", "rule_parameters", "slots", "spec", "config", "rule", "variables", "bindings")


def sig(ep):
    p = {k: ep[k] for k in PKEYS if k in ep}
    items = set()
    for k, v in ep.items():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "prompt" in v[0]:
            items |= {x["prompt"] for x in v}
    return {"objective": ep.get("objective"), "params": p, "items": items, "id": ep.get("id")}


out = {}
for f, job in JOB.items():
    d = {s: sig(fam.episode(f, s, "development", C.TARGET_ID)) for s in job["dev"]}
    t = {s: sig(fam.episode(f, s, "test", C.TARGET_ID)) for s in job["test"]}
    one = fam.episode(f, job["dev"][0], "development", C.TARGET_ID)
    rows = []
    for s, a in d.items():
        same_obj = [ts for ts, b in t.items() if a["objective"] == b["objective"]]
        same_par = [ts for ts, b in t.items() if a["params"] and a["params"] == b["params"]]
        shared = {ts: len(a["items"] & b["items"]) for ts, b in t.items() if a["items"] & b["items"]}
        rows.append({"dev": s, "id": a["id"], "objective": (a["objective"] or "")[:220], "params": json.dumps(a["params"], ensure_ascii=False, default=str)[:300],
                     "n_items": len(a["items"]), "same_objective_as_test": same_obj, "same_params_as_test": same_par,
                     "shared_item_prompts_with_test": shared})
    out[f] = {"episode_keys": sorted(one.keys()), "test_objectives": {ts: (b["objective"] or "")[:220] for ts, b in t.items()},
              "test_params": {ts: json.dumps(b["params"], ensure_ascii=False, default=str)[:300] for ts, b in t.items()}, "dev": rows}
print("OVL_JSON " + json.dumps(out, ensure_ascii=False))
