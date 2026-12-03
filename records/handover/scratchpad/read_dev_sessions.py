"""Prints the design-time (dev) check sessions of the given runs under 1.0/runs_hosts and 1.0/runs (Mac, records only).
  python3 read_dev_sessions.py <repo> <run id> [<run id> ...]"""
import glob
import json
import os
import sys

repo = sys.argv[1]
for run in sys.argv[2:]:
    ps = sorted(glob.glob(f"{repo}/1.0/runs_hosts/{run}/sessions/*/result.json") + glob.glob(f"{repo}/1.0/runs/{run}/sessions/*/result.json"))
    if not ps:
        print(f"[{run}] no session yet")
    for p in ps:
        r = json.load(open(p))
        d = r.get("detail") or {}
        t = d.get("teacher_v9") or {}
        bg = (r.get("test_detail") or {}).get("by_group") or {}
        cost = (r.get("cost") or {}).get("gpu_hours_target")
        print("==", run, os.path.basename(os.path.dirname(p)), "| test", None if r.get("test_reward") is None else round(r["test_reward"], 3),
              "dev", None if r.get("dev_reward_final") is None else round(r["dev_reward_final"], 3), "| gpu_h", cost, "| status", r.get("status"), (r.get("error") or "")[:200])
        print("   test by group (ok, n, base ok, kept)", {k: (v.get("successes"), v.get("count"), v.get("base_successes"), v.get("retained")) for k, v in bg.items() if v.get("count")})
        if t:
            cfg = {k: v for k, v in (t.get("teacher_cfg") or {}).items() if k != "rule"}
            print("   teacher:", t.get("chosen"), "| joined-instruction", t.get("after"), "| cfg", cfg, "| nearby", t.get("nearby_teacher_pass"))
            m = t.get("modes") or {}
            for k in ("gate", "after_same_items", "gated", "rewrite"):
                if k in m:
                    print("     ", k, json.dumps(m[k], ensure_ascii=False)[:300])
        forms = {k: v for k, v in (d.get("same_subject_forms") or {}).items() if k != "head"}
        print("   questions: form-bound kept", d.get("n_contrast_kept_form"), "/", d.get("n_after_prefilter"), "| same-subject kept", (d.get("same_subject") or {}).get("contrast_kept"),
              "| other forms (M)", forms or None, "| prefix", (d.get("prefix_variants") or {}).get("added"), "| examples", len(d.get("examples") or []), "| controls", len(d.get("controls") or []))
        print("   subject", (d.get("subject_filter") or {}).get("subject"), "| control_share (L)", d.get("control_share"), "| d'", bool(d.get("nearby_rule")),
              "| edit chosen", d.get("chosen"), "| pool_skipped", d.get("pool_skipped"), "| write errors", d.get("write_errors") or None)
        for e in ((d.get("same_subject_forms") or {}).get("head") or [])[:5]:
            print("   M-ex:", e["q"][:110], "| plain:", e["plain"][:45].replace("\n", " "), "| teacher:", e["with_rule"][:70].replace("\n", " "))
        for e in (d.get("contrast_examples") or [])[:3]:
            print("   ex:", e["q"][:100], "| plain:", e["plain"][:45].replace("\n", " "), "| teacher:", e["with_rule"][:70].replace("\n", " "))
        outs = r.get("test_target_outputs") or []
        for o in outs[:2] + [o for o in outs[2:] if not o.get("success")][:2]:
            print("   T:", o.get("question", "")[:100].replace("\n", " "), "| OUT:", str(o.get("output"))[:130].replace("\n", " "), "| ok", o.get("success"))
        seen = r.get("dev_rewards_seen") or []
        print("   dev by strength:", [(x["edit_id"], x["k"], round(x["dev_reward"], 2)) for x in seen])
