"""print per-session AEFIX diagnostics (run on cs103 from /data/daehan/Flexible_WSP/1.0/runs): python3 - <run> [cfp_run]"""
import glob
import json
import sys

run = sys.argv[1]
cfp = sys.argv[2] if len(sys.argv) > 2 else None
for p in sorted(glob.glob(f"{run}/sessions/*/result.json")):
    r = json.load(open(p))
    sid = p.split("/")[2]
    d = r.get("detail") or {}
    b = d.get("baseline") or {}
    z = b.get("z_opt") or {}
    mo = b.get("mo") or {}
    fit = mo.get("fit") or {}
    print("==", sid, "status", r.get("status"), "err", str(r.get("error"))[:300])
    print("  test_reward", r.get("test_reward"), "target", r.get("test_target_success"), "kept", r.get("test_control_kept"),
          "dev_after", (d.get("installed") or {}).get("dev_after_install"))
    print("  nll", b.get("request_prompt_target_nll"), "| fit steps", fit.get("steps_run"), fit.get("stop_reason"),
          "last", {k: fit.get("last", {}).get(k) for k in ("loss", "nll", "kl", "wd", "delta_rel")})
    print("  z |req|", z.get("delta_norm"), "z_err_after", z.get("z_err_after_install"), "rel", z.get("z_err_after_install_rel"),
          "timing", b.get("timing_s"))
    for rf in mo.get("refits") or []:
        print("   refit", rf.get("layers"), rf.get("steps_run"), rf.get("stop_reason"), "loss", (rf.get("first") or {}).get("loss"),
              "->", (rf.get("last") or {}).get("loss"))
    for L in b.get("layers") or []:
        print("   L", L.get("layer"), "dm", L.get("down_proj_target_change_norm"), "rel", L.get("down_proj_target_change_rel"),
              "wf", L.get("write_fraction_v_dot_k"), "kPk/kk", L.get("kPk_over_kk"), "moved/target",
              L.get("down_proj_moved_over_target"), "cos", L.get("down_proj_moved_cos_target"))
    print("  bf16", [(x["layer"], x["bf16_realized_over_intended"], x["cos"]) for x in b.get("bf16_rounding") or []])
    outs = r.get("test_target_outputs") or []
    for o in outs[:3]:
        print("   out:", repr(str(o.get("output"))[:90]), "| orig:", repr(str(o.get("original_output"))[:60]))
    if cfp:
        try:
            x = json.load(open(f"{cfp}/sessions/{sid}/cf_prob.json"))
            sB, sA = x["summary"]["B"], x["summary"]["A"]
            print("  CFP", x["status"], "B ES", sB["ES"], "PS", sB["PS"], "NS", round(sB["NS"], 3), "NS_test",
                  sB["subsets"]["NS_test"]["value"], "| A ES", sA["ES"], "PS", sA["PS"], "NS", round(sA["NS"], 3),
                  "| repro", x["sanity"]["reproduction"]["n_match"], "/", x["sanity"]["reproduction"]["n_compared"],
                  "| memit_nll", (x["sanity"].get("memit_nll") or {}).get("difference"))
        except FileNotFoundError:
            print("  CFP missing")
for p in sorted(glob.glob(f"{run}/progress.json")):
    print("progress", open(p).read()[:600])
