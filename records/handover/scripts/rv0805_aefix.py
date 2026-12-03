import json, glob, os
for run in ("1.1_AEFIX_smoke_cf", "1.1_AEFIX_smoke_plain", "1.1_AEFIX_smoke_ref", "1.1_AEFIX_smoke_p"):
    st = {}
    if os.path.exists(run + "/status.json"):
        st = json.load(open(run + "/status.json"))
    print("==", run, st.get("state"), st.get("updated_at"), st.get("stage"))
    for p in sorted(glob.glob(run + "/sessions/*/result.json")):
        sid = p.split("/")[2]
        r = json.load(open(p))
        b = (r.get("detail") or {}).get("baseline") or {}
        n = b.get("request_prompt_target_nll") or {}
        c = None
        cp = f"1.1_CFP_{run}/sessions/{sid}/cf_prob.json"
        if os.path.exists(cp):
            c = json.load(open(cp))
        s = "no CFP"
        if c and c.get("summary"):
            B, A = c["summary"].get("B") or {}, c["summary"].get("A") or {}
            s = f"B ES {B.get('ES')} PS {B.get('PS')} NSt {((B.get('subsets') or {}).get('NS_test') or {}).get('value')} | A ES {A.get('ES')} PS {A.get('PS')}"
        outs = r.get("test_target_outputs") or []
        o = outs[0] if outs else {}
        print("  ", sid[-60:], "| tgt", r.get("test_target_success"), "ctl", r.get("test_control_kept"), "| nll", n.get("before"), "->", n.get("after_install"), "|", s)
        if o:
            print("      out:", repr((o.get("output") or "")[:100]), "| orig:", repr((o.get("original_output") or "")[:60]))
