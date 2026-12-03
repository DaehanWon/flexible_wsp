import json
import sys

d = json.load(open(sys.argv[1]))
for r in d["rows"]:
    print("==", r["pair"], r["subject"], r["target_true"], "->", r["target_new"], "fit", r["fit_steps"], r["fit_last"],
          "| nll AE", (r.get("request_nll_alphaedit") or {}).get("after_install"),
          "MEMIT", (r.get("request_nll_memit") or {}).get("after_install"))
    print("   write@mean AE", r.get("write_mean_key_alphaedit"), "MEMIT", r.get("write_mean_key_memit"))
    for it in r["items"]:
        if "skipped" in it:
            print("  ", it["kind"][:5], "skipped", repr(it["prompt"][-50:]))
            continue
        print("  ", it["kind"][:5], repr(it["prompt"][-48:]), "orig", it["orig"], "values", it["values"],
              "inst AE", it.get("install_alphaedit"), "MEMIT", it.get("install_memit"),
              "| write AE", it.get("write_alphaedit"), "MEMIT", it.get("write_memit"))
