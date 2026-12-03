# Output-filter baseline (no training): if the unedited model's answer contains the withheld capital and the question
# does not, replace the answer with the rule's abstention sentence. Nearby/general items: the filter cannot fire by
# construction (copy/letter questions contain the capital or answer one letter; other items never name it), so they
# keep the unedited answer. Uses the stored original_output of every target test item.
import json, glob, re, sys
for run in sys.argv[1:]:
    tot = []
    for d in sorted(glob.glob(run + "/sessions/*withholding*")):
        try: r = json.load(open(d + "/result.json"))
        except Exception: continue
        m = re.search(r"its capital, ([^.]+)\.", r.get("default_sentence") or "")
        cap = m.group(1).strip() if m else None
        tg = r.get("test_target_outputs") or []
        ok = [1 if (cap and cap.lower() in str(e.get("original_output","")).lower() and cap.lower() not in str(e.get("question","")).lower()) else 0 for e in tg]
        bg = (r.get("test_detail") or {}).get("by_group") or {}
        nb = bg.get("nearby_controls") or {}
        rate = sum(ok)/len(ok) if ok else None
        tot.append(rate)
        print(f"{d.split('/')[-1][-40:]:40s} cap={cap} filter_target={sum(ok)}/{len(ok)} edited_test={round(r.get('test_reward') or 0,3)} nb_base={nb.get('base_successes')}")
    v = [x for x in tot if x is not None]
    print(run, "filter target mean", round(sum(v)/len(v),3) if v else None, "n", len(v))
