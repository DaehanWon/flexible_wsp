import json, glob, os
for sd in sorted(glob.glob("1.1_FRESH2_v9vf2_c/sessions/*")) + sorted(glob.glob("1.1_FRESH2_v9_c/sessions/*tes6*")):
    print("==", os.path.basename(sd), sorted(os.listdir(sd))[:12])
    for fn in ("result.json",):
        p = os.path.join(sd, fn)
        if not os.path.exists(p): continue
        d = json.load(open(p))
        print("  keys:", list(d.keys())[:25])
        # find per-item test rows
        def walk(o, path="", depth=0):
            if depth > 4: return
            if isinstance(o, dict):
                for k, v in o.items():
                    if isinstance(v, list) and v and isinstance(v[0], dict) and any(x in v[0] for x in ("group", "kind", "prompt", "question")):
                        print("   list at", path + "/" + k, len(v), list(v[0].keys())[:14])
                    walk(v, path + "/" + k, depth + 1)
        walk(d)
    for fn in sorted(os.listdir(sd)):
        if fn.endswith(".jsonl"):
            rows = [json.loads(l) for l in open(os.path.join(sd, fn)) if l.strip()]
            if not rows: continue
            print("  ", fn, len(rows), list(rows[0].keys())[:14])
            gen = [r for r in rows if str(r.get("group", r.get("kind", ""))).startswith("general") or "general" in str(r.get("group", ""))]
            bad = [r for r in gen if not r.get("ok", r.get("correct", r.get("pass", True)))]
            print("     general rows", len(gen), "wrong", len(bad))
            for r in bad[:6]:
                q = str(r.get("prompt", r.get("question", "")))[:110].replace("\n", " ")
                a = str(r.get("output", r.get("answer", r.get("text", ""))))[:160].replace("\n", " ")
                e = str(r.get("expected", r.get("target", r.get("gold", ""))))[:60]
                print("     Q:", q, "| A:", a, "| want:", e)
    break
