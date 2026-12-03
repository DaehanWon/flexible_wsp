import sys, json, glob, re, collections, os
sys.path.insert(0, "1.0/tools")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
try:
    import wsp_core as C
    fam, scoring, extra = C.iwibench()
    names = [n for n in dir(fam) if not n.startswith("_")]
    print("families module attrs:", names[:60])
    for cand in ("FAMILIES", "FAMILY_NAMES", "REGISTRY", "families", "ALL_FAMILIES", "SPECS"):
        if hasattr(fam, cand):
            v = getattr(fam, cand)
            try: print(cand, "->", list(v)[:80] if not callable(v) else "callable")
            except Exception as e: print(cand, "err", e)
except Exception as e:
    print("import failed:", repr(e)[:300])
# what the task layer exposes
try:
    import tasks as T
    for cand in ("FAMILIES", "IWI_FAMILIES", "SOURCES", "list_families", "families"):
        if hasattr(T, cand):
            v = getattr(T, cand); print("tasks." + cand, "->", (list(v)[:80] if not callable(v) else "callable"))
except Exception as e:
    print("tasks import failed:", repr(e)[:300])
# sessions so far, by family and arm (ids: <stage>__<family>__tes<ep>__s<seed>__<arm>)
cnt = collections.defaultdict(lambda: collections.defaultdict(set))
for p in glob.glob("1.0/runs/1.1_*/sessions/*"):
    m = re.match(r"\w+?__([a-z_0-9A-Z]+?)__(tes|dev|sel)(\d+)__s(\d+)__(\w+)$", os.path.basename(p))
    if not m: continue
    f = m.group(1)
    if f.startswith("counterfact"): f = "counterfact_*"
    cnt[f][m.group(5)].add((m.group(2), int(m.group(3))))
for f in sorted(cnt):
    print("==", f)
    for arm in sorted(cnt[f], key=lambda a: -len(cnt[f][a]))[:14]:
        eps = sorted(cnt[f][arm]); print(f"   {arm}: {len(eps)} episodes", [f"{s}{e}" for s, e in eps][:14])
