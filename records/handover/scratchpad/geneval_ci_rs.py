# General ability of single fact edits: the verdict as re-registered 12-03 12:37 before the main run
# (records/results/...사전_계획.md, "일반 능력 평가: 독립 검증 조건부 통과 → ... 본 실행 전 재등록"):
#   per method, session bootstrap 95% interval (two-sided, 2.5/97.5 percentiles, seed 20261205, 10k):
#   "keeps general ability" if MMLU lower bound >= -1.0 point AND perplexity upper bound <= +2%.
#   Case-paired comparisons (same case: 4-12 layers - AlphaEdit, 4-12 layers - 34 layers) computed separately.
# Run on cs103: cd /data/daehan/Flexible_WSP/1.0/runs && python3 - < geneval_ci.py   (reads JSON only)
import json, glob, random, collections
rows = []
for f in sorted(glob.glob("1.1_GENEVAL_rs*/sessions/*/general_eval.json")):
    run = f.split("/")[0]
    if "smoke" in run: continue
    d = json.load(open(f))
    if d.get("status") != "ok":
        print("not ok:", f, d.get("status")); continue
    lay = (d.get("edit_info") or {}).get("layers")
    nl = len(lay) if isinstance(lay, list) else None
    dv = d.get("diff_vs_base") or {}
    rows.append({"run": run, "arm": d.get("arm"), "nl": nl, "case": d.get("case"), "src": d.get("run_id"),
                 "mmlu": dv.get("mmlu_points"), "ppl": dv.get("ppl_pct")})
def label(r):
    a = r["arm"] or "?"
    if a == "v9nL412_auto": return "ours 4-12 layers (v9nL412_auto)"
    if a == "v9n_auto": return "ours 34 layers (v9n_auto)"
    return a
groups = collections.defaultdict(list)
for r in rows: groups[label(r)].append(r)
def boot(xs, seed=20261205, B=10000):
    rng = random.Random(seed); bs = []
    for _ in range(B):
        s = [rng.choice(xs) for _ in xs]; bs.append(sum(s) / len(s))
    bs.sort(); return bs[int(0.025 * B)], bs[int(0.975 * B) - 1]
print("method | n | MMLU mean [95% CI] | ppl %% mean [95% CI] | verdict (MMLU LB >= -1.0 and ppl UB <= +2%)")
for g, rs in sorted(groups.items()):
    m = [r["mmlu"] for r in rs if r["mmlu"] is not None]; p = [r["ppl"] for r in rs if r["ppl"] is not None]
    if not m or not p: continue
    ml, mh = boot(m); pl, ph = boot(p)
    ok = ml >= -1.0 and ph <= 2.0
    print("%s | %d | %+.2f [%+.2f, %+.2f] | %+.2f [%+.2f, %+.2f] | %s" % (g, len(rs), sum(m) / len(m), ml, mh, sum(p) / len(p), pl, ph, "keeps" if ok else "NOT shown"))
print("runs per method:", {g: sorted({r['src'] for r in rs}) for g, rs in groups.items()})
# case-paired comparisons
bycase = collections.defaultdict(dict)
for g, rs in groups.items():
    for r in rs: bycase[g][r["case"]] = r
names = sorted(groups)
narrow = [g for g in names if g.startswith("ours 4-12 ")]
wide = [g for g in names if g.startswith("ours 34 ")]
others = [g for g in names if not g.startswith("ours")]
for a in narrow:
    for b in wide + others:
        cs = sorted(set(bycase[a]) & set(bycase[b]))
        if len(cs) < 3: continue
        dm = [bycase[a][c]["mmlu"] - bycase[b][c]["mmlu"] for c in cs]; dp = [bycase[a][c]["ppl"] - bycase[b][c]["ppl"] for c in cs]
        print("paired %s - %s: n %d | MMLU diff %+.2f [%+.2f, %+.2f] | ppl diff %+.2f%% [%+.2f, %+.2f]" % (a, b, len(cs), sum(dm) / len(dm), *boot(dm), sum(dp) / len(dp), *boot(dp)))
