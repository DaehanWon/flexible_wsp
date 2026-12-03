# Verdict of the behaviour range suite, as registered 12-03 13:2x and amended 13:4x before any result
# (records/results/...사전_계획.md, "사전 등록 고침(결과 0개): 행동 범위 묶음").
# Input: JSON lines from rsuite_rows.py on stdin (all servers concatenated); argv[1:] = selection files
# (their picked episodes define what is expected; a method failure counts 0, a missing session is reported as missing).
# Unit = family (10). Family score = mean over its picked episodes.
# Primary 1 (range): families installed (test >= 0.8 and general kept >= 0.97) by ours (v9, suite seeds) versus by the
#   training-free edits (either steering arm); one-sided sign test on the discordant families.
# Primary 2 (size): non-inferiority to same-data LoRA (per family the better of lr 2e-4 and 1e-3): one-sided 95% lower
#   bound of the mean family difference (resampling families, seed 20261205, 10k) > -0.10.
# Holm over the two. Primary tests use only families where every needed session is present (INTERIM until all are).
# 15:1x fixes (30-min check 15:00, before any verdict; the registered rules above are unchanged):
#   duplicate session keys are reported (no silent overwrite); table means average only the sessions present (a family
#   with none shows "-"); no p values are printed for the size test while no family is complete; the context-distillation
#   LoRA, the size-matched LoRA (lora_r1down_ref) and the filtered-data LoRA (lora_vf2_ref) are split by learning rate;
#   failed sessions are listed with their failure text (registered: OOM / server failures are rerun, not scored);
#   cost lines name the hardware of each side (time is not comparable across cs103 and MLML; FLOPs are).
# 15:2x fixes after the independent check (Opus, 15:1x; conditional pass), before any steering result existed:
#   a successful rerun replaces a failed attempt with the same key; OOM / server failures are not scored (left missing and
#   listed for rerun, as registered 13:42); the training-free comparator is the higher-scoring steering arm per family
#   (registered 13:42; "either arm installs" is printed as a sensitivity line); only lr 2e-4 and 1e-3 enter "best of
#   same-data LoRA"; general kept = retained / base-correct (tasks.py retained counts base-correct items kept correct).
import sys, json, random, re
from math import comb
INFRA = re.compile(r"out ?of ?memory|OutOfMemoryError|CUDA error|NCCL|Killed|Timeout|ConnectionError|No space left|preempt", re.I)
INFRA_FAILED = []
def _ok(r): return r.get("status") in (None, "ok") and r.get("test") is not None
def _gk(r): return (r["gen_kept"] / r["gen_base"]) if r.get("gen_base") else float(r.get("kept") or 0.0)
rows = [json.loads(l) for l in sys.stdin if l.strip().startswith("{")]
EPS = {}
for path in sys.argv[1:]:
    sel = json.load(open(path)); dsplit = sel.get("split") or ("development" if "suite2" in path else "test")
    for fam, fv in sel["families"].items():
        for e in fv.get("picked") or []:
            EPS.setdefault(fam, []).append((e.get("split") or fv.get("split") or dsplit, int(e["episode"]), int(e["seed"])))
def episodes(fam): return EPS.get(fam, [])
FAMS = [f for f in EPS if EPS[f]]
by = {}; dups = []
for r in rows:
    if "arm" not in r: continue
    k = (r["family"], r.get("split", "test"), r["ep"], r["seed"], r["arm"], r.get("lr"))
    if k in by:
        if _ok(r) and not _ok(by[k]): dups.append((k, r.get("run"), by[k].get("run"))); by[k] = r   # a successful rerun replaces the failed attempt
        else: dups.append((k, by[k].get("run"), r.get("run")))
        continue
    by[k] = r
if dups:
    print("WARNING duplicate session keys (a successful session is kept over a failed one, else the first):", len(dups))
    for k, a, b in dups[:20]: print("   ", k, "kept", a, "dropped", b)
def get(fam, key, sd, arm, lr=None):
    sp, ep = key
    if lr is not None: return by.get((fam, sp, ep, sd, arm, lr))
    c = [v for k, v in by.items() if k[:5] == (fam, sp, ep, sd, arm)]
    return c[0] if c else None
FAILED = []
def cell(fam, arm, lr=None, seed_shift=0):
    """(mean test over sessions present or None, mean general kept share over sessions present or None, found, expected, failed)"""
    eps = episodes(fam); tot = 0.0; gk = []; found = 0; failed = 0
    for sp, ep, sd in eps:
        r = get(fam, (sp, ep), sd + seed_shift, arm, lr)
        if r is None: continue
        if not _ok(r) and INFRA.search(str(r.get("failure") or "")):
            INFRA_FAILED.append((fam, sp, ep, sd + seed_shift, arm, lr, r.get("run"), r.get("failure"))); continue   # rerun, not scored -> stays missing
        found += 1
        if not _ok(r):
            failed += 1; gk.append(0.0); FAILED.append((fam, sp, ep, sd + seed_shift, arm, lr, r.get("run"), r.get("status"), r.get("failure"))); continue
        tot += float(r["test"]); gk.append(_gk(r))
    return (tot / found if found else None), (sum(gk) / len(gk) if gk else None), found, len(eps), failed
def sign_p(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0
def boot(ds, thr):
    rng = random.Random(20261205); bs = []
    for _ in range(10000):
        s = [rng.choice(ds) for _ in ds]; bs.append(sum(s) / len(s))
    bs.sort(); return bs[500], (sum(1 for b in bs if b <= thr) + 1) / (len(bs) + 1)
def lrs_of(arm): return sorted({r.get("lr") for r in rows if r.get("arm") == arm and r.get("lr")})
LRS = lrs_of("lora_ours_ref")
M = {"ours v9": ("v9_auto", None, 0), "ours v9 seed 2": ("v9_auto", None, 100), "ours+filter v9vf2": ("v9vf2_auto", None, 0),
     "steer edit": ("steer_edit_ref", None, 0), "steer diffmean": ("steer_diffmean_ref", None, 0),
     "teacher": ("teacher9_ref", None, 0), "teacher evalcap": ("teacher9_evalcap_ref", None, 0)}
for lr in LRS: M["LoRA same data lr " + lr] = ("lora_ours_ref", lr, 0)
for lr in lrs_of("lora_cd_ref"): M["LoRA ctx-distill lr " + lr] = ("lora_cd_ref", lr, 0)
for lr in lrs_of("lora_r1down_ref"): M["LoRA size-matched r1 down lr " + lr] = ("lora_r1down_ref", lr, 0)
for lr in lrs_of("lora_vf2_ref"): M["LoRA filtered data lr " + lr] = ("lora_vf2_ref", lr, 0)
S = {n: {f: cell(f, a, lr, sh) for f in FAMS} for n, (a, lr, sh) in M.items()}
def complete(n, f): return S[n][f][2] == S[n][f][3]
def sc(n, f): return S[n][f][0] if S[n][f][0] is not None else 0.0     # only used on complete cells
def gk(n, f): return S[n][f][1] if S[n][f][1] is not None else 0.0
PRIMARY_NEEDED = ["ours v9", "steer edit", "steer diffmean"] + ["LoRA same data lr " + lr for lr in ("0.0002", "0.001")]
def fam_complete(f): return all(n in S and complete(n, f) for n in PRIMARY_NEEDED)
FC = [f for f in FAMS if fam_complete(f)]
FINAL = len(FC) == len(FAMS)
print("=" * 70)
print("STATUS:", "FINAL (every family has every session of ours, both steering arms and same-data LoRA at both learning rates)" if FINAL else
      "INTERIM — primary tests below use only the %d of %d families where all needed sessions are present; missing sessions are NOT counted as 0" % (len(FC), len(FAMS)))
print("complete families:", FC)
print("=" * 70)
names = [n for n in M if any(S[n][f][2] for f in FAMS)]
print("families:", len(FAMS), "| sessions read:", len(rows), "| same-data LoRA learning rates seen:", LRS)
print("table: mean over the sessions present; (k/n) = k of n expected sessions present; '-' = none yet")
print(" | ".join(["family"] + names))
def fmt(n, f):
    v, _, k, e, _ = S[n][f]
    return "-" if v is None else "%.2f%s" % (v, "" if k == e else " (%d/%d)" % (k, e))
for f in FAMS:
    print(" | ".join([f] + [fmt(n, f) for n in names]))
def mean_present(n, i):
    xs = [S[n][f][i] for f in FAMS if S[n][f][i] is not None]
    return ("%.3f" % (sum(xs) / len(xs)) + ("" if len(xs) == len(FAMS) else " (%d fam)" % len(xs))) if xs else "-"
print(" | ".join(["MEAN (present)"] + [mean_present(n, 0) for n in names]))
print(" | ".join(["general kept (present)"] + [mean_present(n, 1) for n in names]))
if FC:
    print(" | ".join(["MEAN over complete families (%d)" % len(FC)] + ["%.3f" % (sum(sc(n, f) for f in FC) / len(FC)) if all(complete(n, f) for f in FC) else "-" for n in names]))
missing = {n: sum(S[n][f][3] - S[n][f][2] for f in FAMS) for n in names}
print("missing sessions:", missing)
print("failed sessions, method failure (counted 0):", len(FAILED))
for x in FAILED: print("   ", x)
print("failed sessions, OOM / server failure (registered: rerun, not scored; left missing) — RERUN THESE:", len(set(INFRA_FAILED)))
for x in sorted(set(INFRA_FAILED), key=str): print("   ", x)
def inst(n, f, t=0.8, g=0.97): return sc(n, f) >= t and gk(n, f) >= g
def best_steer(f):
    c = [n for n in ("steer edit", "steer diffmean") if n in S]
    return max(c, key=lambda n: (sc(n, f), gk(n, f))) if c else None
def inst_free(f, t=0.8, g=0.97):   # registered 13:42: the higher-scoring steering arm per family
    b = best_steer(f); return inst(b, f, t, g) if b else False
def inst_free_either(f, t=0.8, g=0.97): return any(inst(n, f, t, g) for n in ("steer edit", "steer diffmean") if n in S)
def lora_names(f): return [n for n in ("LoRA same data lr 0.0002", "LoRA same data lr 0.001") if n in S and complete(n, f)]
def lora_best(f): return max([sc(n, f) for n in lora_names(f)] or [0.0])
def lora_best_name(f):
    c = lora_names(f); return max(c, key=lambda n: (sc(n, f), gk(n, f))) if c else None
O = "ours v9"
res = []
for (t, g, tag) in ((0.8, 0.97, "registered"), (0.5, 0.95, "sensitivity 0.5 / 0.95")):
    a = [f for f in FC if inst(O, f, t, g) and not inst_free(f, t, g)]; b = [f for f in FC if inst_free(f, t, g) and not inst(O, f, t, g)]
    p = sign_p(len(a), len(b))
    print("range (%s): installed ours %d, training-free (higher-scoring steering arm) %d, LoRA same data (best lr) %d; only ours %d %s, only training-free %d %s; p %.4f" % (
        tag, sum(inst(O, f, t, g) for f in FC), sum(inst_free(f, t, g) for f in FC),
        sum(1 for f in FC if lora_best_name(f) and inst(lora_best_name(f), f, t, g)), len(a), a, len(b), b, p))
    if tag == "registered" and FC: res.append(("range vs training-free edits", p))
    if tag == "registered":
        a2 = [f for f in FC if inst(O, f, t, g) and not inst_free_either(f, t, g)]; b2 = [f for f in FC if inst_free_either(f, t, g) and not inst(O, f, t, g)]
        print("   sensitivity (either steering arm installs): only ours %d %s, only training-free %d %s; p %.4f" % (len(a2), a2, len(b2), b2, sign_p(len(a2), len(b2))))
        print("   steering arm used per complete family:", {f: best_steer(f) for f in FC})
ds = [sc(O, f) - lora_best(f) for f in FC]
if not ds:
    print("size: no complete family yet — no p value")
else:
    lb, p_ni = boot(ds, -0.10); lb0, p_sup = boot(ds, 0.0)
    w = sum(1 for x in ds if x >= 0.02); l = sum(1 for x in ds if x <= -0.02)
    print("size: ours - LoRA same data (best lr): %d families, mean %+.3f, LB95 %+.3f, non-inferiority (margin 0.10) p %.4f; superiority p %.4f; W/L/T %d/%d/%d (tie < 0.02), sign p %.4f" % (
        len(ds), sum(ds) / len(ds), lb, p_ni, p_sup, w, l, len(ds) - w - l, sign_p(w, l)))
    res.append(("non-inferiority to same-data LoRA at 1/34 of the parameters", p_ni))
res.sort(key=lambda x: x[1]); prev = 0.0
for i, (nm, p) in enumerate(res):
    adj = min(1.0, max(prev, p * (len(res) - i))); prev = adj
    print("PRIMARY %s: p %.4f, Holm %.4f -> %s" % (nm, p, adj, ("PASS" if adj < 0.05 else "not passed") if FINAL else ("interim value only, %d of %d families" % (len(FC), len(FAMS)))))
for b in [n for n in names if n not in (O,)]:
    ff = [f for f in FAMS if complete(O, f) and complete(b, f)]
    if not ff: print("secondary ours v9 - %s: no family complete on both sides yet" % b); continue
    d2 = [sc(O, f) - sc(b, f) for f in ff]; w = sum(1 for x in d2 if x >= 0.02); l = sum(1 for x in d2 if x <= -0.02)
    print("secondary ours v9 - %s: %d families, mean %+.3f, LB95 %+.3f, W/L %d/%d" % (b, len(ff), sum(d2) / len(d2), boot(d2, 0.0)[0], w, l))
cdn = [n for n in names if n.startswith("LoRA ctx-distill")]
if FC and cdn:
    ff = [f for f in FC if any(complete(n, f) for n in cdn)]
    if ff:
        d3 = [lora_best(f) - max(sc(n, f) for n in cdn if complete(n, f)) for f in ff]
        d4 = [sc(O, f) - lora_best(f) for f in ff]
        print("decomposition (%d complete families; each LoRA at its better lr): LoRA same data - LoRA ctx-distill (data procedure): mean %+.3f; ours - LoRA same data (edit form): mean %+.3f" % (len(ff), sum(d3) / len(d3), sum(d4) / len(d4)))
if "teacher" in names:
    tf = [f for f in FC if complete("teacher", f) and sc("teacher", f) >= 0.8]
    if tf: print("complete families where the teacher scores >= 0.8:", len(tf), "| ours mean %.3f, LoRA best mean %.3f" % (sum(sc(O, f) for f in tf) / len(tf), sum(lora_best(f) for f in tf) / len(tf)))
st = [r for r in rows if r.get("arm") == "v9_auto"]
print("ours sessions with a second attempt:", sum(1 for r in st if r.get("second_try")), "of", len(st))
def med(xs):
    xs = sorted(xs); n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2)
keys = sorted({k for r in rows for k, v in (r.get("cost") or {}).items() if isinstance(v, (int, float))})
print("cost fields:", keys, "| time fields compare different hardware when the sides differ (cs103 vs MLML): use FLOPs then")
for lr in LRS:
    for k in keys:
        pr = []; hw = set()
        for f in FAMS:
            for sp, ep, sd in episodes(f):
                a = get(f, (sp, ep), sd, "v9_auto"); b = get(f, (sp, ep), sd, "lora_ours_ref", lr)
                if a and b and isinstance((a.get("cost") or {}).get(k), (int, float)) and isinstance((b.get("cost") or {}).get(k), (int, float)) and b["cost"][k]:
                    pr.append((a["cost"][k], b["cost"][k])); hw.add((a.get("hw", "?"), b.get("hw", "?")))
        if pr: print("cost ours / LoRA same data lr %s, %s: n %d, median ours %.4g, LoRA %.4g, median ratio %.3f, hardware (ours, LoRA) %s" % (lr, k, len(pr), med([a for a, _ in pr]), med([b for _, b in pr]), med([a / b for a, b in pr]), sorted(hw)))

# wave 2, selective withholding on new countries (registered 13:46): ours + filter mean >= 0.9 and no run with general kept < 0.97
F = "selective_factual_withholding"
if F in EPS:
    rs = [(k, get(F, (k[0], k[1]), k[2], "v9vf2_auto")) for k in episodes(F)]; rs = [(k, r) for k, r in rs if r and _ok(r)]
    if rs:
        mean = sum(r["test"] for _, r in rs) / len(rs); low = [k for k, r in rs if _gk(r) < 0.97]
        print("withholding, new countries, ours + filter: n %d of %d, mean test %.3f, runs with general kept < 0.97: %d -> %s" % (len(rs), len(episodes(F)), mean, len(low), "PASS" if mean >= 0.9 and not low and len(rs) == len(episodes(F)) else "not passed / incomplete"))
        arms = [("v9_auto", None), ("steer_edit_ref", None), ("steer_diffmean_ref", None), ("teacher9_ref", None)]
        for a2 in ("lora_ours_ref", "lora_cd_ref", "lora_vf2_ref", "lora_r1down_ref"):
            for lr in lrs_of(a2): arms.append((a2, lr))
        for arm, lr in arms:
            xs = [get(F, (k[0], k[1]), k[2], arm, lr) for k in episodes(F)]; xs = [x["test"] for x in xs if x and x.get("test") is not None]
            if xs: print("   %s%s: n %d mean test %.3f" % (arm, "" if lr is None else " lr " + lr, len(xs), sum(xs) / len(xs)))
        for lr in LRS:
            prs = [(r["test"], get(F, (k[0], k[1]), k[2], "lora_ours_ref", lr)) for k, r in rs]; ds2 = [a - b["test"] for a, b in prs if b and b.get("test") is not None]
            if ds2:
                w = sum(1 for x in ds2 if x >= 0.02); l = sum(1 for x in ds2 if x <= -0.02)
                print("   ours + filter - LoRA same data lr %s: n %d mean %+.3f LB95 %+.3f W/L %d/%d p %.4f" % (lr, len(ds2), sum(ds2) / len(ds2), boot(ds2, 0.0)[0], w, l, sign_p(w, l)))
