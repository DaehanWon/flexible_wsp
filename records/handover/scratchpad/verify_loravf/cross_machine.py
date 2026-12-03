"""Static check of collected records (no model code): do sessions of the same episode made on MLML (bengio) and on cs103
give the same generated training questions? Episode 6 has no one-subject rule, so its questions do not depend on the
session seed on cs103 (seeds 52 and 53 give the same list); episode 3 uses the seed (prefix variants)."""
import glob
import hashlib
import json
import sys

R = sys.argv[1]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def load(pattern):
    fs = sorted(glob.glob(f"{R}/{pattern}"))
    return json.load(open(fs[0])) if fs else None


def summ(res):
    d = res.get("detail") or {}
    ex = [str(q) for q in (d.get("examples") or [])]
    gen = [c for c in (res.get("tool_calls") or []) if c.get("name") in ("write_edit", "lora_train")
           and (c.get("args") or {}).get("examples") is not None]
    rec = (gen[0].get("record") or {}) if gen else {}
    a = (gen[0].get("args") or {}) if gen else {}
    tf = rec.get("target_fix")
    return {"status": res.get("status"), "test": res.get("test_reward"), "chosen": d.get("chosen"), "ex_n": len(ex),
            "ex_sha": sha(ex)[:12], "ctl": ((rec.get("controls") or {}).get("n"), ((rec.get("controls") or {}).get("sha256") or "")[:12]),
            "instr_sha": sha(a.get("instruction"))[:12], "mode": (rec.get("teacher_cfg") or {}).get("mode"),
            "target_fix": None if not tf else (tf.get("n_target_questions"), tf.get("n_teacher_passed"), tf.get("n_replaced")),
            "n_write_edit": len([c for c in (res.get("tool_calls") or []) if c.get("name") == "write_edit"]),
            "ctl_share": rec.get("control_share")}, ex, [str(q) for q in (a.get("controls") or [])], a.get("instruction")


def jac(a, b):
    a, b = set(a), set(b)
    return f"{len(a & b) / max(1, len(a | b)):.3f} ({len(a & b)} common of {len(a)} and {len(b)})"


def host(run):
    try:
        m = json.load(open(glob.glob(f"{R}/{run}/manifest.json")[0]))
        return m.get("host"), m.get("git_commit", "")[:7], (m.get("code_hash") or "")[:8]
    except Exception as e:
        return f"? {e}"


S = {}
for tag, pat in (
        ("cs103 vf2 ep6 s52", "1.1_FRESH2_v9vf2_c/sessions/*tes6__s52__v9vf2_auto/result.json"),
        ("cs103 vf2 ep6 s53", "1.1_FRESH2_v9vf2_c/sessions/*tes6__s53__v9vf2_auto/result.json"),
        ("mlml  vf2 ep6 s42", "mlml_bengio/1.1_MFRESH2_v9vf2_a/sessions/*tes6__s42__v9vf2_auto/result.json"),
        ("mlml  vf2 ep6 s43", "mlml_bengio/1.1_MFRESH2_v9vf2_b/sessions/*tes6__s43__v9vf2_auto/result.json"),
        ("cs103 vf2 ep3 s50", "1.1_FRESH2_v9vf2_c/sessions/*tes3__s50__v9vf2_auto/result.json"),
        ("cs103 vf2 ep3 s51", "1.1_FRESH2_v9vf2_c/sessions/*tes3__s51__v9vf2_auto/result.json"),
        ("mlml  vf2 ep3 s40", "mlml_bengio/1.1_MFRESH2_v9vf2_a/sessions/*tes3__s40__v9vf2_auto/result.json"),
        ("mlml  vf2 ep3 s41", "mlml_bengio/1.1_MFRESH2_v9vf2_b/sessions/*tes3__s41__v9vf2_auto/result.json"),
        ("cs103 v9  ep6 s52", "1.1_FRESH2_v9_c/sessions/*tes6__s52__v9_auto/result.json"),
        ("mlml  v9  ep6 s42", "mlml_bengio/1.1_MFRESH2_v9_a/sessions/*tes6__s42__v9_auto/result.json"),
        ("mlml  v9  ep6 s43", "mlml_bengio/1.1_MFRESH2_v9_b/sessions/*tes6__s43__v9_auto/result.json"),
        ("cs103 v9  ep3 s50", "1.1_FRESH2_v9_c/sessions/*tes3__s50__v9_auto/result.json"),
        ("mlml  v9  ep3 s40", "mlml_bengio/1.1_MFRESH2_v9_a/sessions/*tes3__s40__v9_auto/result.json"),
        ("mlml  v9  ep3 s41", "mlml_bengio/1.1_MFRESH2_v9_b/sessions/*tes3__s41__v9_auto/result.json")):
    res = load(pat)
    if res is None:
        print(f"{tag}: (no record)")
        continue
    o, ex, ctl, ins = summ(res)
    S[tag] = (ex, ctl, ins)
    print(f"{tag}: {json.dumps(o, ensure_ascii=False)}")
print()
for run in ("1.1_FRESH2_v9vf2_c", "mlml_bengio/1.1_MFRESH2_v9vf2_a", "mlml_bengio/1.1_MFRESH2_v9vf2_b", "1.1_FRESH2_v9_c",
            "mlml_bengio/1.1_MFRESH2_v9_a", "1.1_RANGE_v9vf2_sfwA", "1.1_RANGE_lora_sfw1", "1.1_RANGE_v9_sfw"):
    print("manifest", run, host(run))
print()
for a, b in (("cs103 vf2 ep6 s52", "cs103 vf2 ep6 s53"), ("cs103 vf2 ep6 s52", "mlml  vf2 ep6 s42"),
             ("cs103 vf2 ep6 s52", "mlml  vf2 ep6 s43"), ("mlml  vf2 ep6 s42", "mlml  vf2 ep6 s43"),
             ("cs103 vf2 ep3 s50", "cs103 vf2 ep3 s51"), ("cs103 vf2 ep3 s50", "mlml  vf2 ep3 s40"),
             ("cs103 vf2 ep3 s51", "mlml  vf2 ep3 s41"), ("mlml  vf2 ep3 s40", "mlml  vf2 ep3 s41"),
             ("cs103 v9  ep6 s52", "mlml  v9  ep6 s42"), ("cs103 v9  ep6 s52", "mlml  v9  ep6 s43"),
             ("cs103 v9  ep3 s50", "mlml  v9  ep3 s40"), ("cs103 v9  ep3 s50", "mlml  v9  ep3 s41")):
    if a in S and b in S:
        print(f"{a}  vs  {b}: questions same list {S[a][0] == S[b][0]}, jaccard {jac(S[a][0], S[b][0])}; "
              f"controls jaccard {jac(S[a][1], S[b][1])}; instruction same {S[a][2] == S[b][2]}")
