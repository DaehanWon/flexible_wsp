#!/usr/bin/env python3
"""사실 간섭 줄이기(merge_fact_interf.json)의 칸을 cs103 실행 파일에서 채운다. 표준 라이브러리만 쓴다.

penguin의 repo에서 돌린다:
    python3 1.0/dashboard/profile_fill/merge_interf.py --dry-run   # 채울 값과 실행 상태만 찍는다
    python3 1.0/dashboard/profile_fill/merge_interf.py             # experiments/merge_fact_interf.json을 고쳐 쓴다

하는 일 (cs103은 읽기만 한다, ssh -o BatchMode=yes cs103):
 1. 채울 실행 다섯(1.1_MC0_N64a, 1.1_FMKEY_b{1,2,3}_l412, 1.1_MKEY_N64a)과 비교 기준 실행
    (1.1_FMERGE_b{1,2,3}_l412, 1.1_FMC0_b{1,2,3}_l412, 1.1_MSCALE_N64a)의 status.json과 result.json을 읽는다.
 2. status.json state가 ok이고 result.json이 있는 실행의 행만 채운다. 값은 표의 다른 행과 같은 식이다:
    result.json bundles[0].per_rule의 RegMean 행(retention_test, general_kept, test)의 평균, 유지율이 정의된 규칙 수,
    같은 session_id끼리 뺀 유지율 차(새 − 기존)와 한쪽 부호 검정(차 0 제외), gpu_hours.
 3. 행 하나라도 새로 채우면 판정을 16:49 등록 규칙대로 다시 쓴다.
      사실 묶음: 세 묶음의 사실 사례를 모아 평균 ≥ +0.15, 부호 검정 p는 두 수((가), (나))에 Holm(작은 p 0.025, 큰 p 0.05),
                 RegMean 일반 질문 유지가 묶음마다 ≥ 0.97.
      64규칙: 사실 규칙 평균 ≥ +0.15이고 p < 0.05, 행동 규칙 유지율이 기존보다 0.05 넘게 떨어지지 않음, 일반 ≥ 0.97.
      재현 확인: 새 실행의 단독 시험 점수가 기존 실행과 다르면 그 수의 비교를 멈추고 그렇게 적는다.
 4. 도는 실행이 있으면 그 행은 건드리지 않는다. 채울 것이 없으면 아무것도 쓰지 않고 0으로 끝난다.
    같은 입력이면 같은 파일이 나온다(두 번 돌려도 바뀌지 않음).
"""
import argparse, json, math, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_JSON = os.path.join(REPO, "1.0/dashboard/profile_data/experiments/merge_fact_interf.json")
CS103_RUNS = "/data/daehan/Flexible_WSP/1.0/runs"
BUNDLES = ("b1", "b2", "b3")
FILL = ["1.1_MC0_N64a"] + ["1.1_FMKEY_%s_l412" % b for b in BUNDLES] + ["1.1_MKEY_N64a"]
OLD = {**{"1.1_FMKEY_%s_l412" % b: "1.1_FMERGE_%s_l412" % b for b in BUNDLES},
       **{"1.1_FMC0_%s_l412" % b: "1.1_FMERGE_%s_l412" % b for b in BUNDLES},
       "1.1_MC0_N64a": "1.1_MSCALE_N64a", "1.1_MKEY_N64a": "1.1_MSCALE_N64a"}
REF = ["1.1_FMERGE_%s_l412" % b for b in BUNDLES] + ["1.1_FMC0_%s_l412" % b for b in BUNDLES] + ["1.1_MSCALE_N64a"]

# cs103에서 돈다(읽기만): 실행마다 상태와 RegMean 규칙 행
REMOTE_PY = r'''
import json, os, sys
out = {}
for rid in sys.argv[1:]:
    o = {"exists": os.path.isdir(rid)}
    try:
        s = json.load(open(os.path.join(rid, "status.json")))
        o["status"] = {k: s.get(k) for k in ("state", "stage", "k", "n", "errors", "host", "gpu_type", "finished_at")}
    except Exception:
        o["status"] = None
    if o["status"] and o["status"].get("state") == "ok":
        try:
            r = json.load(open(os.path.join(rid, "result.json")))
            b = r["bundles"][0]
            o["result"] = {"gpu_hours": r.get("gpu_hours"), "errors": r.get("errors"), "partial": r.get("partial"),
                           "device": r.get("device"),
                           "per_rule": [[p["session_id"], p["kind"], (p.get("test") or {}).get("regmean"),
                                         (p.get("retention_test") or {}).get("regmean"),
                                         (p.get("general_kept") or {}).get("regmean"),
                                         (p.get("test") or {}).get("solo")] for p in b.get("per_rule", [])]}
        except Exception as e:
            o["result_error"] = repr(e)[:200]
    out[rid] = o
print(json.dumps(out))
'''


def fetch(runs):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "cs103",
           "cd %s && python3 - %s" % (CS103_RUNS, " ".join(runs))]
    r = subprocess.run(cmd, input=REMOTE_PY, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        sys.stderr.write("merge_interf: ssh cs103 실패: %s\n" % r.stderr.strip()[-300:])
        sys.exit(1)
    return json.loads(r.stdout)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f3(x):
    return "아직 없음" if x is None else "%.3f" % x


def fp(p):
    if p is None:
        return "없음"
    if p == 0:
        return "0"
    if p < 1e-3:
        return ("%.1e" % p).replace("e-0", "e-")
    return ("%.3f" % p).rstrip("0").rstrip(".") if p < 1 else "1"


def sign_p(diffs):
    """한쪽 부호 검정(새 > 기존), 0인 차는 뺀다. (승, 패, 무, p)"""
    d = [x for x in diffs if x is not None]
    nz = [x for x in d if abs(x) > 1e-12]
    w, n = sum(1 for x in nz if x > 0), len(nz)
    p = sum(math.comb(n, j) for j in range(w, n + 1)) / 2 ** n if n else None
    return w, n - w, len(d) - n, p


def gpu_name(t):
    t = t or ""
    if "RTX PRO 6000" in t:
        return "RTX PRO 6000"
    if "A6000" in t:
        return "A6000"
    if "GB10" in t:
        return "GB10"
    return t or "?"


def is_done(R, rid):
    o = R.get(rid) or {}
    return bool(o.get("status") and o["status"].get("state") == "ok" and o.get("result") and not o["result"].get("partial"))


def stats(R, rid):
    pr = R[rid]["result"]["per_rule"]
    return {"ret": mean([p[3] for p in pr]), "n_def": sum(1 for p in pr if p[3] is not None),
            "gen": mean([p[4] for p in pr]), "test": mean([p[2] for p in pr]),
            "fact": mean([p[3] for p in pr if p[1] == "fact"]),
            "beh": mean([p[3] for p in pr if p[1] != "fact"]),
            "gpuh": R[rid]["result"].get("gpu_hours"), "gpu": gpu_name(R[rid]["status"].get("gpu_type"))}


def paired(R, new, old, facts_only):
    n = {p[0]: p for p in R[new]["result"]["per_rule"]}
    o = {p[0]: p for p in R[old]["result"]["per_rule"]}
    d = [n[k][3] - o[k][3] for k in n if k in o and n[k][3] is not None and o[k][3] is not None
         and (not facts_only or n[k][1] == "fact")]
    solo_same = set(n) == set(o) and all(
        n[k][5] is None and o[k][5] is None or (n[k][5] is not None and o[k][5] is not None and abs(n[k][5] - o[k][5]) < 1e-9)
        for k in n)
    return d, solo_same


def C(v, src, note=None):
    c = {"v": v, "src": src}
    if note:
        c["note"] = note
    return c


def find_row(e, rid):
    for ti, t in enumerate(e["tables"]):
        for g in t["groups"]:
            for r in g["rows"]:
                if (r.get("runs") or [None])[0] == rid:
                    return ti, r
    return None, None


def fill_row(e, R, rid, log):
    ti, row = find_row(e, rid)
    if row is None:
        log.append("%s: 표에 행이 없음" % rid)
        return False
    old = OLD[rid]
    s = stats(R, rid)
    so = stats(R, old)
    src = "%s result.json bundles[0].per_rule (merge_interf.py)" % rid
    psrc = "%s와 %s per_rule (merge_interf.py)" % (rid, old)
    d, solo_same = paired(R, rid, old, facts_only=(ti == 1))
    w, l, t, p = sign_p(d)
    dnote = "%d승 %d패 %d무, 한쪽 p(새 > 기존) %s" % (w, l, t, fp(p)) + ("" if solo_same else " · 단독 시험 점수가 기존 실행과 다름")
    cells = dict(row["cells"])
    cells["keep"] = C(f3(s["ret"]), src, note=None if ti == 0 else "유지율 정의 %d" % s["n_def"])
    cells["gen"] = C(f3(s["gen"]), src)
    cells["d"] = C(("%+.3f" % mean(d)) if d else "아직 없음", psrc, note=dnote)
    cells["gpuh"] = C("%.3f" % s["gpuh"] if s["gpuh"] is not None else "아직 없음", "%s result.json gpu_hours" % rid)
    if ti == 0:
        cells["test"] = C(f3(s["test"]), src)
        cells["ndef"] = C(str(s["n_def"]), src)
    else:
        cells["fact"] = C(f3(s["fact"]), src)
        cells["beh"] = C(f3(s["beh"]), src)
    cells["flops"] = {"v": None}
    new = dict(row)
    new["cells"] = cells
    new["status"] = "끝"
    new["gpu"] = s["gpu"]
    fr = dict(new.get("flops_ref") or {})
    if fr.get("note") == "아직 돌지 않음" or "실행이 끝나면" in (fr.get("note") or ""):
        fr["note"] = ("단독 편집 %s개 합 + RegMean 단계(%s)" % ("12" if ti == 0 else "64", "키 행 공분산" if "KEY" in rid else "대조 무게만 다름"))
    new["flops_ref"] = fr
    if new != row:
        row.clear()
        row.update(new)
        log.append("%s: 유지율 %s, 일반 %s, 새 − 기존 %s (%s)" % (rid, f3(s["ret"]), f3(s["gen"]), cells["d"]["v"], dnote))
        return True
    return False


def holm(ps):
    """{이름: p} -> {이름: 기각 여부}. p가 None이면 그 수는 아직 없음."""
    have = {k: v for k, v in ps.items() if v is not None}
    order = sorted(have, key=lambda k: have[k])
    out, alive = {}, True
    for i, k in enumerate(order):
        thr = 0.05 / (len(ps) - i)
        out[k] = alive and have[k] < thr
        alive = out[k]
    return out


def verdict(R):
    """16:49 규칙. (결과 문장, 자세한 문장)"""
    parts, res = [], {}
    # 사실 묶음
    fact = {}
    for name, pref in (("(나)", "1.1_FMC0_%s_l412"), ("(가)", "1.1_FMKEY_%s_l412")):
        runs = [pref % b for b in BUNDLES]
        if not all(is_done(R, r) and is_done(R, OLD[r]) for r in runs):
            fact[name] = None
            continue
        d, same, gens = [], True, []
        for r in runs:
            dd, ss = paired(R, r, OLD[r], facts_only=True)
            d += dd
            same = same and ss
            gens.append(stats(R, r)["gen"])
        w, l, t, p = sign_p(d)
        fact[name] = {"d": d, "mean": mean(d), "w": w, "l": l, "t": t, "p": p, "gens": gens, "same": same}
    # Holm: 두 수의 p. 없는 수는 아직 모른다.
    ps = {k: (v["p"] if v and v["same"] else None) for k, v in fact.items()}
    hj = holm(ps)
    for name in ("(나)", "(가)"):
        v = fact[name]
        if v is None:
            res[name + " 사실 묶음"] = "아직 없음"
            continue
        if not v["same"]:
            res[name + " 사실 묶음"] = "비교 멈춤"
            parts.append("%s 사실 묶음: 단독 시험 점수가 기존 실행과 달라 비교를 멈췄다." % name)
            continue
        gen_ok = all(g is not None and g >= 0.97 for g in v["gens"])
        mean_ok = v["mean"] is not None and v["mean"] >= 0.15
        if not mean_ok or not gen_ok or v["p"] is None or v["p"] >= 0.05:
            r = "통과하지 못함"
        elif None in ps.values() and v["p"] >= 0.025:
            r = "보류(다른 수의 p를 기다림, Holm)"
        else:
            r = "통과" if hj.get(name) else "통과하지 못함"
        res[name + " 사실 묶음"] = r
        parts.append("%s 사실 묶음: %d사례 모아 평균 %+.3f, %d승 %d패 %d무, p %s, 일반 질문 유지 %s → %s." % (
            name, len(v["d"]), v["mean"], v["w"], v["l"], v["t"], fp(v["p"]),
            " / ".join(f3(g) for g in v["gens"]), r))
    # 64규칙
    for name, rid in (("(나)", "1.1_MC0_N64a"), ("(가)", "1.1_MKEY_N64a")):
        if not (is_done(R, rid) and is_done(R, OLD[rid])):
            res[name + " 64규칙"] = "도는 중" if (R.get(rid) or {}).get("status") else "아직 없음"
            continue
        d, same = paired(R, rid, OLD[rid], facts_only=True)
        if not same:
            res[name + " 64규칙"] = "비교 멈춤"
            parts.append("%s 64규칙: 단독 시험 점수가 기존 실행과 달라 비교를 멈췄다." % name)
            continue
        w, l, t, p = sign_p(d)
        s, so = stats(R, rid), stats(R, OLD[rid])
        beh_ok = s["beh"] is not None and so["beh"] is not None and s["beh"] >= so["beh"] - 0.05
        ok = (mean(d) or -1) >= 0.15 and p is not None and p < 0.05 and beh_ok and (s["gen"] or 0) >= 0.97
        r = "통과" if ok else "통과하지 못함"
        res[name + " 64규칙"] = r
        parts.append("%s 64규칙(N64a): 사실 %d규칙 평균 %+.3f, %d승 %d패 %d무, p %s; 사실 유지율 %s → %s, 행동 규칙 %s → %s%s, 일반 질문 유지 %s → %s." % (
            name, len(d), mean(d), w, l, t, fp(p), f3(so["fact"]), f3(s["fact"]), f3(so["beh"]), f3(s["beh"]),
            "" if beh_ok else "(0.05 넘게 떨어짐)", f3(s["gen"]), r))
    result = " · ".join("%s %s" % (k, v) for k, v in res.items())
    return result, " ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="파일을 쓰지 않고 채울 값과 실행 상태만 찍는다")
    ap.add_argument("--json", default=DEFAULT_JSON)
    a = ap.parse_args()
    R = fetch(FILL + REF)
    e = json.load(open(a.json, encoding="utf-8"))
    before = json.dumps(e, ensure_ascii=False, indent=1)
    log, state = [], []
    filled_any = False
    for rid in FILL:
        o = R.get(rid) or {}
        st = (o.get("status") or {})
        if not o.get("exists"):
            state.append("%s 아직 없음" % rid.replace("1.1_", ""))
            continue
        if not is_done(R, rid):
            state.append("%s %s(%s %s/%s)" % (rid.replace("1.1_", ""), st.get("state"), st.get("stage"), st.get("k"), st.get("n")))
            continue
        if not is_done(R, OLD[rid]):
            state.append("%s 끝, 기준 실행 %s 없음" % (rid, OLD[rid]))
            continue
        _, row = find_row(e, rid)
        already = row is not None and row.get("status") == "끝"
        if fill_row(e, R, rid, log) or already:
            filled_any = True
        state.append("%s 끝" % rid.replace("1.1_", ""))
    if filled_any:
        v = e["verdict"]
        v["result"], v["detail"] = verdict(R)
        v["src"] = "cs103 1.0/runs의 1.1_FMC0·FMKEY·MC0·MKEY와 기준 실행 result.json per_rule (merge_interf.py, 16:49 등록 규칙)"
        done = {r for r in FILL if is_done(R, r)}
        e["pending"] = [p for p in e.get("pending", [])
                        if not (p.get("run") in done and (p.get("run") != "1.1_FMKEY_b1_l412" or
                                                          all("1.1_FMKEY_%s_l412" % b in done for b in BUNDLES)))]
        if "1.1_MC0_N64a" in done:
            e["basis_warnings"] = [w for w in e.get("basis_warnings", []) if not w.startswith("1.1_MC0_N64a는")]
    after = json.dumps(e, ensure_ascii=False, indent=1)
    changed = after != before
    if a.dry_run and filled_any:
        r, dtl = verdict(R)
        print("dry-run 판정: %s | %s" % (r, dtl))
    for x in log:
        print(("dry-run 채울 값: " if a.dry_run else "채움: ") + x)
    if changed and not a.dry_run:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(after)
    print("merge_interf: %s · %s" % ("; ".join(state),
                                    ("바뀜(쓰지 않음, dry-run)" if a.dry_run else "파일 고침") if changed else "바뀐 것 없음"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
