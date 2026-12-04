#!/usr/bin/env python3
"""v9gatex(게이트 벌점에 KL 음성 질문 자리) 결과를 등록한 규칙(계획 §12-04 15:18 등록)대로 읽는다. 표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.0/tools/v9gatex_read.py

판정 1(단독, 싼 게이트 대비 비열등): 첫 시드 19짝에서 (a) |Δppl%| 평균 차이(xneg − 싼 게이트) ≤ +0.5점, (b) 시험 점수 차이 ≥ −0.02.
  시험 = 1.1_RS_v9gate_xneg_<t> 대 1.1_RS_v9gate_cheap_<t> 세션 test_reward(과제·에피소드·시드로 짝).
  Δppl = 1.1_GENEVAL_v9gatex_{a,b} 대 1.1_GENEVAL_v9gate_cheap_{a,b}의 ppl_pct_vs_base(실행·세션 id로 RS 세션과 잇는다).
판정 2(쌓기): 1.1_GSTACKX_v9gatex_{A,B}(팔 v9gatex) 대 1.1_GSTACK3_v9gatec_{A,B}(팔 v9gatec). 사례(두 묶음, fu 두 번)마다
  d = 유지율(v9gatex 합) − 유지율(싼 게이트 합), 두 팔 모두 단독 다시 채점 > 0인 사례만. 평균 d ≥ +0.05이고 이긴 사례가 많으면
  '줄인다', ≤ −0.05면 '늘린다', 그 사이 '차이를 보이지 않음'. 보조: 묶음 B의 출력 코드 12·끝맺음·쉼표 없이 유지율, 쌓은 Δppl.
"""
import glob, json, os, statistics

TASKS = ("ikw", "itl", "inc", "ocr", "tp", "drl", "fu", "iec", "iqt", "ide")


def rs(pre):
    out = {}
    for t in TASKS:
        r = f"1.1_RS_{pre}_{t}"
        for f in sorted(glob.glob(r + "/sessions/*/result.json")):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            sid = os.path.basename(os.path.dirname(f))
            out[(d.get("task"), d.get("episode"), d.get("seed"))] = {"run": r, "sid": sid, "test": d.get("test_reward"),
                                                                     "status": d.get("status"), "arm": d.get("arm")}
    return out


def ge(runs):
    out, base, warn = {}, [], []
    for g in runs:
        p = g + "/result.json"
        if not os.path.exists(p):
            warn.append(f"{p} 없음")
            continue
        d = json.load(open(p))
        base.append({"run": g, "base": d.get("base"), "complete": d.get("complete"), "warnings": d.get("warnings")})
        for s in d.get("sessions") or []:
            out[(s.get("run_id"), s.get("session_id"))] = s.get("ppl_pct_vs_base")
    return out, base, warn


def main():
    X, C = rs("v9gate_xneg"), rs("v9gate_cheap")
    gx, bx, wx = ge(["1.1_GENEVAL_v9gatex_a", "1.1_GENEVAL_v9gatex_b"])
    gc, bc, wc = ge(["1.1_GENEVAL_v9gate_cheap_a", "1.1_GENEVAL_v9gate_cheap_b"])
    rows = []
    for key in sorted(set(X) & set(C), key=str):
        x, c = X[key], C[key]
        px = gx.get((x["run"].split("/")[-1], x["sid"])) if x else None
        pc = gc.get((c["run"].split("/")[-1], c["sid"])) if c else None
        rows.append({"case": key, "test_x": x["test"], "test_c": c["test"], "ppl_x": px, "ppl_c": pc,
                     "status": (x["status"], c["status"])})
    out = {"n_x": len(X), "n_c": len(C), "n_pairs": len(rows), "base": bx + bc, "missing": wx + wc, "rows": rows}
    ok_rows = [r for r in rows if None not in (r["test_x"], r["test_c"], r["ppl_x"], r["ppl_c"])]
    if len(ok_rows) == 19:
        a = statistics.mean(abs(r["ppl_x"]) - abs(r["ppl_c"]) for r in ok_rows)
        b = statistics.mean(r["test_x"] - r["test_c"] for r in ok_rows)
        out["j1"] = {"a_absppl_diff_pts": a, "b_test_diff": b, "pass": a <= 0.5 and b >= -0.02,
                     "mean_absppl_x": statistics.mean(abs(r["ppl_x"]) for r in ok_rows),
                     "mean_absppl_c": statistics.mean(abs(r["ppl_c"]) for r in ok_rows),
                     "mean_test_x": statistics.mean(r["test_x"] for r in ok_rows),
                     "mean_test_c": statistics.mean(r["test_c"] for r in ok_rows),
                     "test_wins": sum(r["test_x"] > r["test_c"] for r in ok_rows),
                     "test_losses": sum(r["test_x"] < r["test_c"] for r in ok_rows),
                     "absppl_smaller": sum(abs(r["ppl_x"]) < abs(r["ppl_c"]) for r in ok_rows)}
    else:
        out["j1"] = f"짝 {len(ok_rows)}/19만 다 있음"
    # judgment 2
    S = {}
    for nm, pre, arm in (("x", "1.1_GSTACKX_v9gatex", "v9gatex"), ("c", "1.1_GSTACK3_v9gatec", "v9gatec")):
        for b in "AB":
            p = f"{pre}_{b}/result.json"
            if not os.path.exists(p):
                out.setdefault("missing2", []).append(p)
                continue
            d = json.load(open(p))
            a = d["by_arm"][arm]
            S[(nm, b)] = {"stacked": a["stacked"], "solo": a["solo"], "general": a["general"],
                          "base_match": (d.get("base_check") or {}).get("match"), "errors": d.get("errors"),
                          "install_ok": a["install"].get("ok"), "restore_ok": a["restore"].get("ok"),
                          "flops": d.get("flops")}
    cases = []
    for b in "AB":
        if ("x", b) not in S or ("c", b) not in S:
            continue
        for rule in S[("x", b)]["stacked"]:
            sx = S[("x", b)]["solo"].get(rule, {}).get("test_reward")
            sc = S[("c", b)]["solo"].get(rule, {}).get("test_reward")
            rx = S[("x", b)]["stacked"].get(rule, {}).get("retention_test")
            rc = (S[("c", b)]["stacked"].get(rule) or {}).get("retention_test")
            cases.append({"bundle": b, "rule": rule, "solo_x": sx, "solo_c": sc, "ret_x": rx, "ret_c": rc,
                          "used": sx is not None and sc is not None and sx > 0 and sc > 0 and rx is not None and rc is not None})
    out["cases2"] = cases
    d = [c["ret_x"] - c["ret_c"] for c in cases if c["used"]]
    if d:
        m = statistics.mean(d); w = sum(v > 0 for v in d); l = sum(v < 0 for v in d)
        v = "음성 질문 게이트 벌점이 쌓기 방해를 줄인다" if (m >= 0.05 and w > l) else ("방해를 늘린다" if m <= -0.05 else "차이를 보이지 않음")
        out["j2"] = {"n": len(d), "mean_d": m, "wins": w, "losses": l, "ties": len(d) - w - l, "verdict": v}
    out["checks2"] = {f"{k[0]}_{k[1]}": {z: S[k][z] for z in ("base_match", "errors", "install_ok", "restore_ok")} for k in S}
    out["general2"] = {f"{k[0]}_{k[1]}": {"ppl_pct": S[k]["general"].get("ppl_pct"), "mmlu_points": S[k]["general"].get("mmlu_points")}
                       for k in S}
    out["flops2"] = {f"{k[0]}_{k[1]}": S[k]["flops"] for k in S}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
