#!/usr/bin/env python3
"""방법 G 반복·싼 게이트 표(experiments/mech_gate2.json)를 cs103 1.1_MECHG2_agg/result.json에서 채운다. 표준 라이브러리만.

    python3 1.0/dashboard/profile_fill/mechg2.py [--dry-run]

집계 결과(1.0/tools/mech_gate2.py run_agg가 쓴 rows, judgment_seeds, judgment_cheap_vs_gate, secondary_cheap_vs_rank1)를
그대로 옮긴다. 새 계산은 평균 행뿐이다. 집계가 아직 없으면 파일을 바꾸지 않는다.
"""
import argparse, json, os, subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
F = os.path.join(REPO, "1.0/dashboard/profile_data/experiments/mech_gate2.json")
SRC = "cs103 1.0/runs/1.1_MECHG2_agg/result.json"
SEEDS = ["20261205", "20261206", "20261207"]


def read():
    p = subprocess.run(["timeout", "90", "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "cs103",
                        "cat /data/daehan/Flexible_WSP/1.0/runs/1.1_MECHG2_agg/result.json 2>/dev/null"],
                       capture_output=True, text=True)
    if p.returncode != 0 or not p.stdout.strip():
        return None
    return json.loads(p.stdout)


def f(x, d=2, sign=False):
    return "아직 없음" if x is None else (("{:+.%df}" if sign else "{:.%df}") % d).format(x)


def cell(v, note=None):
    c = {"v": v, "src": SRC}
    if note:
        c["note"] = note
    return c


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    r = read()
    if not r:
        print("no aggregate yet")
        return
    e = json.load(open(F))
    rows = r["rows"]
    t0 = e["tables"][0]["groups"][0]["rows"]
    keep = [x for x in t0 if not x["name"].startswith("평균")]
    for row in keep:
        task, s = row["name"].split(" 시드 ")
        q = rows.get(task, {}).get(s) or {}
        r1, g = q.get("rank1"), q.get("gate")
        if not (r1 and g):
            continue
        row["cells"] = {"r_ppl": cell(f(r1["dppl_pct"], 2, True)), "g_ppl": cell(f(g["dppl_pct"], 2, True)),
                        "r_acc": cell(f(r1["test_acc"], 3)), "g_acc": cell(f(g["test_acc"], 3)),
                        "wr": cell(f"{g['wording_ratio']:.2f} / {r1['wording_ratio']:.2f}", "게이트 / rank-1 문구 바꾸기 비율"),
                        "flops": cell("%.2e" % g["flops_train"], f"rank-1 {r1['flops_train']:.2e}")}
        row["status"] = "끝"
    js = r["judgment_seeds"]
    pr = [(rows[t][s]["rank1"], rows[t][s]["gate"]) for t in rows for s in SEEDS if rows[t].get(s, {}).get("rank1") and rows[t][s].get("gate")]
    avg = {"tag": "ours", "name": f"평균 ({len(pr)}짝)", "desc": "", "gpu": "RTX PRO 6000", "runs": ["1.1_MECHG2_agg"], "n": f"{len(pr)}짝",
           "status": "끝", "basis_diff": None,
           "cells": {"r_ppl": cell(f(mean([x["dppl_pct"] for x, _ in pr]), 2, True)), "g_ppl": cell(f(mean([y["dppl_pct"] for _, y in pr]), 2, True),
                                                                                                   f"게이트가 낮은 짝 {js['a_dppl_gate_lower']}/{js['n_pairs']}, 한쪽 부호 검정 p {js['a_sign_test_p_one_sided']:.2g}"),
                     "r_acc": cell(f(mean([x["test_acc"] for x, _ in pr]), 3)), "g_acc": cell(f(mean([y["test_acc"] for _, y in pr]), 3),
                                                                                           f"차이 평균 {js['b_mean_test_acc_diff']:+.3f}"),
                     "wr": cell(f"{js['c_mean_wording_ratio_gate_rank1'][0]:.2f} / {js['c_mean_wording_ratio_gate_rank1'][1]:.2f}", f"기준 ≥ {js['c_threshold']:.2f}"),
                     "flops": cell("%.2e" % mean([y["flops_train"] for _, y in pr]), "게이트 학습 FLOPs 평균")}}
    e["tables"][0]["groups"][0]["rows"] = keep + [avg]
    cj = r["judgment_cheap_vs_gate"]
    for row in e["tables"][1]["groups"][0]["rows"]:
        t = row["name"]
        g, c = (rows.get(t, {}).get(SEEDS[0]) or {}).get("gate"), rows.get(t, {}).get("cheap")
        if not (g and c):
            continue
        row["cells"] = {"g_ppl": cell(f(g["dppl_pct"], 2, True)), "c_ppl": cell(f(c["dppl_pct"], 2, True)),
                        "d_ppl": cell(f(c["dppl_pct"] - g["dppl_pct"], 2, True)), "g_acc": cell(f(g["test_acc"], 3)),
                        "c_acc": cell(f(c["test_acc"], 3)), "g_fl": cell("%.2e" % g["flops_train"]), "c_fl": cell("%.2e" % c["flops_train"])}
        row["status"] = "끝"
    sv = r["secondary_cheap_vs_rank1"]
    e["verdict"]["result"] = ("(가) " + ("통과" if js["pass"] else "통과하지 못함") + ", (나) " + ("통과" if cj["pass"] else "통과하지 못함"))
    e["verdict"]["detail"] = (f"(가) 18짝 중 게이트 Δppl이 낮은 짝 {js['a_dppl_gate_lower']}/{js['n_pairs']}(한쪽 p {js['a_sign_test_p_one_sided']:.2g}), "
                              f"정확도 차이 평균 {js['b_mean_test_acc_diff']:+.3f}, 문구 비율 {js['c_mean_wording_ratio_gate_rank1'][0]:.2f} 대 {js['c_mean_wording_ratio_gate_rank1'][1]:.2f}. "
                              f"(나) Δppl 차이 평균(싼 − G) {cj['a_mean_dppl_diff_points']:+.2f}점, 정확도 차이 {cj['b_mean_test_acc_diff']:+.3f}, "
                              f"학습 FLOPs 중앙값 비 {cj['c_ratio']:.3f}. 보조: 싼 게이트 대 rank-1 Δppl 낮은 과제 {sv['a_dppl_lower']}/{len(sv['tasks'])}. "
                              f"빠진 입력 {len(r.get('missing_inputs') or [])}개.")
    e["verdict"]["src"] = SRC
    e["pending"] = []
    if a.dry_run:
        print(e["verdict"]["result"], e["verdict"]["detail"])
        return
    old = json.load(open(F))
    if old != e:
        json.dump(e, open(F, "w"), ensure_ascii=False, indent=1)
        print("changed mech_gate2.json:", e["verdict"]["result"])
    else:
        print("no change")


if __name__ == "__main__":
    main()
