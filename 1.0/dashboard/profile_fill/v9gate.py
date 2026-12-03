#!/usr/bin/env python3
"""v9 · v9lmkl · v9gate 행동 편집 표를 cs103 실행 파일에서 만든다. 표준 라이브러리만 쓴다.

penguin의 repo에서 돌린다:
    python3 1.0/dashboard/profile_fill/v9gate.py --dry-run   # 만든 표의 요약만 찍는다
    python3 1.0/dashboard/profile_fill/v9gate.py             # experiments/range_v9gate.json, range_lmkl.json의 표 0을 다시 쓴다

읽는 것(cs103은 읽기만 한다, 1.0/runs):
  1.1_RS_{v9,v9lmkl,v9gate}_<과제> 세션 result.json: test_reward, edits[-1].strength_k, cost(target_flops 등), tool_calls
  1.1_GENEVAL_{lmkl,lmkl13a,lmkl13b,v9gate,v9gate13}: result.json(끝난 것) 또는 summary_partial.json(도는 것)의
    sessions[*].ppl_pct_vs_base·mmlu_points_vs_base(case = 과제:에피소드:시드)와 base(ppl, MMLU 맞힌 수)
판정 규칙은 계획 §12-04 04:1x(6짝)와 §12-04 05:1x(19짝 보조)를 그대로 셈한다. 원래 퍼플렉서티가 19.02406484812612,
MMLU가 302/500이 아니거나 v9gate 세션이 ok가 아니면 판정 칸은 '판정하지 않음'이다.
"""
import argparse, json, os, subprocess, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
PD = os.path.join(REPO, "1.0/dashboard/profile_data/experiments")
N_GEMMA = 3880263168
BASE_PPL, BASE_MMLU = 19.02406484812612, 302

FAM = {"ikw": ("ifeval_keywords_existence", "핵심어 넣기"), "itl": ("ifeval_title", "제목 달기"),
       "inc": ("ifeval_no_comma", "쉼표 없이"), "ocr": ("output_code_remapping", "출력 코드 바꾸기"),
       "tp": ("terminology_preference", "용어 선호"), "drl": ("default_response_language", "기본 응답 언어"),
       "fu": ("factual_update", "사실 갱신"), "iec": ("ifeval_end_checker", "끝맺음 문구"),
       "iqt": ("ifeval_quotation", "따옴표로 감싸기"), "ide": ("ifeval_response_language_de", "독일어로 답하기")}
PRIMARY = [("ikw", 6, 100), ("ikw", 7, 101), ("itl", 6, 100), ("itl", 7, 101), ("inc", 6, 100), ("inc", 7, 101)]
EXT = [("ocr", 15, 100), ("ocr", 12, 101), ("tp", 8, 100), ("tp", 0, 101), ("drl", 12, 100), ("drl", 6, 101),
       ("fu", 0, 100), ("iec", 6, 100), ("iec", 7, 101), ("iqt", 6, 100), ("iqt", 7, 101), ("ide", 6, 100), ("ide", 7, 101)]
ARMS = {"v9": "v9_auto", "v9lmkl": "v9_lmkl_auto", "v9gate": "v9_gate_auto"}
GE_OF = {("v9", "p"): "1.1_GENEVAL_lmkl", ("v9lmkl", "p"): "1.1_GENEVAL_lmkl", ("v9gate", "p"): "1.1_GENEVAL_v9gate",
         ("v9", "e"): "1.1_GENEVAL_lmkl13a", ("v9lmkl", "e"): "1.1_GENEVAL_lmkl13b", ("v9gate", "e"): "1.1_GENEVAL_v9gate13"}

COLLECT = r'''
import json, glob, os
T = %s
GE = %s
out = {"rs": {}, "ge": {}}
for pre in ("v9", "v9lmkl", "v9gate"):
    for t in T:
        r = "1.1_RS_%%s_%%s" %% (pre, t)
        try: st = json.load(open(r + "/status.json")).get("state")
        except Exception: st = None
        ss = []
        for f in sorted(glob.glob(r + "/sessions/*/result.json")):
            try: d = json.load(open(f))
            except Exception: continue
            e = d.get("edits") or []
            c = d.get("cost") or {}
            tool = sum(int(x.get("target_tokens") or 0) for x in (d.get("tool_calls") or []) if isinstance(x, dict))
            ss.append({"task": d.get("task"), "ep": d.get("episode"), "seed": d.get("seed"), "status": d.get("status"),
                       "arm": d.get("arm"), "test": d.get("test_reward"), "k": e[-1].get("strength_k") if e else None,
                       "tf": c.get("target_flops"), "tin": c.get("target_tokens_in"), "tout": c.get("target_tokens_out"),
                       "tool": tool, "gpu_h": c.get("gpu_hours_target"), "sid": os.path.basename(os.path.dirname(f))})
        out["rs"][r] = {"state": st, "sessions": ss}
for r in GE:
    try: st = json.load(open(r + "/status.json")).get("state")
    except Exception: st = None
    p = r + "/result.json" if os.path.exists(r + "/result.json") else r + "/summary_partial.json"
    try: d = json.load(open(p))
    except Exception: d = None
    if not isinstance(d, dict):
        out["ge"][r] = {"state": st}
        continue
    out["ge"][r] = {"state": st, "final": p.endswith("result.json"), "complete": d.get("complete"), "base": d.get("base"),
                    "warnings": d.get("warnings") or [],
                    "sessions": [{k: x.get(k) for k in ("run_id", "session_id", "arm", "case", "status",
                                                        "mmlu_points_vs_base", "ppl_pct_vs_base")}
                                 for x in d.get("sessions") or []]}
print(json.dumps(out))
'''


def collect():
    ge = sorted(set(GE_OF.values()))
    code = COLLECT % (json.dumps(list(FAM)), json.dumps(ge))
    p = subprocess.run(["timeout", "120", "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "cs103",
                        "cd /data/daehan/Flexible_WSP/1.0/runs && python3 -"], input=code, capture_output=True, text=True)
    if p.returncode != 0 or not p.stdout.strip():
        raise SystemExit(f"cs103 read failed (rc {p.returncode}): {p.stderr.strip()[-300:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def fmt(x, d=3, sign=False):
    if x is None:
        return None
    return (("{:+.%df}" if sign else "{:.%df}") % d).format(x)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


class Data:
    def __init__(self, raw):
        self.raw = raw

    def rs(self, pre, t, ep, seed):
        run = f"1.1_RS_{pre}_{t}"
        r = self.raw["rs"].get(run) or {}
        for s in r.get("sessions") or []:
            if s["task"] == FAM[t][0] and s["ep"] == ep and s["seed"] == seed and s["arm"] == ARMS[pre]:
                return run, r.get("state"), s
        return run, r.get("state"), None

    def ge(self, pre, part, t, ep, seed):
        g = GE_OF[(pre, part)]
        r = self.raw["ge"].get(g) or {}
        case = f"{FAM[t][0]}:{ep}:{seed}"
        for s in r.get("sessions") or []:
            if s.get("run_id") == f"1.1_RS_{pre}_{t}" and s.get("case") == case:
                return g, r, s
        return g, r, None

    def base_ok(self, g):
        r = self.raw["ge"].get(g) or {}
        b = r.get("base") or {}
        return (r.get("final") and b.get("ppl") is not None and abs(b["ppl"] - BASE_PPL) < 1e-9
                and b.get("mmlu_n_correct") == BASE_MMLU)


def missing(state, what):
    if state == "running":
        return {"v": "도는 중", "note": what}
    if state in ("failed", "killed"):
        return {"v": "실패", "note": what}
    return {"v": "아직 없음", "note": what}


def test_cell(D, pre, t, ep, seed):
    run, st, s = D.rs(pre, t, ep, seed)
    if s is None or s.get("test") is None:
        return missing(st, f"{run} 세션이 아직 없다"), None
    return {"v": fmt(s["test"]), "src": f"cs103 1.0/runs/{run}/sessions/{s['sid']}/result.json test_reward"}, s["test"]


def ge_cell(D, pre, part, t, ep, seed, key, d=2):
    g, r, s = D.ge(pre, part, t, ep, seed)
    if s is None or s.get(key) is None:
        st = r.get("state")
        return missing(st, f"{g} 아직 없음" + ("" if r else " (실행 전)")), None
    note = "" if r.get("final") else "도는 중인 실행의 부분 요약"
    if s.get("status") not in ("ok",):
        note = (note + "; " if note else "") + f"세션 상태 {s.get('status')}"
    c = {"v": fmt(s[key], d, True), "src": f"cs103 1.0/runs/{g}/{'result' if r.get('final') else 'summary_partial'}.json sessions"}
    if note:
        c["note"] = note
    return c, s[key]


def pair_rows(D, pairs, part, lmkl_only=False):
    rows, vals = [], []
    for t, ep, seed in pairs:
        cells, v = {}, {}
        for pre, col in (("v9", "v9"), ("v9lmkl", "lmkl"), ("v9gate", "gate")):
            cells[col + "_test"], v[col + "_test"] = test_cell(D, pre, t, ep, seed)
            cells[col + "_ppl"], v[col + "_ppl"] = ge_cell(D, pre, part, t, ep, seed, "ppl_pct_vs_base")
            cells[col + "_mmlu"], v[col + "_mmlu"] = ge_cell(D, pre, part, t, ep, seed, "mmlu_points_vs_base")
        _, _, sg = D.rs("v9gate", t, ep, seed)
        _, _, sl = D.rs("v9lmkl", t, ep, seed)
        cells["gate_k"] = {"v": str(sg["k"]), "src": "세션 result.json edits[-1].strength_k"} if sg and sg.get("k") is not None else missing(None, "v9gate 세션 전")
        cells["lmkl_k"] = {"v": str(sl["k"]), "src": "세션 result.json edits[-1].strength_k"} if sl and sl.get("k") is not None else missing(None, "v9lmkl 세션 전")
        cells["flops"] = {"v": None}
        done = all(x is not None for x in v.values())
        rows.append({"tag": "ours", "name": f"{FAM[t][1]} 에피소드 {ep} (시드 {seed})",
                     "desc": "같은 에피소드·시드의 v9_auto, v9_lmkl_auto, v9_gate_auto를 짝지음",
                     "gpu": "RTX PRO 6000", "runs": [f"1.1_RS_v9_{t}", f"1.1_RS_v9lmkl_{t}", f"1.1_RS_v9gate_{t}",
                                                     GE_OF[("v9", part)], GE_OF[("v9lmkl", part)], GE_OF[("v9gate", part)]],
                     "n": "에피소드 1", "status": "끝" if done else "아직 없음", "basis_diff": None,
                     "flops_ref": {"runs": [f"1.1_RS_v9gate_{t}"], "arm": "v9_gate_auto", "agg": "per_edit_mean",
                                   "note": "v9gate 편집 만들기 FLOPs(그 실행 세션 평균)"},
                     "cells": cells})
        vals.append(v)
    return rows, vals


def summary(vals, label, part):
    def m(k):
        xs = [v[k] for v in vals]
        return mean(xs) if all(x is not None for x in xs) else None
    cells = {}
    for col in ("v9", "lmkl", "gate"):
        for k, d, sg in (("_test", 3, False), ("_ppl", 2, True), ("_mmlu", 2, True)):
            x = m(col + k)
            cells[col + k] = {"v": fmt(x, d, sg), "note": f"{len(vals)}짝 평균"} if x is not None else {"v": "아직 없음", "note": "모든 짝이 차야 셈한다"}
    cells["gate_k"] = {"v": "—"}
    cells["lmkl_k"] = {"v": "—"}
    cells["flops"] = {"v": "—"}
    return {"tag": "ours", "name": f"평균 ({label})", "desc": "", "gpu": "RTX PRO 6000", "runs": [], "n": f"{len(vals)}짝",
            "status": "끝" if all(c["v"] != "아직 없음" for c in cells.values()) else "아직 없음", "basis_diff": None,
            "cells": cells}


def judge(D, vals, part, gate_runs):
    """계획 §04:1x / §05:1x: (1) v9gate 평균 Δppl% ≤ v9 평균의 절반, (2) 시험 점수 차이 평균(v9gate − v9) ≥ −0.05"""
    ges = sorted({GE_OF[("v9", "p")], GE_OF[("v9gate", "p")]} | ({GE_OF[("v9", "e")], GE_OF[("v9gate", "e")]} if part == "e" else set()))
    if any(v[k] is None for v in vals for k in ("v9_ppl", "gate_ppl", "v9_test", "gate_test")):
        return "아직 없음", "모든 짝의 v9·v9gate 값이 아직 없다"
    bad = [g for g in ges if not D.base_ok(g)]
    if bad:
        return "판정하지 않음", f"원래 퍼플렉서티·MMLU가 등록 값과 다르거나 실행이 끝나지 않음: {bad}"
    gs = [s for g in ges for s in (D.raw["ge"][g].get("sessions") or []) if str(s.get("run_id", "")).startswith("1.1_RS_v9gate_")]
    if any(s.get("status") != "ok" for s in gs):
        return "판정하지 않음", "v9gate 세션 중 ok가 아닌 것이 있다"
    v9m, gm = mean([v["v9_ppl"] for v in vals]), mean([v["gate_ppl"] for v in vals])
    dt = mean([v["gate_test"] - v["v9_test"] for v in vals])
    c1 = v9m > 0 and gm <= 0.5 * v9m
    c2 = dt >= -0.05
    det = (f"평균 Δppl% v9 {v9m:+.2f} → v9gate {gm:+.2f} (절반 {0.5 * v9m:+.2f}, {'만족' if c1 else '못 미침'}); "
           f"시험 점수 차이 평균 {dt:+.3f} ({'만족' if c2 else '못 미침'})")
    if v9m <= 0:
        return "판단할 수 없음", det + "; v9 평균이 0 이하"
    return ("통과" if c1 and c2 else "통과하지 못함"), det


def cost_table(D):
    rows = []
    for pre in ("v9", "v9lmkl", "v9gate"):
        ss = [D.rs(pre, t, ep, sd)[2] for t, ep, sd in PRIMARY + EXT]
        ss = [s for s in ss if s]
        tool = mean([s["tool"] for s in ss])
        tf = mean([s["tf"] for s in ss])
        gh = mean([s["gpu_h"] for s in ss])
        rows.append({"tag": "ours", "name": ARMS[pre], "desc": "", "gpu": "RTX PRO 6000",
                     "runs": [f"1.1_RS_{pre}_*"], "n": f"세션 {len(ss)}/19", "status": "끝" if len(ss) == 19 else "아직 없음",
                     "basis_diff": None, "flops_ref": {"runs": [f"1.1_RS_{pre}_{t}" for t in FAM], "arm": ARMS[pre], "agg": "per_edit_mean",
                                                       "note": "편집 만들기 FLOPs, 세션 평균"},
                     "cells": {"flops": {"v": None},
                               "tf": {"v": "%.2e" % tf if tf else "아직 없음", "note": "cost.target_flops = 2N × (target 토큰 in + out), N = 3,880,263,168. 만들기·dev·시험 채점을 모두 포함"},
                               "tool": {"v": "{:,.0f}".format(tool) if tool else "아직 없음", "note": "tool_calls[*].target_tokens 합(만들기)"},
                               "gpu_h": {"v": "%.3f" % gh if gh else "아직 없음", "note": "보조"}}})
    return {"title": "비용 (세션 평균, 19짝 중 있는 세션)", "caption": "같게 둔 것: 대상 모델, 짝, 200걸음, 세기 후보. 다르게 둔 것: 손실 항(일반 글 KL / 게이트 벌점). FLOPs 열은 flops.json의 만들기 FLOPs다.",
            "columns": [{"key": "flops", "label": "만들기 FLOPs", "sub": "flops.json, 세션 평균"},
                        {"key": "tf", "label": "세션 전체 FLOPs", "sub": "2N 셈, 평균"},
                        {"key": "tool", "label": "만들기 토큰", "sub": "평균"},
                        {"key": "gpu_h", "label": "GPU-시간", "sub": "보조, 평균"}],
            "groups": [{"label": "팔", "rows": rows}]}


COLS = [{"key": "v9_test", "label": "v9 시험 점수"}, {"key": "lmkl_test", "label": "v9lmkl 시험 점수"},
        {"key": "gate_test", "label": "v9gate 시험 점수"},
        {"key": "v9_ppl", "label": "v9 Δppl%", "sub": "WikiText-103 test 49창, cs103"},
        {"key": "lmkl_ppl", "label": "v9lmkl Δppl%"}, {"key": "gate_ppl", "label": "v9gate Δppl%"},
        {"key": "v9_mmlu", "label": "v9 MMLU", "sub": "점, 500문항"}, {"key": "lmkl_mmlu", "label": "v9lmkl MMLU"},
        {"key": "gate_mmlu", "label": "v9gate MMLU"}, {"key": "lmkl_k", "label": "v9lmkl 고른 k"},
        {"key": "gate_k", "label": "v9gate 고른 k"}, {"key": "flops", "label": "v9gate 만들기 FLOPs", "sub": "flops.json"}]


def build(D):
    prow, pv = pair_rows(D, PRIMARY, "p")
    erow, ev = pair_rows(D, EXT, "e")
    r1, d1 = judge(D, pv, "p", None)
    r2, d2 = judge(D, pv + ev, "e", None)
    t0 = {"title": "1차 6짝 (주 판정)", "caption": "같게 둔 것: 에피소드·시드·교사 답·200걸음·세기 후보·평가 기계(cs103 RTX PRO 6000)·일반 능력 도구. 다르게 둔 것: 손실 항(v9 없음 / 일반 글 KL / 게이트 + 게이트 벌점). v9와 v9lmkl의 Δppl·MMLU는 1.1_GENEVAL_lmkl(geneval_c051d5d), v9gate는 1.1_GENEVAL_v9gate(geneval9g_f96da4c)에서 잰다. 두 실행 모두 원래 퍼플렉서티 19.02406484812612, MMLU 302/500을 확인한다.",
          "columns": COLS, "groups": [{"label": "1차 6짝 (RTX PRO 6000)", "rows": prow + [summary(pv, "6짝", "p")]}]}
    t1 = {"title": "넓힌 13짝 (보조 판정은 6 + 13 = 19짝)", "caption": "같게 둔 것은 위와 같다. v9는 1.1_GENEVAL_lmkl13a, v9lmkl은 …13b, v9gate는 1.1_GENEVAL_v9gate13에서 잰다(계획 §12-04 05:1x).",
          "columns": COLS, "groups": [{"label": "넓힌 13짝 (RTX PRO 6000)", "rows": erow + [summary(ev, "13짝", "e"), summary(pv + ev, "19짝", "e")]}]}
    exp = {"id": "range_v9gate", "version": "1.1-v9gate", "title": "v9gate: Gemma v9 행동 편집에 게이트 rank-1 (방법 G 옮김)", "tab": "v9gate", "order": 75,
           "question": "Qwen 6과제에서 통과한 방법 G(층마다 쓰기를 g(x) = σ(kᵀx + b)로 조건부로 만들고 일반 글에서 g를 낮추는 벌점)를 Gemma 3 4B의 v9 행동 편집에 옮기면, 규칙 점수를 지키면서 일반 글 퍼플렉서티 손상이 v9의 절반 이하로 주는가. 같은 비용의 일반 글 KL(v9lmkl)과 견준다.",
           "example": "핵심어 넣기 에피소드 6의 v9 편집은 퍼플렉서티를 +62.85% 올렸고 v9lmkl은 −0.36%였다(같은 cs103 실행). 시험 실행에서 v9gate는 시험 점수 0.648, 일반 글 게이트 평균이 0.50에서 0.021로 내려갔다.",
           "same": ["대상 모델 gemma-3-4b-it bf16", "v9_auto(code/v9_e8ef3e7)의 교사 답·통제 질문·음성 예·200걸음·학습률·세기 후보와 고르는 규칙·시드",
                    "일반 글: WikiText-103 train 64조각 × 128토큰, 걸음마다 4조각(v9lmkl과 같은 난수열·같은 비용)",
                    "일반 능력: 1.0/tools/general_eval.py, MMLU 500문항 5-shot 시드 0, WikiText-103 test 49창 × 1,024토큰, cs103"],
           "varied": ["v9gate: 층마다 down_proj 쓰기를 g_l(x)·u vᵀx로, 손실에 λ_g = 1.0 × (일반 글 자리의 g 평균)", "v9lmkl: 손실에 λ = 1.0 × KL(원래 ‖ 편집)"],
           "metric_notes": "판정 (1) v9gate의 평균 Δppl%가 같은 짝 v9 평균의 절반 이하, (2) 시험 점수 차이 평균(v9gate − v9) ≥ −0.05. 6짝이 주 판정, 19짝은 보조 판정.",
           "basis_warnings": ["v9·v9lmkl과 v9gate의 일반 능력은 다른 실행(코드 판 geneval_c051d5d 대 geneval9g_f96da4c)에서 잰다. 원래 퍼플렉서티와 MMLU 맞힌 수가 같을 때만 한 차이에 넣는다.",
                              "게이트는 u에 곱한 세기 2^k와 맞바뀔 수 있다(고른 k 열).", "규제 글과 퍼플렉서티 글이 같은 WikiText 영역이다."],
           "tables": [t0, t1, cost_table(D)], "charts": [],
           "verdict": {"registered": "계획 §12-04 04:1x 사전 등록(결과 0개), 문 §04:5x; 넓히기 §12-04 05:1x",
                       "rule": "6짝에서 (1) v9gate 평균 Δppl% ≤ v9 평균의 절반, (2) 시험 점수 차이 평균 ≥ −0.05이면 '게이트가 Gemma 행동 편집에서도 언어 분포 손상을 줄이면서 규칙을 지킨다'. 19짝 보조 판정도 같은 꼴.",
                       "result": r1, "detail": f"6짝: {d1}. 19짝(보조): {r2} — {d2}",
                       "src": "cs103 1.0/runs/1.1_GENEVAL_{lmkl,lmkl13a,lmkl13b,v9gate,v9gate13}, 1.1_RS_{v9,v9lmkl,v9gate}_*"},
           "pending": [{"run": "1.1_GENEVAL_v9gate, 1.1_GENEVAL_v9gate13, 1.1_GENEVAL_lmkl13a·b", "fills": "표 0·1의 Δppl%·MMLU 칸", "how": "1.0/dashboard/profile_fill/v9gate.py (게시할 때마다 돈다)"}],
           "src": ["계획 §12-04 04:1x", "계획 §12-04 04:5x", "계획 §12-04 05:1x"]}
    return exp, (prow, erow, pv, ev)


def lmkl_rows(D):
    """range_lmkl.json 표 0의 1차 6짝·늘림 13짝 행을 같은 자료에서 다시 만든다(v9 대 v9lmkl, 칸 이름은 그 파일 것)."""
    out = []
    for pairs, part in ((PRIMARY, "p"), (EXT, "e")):
        rows = []
        for t, ep, seed in pairs:
            c = {}
            c["v9_test"], _ = test_cell(D, "v9", t, ep, seed)
            c["new_test"], _ = test_cell(D, "v9lmkl", t, ep, seed)
            c["v9_ppl_cs"], _ = ge_cell(D, "v9", part, t, ep, seed, "ppl_pct_vs_base")
            c["new_ppl_cs"], _ = ge_cell(D, "v9lmkl", part, t, ep, seed, "ppl_pct_vs_base")
            c["new_mmlu_cs"], _ = ge_cell(D, "v9lmkl", part, t, ep, seed, "mmlu_points_vs_base")
            _, _, sl = D.rs("v9lmkl", t, ep, seed)
            c["k"] = {"v": str(sl["k"]), "src": "세션 result.json edits[-1].strength_k"} if sl and sl.get("k") is not None else missing(None, "세션 전")
            c["flops"] = {"v": None}
            done = all(x.get("v") not in ("아직 없음", "도는 중", "실패") for k, x in c.items() if k != "flops")
            rows.append({"tag": "ours", "name": f"{FAM[t][1]} 에피소드 {ep} (시드 {seed})",
                         "desc": "같은 에피소드·시드의 기존 v9_auto와 새 팔 v9_lmkl_auto를 짝지음" + ("" if part == "p" else " (넓힘, 보조)"),
                         "gpu": "RTX PRO 6000", "runs": [f"1.1_RS_v9_{t}", f"1.1_RS_v9lmkl_{t}", GE_OF[("v9", part)], GE_OF[("v9lmkl", part)]],
                         "n": "에피소드 1", "status": "끝" if done else "아직 없음", "basis_diff": None,
                         "flops_ref": {"runs": [f"1.1_RS_v9lmkl_{t}"], "arm": "v9_lmkl_auto", "agg": "per_edit_mean", "note": "v9lmkl 편집 만들기 FLOPs(그 실행 세션 평균)"},
                         "cells": c})
        out.append(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--raw", help="cs103 대신 이 JSON 파일을 읽는다(시험용)")
    a = ap.parse_args()
    raw = json.load(open(a.raw)) if a.raw else collect()
    D = Data(raw)
    exp, (prow, erow, pv, ev) = build(D)
    lp, le = lmkl_rows(D)
    if a.dry_run:
        print(exp["verdict"]["result"], "|", exp["verdict"]["detail"])
        for r in prow + erow:
            print(r["name"], {k: c.get("v") for k, c in r["cells"].items() if k != "flops"})
        return
    changed = []
    f1 = os.path.join(PD, "range_v9gate.json")
    old = json.load(open(f1)) if os.path.exists(f1) else None
    if old != exp:
        json.dump(exp, open(f1, "w"), ensure_ascii=False, indent=1)
        changed.append(f1)
    f2 = os.path.join(PD, "range_lmkl.json")
    L = json.load(open(f2))
    g = L["tables"][0]["groups"]
    new = [dict(g[0], rows=lp), dict(g[1], label="늘림 13짝 (보조, 1.1_GENEVAL_lmkl13a·b)", rows=le)] + g[2:]
    if new != g:
        L["tables"][0]["groups"] = new
        L["tables"][0]["caption"] = ("같게 둔 것: 에피소드·시드·교사 답·학습 설정·평가 기계(cs103). 다르게 둔 것: 일반 글 KL 항. "
                                     "1차 6짝은 1.1_GENEVAL_lmkl, 늘림 13짝은 1.1_GENEVAL_lmkl13a(v9)·13b(v9lmkl)에서 잰다. "
                                     "칸은 1.0/dashboard/profile_fill/v9gate.py가 채운다.")
        json.dump(L, open(f2, "w"), ensure_ascii=False, indent=1)
        changed.append(f2)
    print(f"{exp['verdict']['result']} | changed: {[os.path.basename(x) for x in changed]}")


if __name__ == "__main__":
    main()
