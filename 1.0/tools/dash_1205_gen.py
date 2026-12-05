#!/usr/bin/env python3
"""Dashboard tabs for the 12-04 night / 12-05 work (GSCALE final, stacking fixes, RegMean anchor and its follow-ups A-D).

Writes 1.0/dashboard/profile_data/experiments/merge_{gscale,gsfix,gsleak,anchor,anchor_lora,anchor_ood,anchor_grid,
anchor_exp,anchor_fmt}.json from the readers' JSON output. Every number comes from a reader run on cs103 (read only) or from
profile_data/flops.json; nothing is typed in except a few values that only the records hold (marked with their section).

    D=<dir>; R=/data/daehan/Flexible_WSP/1.0/runs
    ssh cs103 "cd $R && python3 -" < 1.0/tools/gscale_read.py > $D/gscale.out
    ssh cs103 "cd $R && python3 -" < 1.1/variants/1.1-gscalefix/1.0/ops/gscalefix_read.py > $D/gsfix.out
    for m in "" --grid --exp --awf; do ssh cs103 "cd $R && python3 - $m" \
        < 1.1/variants/1.1-rmanchor/1.0/ops/rmanchor_read.py > $D/rma_${m#--}.out; done   # "" -> rma_.out, rename rma_default.out
    $D/sess.json: {run: {"sessions": {arm: [entry, ...]}, "gpu_hours": h}} for 1.1_GSCALE_* (result.json "sessions")
    $D/ood_fmt.json: {"<bundle>|<awc|aw|awf>|<l0|pri>": measure.chat.by_target.{format,content}} from
        1.1_RMAOOD_*/sessions/*/ood_eval.json
    python3 1.0/tools/dash_1205_gen.py $D
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "1.0" / "dashboard" / "profile_data" / "experiments"
N_LM = 3880263168
GPU = "RTX PRO 6000"
D = Path(sys.argv[1])


def J(name):
    return json.loads((D / name).read_text())


GS, FX = J("gscale.out"), J("gsfix.out")
RD, RG, RE, RF = J("rma_default.out"), J("rma_grid.out"), J("rma_exp.out"), J("rma_awf.out")
SESS, FMT = J("sess.json"), J("ood_fmt.json")
FL = json.loads((REPO / "1.0/dashboard/profile_data/flops.json").read_text())["by_session"]

SRC_GS = "1.0/tools/gscale_read.py (cs103 1.0/runs/1.1_GSCALE_*/result.json) · 이어쓰기 §12-05 09:36"
SRC_FX = "1.1/variants/1.1-gscalefix/1.0/ops/gscalefix_read.py · 쌓기 고침 계획 §12-05 04:02·05:06·09:36"
SRC_RA = "1.1/variants/1.1-rmanchor/1.0/ops/rmanchor_read.py · 앵커 계획 §12-05 05:46·09:35"
SRC_RG = "rmanchor_read.py --grid · 앵커 계획 §12-05 11:42"
SRC_RE = "rmanchor_read.py --exp · 앵커 계획 §12-05 11:20"
SRC_RF = "rmanchor_read.py --awf · 앵커 계획 §12-05 11:43"
KLNOTE = "E에서 바로잡음: 이 견줌은 위키 ppl 변화의 크기로 잰 것이다. LoRA-RegMean의 ppl은 내려가고 rank-1은 올라가서 같은 잣대가 아니다. 방향이 없는 잣대(원래 모델 대비 KL, '앵커 E: LoRA 위키 밖' 탭)로 재면 LoRA-RegMean은 위키·코드·수학에서 앵커 건 rank-1만큼 순하거나 더 순하고, 앵커는 LoRA의 KL도 줄인다(λ0에 따라 네 종류 글 모두에서 한 번도 오르지 않음). F에서 rank-1 쪽도 λ0마다 KL을 재니, (위키 KL, 쌓은 점수) 평면에서 LoRA 점 16개는 하나도 rank-1 점에 지배당하지 않고 rank-1 점 28개 중 20개가 LoRA 점에 지배당한다('앵커 F: rank-1 KL 전부' 탭)."
SRC_P3 = "rmanchor_read.py (P3_off_wiki) · 앵커 계획 §12-05 09:57"
SRC_FMT = "cs103 1.1_RMAOOD_<묶음>_v9regmean_<팔>_<l0|pri>/sessions/*/ood_eval.json measure.chat.by_target"
BUNDLES = ["I_N20", "II_N20", "I_N50", "II_N50"]
NA = "아직 없음"


def f(x, d=3, sign=False):
    if x is None:
        return None
    if d == 2 and x != 0 and abs(x) < 0.005:
        d = 3
    return (f"{{:+.{d}f}}" if sign else f"{{:.{d}f}}").format(x).replace("-", "−")


def e(x):
    if x is None:
        return None
    if x == 0:
        return "0"
    return f"{x:.2e}".replace("e+", "e").replace("e0", "e")


def c(v, src=None, note=None):
    out = {"v": v}
    if src:
        out["src"] = src
    if note:
        out["note"] = note
    return out


def na(why=NA):
    return {"v": why}


def sign(st):
    if not st:
        return None
    p = st.get("p")
    ps = "< 0.001" if p is not None and p < 0.001 else f(p, 3)
    return f"+{st['pos']} / −{st['neg']} / 같음 {st['zero']}, p {ps}"


def pf(b):
    return "통과" if b else "실패"


def row(tag, name, cells, runs=(), n="", status="끝", desc="", basis_diff=None):
    return {"tag": tag, "name": name, "desc": desc, "gpu": GPU, "runs": list(runs), "n": n, "status": status,
            "basis_diff": basis_diff, "cells": cells}


def save(obj):
    p = OUT / f"{obj['id']}.json"
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p.relative_to(REPO))


def make_sum(run, arm):
    """sum of the 'make' FLOPs of the bundle's edits (flops.json by_session), n found, n listed"""
    es = ((SESS.get(run) or {}).get("sessions") or {}).get(arm) or []
    vals = [FL[x][2] for x in es if x in FL and FL[x][2] is not None]
    return (sum(vals) if vals else None), len(vals), len(es)


# ======================================================================= 1. GSCALE
ARMS = [("v9", "rank-1 합 (v9)", "ours"), ("v9regmean", "rank-1 RegMean (v9regmean)", "ours"),
        ("v9gatec", "싼 게이트 합, λ = 1 (v9gatec)", "ours"), ("v9gatec_ta", "싼 게이트 쓰기 λ배, λ dev (v9gatec_ta)", "ours"),
        ("lora2", "LoRA 합 (lora2)", "base"), ("lora2ta", "LoRA TA, λ dev (lora2ta)", "base"),
        ("lora2ties", "LoRA TIES, k·λ dev (lora2ties)", "base"), ("lora2rm", "LoRA-RegMean (lora2rm)", "base")]
CHAIN = {"I": [("I_N7", 7), ("I_N20", 20), ("I_N50", 50)], "II": [("II_N6", 6), ("II_N20", 20), ("II_N50", 50)]}
GCOLS = [{"key": "gk", "label": "general_kept", "sub": "일반 질문 답 유지, 높을수록 좋다"},
         {"key": "ret", "label": "유지율", "sub": "쌓은 test ÷ 그 팔의 단독 test (분모가 팔마다 다름)"},
         {"key": "ppl", "label": "위키 Δppl%", "sub": "WikiText-103 test 49창, 부호 있음"},
         {"key": "mmlu", "label": "MMLU 점", "sub": "500문항, 원래 302/500 대비"},
         {"key": "sel", "label": "dev로 고른 설정", "sub": "TA·TIES·λ배 팔만"},
         {"key": "make", "label": "편집 N개 만들기 FLOPs", "sub": "합, flops.json by_session"},
         {"key": "mflops", "label": "합치기 FLOPs", "sub": "RegMean Gram·풀이·우변(기록값)"},
         {"key": "dflops", "label": "dev 고르기 FLOPs", "sub": "2 × 3,880,263,168 × dev 토큰"},
         {"key": "gh", "label": "GPU-시간", "sub": "쌓기 실행, 보조"}]


def gs_table(ch):
    groups = []
    for arm, lbl, tag in ARMS:
        rows = []
        for bun, N in CHAIN[ch]:
            v = GS["curve"][arm][bun]
            run = f"1.1_GSCALE_{bun}_{arm}"
            mo = GS["merge_overhead"][arm][bun]
            mk, nf, nl = make_sum(run, arm)
            dt = mo.get("dev_select_tokens")
            cells = {"gk": c(f(v["general_kept"]), SRC_GS), "ret": c(f(v["retention"]), SRC_GS),
                     "ppl": c(f(v["ppl_pct"], 2, True), SRC_GS), "mmlu": c(f(v["mmlu"], 1, True), SRC_GS),
                     "sel": c(v["sel"] or "—", SRC_GS),
                     "make": c(e(mk), "profile_data/flops.json by_session; 세션 목록 result.json sessions",
                               f"편집 {nf}/{nl}개" if nf != nl else f"편집 {nf}개"),
                     "mflops": c(e(mo["merge_flops"]) if mo["merge_flops"] else "0 (더하기만)", SRC_GS),
                     "dflops": c(e(2 * N_LM * dt) if dt else "0", SRC_GS, f"dev 토큰 {dt:,}" if dt else None),
                     "gh": c(f((SESS.get(run) or {}).get("gpu_hours"), 2), "result.json gpu_hours")}
            rows.append(row(tag, f"{lbl} · N = {N}", cells, [run], f"규칙 {N}"))
        groups.append({"label": lbl, "rows": rows})
    return {"title": f"사슬 {ch}: 팔 여덟 × N 셋",
            "caption": f"같게 둔 것: 묶음의 규칙·순서·test 문항·채점기, 일반 능력 측정, GPU 종류. 다르게 둔 것: 팔(편집 종류와 합치는 법)과 N. "
                       f"유지율은 분모가 팔마다 달라 팔끼리 견주지 않는다(같은 팔의 N에 따른 변화로 읽는다).",
            "columns": GCOLS, "groups": groups}


rj, dj = GS["retention_judge_N50"], GS["distribution_judge_N50"]
gs_ret = {"title": "등록 판정 1(유지, N = 50 두 사슬): 싼 게이트 합 − 각 LoRA 꼴",
          "caption": "사례 81개 = 두 사슬 N=50에서 모든 팔의 단독 > 0인 규칙. d = 유지율(싼 게이트 합) − 유지율(LoRA 꼴). 두 유지율은 분모(자기 단독 점수)가 다르다. 기준: d ≥ +0.05이고 이긴 사례가 많으면 '더 남긴다', ≤ −0.05면 '덜 남긴다'.",
          "columns": [{"key": "n", "label": "사례"}, {"key": "d", "label": "d 평균"}, {"key": "wl", "label": "이김 / 짐"},
                      {"key": "verdict", "label": "판정"}],
          "groups": [{"label": "싼 게이트 합 대", "rows": [
              row("base", lbl, {"n": c(str(rj[a]["n"]), SRC_GS), "d": c(f(rj[a]["mean_d"], 3, True), SRC_GS),
                                 "wl": c(f"{rj[a]['wins']} / {rj[a]['losses']}", SRC_GS), "verdict": c(rj[a]["verdict"], SRC_GS)},
                  [f"1.1_GSCALE_I_N50_{a}", f"1.1_GSCALE_II_N50_{a}"], "두 사슬 N=50")
              for a, lbl, _ in ARMS if a in rj]}]}
gs_dist = {"title": "등록 판정 2(분포, N = 50): 두 사슬 모두 |Δppl|(싼 게이트 합) ≤ 0.5 × |Δppl|(LoRA 꼴)",
           "caption": "위키 |Δppl%|만 보는 판정이다. 무너진 팔끼리도 통과할 수 있어 general_kept를 함께 적는다(판정에는 쓰지 않음).",
           "columns": [{"key": "gI", "label": "사슬 I: 게이트 / LoRA |Δppl%|"}, {"key": "kI", "label": "사슬 I: general_kept 게이트 / LoRA"},
                       {"key": "gII", "label": "사슬 II: 게이트 / LoRA |Δppl%|"}, {"key": "kII", "label": "사슬 II: general_kept 게이트 / LoRA"},
                       {"key": "verdict", "label": "판정"}],
           "groups": [{"label": "싼 게이트 합 대", "rows": []}]}
for a, lbl, _ in ARMS:
    if a not in dj:
        continue
    x = dj[a]["detail"]
    gs_dist["groups"][0]["rows"].append(row("base", lbl, {
        "gI": c(f"{f(x['I_N50']['gate_abs_ppl'], 1)} / {f(x['I_N50']['lora_abs_ppl'], 1)}", SRC_GS),
        "kI": c(f"{f(x['I_N50']['gate_kept'], 2)} / {f(x['I_N50']['lora_kept'], 2)}", SRC_GS),
        "gII": c(f"{f(x['II_N50']['gate_abs_ppl'], 1)} / {f(x['II_N50']['lora_abs_ppl'], 1)}", SRC_GS),
        "kII": c(f"{f(x['II_N50']['gate_kept'], 2)} / {f(x['II_N50']['lora_kept'], 2)}", SRC_GS),
        "verdict": c(dj[a]["verdict"], SRC_GS, "둘 다 무너진 값이라 의미 없음" if a == "lora2" else None)},
        [f"1.1_GSCALE_I_N50_{a}", f"1.1_GSCALE_II_N50_{a}"], "두 사슬 N=50"))

save({"id": "merge_gscale", "version": "1.1-gscale", "order": 10, "tab": "쌓기 7→50",
      "title": "쌓기 스케일업 N = 7·6 → 20 → 50: 팔 여덟, 사슬 둘 (GSCALE, 46줄)",
      "question": "규칙마다 따로 만든 편집을 20개, 50개까지 한 모델에 함께 넣으면, 합치는 법마다 규칙과 일반 능력이 얼마나 남는가. 등록한 기대는 'N = 50에서 싼 게이트 합만 살아남는다'였다.",
      "example": "사슬 I N = 20에서 싼 게이트 합은 위키 ppl이 +1.52 %로 거의 그대로인데, 일반 질문 유지(general_kept)는 0.080, 규칙 유지율은 0.007, MMLU는 −9.0점이다. 같은 묶음의 LoRA-RegMean은 1.000, 0.665, −0.8점이다.",
      "same": ["대상 모델 Gemma 3 4B IT bf16, GPU cs103 RTX PRO 6000(모든 줄의 result.json device 확인)",
               "묶음: 사슬 I = I_N7 ⊂ I_N20 ⊂ I_N50(GSTACK A에서 시작), 사슬 II = II_N6 ⊂ II_N20 ⊂ II_N50(B에서 시작). 두 사슬은 counterfact 사례를 나누지 않는다. 묶음 파일 1.1/prereg/gstack_scale_*.json",
               "규칙마다 그 세션의 test 문항과 채점기. 단독 점수도 같은 실행에서 다시 채점",
               "일반 능력: MMLU 500, WikiText-103 test 49 × 1024 토큰(원래 ppl 19.024), general_kept 문항. 모든 실행 base_check 일치, 오류 0",
               "쌓기 도구 gatestack_53ebc69(--bundle-file)"],
      "varied": ["팔: 편집 종류(v9 rank-1, 싼 게이트 rank-1, LoRA rank 8 같은 자료 2e-4)와 합치는 법(단순 합, TA, TIES, RegMean, 쓰기 λ배)", "N(규칙 수)"],
      "metric_notes": "유지율 = 쌓은 test 점수 ÷ 같은 실행에서 다시 매긴 단독 test 점수(규칙 평균, 1에서 자르지 않음). general_kept = 일반 질문의 답이 원래와 같게 남은 비율. 위키 Δppl% = 편집 전 대비 퍼플렉서티 변화. MMLU 점 = 맞힌 수 변화(500문항 기준 %p). TA·TIES·λ배 팔의 설정은 dev 문항으로만 골랐다.",
      "basis_warnings": [
          "유지율의 분모는 팔마다 자기 편집의 단독 test 점수다(rank-1, 게이트, LoRA가 서로 다름). 같은 열에 있어도 팔끼리 크기를 견주지 않는다. 등록 판정 1도 이 분모 차이를 안은 채 짝지었다.",
          "LoRA 팔의 위키 Δppl은 N이 작을 때 음수(ppl이 내려감)이고 rank-1 팔은 양수다. 등록 판정 2는 크기 |Δppl|로 견준다.",
          "LoRA 단독 다시 채점은 float16 재로드 때문에 원래 기록과 한 문항 안팎 다를 수 있다(GSCALE 시험 기록). 유지율은 같은 실행의 단독을 분모로 써서 실행 안에서는 일관된다.",
          "FLOPs 세 열은 서로 다른 단계라 더하지 않았다. 편집 만들기 = 그 묶음 편집 세션들의 make(2N × 토큰, 학습 토큰은 4N)의 합. 합치기 = RegMean의 Gram·풀이·우변 기록값이고, RegMean용 답 생성과 입력 포착 forward는 그 실행의 forward에 섞여 있어 이 열에 없다. dev 고르기 = 2 × 3,880,263,168 × dev 토큰.",
          "N = 7·6 줄은 range_gstack 탭(GSTACK3)과 같은 묶음이지만 다른 실행이다."],
      "tables": [gs_table("I"), gs_table("II"), gs_ret, gs_dist],
      "verdict": {"registered": "이어쓰기 §12-04 16:57(결과 0개): N = 50 두 사슬. 유지 = 싼 게이트 합(λ = 1)과 LoRA 네 꼴 각각의 사례별 차이 d, ±0.05. 분포 = 두 사슬 모두 위키 |Δppl%|(싼 게이트 합) ≤ 0.5 × |Δppl%|(LoRA 꼴). 기대: N = 50에서 게이트 합만 살아남는다.",
                  "result": "통과하지 못함",
                  "detail": "유지: LoRA-RegMean 대비 '덜 남긴다'(d −0.596, 1승 49패), LoRA 합·TA·TIES 대비 '차이 없음'(+0.002, −0.023, −0.020; 양쪽 모두 거의 0). 분포: LoRA 합 대비만 '덜 바꿈'(59.5 대 569, 53.6 대 1,182; 둘 다 무너진 값), TA·TIES·RegMean 대비 통과 못 함. 기대는 틀렸다. N = 50까지 일반 질문을 지키는 것은 RegMean 두 팔과 쓰기를 줄인 팔(v9gatec_ta)이고, 규칙까지 남기는 것은 RegMean 두 팔뿐이다. 싼 게이트 합은 N = 20에서 위키 ppl은 그대로인 채 일반 능력이 무너진다.",
                  "src": SRC_GS},
      "src": ["이어쓰기 §12-04 16:57 사전 등록, §12-04 17:14·17:15 묶음 바꿈·재검증, §12-05 02:2x·02:52 중간 기록, §12-05 09:36 최종",
              "1.0/tools/gscale_read.py"]})

# ======================================================================= 2. gscalefix: routed arms + v9gatecn
FXCOLS = [{"key": "gk", "label": "C1 general_kept", "sub": "≥ 0.95"}, {"key": "ppl", "label": "C2 위키 Δppl%", "sub": "|·| ≤ 2"},
          {"key": "ret", "label": "유지율", "sub": "분모 = 그 팔의 단독"}, {"key": "mmlu", "label": "MMLU 점", "sub": "판정에 안 씀"},
          {"key": "c3", "label": "C3 lora2rm과 유지율 짝 차이", "sub": "평균 ≥ −0.05, (짝 수)"},
          {"key": "sgn", "label": "C3 부호 검정", "sub": "+ / − / 0, p"},
          {"key": "aux", "label": "보조: 쌓은 점수 짝 차이", "sub": "분모 없음, 판정 아님"},
          {"key": "sel", "label": "dev로 고른 설정"}, {"key": "pass", "label": "판정(이 묶음)"},
          {"key": "dflops", "label": "dev 고르기 FLOPs", "sub": "2N × dev 토큰"},
          {"key": "fwd", "label": "실행 forward FLOPs", "sub": "평가 포함, 2N × 토큰"}, {"key": "gh", "label": "GPU-시간", "sub": "보조"}]
FXARMS = [("v9gatec_thr", "싼 게이트 + 사후 문턱 (v9gatec_thr)", "ours"), ("v9gatec_topk1", "싼 게이트 + top-1 (v9gatec_topk1)", "ours"),
          ("v9gatec_topk2", "싼 게이트 + top-2 (v9gatec_topk2)", "ours"), ("v9gatecn", "대조 음성 게이트 합 (v9gatecn)", "ours"),
          ("v9gatecn_thr", "대조 음성 게이트 + 사후 문턱 (v9gatecn_thr)", "ours"), ("v9gatecn_topk2", "대조 음성 게이트 + top-2 (v9gatecn_topk2)", "ours")]
NOT_RUN = {"v9gatecn_thr": "돌리지 않음(문을 열기 전 12-05 04:23에 방향이 B로 바뀜)",
           "v9gatecn_topk2": "돌리지 않음(등록 때 'orchestrator가 필요하다고 볼 때만'으로 둠, 열지 않음)"}


def fx_rows(bun):
    rows = []
    V = FX["verdicts"][bun]
    ST = FX["stacking"][bun]
    N = 50 if "N50" in bun else 20
    for arm, lbl, tag in FXARMS:
        if arm.startswith("v9gatecn") and N == 50:
            continue
        v = V.get(arm) or {}
        if v.get("state") == "not run" or arm in NOT_RUN:
            why = NOT_RUN.get(arm, "돌리지 않음")
            cells = {k["key"]: na("돌리지 않음") for k in FXCOLS}
            cells["gk"] = na(why)
            rows.append(row(tag, lbl, cells, [f"1.1_GSCALE_{bun}_{arm}"], f"규칙 {N}", "돌리지 않음"))
            continue
        val = v["values"]
        fl = val.get("flops_lm") or {}
        c3 = v["C3_paired_retention"]
        cells = {"gk": c(f"{f(val['general_kept'])} {pf(v['C1_general_kept'])}", SRC_FX),
                 "ppl": c(f"{f(val['ppl_pct'], 2, True)} {pf(v['C2_wiki'])}", SRC_FX),
                 "ret": c(f(val["retention"]), SRC_FX), "mmlu": c(f(val["mmlu"], 1, True), SRC_FX),
                 "c3": c(f"{f(c3['mean_d'], 3, True)} ({c3['n']}짝) {pf(v['C3_retention_vs_lora2rm'])}", SRC_FX,
                         ("뺀 규칙: " + ", ".join(v["C3_dropped_rules"]["rules"])) if v["C3_dropped_rules"]["rules"] else None),
                 "sgn": c(sign(c3["sign_test"]), SRC_FX),
                 "aux": c(f"{f(v['C3_aux_raw_stacked_test_paired']['mean_d'], 3, True)} ({v['C3_aux_raw_stacked_test_paired']['n']}짝)", SRC_FX),
                 "sel": c(val.get("chosen") or "—", SRC_FX),
                 "pass": c("통과" if v["pass"] else "실패", SRC_FX),
                 "dflops": c(e(fl.get("dev_selection")) if fl.get("dev_selection") else "0 (고르기 없음)", SRC_FX,
                             f"dev 토큰 {fl['dev_tokens']:,}" if fl.get("dev_tokens") else None),
                 "fwd": c(e(fl.get("forward")), SRC_FX), "gh": c(f(val.get("gpu_hours"), 2), SRC_FX)}
        rows.append(row(tag, lbl, cells, [ST[arm]["run"]], f"규칙 {N}",
                        desc="편집이 다름: 채팅 음성 벌점으로 다시 학습한 게이트(21세션 새로 학습)" if arm == "v9gatecn" else ""))
    ref = []
    for arm, lbl, tag in [("v9gatec", "(참고) 싼 게이트 합 (v9gatec)", "ref"), ("v9gatec_ta", "(참고) 싼 게이트 쓰기 λ배 (v9gatec_ta)", "ref"),
                          ("lora2rm", "LoRA-RegMean (lora2rm), C3의 상대(판정 안 함)", "base")]:
        s = ST.get(arm)
        if not s:
            continue
        cells = {k["key"]: {"v": "—"} for k in FXCOLS}
        cells.update({"gk": c(f(s["general_kept"]), SRC_FX), "ppl": c(f(s["ppl_pct"], 2, True), SRC_FX),
                      "ret": c(f(s["retention"]), SRC_FX), "mmlu": c(f(s["mmlu"], 1, True), SRC_FX),
                      "sel": c(s.get("chosen") or "—", SRC_FX)})
        ref.append(row(tag, lbl, cells, [s["run"]], f"규칙 {N}"))
    return [{"label": f"{bun}: 판정하는 팔", "rows": rows}, {"label": f"{bun}: 참고(판정 안 함)", "rows": ref}]


fx_tables = []
for nn, buns in (("N = 20", ["I_N20", "II_N20"]), ("N = 50", ["I_N50", "II_N50"])):
    gr = []
    for b in buns:
        gr += fx_rows(b)
    fx_tables.append({"title": f"등록 판정 C1~C3, {nn}",
                      "caption": "같게 둔 것: 묶음의 규칙·문항·시드, 싼 게이트 편집(GSCALE v9gatec 줄과 edits.npz sha256이 모두 같음), 일반 능력 측정, GPU 종류. 다르게 둔 것: 쌓을 때 게이트 값을 바꾸는 규칙(문턱 t, top-k의 p는 dev로만 고름), v9gatecn은 편집 자체. 유지율의 분모는 팔마다 자기 편집의 단독 test라 C3는 분모가 다른 값을 짝짓는다.",
                      "columns": FXCOLS, "groups": gr})
# per-arm verdict table
VV = FX["verdicts"]
vrows = []
for key, lbl in [("v9gatec_thr@N20", "사후 문턱 @ N=20"), ("v9gatec_thr@N50", "사후 문턱 @ N=50"),
                 ("v9gatec_topk1@N20", "top-1 @ N=20"), ("v9gatec_topk1@N50", "top-1 @ N=50"),
                 ("v9gatec_topk2@N20", "top-2 @ N=20"), ("v9gatec_topk2@N50", "top-2 @ N=50"),
                 ("v9gatecn@N20", "v9gatecn 합 @ N=20"), ("v9gatecn_thr@N20", "v9gatecn + 문턱 @ N=20"),
                 ("v9gatecn_topk2@N20", "v9gatecn + top-2 @ N=20")]:
    v = VV[key]
    arm = key.split("@")[0]
    if not v.get("judged_both_chains"):
        vrows.append(row("ours", lbl, {"res": na(NOT_RUN.get(arm, "돌리지 않음"))}, [], "두 사슬", "돌리지 않음"))
    else:
        vrows.append(row("ours", lbl, {"res": c("두 사슬 통과" if v["pass_both_chains"] else "통과하지 못함", SRC_FX)}, [], "두 사슬"))
fx_tables.append({"title": "팔마다 N에서의 판정(두 사슬 모두 C1·C2·C3를 채워야 통과)", "caption": "결과 전에 등록한 규칙(쌓기 고침 계획 §3, §12-05 03:07 못박음, §03:58 덧붙임)대로 판독기가 낸 값.",
                  "columns": [{"key": "res", "label": "판정"}], "groups": [{"label": "등록한 팔", "rows": vrows}]})
# small N values of v9gatecn (reported, not judged)
sm = []
for b in ("I_N7", "II_N6"):
    for arm, lbl, tag in [("v9gatecn", "v9gatecn 합", "ours"), ("v9gatec", "(참고) 싼 게이트 합", "ref"), ("lora2rm", "LoRA-RegMean", "base")]:
        s = FX["stacking"][b][arm]
        sm.append(row(tag, f"{lbl} · {b}", {"gk": c(f(s["general_kept"]), SRC_FX), "ret": c(f(s["retention"]), SRC_FX),
                                            "ppl": c(f(s["ppl_pct"], 2, True), SRC_FX), "mmlu": c(f(s["mmlu"], 1, True), SRC_FX)},
                      [s["run"]], f"규칙 {7 if b == 'I_N7' else 6}"))
fx_tables.append({"title": "작은 N(7·6)의 v9gatecn 값(판정 안 함)", "caption": "같게 둔 것: 묶음·문항·측정. 다르게 둔 것: 편집(v9gatecn은 대조 음성으로 다시 학습)과 합치는 법. 유지율 분모는 팔마다 다르다.",
                  "columns": [{"key": "gk", "label": "general_kept"}, {"key": "ret", "label": "유지율", "sub": "분모가 팔마다 다름"},
                              {"key": "ppl", "label": "위키 Δppl%"}, {"key": "mmlu", "label": "MMLU 점"}],
                  "groups": [{"label": "I_N7 · II_N6", "rows": sm}]})
# exploratory per-kind table (records only)
KIND = [("I_N20", "counterfact (7)", "0.66", "0.70", "0.83"), ("I_N20", "rfs (6)", "0.13", "0.29", "0.38"),
        ("I_N20", "ocr·tp·fu (3)", "0.81", "0.82", "0.82"), ("I_N20", "IFEval 항상 적용 (4)", "0.04", "0.19", "0.04"),
        ("II_N20", "counterfact (8)", "0.25", "0.36", "0.36"), ("II_N20", "rfs (6)", "0.24", "0.30", "0.32"),
        ("II_N20", "ocr·tp·fu (3)", "0.16", "0.66", "0.66"), ("II_N20", "IFEval 항상 적용 (3)", "0.05", "0.29", "0.04"),
        ("I_N50", "counterfact (37)", "0.59", "0.48", "0.74"), ("I_N50", "rfs (6)", "0.01", "0.28", "0.28"),
        ("I_N50", "ocr·tp·fu (3)", "0.81", "0.82", "0.82"), ("I_N50", "IFEval 항상 적용 (4)", "0.06", "0.18", "0.04")]
SRC_K = "쌓기 고침 계획 §12-05 04:14 탐색(등록 안 함), 실행 result.json 규칙별 쌓은 test 점수"
fx_tables.append({"title": "탐색(등록 안 함): 규칙 종류별 쌓은 test 점수(분모 없음)",
                  "caption": "결과를 본 뒤에 나눈 탐색이다. 같게 둔 것: 묶음, 규칙, 문항. 다르게 둔 것: 편집 종류와 합치는 법. II_N50은 이 표가 쓰일 때 아직 없었다(돌리지 않음이 아니라 기록에 없음).",
                  "columns": [{"key": "t1", "label": "싼 게이트 + top-1"}, {"key": "lrm", "label": "LoRA-RegMean"}, {"key": "rrm", "label": "rank-1 RegMean"}],
                  "groups": [{"label": b, "rows": [row(None, k, {"t1": c(a1, SRC_K), "lrm": c(a2, SRC_K), "rrm": c(a3, SRC_K)},
                                                       [f"1.1_GSCALE_{b}_v9gatec_topk1", f"1.1_GSCALE_{b}_lora2rm", f"1.1_GSCALE_{b}_v9regmean"], k)
                                                   for bb, k, a1, a2, a3 in KIND if bb == b]} for b in ("I_N20", "II_N20", "I_N50")]
                  + [{"label": "II_N50", "rows": [row(None, "모든 종류", {"t1": na("아직 없음(이 탐색에 넣지 않음)"), "lrm": na("아직 없음(이 탐색에 넣지 않음)"),
                                                                       "rrm": na("아직 없음(이 탐색에 넣지 않음)")}, [], "규칙 50", "아직 없음")]}]})

save({"id": "merge_gsfix", "version": "1.1-gscalefix", "order": 10, "tab": "쌓기 고침",
      "title": "쌓기 고침: 학습 없는 사후 절단(문턱·top-1·top-2)과 대조 음성 게이트 v9gatecn (N = 20·50)",
      "question": "N = 20에서 무너진 싼 게이트 합을, 편집을 다시 학습하지 않고 쌓을 때 게이트 값만 잘라서(문턱, top-k) 살릴 수 있는가. 채팅 음성으로 다시 학습한 게이트(v9gatecn)는 단순 합으로도 버티는가. 넘어야 할 상대는 LoRA-RegMean이다.",
      "example": "사후 문턱: g' = max(0, (g − t)/(1 − t)), t는 dev로 {0.1 … 0.5}에서 고른다. top-1: 자리마다 로짓 z_i = k_i·x + b_i가 τ = logit(p)보다 큰 편집 가운데 가장 큰 하나만 쓴다. 저장된 u, v, k, b는 그대로이고 합치기 FLOPs는 0, 드는 것은 dev 고르기뿐이다.",
      "same": ["Gemma 3 4B IT, cs103 RTX PRO 6000", "묶음 I_N20, II_N20, I_N50, II_N50(GSCALE와 같은 파일, 같은 규칙 순서)",
               "싼 게이트 팔의 편집 = GSCALE v9gatec 줄이 읽은 세션(edits.npz sha256 대조, 모두 같음)",
               "test 문항·채점기, MMLU 500, 위키 49 × 1024", "유효 조건: errors 0, base·설치·복원 점검, 단독 test가 기록과 같음"],
      "varied": ["쌓을 때 게이트 값을 바꾸는 규칙(문턱, top-1, top-2)과 그 설정(dev로 고름)",
                 "v9gatecn 팔은 편집 자체(채팅 음성 벌점으로 학습, 핵심 규칙은 기존 1.1_RS_v9gatecn 세션, 나머지 21세션 새로 학습)"],
      "metric_notes": "C1 general_kept ≥ 0.95, C2 |위키 Δppl%| ≤ 2, C3 = 규칙별로 lora2rm과 짝지은 유지율 차이 평균 ≥ −0.05이고 0이 아닌 차이의 양측 부호 검정이 '팔이 낮다'(음수가 많고 p < 0.05)를 보이지 않음. N에서 통과 = 두 사슬 모두 C1~C3. lora2rm 단독 다시 채점이 기록과 한 문항 넘게 다른 규칙은 C3 짝에서 뺀다(03:11 규칙; I 사슬에서 ifeval_keywords_existence:6:100).",
      "basis_warnings": ["C3는 분모가 다른 유지율을 짝짓는다(게이트 rank-1 편집의 단독 대 LoRA 어댑터의 단독). 분모 없는 쌓은 점수의 짝 차이를 보조 열로 함께 적었다.",
                         "v9gatecn 행은 편집이 다르다(다시 학습). 같은 표에 두되 다른 팔과 같은 편집을 다르게 합친 것이 아니다.",
                         "lora2rm의 위키 변화는 음수(−2.1 ~ −9.1 %)라 C2를 스스로 넘지 못하는 기준선이다. 유지율 상대로만 쓴다."],
      "tables": fx_tables,
      "verdict": {"registered": "쌓기 고침 계획 §3(12-05 02:5x, 결과 0개), §12-05 03:07 판정 못박기, §03:58 v9gatecn_thr 덧붙임: C1~C3, N = 20과 N = 50, 두 사슬 모두. 읽는 법(결과 전): 통과하지 못하면 '가르지 못하는 게이트에는 사후 절단이 통하지 않는다'로만 읽는다.",
                  "result": "통과하지 못함",
                  "detail": "세 팔 모두 N = 20, N = 50에서 두 사슬 통과가 아니다. 일반 질문 유지는 돌아오지만(0.95 ~ 1.00, top-2 I는 0.947·0.949로 C1 실패) 규칙 유지율이 LoRA-RegMean에 못 미친다. top-1이 가장 낫다: N = 20 위키 변화 0.01 % 아래, I_N50에서 C3를 채움(+0.012, 42짝) 대신 C2 실패(+4.33 %), II_N50은 C3 실패(−0.241). v9gatecn 합(N = 20)은 general_kept 0.986·0.983으로 지키지만 C2·C3 실패(유지율 0.436·0.127).",
                  "src": SRC_FX},
      "src": ["records/results/2026-12-05_1.1_쌓기_고침_계획.md", "1.1/variants/1.1-gscalefix/1.0/ops/gscalefix_read.py"]})

# ======================================================================= 3. GSLEAK
P = FX["predictions"]
LK = FX["leak"]
lrows = []
for ch, buns in (("I", ["I_N7", "I_N20", "I_N50"]), ("II", ["II_N6", "II_N20", "II_N50"])):
    wn = P["P1_linear_in_N"][ch]["aux_no_verdict"]["write_norm_by_N"]
    per = dict((n, v) for n, v in P["P1_linear_in_N"][ch]["per_edit_by_N"])
    rat = P["P1_linear_in_N"][ch]["aux_no_verdict"]["installed_over_probe_sum_g"]
    for b in buns:
        N = int(b.split("_N")[1])
        w = wn[str(N)]["installed"]
        lv = LK[b]["v9gatec"]
        gk = FX["stacking"][b]["v9gatec"]["general_kept"]
        lrows.append(row("ours", f"싼 게이트 · {b}", {
            "per": c(f(per[N]), SRC_FX), "wcf": c(f(w["chat_format"], 2), SRC_FX), "wcc": c(f(w["chat_content"], 2), SRC_FX),
            "ww": c(f(w["wiki_all"], 2), SRC_FX), "wgf": c(f(w["general_controls_format"], 2), SRC_FX),
            "rat": c(f(rat[b]["chat_format"], 2), SRC_FX), "gk": c(f(gk), SRC_FX),
            "fl": c(e(lv["flops_lm"]["forward"]), SRC_FX)}, [lv["run"]], f"규칙 {N}"))
crows = []
for b in ("I_N7", "II_N6", "I_N20", "II_N20"):
    lv = LK[b].get("v9gatecn")
    if not lv:
        continue
    N = int(b.split("_N")[1])
    w, pr = lv["installed"], lv["probe"]
    gk = (FX["stacking"][b].get("v9gatecn") or {}).get("general_kept")
    crows.append(row("ours", f"v9gatecn · {b}", {
        "per": c(f(pr["chat_format"]["sum_g_over_n"]), SRC_FX), "wcf": c(f(w["chat_format"]["write"], 2), SRC_FX),
        "wcc": c(f(w["chat_content"]["write"], 2), SRC_FX), "ww": c(f(w["wiki_all"]["write"], 2), SRC_FX),
        "wgf": c(f(w["general_controls_format"]["write"], 2), SRC_FX),
        "rat": c(f(lv["installed_over_probe_sum_g"]["chat_format"], 2), SRC_FX), "gk": c(f(gk), SRC_FX),
        "fl": c(e(lv["flops_lm"]["forward"]), SRC_FX)}, [lv["run"]], f"규칙 {N}",
        basis_diff="편집이 다르다(채팅 음성 벌점으로 다시 학습한 게이트). 측정 글과 자리 나눔은 같다."))
for b in ("I_N50", "II_N50"):
    crows.append(row("ours", f"v9gatecn · {b}", {k: na("돌리지 않음(v9gatecn은 N = 20까지만 등록)") for k in
                                                ("per", "wcf", "wcc", "ww", "wgf", "rat", "gk", "fl")}, [], "규칙 50", "돌리지 않음"))
LCOLS = [{"key": "per", "label": "편집 하나당 게이트(P1)", "sub": "채팅 서식 자리, 탐침 상태"},
         {"key": "wcf", "label": "합친 쓰기: 채팅 서식", "sub": "설치 상태, 층 합"},
         {"key": "wcc", "label": "합친 쓰기: 채팅 내용"}, {"key": "ww", "label": "합친 쓰기: 위키"},
         {"key": "wgf", "label": "합친 쓰기: general_kept 문항 서식"},
         {"key": "rat", "label": "설치 ÷ 탐침 게이트 합", "sub": "채팅 서식, 보조"},
         {"key": "gk", "label": "쌓은 general_kept", "sub": "같은 편집의 GSCALE 쌓기 실행"},
         {"key": "fl", "label": "진단 FLOPs", "sub": "2N × 토큰"}]
p2 = P["P2_rule_level"]
p2rows = [row(None, b, {"r": c(f(v["r"], 2, True), SRC_FX), "j": c("판정 묶음", SRC_FX)}, [f"1.1_GSLEAK_{b}_v9gatec"], "규칙별 Spearman")
          for b, v in p2["by_bundle"].items()]
p2rows += [row(None, b, {"r": c(f(v["r"], 2, True) if v["r"] is not None else "정의되지 않음", SRC_FX,
                                  "general_kept가 거의 1이라 상관이 정의되지 않음" if v["r"] is None else None),
                           "j": c("값만(판정에서 뺌)", SRC_FX)}, [f"1.1_GSLEAK_{b}_v9gatec"], "규칙별 Spearman")
           for b, v in p2["reported_not_judged"].items()]
p3 = P["P3_v9gatecn_chat_gate_lower"]
p3rows = [row(None, f"{x['bundle']} · {x['rule']}", {"gc": c(f(x["v9gatec"]), SRC_FX), "gcn": c(f(x["v9gatecn"]), SRC_FX),
                                                     "d": c(f(x["d"], 3, True), SRC_FX)}, [], "편집 하나") for x in p3["pairs"]]
p3rows.append(row(None, "12짝 요약", {"gc": {"v": "—"}, "gcn": {"v": "—"},
                                       "d": c(f"{f(p3['mean_d'], 3, True)}, {sign(p3['sign_test'])}", SRC_FX)}, [], "12짝"))
save({"id": "merge_gsleak", "version": "1.1-gscalefix", "order": 20, "tab": "누수 진단",
      "title": "누수 합 진단(GSLEAK): 쌓은 싼 게이트가 채팅 자리에서 얼마나 열리고 쓰는가 (P1·P2·P3)",
      "question": "싼 게이트 합이 N = 20에서 무너지는 까닭이 '편집마다 채팅에서 조금씩 열린 게이트의 쓰기가 N개 쌓이는 것'인지 직접 잰다. 규칙 단위로도 설명되는지(P2), 대조 음성으로 학습한 게이트는 덜 열리는지(P3)를 본다.",
      "same": ["편집: GSCALE 쌓기 실행과 같은 세션(sha256 대조)", "측정 글: 처음 보는 UltraChat test_sft 8 × 1024, WikiText-103 test 8 × 1024, general_kept 문항(규칙마다 32문항)",
               "Gemma 3 4B IT, cs103 RTX PRO 6000, forward만(학습 없음)"],
      "varied": ["묶음 크기 N", "상태: 설치(쌓은 모델) 대 탐침(원래 모델에서 게이트 값만 계산)", "P3에서는 편집(v9gatec 대 v9gatecn)"],
      "metric_notes": "편집 하나당 게이트 = 채팅 서식 자리에서 Σ_i g_i ÷ N(탐침 상태). 합친 쓰기 = ‖Σ_i scale_i g_i (v_i·x) u_i‖의 자리 평균을 층에 걸쳐 더한 값(xinterf write_norm_layer_sum과 같은 셈). 진단 창은 8창이라 1.1_OOD의 49창 값과 같은 열에 두지 않는다.",
      "basis_warnings": ["v9gatecn 행은 편집이 다르다. 측정은 같다.", "P2의 N7·N6 묶음은 general_kept가 거의 1이라 판정에서 뺐다(값만)."],
      "tables": [{"title": "P1과 쓰기 크기: 사슬·N별", "caption": "같게 둔 것: 측정 글, 자리 나눔, 편집 학습법. 다르게 둔 것: N(와 v9gatecn 행은 편집).",
                  "columns": LCOLS, "groups": [{"label": "싼 게이트(v9gatec)", "rows": lrows}, {"label": "v9gatecn(편집이 다름)", "rows": crows}]},
                 {"title": "P2: 다른 규칙들의 게이트 합(general_kept 문항 서식 자리, 설치 상태)과 그 규칙의 쌓은 general_kept의 Spearman",
                  "caption": "예측: 넷 중 셋 이상에서 음수. 판정 묶음 넷이 모두 있을 때만 판정.", "columns": [{"key": "r", "label": "Spearman"}, {"key": "j", "label": "쓰임"}],
                  "groups": [{"label": "묶음", "rows": p2rows}]},
                 {"title": "P3: 처음 보는 채팅 서식 자리의 편집별 게이트 평균(탐침 상태), 같은 핵심 규칙끼리",
                  "caption": "I_N7과 II_N6의 핵심 규칙 짝. factual_update:0:100은 두 묶음에 같은 세션이라 한 번만 센다(독립 12짝).",
                  "columns": [{"key": "gc", "label": "싼 게이트"}, {"key": "gcn", "label": "v9gatecn"}, {"key": "d", "label": "차이"}],
                  "groups": [{"label": "짝", "rows": p3rows}]}],
      "verdict": {"registered": "쌓기 고침 계획 §3(결과 0개) P1: 탐침 상태 편집 하나당 게이트가 사슬 안 세 N에서 1.5배 안. P2: 판정 묶음 넷(I_N20, II_N20, I_N50, II_N50) 중 셋 이상에서 Spearman 음수(§03:07 못박음). P3: v9gatecn이 v9gatec보다 낮음(부호 검정, 12짝).",
                  "result": "P1·P3 섬, P2 서지 않음",
                  "detail": f"P1: 사슬 I {f(P['P1_linear_in_N']['I']['max_over_min'], 2)}배, 사슬 II {f(P['P1_linear_in_N']['II']['max_over_min'], 2)}배로 선다. 채팅 서식 자리의 합친 쓰기는 N = 7 → 20 → 50에서 10.4 → 45.0 → 58.7(사슬 I)로 커지고 위키 자리의 약 7배다. P2: 음수 {p2['n_negative']} / 4로 서지 않는다(규칙 단위 설명은 맞지 않음). P3: 12짝 모두 낮음, 평균 {f(p3['mean_d'], 3, True)}, p {f(p3['sign_test']['p'], 4)}.",
                  "src": SRC_FX},
      "src": ["records/results/2026-12-05_1.1_쌓기_고침_계획.md §2.1, §12-05 03:29·03:34·09:36"]})

# ======================================================================= 4. RegMean anchor (C1-C4, curves)
LAM = ["0", "1", "3", "10", "30", "100", "300"]
ACOLS = [{"key": "val", "label": "validation Δppl%", "sub": "24창, 주 값 고르기에만 씀"},
         {"key": "ppl", "label": "위키 test Δppl%", "sub": "49창"}, {"key": "raw", "label": "쌓은 test 점수", "sub": "규칙 평균, 분모 없음"},
         {"key": "ret", "label": "유지율", "sub": "분모 = rank-1 단독"}, {"key": "gk", "label": "general_kept"},
         {"key": "mmlu", "label": "MMLU 점"}, {"key": "pri", "label": "주 값"}]


def anchor_curve_table(b):
    groups = []
    for arm, lbl in (("v9regmean_awc", "위키 + 채팅 앵커 (v9regmean_awc)"), ("v9regmean_aw", "위키만 앵커 (v9regmean_aw)")):
        B = RD["by_arm"][arm]["bundles"][b]
        rows = []
        for l in LAM:
            p = B["curve"][l]
            rows.append(row("ours", f"λ0 = {l}" + (" (앵커 없음 = v9regmean)" if l == "0" else ""), {
                "val": c(f(p.get("val_ppl_pct"), 2, True), SRC_RA), "ppl": c(f(p["ppl_pct"], 2, True), SRC_RA),
                "raw": c(f(p["raw_test"]), SRC_RA), "ret": c(f(p["retention"]), SRC_RA), "gk": c(f(p["general_kept"], 2), SRC_RA),
                "mmlu": c(f(p["mmlu"], 1, True), SRC_RA), "pri": c("주 값" if p.get("primary") else "—", SRC_RA)},
                [B["run"]], f"규칙 {20 if 'N20' in b else 50}"))
        groups.append({"label": lbl, "rows": rows})
    ref = RD["by_arm"]["v9regmean_awc"]["bundles"][b]["references"]["lora2rm"]
    lr = [r for r in RD["like_for_like"][b]["rows"] if r["arm"].startswith("lora2rm (l0")][0]
    groups.append({"label": "기준선(앵커 없음)", "rows": [row("base", "LoRA-RegMean (lora2rm), C3의 상대", {
        "val": c(f(lr["val_ppl_pct"], 2, True), SRC_RA, "lora2rm_awc 실행이 잰 λ0 = 0 validation"), "ppl": c(f(ref["ppl_pct"], 2, True), SRC_RA),
        "raw": c(f(lr["raw_test"]), SRC_RA), "ret": c(f(ref["retention"]), SRC_RA, "분모 = LoRA 단독(rank-1과 다름)"),
        "gk": c(f(ref["general_kept"], 2), SRC_RA), "mmlu": c(f(ref["mmlu"], 1, True), SRC_RA), "pri": {"v": "—"}},
        [ref["run"]], f"규칙 {20 if 'N20' in b else 50}", basis_diff="편집이 LoRA rank 8이다. 유지율 분모가 다르고 위키 변화의 부호가 반대(음수)다.")]})
    return {"title": f"λ0 곡선: {b}", "caption": "같게 둔 것: 묶음의 v9 편집(GSCALE v9regmean과 sha256 같음), 규칙·문항·시드, ridge 0.01·tr(G0)/d, 통제 항, 앵커 65,536 토큰. 다르게 둔 것: 앵커 글과 λ0. λ0 = 0 행은 1.1_GSCALE_<묶음>_v9regmean을 규칙별로 재현했다.",
            "columns": ACOLS, "groups": groups}


VCOLS = [{"key": "pri", "label": "주 값 λ0"}, {"key": "c1", "label": "C1 general_kept ≥ 0.95"}, {"key": "c2", "label": "C2 |위키| ≤ 2 %"},
         {"key": "c3", "label": "C3 lora2rm과 유지율 짝 차이", "sub": "평균 ≥ −0.05, 부호 검정"},
         {"key": "c3a", "label": "보조: 쌓은 점수 짝 차이", "sub": "분모 없음"},
         {"key": "c4", "label": "C4 앵커로 잃은 유지율", "sub": "≥ −0.10, 따로 적음"}, {"key": "pass", "label": "C1~C3(이 묶음)"},
         {"key": "mfl", "label": "합치기 FLOPs, λ0 하나", "sub": "실행한 그대로"}, {"key": "mfl1", "label": "합치기 FLOPs, 앵커 한 번", "sub": "구현 최소"},
         {"key": "rfl", "label": "실행 forward FLOPs", "sub": "격자 7점 채점 포함"}, {"key": "gh", "label": "GPU-시간", "sub": "보조"}]
vrows = []
for arm, lbl in (("v9regmean_awc", "awc"), ("v9regmean_aw", "aw")):
    for b in BUNDLES:
        B = RD["by_arm"][arm]["bundles"][b]
        pc = B["curve"][str(int(B["primary"]))]
        r3, a3 = pc["vs_lora2rm_retention"], pc["vs_lora2rm_raw_test"]
        fl = B["flops_lm"]
        vrows.append(row("ours", f"{lbl} · {b}", {
            "pri": c(str(int(B["primary"])), SRC_RA), "c1": c(f"{f(pc['general_kept'], 2)} {pf(B['C1'])}", SRC_RA),
            "c2": c(f"{f(pc['ppl_pct'], 2, True)} {pf(B['C2'])}", SRC_RA),
            "c3": c(f"{f(r3['mean_d'], 3, True)} ({r3['n']}짝), {sign(r3['sign_test'])} {pf(B['C3'])}", SRC_RA,
                    ("뺀 규칙: " + ", ".join(B["C3_dropped_rules"]["rules"])) if B["C3_dropped_rules"]["rules"] else None),
            "c3a": c(f"{f(a3['mean_d'], 3, True)} ({a3['n']}짝)", SRC_RA),
            "c4": c(f"{f(B['C4_mean_d'], 3, True)} {pf(B['C4'])}", SRC_RA), "pass": c("통과" if B["pass_C1_C3"] else "실패", SRC_RA),
            "mfl": c(e(fl["merge_one_lambda_as_run"]), SRC_RA, "층마다 앵커를 다시 흘림(약 17.5번)"),
            "mfl1": c(e(fl["merge_one_lambda_one_anchor_forward"]), SRC_RA), "rfl": c(e(fl["run_forward"]), SRC_RA),
            "gh": c(f(B["gpu_hours"], 2), SRC_RA)}, [B["run"]], f"규칙 {20 if 'N20' in b else 50}"))
prow = []
for arm, lbl in (("v9regmean_awc", "awc"), ("v9regmean_aw", "aw")):
    A = RD["by_arm"][arm]
    prow.append(row(None, f"{lbl}: P1 (C1·C2를 두 사슬에서 함께 채우는 λ0가 있다)", {"res": c(
        f"선다 — N = 20: {', '.join(A['P1']['20']['l0_with_C1_C2_both_chains'])}; N = 50: {', '.join(A['P1']['50']['l0_with_C1_C2_both_chains'])}"
        if A["P1"]["20"]["holds"] and A["P1"]["50"]["holds"] else "서지 않는다", SRC_RA)}, [], "N = 20·50"))
    prow.append(row(None, f"{lbl}: P2 (주 값에서 C3가 N = 20 두 사슬에서 선다)", {"res": c("선다" if A["P2_C3_at_primary_both_N20"] else "서지 않는다", SRC_RA)}, [], "N = 20"))
    prow.append(row(None, f"{lbl}: N에서 선다(두 사슬 C1~C3)", {"res": c(f"N = 20 {'선다' if A['stands_by_N']['20'] else '서지 않는다'}, N = 50 {'선다' if A['stands_by_N']['50'] else '서지 않는다'}", SRC_RA)}, [], ""))
    prow.append(row(None, f"{lbl}: 반증 조건(격자 어디에서도 N = 20 두 사슬 C1~C3가 함께 서지 않음)", {"res": c("걸린다(이 꼴은 접음)" if A["falsification_N20"]["falsified"] else "걸리지 않는다", SRC_RA)}, [], "N = 20"))
save({"id": "merge_anchor", "version": "1.1-rmanchor", "order": 10, "tab": "앵커 곡선·판정",
      "title": "rank-1 RegMean에 일반 글 앵커 항: λ0 곡선과 등록 판정 C1~C4 (N = 20·50, 팔 aw·awc)",
      "question": "RegMean의 '원래 가중치처럼 동작하라' 항에 맨글 입력을 더하면(무게 λ0), rank-1 RegMean의 위키 흔들림(14 ~ 38 %)이 사라지는가. 그때 규칙을 얼마나 잃고, 앵커 없는 LoRA-RegMean에 뒤지지 않는가.",
      "example": "G = Σ_i G_i + G_ctrl + λ0 · G_text, 오른쪽 변은 그대로(앵커 자리에서는 W0). G_text는 원래 모델에 WikiText-103 train(aw) 또는 위키 + UltraChat train_sft 반반(awc) 65,536 토큰을 넣었을 때 down_proj 입력의 Gram(줄 수로 나눔). λ0 단위는 '규칙 하나의 무게'.",
      "same": ["v9 편집(GSCALE v9regmean과 같은 세션), 묶음 I_N20, II_N20, I_N50, II_N50", "ridge = 0.01 · tr(G0)/d(앵커 넣기 전 G로 고정), 통제 항, 풀이·설치 방식",
               "test 문항·채점기, MMLU 500, 위키 test 49창, general_kept", "cs103 RTX PRO 6000, 다시 학습 없음"],
      "varied": ["앵커 글(aw: 위키만, awc: 위키 + 채팅)", "λ0 격자 0, 1, 3, 10, 30, 100, 300"],
      "metric_notes": "주 값 = validation 24창(test·앵커와 겹치지 않음) |Δppl| ≤ 1 %인 가장 작은 λ0, 없으면 300. test를 보지 않고 고른 뒤 모든 λ0를 test로 채점했다. C1 general_kept ≥ 0.95, C2 |위키 test Δppl| ≤ 2 %, C3 lora2rm(앵커 없음)과 규칙별 유지율 짝 차이 평균 ≥ −0.05이고 부호 검정이 '낮다'가 아님, C4 유지율(주 값) − 유지율(λ0 = 0) ≥ −0.10(따로 적음). N에서 선다 = 두 사슬 모두 C1~C3.",
      "basis_warnings": ["유지율의 분모는 rank-1 단독, lora2rm은 LoRA 단독이라 C3는 분모가 다른 값을 짝짓는다. 분모 없는 쌓은 점수 짝 차이를 보조 열로 적었다.",
                         "lora2rm의 위키 변화는 음수(ppl 내려감), rank-1 앵커는 양수다. 같은 열에 있어도 부호가 반대다.",
                         "합치기 FLOPs: '실행한 그대로'는 층마다 앵커를 다시 흘린 값(앵커 forward 약 17.5번), '앵커 한 번'은 모든 층을 한 번에 잡는 구현의 최소다. 앵커 Gram은 묶음과 무관해 한 번 만들어 다시 쓸 수 있다. GSCALE 탭의 합치기 FLOPs(Gram·풀이·우변만)와 셈 범위가 달라 같은 열로 견주지 않는다(여기는 답 생성·포착 forward 포함)."],
      "tables": [anchor_curve_table(b) for b in BUNDLES] + [
          {"title": "등록 판정(주 값 기준)", "caption": "같게 둔 것과 다르게 둔 것은 위 곡선 표와 같다.", "columns": VCOLS, "groups": [{"label": "팔 · 묶음", "rows": vrows}]},
          {"title": "예측 P1·P2와 반증 조건", "caption": "앵커 계획 §5.", "columns": [{"key": "res", "label": "결과"}], "groups": [{"label": "예측", "rows": prow}]}],
      "verdict": {"registered": "앵커 계획 §5(12-05 04:3x, 결과 0개; 05:00 동결): 주 값에서 C1~C3를 두 사슬 모두 채우면 그 N에서 '선다'. 반증: 격자 어디에서도 N = 20 두 사슬 C1~C3가 함께 서지 않으면 '일반 글 앵커 항 하나'의 꼴을 접는다.",
                  "result": "통과하지 못함",
                  "detail": "두 팔 모두 N = 20, N = 50에서 서지 않는다(C3가 사슬 II에서 실패; awc I_N50만 C3 통과 −0.008). 반증 조건에 걸린다. P1은 선다: λ0 = 1만으로 위키 변화가 37.9 % → 5.2 %(I_N20), 13.7 % → 1.9 %(II_N20)로 줄고 쌓은 점수는 그대로(0.535 → 0.528, 0.343 → 0.338). 사슬 II에서는 λ0 = 0에서 이미 lora2rm에 못 미친다(유지율 짝 −0.098).",
                  "src": SRC_RA},
      "src": ["records/results/2026-12-05_1.1_RegMean_앵커_계획.md §1~8, §12-05 04:3x 못박음, §05:00 동결, §05:46, §09:35"]})

# ======================================================================= 5. same-condition comparison (§7)
lrows = []
for b in BUNDLES:
    L = RD["lora2rm_awc"][b]
    rows = []
    for r in RD["like_for_like"][b]["rows"]:
        lora = r["arm"].startswith("lora")
        rows.append(row("base" if lora else "ours", {"v9regmean (l0 = 0)": "rank-1 RegMean, 앵커 없음", "v9regmean_awc (primary)": "rank-1 + awc 앵커, 주 값",
                                                       "lora2rm (l0 = 0)": "LoRA-RegMean, 앵커 없음", "lora2rm_awc (primary)": "LoRA-RegMean + awc 앵커, 주 값"}.get(r["arm"], r["arm"]), {
            "l0": c(str(int(r["lambda0"])), SRC_RA), "raw": c(f(r["raw_test"]), SRC_RA), "ret": c(f(r["retention"]), SRC_RA, "분모 = 자기 단독"),
            "ppl": c(f(r["wiki_ppl_pct"], 2, True), SRC_RA), "val": c(f(r["val_ppl_pct"], 2, True), SRC_RA)}, [r["run"]], b))
    lrows.append({"label": b, "rows": rows})
crow = []
for b in BUNDLES:
    L = RD["lora2rm_awc"][b]
    vv = L["v9regmean_awc_vs_lora2rm_awc"]
    fl = L["flops_lm"]
    crow.append(row(None, b, {
        "vt": c(" → ".join(f(x["val_ppl_pct"], 2, True) for x in L["validation_table"]), SRC_RA, "λ0 = 0, 1, 3, 10, 30, 100, 300"),
        "loss": c(f"{f(L['vs_lora2rm_raw_test']['mean_d'], 3, True)} ({L['vs_lora2rm_raw_test']['n']}짝), {sign(L['vs_lora2rm_raw_test']['sign_test'])}", SRC_RA),
        "draw": c(f"{f(vv['raw_test']['mean_d'], 3, True)} ({vv['raw_test']['n']}짝), {sign(vv['raw_test']['sign_test'])}", SRC_RA),
        "dret": c(f"{f(vv['retention']['mean_d'], 3, True)} ({vv['retention']['n']}짝), {sign(vv['retention']['sign_test'])}", SRC_RA, "분모가 다름"),
        "pri": c(f"rank-1 {int(vv['rank1_primary'])}, LoRA {int(vv['lora_primary'])}", SRC_RA),
        "mfl": c(e(fl["merge_one_lambda_as_run"]), SRC_RA), "mfl1": c(e(fl["merge_one_lambda_one_anchor_forward"]), SRC_RA),
        "mfl0": c(e(fl["merge_lora2rm_basis"]), SRC_RA)}, [L["run"], vv["rank1_run"]], b))
save({"id": "merge_anchor_lora", "version": "1.1-rmanchor", "order": 20, "tab": "앵커 같은 조건",
      "title": "같은 조건 비교(§7): LoRA-RegMean에도 같은 앵커를 넣으면 (lora2rm_awc, 주 값)",
      "question": "앵커가 rank-1에만 듣는가, LoRA에도 듣는가. 위키를 지키라는 같은 조건을 두 쪽에 걸면 어느 쪽이 규칙을 더 남기는가.",
      "same": ["묶음의 규칙·문항·시드, 앵커 글(위키 + 채팅 65,536 토큰, ids sha256 6b4de5bb…), validation 24창(2bfc01ec…), 격자, 주 값 고르는 법", "cs103 RTX PRO 6000"],
      "varied": ["편집 방법(rank-1 down_proj 대 LoRA rank 8, 일곱 모듈)과 그 RegMean", "주 값 λ0(같은 고르는 법이 낸 값: rank-1 100, LoRA 300)"],
      "metric_notes": "쌓은 점수 = 분모 없는 쌓은 test 점수의 규칙 평균. 유지율은 분모가 팔마다 달라 보조로만 적는다. LoRA 쪽은 등록한 돌리는 꼴(05:16)대로 주 값 하나만 test로 채점했다(곡선은 A 탭).",
      "basis_warnings": [KLNOTE, "두 팔의 주 값 λ0가 다르다(rank-1 100, LoRA 300). LoRA는 300에서도 validation 1 %를 채우지 못했다(−1.2 ~ −3.3 %).",
                         "LoRA-RegMean의 위키 변화는 음수(ppl이 내려감), rank-1은 양수다. 크기로만 견줬다.",
                         "LoRA 합치기 FLOPs의 '앵커 없는 lora2rm 기준'은 같은 셈(답 생성·포착 포함)으로 다시 낸 값이라 GSCALE 탭의 lora2rm 합치기 FLOPs(Gram·풀이·우변만)와 범위가 다르다."],
      "tables": [{"title": "네 꼴의 값", "caption": "같은 묶음·문항·앵커 글. 행마다 편집과 λ0가 다르다. 유지율 분모는 rank-1과 LoRA가 다르다.",
                  "columns": [{"key": "l0", "label": "λ0"}, {"key": "raw", "label": "쌓은 test 점수"}, {"key": "ret", "label": "유지율", "sub": "분모가 팔마다 다름"},
                              {"key": "ppl", "label": "위키 test Δppl%", "sub": "부호 있음"}, {"key": "val", "label": "validation Δppl%"}],
                  "groups": lrows},
                 {"title": "짝 비교와 비용", "caption": "같은 규칙끼리 짝지음. 'LoRA 앵커가 잃은 점수' = LoRA 앵커 주 값 − 앵커 없는 lora2rm. 'rank-1 − LoRA' = rank-1 앵커 주 값 − LoRA 앵커 주 값.",
                  "columns": [{"key": "vt", "label": "LoRA validation Δppl% 곡선"}, {"key": "loss", "label": "LoRA 앵커가 잃은 쌓은 점수"},
                              {"key": "draw", "label": "rank-1 − LoRA 쌓은 점수"}, {"key": "dret", "label": "rank-1 − LoRA 유지율", "sub": "분모 다름, 보조"},
                              {"key": "pri", "label": "주 값"}, {"key": "mfl", "label": "LoRA 합치기 FLOPs, 실행 그대로"},
                              {"key": "mfl1", "label": "LoRA 합치기 FLOPs, 앵커 한 번"}, {"key": "mfl0", "label": "앵커 없는 lora2rm, 같은 셈"}],
                  "groups": [{"label": "묶음", "rows": crow}]}],
      "verdict": {"registered": "앵커 계획 §7(04:3x 같은 등록)과 §05:16 돌리는 꼴: 같은 격자·같은 고르는 법으로 LoRA-RegMean에 같은 앵커. 판정 기준은 따로 두지 않고 등록 C3 옆에 적는 비교다.",
                  "result": "기술(판정 기준 없음)",
                  "detail": "validation 위키 |Δppl| 1 % 기준으로 고른 주 값끼리 견주면 네 묶음 모두 rank-1 앵커의 쌓은 점수가 높다(+0.120, +0.131, +0.280, +0.159). 부호 검정으로 유의한 것은 I_N50 하나(p 0.002)다. LoRA는 그 주 값(300)에서 쌓은 점수를 0.22 ~ 0.24 잃는다. " + KLNOTE + " 그래서 '위키를 지키라는 같은 조건을 걸면 rank-1이 규칙을 더 남긴다'는 ppl 크기 잣대에서만 맞는 문장이고, '앵커 없는 LoRA-RegMean을 이긴다'는 쓸 수 없다.",
                  "src": SRC_RA},
      "src": ["앵커 계획 §7, §12-05 05:16, 05:4x, 05:52, 09:35"]})

# ======================================================================= 6. P3 off-wiki
P3 = RD["P3_off_wiki"]
orows = []
for b in BUNDLES:
    pb = P3["per_bundle"][b]
    l0 = pb["v9regmean_awc"]["l0"]
    rows = [row("ours", "λ0 = 0 (앵커 없음)", {
        "kw": c(f(l0["kl"]["wiki"], 4), SRC_P3), "kc": c(f(l0["kl"]["code"], 4), SRC_P3), "km": c(f(l0["kl"]["math"], 4), SRC_P3),
        "kh": c(f(l0["kl"]["chat"], 4), SRC_P3), "pc": c(f(l0["ppl_pct"]["chat"], 1, True), SRC_P3),
        "ff": c(f(FMT[f"{b}|awc|l0"]["format"]["kl_mean"], 3), SRC_FMT), "fc": c(f(FMT[f"{b}|awc|l0"]["content"]["kl_mean"], 3), SRC_FMT),
        "r": {"v": "—"}, "fl": c(e(l0["flops"]["value"]), SRC_P3)}, [l0["run"]], b)]
    for arm, lbl in (("v9regmean_aw", "aw (위키만)"), ("v9regmean_awc", "awc (위키 + 채팅)")):
        x = pb[arm]
        pr = x["pri"]
        k = "aw" if arm.endswith("_aw") else "awc"
        prim = int(RD["by_arm"][arm]["bundles"][b]["primary"])
        rows.append(row("ours", f"{lbl}, 주 값 λ0 = {prim}", {
            "kw": c(f(pr["kl"]["wiki"], 4), SRC_P3), "kc": c(f(pr["kl"]["code"], 4), SRC_P3), "km": c(f(pr["kl"]["math"], 4), SRC_P3),
            "kh": c(f(pr["kl"]["chat"], 4), SRC_P3), "pc": c(f(pr["ppl_pct"]["chat"], 1, True), SRC_P3),
            "ff": c(f(FMT[f"{b}|{k}|pri"]["format"]["kl_mean"], 3), SRC_FMT), "fc": c(f(FMT[f"{b}|{k}|pri"]["content"]["kl_mean"], 3), SRC_FMT),
            "r": c(" / ".join(f(x["r"][d], 2) for d in ("wiki", "code", "math", "chat")), SRC_P3, "위키 / 코드 / 수학 / 채팅"),
            "fl": c(e(pr["flops"]["value"]), SRC_P3)}, [pr["run"]], b))
    for l in ("0", "1", "30", "300"):
        rows.append(row("base", f"LoRA-RegMean λ0 = {l} (같은 측정)", {kk: na("E 탭(앵커 E: LoRA 위키 밖)에 있음") for kk in
                                                                     ("kw", "kc", "km", "kh", "pc", "ff", "fc", "r", "fl")}, [f"1.1_RMALOOD_{b}_lora2rm"], b, "도는 중",
                        desc="같은 측정은 실험 E(1.1_RMALOOD, 12-05 12:29 시작)에서 한다. 값은 '앵커 E: LoRA 위키 밖' 탭에 있다"))
    orows.append({"label": b, "rows": rows})
prr = [row(None, b, {"a": c(f(P3["P3a_r_wiki_minus_r_chat_aw"][b], 2, True), SRC_P3), "bb": c(f(P3["P3b_r_chat_awc_minus_r_chat_aw"][b], 2, True), SRC_P3)}, [], b) for b in BUNDLES]
save({"id": "merge_anchor_ood", "version": "1.1-rmanchor", "order": 30, "tab": "앵커 위키 밖",
      "title": "P3 위키 밖: 위키만 넣은 앵커는 위키만, 섞은 앵커는 채팅도 지킨다. 채팅 서식 토큰 변화는 남는다",
      "question": "앵커가 지키는 범위가 앵커에 넣은 글의 종류에 묶이는가(위키 착시가 다시 생기는가). 코드·수학·채팅에서 원래 모델과의 KL로 잰다.",
      "same": ["묶음과 편집, 측정 글(영역마다 49 × 1,024 토큰: WikiText-103 test, codeparrot, GSM8K, UltraChat test_sft), 두 팔의 λ0 = 0 편집은 같은 파일(sha256 확인)", "cs103 RTX PRO 6000"],
      "varied": ["앵커 글(aw 위키만 / awc 위키 + 채팅)", "λ0(0 대 주 값)"],
      "metric_notes": "KL = 원래 모델 대비 다음 토큰 분포 KL의 자리 평균(낮을수록 원래와 같음). r = 1 − KL(주 값) ÷ KL(λ0 = 0). 서식 토큰 = 채팅의 역할 표시·줄바꿈 등 1,513개, 내용 토큰 48,663개.",
      "basis_warnings": ["LoRA-RegMean 쪽의 같은 측정은 실험 E('앵커 E: LoRA 위키 밖' 탭)에 있다. 위키 ppl 변화의 부호가 두 방법에서 반대라, 방향이 없는 잣대(KL)로 LoRA 쪽을 재야 A 탭의 비교가 닫힌다.",
                         "두 팔의 주 값 λ0가 다른 묶음이 있다(I_N20: aw 300, awc 100; II_N50: aw 30, awc 100)."],
      "tables": [{"title": "영역별 KL, 채팅 ppl, 서식·내용 토큰 KL", "caption": "같게 둔 것: 측정 글, 묶음, 편집. 다르게 둔 것: 앵커 글과 λ0. LoRA 행의 값은 E 탭에 있다.",
                  "columns": [{"key": "kw", "label": "KL 위키"}, {"key": "kc", "label": "KL 코드"}, {"key": "km", "label": "KL 수학"}, {"key": "kh", "label": "KL 채팅"},
                              {"key": "pc", "label": "채팅 ppl 변화%"}, {"key": "ff", "label": "채팅 서식 토큰 KL"}, {"key": "fc", "label": "채팅 내용 토큰 KL"},
                              {"key": "r", "label": "줄어든 몫 r"}, {"key": "fl", "label": "측정 FLOPs", "sub": "2N × forward 토큰"}],
                  "groups": orows},
                 {"title": "P3a·P3b 묶음별 값", "caption": "P3a: r_위키(aw) − r_채팅(aw) ≥ 0.2. P3b: r_채팅(awc) − r_채팅(aw) ≥ 0.1. 넷 중 셋 이상이면 선다.",
                  "columns": [{"key": "a", "label": "P3a 값"}, {"key": "bb", "label": "P3b 값"}], "groups": [{"label": "묶음", "rows": prr}]}],
      "verdict": {"registered": "앵커 계획 §12-05 05:00(결과 0개): P3a 위키만 넣은 앵커는 위키만 지킨다, P3b 섞은 앵커는 채팅도 지킨다(각각 묶음 넷 중 셋 이상).",
                  "result": "통과(P3a·P3b 모두 섬)",
                  "detail": "P3a 4 / 4(0.39, 0.43, 0.46, 0.42), P3b 4 / 4(0.23, 0.29, 0.27, 0.39). 코드·수학은 앵커에 넣지 않았는데도 KL이 48 ~ 88 % 줄었다. 섞은 앵커 주 값에서도 채팅 ppl은 44 ~ 54 % 내려가고, 남은 변화는 서식 토큰에 몰려 있다(서식 KL 0.46 ~ 0.62 대 내용 0.03 ~ 0.05). 이 결과로 등록 조건('채팅 ppl 변화 5 % 초과')에 걸려 D(형식 무게 앵커)를 열었다.",
                  "src": SRC_P3},
      "src": ["앵커 계획 §12-05 05:00, 05:1x, 09:57"]})

# ======================================================================= 7. A: LoRA grid, Pareto
gtabs = []
for b in BUNDLES:
    G = RG["bundles"][b]
    pts = G["points"]
    rk = {str(int(p["lambda0"])): p for p in pts.get("v9regmean_awc", pts.get("rank1", []))} if isinstance(pts, dict) else {}
    groups = []
    for key, lbl, tag in (("lora2rm_awc", "LoRA-RegMean + awc 앵커", "base"), ("v9regmean_awc", "rank-1 RegMean + awc 앵커", "ours")):
        arr = pts.get(key) or []
        dom = set(G["dominance"]["lora_l0_dominated"] if key.startswith("lora") else G["dominance"]["rank1_l0_dominated"])
        rows = []
        for p in arr:
            l = p["lambda0"]
            rows.append(row(tag, f"λ0 = {int(l)}", {
                "ppl": c(f(p["wiki_ppl_pct"], 2, True), SRC_RG), "raw": c(f(p["raw_test"]), SRC_RG), "ret": c(f(p["retention"]), SRC_RG),
                "gk": c(f(p["general_kept"], 4), SRC_RG), "mmlu": c(f(p["mmlu"], 1, True), SRC_RG), "val": c(f(p.get("val_ppl_pct"), 2, True), SRC_RG),
                "dom": c("지배당함" if l in dom else "—", SRC_RG)}, [p.get("source") or ""], b))
        groups.append({"label": lbl, "rows": rows})
    gtabs.append({"title": f"두 곡선: {b}", "caption": "같게 둔 것: 묶음 규칙·문항·시드, 앵커 글·validation 창·격자, 채점. 다르게 둔 것: 편집 방식. LoRA λ0 = 0은 GSCALE lora2rm, rank-1 λ0 = 0은 RMA 실행의 λ0 = 0 행. 위키 변화는 부호가 반대라 지배 판단은 크기로 했다. 유지율은 분모가 팔마다 다르다.",
                  "columns": [{"key": "ppl", "label": "위키 test Δppl%", "sub": "부호 있음"}, {"key": "raw", "label": "쌓은 test 점수"},
                              {"key": "ret", "label": "유지율", "sub": "분모 팔마다 다름"}, {"key": "gk", "label": "general_kept"},
                              {"key": "mmlu", "label": "MMLU 점"}, {"key": "val", "label": "validation Δppl%"},
                              {"key": "dom", "label": "상대 곡선에 지배당함"}], "groups": groups})
drows, arows = [], []
for b in BUNDLES:
    G = RG["bundles"][b]
    dm = G["dominance"]
    lr = G["lora_run"]
    drows.append(row(None, b, {"l": c(f"{dm['lora_points_dominated_by_rank1']} / 7", SRC_RG), "r": c(f"{dm['rank1_points_dominated_by_lora']} / 7", SRC_RG),
                                  "a": c("선다" if dm["A1_bundle"] else "서지 않는다", SRC_RG),
                                  "fl": c(e(lr["flops_lm"]["as_run_with_resolves"]), SRC_RG, "격자 6점 다시 풀기 포함"),
                                  "gh": c(f(lr["gpu_hours"], 2), SRC_RG)}, [lr["run"]], b))
    ax = G["auxiliary_within_2pct"]
    rb, lb = ax["rank1_best_within_2pct"], ax.get("lora_best_within_2pct")
    pr = ax.get("paired_raw_all_rules")
    arows.append(row(None, b, {
        "rb": c(f"{f(rb['raw_test'])} (λ0 {int(rb['lambda0'])}, {f(rb['abs_wiki_ppl_pct'], 2)} %)", SRC_RG),
        "lb": c(f"{f(lb['raw_test'])} (λ0 {int(lb['lambda0'])}, {f(lb['abs_wiki_ppl_pct'], 2)} %)", SRC_RG) if lb else na("2 % 안에 드는 점 없음(가장 작은 값 2.55 %)"),
        "d": c(f"{f(pr['mean_d'], 3, True)} ({pr['n']}짝), {sign(pr['sign_test'])}", SRC_RG) if pr else na("셀 수 없음(LoRA 점 없음)")}, [], b))
# real opponent vs anchored rank-1 (records 11:42 table; values from readers)
orow = []
for b in BUNDLES:
    G = RG["bundles"][b]
    l0 = [p for p in G["points"]["lora2rm_awc"] if p["lambda0"] == 0][0]
    rb = G["auxiliary_within_2pct"]["rank1_best_within_2pct"]
    Bp = RD["by_arm"]["v9regmean_awc"]["bundles"][b]
    pc = Bp["curve"][str(int(Bp["primary"]))]
    orow.append(row(None, b, {"lora": c(f"{f(l0['raw_test'])} ({f(l0['wiki_ppl_pct'], 2, True)} %)", SRC_RG),
                                 "best": c(f"{f(rb['raw_test'])} (+{f(rb['abs_wiki_ppl_pct'], 2)} %)", SRC_RG, "λ0를 test로 고름"),
                                 "prim": c(f"{f(pc['raw_test'])} ({f(pc['ppl_pct'], 2, True)} %)", SRC_RA)}, [], b,
                     basis_diff="같은 열이 아니다: 위키 변화의 부호와 크기가 다르고, 가운데 열의 λ0는 test로 골랐다."))
SUM = [("A", "A1: rank-1 앵커 곡선이 LoRA 앵커 곡선을 파레토로 지배(셋 이상)", f"{len(RG['A1']['bundles_meeting'])} / 4 ({', '.join(RG['A1']['bundles_meeting'])})", RG["A1"]["holds"], SRC_RG),
       ("B", "B1: LoRA의 앵커 노출 > rank-1(네 묶음 모두)", f"{RE['B1']['n_meeting']} / 4", RE["B1"]["holds"], SRC_RE),
       ("B", "B2: rank-1 안에서 노출이 큰 규칙이 앵커로 더 잃는다(셋 이상)", f"{RE['B2']['n_meeting']} / 4", RE["B2"]["holds"], SRC_RE),
       ("C", "C1: 병합 잔차가 규칙별 유지율을 맞힌다(셋 이상)", f"{RE['C1']['n_meeting']} / 4", RE["C1"]["holds"], SRC_RE),
       ("D", "D1: 형식 무게로 채팅 형식 토큰 KL이 awc의 절반 이하(셋 이상)", f"{RF['D1']['n_meeting']} / 4", RF["D1"]["holds"], SRC_RF),
       ("D", "D2: 형식 무게가 규칙을 0.05 넘게 잃지 않는다(셋 이상)", f"{RF['D2']['n_meeting']} / 4", RF["D2"]["holds"], SRC_RF)]
srows = [row(None, f"{x} · {p}", {"res": c(r, s), "v": c("선다" if h else "서지 않는다", s)}, [], "묶음 넷") for x, p, r, h, s in SUM]
save({"id": "merge_anchor_grid", "version": "1.1-rmanchor2", "order": 10, "tab": "앵커 A: 두 곡선",
      "title": "A. LoRA-RegMean 앵커의 λ0 곡선 전체와 rank-1 곡선의 파레토 비교 (lora2rm_awc_grid)",
      "question": "LoRA 쪽도 모든 λ0를 test로 채점해 두 곡선을 겹치면, 같은 위키 변화에서 어느 쪽이 규칙을 더 남기는가.",
      "same": ["lora2rm_awc와 같은 Gram·앵커·격자(1 … 300), 모든 λ0 test 채점", "λ0 = 300 값이 1.1_RMAL_<묶음>_lora2rm_awc와 같음(재현 확인), 세션이 GSCALE lora2rm과 같음", "cs103 RTX PRO 6000"],
      "varied": ["편집 방식(rank-1 대 LoRA rank 8)", "λ0"],
      "metric_notes": "점 = (|위키 test Δppl%|, 쌓은 test 점수). LoRA 점이 지배당함 = |Δppl|이 같거나 작고 점수가 같거나 높으며 하나는 엄격히 나은 rank-1 점이 있음(거꾸로도 셈). A1: 넷 중 셋 이상에서 LoRA 일곱 점 중 다섯 이상이 지배당하고 rank-1 점 중 지배당하는 것은 둘 이하.",
      "basis_warnings": [KLNOTE, "A의 읽기 가운데 E에서 고친 것: (가) '약한 앵커가 LoRA의 위키 변화를 키운다'는 ppl 부호의 겉모습이다. 위키 KL은 λ0 = 0 → 1에서 네 묶음 모두 줄었다(0.013 → 0.008, 0.021 → 0.010, 0.021 → 0.015, 0.025 → 0.016). (나) '앵커는 rank-1에는 듣고 LoRA에는 듣지 않는다'는 KL로 보면 틀렸다. LoRA에도 듣는다. LoRA가 잃는 것은 λ0 ≥ 100에서의 규칙 점수다. (다) 보조 표 '|Δppl| ≤ 2 %에서 rank-1이 +0.12, +0.19, +0.27'은 LoRA의 ppl이 내려가는 것을 해로 친 조건에서만 나온 차이다. 그 표에서 빠진 LoRA 점들의 위키 KL(0.004 ~ 0.025)은 rank-1 쪽 점(0.017 ~ 0.029)보다 작거나 같다. (라) I_N50의 '7 / 7 지배'도 |Δppl| 기준의 것이다. 위키 KL로 보면 LoRA(1)이 쌓은 점수 0.485, 위키 KL 0.015이고 rank-1 주 값이 0.485, 0.029다.", "LoRA의 위키 변화는 음수(ppl 내려감), rank-1은 양수다. 이 탭의 지배·보조 판단은 그 크기로만 견줬다.",
                         "'|Δppl| ≤ 2 %에서 가장 높은 점' 비교는 λ0를 test 값으로 고른 것이라 판정이 아니라 보조다.",
                         "유지율은 분모가 팔마다 달라 팔 사이에서 견주지 않는다."],
      "tables": gtabs + [
          {"title": "파레토 지배(등록 A1)", "caption": "묶음마다 일곱 점씩. 지배 판단의 x축은 |위키 test Δppl%|다(등록대로). E에서 바로잡음: I_N50의 '7 / 7 지배'도 이 크기 기준이고, 위키 KL로 보면 LoRA(λ0 = 1)이 쌓은 점수 0.485, 위키 KL 0.015이고 rank-1 주 값이 0.485, 0.029다. F에서 가로축을 위키 KL로 바꾸면 I_N50에서도 LoRA 점은 하나도 지배당하지 않는다(F 탭).", "columns": [{"key": "l", "label": "rank-1에 지배당하는 LoRA 점", "sub": "필요 5 이상"},
                                                                                {"key": "r", "label": "LoRA에 지배당하는 rank-1 점", "sub": "2 이하"},
                                                                                {"key": "a", "label": "A1(묶음)"}, {"key": "fl", "label": "LoRA 격자 실행 합치기 FLOPs"},
                                                                                {"key": "gh", "label": "GPU-시간", "sub": "보조"}],
           "groups": [{"label": "묶음", "rows": drows}]},
          {"title": "보조(판정 아님): |Δppl| ≤ 2 %인 점 가운데 최고 점수 — 위키 ppl 크기 잣대, E에서 바로잡음", "caption": "λ0를 test로 고른 값. 규칙별 짝 차이와 부호 검정은 두 최고점끼리. " + KLNOTE,
           "columns": [{"key": "rb", "label": "rank-1 최고"}, {"key": "lb", "label": "LoRA 최고"}, {"key": "d", "label": "규칙별 짝 차이"}],
           "groups": [{"label": "basis 주의: 위키 ppl 변화의 크기 기준(KL로는 LoRA가 같거나 더 순함, E 탭)", "rows": arows}]},
          {"title": "앵커 없는 LoRA-RegMean(진짜 상대)과 rank-1 앵커를 나란히(같은 열이 아님) — 위키 ppl 크기 잣대, E에서 바로잡음", "caption": "괄호는 위키 test Δppl%. 세 열은 basis가 다르다. " + KLNOTE,
           "columns": [{"key": "lora", "label": "앵커 없는 LoRA-RegMean"}, {"key": "best", "label": "rank-1 앵커, 2 % 아래 최고"},
                       {"key": "prim", "label": "rank-1 앵커, 등록한 주 값"}], "groups": [{"label": "basis가 다른 값(위키 ppl 부호가 반대; KL로 잰 값은 E 탭)", "rows": orow}]},
          {"title": "09:41·09:57에 등록한 네 실험(A·B·C·D)의 판정 한눈에", "caption": "모두 결과 전에 등록. 다시 학습한 것은 없다.",
           "columns": [{"key": "res", "label": "결과"}, {"key": "v", "label": "판정"}], "groups": [{"label": "예측", "rows": srows}]}],
      "verdict": {"registered": "앵커 계획 §12-05 09:41 A(결과 0개; 09:5x 못박음): A1 파레토 지배, 네 묶음 중 셋 이상.",
                  "result": "통과하지 못함",
                  "detail": "A1은 1 / 4(I_N50만 7 / 7)로 서지 않는다(등록 판정, 그대로). 두 곡선은 엇갈린다: LoRA는 λ0 = 30까지 점수가 거의 줄지 않고(위키 Δppl −2.5 ~ −7 %), 100에서 꺾인다. rank-1은 λ0 = 1에서 위키 변화가 2 ~ 8 %로 내려온다. 위키 변화 크기를 2 % 아래로 요구하면 rank-1이 +0.12, +0.19, +0.27 높고(둘째 p 0.039, 셋째 p 0.0015), 넷째 묶음은 LoRA가 2 % 안에 드는 점이 없다. 앵커 없는 LoRA-RegMean과는 쌓은 점수가 비슷하다(−0.025, −0.026, +0.035, −0.059; rank-1 λ0를 test로 골랐을 때). " + KLNOTE + " 그래서 '위키 변화를 2 % 아래로 요구하면 rank-1 앵커가 규칙을 더 남긴다'와 I_N50의 '7 / 7 지배'는 ppl 크기 잣대에서만 맞는다.",
                  "src": SRC_RG},
      "src": ["앵커 계획 §12-05 09:41 A, 09:5x, 10:24, 11:15, 11:27, 11:39, 11:42"]})

# ======================================================================= 8. B·C
brows, xrows, bcrows = [], [], []
for b in BUNDLES:
    X = RE["bundles"][b]
    r1 = sorted(v["exposure"] for v in X["rank1"]["per_rule"].values() if v.get("exposure") is not None)
    lo = sorted(v["exposure"] for v in X["lora"]["per_rule"].values() if v.get("exposure") is not None)

    def med(a):
        n = len(a)
        return (a[n // 2] if n % 2 else (a[n // 2 - 1] + a[n // 2]) / 2) if a else None
    B1 = X["B1"]
    brows.append(row(None, b, {"r1": c(f"{f(med(r1))} ({f(r1[0])} ~ {f(r1[-1])})", SRC_RE), "lo": c(f"{f(med(lo))} ({f(lo[0])} ~ {f(lo[-1])})", SRC_RE),
                                  "n": c(f"{B1['sign_test']['pos']} / {B1['n']}", SRC_RE), "lr": c(f"{f(B1['median_log_ratio'], 3)} ({f(2.718281828 ** B1['median_log_ratio'], 1)}배)", SRC_RE),
                                  "p": c(sign(B1["sign_test"]), SRC_RE), "v": c("선다" if B1["bundle_holds"] else "서지 않는다", SRC_RE),
                                  "t": c(f"rank-1 {f(X['rank1']['seconds'], 1)} s, LoRA {f(X['lora']['seconds'], 1)} s", SRC_RE)},
                     [X["rank1"]["run"], X["lora"]["run"]], f"규칙 {B1['n']}"))
    bi = {}
    for v in X["lora"]["per_rule"].values():
        for k, w in (v.get("by_input") or {}).items():
            if w.get("exposure") is not None:
                bi.setdefault(k, []).append(w["exposure"])
    xrows.append(row(None, b, {k: c(f(med(sorted(bi.get(k, []))), 3), SRC_RE) if bi.get(k) else na() for k in ("attn_in", "o_in", "mlp_in", "down_in")}
                     | {"r1": c(f(med(r1), 3), SRC_RE)}, [X["lora"]["run"]], f"규칙 {B1['n']}"))
    bcrows.append(row(None, b, {"b2": c(f"{f(X['B2']['spearman'], 2, True)} ({X['B2']['n']}규칙)", SRC_RE),
                                  "c1": c(f"{f(X['C1']['spearman_residual_retention'], 2, True)} ({X['C1']['n']}규칙)", SRC_RE),
                                  "c1a": c(f(X["C1"]["aux_spearman_residual_stacked_minus_solo"], 2, True), SRC_RE),
                                  "res": c(f(X["C1"]["residual_median"], 2), SRC_RE)}, [X["rank1"]["run"]], f"규칙 {X['B2']['n']}"))
save({"id": "merge_anchor_exp", "version": "1.1-rmanchor2", "order": 20, "tab": "앵커 B·C: 노출·잔차",
      "title": "B. 앵커를 걸면 LoRA가 규칙 점수를 더 잃는 까닭(앵커 노출)과 C. 합치기 전에 손실을 맞히는 지표(병합 잔차) (1.1_RMAEXP)",
      "question": "같은 앵커를 걸 때 왜 LoRA가 규칙 점수를 더 잃는가(λ0 ≥ 100에서; E에서 KL로 보면 앵커는 LoRA의 일반 글 변화도 줄인다). 편집이 일반 글 입력에서 내는 출력 변화의 크기로 설명되는가. 합치기 전에 Gram과 편집만으로 규칙별 손실을 맞힐 수 있는가.",
      "example": "앵커 노출 e = tr(Δ G_text Δᵀ) ÷ tr(Δ G_i Δᵀ). 분자는 편집이 앵커 글 입력에서 내는 출력 변화, 분모는 자기 규칙 입력에서 내는 출력 변화. 병합 잔차 r_i = tr((Δ* − Δ_i) G_i (Δ* − Δ_i)ᵀ) ÷ tr(Δ_i G_i Δ_iᵀ), Δ*는 λ0 = 0으로 합친 변화.",
      "same": ["묶음과 규칙, 질문(같은 v9 세션), 앵커 글 65,536 토큰(위키 + 대화, ids 해시 같음), 식", "cs103 RTX PRO 6000, forward만"],
      "varied": ["편집 방식(rank-1은 down_proj 하나, LoRA rank 8은 일곱 모듈)", "G_i에 쓴 답(팔마다 자기 전문가의 답)"],
      "metric_notes": "노출은 비라서 단위가 지워지지만, LoRA 값은 서로 다른 모듈의 분자·분모를 더한 것이다. 노출은 모듈 출력의 변화이지 모델 답의 변화가 아니다. 네 묶음은 규칙을 일부 함께 쓰므로(N50은 N20을 포함) 독립인 네 번의 확인이 아니다.",
      "basis_warnings": ["입력별 표는 등록한 예측이 아닌 탐색이다.", "rank와 자리를 실험으로 가른 것은 아니다(down_proj에만 건 rank 8 LoRA를 훈련해 합쳐 봐야 한다; 새 학습이라 사용자가 정할 일)."],
      "tables": [{"title": "B1: 같은 규칙끼리 견준 앵커 노출", "caption": "예측: 네 묶음 모두 LoRA가 크다(log 비 중앙값 > 0, 부호 검정 p < 0.05).",
                  "columns": [{"key": "r1", "label": "rank-1 노출 중앙값(범위)"}, {"key": "lo", "label": "LoRA 노출 중앙값(범위)"},
                              {"key": "n", "label": "LoRA가 큰 규칙"}, {"key": "lr", "label": "log 비 중앙값"}, {"key": "p", "label": "부호 검정"},
                              {"key": "v", "label": "B1(묶음)"}, {"key": "t", "label": "진단 시간", "sub": "보조, FLOPs는 각 result.json"}],
                  "groups": [{"label": "묶음", "rows": brows}]},
                 {"title": "탐색(등록 안 함): LoRA 노출을 어댑터의 입력별로 나눔(규칙 중앙값)", "caption": "down_proj 입력에 놓인 부분은 rank-1과 같은 크기다.",
                  "columns": [{"key": "attn_in", "label": "attention q·k·v 입력"}, {"key": "o_in", "label": "o_proj 입력"}, {"key": "mlp_in", "label": "MLP gate·up 입력"},
                              {"key": "down_in", "label": "down_proj 입력"}, {"key": "r1", "label": "(견줌) rank-1, down_proj 입력"}],
                  "groups": [{"label": "묶음", "rows": xrows}]},
                 {"title": "B2와 C1: rank-1 안에서 규칙별 손실을 맞히는가", "caption": "B2: Spearman(노출, λ0 = 100에서 잃은 쌓은 점수) < 0, 넷 중 셋. C1: Spearman(병합 잔차, 유지율) < −0.3, 넷 중 셋. 단독 0인 규칙은 C1에서 뺐다.",
                  "columns": [{"key": "b2", "label": "B2 Spearman"}, {"key": "c1", "label": "C1 Spearman"}, {"key": "c1a", "label": "C1 보조: 잔차 대 (쌓은 − 단독)"},
                              {"key": "res", "label": "잔차 중앙값"}], "groups": [{"label": "묶음", "rows": bcrows}]}],
      "verdict": {"registered": "앵커 계획 §12-05 09:41 B·C(결과 0개; 10:1x·10:3x 못박음): B1 네 묶음 모두, B2 셋 이상, C1 셋 이상.",
                  "result": "B1 섬, B2·C1 서지 않음",
                  "detail": "B1 4 / 4: LoRA 노출이 rank-1의 5.2 ~ 5.9배(같은 규칙 140쌍 모두 LoRA가 큼). 탐색: down_proj 입력에 놓인 LoRA 부분은 0.055 ~ 0.064로 rank-1(0.055 ~ 0.063)과 같고, residual stream을 받는 모듈은 0.28 ~ 0.61이다. B2 2 / 4(+0.11, +0.03, −0.08, −0.14), C1 0 / 4(−0.14, +0.12, +0.02, +0.01): 합치기 전에 충돌을 미리 알리는 지표는 얻지 못했다.",
                  "src": SRC_RE},
      "src": ["앵커 계획 §12-05 09:41 B·C, 10:54, 10:59, 11:05, 11:09, 11:10, 11:20"]})

# ======================================================================= 9. D
frows, crows2 = [], []
for b in BUNDLES:
    X = RF["bundles"][b]
    for arm, lbl, key in (("awc", "awc (무게 없음)", "ood_awc_primary"), ("awf", "awf (서식 무게)", "ood_awf_primary")):
        o = X[key]
        pv = X[f"{arm}_primary_values"]
        frows.append(row("ours", f"{lbl} · {b}", {
            "l0": c(str(int(X[f"primary_{arm}"])), SRC_RF), "fk": c(f(o["chat_format_kl"], 3), SRC_RF), "ck": c(f(o["chat_content_kl"], 3), SRC_RF),
            "fa": c(f(o["chat_format_agree"], 3), SRC_RF), "pc": c(f(o["ppl_pct"]["chat"], 1, True), SRC_RF),
            "kh": c(f(o["kl"]["chat"], 3), SRC_RF), "kw": c(f(o["kl"]["wiki"], 3), SRC_RF), "kc": c(f(o["kl"]["code"], 3), SRC_RF), "km": c(f(o["kl"]["math"], 3), SRC_RF),
            "raw": c(f(pv["raw_test"]), SRC_RF), "ppl": c(f(pv["ppl_pct"], 2, True), SRC_RF), "mmlu": c(f(pv["mmlu"], 1, True), SRC_RF),
            "gk": c(f(pv["general_kept"], 4), SRC_RF)}, [X["run"] if arm == "awf" else f"1.1_RMA_{b}_v9regmean_awc", o["run"]], b))
    l0 = X["ood_l0"]
    fm = FMT[f"{b}|awc|l0"]
    frows.append(row("ref", f"(참고) λ0 = 0 · {b}", {
        "l0": c("0", SRC_RF), "fk": c(f(fm["format"]["kl_mean"], 3), SRC_FMT), "ck": c(f(fm["content"]["kl_mean"], 3), SRC_FMT),
        "fa": c(f(fm["format"]["argmax_agree"], 3), SRC_FMT), "pc": c(f(l0["ppl_pct"]["chat"], 1, True), SRC_RF),
        "kh": c(f(l0["kl"]["chat"], 3), SRC_RF), "kw": c(f(l0["kl"]["wiki"], 3), SRC_RF), "kc": c(f(l0["kl"]["code"], 3), SRC_RF), "km": c(f(l0["kl"]["math"], 3), SRC_RF),
        "raw": {"v": "—"}, "ppl": {"v": "—"}, "mmlu": {"v": "—"}, "gk": {"v": "—"}}, [l0["run"]], b))
    crows2.append(row(None, b, {"pri": c(f"awf {int(X['primary_awf'])}, awc {int(X['primary_awc'])}" + (" (다름)" if X['primary_awf'] != X['primary_awc'] else ""), SRC_RF),
                                  "d1": c(f"{f(X['D1_ratio_format_kl'], 3)} {'선다' if X['D1_bundle'] else '서지 않는다'}", SRC_RF),
                                  "d2": c(f"{f(X['D2_paired_raw']['mean_d'], 3, True)}, {sign(X['D2_paired_raw']['sign_test'])} {'선다' if X['D2_bundle'] else '서지 않는다'}", SRC_RF),
                                  "wf": c(f(X["format_weight"]["w_f"], 2), SRC_RF, f"서식 줄 {X['format_weight']['rows_chat_format']}개 / 대화 줄 {X['format_weight']['rows_chat']:,}")},
                      [X["run"]], b))
save({"id": "merge_anchor_fmt", "version": "1.1-rmanchor2", "order": 30, "tab": "앵커 D: 서식 무게",
      "title": "D. 채팅 서식 자리에 무게를 준 앵커 (v9regmean_awf)",
      "question": "섞은 앵커로도 남는 채팅 변화가 서식 토큰에 몰려 있으므로, 앵커 Gram에서 서식 입력 줄에 무게를 주면 그 변화가 절반 아래로 주는가. 대가로 규칙을 얼마나 잃는가.",
      "example": "대화 앵커 32,768줄 가운데 서식 입력 줄 910개에 w_f = 35.01을 주어, 서식 줄의 무게 합이 대화 앵커 무게의 절반이 되게 한다. G_text = Σ w x xᵀ ÷ Σ w.",
      "same": ["awc와 같은 앵커 글·토큰 수, λ0 격자, 주 값 고르는 규칙, 묶음, 측정 글(P3과 같음)", "λ0 = 0 편집이 awc 실행과 같음(sha256)", "cs103 RTX PRO 6000"],
      "varied": ["앵커 Gram에서 서식 입력 줄의 무게(awc 1, awf 35.01)", "그 결과로 고른 주 값 λ0(두 묶음에서 다름)"],
      "metric_notes": "D1: awf 주 값의 채팅 서식 토큰 KL ≤ 0.5 × awc 주 값의 것(넷 중 셋). D2: 주 값끼리 규칙별 쌓은 점수 차이 평균(awf − awc) ≥ −0.05(넷 중 셋).",
      "basis_warnings": ["I_N20과 II_N50은 주 값 λ0가 다르다(awf 300, awc 100). 이 두 묶음의 차이는 무게만의 효과가 아니다. 두 팔의 λ0가 같은 II_N20·I_N50이 무게만의 효과다(서식 KL 비 0.52, 0.55).",
                         "λ0 = 0 행의 서식·내용 토큰 KL은 판독기 --awf가 내지 않아 같은 실행의 ood_eval.json에서 직접 읽었다(P3 표 09:57과 같은 값이다. 계획 문서 §12-05 12:1x 바로잡음이 이 값을 확인했다)."],
      "tables": [{"title": "주 값끼리의 값", "caption": "같게 둔 것: 위 '같게 둔 것'. 다르게 둔 것: 서식 줄 무게와 주 값 λ0.",
                  "columns": [{"key": "l0", "label": "주 값 λ0"}, {"key": "fk", "label": "채팅 서식 토큰 KL"}, {"key": "ck", "label": "채팅 내용 토큰 KL"},
                              {"key": "fa", "label": "서식 토큰 예측 일치"}, {"key": "pc", "label": "채팅 ppl 변화%"}, {"key": "kh", "label": "KL 채팅"},
                              {"key": "kw", "label": "KL 위키"}, {"key": "kc", "label": "KL 코드"}, {"key": "km", "label": "KL 수학"},
                              {"key": "raw", "label": "쌓은 test 점수"}, {"key": "ppl", "label": "위키 test Δppl%"}, {"key": "mmlu", "label": "MMLU 점"},
                              {"key": "gk", "label": "general_kept"}], "groups": [{"label": "팔 · 묶음", "rows": frows}]},
                 {"title": "D1·D2 묶음별", "caption": "", "columns": [{"key": "pri", "label": "주 값 λ0"}, {"key": "d1", "label": "D1: 서식 KL 비(awf ÷ awc)"},
                                                                    {"key": "d2", "label": "D2: 쌓은 점수 짝 차이(awf − awc)"}, {"key": "wf", "label": "w_f"}],
                  "groups": [{"label": "묶음", "rows": crows2}]}],
      "verdict": {"registered": "앵커 계획 §12-05 09:57 D(결과 0개; 10:0x·10:3x 못박음): D1, D2 각각 넷 중 셋 이상. D1이 서지 않으면 '서식 자리에 무게를 주면 채팅이 지켜진다'를 접는다.",
                  "result": "D1 서지 않음, D2 섬",
                  "detail": "D1 2 / 4(선 두 묶음은 모두 awf의 λ0가 300으로 더 큰 묶음). 같은 λ0에서 서식 토큰 KL은 45 ~ 48 % 준다. D2 3 / 4(규칙 쪽 값 0.03 ~ 0.05, N = 50 두 묶음에서 내린 규칙 6, 오른 규칙 0 ~ 1). 어느 묶음에서도 채팅 ppl 변화가 −22 % 아래로 줄지 않았다(앵커 없음 −66 ~ −71 %, awc −44 ~ −54 %, awf −22 ~ −37 %).",
                  "src": SRC_RF},
      "src": ["앵커 계획 §12-05 09:57 D, 10:0x, 10:1x, 10:37, 11:19, 11:27, 11:32, 11:38, 11:43"]})
