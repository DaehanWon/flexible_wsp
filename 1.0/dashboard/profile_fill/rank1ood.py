#!/usr/bin/env python3
"""Experiment F (rank-1 anchored arm measured off-wiki at every anchor weight, 1.1_RMAROOD_<bundle>_v9regmean_awc).

Writes 1.0/dashboard/profile_data/experiments/merge_anchor_rood.json from two reader calls on cs103 (read only):
    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 - --rank1ood' < 1.1/variants/1.1-rmanchor/1.0/ops/rmanchor_read.py
    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 - --loraood'  < (same file)   (LoRA-RegMean KLs of experiment E)
Runs on every publish (publish_profile.sh runs each profile_fill/*.py; watch_profile.sh publishes when a run finishes).
By hand (from the repo):
    python3 1.0/dashboard/profile_fill/rank1ood.py                       # read cs103, write the tab when it changed
    python3 1.0/dashboard/profile_fill/rank1ood.py --dry-run             # print a summary only
    python3 1.0/dashboard/profile_fill/rank1ood.py --from R.json L.json  # saved --rank1ood and --loraood outputs
Failing soft: a cs103 read that fails three times (10 s apart) writes nothing, keeps the previous tab and exits 1.
The reading texts below are copied from the record (plan §12-05 14:10, 14:11) and are shown only while the reader's verdicts
are the ones the record read (F1 holds, F2 holds); otherwise the tab shows the reader values only.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "1.0/dashboard/profile_data/experiments/merge_anchor_rood.json"
READER = REPO / "1.1/variants/1.1-rmanchor/1.0/ops/rmanchor_read.py"
GPU = "RTX PRO 6000"
SRC = "rmanchor_read.py --rank1ood · 앵커 계획 §12-05 13:15 F, 13:2x, 13:32, 13:53, 14:10, 14:11"
SRC_L = "rmanchor_read.py --loraood (실험 E)"
BUNDLES = ["I_N20", "II_N20", "I_N50", "II_N50"]
R1L = ["0", "1", "3", "10", "30", "100", "300"]
LOL = ["0", "1", "30", "300"]
RUNNING = "아직 없음(실행 중)"


def read(mode):
    err = ""
    for i in range(3):
        try:
            p = subprocess.run(["timeout", "240", "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "cs103",
                                f"cd /data/daehan/Flexible_WSP/1.0/runs && python3 - {mode}"],
                               stdin=open(READER, "rb"), capture_output=True)
            if p.returncode == 0 and p.stdout.strip():
                return json.loads(p.stdout.decode())
            err = f"rc {p.returncode}: {p.stderr.decode(errors='replace').strip()[-300:]}"
        except (ValueError, OSError) as ex:
            err = str(ex)[:300]
        print(f"rank1ood: cs103 read {mode} try {i + 1} failed ({err})", file=sys.stderr)
        time.sleep(10)
    raise SystemExit(f"rank1ood: cs103 read {mode} failed after 3 tries, previous tab kept ({err})")


def f(x, d=3, sign=False):
    if x is None:
        return None
    return (f"{{:+.{d}f}}" if sign else f"{{:.{d}f}}").format(x).replace("-", "−")


def e(x):
    return None if x is None else ("0" if x == 0 else f"{x:.2e}".replace("e+", "e").replace("e0", "e"))


def c(v, src=SRC, note=None):
    out = {"v": v if v is not None else "아직 없음", "src": src}
    if note:
        out["note"] = note
    return out


COLS = [{"key": "sc", "label": "쌓은 test 점수", "sub": "A 실행의 값(이 측정 아님), 넷째 자리 기록값"},
        {"key": "kw", "label": "위키 KL", "sub": "원래 ‖ 편집"}, {"key": "kc", "label": "코드 KL"}, {"key": "km", "label": "수학 KL"},
        {"key": "kh", "label": "채팅 KL"}, {"key": "pw", "label": "위키 Δppl%"}, {"key": "ph", "label": "채팅 Δppl%"},
        {"key": "fk", "label": "채팅 서식 토큰 KL"}, {"key": "ck", "label": "채팅 내용 토큰 KL"},
        {"key": "id", "label": "동일성", "sub": "rank-1: 1.1_RMA와 비트 같음, λ0 0·100은 P3 실행과도"},
        {"key": "dom", "label": "(값만) 지배 관계", "sub": "위키 KL·쌓은 점수 평면"}]
KEYS = [x["key"] for x in COLS]


def kl_cells(v, src):
    return {"kw": c(f(v["kl"]["wiki"], 4), src), "kc": c(f(v["kl"]["code"], 4), src), "km": c(f(v["kl"]["math"], 4), src),
            "kh": c(f(v["kl"]["chat"], 4), src), "pw": c(f(v["ppl_pct"]["wiki"], 2, True), src), "ph": c(f(v["ppl_pct"]["chat"], 1, True), src),
            "fk": c(f(v.get("chat_format_kl"), 3), src), "ck": c(f(v.get("chat_content_kl"), 3), src)}


def bundle_table(b, X, L):
    r1 = X.get("rank1") or {}
    pts = X.get("points") or {}
    dom_r1 = {str(int(x)) for x in ((X.get("F1_values") or {}).get("rank1_points_dominated_by_lora (value only)") or [])}
    nd_lo = {str(int(x)) for x in ((X.get("F1_values") or {}).get("lora_l0_not_dominated") or [])}
    rows = []
    for l in R1L:
        v = (r1.get("values") or {}).get(l) if r1.get("judged") else None
        if v:
            cells = kl_cells(v, SRC)
            cells["sc"] = c(f(v["raw_test"], 4), SRC, "1.1_RMA grid 값")
            idn = (r1.get("identity") or {}).get(l) or {}
            txt = "같음(비트)" if idn.get("validation_bit_equal") and idn.get("wiki_test_bit_equal") else ("같음(1e-6 안)" if idn.get("ok") else "다름")
            sv = (r1.get("saved_npz_measurement") or {}).get(l)
            if sv:
                txt += "; P3 값과 " + ("같음(비트, 글 " + str(sv.get("sequences_compared")) + "개 합)" if sv.get("headline_bit_equal") and sv.get("sequence_sums_bit_equal") else f"차이 {sv.get('headline_max_rel_diff')}")
            cells["id"] = c(txt)
            cells["dom"] = c("LoRA 점에 지배당함" if l in dom_r1 else "지배당하지 않음")
            st = "끝"
        else:
            cells = {k: {"v": RUNNING} for k in KEYS}
            st = "도는 중"
        rows.append({"tag": "ours", "name": f"rank-1 + awc 앵커, λ0 = {l}" + (" (앵커 없음)" if l == "0" else " (등록 주 값)" if l == "100" else ""),
                     "desc": "", "gpu": GPU, "runs": [r1.get("run") or f"1.1_RMAROOD_{b}_v9regmean_awc"], "n": b, "status": st,
                     "basis_diff": None, "cells": cells})
    lrows = []
    lo = (L.get("bundles") or {}).get(b, {}).get("lora") or {}
    for l in LOL:
        v = (lo.get("values") or {}).get(l) if lo.get("judged") else None
        p = (pts.get("lora") or {}).get(l)
        if v and p:
            cells = kl_cells(v, SRC_L)
            cells["sc"] = c(f(p[1], 4), SRC, "λ0 = 0: GSCALE lora2rm 규칙별 평균(반올림 없음), 그 밖: 1.1_RMALG grid 값")
            idn = (lo.get("identity") or {}).get(l) or {}
            cells["id"] = c("E에서 확인: RMALG·GSCALE과 " + ("같음(비트)" if idn.get("validation_bit_equal") and idn.get("wiki_test_bit_equal") else "1e-6 안"), SRC_L)
            cells["dom"] = c("rank-1 점에 지배당하지 않음" if l in nd_lo else "rank-1 점에 지배당함")
            st = "끝"
        else:
            cells = {k: {"v": RUNNING} for k in KEYS}
            st = "도는 중"
        lrows.append({"tag": "base", "name": f"LoRA-RegMean + awc 앵커, λ0 = {l}" + (" (앵커 없음)" if l == "0" else ""), "desc": "", "gpu": GPU,
                      "runs": [lo.get("run") or f"1.1_RMALOOD_{b}_lora2rm"], "n": b, "status": st, "basis_diff": None, "cells": cells})
    return {"title": f"두 팔의 모든 λ0: {b}",
            "caption": "같게 둔 것: 묶음의 규칙·세션, 측정 글과 측정 코드(ood_eval.py 056e01d), 앵커 글(위키 + 대화 65,536 토큰), 설치 꼴(bf16 가중치 쓰기), GPU 종류. 다르게 둔 것: 편집 방법(rank-1을 합쳐 down_proj에만 씀 대 LoRA rank 8을 합쳐 일곱 모듈 × 34층에 씀), λ0 점(rank-1 일곱, LoRA 넷). 쌓은 test 점수 열은 이 측정이 아니라 A의 실행 값이다(rank-1은 1.1_RMA, LoRA는 λ0 = 0이 GSCALE lora2rm, 나머지가 1.1_RMALG). LoRA의 KL은 실험 E의 측정이다.",
            "columns": COLS, "groups": [{"label": "rank-1 RegMean + awc 앵커 (v9regmean_awc_ood, 이 실험)", "rows": rows},
                                        {"label": "LoRA-RegMean + awc 앵커 (실험 E에서 잰 값)", "rows": lrows}]}


READ = ("F에서 읽은 것(기록 §12-05 14:10, 배수는 14:11 바로잡음대로). "
        "1. A의 '파레토' 그림은 가로축이 위키 Δppl의 크기였기 때문에 나온 것이다. 가로축을 위키 KL로 바꾸면 A에서 '7 / 7 지배'였던 I_N50에서도 LoRA 점은 하나도 지배당하지 않는다. 지배 관계는 거꾸로다. "
        "2. rank-1 앵커가 차지하는 구역은 하나다: 사슬 I에서 LoRA가 닿지 못하는 높은 점수. I_N50에서 rank-1은 0.51 ~ 0.63을 내고(LoRA 최고 0.485) 그 값으로 위키 KL을 0.048 ~ 0.18 낸다(LoRA(1)은 0.015). I_N20에서는 0.52 ~ 0.54(LoRA 최고 0.501)에 위키 KL 0.08 ~ 0.22다. 점수를 0.015 ~ 0.147 더 얻고, LoRA의 최고점(λ0 = 1)에 견주면 위키 KL을 3.2 ~ 27.6배 내는 맞바꿈이다(앵커 없는 LoRA-RegMean에 견주면 2.2 ~ 17.4배). 사슬 II에는 이 구역이 없다. "
        "3. 같은 λ0에서 rank-1 쪽 KL은 네 종류 글 모두에서, 네 묶음 모두에서 LoRA 쪽보다 크다(λ0 = 0, 1, 30, 300의 64칸 모두). 앵커 무게를 300까지 올린 rank-1의 위키 KL(0.010 ~ 0.017)이 앵커 없는 LoRA-RegMean(0.013 ~ 0.025)과 비슷하다. "
        "4. 채팅도 같다. 앵커 없는 것끼리 견주면 rank-1의 채팅 KL(0.19 ~ 0.24)이 LoRA(0.07 ~ 0.11)의 1.9 ~ 3.3배이고, 형식 토큰 KL은 1.3 ~ 1.6 대 0.58 ~ 0.80이다. E에서 '채팅만 LoRA가 더 크다'고 한 것은 rank-1에만 앵커(대화 글 포함)를 건 견줌이었다. "
        "5. 왜 rank-1을 합친 쪽이 일반 글을 더 움직이는지는 이 실험이 답하지 않는다. B의 노출 진단(편집별 모듈 출력)으로는 설명되지 않는다. 그 값으로는 LoRA 편집이 앵커 글에 더 반응한다.")
UNROUNDED = ("반올림 없는 읽기(13:32에 미리 정해 나란히 적음): 규칙별 점수를 반올림 없이 평균하면 I_N50의 rank-1 λ0 = 100(0.48504)이 LoRA 최고(0.48497)를 0.00007 넘고, "
             "그 점의 위키 KL은 0.0290으로 문턱 0.0429보다 작다. 이 읽기로는 F2가 I_N50에서 서지 않는다. 판정은 등록대로 넷째 자리 값으로 했다(결과를 본 뒤에 둘 사이에서 고르지 않음).")


def build(R, L):
    B = R.get("bundles") or {}
    done = all((B.get(b, {}).get("rank1") or {}).get("state") == "done" for b in BUNDLES)
    tables = [bundle_table(b, B.get(b, {}), L) for b in BUNDLES]
    frows = []
    for b in BUNDLES:
        X = B.get(b, {})
        F1v, F2v = X.get("F1_values") or {}, X.get("F2_values") or {}
        lo0 = ((X.get("points") or {}).get("lora") or {}).get("0")
        dom = F1v.get("rank1_points_dominated_by_lora (value only)") or []
        if X.get("F2_bundle") is None:
            f2 = "대상 아님(사슬 II)" if b.startswith("II") else (RUNNING if not done else "아직 없음")
        else:
            above = F2v.get("rank1_points_above") or {}
            ratios = ", ".join(f"λ0 = {l}: {f(v[0] / lo0[0], 1)}배" for l, v in above.items()) if lo0 else ""
            f2 = f"LoRA 최고 {f(F2v.get('lora_highest_score'), 3)}, 문턱 {f(F2v.get('threshold_wiki_kl'), 4)}. {ratios} → {'선다' if X['F2_bundle'] else '서지 않는다'}"
        frows.append({"tag": None, "name": b, "desc": "", "gpu": GPU, "runs": [(X.get("rank1") or {}).get("run") or ""], "n": b,
                      "status": "끝" if X.get("F1_bundle") is not None else "도는 중", "basis_diff": None, "cells": {
                          "f1": c(f"{F1v.get('lora_points_not_dominated')} / 4 → {'든다' if X['F1_bundle'] else '들지 않는다'}") if X.get("F1_bundle") is not None else {"v": RUNNING},
                          "dv": c(f"{len(dom)} / 7" + (f" (λ0 = {', '.join(str(int(x)) for x in dom)})" if 0 < len(dom) < 7 else "")) if X.get("F1_bundle") is not None else {"v": RUNNING},
                          "f2": c(f2) if X.get("F2_bundle") is not None else {"v": f2}}})
    frows.append({"tag": None, "name": "반올림 없는 읽기(I_N50)", "desc": "13:32에 미리 정한 대로 나란히 적음, 판정에 쓰지 않음", "gpu": GPU, "runs": [], "n": "I_N50",
                  "status": "끝" if done else "아직 없음", "basis_diff": None, "cells": {
                      "f1": {"v": "—"}, "dv": {"v": "—"},
                      "f2": c("rank-1 λ0 = 100 0.48504 > LoRA 최고 0.48497(차이 0.00007), 위키 KL 0.0290 < 문턱 0.0429 → 이 읽기로는 I_N50에서 서지 않음", "앵커 계획 §12-05 13:32, 14:10")}})
    tables.append({"title": "F의 최종 표",
                   "caption": "F1: 네 묶음 중 셋 이상에서 LoRA 네 점 가운데 셋 이상이 rank-1 일곱 점 어느 것에도 지배당하지 않음. F2: 사슬 I 두 묶음 모두에서, 쌓은 점수가 LoRA 네 점의 최고보다 엄격히 높은 rank-1 점은 모두 위키 KL이 앵커 없는 LoRA-RegMean의 2배 이상(그런 점이 없으면 서지 않음). 점수는 넷째 자리 기록값(등록 읽기). 가운데 열은 값만 적는다(예측 아님).",
                   "columns": [{"key": "f1", "label": "F1: 지배당하지 않는 LoRA 점"}, {"key": "dv", "label": "(값만) LoRA 점에 지배당하는 rank-1 점"},
                               {"key": "f2", "label": "F2: LoRA 최고를 넘는 rank-1 점의 위키 KL ÷ 앵커 없는 LoRA 위키 KL"}],
                   "groups": [{"label": "묶음", "rows": frows}]})
    crow = []
    for b in BUNDLES:
        r1 = (B.get(b, {}).get("rank1") or {})
        fl = r1.get("flops_lm") or {}
        mf = r1.get("merge_flops") or {}
        ok = bool(fl)
        crow.append({"tag": "ours", "name": b, "desc": "", "gpu": GPU, "runs": [r1.get("run") or ""], "n": b, "status": "끝" if ok else "도는 중",
                     "basis_diff": None, "cells": {
                         "tot": c(e(fl.get("total"))) if ok else {"v": RUNNING},
                         "per": c(e(fl.get("per_lambda_measurement"))) if ok else {"v": RUNNING},
                         "ood": c(e(fl.get("ood_forward"))) if ok else {"v": RUNNING},
                         "mrg": c(e(mf.get("one_lambda"))) if mf else {"v": RUNNING},
                         "gh": c(f(r1.get("gpu_hours"), 2)) if r1.get("gpu_hours") is not None else {"v": RUNNING}}})
    tables.append({"title": "비용(FLOPs, 언어 모델만)",
                   "caption": "by_arm.v9regmean_awc_ood.flops_lm, N = 3,880,263,168. result.json 맨 위 flops는 vision tower를 넣은 다른 basis라 쓰지 않는다. 이 합에는 원래 모델의 validation 창 24,600 토큰(약 1.9e14)과 세션·기준 일반 평가의 forward가 빠져 있다. GPU-시간은 보조.",
                   "columns": [{"key": "tot", "label": "이 팔 전체 FLOPs"}, {"key": "per", "label": "위키 밖 측정 하나(λ0 하나)"},
                               {"key": "ood", "label": "위키 밖 측정 일곱 번 합"}, {"key": "mrg", "label": "합치기, λ0 하나"},
                               {"key": "gh", "label": "GPU-시간", "sub": "보조"}],
                   "groups": [{"label": "묶음", "rows": crow}]})
    F1, F2 = R.get("F1") or {}, R.get("F2") or {}

    def vt(h):
        return {True: "선다", False: "서지 않는다"}.get(h, "판정 안 됨" if done else "아직 없음")
    if F1.get("holds") is None and F2.get("holds") is None and not done:
        res = "아직 없음"
    else:
        res = f"F1 {vt(F1.get('holds'))}({F1.get('n_meeting')} / 4), F2 {vt(F2.get('holds'))}(사슬 I {sum(1 for v in (F2.get('per_bundle') or {}).values() if v)} / 2, 등록한 넷째 자리 읽기)"
    detail = f"판독기 값: F1 조건 채운 묶음 {F1.get('n_meeting')} / 읽은 {F1.get('n_read')}, F2 묶음별 {F2.get('per_bundle')}. " + UNROUNDED
    if F1.get("holds") is True and F2.get("holds") is True:
        detail += " " + READ
    exp = {"id": "merge_anchor_rood", "version": "1.1-rmanchor4", "order": 10, "tab": "앵커 F: rank-1 KL 전부",
           "title": "F. rank-1 섞은 앵커의 λ0별 위키 밖 측정: (위키 KL, 쌓은 점수) 평면에 두 팔을 겹친다 (1.1_RMAROOD)",
           "question": "마지막 빈칸이다. rank-1 섞은 앵커의 KL은 λ0 = 0과 100(끝난 실행이 저장한 두 편집)에만 있어서, (위키 KL, 쌓은 점수) 평면에 두 팔의 곡선을 겹칠 수 없었다. 같은 셈으로 λ0 = 0, 1, 3, 10, 30, 100, 300의 합친 편집을 다시 만들어 E와 같은 측정으로 잰다.",
           "same": ["묶음의 규칙·세션·문항(test 문항은 다시 채점하지 않음)", "rank-1 합치기의 셈: 1.1_RMA 실행과 같은 함수(validation ppl·위키 test ppl이 일곱 λ0 모두 비트 같음, 저장 npz sha256 같음)",
                    "측정 글과 측정 코드(ood_eval.py 056e01d), 설치 꼴(bf16 가중치 쓰기, EvalTarget.set_stack)", "앵커 글(awc 65,536 토큰)", "cs103 RTX PRO 6000"],
           "varied": ["E의 LoRA 점과 견줄 때: 편집 방법(rank-1 down_proj 대 LoRA rank 8 일곱 모듈 × 34층)", "λ0 점(rank-1 일곱 대 LoRA 넷: 0, 1, 30, 300)",
                      "쌓은 점수의 출처: 이 측정이 아니라 A 실행(rank-1은 1.1_RMA의 각 λ0 행, LoRA는 λ0 = 0이 GSCALE lora2rm, 나머지가 1.1_RMALG)"],
           "metric_notes": "점 = (위키 KL, 쌓은 test 점수). 위키 KL = 위키 49창 50,176 자리의 KL(원래 ‖ 편집) 평균. 한 점이 지배당함 = 다른 팔의 점 가운데 위키 KL이 같거나 작고 점수가 같거나 높으며 하나는 엄격한 점이 있음. 그림(산점도)은 이 페이지의 그림 틀이 막대만 그려 넣지 않았다. 표의 '(값만) 지배 관계' 열이 같은 내용이다.",
           "basis_warnings": ["쌓은 점수 열은 A 실행의 값이고 이 측정이 아니다. rank-1 점수는 넷째 자리로 기록된 값이라 I_N20 λ0 = 0은 0.5355로 적힌다(기록의 F 표는 0.536, A 표는 0.535로 적었다).",
                              "F2는 등록대로 넷째 자리 점수로 판정했다. 반올림 없는 읽기는 결과가 다르다(최종 표의 마지막 줄).",
                              "비용은 flops_lm.total(언어 모델만)이다. 맨 위 flops는 vision tower를 포함한 다른 basis다."],
           "tables": tables,
           "verdict": {"registered": "앵커 계획 §12-05 13:15 F(결과 0개, 예측은 바꾸지 않음; 13:32 F2 반올림 못박음): F1 네 묶음 중 셋 이상에서 LoRA 네 점 가운데 셋 이상이 rank-1 일곱 점 어느 것에도 지배당하지 않는다. F2 사슬 I 두 묶음 모두에서 LoRA 최고 점수를 엄격히 넘는 rank-1 점은 모두 위키 KL이 앵커 없는 LoRA-RegMean의 2배 이상이다.",
                       "rule": R.get("rule"), "result": res, "detail": detail, "src": SRC},
           "src": ["records/results/2026-12-05_1.1_RegMean_앵커_계획.md §12-05 13:15 F ~ 14:11 바로잡음", "1.0/dashboard/profile_fill/rank1ood.py"]}
    return exp, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from", dest="src", nargs=2)
    a = ap.parse_args()
    if a.src:
        R, L = (json.loads(Path(x).read_text()) for x in a.src)
    else:
        R, L = read("--rank1ood"), read("--loraood")
    if not isinstance(R, dict) or "bundles" not in R or not isinstance(L, dict) or "bundles" not in L:
        raise SystemExit("rank1ood: reader output without 'bundles', previous tab kept")
    exp, res = build(R, L)
    if a.dry_run:
        print("result", res)
        return
    text = json.dumps(exp, ensure_ascii=False, indent=1) + "\n"
    changed = not OUT.exists() or OUT.read_text(encoding="utf-8") != text
    if changed:
        OUT.write_text(text, encoding="utf-8")
    print(f"rank1ood: result {res}; tab {'written' if changed else 'unchanged'}")


if __name__ == "__main__":
    main()
