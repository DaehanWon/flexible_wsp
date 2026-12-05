#!/usr/bin/env python3
"""Experiment E (LoRA-RegMean off-wiki measurement, 1.1_RMALOOD_<bundle>_lora2rm) for the public dashboard.

Writes 1.0/dashboard/profile_data/experiments/merge_anchor_lood.json from the reader
    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 - --loraood' < 1.1/variants/1.1-rmanchor/1.0/ops/rmanchor_read.py
and, once all four runs are read, the status/result line of version 1.1-rmanchor3 in profile_data/versions.json
(only the reader's verdict fields, no reading). Standard library only. cs103 is read only.

publish_profile.sh runs every profile_fill/*.py before each build, and watch_profile.sh calls publish_profile.sh whenever a
run finishes, so this refreshes on its own. By hand (from the repo):
    python3 1.0/dashboard/profile_fill/loraood.py              # read cs103, write the tab (only when it changed)
    python3 1.0/dashboard/profile_fill/loraood.py --dry-run    # read and print a summary, write nothing
    python3 1.0/dashboard/profile_fill/loraood.py --from F.json  # use a saved reader output instead of ssh
Failing soft: when the cs103 read fails three times (10 s apart) or the output is not JSON, nothing is written (the previous
tab stays) and the script exits 1 (publish_profile.sh then logs 'fill failed' and builds anyway).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "1.0/dashboard/profile_data/experiments/merge_anchor_lood.json"
VERS = REPO / "1.0/dashboard/profile_data/versions.json"
READER = REPO / "1.1/variants/1.1-rmanchor/1.0/ops/rmanchor_read.py"
VID = "1.1-rmanchor3"
GPU = "RTX PRO 6000"
SRC = "rmanchor_read.py --loraood · 앵커 계획 §12-05 11:50 E, 12:2x 덧붙임, 12:28"
BUNDLES = ["I_N20", "II_N20", "I_N50", "II_N50"]
LAMS = ["0", "1", "30", "300"]
RUNNING = "아직 없음(실행 중)"
DOM = (("wiki", "위키"), ("code", "코드"), ("math", "수학"), ("chat", "채팅"))


def read_reader():
    err = ""
    for i in range(3):
        try:
            p = subprocess.run(["timeout", "240", "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "cs103",
                                "cd /data/daehan/Flexible_WSP/1.0/runs && python3 - --loraood"],
                               stdin=open(READER, "rb"), capture_output=True)
            if p.returncode == 0 and p.stdout.strip():
                return json.loads(p.stdout.decode())
            err = f"rc {p.returncode}: {p.stderr.decode(errors='replace').strip()[-300:]}"
        except (ValueError, OSError) as e:
            err = str(e)[:300]
        print(f"loraood: cs103 read try {i + 1} failed ({err})", file=sys.stderr)
        time.sleep(10)
    raise SystemExit(f"loraood: cs103 read failed after 3 tries, previous tab kept ({err})")


def f(x, d=3, sign=False):
    if x is None:
        return None
    if d == 2 and x != 0 and abs(x) < 0.005:
        d = 3
    return (f"{{:+.{d}f}}" if sign else f"{{:.{d}f}}").format(x).replace("-", "−")


def e(x):
    return None if x is None else ("0" if x == 0 else f"{x:.2e}".replace("e+", "e").replace("e0", "e"))


def c(v, note=None):
    out = {"v": v if v is not None else "아직 없음", "src": SRC}
    if note:
        out["note"] = note
    return out


COLS = ([{"key": f"k_{k}", "label": f"KL {l}", "sub": "원래 ‖ 편집, 자리 평균"} for k, l in DOM]
        + [{"key": f"p_{k}", "label": f"{l} ppl 변화%"} for k, l in DOM]
        + [{"key": "agree", "label": "argmax 일치", "sub": "위키 / 코드 / 수학 / 채팅"},
           {"key": "fk", "label": "채팅 서식 토큰 KL", "sub": "1,513개"}, {"key": "ck", "label": "채팅 내용 토큰 KL", "sub": "48,663개"},
           {"key": "fa", "label": "서식 토큰 일치"}, {"key": "ca", "label": "내용 토큰 일치"},
           {"key": "idv", "label": "동일성: validation ppl", "sub": "이 실행 / RMALG, 상대 1e-6"},
           {"key": "idw", "label": "동일성: 위키 test ppl", "sub": "이 실행 / RMALG(λ0>0)·GSCALE lora2rm(λ0=0)"}])
KEYS = [x["key"] for x in COLS]


def value_cells(v):
    out = {f"k_{k}": c(f(v["kl"].get(k), 4)) for k, _ in DOM}
    out.update({f"p_{k}": c(f(v["ppl_pct"].get(k), 2, True)) for k, _ in DOM})
    out["agree"] = c(" / ".join(f(v["agree"].get(k), 3) or "—" for k, _ in DOM))
    out.update({"fk": c(f(v.get("chat_format_kl"), 3)), "ck": c(f(v.get("chat_content_kl"), 3)),
                "fa": c(f(v.get("chat_format_agree"), 3)), "ca": c(f(v.get("chat_content_agree"), 3))})
    return out


def lora_rows(b, lo):
    rows = []
    st = lo.get("state")
    done = st == "done" and lo.get("judged")
    for l in LAMS:
        name = f"LoRA-RegMean + awc 앵커, λ0 = {l}" + (" (앵커 없음 = lora2rm)" if l == "0" else "")
        v = (lo.get("values") or {}).get(l)
        idn = (lo.get("identity") or {}).get(l) or {}
        if done and v:
            cells = value_cells(v)
            vp, wp = idn.get("validation_ppl") or [None, None], idn.get("wiki_test_ppl") or [None, None]
            cells["idv"] = c(f"{f(vp[0], 6)} / {f(vp[1], 6)}" + (" 같음(비트)" if idn.get("validation_bit_equal") else ""),
                             f"상대 차이 {idn.get('validation_rel_diff')}")
            cells["idw"] = c(f"{f(wp[0], 6)} / {f(wp[1], 6)}" + (" 같음(비트)" if idn.get("wiki_test_bit_equal") else ""),
                             f"{idn.get('wiki_test_source')}; 상대 차이 {idn.get('wiki_test_rel_diff')}")
            status = "끝"
        elif st == "done" and not lo.get("judged"):
            why = "; ".join(lo.get("why_not_judged") or []) or "판독기가 읽지 않음"
            cells = {k: {"v": f"읽지 않음({why})", "src": SRC} for k in KEYS}
            status = "끝"
        else:
            cells = {k: {"v": RUNNING} for k in KEYS}
            status = "도는 중"
        rows.append({"tag": "base", "name": name, "desc": "", "gpu": GPU, "runs": [lo.get("run") or f"1.1_RMALOOD_{b}_lora2rm"],
                     "n": f"{b}", "status": status, "basis_diff": None, "cells": cells})
    return rows


def rank1_rows(b, r1):
    rows = []
    for key, lbl in (("awc_l0", "rank-1 RegMean, 앵커 없음(λ0 = 0)"), ("awc_pri", "rank-1 + awc 앵커, 등록 주 값"),
                     ("awf_pri", "rank-1 + awf(서식 무게) 앵커, 주 값")):
        x = r1.get(key) or {}
        if x.get("usable"):
            cells = value_cells(x)
            lbl2 = f"{lbl} λ0 = {int(x['lambda0'])}" if key != "awc_l0" else lbl
        else:
            cells = {k: {"v": "아직 없음"} for k in KEYS}
            lbl2 = lbl
        cells["idv"] = {"v": "—", "note": "이미 끝난 실행의 저장 편집(npz)을 쟀다"}
        cells["idw"] = {"v": "—"}
        rows.append({"tag": "ours", "name": lbl2, "desc": "", "gpu": GPU, "runs": [x.get("run") or ""], "n": b,
                     "status": "끝" if x.get("usable") else "아직 없음", "basis_diff": None, "cells": cells})
    return rows


GRID = REPO / "1.0/dashboard/profile_data/experiments/merge_anchor_grid.json"


def a_scores():
    """stacked test scores from the A tab (RMALG / RMA runs): {(bundle, 'lora'|'rank1', lambda0): value str}"""
    out = {}
    try:
        G = json.loads(GRID.read_text(encoding="utf-8"))
        for t in G["tables"]:
            if not t["title"].startswith("두 곡선: "):
                continue
            b = t["title"].split(": ")[1]
            for g in t["groups"]:
                arm = "lora" if g["label"].startswith("LoRA") else "rank1"
                for r in g["rows"]:
                    out[(b, arm, r["name"].split("= ")[1])] = r["cells"]["raw"]["v"]
    except Exception:                                    # noqa: BLE001  (missing A tab: cells say so)
        pass
    return out


def side_tables(B):
    """record 13:08 '값으로만 적는 것': LoRA lambda0 0 and 30 vs rank-1 awc primary; KL from this reader, score from the A tab"""
    S = a_scores()
    tabs = []
    for l in ("0", "30"):
        rows = []
        for b in BUNDLES:
            lo, rp = B[b]["lora"], B[b]["rank1"].get("awc_pri") or {}
            v = (lo.get("values") or {}).get(l) if lo.get("judged") else None
            cells = {}
            for k, lbl in DOM:
                cells[f"k_{k}"] = c(f"{f(v['kl'][k], 3)} 대 {f(rp['kl'][k], 3)}") if v and rp.get("usable") else {"v": RUNNING}
            sl, sr = S.get((b, "lora", l)), S.get((b, "rank1", str(int(rp.get("lambda0") or 100))))
            cells["sc"] = {"v": f"{sl} 대 {sr}" if sl and sr else "아직 없음(A 탭 값 없음)",
                           "src": "A 탭(1.1_RMALG·1.1_GSCALE lora2rm, 1.1_RMA v9regmean_awc)의 쌓은 test 점수", "note": "이 측정이 아니라 A 실행의 값"}
            rows.append({"tag": None, "name": b, "desc": "", "gpu": GPU, "runs": [lo.get("run") or "", rp.get("run") or ""], "n": b,
                         "status": "끝" if v else "도는 중", "basis_diff": None, "cells": cells})
        tabs.append({"title": f"값으로만 적는 것(등록한 예측 아님): LoRA-RegMean λ0 = {l}{' (앵커 없음)' if l == '0' else ''} 대 rank-1 섞은 앵커 주 값(λ0 = 100)",
                     "caption": f"각 칸은 'LoRA 대 rank-1'. 두 λ0가 다르다(LoRA {l}, rank-1 100). " + ("두 λ0 모두 test로 고른 것이 아니다(LoRA 30은 등록 때 정한 점, rank-1 100은 등록한 주 값). " if l == "30" else "")
                                + "쌓은 test 점수 열은 이 측정이 아니라 A 실행(RMALG·GSCALE·RMA)의 값을 옮긴 것이다. 같게 둔 것: 묶음, 측정 글, 측정 코드, GPU 종류. 다르게 둔 것: 편집 방법과 λ0.",
                     "columns": [{"key": f"k_{k}", "label": f"{lbl} KL"} for k, lbl in DOM] + [{"key": "sc", "label": "쌓은 test 점수", "sub": "A 표의 값"}],
                     "groups": [{"label": "묶음", "rows": rows}]})
    return tabs


READ = ("E에서 읽은 것(기록 §12-05 13:08). 1. 위키·코드·수학에서 LoRA-RegMean은 앵커가 없어도 앵커 건 rank-1만큼 순하거나 더 순하다. 코드 KL은 네 묶음 모두 LoRA가 2 ~ 3배 작고, 수학도 네 묶음 모두 작다. 채팅은 반대로 앵커 없는 LoRA가 1.5 ~ 2.3배 크다(rank-1 쪽 앵커에는 대화 글이 들어 있다). [F에서 덧붙임(기록 §14:10 4번, 14:11 바로잡음): 이 견줌은 rank-1 쪽에만 앵커를 건 것이다. 앵커 없는 것끼리 견주면 rank-1의 채팅 KL이 LoRA의 1.9 ~ 3.3배다.] "
        "2. LoRA에 같은 앵커를 걸면 KL은 네 종류 글 모두에서 λ0에 따라 한 번도 오르지 않고 내려간다(네 묶음). λ0 = 30에서는 채팅까지 포함해 16칸 모두 rank-1 섞은 앵커 주 값보다 작다. 그때 쌓은 점수는 N=20 두 묶음에서 LoRA가 0.08 ~ 0.09 높고, N=50 두 묶음에서 rank-1이 0.10, 0.01 높다. "
        "5. 채팅 형식 쪽 변화는 두 방법에 공통이다. rank-1만의 결함으로 쓰지 않는다. "
        "A의 읽기 가운데 고친 것(가~라)은 A 탭에 적었다.")


def vtext(V, all_done, whys):
    if V.get("holds") is True:
        return "선다"
    if V.get("holds") is False:
        return "서지 않는다"
    if all_done:
        return f"판정 안 됨(읽은 묶음 {V.get('n_bundles')}, 조건 채운 묶음 {V.get('n_meeting')}, 읽지 못한 묶음 {V.get('n_missing')}" + (f"; {whys}" if whys else "") + ")"
    return "아직 없음"


def build(R):
    B = R["bundles"]
    states = {b: (B[b]["lora"].get("state"), B[b]["lora"].get("judged")) for b in BUNDLES}
    all_done = all(s == "done" for s, _ in states.values())
    whys = "; ".join(f"{b}: {', '.join(B[b]['lora'].get('why_not_judged') or [])}" for b in BUNDLES
                     if B[b]["lora"].get("state") == "done" and not B[b]["lora"].get("judged"))
    tables = []
    for b in BUNDLES:
        tables.append({"title": f"위키 밖 측정: {b}",
                       "caption": "같게 둔 것: 묶음의 규칙·세션, 측정 글(위키·코드·수학 49창, 채팅 50,176 토큰; ids가 rank-1 P3 base와 같음), 측정 코드 ood_eval.measure(056e01d), 설치 꼴 bf16(W0 + Δ) 가중치 쓰기, GPU 종류. 다르게 둔 것: 편집 방법(LoRA rank 8을 RegMean으로 합친 dense Δ를 34층 × 일곱 모듈에 씀 / rank-1은 down_proj에만)과 λ0. LoRA 합치기는 이 실행 안에서 다시 풀었고(동일성 열로 확인), rank-1은 끝난 실행의 저장 편집을 쟀다. 위키 ppl 변화는 LoRA가 음수, rank-1이 양수라 KL로 견준다.",
                       "columns": COLS,
                       "groups": [{"label": "LoRA-RegMean (lora2rm_awc_ood, 이 실험)", "rows": lora_rows(b, B[b]["lora"])},
                                  {"label": "rank-1 (P3·D에서 이미 잰 값)", "rows": rank1_rows(b, B[b]["rank1"])}]})
    erows, frows = [], []
    for b in BUNDLES:
        x = B[b]
        lo = x["lora"]
        e1, e2 = x.get("E1_values") or {}, x.get("E2_values") or {}
        pend = RUNNING if lo.get("state") != "done" else "아직 없음"
        erows.append({"tag": None, "name": b, "desc": "", "gpu": GPU, "runs": [lo.get("run") or ""], "n": b,
                      "status": "끝" if lo.get("state") == "done" else "도는 중", "basis_diff": None, "cells": {
                          "e1v": c(f"{f(e1['lora_l0_wiki_kl'], 4)} > {f(e1['rank1_awc_primary_wiki_kl'], 4)} (rank-1 λ0 {int(e1['rank1_awc_primary_lambda0'])})") if e1 else {"v": pend},
                          "e1": c({True: "든다", False: "들지 않는다"}[x["E1_bundle"]]) if x.get("E1_bundle") is not None else {"v": pend},
                          "e2v": c(f"채팅 ppl {f(e2['lora_l0_chat_ppl_pct'], 1, True)} %, 서식 ÷ 내용 KL {f(e2['format_over_content'], 2)}") if e2 else {"v": pend},
                          "e2": c({True: "든다", False: "들지 않는다"}[x["E2_bundle"]]) if x.get("E2_bundle") is not None else {"v": pend}}})
        fl = lo.get("flops_lm") or {}
        mf = lo.get("merge_flops") or {}
        frows.append({"tag": "base", "name": b, "desc": "", "gpu": GPU, "runs": [lo.get("run") or ""], "n": b,
                      "status": "끝" if lo.get("state") == "done" else "도는 중", "basis_diff": None, "cells": {
                          "tot": c(e(fl.get("total"))) if fl else {"v": pend},
                          "per": c(e(fl.get("per_lambda_measurement"))) if fl else {"v": pend},
                          "ood": c(e(fl.get("ood_forward"))) if fl else {"v": pend},
                          "mrg": c(e(mf.get("one_lambda_one_anchor_forward")), "앵커를 한 번만 흘릴 때") if mf else {"v": pend},
                          "gh": c(f(lo.get("gpu_hours"), 2)) if lo.get("gpu_hours") is not None else {"v": pend}}})
    tables.append({"title": "예측 E1·E2 묶음별(λ0 = 0의 LoRA-RegMean)",
                   "caption": "E1: LoRA λ0 = 0의 위키 KL > rank-1 awc 등록 주 값(1.1_RMAOOD_<묶음>_v9regmean_awc_pri)의 위키 KL(엄격). E2: LoRA λ0 = 0의 채팅 ppl 변화 < −30 %이고 채팅 서식 토큰 KL ≥ 5 × 내용 토큰 KL. 묶음은 동일성 조건을 채워 읽은 것만 센다.",
                   "columns": [{"key": "e1v", "label": "E1 값", "sub": "LoRA 위키 KL > rank-1 위키 KL"}, {"key": "e1", "label": "E1(묶음)"},
                               {"key": "e2v", "label": "E2 값"}, {"key": "e2", "label": "E2(묶음)"}],
                   "groups": [{"label": "묶음", "rows": erows}]})
    tables += side_tables(B)
    tables.append({"title": "E 때 재지 않았던 것(이제 F에서 잼)", "caption": "기록 §12-05 13:08 'E에서 읽은 것' 6번. 실험 F(1.1_RMAROOD, 12-05 13:33 ~ 14:09)가 이 점들을 쟀다. 값과 두 팔의 (위키 KL, 쌓은 점수) 비교는 '앵커 F: rank-1 KL 전부' 탭에 있다.",
                   "columns": [{"key": "v", "label": "값"}],
                   "groups": [{"label": "측정", "rows": [{"tag": "ours", "name": "rank-1 섞은 앵커 λ0 = 1, 3, 10, 30, 300의 KL(위키·코드·수학·채팅)", "desc": "rank-1의 KL은 λ0 = 0과 주 값에서만 쟀다",
                                                          "gpu": GPU, "runs": ["1.1_RMAROOD_*_v9regmean_awc"], "n": "묶음 넷", "status": "끝", "basis_diff": None,
                                                          "cells": {"v": {"v": "F 탭에 있음(앵커 F: rank-1 KL 전부)"}}}]}]})
    tables.append({"title": "비용(FLOPs, 언어 모델만)",
                   "caption": "by_arm.lora2rm_awc_ood.flops_lm, N = 3,880,263,168. result.json 맨 위 flops는 vision tower를 넣은 다른 basis라 쓰지 않는다. GPU-시간은 보조.",
                   "columns": [{"key": "tot", "label": "이 팔 전체 FLOPs", "sub": "합치기 forward + validation + 위키 test + 위키 밖 측정 + 만들기"},
                               {"key": "per", "label": "위키 밖 측정 하나(λ0 하나)"}, {"key": "ood", "label": "위키 밖 측정 네 번 합"},
                               {"key": "mrg", "label": "합치기, λ0 하나"}, {"key": "gh", "label": "GPU-시간", "sub": "보조"}],
                   "groups": [{"label": "묶음", "rows": frows}]})
    E1, E2 = R["E1"], R["E2"]
    v1, v2 = vtext(E1, all_done, whys), vtext(E2, all_done, whys)
    if v1 == "아직 없음" and v2 == "아직 없음":
        res = "아직 없음"
    else:
        res = f"E1 {v1}({E1.get('n_meeting')} / 4), E2 {v2}({E2.get('n_meeting')} / 4)" if all_done else f"E1 {v1}, E2 {v2}"
    detail = (f"판독기 값: E1 조건 채운 묶음 {E1.get('n_meeting')} / 읽은 {E1.get('n_bundles')}(읽지 못한 {E1.get('n_missing')}), "
              f"E2 {E2.get('n_meeting')} / {E2.get('n_bundles')}(읽지 못한 {E2.get('n_missing')}).")
    detail += (" " + READ) if all_done and E1.get("holds") is False and E2.get("holds") is True else " 읽기는 records에 적힌 뒤 더한다."
    exp = {"id": "merge_anchor_lood", "version": VID, "order": 10, "tab": "앵커 E: LoRA 위키 밖",
           "title": "E. LoRA-RegMean 팔의 위키 밖 측정: 방향 없는 잣대(KL)로 두 방법을 같이 잰다 (1.1_RMALOOD)",
           "question": "LoRA-RegMean은 위키 ppl을 내리고(−2.1 ~ −9.1 %) rank-1은 올려서, |Δppl|은 두 방법을 같은 잣대로 재지 못한다. 원래 모델 대비 KL은 방향이 없다. rank-1 팔(P3, D)에만 쟀던 위키·코드·수학·채팅 KL과 채팅 서식·내용 토큰 나눔을 LoRA-RegMean에도 같은 법으로 잰다.",
           "same": ["묶음의 규칙·세션·문항(test 문항은 다시 채점하지 않음)",
                    "측정 글: 위키·코드·수학 49창, 채팅 50,176 토큰(ids sha256이 P3 실행과 같아야 읽음)",
                    "측정 코드 ood_eval.py 056e01d의 measure(지표·역할 나눔·합 점검)", "설치 꼴 bf16(W0 + Δ) 가중치 쓰기",
                    "합치기 셈은 lora2rm_awc_grid와 같음(포착·Gram·앵커·오른쪽 변·ridge·풀이)", "cs103 RTX PRO 6000(GPU 1~4)"],
           "varied": ["편집 방법: LoRA rank 8 어댑터를 RegMean으로 합친 dense Δ(34층 × q, k, v, o, gate, up, down) 대 rank-1 down_proj",
                      "λ0: LoRA는 0, 1, 30, 300 / E1은 LoRA λ0 = 0 대 rank-1 awc 등록 주 값(네 묶음 모두 100)",
                      "합치기 시점: LoRA는 측정 실행 안에서 다시 풂, rank-1은 끝난 실행의 저장 npz"],
           "metric_notes": "KL = 원래 모델 ‖ 편집 모델의 다음 토큰 KL 자리 평균(전체 어휘). 동일성 조건: validation ppl이 RMALG 같은 λ0와, 위키 test ppl이 λ0 = 1·30·300에서 RMALG와, λ0 = 0에서 GSCALE lora2rm과 상대 1e-6 안이어야 그 묶음을 읽는다. 묶음 수는 읽은 묶음 가운데 셋 이상이면 선다. 읽지 못한 묶음 때문에 셋에 닿을 수도 못 닿을 수도 있으면 '판정 안 됨'.",
           "basis_warnings": [
               "(a) λ0 = 0이 GSCALE 길과 비트 단위로 같다는 것은 시험(I_N7)에서만 보였다. 본 묶음은 판독기가 동일성 열로 확인하고, 어긋나면 그 묶음을 읽지 않는다.",
               "(b) 판독기는 대조 실행(RMALG, GSCALE)이 끝난 실행인지 스스로 확인하지 않는다. 검증 에이전트가 여덟 개 모두 오류 0, 부분 실행 아님을 확인했다(12:28).",
               "(c) 원래 모델 ppl의 차이는 계산만 하고 조건으로 걸지 않는다(시험에서는 0).",
               "(d) 비용은 by_arm.lora2rm_awc_ood.flops_lm(언어 모델만)이다. result.json 맨 위 flops는 vision tower를 포함한 다른 basis다. 등록 덧붙임의 '401,824 토큰'은 401,818의 오타다.",
               "(e) 한 묶음을 읽지 못하고 나머지 셋 중 둘만 조건을 채우면 판정은 '판정 안 됨'이다.",
               "LoRA와 rank-1은 설치 경로가 다르다(LoRA: DENSE가 쓴 bf16 가중치를 복사해 설치, rank-1 P3: EvalTarget.set_stack). 둘 다 가중치 쓰기이고 훅이 아니다."],
           "tables": tables,
           "verdict": {"registered": "앵커 계획 §12-05 11:50 E(결과 0개, 예측은 바꾸지 않음): E1 앵커 없는 LoRA-RegMean(λ0 = 0)의 위키 KL > 섞은 앵커 rank-1 등록 주 값의 위키 KL, 네 묶음 중 셋 이상. E2 앵커 없는 LoRA-RegMean의 채팅 ppl 변화 < −30 %이고 채팅 서식 토큰 KL ≥ 5 × 내용 토큰 KL, 네 묶음 중 셋 이상.",
                       "rule": R.get("rule"), "result": res, "detail": detail, "src": SRC},
           "pending": [{"run": f"1.1_RMALOOD_{b}_lora2rm", "fills": f"표 '위키 밖 측정: {b}'의 LoRA 네 행, E1·E2 묶음 칸, 비용 행",
                        "how": "1.0/dashboard/profile_fill/loraood.py(게시 때마다 자동)"} for b in BUNDLES if B[b]["lora"].get("state") != "done"],
           "src": ["records/results/2026-12-05_1.1_RegMean_앵커_계획.md §12-05 11:50 E, 12:2x 덧붙임, 12:28 독립 검증",
                   "1.1/variants/1.1-rmanchor/1.0/ops/rmanchor_read.py --loraood", "1.0/dashboard/profile_fill/loraood.py"]}
    return exp, all_done, res


def update_version(all_done, res):
    d = json.loads(VERS.read_text(encoding="utf-8"))
    for v in d["versions"]:
        if v["id"] == VID:
            new_status = "끝" if all_done else "진행 중"
            new_res = (f"판독기 판정: {res}. 표는 '앵커 E: LoRA 위키 밖' 탭. 읽기는 records에 적힌 뒤 더한다." if all_done
                       else "아직 없음(실행 중; 12-05 12:29 시작, 묶음 넷). 끝나면 판독기 값이 탭에 저절로 채워진다.")
            if v.get("status") == new_status and v.get("result") == new_res:
                return False
            if v.get("result", "").startswith(("판독기 판정", "아직 없음(실행 중")):   # never overwrite a hand-written reading
                v["status"], v["result"] = new_status, new_res
                VERS.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from", dest="src")
    a = ap.parse_args()
    R = json.loads(Path(a.src).read_text()) if a.src else read_reader()
    if not isinstance(R, dict) or "bundles" not in R:
        raise SystemExit("loraood: reader output without 'bundles', previous tab kept")
    exp, all_done, res = build(R)
    text = json.dumps(exp, ensure_ascii=False, indent=1) + "\n"
    states = {b: R["bundles"][b]["lora"].get("state") for b in BUNDLES}
    if a.dry_run:
        print("states", states, "| result", res)
        return
    changed = not OUT.exists() or OUT.read_text(encoding="utf-8") != text
    if changed:
        OUT.write_text(text, encoding="utf-8")
    vc = update_version(all_done, res)
    print(f"loraood: states {states}; result {res}; tab {'written' if changed else 'unchanged'}; version {'updated' if vc else 'unchanged'}")


if __name__ == "__main__":
    main()
