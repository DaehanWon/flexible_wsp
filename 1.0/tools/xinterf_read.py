#!/usr/bin/env python3
"""XINTERF(교차 간섭 행렬)를 등록한 규칙(계획 §12-04 16:56, 정정 17:17·17:19)대로 읽는다. 표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.0/tools/xinterf_read.py

실행: 1.1_XINTERF_<팔>_<A|B>_<s1|s2>(가중치 경로; 게이트·LoRA는 원래 훅), 1.1_XINTERF_<v9|v9lmkl>_hook_<A|B>_<s1|s2>(일반 rank-1을
k=0·b=+50 게이트 훅으로 넣은 판, 17:19 정정 뒤 v9·v9lmkl의 방법 간 비교는 이 값). 주 값 K_all(summary["kl_all/all"]).
판정: 네 묶음마다 비 = 비대각 평균 ÷ 대각 평균. (17:28 정정: 게이트 점검은 반올림 크기로만 기록, 훅 KL ≥ 가중치 KL이면 쓴다.) v9gatec의 비가 v9(훅)보다 네 묶음 모두 작고 LoRA 2e-4보다 네 묶음 모두 작으면
'게이트 편집은 다른 규칙의 답 분포를 덜 바꾼다'. 
p 분해: 원천 규칙별 비대각 중앙값·평균·최대, 전체 비대각 중앙값 대 평균, 핵심어 넣기 행.
"""
import glob, json, os

ARMS = ("v9gatec", "v9gate", "lora2", "v9", "v9lmkl", "v9_hook", "v9lmkl_hook", "v9gatex")
out = {"runs": {}}
for arm in ARMS:
    for b in "AB":
        for s in ("s1", "s2"):
            r = f"1.1_XINTERF_{arm}_{b}_{s}"
            if not os.path.isdir(r):
                continue
            try:
                st = json.load(open(r + "/status.json"))
            except Exception:
                st = {}
            if not os.path.exists(r + "/result.json"):
                out["runs"][r] = {"state": st.get("state")}
                continue
            d = json.load(open(r + "/result.json"))
            sm = (d.get("summary") or {}).get("kl_all/all") or {}
            ck = d.get("checks") or {}
            gb = ck.get("gate_b50_vs_plain") or {}
            other_warn = [w for w in (d.get("warnings") or []) if not str(w).startswith("gate b50 vs plain")]
            usable = (not other_warn) and ck.get("restored") and ck.get("probe_equal_after") and ck.get("none_row_zero") \
                and (not gb or gb.get("kl_k0b50") is None or gb.get("kl_k0b50") >= gb.get("kl_plain"))   # 17:28 정정
            row = {"state": st.get("state"), "usable": bool(usable), "other_warnings": other_warn,
                   "install_path": (d.get("args") or {}).get("plain_install") or (d.get("arm_cfg") or {}).get("install_path"),
                   "diag_mean": sm.get("diag_mean"), "offdiag_mean": sm.get("offdiag_mean"), "ratio": sm.get("offdiag_over_diag"),
                   "offdiag_max": sm.get("offdiag_max"), "dist": sm.get("offdiag_distribution"),
                   "median_over_mean": sm.get("offdiag_median_over_mean"),
                   "by_source": {k: {x: round(v[x], 5) for x in ("median", "mean", "max")} for k, v in (sm.get("by_source_rule") or {}).items()},
                   "diag": sm.get("diag"), "gate_check_rel": gb.get("rel_diff"), "max_mem": d.get("max_memory_allocated_gib"),
                   "tokens": (d.get("flops") or {}).get("target_tokens_in", 0) + (d.get("flops") or {}).get("target_tokens_out", 0)}
            # 기술(17:4x): 칸을 대상·통제 문항으로 나눔. diagT = 자기 대상, diagC = 자기 통제(켜지면 안 되는 질문),
            # offT·offC = 다른 규칙의 대상·통제 문항. KL은 K_all, flip은 답 자리 argmax가 바뀐 비율.
            try:
                M = d["matrix"]; C = M["cells"]; cols = M["cols"]
                mn = lambda xs: sum(xs) / len(xs) if xs else None
                for key, sub in (("kl_all", "kl"), ("flip_rate", "flip")):
                    row[f"{sub}_diagT"] = mn([C[c][c][key]["targets"] for c in cols])
                    row[f"{sub}_diagC"] = mn([C[c][c][key]["controls"] for c in cols])
                    row[f"{sub}_offT"] = mn([C[a][c][key]["targets"] for a in cols for c in cols if a != c])
                    row[f"{sub}_offC"] = mn([C[a][c][key]["controls"] for a in cols for c in cols if a != c])
            except Exception as e:
                row["split_error"] = str(e)
            for k in ("kl_8/all", "kl_first/all"):
                if k in (d.get("summary") or {}):
                    row[k + "_ratio"] = d["summary"][k].get("offdiag_over_diag")
            out["runs"][r] = row
R = out["runs"]


def ratio(arm, b, s):
    x = R.get(f"1.1_XINTERF_{arm}_{b}_{s}") or {}
    return x.get("ratio") if x.get("usable") else None


bund = [(b, s) for b in "AB" for s in ("s1", "s2")]
tab = {f"{b}_{s}": {a: ratio(a, b, s) for a in ARMS} for b, s in bund}
out["ratio_table"] = tab
gc = [tab[f"{b}_{s}"]["v9gatec"] for b, s in bund]
for ref in ("v9_hook", "lora2", "v9"):
    rv = [tab[f"{b}_{s}"][ref] for b, s in bund]
    if None in gc or None in rv:
        out[f"judge_vs_{ref}"] = "아직 없음"
    else:
        out[f"judge_vs_{ref}"] = {"all_smaller": all(x < y for x, y in zip(gc, rv)), "v9gatec": gc, ref: rv}
if isinstance(out.get("judge_vs_v9_hook"), dict) and isinstance(out.get("judge_vs_lora2"), dict):
    out["verdict"] = ("게이트 편집은 다른 규칙의 답 분포를 덜 바꾼다" if out["judge_vs_v9_hook"]["all_smaller"] and out["judge_vs_lora2"]["all_smaller"]
                      else "묶음별 값을 그대로 적는다")
print(json.dumps(out, ensure_ascii=False, indent=1))
