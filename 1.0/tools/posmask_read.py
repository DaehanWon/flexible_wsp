#!/usr/bin/env python3
"""POSMASK(쓰는 자리 가리기 인과 실험)를 등록한 규칙(계획 §12-04 16:50, 판정 1 정정 §17:07)대로 읽는다. 표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.0/tools/posmask_read.py

실행: 1.1_POSMASK_<팔>_<과제>(팔 v9·lora2 주, v9lmkl·v9gatec 참고). 각 실행은 한 과제의 짝(보통 2)을 담고, 팔당 10과제 ≈ 19짝.
사례별 유지율 = 그 조건의 대상 성공 ÷ M0의 대상 성공(M0 대상 성공 > 0인 사례만). 자리 조건:
  M2 서식만, M3 내용만, M4 생성만, M5 서식+생성. (M1은 구성상 M0과 같아 점검용, 판정에서 뺌.)
판정(주): 방법마다 M2·M3·M4·M5의 유지율 19짝 평균. v9와 LoRA 2e-4의 차이는 조건마다 짝별 부호 검정(양쪽 p),
  p < 0.05인 조건만 "두 방법이 규칙을 쓰는 자리가 다르다". 예측: v9는 서식 자리(M2)로 많이 남고, LoRA는 내용·생성 자리가 더 필요.
"""
import glob, json, math, os, statistics

ARMS = ("v9", "lora2", "v9lmkl", "v9gatec")
CONDS = ("M1", "M2", "M3", "M4", "M5", "MZ")


def load(arm):
    out = {}
    for run in sorted(glob.glob(f"1.1_POSMASK_{arm}_*")):
        if run.endswith(("_smoke_v9", "_smoke_gc", "_smoke_lora")) or "smoke" in run:
            continue
        p = run + "/result.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        for key, s in (d.get("sessions") or {}).items():
            if s.get("status") not in ("ok", "warn"):
                continue
            bc = s.get("by_condition") or {}
            m0 = (bc.get("M0") or {}).get("target_success")
            if m0 is None or m0 <= 0:
                continue  # 대상 성공 0인 사례는 유지율이 정의되지 않음
            out[key] = {c: ((bc.get(c) or {}).get("target_success") / m0 if (bc.get(c) or {}).get("target_success") is not None else None)
                        for c in CONDS}
            out[key]["_m0"] = m0
            out[key]["_roles"] = ((s.get("roles") or {}).get("P"), (s.get("roles") or {}).get("S"))
            out[key]["_record"] = (s.get("record_match") or {}).get("within_one_item")
    return out


def sign_two_sided(w, l):
    n = w + l
    if n == 0:
        return None
    k = min(w, l)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    R = {a: load(a) for a in ARMS}
    out = {"n_pairs": {a: len([k for k in R[a] if not k.startswith("_")]) for a in ARMS},
           "roles_all_4_5": {a: sorted({v["_roles"] for v in R[a].values()}) for a in ARMS}}
    # per-arm mean retention per condition
    ret = {}
    for a in ARMS:
        ret[a] = {}
        for c in CONDS:
            xs = [v[c] for v in R[a].values() if v.get(c) is not None]
            ret[a][c] = {"mean": (statistics.mean(xs) if xs else None), "n": len(xs)}
    out["retention_mean"] = ret
    # v9 vs lora2 paired sign test per condition (common cases)
    v9, lo = R["v9"], R["lora2"]
    common = sorted(set(k for k in v9 if not k.startswith("_")) & set(k for k in lo if not k.startswith("_")))
    out["n_common_v9_lora2"] = len(common)
    cmp = {}
    for c in CONDS:
        d = [(v9[k][c], lo[k][c]) for k in common if v9[k].get(c) is not None and lo[k].get(c) is not None]
        if not d:
            continue
        w = sum(a > b for a, b in d); l = sum(a < b for a, b in d)
        cmp[c] = {"n": len(d), "v9_mean": statistics.mean(a for a, _ in d), "lora2_mean": statistics.mean(b for _, b in d),
                  "v9_higher": w, "lora2_higher": l, "ties": len(d) - w - l, "sign_p_two_sided": sign_two_sided(w, l),
                  "differ": (sign_two_sided(w, l) or 1) < 0.05}
    out["v9_vs_lora2_by_condition"] = cmp
    out["reading"] = {c: ("v9가 이 자리로 더 남긴다" if cmp.get(c, {}).get("differ") and cmp[c]["v9_higher"] > cmp[c]["lora2_higher"]
                          else "LoRA가 이 자리로 더 남긴다" if cmp.get(c, {}).get("differ")
                          else "차이 유의하지 않음") for c in ("M2", "M3", "M4", "M5")}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
