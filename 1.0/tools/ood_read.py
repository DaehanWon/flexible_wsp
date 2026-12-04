#!/usr/bin/env python3
"""OOD(테제 B) 결과를 등록한 규칙(계획 §12-04 17:02, 설치 경로 정정 §17:19)대로 읽는다. 표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.0/tools/ood_read.py

실행(각 19짝, 첫 시드): v9lmkl = 1.1_OOD_v9lmkl_hook, v9gate = 1.1_OOD_v9gate(둘 다 훅 설치, 17:19 정정),
보조로 v9 = 1.1_OOD_v9_hook, 싼 게이트 = 1.1_OOD_v9gatec, LoRA = 1.1_OOD_lora2ours·lora2cd(가중치/자기 경로).
짝 = case(과제:에피소드:시드). 지표는 headline[도메인]의 kl_mean(원래 ‖ 편집, 전체 어휘), ppl_pct, entropy_change, argmax_agree.
판정(테제 B): OOD 도메인 셋(code, math, chat) 각각에서 짝별 KL 평균을 v9lmkl과 v9gate로 견준다. 셋 중 둘 이상에서
  (1) v9lmkl KL 평균 ≥ 2 × v9gate 이고 (2) v9lmkl > v9gate 짝이 19짝 중 14 이상(한쪽 부호 검정 p < 0.05)이면 테제 B가 선다.
반증: 셋 중 둘 이상에서 v9lmkl KL 평균 ≤ 1.25 × v9gate이면 테제 B를 접는다. 그 사이면 가를 수 없다.
"""
import glob, json, math, os

DOMS = ("wiki", "code", "math", "chat")
ARMS = {"v9lmkl": "1.1_OOD_v9lmkl_hook", "v9gate": "1.1_OOD_v9gate", "v9": "1.1_OOD_v9_hook",
        "v9gatec": "1.1_OOD_v9gatec", "lora2ours": "1.1_OOD_lora2ours", "lora2cd": "1.1_OOD_lora2cd"}


def load(run):
    p = run + "/result.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    out = {}
    for s in d.get("sessions") or []:
        if s.get("status") not in ("ok", "warn"):
            continue
        out[s["case"]] = {dom: (s.get("headline") or {}).get(dom) or {} for dom in DOMS}
    return {"cases": out, "base_ok": (d.get("base") or {}).get("wiki", {}).get("ppl_base") if False else True,
            "n": len(out), "warnings": [w for w in (d.get("warnings") or []) if "gate b=+50" not in str(w)],
            "flops": d.get("flops")}


def sign_p(w, n):
    return sum(math.comb(n, i) for i in range(w, n + 1)) / 2 ** n if n else None


def main():
    R = {k: load(v) for k, v in ARMS.items()}
    out = {"n": {k: (v["n"] if v else None) for k, v in R.items()}, "missing": [k for k, v in R.items() if v is None]}
    out["by_arm_domain_kl"] = {}
    for k, v in R.items():
        if not v:
            continue
        out["by_arm_domain_kl"][k] = {}
        for dom in DOMS:
            kls = [c[dom].get("kl_mean") for c in v["cases"].values() if c[dom].get("kl_mean") is not None]
            ppl = [c[dom].get("ppl_pct") for c in v["cases"].values() if c[dom].get("ppl_pct") is not None]
            ent = [c[dom].get("entropy_change") for c in v["cases"].values() if c[dom].get("entropy_change") is not None]
            out["by_arm_domain_kl"][k][dom] = {"kl_mean": (sum(kls) / len(kls) if kls else None),
                                               "ppl_pct_mean": (sum(ppl) / len(ppl) if ppl else None),
                                               "entropy_change_mean": (sum(ent) / len(ent) if ent else None), "n": len(kls)}
    # thesis-B judgment: v9lmkl vs v9gate, paired by case
    L, G = R.get("v9lmkl"), R.get("v9gate")
    if L and G:
        common = sorted(set(L["cases"]) & set(G["cases"]))
        jb = {}
        for dom in DOMS:
            pl = [(L["cases"][c][dom].get("kl_mean"), G["cases"][c][dom].get("kl_mean")) for c in common]
            pl = [(a, b) for a, b in pl if a is not None and b is not None]
            if not pl:
                continue
            ml = sum(a for a, _ in pl) / len(pl); mg = sum(b for _, b in pl) / len(pl)
            w = sum(a > b for a, b in pl)
            jb[dom] = {"n": len(pl), "kl_v9lmkl": ml, "kl_v9gate": mg, "ratio": (ml / mg if mg else None),
                       "lmkl_gt_gate_pairs": w, "sign_p_one_sided": sign_p(w, len(pl))}
        out["thesisB_by_domain"] = jb
        ood = [d for d in ("code", "math", "chat") if d in jb]
        stands = [d for d in ood if jb[d]["ratio"] and jb[d]["ratio"] >= 2 and jb[d]["lmkl_gt_gate_pairs"] >= 14
                  and (jb[d]["sign_p_one_sided"] or 1) < 0.05]
        fold = [d for d in ood if jb[d]["ratio"] and jb[d]["ratio"] <= 1.25]
        out["thesisB_verdict"] = ("테제 B가 선다" if len(stands) >= 2 else
                                  "테제 B를 접는다(KL과 게이트 모두 OOD에서 분포를 지킨다)" if len(fold) >= 2 else
                                  "가를 수 없다")
        out["thesisB_detail"] = {"stands_domains": stands, "fold_domains": fold}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
