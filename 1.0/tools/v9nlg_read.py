#!/usr/bin/env python3
"""v9nLgate(4~12층 사실 편집 + 싼 게이트) 논문 지표 재채점을 등록한 규칙(계획 §12-04 15:21)대로 읽는다. 표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 -' < 1.0/tools/v9nlg_read.py

읽는 것: 1.1_CFP_1.1_<run>/sessions/*/cf_prob.json(status ok·warn)의 summary.<형식>.ES·PS·NS. 같은 사례(과제, 에피소드, 시드)·같은
팔이 둘이면 먼저 만든 것. 사례별 조화평균 = ES·PS·NS의 조화평균(하나라도 0이면 0, 1_1_frontier.ipynb의 hmean).
판정 1(이웃 유지, 처음 쓰는 36사례): 1.1_V9NL412G_F1~F9 대 1.1_V9NL412_F1~F9. 사례별 NS 차이(게이트 − 게이트 없음)의
  관계 단위 재표집(관계 = 과제, 복원 추출, 다시 뽑은 관계들의 사례를 모두 모아 평균, 1만 번, seed 20261205) 한쪽 95% 하한(5번째 백분위)
  > 0이면 '게이트가 이웃 사실을 더 지킨다'. 함께 조화평균 차이 하한 ≥ −0.05(비열등)를 적는다.
판정 2(고친 AlphaEdit 맞대결, 같은 24사례 = cf1·cf2·ae1·ae2): 사례별 조화평균 차이(게이트 − AlphaEdit)의 같은 재표집 하한 > 0이고
  한쪽 부호 검정 p < 0.05. 12-03 12:47의 같은 비교(게이트 없음 − AlphaEdit: +0.094, 하한 −0.052, 9/4, p 0.133)를 함께 다시 내어
  식을 확인한다(재표집 하한은 뽑기 방식에 따라 ±0.004 흔들릴 수 있다).
"""
import glob, json, math, random, statistics
# 이웃 유지는 12-03 판정들과 같은 basis인 NS_test(이웃 가운데 생성 시험에도 쓴 문항, summary.<형식>.subsets.NS_test.value)를 주로 쓰고,
# 사례별 조화평균도 (ES, PS, NS_test)로 낸다. 전체 이웃 NS로 낸 값도 함께 적는다(12:47 값과의 대조로 basis를 확인한다).

SEED, NB = 20261205, 10000
AE_RUNS = ("1.1_CFP_1.1_AEFIX_F48c_1", "1.1_CFP_1.1_AEFIX_F48p_1", "1.1_CFP_1.1_AEFIX_F48p_2", "1.1_CFP_1.1_AEFIX_P3s_1")


def hmean(xs):
    if any(x is None for x in xs):
        return None
    return 3 / sum(1 / x for x in xs) if all(x > 0 for x in xs) else 0.0


def load(runs):
    out = {}
    for run in runs:
        for f in sorted(glob.glob(f"{run}/sessions/*/cf_prob.json")):
            d = json.load(open(f))
            if d.get("status") not in ("ok", "warn"):
                continue
            k = (d.get("task"), str(d.get("episode")), str(d.get("seed")))
            arm = d.get("arm")
            row = {"run": run, "created": str(d.get("created_at")), "test": (d.get("string_scores") or {}).get("test_reward")}
            for F in ("A", "B"):
                s = (d.get("summary") or {}).get(F) or {}
                row[F] = {m: s.get(m) for m in ("ES", "PS", "NS")}
                row[F]["NST"] = ((s.get("subsets") or {}).get("NS_test") or {}).get("value")
                row[F]["H"] = hmean([row[F]["ES"], row[F]["PS"], row[F]["NS"]])
                row[F]["HT"] = hmean([row[F]["ES"], row[F]["PS"], row[F]["NST"]])
            cur = out.setdefault(arm, {})
            if k in cur and cur[k]["created"] <= row["created"]:
                continue
            cur[k] = row
    return out


def boot_lb(cases, rng):
    """cases: list of (relation, diff). Resample relations with replacement; mean of all diffs in the drawn relations."""
    rel = {}
    for r, v in cases:
        rel.setdefault(r, []).append(v)
    keys = sorted(rel)
    ms = []
    for _ in range(NB):
        vs = []
        for _k in range(len(keys)):
            vs.extend(rel[keys[rng.randrange(len(keys))]])
        ms.append(sum(vs) / len(vs))
    ms.sort()
    return ms[int(0.05 * NB)]


def sign_p(w, l):
    n = w + l
    return sum(math.comb(n, i) for i in range(w, n + 1)) / 2 ** n if n else None


def compare(X, Y, keys, F, metric, label):
    cases = [(k[0], X[k][F][metric] - Y[k][F][metric]) for k in keys
             if k in X and k in Y and X[k][F][metric] is not None and Y[k][F][metric] is not None]
    if not cases:
        return {"label": label, "n": 0}
    d = [v for _, v in cases]
    w, l = sum(v > 0 for v in d), sum(v < 0 for v in d)
    return {"label": label, "frame": F, "metric": metric, "n": len(cases), "n_rel": len({r for r, _ in cases}),
            "mean_x": statistics.mean(X[k][F][metric] for k in keys if k in X and k in Y),
            "mean_y": statistics.mean(Y[k][F][metric] for k in keys if k in X and k in Y),
            "mean_diff": statistics.mean(d), "lb95": boot_lb(cases, random.Random(SEED)),
            "wins": w, "losses": l, "ties": len(d) - w - l, "sign_p": sign_p(w, l)}


def main():
    G = load([f"1.1_CFP_1.1_V9NL412G_{s}" for s in ("cf1", "cf2", "ae1", "ae2")] + [f"1.1_CFP_1.1_V9NL412G_F{i}" for i in range(1, 10)])
    P = load([f"1.1_CFP_1.1_V9NL412_{s}" for s in ("cf1", "cf2", "ae1", "ae2")] + [f"1.1_CFP_1.1_V9NL412_F{i}" for i in range(1, 10)])
    A = load(AE_RUNS)
    g, p = G.get("v9nL412_gate_auto", {}), P.get("v9nL412_auto", {})
    fresh = sorted(k for k in g if any(k in load([f"1.1_CFP_1.1_V9NL412G_F{i}"]).get("v9nL412_gate_auto", {}) for i in range(1, 10)))
    ae24 = sorted(k for k in g if k not in fresh)
    out = {"n_gate": len(g), "n_plain": len(p), "n_fresh": len(fresh), "n_ae24": len(ae24),
           "ae_arms": {a: len(v) for a, v in A.items()}}
    res = []
    for F in ("B", "A"):
        res.append(compare(g, p, fresh, F, "NST", "J1 NS_test gate−plain (fresh 36)"))
        res.append(compare(g, p, fresh, F, "HT", "J1 H(ES,PS,NS_test) gate−plain (fresh 36)"))
        res.append(compare(g, p, fresh, F, "NS", "J1' NS(all) gate−plain (fresh 36)"))
        res.append(compare(g, p, fresh, F, "H", "J1' H(ES,PS,NS) gate−plain (fresh 36)"))
        for m in ("ES", "PS"):
            res.append(compare(g, p, fresh, F, m, f"aux {m} gate−plain (fresh 36)"))
        for a in sorted(A):
            if not a.startswith("alphaedit"):
                continue
            res.append(compare(p, A[a], ae24, F, "HT", f"12:47 check HT plain−{a} (24)"))
            res.append(compare(g, A[a], ae24, F, "HT", f"J2 HT gate−{a} (24)"))
            res.append(compare(p, A[a], ae24, F, "H", f"12:47 check' H plain−{a} (24)"))
            res.append(compare(g, A[a], ae24, F, "H", f"J2' H gate−{a} (24)"))
            for m in ("ES", "PS", "NS", "NST"):
                res.append(compare(g, A[a], ae24, F, m, f"aux {m} gate−{a} (24)"))
                res.append(compare(p, A[a], ae24, F, m, f"aux {m} plain−{a} (24)"))
        res.append(compare(g, p, ae24, F, "HT", "aux HT gate−plain (24)"))
        res.append(compare(g, p, ae24, F, "NST", "aux NST gate−plain (24)"))
        res.append(compare(g, p, ae24, F, "H", "aux H gate−plain (24)"))
        res.append(compare(g, p, ae24, F, "NS", "aux NS gate−plain (24)"))
    out["results"] = res
    out["test_string"] = {"gate_fresh": statistics.mean(g[k]["test"] for k in fresh if g[k]["test"] is not None),
                          "plain_fresh": statistics.mean(p[k]["test"] for k in fresh if k in p and p[k]["test"] is not None)}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
