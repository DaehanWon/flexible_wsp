#!/usr/bin/env python3
"""MECHV9G(v9·v9lmkl·v9gate 편집의 선택성) 결과를 등록한 규칙(계획 §12-04 05:5x, 보충 06:0x)대로 읽는다. 표준 라이브러리만.

    ssh cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 - --json' < 1.0/tools/mechv9g_read.py

읽는 것: 1.1_MECHV9G_{v9,lmkl,gate}_{1,2}/result.json의 rows(세션마다 S_gen_sum, S_gen_roles_sum, N_task, N_gen,
N_task_targets, N_task_controls, scales, dppl_pct, gate_mean_*, restore, status).
짝은 (과제, 에피소드, 시드)로 맞추고, status ok이고 restore.ok인 세션만 쓴다.
판정(팔 X마다, v9와 짝별로): S_gen_roles(X) > S_gen_roles(v9)인 짝 수의 한쪽 부호 검정 p < 0.05면 '선택성 길'.
아니고 r_task = N_task(X)/N_task(v9)의 중앙값 ≤ 0.5면 '크기 길'. 둘 다 아니면 '가를 수 없음'.
"""
import json, math, os, random, re, statistics, sys

RUNS = {"v9": ["1.1_MECHV9G_v9_1", "1.1_MECHV9G_v9_2"], "v9lmkl": ["1.1_MECHV9G_lmkl_1", "1.1_MECHV9G_lmkl_2"],
        "v9gate": ["1.1_MECHV9G_gate_1", "1.1_MECHV9G_gate_2"]}


def load(arm):
    out, bad = {}, []
    for r in RUNS[arm]:
        p = os.path.join(r, "result.json")
        if not os.path.exists(p):
            bad.append(f"{r}: no result.json")
            continue
        for row in json.load(open(p))["rows"]:
            m = re.search(r"__(\w+?)__tes(\d+)__s(\d+)__", row["key"])
            k = (row["task"], int(m.group(2)), int(m.group(3)))
            if row.get("status") != "ok" or not (row.get("restore") or {}).get("ok"):
                bad.append(f"{row['key']}: status {row.get('status')} restore {row.get('restore')}")
                continue
            out[k] = row
    return out, bad


def sign_p(k, n):
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def strat_perm_rho(pairs, groups, n_perm=20000, seed=0):
    """Spearman ρ of (x, y) with y permuted within groups; returns ρ and two-sided p"""
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2
            i = j + 1
        return r

    def rho(x, y):
        rx, ry = rank(x), rank(y); mx, my = statistics.mean(rx), statistics.mean(ry)
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
        return num / den if den else float("nan")
    idx = {}
    for i, g in enumerate(groups):
        idx.setdefault(g, []).append(i)
    x = [a for a, _ in pairs]; y = [b for _, b in pairs]
    for g, ii in idx.items():                      # within-group: subtract each group's mean (removes between-group differences)
        mx, my = statistics.mean(x[i] for i in ii), statistics.mean(y[i] for i in ii)
        for i in ii:
            x[i] -= mx; y[i] -= my
    r0 = rho(x, y); rng = random.Random(seed); ge = 0
    for _ in range(n_perm):
        yy = y[:]
        for g, ii in idx.items():
            vals = [y[i] for i in ii]; rng.shuffle(vals)
            for i, v in zip(ii, vals):
                yy[i] = v
        ge += abs(rho(x, yy)) >= abs(r0) - 1e-12
    return r0, (ge + 1) / (n_perm + 1)


def main():
    D, bad = {}, []
    for a in RUNS:
        D[a], b = load(a); bad += b
    keys = sorted(set(D["v9"]) & set(D["v9lmkl"]) & set(D["v9gate"]))
    res = {"n_pairs": len(keys), "excluded": bad, "arms": {}, "per_pair": []}
    for k in keys:
        res["per_pair"].append({"pair": list(k), **{a: {f: D[a][k].get(f) for f in (
            "S_gen_sum", "S_gen_roles_sum", "N_task", "N_gen", "N_task_targets", "N_task_controls", "scales", "dppl_pct",
            "gate_mean_c1", "gate_mean_generated", "gate_mean_wikitext")} for a in RUNS}})
    for a in RUNS:
        rows = [D[a][k] for k in keys]
        res["arms"][a] = {
            "S_gen_roles_median": statistics.median(r["S_gen_roles_sum"] for r in rows),
            "S_gen_median": statistics.median(r["S_gen_sum"] for r in rows),
            "N_task_median": statistics.median(r["N_task"] for r in rows),
            "N_gen_median": statistics.median(r["N_gen"] for r in rows),
            "S_rule_median": statistics.median(r["N_task_targets"] / r["N_task_controls"] for r in rows),
        }
        if a == "v9gate":
            for g in ("gate_mean_c1", "gate_mean_generated", "gate_mean_wikitext"):
                res["arms"][a][g + "_median"] = statistics.median(r[g] for r in rows)
    for a in ("v9lmkl", "v9gate"):
        n_up = sum(D[a][k]["S_gen_roles_sum"] > D["v9"][k]["S_gen_roles_sum"] for k in keys)
        n_tie = sum(D[a][k]["S_gen_roles_sum"] == D["v9"][k]["S_gen_roles_sum"] for k in keys)
        n = len(keys) - n_tie
        p = sign_p(n_up, n) if n else None
        r_task = [D[a][k]["N_task"] / D["v9"][k]["N_task"] for k in keys]
        r_gen = [D[a][k]["N_gen"] / D["v9"][k]["N_gen"] for k in keys]
        rule_up = sum(D[a][k]["N_task_targets"] / D[a][k]["N_task_controls"] > D["v9"][k]["N_task_targets"] / D["v9"][k]["N_task_controls"] for k in keys)
        if p is not None and p < 0.05:
            verdict = "선택성 길"
        elif statistics.median(r_task) <= 0.5:
            verdict = "크기 길"
        else:
            verdict = "가를 수 없음"
        res["arms"][a]["vs_v9"] = {"S_gen_roles_higher": n_up, "ties": n_tie, "n": n, "sign_p_one_sided": p,
                                   "r_task_median": statistics.median(r_task), "r_gen_median": statistics.median(r_gen),
                                   "S_rule_higher_than_v9": rule_up, "verdict": verdict}
    # secondary: within-task-group correlation of Δppl% and log S_gen_roles, all arms pooled
    pts, grp = [], []
    for a in RUNS:
        for k in keys:
            r = D[a][k]
            pts.append((math.log(r["S_gen_roles_sum"]), r["dppl_pct"])); grp.append(k[0])
    rho, p = strat_perm_rho(pts, grp)
    res["secondary_rho_logSroles_dppl_within_task"] = {"rho": rho, "p_two_sided": p, "n": len(pts)}
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
