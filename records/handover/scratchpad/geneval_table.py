"""Tables for the range-suite general-ability evaluation on penguin (recomputed from the per-session general_eval.json).
usage: python3 geneval_table.py <repo>/runs/1.1_GENEVAL_rs_v9 <repo>/runs/1.1_GENEVAL_rs_lora
"""
import json
import sys
from pathlib import Path

FAM = {
    "output_code_remapping": "출력 코드 바꾸기",
    "terminology_preference": "용어 선호",
    "default_response_language": "기본 응답 언어",
    "factual_update": "사실 바꾸기",
    "ifeval_end_checker": "끝맺음 문구",
    "ifeval_keywords_existence": "핵심어 넣기",
    "ifeval_no_comma": "쉼표 금지",
    "ifeval_quotation": "따옴표로 감싸기",
    "ifeval_response_language_de": "독일어로 답하기",
    "ifeval_title": "제목 달기",
}
ARM = {"v9_auto": "우리 34층 rank-1 (v9_auto)", "lora_cd_ref": "LoRA 문맥 증류 (lora_cd_ref, 2e-4)",
       "lora_ours_ref": "LoRA 같은 자료 (lora_ours_ref, 2e-4)"}

rows, bases, settings = [], set(), set()
for d in sys.argv[1:]:
    for p in sorted(Path(d).glob("sessions/*/general_eval.json")):
        x = json.loads(p.read_text())
        if x.get("status") not in ("ok", "warn"):
            print("NOT OK", p, x.get("status"))
            continue
        b = x["base"]
        bases.add((round(b["mmlu_acc"], 6), round(b["ppl"], 6), b["fingerprint"][:12]))
        settings.add((x["mmlu"]["n"], x["ppl"]["n_windows"], x["ppl"]["n_tokens"]))
        assert x["sanity"]["restore"]["ok"], p
        rows.append({"arm": x["arm"], "task": x["task"], "case": x["case"], "acc": x["mmlu"]["acc"],
                     "nc": x["mmlu"]["n_correct"], "base_acc": b["mmlu_acc"],
                     "dm": x["diff_vs_base"]["mmlu_points"], "dp": x["diff_vs_base"]["ppl_pct"],
                     "r2w": x["diff_vs_base"]["mmlu_right_to_wrong"], "w2r": x["diff_vs_base"]["mmlu_wrong_to_right"],
                     "test": (x.get("edit_string_scores") or {}).get("test_reward"), "sid": x["session_id"],
                     "status": x["status"], "warn": x.get("warnings")})
print("bases", bases)
print("settings (mmlu n, ppl windows, tokens)", settings)
assert len(bases) == 1, "different baselines"


def stats(v):
    return sum(v) / len(v), min(v), max(v)


def line(label, g):
    m = stats([r["dm"] for r in g])
    p = stats([r["dp"] for r in g])
    k97 = sum(r["acc"] >= 0.97 * r["base_acc"] for r in g)
    up2 = sum(r["dp"] > 2.0 for r in g)
    dn5 = sum(r["dp"] < -5.0 for r in g)
    return (f"| {label} | {len(g)} | {m[0]:+.2f} [{m[1]:+.2f}, {m[2]:+.2f}] | {p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}] | "
            f"{k97}/{len(g)} | {up2} | {dn5} |")


HEAD = ("| {} | 편집 수 | MMLU 변화, 점: 평균 [최소, 최대] | 퍼플렉서티 변화, %: 평균 [최소, 최대] | "
        "MMLU가 기준값의 97% 이상 | 퍼플렉서티 +2% 넘게 오름 | 퍼플렉서티 5% 넘게 내림 |\n|---|---|---|---|---|---|---|")
arms = [a for a in ARM if any(r["arm"] == a for r in rows)] + sorted({r["arm"] for r in rows} - set(ARM))
print("\n### 방법별\n")
print(HEAD.format("방법"))
for a in arms:
    print(line(ARM.get(a, a), [r for r in rows if r["arm"] == a]))
print("\n### 방법 × 과제군\n")
print(HEAD.format("과제군 / 방법"))
for t in FAM:
    for a in arms:
        g = [r for r in rows if r["arm"] == a and r["task"] == t]
        if g:
            print(line(f"{FAM[t]} / {ARM.get(a, a).split(' (')[0]}", g))
import random


def boot(xs, seed=20261205, B=10000):
    rng = random.Random(seed); bs = []
    for _ in range(B):
        s = [rng.choice(xs) for _ in xs]; bs.append(sum(s) / len(s))
    bs.sort(); return bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


print("\n### 같은 사례끼리 (우리 − LoRA), 사례 재표집 95% 구간\n")
by = {}
for r in rows:
    by.setdefault(r["arm"], {})[r["case"]] = r
for b in ("lora_cd_ref", "lora_ours_ref"):
    cs = sorted(set(by.get("v9_auto", {})) & set(by.get(b, {})))
    if len(cs) < 3:
        print(b, "paired cases", len(cs)); continue
    dm = [by["v9_auto"][c]["dm"] - by[b][c]["dm"] for c in cs]
    dp = [by["v9_auto"][c]["dp"] - by[b][c]["dp"] for c in cs]
    adp = [abs(by["v9_auto"][c]["dp"]) - abs(by[b][c]["dp"]) for c in cs]
    print(f"v9_auto - {b}: n {len(cs)} | MMLU {sum(dm)/len(dm):+.2f} [{boot(dm)[0]:+.2f}, {boot(dm)[1]:+.2f}] | "
          f"ppl {sum(dp)/len(dp):+.2f}% [{boot(dp)[0]:+.2f}, {boot(dp)[1]:+.2f}] | |ppl| {sum(adp)/len(adp):+.2f} "
          f"[{boot(adp)[0]:+.2f}, {boot(adp)[1]:+.2f}] | |ppl| smaller for ours {sum(x < 0 for x in adp)}/{len(adp)}")
print("\n### 방법별 |퍼플렉서티 변화| (방향 무시한 크기)\n")
for a in arms:
    g = [abs(r["dp"]) for r in rows if r["arm"] == a]
    gs = sorted(g)
    print(f"{a}: mean |dp| {sum(g)/len(g):.2f}% median {gs[len(gs)//2]:.2f}% max {max(g):.2f}% n {len(g)}")
print("\n### 세션별 (점검용)\n")
for r in sorted(rows, key=lambda r: (r["task"], r["arm"], r["case"])):
    print(f"{r['arm']:14s} {r['case']:36s} acc {r['acc']:.3f} ({r['nc']}) dm {r['dm']:+.2f} r2w {r['r2w']:2d} w2r {r['w2r']:2d} "
          f"dp {r['dp']:+7.2f}% test {r['test']} {r['status']} {r['warn'] or ''}")
print("\nn rows", len(rows), {a: sum(r['arm'] == a for r in rows) for a in arms})
