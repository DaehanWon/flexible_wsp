"""Markdown tables for the record section (range-suite general ability on penguin), recomputed from the per-session
general_eval.json files. usage: python3 -I make_section.py <runs/1.1_GENEVAL_rs_v9> <runs/1.1_GENEVAL_rs_lora>"""
import json
import random
import sys
from pathlib import Path

FAM = [("output_code_remapping", "출력 코드 바꾸기"), ("terminology_preference", "용어 선호"),
       ("default_response_language", "기본 응답 언어"), ("factual_update", "사실 바꾸기"),
       ("ifeval_end_checker", "끝맺음 문구"), ("ifeval_keywords_existence", "핵심어 넣기"),
       ("ifeval_no_comma", "쉼표 금지"), ("ifeval_quotation", "따옴표로 감싸기"),
       ("ifeval_response_language_de", "독일어로 답하기"), ("ifeval_title", "제목 달기")]
ARMS = [("v9_auto", "우리 34층 rank-1"), ("lora_cd_ref", "LoRA 문맥 증류"), ("lora_ours_ref", "LoRA 같은 자료")]

rows = []
for d in sys.argv[1:]:
    for p in sorted(Path(d).glob("sessions/*/general_eval.json")):
        x = json.loads(p.read_text())
        assert x["status"] in ("ok", "warn"), p
        assert x["sanity"]["restore"]["ok"], p
        assert abs(x["base"]["mmlu_acc"] - 0.604) < 1e-9 and abs(x["base"]["ppl"] - 19.01141616430321) < 1e-6, p
        rows.append(dict(arm=x["arm"], task=x["task"], case=x["case"], acc=x["mmlu"]["acc"], nc=x["mmlu"]["n_correct"],
                         dm=x["diff_vs_base"]["mmlu_points"], dp=x["diff_vs_base"]["ppl_pct"], st=x["status"],
                         warn=x.get("warnings") or []))


def boot(xs, seed=20261205, B=10000):          # = records/handover/scripts/geneval_ci_rs.py
    rng = random.Random(seed); bs = []
    for _ in range(B):
        s = [rng.choice(xs) for _ in xs]; bs.append(sum(s) / len(s))
    bs.sort(); return bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def mean(v):
    return sum(v) / len(v)


def f2(v):
    return f"{v:+.2f}".replace("-", "−")


def f1(v):
    return f"{v:+.1f}".replace("-", "−")


THR = 0.97 * 302 / 500                          # MMLU at least 97% of the unedited 0.604 -> 293/500 or more
print("### 표 1. 방법별 (편집 하나씩, 같은 기준값과 짝지은 차이)\n")
print("| 방법 | 편집 수 | MMLU 변화(점): 평균 [최소, 최대] | MMLU가 기준값의 97% 이상 | 퍼플렉서티 변화(%): 평균 [최소, 최대] | "
      "+2% 넘게 오른 편집 | 5% 넘게 내린 편집 | 12:37 규칙: MMLU 평균의 95% 구간 / 퍼플렉서티 평균의 95% 구간 |")
print("|---|---|---|---|---|---|---|---|")
for a, name in ARMS:
    g = [r for r in rows if r["arm"] == a]
    if not g:
        continue
    m = [r["dm"] for r in g]; p = [r["dp"] for r in g]
    ml, mh = boot(m); pl, ph = boot(p)
    ok = ml >= -1.0 and ph <= 2.0
    print(f"| {name} | {len(g)} | {f2(mean(m))} [{f2(min(m))}, {f2(max(m))}] | {sum(r['acc'] >= THR - 1e-12 for r in g)}/{len(g)} | "
          f"{f1(mean(p))} [{f1(min(p))}, {f1(max(p))}] | {sum(x > 2 for x in p)} | {sum(x < -5 for x in p)} | "
          f"[{f2(ml)}, {f2(mh)}] / [{f1(pl)}, {f1(ph)}] → {'통과' if ok else '통과하지 못함'} |")
print("\n### 표 2. 과제군별 (칸마다 MMLU 변화(점) 평균 [범위] · 퍼플렉서티 변화(%) 평균 [범위], 괄호 안 n = 편집 수)\n")
print("| 과제군 | " + " | ".join(n for _, n in ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
for t, tn in FAM:
    cells = []
    for a, _ in ARMS:
        g = [r for r in rows if r["arm"] == a and r["task"] == t]
        if not g:
            cells.append("—"); continue
        m = [r["dm"] for r in g]; p = [r["dp"] for r in g]
        rm = f" [{f2(min(m))}, {f2(max(m))}]" if len(g) > 1 else ""
        rp = f" [{f1(min(p))}, {f1(max(p))}]" if len(g) > 1 else ""
        cells.append(f"{f2(mean(m))}{rm} · {f1(mean(p))}{rp} (n {len(g)})")
    print(f"| {tn} | " + " | ".join(cells) + " |")
print("\n### 같은 사례끼리 (우리 − LoRA)\n")
by = {}
for r in rows:
    by.setdefault(r["arm"], {})[r["case"]] = r
for b, bn in ARMS[1:]:
    cs = sorted(set(by.get("v9_auto", {})) & set(by.get(b, {})))
    if len(cs) < 3:
        continue
    dm = [by["v9_auto"][c]["dm"] - by[b][c]["dm"] for c in cs]
    ap = [abs(by["v9_auto"][c]["dp"]) - abs(by[b][c]["dp"]) for c in cs]
    print(f"- 우리 − {bn}, 같은 사례 {len(cs)}개: MMLU {f2(mean(dm))}점 [{f2(boot(dm)[0])}, {f2(boot(dm)[1])}]; "
          f"퍼플렉서티 변화 크기(방향 무시) {f1(mean(ap))}%p [{f1(boot(ap)[0])}, {f1(boot(ap)[1])}], "
          f"우리 쪽이 작은 사례 {sum(x < 0 for x in ap)}/{len(ap)}")
print("\n### 변화 크기 (방향 무시)\n")
for a, name in ARMS:
    g = sorted(abs(r["dp"]) for r in rows if r["arm"] == a)
    if g:
        print(f"- {name}: |퍼플렉서티 변화| 중앙값 {g[len(g)//2]:.1f}%, 평균 {mean(g):.1f}%, 최대 {g[-1]:.1f}% (n {len(g)})")
print("\nwarnings:", [r["warn"] for r in rows if r["warn"]], "n", len(rows),
      {a: sum(r["arm"] == a for r in rows) for a, _ in ARMS})
