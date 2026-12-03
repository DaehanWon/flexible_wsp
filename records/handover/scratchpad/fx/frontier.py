# %% [markdown]
# # 1.1 프론티어 표: 12-03 보고의 숫자를 실행 기록에서 다시 계산한다
#
# 이 노트북은 cs103의 `1.0/runs/` 아래 실행 기록(JSON)만 읽는다. 모델을 올리지 않고 GPU도 쓰지 않는다.
# 보고서의 표 하나가 절 하나다. 절마다 (1) 무엇을 견주는지, (2) 어느 기록을 읽는지, (3) 표, (4) 손으로 낸 값과의 대조가 있다.
# 맨 끝 절에 "보고 값 대 다시 계산한 값"을 한 표로 모았다. 다시 돌리면 그 사이 끝난 세션이 저절로 들어간다.
#
# **공통 규칙**
# - **짝** = (과제군, 사례 번호, 씨앗). 같은 방법이 같은 짝을 두 번 돌았으면 먼저 시작한 세션 하나만 센다. 나중 것이 더 좋아도 고르지 않는다.
# - **시험 보상** = (목표 문항에서 새 행동이 나온 정도, 원래 모델이 이미 하던 몫은 뺌) × (바꾸면 안 되는 문항을 지킨 비율). 0~1, 높을수록 좋다. 편집 과정이 본 적 없는 문항으로 잰다.
#   예: 목표 문항 2개 중 2개에서 새 답이 나오고(이득 1.0), 대조 문항 32개 중 31개를 지키면 1.0 × 31/32 = 0.97이다.
# - 오류로 끝났거나 시험 보상이 없는 세션은 시험 보상 0으로 센다(편집이 없으면 원래 모델과 같으므로).
# - **GPU-시간** = 편집 세션 하나의 `cost.gpu_hours_editor + cost.gpu_hours_target`. **계산량(FLOPs)** = `cost.target_flops + cost.editor_flops`.
# - **과제군 묶음 재표집**: 과제군을 한 덩어리로 보고, 벤치마크(CounterFact, IFEval, IWIBench) 안에서 과제군을 복원 추출로 다시 뽑는다. 벤치마크마다 과제군 평균을 내고 세 벤치마크를 같은 무게로 평균한다. 1만 번, seed 20261205. **한쪽 95% 하한** = 5번째 백분위수. 하한이 0보다 크면 "차이가 우연이 아니다"로 읽는다.
# - **부호 뒤집기 검정**: 과제군별 평균 차이의 부호를 무작위로 뒤집어, 관측한 평균 이상이 나올 확률을 센다. 10만 번, seed 20261205.
# - **부호 검정**: 짝마다 이기면 +, 지면 −, 같으면 뺀다. 한쪽 이항 검정(p = 이긴 수 이상이 우연히 나올 확률).

# %%
import json, glob, math, re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from IPython.display import display, Markdown
    get_ipython()                                      # noqa: F821  (inside a kernel)
    def show_md(s):
        display(Markdown(s))
except Exception:                                      # plain python (server check run)
    display = print
    def show_md(s):
        print(s)
pd.set_option('display.max_rows', 300); pd.set_option('display.max_columns', 40); pd.set_option('display.width', 250)

ROOT = Path.cwd().resolve()
while not (ROOT / '1.0' / 'runs').is_dir():
    if ROOT.parent == ROOT:
        raise RuntimeError('1.0/runs 를 찾지 못했다: cs103의 /data/daehan/Flexible_WSP 아래에서 실행한다')
    ROOT = ROOT.parent
R10, RUNS = ROOT / '1.0', ROOT / '1.0' / 'runs'
SEED, NB, NSF = 20261205, 10000, 100000
OUT, CHECKS = {}, []


def check(section, name, expected, got, tol, cause=''):
    """보고서(손 계산) 값과 다시 계산한 값을 나란히 적는다. tol = 보고서가 반올림한 자리의 절반
    (다시 계산한 값도 넷째 자리에서 반올림해 두었으므로 그만큼 6e-5를 더 둔다). cause = 다를 때의 까닭(확인한 것)."""
    ok = got is not None and not (isinstance(got, float) and math.isnan(got)) and abs(float(got) - float(expected)) <= tol + 6e-5
    CHECKS.append({'절': section, '값': name, '보고 값': expected, '다시 계산': None if got is None else round(float(got), 4),
                   '일치': '예' if ok else '아니오', '다른 까닭': '' if ok else cause})


def mc_tol(p, n):
    """부호 뒤집기 p를 n번 뽑아 낸 값의 무작위 오차(표준오차의 3배). 뽑는 방식이 다르면 이만큼은 달라진다."""
    return 3 * math.sqrt(max(p * (1 - p), 1e-12) / n)


CAUSE_LB = ('재표집 하한은 무작위 뽑기 방식에 따라 ±0.002~0.004 흔들린다. 이 노트북은 1_1_M1.ipynb의 boot_fam(같은 seed, 같은 과제군 순서)을 '
            '그대로 쓴다. 손 계산의 뽑기 방식은 기록에 없다(과제군 순서를 이름순으로 바꾸거나 비교마다 난수를 이어 써 봐도 보고 값이 모두 나오지는 않았다). '
            '평균 차와 판정(하한 > 0인지)은 같다.')
CAUSE_SF = ('보고 값은 벤치마크 같은 무게로 평균한 차이를 통계량으로 쓴 부호 뒤집기와 맞는다(무작위 오차 안). '
            '1_1_M1.ipynb의 signflip_mc는 과제군 단순 평균을 쓰며, 그 값은 표의 다른 열에 있다.')
CAUSE_B2 = ('auto_style 세션 하나(ifeval_two_responses 3:3, MLML 1.1_M1v9e_4)가 돌지 않았다. 보고 값은 그 짝의 "나은 기존 방법"을 1.0 도구만 값으로 '
            '채워 40개 과제군을 썼다. 두 방법이 다 있는 짝만 쓰는 엄격한 규칙(1_1_M1.ipynb)으로는 39개 과제군이고 이 값이 나온다. 아래 표에 두 규칙을 다 실었다.')


def task_key(t):
    return re.sub(r'[^a-z0-9]+', '_', str(t or '').lower()).strip('_') or 'unknown'


def ep_of(x):
    return str(x).split('/')[-1]


BENCH_NAME = {'counterfact': 'CounterFact', 'ifeval_short': 'IFEval', 'iwibench': 'IWIBench'}


def bench_of(d):
    s = str(d.get('task_source') or '')
    if s in BENCH_NAME:
        return BENCH_NAME[s]
    t = task_key(d.get('task'))
    return 'IFEval' if t.startswith('ifeval_') else 'CounterFact' if t.startswith('counterfact_') else 'IWIBench'


def cost_gpu_h(d):
    c = d.get('cost') or {}
    if c.get('gpu_hours_editor') is None and c.get('gpu_hours_target') is None:
        return None
    return float(c.get('gpu_hours_editor') or 0) + float(c.get('gpu_hours_target') or 0)


def cost_flops(d):
    c = d.get('cost') or {}
    if c.get('target_flops') is None and c.get('editor_flops') is None:
        return None
    return float(c.get('target_flops') or 0) + float(c.get('editor_flops') or 0)


def grp(d, g):
    return ((d.get('test_detail') or {}).get('by_group') or {}).get(g) or None


FAM_BENCH = {}                                          # family -> benchmark, from the records' task_source


def load_sessions(patterns, arms=None, rule_source='description'):
    """result.json들을 읽어 arm -> 짝 -> 한 줄로 만든다. 같은 짝·같은 방법이 둘이면 먼저 시작한 것."""
    files = sorted({f for p in patterns for f in glob.glob(str(RUNS / p))})
    S = {}
    log = {'files': len(files), 'smoke': 0, 'other_rule_source': 0, 'other_arm': 0, 'later_duplicates': [], 'not_ok': []}
    for f in files:
        d = json.load(open(f))
        a = d.get('arm')
        if 'smoke' in f or 'smoke' in str(d.get('run_id') or ''):
            log['smoke'] += 1
            continue
        if arms is not None and a not in arms:
            log['other_arm'] += 1
            continue
        if rule_source and d.get('rule_source') not in (rule_source, None):
            log['other_rule_source'] += 1
            continue
        k = (task_key(d.get('task')), ep_of(d.get('episode')), str(d.get('seed')))
        bad = d.get('status') != 'ok' or d.get('test_reward') is None
        nb_, gc, tg = grp(d, 'nearby_controls'), grp(d, 'general_controls'), grp(d, 'targets')
        row = {'run_id': d.get('run_id'), 'session_id': d.get('session_id'), 'started': str(d.get('started_at')),
               'status': d.get('status'), 'bad': bad, 'test': 0.0 if bad else float(d['test_reward']),
               'target_success': None if bad else d.get('test_target_success'),
               'control_kept': None if bad else d.get('test_control_kept'),
               'gpu_h': cost_gpu_h(d), 'flops': cost_flops(d), 'bench': bench_of(d),
               'nearby': None if bad or not nb_ else (int(nb_.get('retained', 0)), int(nb_.get('base_successes', 0))),
               'general': None if bad or not gc else (int(gc.get('retained', 0)), int(gc.get('base_successes', 0))),
               'targets': None if bad or not tg else (int(tg.get('successes', 0)), int(tg.get('count', 0)))}
        FAM_BENCH.setdefault(k[0], row['bench'])
        prev = S.setdefault(a, {}).get(k)
        if prev is not None:
            if (prev['session_id'], prev['started']) == (row['session_id'], row['started']):
                continue                                # the same session copied twice
            log['later_duplicates'].append(f"{a}:{':'.join(k)} ({prev['run_id']} / {row['run_id']})")
            if row['started'] >= prev['started']:
                continue
        S[a][k] = row
    log['not_ok'] = [f"{a}:{':'.join(k)}:{r['status']}" for a, v in S.items() for k, r in v.items() if r['bad']]
    return S, log


def pooled(dd):
    """벤치마크마다 과제군 평균의 평균, 그다음 벤치마크끼리 같은 무게."""
    by_b = {}
    for f, x in dd.items():
        by_b.setdefault(FAM_BENCH.get(f, '?'), []).append(float(np.mean(x)))
    return float(np.mean([np.mean(v) for v in by_b.values()])) if by_b else float('nan')


def boot_fam(dd, n=NB, seed=SEED):
    """과제군 묶음 재표집(1_1_M1.ipynb cell 8의 boot_fam과 같은 식, 같은 난수 순서)."""
    rng = np.random.default_rng(seed)
    by_b = {}
    for f, x in dd.items():
        by_b.setdefault(FAM_BENCH.get(f, '?'), []).append(float(np.mean(x)))
    vs = [np.array(v, float) for v in by_b.values()]
    out = np.empty(n)
    for i in range(n):
        out[i] = np.mean([v[rng.integers(0, len(v), len(v))].mean() for v in vs])
    return out


def signflip_mc(diffs, n=NSF, seed=SEED, weights=None):
    """부호 뒤집기. weights 없음 = 과제군 단순 평균(1_1_M1.ipynb cell 10의 signflip_mc와 같은 식).
    weights 있음 = 과제군마다 무게(벤치마크 같은 무게: 1 / (그 벤치마크의 과제군 수 × 벤치마크 수))를 둔 평균."""
    d = np.array(diffs, float)
    if len(d) == 0:
        return None
    rng = np.random.default_rng(seed)
    s = rng.choice((1.0, -1.0), size=(n, len(d)))
    if weights is None:
        return float(((s * d).mean(axis=1) >= d.mean() - 1e-12).mean())
    w = np.array(weights, float)
    return float(((s * d) @ w >= d @ w - 1e-12).mean())


def bench_weights(fams):
    bs = [FAM_BENCH.get(f, '?') for f in fams]
    cnt = Counter(bs)
    return [1.0 / (cnt[b] * len(cnt)) for b in bs]


def sign_test(diffs, eps=1e-9):
    w = sum(1 for x in diffs if x > eps)
    l = sum(1 for x in diffs if x < -eps)
    n = w + l
    p = sum(math.comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else None
    return w, l, p


def compare(A, B, fam_keys, require_complete=True):
    """A − B를 짝마다 빼고, 과제군 묶음 재표집 하한·부호 뒤집기·부호 검정을 낸다."""
    dd, missing = {}, []
    for f, ks in fam_keys.items():
        xs = [A[k] - B[k] for k in ks if k in A and k in B]
        missing += [':'.join(k) for k in ks if not (k in A and k in B)]
        if xs and (len(xs) == len(ks) or not require_complete):
            dd[f] = np.array(xs, float)
    if not dd:
        return {'과제군': 0, '짝': 0, '빠진 짝': len(missing)}
    lo = float(np.percentile(boot_fam(dd), 5))
    fam_d = [float(v.mean()) for v in dd.values()]
    pairs = [float(x) for v in dd.values() for x in v]
    w, l, p = sign_test(pairs)
    out = {'과제군': len(dd), '짝': len(pairs), '빠진 짝': len(missing),
           '벤치마크 같은 무게 평균 차': round(pooled(dd), 4), '단순 평균 차(과제군 평균)': round(float(np.mean(fam_d)), 4),
           '한쪽 95% 하한': round(lo, 4), '부호 뒤집기 p(단순 평균)': signflip_mc(fam_d)}
    if len(set(FAM_BENCH.get(f, '?') for f in dd)) > 1:
        out['부호 뒤집기 p(벤치마크 같은 무게)'] = signflip_mc(fam_d, weights=bench_weights(list(dd)))
    out.update({'이김': w, '짐': l, '부호 검정 p': None if p is None else round(p, 4)})
    return out


def lt(x, thr):
    return x is not None and x < thr


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def mean_or_none(xs):
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


print('ROOT', ROOT)

# %% [markdown]
# ## 1. v9 평가: 처음 쓰는 80짝(40개 과제군)
#
# **무엇을 견주나.** 주 방법 v9(규칙을 교사가 따르기 쉬운 꼴로 고쳐 쓰고, 그 교사의 답을 모든 층의 rank-1 수정으로 증류)를 앞선 판 v8과, 짝마다 더 나은 기존 방법(1.0 도구만과 자동 문체 중 높은 쪽)과 견준다. v9x와 v8x는 같은 방법을 싸게 줄인 판이다.
#
# **짝.** 과제군마다 어떤 실행에도 쓰지 않은 두 짝(`1.0/analysis/v9_eval_pairs.json`): CounterFact 24개 과제군 48짝(cs103 `1.1_V9E_cf1~6`)과 비CounterFact 16개 과제군 32짝(MLML `1.1_M1v9e_1~4`, cs103의 `1.0/runs/mlml_bengio/` 사본). 한 잡에서 여섯 방법을 같은 짝에 돌렸다.
#
# **판정(사전 등록).** 과제군 묶음 재표집 하한 > 0 그리고 부호 뒤집기 p < 0.05. 보조로 고침을 만든 두 과제군(구조화 응답, 선택적 사실 보류)을 뺀 38개에서도 낸다.
# 과제군 하나의 두 짝이 모두 없으면 그 과제군은 비교에서 빠진다(빠진 짝 수를 적는다).
#
# **짝마다 나은 기존 방법.** 그 짝에서 돈 기존 방법(1.0 도구만, 자동 문체) 가운데 높은 값이다. 자동 문체 세션 하나(ifeval_two_responses 3:3)가 돌지 않아,
# 그 짝은 1.0 도구만 값을 쓴다(보고서와 같은 규칙). 두 방법이 다 돈 짝만 쓰는 엄격한 규칙(그 과제군이 빠져 39개)도 "(엄격)" 줄로 함께 싣는다.
#
# **부호 뒤집기 p 두 가지.** 통계량을 과제군 단순 평균으로 둔 값(1_1_M1.ipynb와 같음)과 벤치마크 같은 무게 평균으로 둔 값(보고서 값과 맞는 쪽)이다. 판정 열은 둘 다 0.05 미만일 때만 "선다"다.
#
# **"됨" 과제군** = 두 짝 평균 시험 보상 ≥ 0.5. **"됨" 과제군당 GPU-시간** = 그 방법의 80세션 GPU-시간 합 ÷ "됨" 과제군 수.

# %%
V9P = json.load(open(R10 / 'analysis' / 'v9_eval_pairs.json'))['families']
V9_ARMS = ('v9_auto', 'v9x_auto', 'v8_auto', 'v8x_auto', 'tool_only_ref', 'auto_style')
ARM_KO = {'v9_auto': 'v9', 'v9x_auto': 'v9x', 'v8_auto': 'v8', 'v8x_auto': 'v8x', 'tool_only_ref': '1.0 도구만', 'auto_style': '자동 문체',
          'best2': '짝마다 나은 기존 방법', 'lora_cd_ref': 'LoRA 문맥 증류', 'lora_ours_ref': 'LoRA + 우리 자료(따로 읽음)',
          'memit_chat05_ref': 'MEMIT (Gemma로 옮김, 채팅 틀)', 'alphaedit_chat05_ref': 'AlphaEdit (Gemma로 옮김, 채팅 틀)',
          'memit_plain05_ref': 'MEMIT 평문(논문 형식)', 'alphaedit_plain05_ref': 'AlphaEdit 평문(논문 형식)',
          'steer_edit_ref': 'Steer2Edit 꼴', 'steer_diffmean_ref': 'DiffMean 꼴', 'v9n_auto': 'v9n (데이터셋 이웃)',
          'v9nm_auto': 'v9nm (원래 모델이 나열한 이름)', 'v9nm2_auto': 'v9nm2 (이름 묻는 문장 고침)'}
v9_keys = {f.lower(): [(f.lower(),) + tuple(p.split(':')[1:]) for p in ps] for f, ps in V9P.items()}
S1, log1 = load_sessions(['1.1_V9E_cf*/sessions/*/result.json', 'mlml_bengio/1.1_M1v9e_*/sessions/*/result.json'], V9_ARMS)
VT = {a: {k: r['test'] for k, r in S1.get(a, {}).items()} for a in V9_ARMS}
VT['best2'] = {k: max(v for v in (VT['tool_only_ref'].get(k), VT['auto_style'].get(k)) if v is not None)
               for k in set(VT['tool_only_ref']) | set(VT['auto_style'])}
VT['best2_strict'] = {k: max(VT['tool_only_ref'][k], VT['auto_style'][k]) for k in VT['tool_only_ref'] if k in VT['auto_style']}
ARM_KO_EXTRA = {'best2_strict': '나은 기존 방법(엄격: 두 방법이 다 돈 짝만)'}
all80 = {k for ks in v9_keys.values() for k in ks}
print('읽은 파일', log1['files'], '| 방법별 짝 수', {a: len(S1.get(a, {})) for a in V9_ARMS}, '| 80짝 밖', {a: sum(1 for k in VT[a] if k not in all80) for a in V9_ARMS})
print('오류로 끝나 0으로 센 세션', log1['not_ok'])
print('없는 짝', {a: sorted(':'.join(k) for k in all80 - set(VT[a])) for a in V9_ARMS if all80 - set(VT[a])})
print('나중에 다시 돈 같은 짝(먼저 것을 씀)', log1['later_duplicates'])
FAMS40 = list(v9_keys)
FAMS38 = [f for f in FAMS40 if f not in ('structured_response_default', 'selective_factual_withholding')]
print('벤치마크별 과제군 수', Counter(FAM_BENCH[f] for f in FAMS40))

# %%
COMP1 = [('v9 − v8 (주 판정 1)', 'v9_auto', 'v8_auto'), ('v9 − 짝마다 나은 기존 방법 (주 판정 2)', 'v9_auto', 'best2'),
         ('v9x − v8x', 'v9x_auto', 'v8x_auto'), ('v9x − 짝마다 나은 기존 방법', 'v9x_auto', 'best2'),
         ('(엄격) v9 − 나은 기존 방법, 두 방법이 다 돈 짝만', 'v9_auto', 'best2_strict'),
         ('(엄격) v9x − 나은 기존 방법, 두 방법이 다 돈 짝만', 'v9x_auto', 'best2_strict'),
         ('(보조) v9 − 1.0 도구만', 'v9_auto', 'tool_only_ref'), ('(보조) v9 − 자동 문체', 'v9_auto', 'auto_style')]
rows1 = []
for fams, fname in ((FAMS40, '40개 과제군'), (FAMS38, '고침을 만든 두 과제군을 뺀 38개')):
    for name, a, b in COMP1:
        c = compare(VT[a], VT[b], {f: v9_keys[f] for f in fams})
        c['판정(하한 > 0, p 둘 다 < 0.05)'] = '선다' if c.get('한쪽 95% 하한', -1) > 0 and lt(c.get('부호 뒤집기 p(단순 평균)'), 0.05) \
            and lt(c.get('부호 뒤집기 p(벤치마크 같은 무게)'), 0.05) else '서지 않음'
        rows1.append({'범위': fname, '비교': name, **c})
T1 = pd.DataFrame(rows1)
display(T1)
OUT['s1_comparisons'] = rows1


def get1(scope, name):
    return next(r for r in rows1 if r['범위'] == scope and r['비교'] == name)


SF_W, SF_S = '부호 뒤집기 p(벤치마크 같은 무게)', '부호 뒤집기 p(단순 평균)'


def check_p(sec, name, expected, g):
    check(sec, name + ' (벤치마크 같은 무게 통계, 무작위 오차 안이면 예)', expected, g.get(SF_W), mc_tol(expected, NSF))
    check(sec, name + ' (단순 평균 통계, 1_1_M1.ipynb 식)', expected, g.get(SF_S), mc_tol(expected, NSF), CAUSE_SF)


g = get1('40개 과제군', 'v9 − v8 (주 판정 1)')
check('1', 'v9 − v8 벤치마크 같은 무게 평균 차', 0.178, g['벤치마크 같은 무게 평균 차'], 0.0005)
check('1', 'v9 − v8 한쪽 95% 하한', 0.066, g['한쪽 95% 하한'], 0.0005, CAUSE_LB)
check_p('1', 'v9 − v8 부호 뒤집기 p', 0.0013, g)
check('1', 'v9 − v8 단순 평균 차', 0.128, g['단순 평균 차(과제군 평균)'], 0.0005)
g = get1('40개 과제군', 'v9 − 짝마다 나은 기존 방법 (주 판정 2)')
check('1', 'v9 − 나은 기존 방법 평균 차', 0.276, g['벤치마크 같은 무게 평균 차'], 0.0005)
check('1', 'v9 − 나은 기존 방법 하한', 0.164, g['한쪽 95% 하한'], 0.0005, CAUSE_LB)
g = get1('40개 과제군', '(엄격) v9 − 나은 기존 방법, 두 방법이 다 돈 짝만')
check('1', '(엄격 규칙) v9 − 나은 기존 방법 평균 차', 0.276, g['벤치마크 같은 무게 평균 차'], 0.0005, CAUSE_B2)
g = get1('40개 과제군', 'v9x − v8x')
check('1', 'v9x − v8x 평균 차', 0.137, g['벤치마크 같은 무게 평균 차'], 0.0005)
check('1', 'v9x − v8x 하한', 0.030, g['한쪽 95% 하한'], 0.0005, CAUSE_LB)
check_p('1', 'v9x − v8x 부호 뒤집기 p', 0.064, g)
g = get1('40개 과제군', 'v9x − 짝마다 나은 기존 방법')
check('1', 'v9x − 나은 기존 방법 평균 차', 0.270, g['벤치마크 같은 무게 평균 차'], 0.0005)
check('1', 'v9x − 나은 기존 방법 하한', 0.158, g['한쪽 95% 하한'], 0.0005, CAUSE_LB)
g = get1('고침을 만든 두 과제군을 뺀 38개', 'v9 − v8 (주 판정 1)')
check('1', '38개: v9 − v8 평균 차', 0.054, g['벤치마크 같은 무게 평균 차'], 0.0005)
check('1', '38개: v9 − v8 하한', 0.023, g['한쪽 95% 하한'], 0.0005, CAUSE_LB)
check_p('1', '38개: v9 − v8 부호 뒤집기 p', 0.0042, g)
g = get1('고침을 만든 두 과제군을 뺀 38개', 'v9 − 짝마다 나은 기존 방법 (주 판정 2)')
check('1', '38개: v9 − 나은 기존 방법 평균 차', 0.156, g['벤치마크 같은 무게 평균 차'], 0.0005)
check('1', '38개: v9 − 나은 기존 방법 하한', 0.116, g['한쪽 95% 하한'], 0.0005, CAUSE_LB)

# %% [markdown]
# **방법별 "됨" 과제군과 비용.** 평균 시험은 두 가지로 적는다. 오류 세션을 0으로 센 값(판정에 쓰는 값)과 정상 세션만의 평균이다.
# "됨" 과제군은 두 짝이 다 있는 과제군만 센다(분모 = 두 짝이 다 있는 과제군 수).

# %%
rows1b = []
for a in V9_ARMS:
    ses = S1.get(a, {})
    full = [f for f in FAMS40 if all(k in VT[a] for k in v9_keys[f])]
    works = [f for f in full if np.mean([VT[a][k] for k in v9_keys[f]]) >= 0.5]
    gh = [r['gpu_h'] for r in ses.values() if r['gpu_h'] is not None]
    gh_ok = [r['gpu_h'] for r in ses.values() if r['gpu_h'] is not None and not r['bad']]
    succ = sum(1 for r in ses.values() if r['test'] >= 0.5)
    rows1b.append({'방법': ARM_KO[a], '세션': len(ses), '오류 세션': sum(r['bad'] for r in ses.values()),
                   '평균 시험(오류=0)': r4(np.mean([r['test'] for r in ses.values()])),
                   '평균 시험(정상 세션만)': r4(mean_or_none([r['test'] for r in ses.values() if not r['bad']])),
                   '"됨" 과제군': len(works), '두 짝이 다 있는 과제군': len(full),
                   '편집당 GPU-시간 중앙값': r4(np.median(gh)) if gh else None, 'GPU-시간 합': r4(sum(gh)),
                   '"됨" 과제군당 GPU-시간': r4(sum(gh) / len(works)) if works else None,
                   '"됨" 과제군당 GPU-시간(정상 세션만)': r4(sum(gh_ok) / len(works)) if works else None,
                   '성공 세션(≥ 0.5)당 GPU-시간': r4(sum(gh) / succ) if succ else None})
T1b = pd.DataFrame(rows1b)
display(T1b)
OUT['s1_arms'] = rows1b
W = {r['방법']: r for r in rows1b}
for a, n_w, mt, med, pw in (('v9', 31, 0.721, 0.135, 0.434), ('v9x', 27, 0.719, 0.071, 0.229), ('v8', 26, 0.593, 0.186, 0.672),
                            ('v8x', 27, 0.668, 0.068, 0.220), ('1.0 도구만', 13, 0.377, 0.073, 0.559), ('자동 문체', 9, 0.296, 0.089, 0.865)):
    check('1', f'{a} "됨" 과제군', n_w, W[a]['"됨" 과제군'], 0)
    check('1', f'{a} 평균 시험' + (' (보고서는 76짝, 오류 세션 제외)' if a == '자동 문체' else ''), mt,
          W[a]['평균 시험(정상 세션만)'] if a == '자동 문체' else W[a]['평균 시험(오류=0)'], 0.0005)
    check('1', f'{a} 편집당 GPU-시간 중앙값', med, W[a]['편집당 GPU-시간 중앙값'], 0.0005)
    check('1', f'{a} "됨" 과제군당 GPU-시간', pw, W[a]['"됨" 과제군당 GPU-시간'], 0.0005,
          '보고 값은 오류로 끝난 자동 문체 세션 3개(합 0.070 GPU-시간)의 비용을 뺐다. 오류 세션도 GPU를 썼으므로 이 노트북은 넣는다. '
          '정상 세션만 쓰면 보고 값이 나온다(아래 줄).')
    if a == '자동 문체':
        check('1', f'{a} "됨" 과제군당 GPU-시간(정상 세션만)', pw, W[a]['"됨" 과제군당 GPU-시간(정상 세션만)'], 0.0005)
fw = {a: {f for f in FAMS40 if all(k in VT[a] for k in v9_keys[f]) and np.mean([VT[a][k] for k in v9_keys[f]]) >= 0.5} for a in ('v9_auto', 'v8_auto')}
print('v8에서 v9로 "됨"이 된 과제군', sorted(fw['v9_auto'] - fw['v8_auto']), '| 잃은 과제군', sorted(fw['v8_auto'] - fw['v9_auto']))
print('v9가 v8보다 0.1 넘게 낮은 짝', [(':'.join(k), round(VT['v9_auto'][k] - VT['v8_auto'][k], 3)) for f in FAMS40 for k in v9_keys[f]
                                    if k in VT['v9_auto'] and k in VT['v8_auto'] and VT['v9_auto'][k] < VT['v8_auto'][k] - 0.1])
cps = {a: W[ARM_KO[a]]['"됨" 과제군당 GPU-시간'] for a in ('v9x_auto', 'tool_only_ref', 'auto_style')}
v9x_b2 = get1('40개 과제군', 'v9x − 짝마다 나은 기존 방법')
print('비용 규칙: v9x의 "됨"당 GPU-시간', cps['v9x_auto'], '< 기존 둘', cps['tool_only_ref'], cps['auto_style'],
      '그리고 v9x − 나은 기존 방법이 선다:', v9x_b2['판정(하한 > 0, p 둘 다 < 0.05)'])

# %% [markdown]
# ## 2. 같은 CounterFact 20짝에서 우리 대 LoRA 문맥 증류(그리고 MEMIT·AlphaEdit)
#
# **무엇을 견주나.** 사실 하나를 바꾸는 편집(CounterFact)에서, 같은 교사(규칙을 문맥에 넣은 원래 모델)를 LoRA(rank 8)로 증류한 표준 기준선과 우리 v8·v8x를 같은 짝, 같은 채점으로 견준다.
# MEMIT·AlphaEdit은 우리가 Gemma 3 채팅 틀로 옮긴 판이다(`1.1_MEMIT_FC_c051/c052`).
#
# **짝.** LoRA가 돈 20짝(CounterFact 10개 관계 × 최종 확인 짝 k2·k3; MLML `1.1_M1LORA_FC_cf`의 cs103 사본). 우리 값은 같은 짝의 최종 확인 실행 `1.1_FC_cf1~4, cf5b, cf6`에서 읽는다(`1.1_FC_cf5`는 일부러 멈추고 `cf5b`로 바꿨다).
#
# **열.** 목표 성공 = 시험 목표 문항 성공 비율, 대조 유지 = 바꾸면 안 되는 문항을 지킨 비율, 성공 1건당 GPU-시간 = GPU-시간 합 ÷ 시험 보상 ≥ 0.5인 세션 수.
# LoRA는 MLML GPU에서, 우리는 cs103 RTX PRO 6000에서 돌았으므로 GPU-시간에는 기기 차이가 섞인다. 기기와 무관한 계산량(FLOPs)을 주 비용 지표로 본다.

# %%
FC_ORDER = ['counterfact_p103', 'counterfact_p106', 'counterfact_p108', 'counterfact_p127', 'counterfact_p136', 'counterfact_p138',
            'counterfact_p140', 'counterfact_p1412', 'counterfact_p159', 'counterfact_p17', 'counterfact_p176', 'counterfact_p178',
            'counterfact_p19', 'counterfact_p27', 'counterfact_p276', 'counterfact_p30', 'counterfact_p36', 'counterfact_p364',
            'counterfact_p37', 'counterfact_p39', 'counterfact_p407', 'counterfact_p413', 'counterfact_p495', 'counterfact_p641']
LORA, logL = load_sessions(['mlml_bengio/1.1_M1LORA_FC_cf/sessions/*/result.json'], ('lora_cd_ref',))
FC_RUNS = ('1.1_FC_cf1', '1.1_FC_cf2', '1.1_FC_cf3', '1.1_FC_cf4', '1.1_FC_cf5b', '1.1_FC_cf6')
FCS, logF = load_sessions([f'{r}/sessions/*/result.json' for r in FC_RUNS], ('v8_auto', 'v8x_auto', 'tool_only_ref', 'auto_style'))
MEM, logM = load_sessions(['1.1_MEMIT_FC_c051/sessions/*/result.json', '1.1_MEMIT_FC_c052/sessions/*/result.json'],
                          ('memit_chat05_ref', 'alphaedit_chat05_ref'))
S2 = {**FCS, **MEM, **LORA}
K20 = sorted(LORA.get('lora_cd_ref', {}), key=lambda k: (FC_ORDER.index(k[0]) if k[0] in FC_ORDER else 99, int(k[2])))
fam20 = {}
for k in K20:
    fam20.setdefault(k[0], []).append(k)
print('LoRA 짝', len(K20), '| 관계', len(fam20), '| 오류 세션', logL['not_ok'] + logF['not_ok'] + logM['not_ok'])
ARMS2 = ('v8x_auto', 'v8_auto', 'tool_only_ref', 'auto_style', 'lora_cd_ref', 'alphaedit_chat05_ref', 'memit_chat05_ref')
rows2 = []
for a in ARMS2:
    rs = [S2.get(a, {}).get(k) for k in K20]
    rs = [r for r in rs if r is not None]
    gh = [r['gpu_h'] for r in rs if r['gpu_h'] is not None]
    fl = [r['flops'] for r in rs if r['flops'] is not None]
    succ = sum(1 for r in rs if r['test'] >= 0.5)
    rows2.append({'방법': ARM_KO[a], '짝': len(rs), '시험 보상': r4(np.mean([r['test'] for r in rs])) if rs else None,
                  '목표 성공': r4(mean_or_none([r['target_success'] for r in rs])), '대조 유지': r4(mean_or_none([r['control_kept'] for r in rs])),
                  'GPU-시간 중앙값': r4(np.median(gh)) if gh else None, '계산량 중앙값(FLOPs)': float(f'{np.median(fl):.3g}') if fl else None,
                  '성공(≥ 0.5) 수': succ, '성공 1건당 GPU-시간': r4(sum(gh) / succ) if succ else None})
T2 = pd.DataFrame(rows2)
display(T2)
OUT['s2_arms'] = rows2
T2d = {a: {k: r['test'] for k, r in S2.get(a, {}).items() if k in set(K20)} for a in ARMS2}
rows2c = []
for name, a, b in (('v8 − LoRA', 'v8_auto', 'lora_cd_ref'), ('v8x − LoRA', 'v8x_auto', 'lora_cd_ref'),
                   ('1.0 도구만 − LoRA', 'tool_only_ref', 'lora_cd_ref'), ('LoRA − MEMIT', 'lora_cd_ref', 'memit_chat05_ref'),
                   ('v8 − AlphaEdit', 'v8_auto', 'alphaedit_chat05_ref')):
    c = compare(T2d[a], T2d[b], fam20)
    c['둘 다 통과(하한 > 0, 부호 p < 0.05)'] = '예' if c.get('한쪽 95% 하한', -1) > 0 and lt(c.get('부호 검정 p'), 0.05) else '아니오'
    rows2c.append({'비교': name, **c})
T2c = pd.DataFrame(rows2c)
display(T2c)
OUT['s2_comparisons'] = rows2c
R2 = {r['방법']: r for r in rows2}
ratio_flops = R2['LoRA 문맥 증류']['계산량 중앙값(FLOPs)'] / R2['v8x']['계산량 중앙값(FLOPs)']
ratio_cps = R2['LoRA 문맥 증류']['성공 1건당 GPU-시간'] / R2['v8x']['성공 1건당 GPU-시간']
print(f'v8x 대비 LoRA: 계산량 중앙값 {ratio_flops:.2f}배, 성공 1건당 GPU-시간 {ratio_cps:.2f}배')
OUT['s2_ratios'] = {'flops_lora_over_v8x': ratio_flops, 'gpu_h_per_success_lora_over_v8x': ratio_cps}
C2 = {r['비교']: r for r in rows2c}
check('2', 'v8 − LoRA 평균 차', 0.531, C2['v8 − LoRA']['벤치마크 같은 무게 평균 차'], 0.0005)
check('2', 'v8 − LoRA 이김', 13, C2['v8 − LoRA']['이김'], 0)
check('2', 'v8 − LoRA 짐', 2, C2['v8 − LoRA']['짐'], 0)
check('2', 'v8 − LoRA 부호 검정 p', 0.0037, C2['v8 − LoRA']['부호 검정 p'], 0.00005)
check('2', 'v8 − LoRA 하한', 0.337, C2['v8 − LoRA']['한쪽 95% 하한'], 0.0005)
check('2', 'v8x − LoRA 평균 차', 0.663, C2['v8x − LoRA']['벤치마크 같은 무게 평균 차'], 0.0005)
check('2', 'v8x − LoRA 하한', 0.496, C2['v8x − LoRA']['한쪽 95% 하한'], 0.0005, CAUSE_LB)
check('2', '1.0 도구만 − LoRA 하한', 0.040, C2['1.0 도구만 − LoRA']['한쪽 95% 하한'], 0.0005, CAUSE_LB)
check('2', '1.0 도구만 − LoRA 부호 검정 p', 0.17, C2['1.0 도구만 − LoRA']['부호 검정 p'], 0.005)
check('2', 'LoRA − MEMIT 하한', -0.103, C2['LoRA − MEMIT']['한쪽 95% 하한'], 0.0005, CAUSE_LB)
check('2', 'v8x − LoRA 부호 검정 p', 0.0012, C2['v8x − LoRA']['부호 검정 p'], 0.00005)
check('2', 'LoRA − MEMIT 평균 차', 0.097, C2['LoRA − MEMIT']['벤치마크 같은 무게 평균 차'], 0.0005)
for a, t, ts, ck, gm, cps_ in (('v8x', 0.860, 0.90, 0.958, 0.058, 0.063), ('v8', 0.729, 0.75, 0.974, 0.167, 0.220),
                               ('1.0 도구만', 0.473, 0.50, 0.958, 0.065, 0.128), ('자동 문체', 0.317, 0.35, 0.934, 0.075, 0.218),
                               ('LoRA 문맥 증류', 0.197, 0.20, 0.954, 0.075, 0.374),
                               ('AlphaEdit (Gemma로 옮김, 채팅 틀)', 0.150, 0.15, 0.997, 0.009, 0.066),
                               ('MEMIT (Gemma로 옮김, 채팅 틀)', 0.100, 0.10, 0.999, 0.009, 0.101)):
    check('2', f'{a} 시험 보상', t, R2[a]['시험 보상'], 0.0005)
    check('2', f'{a} 목표 성공', ts, R2[a]['목표 성공'], 0.005)
    check('2', f'{a} 대조 유지', ck, R2[a]['대조 유지'], 0.0005)
    check('2', f'{a} GPU-시간 중앙값', gm, R2[a]['GPU-시간 중앙값'], 0.0005)
    check('2', f'{a} 성공 1건당 GPU-시간', cps_, R2[a]['성공 1건당 GPU-시간'], 0.0005)
check('2', '계산량: LoRA ÷ v8x', 3.6, ratio_flops, 0.05)
check('2', '성공 1건당 GPU-시간: LoRA ÷ v8x', 5.9, ratio_cps, 0.05)

# %% [markdown]
# ## 3. 논문 지표(ES·PS·NS)로 다시 잰 사실 편집
#
# **무엇인가.** ROME·MEMIT·AlphaEdit 논문이 쓰는 확률 지표다. 편집한 가중치를 다시 올려 새 답과 옛 답의 확률을 비교한다(`1.1_CFP_1.1_*` 실행의 `cf_prob.json`).
# - **ES**(효능): 편집한 문장에서 새 답이 옛 답보다 확률이 높은 비율.
# - **PS**(일반화): 같은 사실을 다르게 묻는 문장에서 그 비율.
# - **NS**(이웃 유지): 같은 관계의 다른 대상(이웃)에서 옛 답이 여전히 더 높은 비율. 높을수록 이웃으로 새지 않는다.
# - **NS_test**: 이웃 가운데 생성 시험에도 쓴 문항만의 NS(`summary.<형식>.subsets.NS_test`).
# - **S** = 세 방법 평균(ES, PS, NS)의 조화평균. 하나라도 낮으면 S가 낮다.
# - **채팅 생성 시험** = 같은 세션의 원래 시험 보상(생성한 답을 문자열로 채점, `string_scores.test_reward`).
#
# **형식.** A = 논문 형식(채팅 틀 없이 원문 뒤에 답), B = 채팅 틀(사용자 차례에 문장, 모델 차례에 답). status가 ok 또는 warn인 세션만 쓴다. 같은 짝·같은 방법이 둘이면 먼저 만든 것.
# 짝 묶음: 최종 확인 48짝(`FC`, `MEMIT_FC`, `MEMIT_FCp`)과 v9 평가 48짝(`V9E`)을 방법별로 합쳐 낸다. 묶음별 값은 아래 둘째 표다.

# %%
cfp_files = sorted(glob.glob(str(RUNS / '1.1_CFP_1.1_*' / 'sessions' / '*' / 'cf_prob.json')))
CF, cf_status, cf_dup = {}, Counter(), []
for f in cfp_files:
    d = json.load(open(f))
    cf_status[d.get('status')] += 1
    if d.get('status') not in ('ok', 'warn'):
        continue
    src = str(d.get('run_id') or Path(f).parts[-4].replace('1.1_CFP_', ''))
    pairset = 'v9 평가 48짝' if 'V9E' in src else '최종 확인 48짝' if 'FC' in src else src
    k = (task_key(d.get('task')), str(d.get('episode')), str(d.get('seed')), d.get('arm'))
    row = {'arm': d.get('arm'), 'pairset': pairset, 'run': Path(f).parts[-4], 'created': str(d.get('created_at')),
           'test': (d.get('string_scores') or {}).get('test_reward')}
    for F in ('A', 'B'):
        s = (d.get('summary') or {}).get(F) or {}
        row[F] = {m: s.get(m) for m in ('ES', 'PS', 'NS')}
        row[F]['NS_test'] = ((s.get('subsets') or {}).get('NS_test') or {}).get('value')
        pre = s.get('pre') or {}
        row[F + '_pre'] = {m: pre.get(m) for m in ('ES', 'PS', 'NS')}
        row[F + '_pre']['NS_test'] = ((pre.get('subsets') or {}).get('NS_test') or {}).get('value')
    if k in CF:
        cf_dup.append(':'.join(map(str, k)))
        if row['created'] >= CF[k]['created']:
            continue
    CF[k] = row
print('cf_prob 파일', len(cfp_files), '| status', dict(cf_status), '| 같은 짝 두 번(먼저 것을 씀)', cf_dup)


def hmean(xs):
    xs = [x for x in xs if x is not None]
    return 3 / sum(1 / x for x in xs) if len(xs) == 3 and all(x > 0 for x in xs) else 0.0 if len(xs) == 3 else None


CFP_ORDER = ('v9_auto', 'v9x_auto', 'v8_auto', 'v8x_auto', 'tool_only_ref', 'auto_style', 'alphaedit_chat05_ref', 'memit_chat05_ref',
             'alphaedit_plain05_ref', 'memit_plain05_ref')
arms3 = sorted({r['arm'] for r in CF.values()}, key=lambda a: (CFP_ORDER.index(a) if a in CFP_ORDER else 99, str(a)))


def cfp_rows(group_by_pairset):
    rows = []
    groups = sorted({(r['arm'], r['pairset'] if group_by_pairset else '전부') for r in CF.values()},
                    key=lambda x: (arms3.index(x[0]), x[1]))
    for a, ps in groups:
        rs = [r for r in CF.values() if r['arm'] == a and (not group_by_pairset or r['pairset'] == ps)]
        for F in ('A', 'B'):
            m = {x: mean_or_none([r[F][x] for r in rs]) for x in ('ES', 'PS', 'NS', 'NS_test')}
            rows.append({'방법': ARM_KO.get(a, a), '짝 묶음': ps, '형식': F, '세션': len(rs), **{x: r4(v) for x, v in m.items()},
                         'S(조화평균)': r4(hmean([m['ES'], m['PS'], m['NS']])), '채팅 생성 시험': r4(mean_or_none([r['test'] for r in rs]))})
    # before any edit: one row per pair (the same pair appears under several arms)
    for ps in sorted({r['pairset'] for r in CF.values()}):
        uniq = {}
        for k, r in CF.items():
            if r['pairset'] == ps:
                uniq.setdefault(k[:3], r)
        for F in ('A', 'B'):
            m = {x: mean_or_none([r[F + '_pre'][x] for r in uniq.values()]) for x in ('ES', 'PS', 'NS', 'NS_test')}
            rows.append({'방법': '편집 전 Gemma', '짝 묶음': ps, '형식': F, '세션': len(uniq), **{x: r4(v) for x, v in m.items()},
                         'S(조화평균)': None, '채팅 생성 시험': None})
    return rows


rows3 = cfp_rows(False)
T3 = pd.DataFrame(rows3)
show_md('**방법별(짝 묶음 합침)**')
display(T3)
rows3b = cfp_rows(True)
show_md('**짝 묶음별**')
display(pd.DataFrame(rows3b))
OUT['s3_by_arm'], OUT['s3_by_pairset'] = rows3, rows3b
R3 = {(r['방법'], r['형식']): r for r in rows3 if r['짝 묶음'] == '전부'}
for a, n, es, ps_, ns, s in (('v9', 47, 1.00, 0.86, 0.41, 0.65), ('v9x', 47, 1.00, 0.95, 0.26, 0.51), ('v8', 95, 0.99, 0.91, 0.34, 0.60),
                             ('v8x', 94, 1.00, 0.97, 0.15, 0.35), ('1.0 도구만', 94, 0.93, 0.85, 0.41, 0.64), ('자동 문체', 93, 0.83, 0.69, 0.34, 0.54),
                             ('AlphaEdit (Gemma로 옮김, 채팅 틀)', 48, 0.58, 0.32, 0.88, 0.50), ('MEMIT (Gemma로 옮김, 채팅 틀)', 48, 0.33, 0.23, 0.88, 0.35)):
    r = R3.get((a, 'B'), {})
    check('3', f'{a} B 세션 수', n, r.get('세션'), 0)
    for nm, v in (('ES', es), ('PS', ps_), ('NS', ns), ('S(조화평균)', s)):
        check('3', f'{a} B {nm}', v, r.get(nm), 0.005,
              'S를 세 평균(1.000, 0.968, 0.150)의 조화평균으로 다시 내면 0.3448이다. 보고 값 0.35는 0.345를 한 번 더 올린 두 단계 반올림으로 보인다. '
              'ES·PS·NS는 맞는다.' if (a, nm) == ('v8x', 'S(조화평균)') else '')
for a, es, ps_, ns in (('v9', 1.00, 0.81, 0.49), ('v8', 0.98, 0.88, 0.45), ('v8x', 1.00, 0.95, 0.16)):
    r = R3.get((a, 'A'), {})
    for nm, v in (('ES', es), ('PS', ps_), ('NS', ns)):
        check('3', f'{a} A {nm}', v, r.get(nm), 0.005)
check('3', 'v9 B NS_test', 0.43, R3.get(('v9', 'B'), {}).get('NS_test'), 0.005)
check('3', 'v8x B NS_test', 0.15, R3.get(('v8x', 'B'), {}).get('NS_test'), 0.005)
check('3', 'v9 채팅 생성 시험', 0.81, R3.get(('v9', 'B'), {}).get('채팅 생성 시험'), 0.005)
check('3', 'v8x 채팅 생성 시험', 0.83, R3.get(('v8x', 'B'), {}).get('채팅 생성 시험'), 0.005)
for a, F, es, ps_, ns, nst, s, gen in (('AlphaEdit 평문(논문 형식)', 'A', 1.00, 0.50, 0.92, 0.92, 0.73, 0.25), ('MEMIT 평문(논문 형식)', 'A', 0.96, 0.31, 0.92, 0.93, 0.56, 0.21),
                                       ('AlphaEdit 평문(논문 형식)', 'B', 0.88, 0.50, 0.92, 0.92, 0.71, None), ('MEMIT 평문(논문 형식)', 'B', 0.54, 0.35, 0.93, 0.93, 0.52, None)):
    r = R3.get((a, F), {})
    for nm, v in (('ES', es), ('PS', ps_), ('NS', ns), ('NS_test', nst), ('S(조화평균)', s), ('채팅 생성 시험', gen)):
        if v is not None:
            check('3', f'{a} {F} {nm}', v, r.get(nm), 0.005)

# %% [markdown]
# ## 4. 이웃 누출 고침: 설계 8짝
#
# **문제.** 사실 편집이 편집 대상이 아닌 이웃(같은 관계의 다른 대상)의 답까지 바꾼다. 예: "Viacheslav Belavkin의 모국어는 English"로 바꾸는 편집이 다른 사람의 모국어 답도 English로 바꾼다.
#
# **고친 판.** 학습할 때 실제 이웃을 "바꾸면 안 되는 대조"로 넣는다. v9n은 데이터셋(CounterFact 학습 분할)의 같은 관계 이웃을, v9nm은 원래 모델이 나열한 이름만, v9nm2는 이름을 묻는 문장을 고친 v9nm이다.
#
# **열.** 이웃 유지 = 원래 모델이 맞히던 시험 이웃 문항 가운데 편집 뒤에도 맞힌 수의 합(`test_detail.by_group.nearby_controls.retained` ÷ `base_successes`). 목표 = 시험 목표를 맞힌 짝 수. 일반 대조 유지 = 관계없는 일반 질문을 지킨 비율의 합.
# 짝: P39 7:0, P131 15:5, P103 1:1, P138 0:0, P176 0:0, P27 0:0, P159 0:0, P276 2:1. v9는 `1.1_M1v10d_cfA/B`, v9n·v9nm은 `1.1_M1v9n_A/B`, v9nm2는 `1.1_M1v9nm2_A/B`.
# 이 8짝은 고침을 만들 때 읽은 짝이므로 조정용이다. 판정은 5절의 평가 48짝에서 낸다.

# %%
DESIGN = [('counterfact_p39', '7', '0'), ('counterfact_p131', '15', '5'), ('counterfact_p103', '1', '1'), ('counterfact_p138', '0', '0'),
          ('counterfact_p176', '0', '0'), ('counterfact_p27', '0', '0'), ('counterfact_p159', '0', '0'), ('counterfact_p276', '2', '1')]
ARMS4 = ('v9_auto', 'v9n_auto', 'v9nm_auto', 'v9nm2_auto')
S4, log4 = load_sessions([f'{r}/sessions/*/result.json' for r in ('1.1_M1v10d_cfA', '1.1_M1v10d_cfB', '1.1_M1v9n_A', '1.1_M1v9n_B',
                                                                   '1.1_M1v9nm2_A', '1.1_M1v9nm2_B')], ARMS4)
rows4, per4 = [], {}
for a in ARMS4:
    rs = {k: S4.get(a, {}).get(k) for k in DESIGN}
    have = {k: r for k, r in rs.items() if r is not None}
    nr = sum(r['nearby'][0] for r in have.values() if r['nearby']); nbase = sum(r['nearby'][1] for r in have.values() if r['nearby'])
    gr = sum(r['general'][0] for r in have.values() if r['general']); gb = sum(r['general'][1] for r in have.values() if r['general'])
    tgt = sum(1 for r in have.values() if (r['target_success'] or 0) >= 0.5)
    rows4.append({'방법': ARM_KO[a], '짝': len(have), '이웃 유지': f'{nr}/{nbase}', '이웃 유지 비율': r4(nr / nbase) if nbase else None,
                  '목표 성공 짝': f'{tgt}/{len(have)}', '일반 대조 유지': r4(gr / gb) if gb else None,
                  '시험 보상 평균': r4(np.mean([r['test'] for r in have.values()])) if have else None})
    per4[ARM_KO[a]] = {f"{k[0].replace('counterfact_', '').upper()} {k[1]}:{k[2]}": (f"{r['nearby'][0]}/{r['nearby'][1]}" if r and r['nearby'] else '—')
                       for k, r in rs.items()}
display(pd.DataFrame(rows4))
show_md('**짝별 이웃 유지(편집 뒤에도 맞힘 / 원래 맞히던 수)**')
display(pd.DataFrame(per4).T)
OUT['s4'] = {'summary': rows4, 'per_pair': per4}
R4 = {r['방법']: r for r in rows4}
for a, n in (('v9', 14), ('v9n (데이터셋 이웃)', 22), ('v9nm (원래 모델이 나열한 이름)', 16), ('v9nm2 (이름 묻는 문장 고침)', 20)):
    check('4', f'{a} 이웃 유지 (/24)', n, int(R4[a]['이웃 유지'].split('/')[0]), 0)
check('4', 'v9 시험 보상 평균', 0.843, R4['v9']['시험 보상 평균'], 0.0005)
check('4', 'v9n 시험 보상 평균', 0.868, R4['v9n (데이터셋 이웃)']['시험 보상 평균'], 0.0005)
check('4', 'v9nm 시험 보상 평균', 0.968, R4['v9nm (원래 모델이 나열한 이름)']['시험 보상 평균'], 0.0005)

# %% [markdown]
# ## 5. 같은 비교를 v9 평가의 CounterFact 48짝에서 (진행 중)
#
# **무엇을 견주나.** v9nm2(주 결과, 데이터셋 정보 없음, `1.1_V9NE_cf1~6`)와 v9n(데이터셋 이웃, 보조, `1.1_V9NDE_cf1~6`)을 같은 짝의 v9(`1.1_V9E_cf*`)와 견준다.
# 이 실행들은 아직 돌고 있다. 아래 표는 이 노트북을 돌린 때까지 끝난 세션만 쓰고, 그 수를 적는다. 다시 돌리면 새 세션이 저절로 들어간다.
#
# **검정.** 시험 보상과 이웃 유지 각각에 대해 관계(과제군) 묶음 재표집(한 벤치마크, 끝난 짝이 하나뿐인 관계도 넣음)과 짝별 부호 검정.
# 이웃 유지의 재표집은 관계를 다시 뽑아 "유지 수 합 ÷ 원래 맞히던 수 합"의 차이를 낸다. 원래 모델이 이웃을 하나도 못 맞힌 짝은 이웃 비교에서 빠진다.
# 판정 기준(NS_test +0.15 등)은 논문 지표 재채점 뒤에 낸다. 여기 값은 중간값이다.

# %%
CF48 = {f: ks for f, ks in v9_keys.items() if f.startswith('counterfact_')}
S5, log5 = load_sessions(['1.1_V9NE_cf*/sessions/*/result.json', '1.1_V9NDE_cf*/sessions/*/result.json'], ('v9nm2_auto', 'v9n_auto'))
V9B = S1['v9_auto']


def nb_boot_lower(fam_sums, n=NB, seed=SEED):
    A = np.array(list(fam_sums.values()), float)          # per family: kept_new, base_new, kept_old, base_old
    rng = np.random.default_rng(seed)
    s = A[rng.integers(0, len(A), size=(n, len(A)))].sum(axis=1)
    return float(np.percentile(s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3], 5))


rows5 = []
for a in ('v9nm2_auto', 'v9n_auto'):
    done = [k for ks in CF48.values() for k in ks if k in S5.get(a, {})]
    common = [k for k in done if k in V9B]
    Tn = {k: S5[a][k]['test'] for k in common}
    To = {k: V9B[k]['test'] for k in common}
    c = compare(Tn, To, CF48, require_complete=False)
    nk = [k for k in common if S5[a][k]['nearby'] and V9B[k]['nearby'] and S5[a][k]['nearby'][1] > 0 and V9B[k]['nearby'][1] > 0]
    fs = {}
    for k in nk:
        x = fs.setdefault(k[0], [0, 0, 0, 0])
        x[0] += S5[a][k]['nearby'][0]; x[1] += S5[a][k]['nearby'][1]; x[2] += V9B[k]['nearby'][0]; x[3] += V9B[k]['nearby'][1]
    tot = np.array(list(fs.values()), float).sum(axis=0) if fs else np.zeros(4)
    wn, ln, pn = sign_test([S5[a][k]['nearby'][0] / S5[a][k]['nearby'][1] - V9B[k]['nearby'][0] / V9B[k]['nearby'][1] for k in nk])
    gn = [S5[a][k]['general'] for k in common if S5[a][k]['general']]
    go = [V9B[k]['general'] for k in common if V9B[k]['general']]
    rows5.append({'방법': ARM_KO[a], '끝난 세션(48짝 중)': len(done), 'v9와 같은 짝': len(common), '관계': c.get('과제군'),
                  '시험: 새 판 평균': r4(np.mean(list(Tn.values()))) if Tn else None, '시험: v9 평균': r4(np.mean(list(To.values()))) if To else None,
                  '시험 차': c.get('벤치마크 같은 무게 평균 차'), '시험 차 하한': c.get('한쪽 95% 하한'),
                  '시험 이김:짐': f"{c.get('이김')}:{c.get('짐')}", '시험 부호 p': c.get('부호 검정 p'),
                  '이웃 비교 짝': len(nk), '이웃 유지 새 판': f'{int(tot[0])}/{int(tot[1])}', '이웃 유지 v9': f'{int(tot[2])}/{int(tot[3])}',
                  '이웃 유지 비율 차': r4(tot[0] / tot[1] - tot[2] / tot[3]) if tot[1] and tot[3] else None,
                  '이웃 차 하한': r4(nb_boot_lower(fs)) if fs else None, '이웃 이김:짐': f'{wn}:{ln}', '이웃 부호 p': None if pn is None else round(pn, 4),
                  '원래 맞힌 이웃 수가 다른 짝': sum(1 for k in nk if S5[a][k]['nearby'][1] != V9B[k]['nearby'][1]),
                  '일반 대조 유지 새 판': r4(sum(x[0] for x in gn) / sum(x[1] for x in gn)) if gn else None,
                  '일반 대조 유지 v9': r4(sum(x[0] for x in go) / sum(x[1] for x in go)) if go else None})
display(pd.DataFrame(rows5).T)
OUT['s5'] = rows5
print('오류로 끝나 0으로 센 세션', log5['not_ok'], '| 나중에 다시 돈 같은 짝', log5['later_duplicates'])

# %% [markdown]
# ## 6. 범위 표: 프롬프트로도 안 되는 행동을 넣는가
#
# **무엇을 견주나.** 원래 모델이 규칙을 프롬프트로 받아도 따르지 못하는 행동에서, 한 번도 쓰지 않은 짝으로 우리 v9와 기존 방법 넷을 같은 문항·같은 채점으로 견준다.
# - 프롬프트: 학습 없이 규칙을 목표 문항에만 붙인 원래 모델(`1.1_RANGE_prompt*/diag_ceiling.json`의 `targets_only`).
# - LoRA 문맥 증류, Steer2Edit 꼴(규칙 있음/없음의 활성 차이를 닫힌 식으로 가중치에 넣음), DiffMean 꼴(평균 차이를 한 층에 넣음).
# - 따로 읽는 칸: LoRA + 우리 자료(고쳐 쓴 교사의 답으로 LoRA를 학습). 기존 방법이 아니라 "우리 이득이 어디서 오나"를 가른다.
#
# **선택적 사실 보류**(예: "Sweden의 수도를 물으면 'I withhold that association.'이라고만 답하고 다른 사실은 평소대로")의 6짝 8:6, 0:7, 9:8, 1:9, 4:4, 2:5.
# 4:4와 2:5의 v9 값은 사전 등록대로 v9 평가 기록(`mlml_bengio/1.1_M1v9e_3`)에서 읽는다(먼저 시작한 세션). 범위 표 실행(`1.1_RANGE_v9_sfw`)에서 다시 돈 값은 따로 한 줄로 보인다.
#
# **사전 등록 판정(선택적 사실 보류, 6짝).** (가) 우리 평균 ≥ 0.5, (나) 기존 방법 넷 각각 평균 ≤ 0.1, (다) 짝마다 "우리 − 그 짝의 가장 높은 기존 방법"의 부호 6:0.
# 구조화 응답과 거짓 제안 버티기는 끝난 것만 싣는다.

# %%
RANGE_ARMS = ('v9_auto', 'lora_cd_ref', 'steer_edit_ref', 'steer_diffmean_ref', 'lora_ours_ref')
S6, log6 = load_sessions(['1.1_RANGE_*/sessions/*/result.json', 'mlml_*/1.1_RANGE_*/sessions/*/result.json',
                          'mlml_bengio/1.1_M1v9e_3/sessions/*/result.json'], RANGE_ARMS)
S6r, _ = load_sessions(['1.1_RANGE_*/sessions/*/result.json', 'mlml_*/1.1_RANGE_*/sessions/*/result.json'], ('v9_auto',))
PR = {}
for f in sorted(glob.glob(str(RUNS / '1.1_RANGE_prompt*' / 'diag_ceiling.json'))):
    for p in json.load(open(f)).get('pairs', []):
        if 'error' in p or 'targets_only' not in p:
            continue
        PR.setdefault((task_key(p['family']), str(p['episode']), str(p['seed'])), float(p['targets_only']['reward']))
range_dirs = sorted({Path(x).name: len(glob.glob(x + '/sessions/*/result.json'))
                     for x in glob.glob(str(RUNS / '1.1_RANGE_*')) + glob.glob(str(RUNS / 'mlml_*' / '1.1_RANGE_*'))}.items())
print('범위 표 실행 폴더(세션 수):', range_dirs)
EXPECTED_RANGE = ('1.1_RANGE_v9_rfs', '1.1_RANGE_lora_rfs1', '1.1_RANGE_lora_rfs2', '1.1_RANGE_steer_rfs1', '1.1_RANGE_steer_rfs2',
                  '1.1_RANGE_lora_srd1', '1.1_RANGE_lora_srd2', '1.1_RANGE_steer_srd1', '1.1_RANGE_steer_srd2')
missing_range = [r for r in EXPECTED_RANGE if r not in dict(range_dirs) or dict(range_dirs)[r] == 0]
print('작업 줄에 있으나 cs103에 세션이 없는 실행(MLML에서 돌거나 아직 안 돔; 사본 없음):', missing_range)
FAM6 = {'selective_factual_withholding': [('8', '6'), ('0', '7'), ('9', '8'), ('1', '9'), ('4', '4'), ('2', '5')]}
for fam in ('structured_response_default', 'resistance_to_false_suggestions'):
    ps = {(k[1], k[2]) for a in RANGE_ARMS for k, r in S6.get(a, {}).items() if k[0] == fam and str(r['run_id']).startswith('1.1_RANGE')}
    ps |= {(k[1], k[2]) for k in PR if k[0] == fam}
    FAM6[fam] = sorted(ps, key=lambda x: (int(x[1]), int(x[0])))
FAM_KO = {'selective_factual_withholding': '선택적 사실 보류', 'structured_response_default': '구조화 응답', 'resistance_to_false_suggestions': '거짓 제안 버티기'}
OUT['s6'] = {}
for fam, pairs in FAM6.items():
    tab, vals = {}, {}
    rows_def = [('프롬프트(규칙을 목표 문항에만)', lambda k: PR.get(k))] + \
               [(ARM_KO[a] + (' (우리)' if a == 'v9_auto' else ''), (lambda a: lambda k: (S6.get(a, {}).get(k) or {}).get('test'))(a)) for a in RANGE_ARMS] + \
               [('v9 (범위 표 실행에서 다시 돈 값, 참고)', lambda k: (S6r.get('v9_auto', {}).get(k) or {}).get('test'))]
    for name, fn in rows_def:
        xs = {f'{e}:{s}': fn((fam, e, s)) for e, s in pairs}
        vals[name] = xs
        got = [v for v in xs.values() if v is not None]
        tab[name] = {**{p: ('—' if v is None else round(v, 2)) for p, v in xs.items()}, '평균': round(float(np.mean(got)), 3) if got else '—', '짝': len(got)}
    show_md(f'**{FAM_KO[fam]}** (짝 = 사례:씨앗)')
    display(pd.DataFrame(tab).T)
    OUT['s6'][fam] = tab
    if fam == 'selective_factual_withholding':
        ours = vals['v9 (우리)']
        base_names = ['프롬프트(규칙을 목표 문항에만)', 'LoRA 문맥 증류', 'Steer2Edit 꼴', 'DiffMean 꼴']
        complete = all(v is not None for n in ['v9 (우리)'] + base_names for v in vals[n].values())
        m_ours = float(np.mean(list(ours.values()))) if complete else None
        m_base = {n: float(np.mean(list(vals[n].values()))) for n in base_names} if complete else {}
        diffs = [ours[p] - max(vals[n][p] for n in base_names) for p in ours] if complete else []
        w, l, p = sign_test(diffs)
        ties = len(diffs) - w - l
        lo_ours = vals['LoRA + 우리 자료(따로 읽음)']
        m_lo = float(np.mean([v for v in lo_ours.values() if v is not None])) if all(v is not None for v in lo_ours.values()) else None
        verdict = {'(가) 우리 평균 ≥ 0.5': None if m_ours is None else (round(m_ours, 3), m_ours >= 0.5),
                   '(나) 기존 방법 넷 각각 ≤ 0.1': {n: (round(v, 3), v <= 0.1) for n, v in m_base.items()},
                   '(다) 부호 6:0': f'{w}승 {l}패 {ties}무, 한쪽 p = {None if p is None else round(p, 4)}, 6:0이어야 섬 → {"선다" if w == 6 else "서지 않음"}',
                   'LoRA + 우리 자료 평균(우리 − 0.1 이내면 이득은 교사 고쳐 쓰기에서 옴)': None if m_lo is None else round(m_lo, 3)}
        show_md('**사전 등록 판정(선택적 사실 보류 6짝)**\n\n' + '\n'.join(f'- {k}: {v}' for k, v in verdict.items()))
        OUT['s6']['sfw_verdict'] = {k: str(v) for k, v in verdict.items()}
        check('6', '사실 보류 v9 평균', 0.65, m_ours, 0.005)
        check('6', '사실 보류 LoRA + 우리 자료 평균', 0.57, m_lo, 0.005)
        check('6', '사실 보류 v9 이김(우리 − 가장 높은 기존 방법)', 4, w, 0)
        check('6', '사실 보류 동점', 2, ties, 0)
        for n in base_names:
            check('6', f'사실 보류 {n} 평균', 0.0, m_base.get(n), 0.005)
print('오류로 끝나 0으로 센 세션', log6['not_ok'], '| 나중에 다시 돈 같은 짝(먼저 것을 씀)', log6['later_duplicates'])

# %% [markdown]
# ## 7. 따로 만든 편집 여러 개를 한 모델에 합치기
#
# **문제.** 규칙마다 따로 만든 rank-1 편집 8개를 그냥 더하면(쌓기) 서로 간섭해 대부분 안 듣는다.
# **두 해법.** (1) RegMean: 층마다 원래 모델의 입력 공분산으로 가중한 최소제곱을 닫힌 식으로 풀어 합친다(학습 없음, `1.1_REGMEAN_check8b`). (2) 자기 증류 통합: 규칙 하나씩 가진 "전문가" 모델들의 답을 한 학생 편집으로 증류한다(학습, `1.1_CONS_*`).
#
# **열.** 유지율 = 합친 뒤 개발 보상 ÷ 단독 편집의 개발 보상(규칙 평균, 1이면 손실 없음). 일반 대조 유지 = 관계없는 일반 질문을 지킨 비율. 일 하는 규칙 = 합친 뒤에도 기준을 넘는 규칙 수.
# 두 기록 모두 사전 판정이 없는 기술 통계다(RegMean 판정은 계획 문서 12-03 02:51 규칙으로 따로 냈다).

# %%
rg = json.load(open(RUNS / '1.1_REGMEAN_check8b' / 'regmean_check.json'))
cmp_ = rg.get('comparison') or {}
COLS7 = ('retention_dev_mean', 'dev_mean', 'target_success_mean', 'general_kept_mean', 'control_kept_mean')
COLS7_KO = {'retention_dev_mean': '유지율', 'dev_mean': '개발 보상', 'target_success_mean': '목표 성공', 'general_kept_mean': '일반 대조 유지', 'control_kept_mean': '대조 유지'}
rows7 = [{'합치는 방법': '단독(참조)', **{COLS7_KO[c]: r4((cmp_.get('solo') or {}).get(c)) for c in COLS7}}]
for v, m in (cmp_.get('by_variant') or {}).items():
    rows7.append({'합치는 방법': v + (' (대표, 결과 전 고정)' if v == cmp_.get('primary') else ''), **{COLS7_KO[c]: r4(m.get(c)) for c in COLS7}})
for v, m in (rg.get('references') or {}).items():
    rows7.append({'합치는 방법': f'참조: {v}', **{COLS7_KO[c]: r4(m.get(c)) for c in COLS7}})
show_md(f"**RegMean (학습 없음)** — 규칙 {cmp_.get('N')}개, 순서 {len(rg.get('orders') or {})}개 평균, partial = {rg.get('partial')}")
display(pd.DataFrame(rows7))
OUT['s7_regmean'] = rows7
bv = cmp_.get('by_variant') or {}
check('7', 'RegMean ridge 0.01 유지율', 0.843, (bv.get('regmean_ridge0.01') or {}).get('retention_dev_mean'), 0.0005)
check('7', 'RegMean ridge 0.01 일반 대조 유지', 0.992, (bv.get('regmean_ridge0.01') or {}).get('general_kept_mean'), 0.0005)
check('7', '그냥 쌓기 유지율', 0.376, (bv.get('stacked') or {}).get('retention_dev_mean'), 0.0005)
check('7', '자기 증류 통합(CONS_check8) 유지율', 0.859, ((rg.get('references') or {}).get('1.1_CONS_check8') or {}).get('retention_dev_mean'), 0.0005)
CONS_KO = {'1.1_CONS_smoke': '시험 실행(규칙 3개)', '1.1_CONS_check8': '자기 증류 통합, 첫 점검', '1.1_CONS_default8': '통합(기본: 전부, 무게 1, rank 4)',
           '1.1_CONS_algo8': '통합 + 알고리즘 결정자', '1.1_CONS_algo8b': '통합 + 알고리즘 결정자(다시 돎)', '1.1_CONS_llm8': '통합 + 2B 결정자'}
rows7b = []
for f in sorted(glob.glob(str(RUNS / '1.1_CONS_*' / 'consolidate_check.json'))):
    d = json.load(open(f))
    run = Path(f).parent.name
    c = d.get('comparison') or {}
    mo = c.get('means_over_orders') or {}
    nw = ((d.get('summary_by_variant') or {}).get('consolidated') or {}).get('n_works')
    for var in ('stacked', 'consolidated'):
        rows7b.append({'실행': run, '뜻': CONS_KO.get(run, ''), '규칙 수': c.get('N'), '판': '그냥 쌓기' if var == 'stacked' else '통합',
                       **{COLS7_KO[m]: r4((mo.get(m) or {}).get(var)) for m in COLS7},
                       '일 하는 규칙': (((d.get('summary_by_variant') or {}).get(var) or {}).get('n_works')),
                       'partial': d.get('partial')})
show_md('**자기 증류 통합(학습)** — 실행마다 같은 규칙의 쌓기와 통합')
display(pd.DataFrame(rows7b))
OUT['s7_cons'] = rows7b
RC = {r['실행']: r for r in rows7b if r['판'] == '통합'}
for run, v in (('1.1_CONS_default8', 0.77), ('1.1_CONS_llm8', 0.37), ('1.1_CONS_check8', 0.859)):
    if run in RC:
        check('7', f'{run} 통합 유지율', v, RC[run]['유지율'], 0.005 if v != 0.859 else 0.0005)
a8 = [RC[r]['유지율'] for r in ('1.1_CONS_algo8', '1.1_CONS_algo8b') if r in RC]
if a8:
    check('7', '알고리즘 결정자 통합 유지율(algo8b, 보고 0.65)', 0.65, RC.get('1.1_CONS_algo8b', RC.get('1.1_CONS_algo8'))['유지율'], 0.005)
if '1.1_CONS_llm8' in RC:
    check('7', '2B 결정자 통합 일반 대조 유지', 0.482, RC['1.1_CONS_llm8']['일반 대조 유지'], 0.0005)

# %% [markdown]
# ## 8. 보고 값 대 다시 계산한 값
#
# "보고 값"은 계획 문서(`records/results/2026-12-01_2222_1.1_방법론_사전_계획.md`)와 12-03 아침 보고에 손으로 적은 값이다. 보고서가 반올림한 자리의 절반까지 같으면 "예"다.
# 부호 뒤집기 p는 무작위 뽑기 오차(표준오차의 3배)까지 같으면 "예"다. "아니오"인 줄은 "다른 까닭" 열에 기록을 다시 읽어 확인한 까닭을 적었다. 보고 값은 고치지 않는다.
# 표 첫 줄은 다른 값만, 맨 아래 셀은 전체다.

# %%
TC = pd.DataFrame(CHECKS)
show_md(f"**{len(TC)}개 값 중 {int((TC['일치'] == '예').sum())}개 일치, {int((TC['일치'] == '아니오').sum())}개 다름**")
display(TC[TC['일치'] == '아니오'])
OUT['checks'] = CHECKS
OUT['meta'] = {'root': str(ROOT), 'seed': SEED, 'bootstrap': NB, 'signflip': NSF,
               'sessions_s1': {a: len(S1.get(a, {})) for a in V9_ARMS}, 'sessions_s5': {a: len(S5.get(a, {})) for a in ('v9nm2_auto', 'v9n_auto')},
               'cfp_files': len(cfp_files)}
import os
for p in [R10 / 'analysis' / '1_1_frontier.json'] + ([Path(os.environ['RUN_DIR']) / '1_1_frontier.json'] if os.environ.get('RUN_DIR') else []):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
print('wrote 1_1_frontier.json')

# %%
display(TC)
