#### cell 0
# 1.1 M1·M3 분석: 작은 편집자도 큰 대상을 고치게 하는 방법
사전 계획 `records/results/2026-12-01_2222_1.1_방법론_사전_계획.md`의 판정 규칙대로 계산한다(처음 sha256 39b52737; 23:1x 판정 보완으로 H-M3c′ 추가, M3 결과가 하나도 없을 때).
- H-M1: M1 `auto_rule` − 1.0 도구만, 과제별 짝 차이, 95% 하한 > 0이면 "섬". H-M1s: `auto_style` − `auto_rule`(탐색용).
- M3(2B + `write_rule` 한 문장 인터페이스), 묶은 평균의 단측 95% 하한(부트스트랩 5번째 백분위수):
  - H-M3a: M3 − 2B + 1.0 도구 > 0
  - H-M3b: M3 − 120b + 1.0 도구 > −0.10 (1.0 P1과 같은 문턱, 중심 검정)
  - H-M3c: M3 − M1 `auto_rule` > 0 (사전 등록 그대로)
  - H-M3c′: M3 − M1 `v3_both`(v3s, M3와 같은 질문 만들기·선택을 편집자 없이) > 0. 해석은 이쪽을 우선한다.
- 짝 = 같은 과제·episode·seed. 묶음 = 1.0 P1과 같은 방식(과제 평균 → 벤치마크 평균 → 벤치마크끼리 같은 무게). 부트스트랩은 과제 안에서 짝을 다시 뽑는다(1만 번, seed 20261205). 짝이 하나뿐인 과제는 흔들림이 0이므로 짝 하나 빼기 값을 함께 낸다.

입력: M1 세션(MLML, 앞머리 `m1v2__`, `m1v3__`)은 hostsync가 `1.0/runs_hosts/` 아래로 받아 온다. M3 세션(cs103, run id `1.1_M3_*`, 실험 이름 `1.1_M3`)은 `1.0/runs/`로 받아 온다. 1.0 쪽 값은 `build_data.load_sessions`에서 읽는다(실험 이름이 `1.0_X`인 것만 읽으므로 M3가 1.0 열에 섞이지 않는다). 출력: `1.0/analysis/1_1_M1.json`.
#### cell 1
import json, sys, glob, hashlib
from pathlib import Path
import numpy as np
ROOT = Path.cwd()
while not (ROOT / '1.0' / 'dashboard' / 'build_data.py').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / '1.0' / 'dashboard'))
import build_data as bd
R10 = ROOT / '1.0'
PLAN = ROOT / 'records' / 'results' / '2026-12-01_2222_1.1_방법론_사전_계획.md'
plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()[:16] if PLAN.exists() else None
S, *_ = bd.load_sessions(R10)
def ep_of(x):
    return str(x).split('/')[-1]
ref, ref_raw = {}, {}
for s in S:
    if s['col'] in ('tool_only', 'oss120b', 'qwen2b', 'random_search'):
        k = (bd.task_key(s['task']), ep_of(s['episode']), str(s['seed']))
        ref.setdefault(s['col'], {})[k] = s['test_reward'] or 0.0
        ref_raw.setdefault(s['col'], {})[k] = s['_raw']
# M1 (MLML). v2: m1v2__ (auto_rule, auto_style). v3s: m1v3__ (v3_both: auto_style generation, short teacher answers first,
# the better of the generated-question edit and the pool-question edit by dev reward).
# Left out: run 1.1_M1v3_a* (v3 with auto_rule generation, cancelled in its first session at 23:0x, replaced by v3s).
EXCLUDED_RUNS = ('1.1_M1v3_a', '1.1_M1v4_a', '1.1_M1v4_b')   # v4 a/b: cancelled 12-02 02:0x, question parser defect (0 generated lines on format rules); v4 results come from a2/b2 only
pats = ['runs_hosts/**/m1v2__*/result.json', 'runs/**/m1v2__*/result.json',
        'runs_hosts/**/m1v3__*/result.json', 'runs/**/m1v3__*/result.json',
        'runs_hosts/**/m1v4__*/result.json', 'runs/**/m1v4__*/result.json',
        'runs_hosts/**/m1v4l__*/result.json', 'runs/**/m1v4l__*/result.json',   # E7 v4l_lean (12-02 03:0x prereg, plan 4차)
        'runs_hosts/**/m1v5__*/result.json', 'runs/**/m1v5__*/result.json',     # E6 v5_balance (12-02 03:0x prereg)
        'runs_hosts/**/m1ref__*/result.json', 'runs/**/m1ref__*/result.json',
        'runs_hosts/**/m1v6__*/result.json', 'runs/**/m1v6__*/result.json',     # E8 v6_teacher (12-02 03:2x prereg)
        'runs_hosts/**/m1v4d__*/result.json', 'runs/**/m1v4d__*/result.json']   # G draws v4d1..3 (12-02 03:3x prereg)   # tool_only_ref: the 1.0_A tool-only arm for M3 pairs with no 1.0_A record
# v4_form_ctrl: 12-02 00:0x prereg
files = sorted({f for p in pats for f in glob.glob(str(R10 / p), recursive=True)})
M1, m1_dups, m1_excluded = {}, [], []
for f in files:
    d = json.load(open(f))
    rid = str(d.get('run_id') or '')
    if rid in EXCLUDED_RUNS or any(('/' + x + '_m/') in f or ('/' + x + '/') in f for x in EXCLUDED_RUNS):
        m1_excluded.append(f.split('/1.0/')[-1]); continue
    if 'smoke' in f or 'smoke' in rid:          # smoke runs (p.md §4.4) never count; their result.json says status ok
        m1_excluded.append(f.split('/1.0/')[-1]); continue
    if d.get('status') != 'ok' or d.get('test_reward') is None:
        continue
    x = d.get('detail') or {}
    k = (bd.task_key(d['task']), ep_of(d['episode']), str(d['seed']))
    row = {'test': d['test_reward'], 'dev': d.get('dev_reward_final'), 'kept': x.get('n_contrast_kept'),
           'after_prefilter': x.get('n_after_prefilter'), 'used': x.get('used'),
           'gpu_h': (d.get('cost') or {}).get('gpu_hours_target'), 'started': d.get('started_at'), 'sid': d.get('session_id')}
    prev = M1.setdefault(d['arm'], {}).get(k)
    if prev is not None and (prev['sid'], str(prev['started'])) == (row['sid'], str(row['started'])):
        continue                               # the same session copied to two folders, not a second run
    if prev is not None:                       # §4.5 spirit: the earliest start, never the better of two
        m1_dups.append(row['sid'])
        if str(row['started']) >= str(prev['started']):
            continue
    M1[d['arm']][k] = row
# M3 (cs103, run.py sessions, experiment 1.1_M3). Reruns after an infrastructure failure end in _r2.
m3pats = ['runs/1.1_M3_*/result.json', 'runs_hosts/**/1.1_M3_*/result.json']
m3files = sorted({f for p in m3pats for f in glob.glob(str(R10 / p), recursive=True)})
M3, m3_all, m3_dups = {}, [], []
for f in m3files:
    d = json.load(open(f))
    # review 02:3x: only the 2B editor's M3 main sessions (other editors or seeds get their own experiment names; smoke never counts)
    if d.get('experiment') != '1.1_M3' or d.get('status') == 'smoke' or 'smoke' in str(d.get('run_id') or '') or 'smoke' in f \
            or str(d.get('editor') or '').split('/')[-1].lower() != 'qwen3.5-2b':
        continue
    cost = d.get('cost') or {}
    row = {'run_id': d.get('run_id'), 'status': d.get('status'), 'test': d.get('test_reward'), 'dev': d.get('dev_reward_final'),
           'format_errors': d.get('format_errors'), 'valid_tool_calls': d.get('valid_tool_calls'),
           'n_edits': len(d.get('edits') or []), 'final_edit': d.get('final_edit_id'), 'end_reason': d.get('end_reason'),
           'gpu_h': (cost.get('gpu_hours_editor') or 0) + (cost.get('gpu_hours_target') or 0), 'started': d.get('started_at'),
           'tools': [c.get('name') for c in (d.get('tool_calls') or [])]}
    m3_all.append(row)
    if d.get('test_reward') is None:
        continue
    k = (bd.task_key(d['task']), ep_of(d.get('episode_id') or d.get('episode')), str(d['seed']))
    if k in M3:
        m3_dups.append(row['run_id'])
        if str(row['started']) >= str(M3[k]['started']):
            continue
    M3[k] = row
print(len(files), 'M1 files;', {a: len(v) for a, v in M1.items()}, '| excluded', len(m1_excluded), '| dups', len(m1_dups))
print(len(m3files), 'M3 files;', len(M3), 'M3 pairs with a test reward; dups', m3_dups)
#### cell 2
# M1_TESTS (per task, pre-registered for H-M1; the rest exploratory)
SEED, NB = 20261205, 10000
def paired(A, B):
    out = {}
    for k in sorted(set(A) & set(B)):
        out.setdefault(k[0], []).append(A[k] - B[k])
    return {t: np.array(v, float) for t, v in out.items()}
def task_ci(x):
    rng = np.random.default_rng(SEED)
    bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(NB)])
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
def table(A, B):
    d = paired(A, B)
    return {t: {'n': len(x), 'mean': round(float(x.mean()), 4), 'ci95': task_ci(x), 'holds': bool(task_ci(x)[0] > 0) if len(x) >= 2 else None,
                'note': '짝 하나: 흔들림을 계산할 수 없어 판정하지 않음' if len(x) < 2 else ''} for t, x in d.items()}
def T(arm):
    return {k: v['test'] for k, v in M1.get(arm, {}).items()}
tests = {}
for arm in ('auto_rule', 'auto_style', 'v3_both', 'v4_form_ctrl'):
    if arm in M1:
        tests[f'{arm}_minus_tool_only'] = table(T(arm), ref.get('tool_only', {}))
        tests[f'{arm}_minus_120b'] = table(T(arm), ref.get('oss120b', {}))
        tests[f'{arm}_minus_2b'] = table(T(arm), ref.get('qwen2b', {}))
for a, b in (('auto_style', 'auto_rule'), ('v3_both', 'auto_style'), ('v3_both', 'auto_rule'), ('v4_form_ctrl', 'v3_both')):   # H-v4a = v4_form_ctrl_minus_v3_both
    if a in M1 and b in M1:
        tests[f'{a}_minus_{b}'] = table(T(a), T(b))
diag = {arm: {'sessions': len(v), 'mean_test': round(float(np.mean([r['test'] for r in v.values()])), 4) if v else None,
              'dev_zero': sum(1 for r in v.values() if not r['dev']), 'kept_median': float(np.median([r['kept'] or 0 for r in v.values()])) if v else None,
              'used': {u: sum(1 for r in v.values() if str(r['used']) == u) for u in sorted({str(r['used']) for r in v.values()})},
              'gpu_h_mean': round(float(np.mean([r['gpu_h'] or 0 for r in v.values()])), 4) if v else None} for arm, v in M1.items()}
rows = {arm: {f'{k[0]}|{k[1]}|{k[2]}': dict({kk: vv for kk, vv in r.items() if kk != 'started'}, tool_only=ref.get('tool_only', {}).get(k),
                                               oss120b=ref.get('oss120b', {}).get(k), qwen2b=ref.get('qwen2b', {}).get(k))
              for k, r in sorted(v.items())} for arm, v in M1.items()}
print(json.dumps({'tests': tests, 'diagnostics': diag}, ensure_ascii=False, indent=1)[:5000])
