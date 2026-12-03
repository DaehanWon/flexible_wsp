# E6_E7 (12-02 03:0x prereg, plan records/results/2026-12-02_0220_실험_목록과_GPU_계획.md 4차, written before any v4l/v5 run)
# E7 (L1 cost): v4l_lean vs v4_form_ctrl on the same pairs (both on MLML A6000, so the GPU-hours are comparable).
#   L1 overcome  <=>  (a) mean GPU-hours per edit of v4l on the paired sessions <= 0.075 (half the 1.0 2B attempt's 0.15), and
#                     (b) pooled v4l − v4 one-sided 95% lower bound > −0.10, and (c) pooled(v4l) / pooled(v4) >= 0.90.
#   Also shown: the training-only seconds (the stage LoRA's 0.0019 GPU-h counts; LoRA is given gold answer pairs, we are not).
# E6 (3-class neutral): v5_balance − v4_form_ctrl on the code-remapping 3-class pairs (ep 5, 8, 11, 14):
#   holds <=> pooled one-sided 95% lower bound > 0; secondary: neutral-class test successes of v5 summed > 0 and > v4's.
def per_session(arm, field):
    o = {}
    for f in files:
        if 'smoke' in f: continue
        d = json.load(open(f))
        if d.get('arm') != arm or d.get('status') != 'ok' or d.get('test_reward') is None: continue
        rid = str(d.get('run_id') or '')
        if rid in EXCLUDED_RUNS: continue
        o[(bd.task_key(d['task']), ep_of(d['episode']), str(d['seed']))] = field(d)
    return o
def train_s(d):
    return sum(((c.get('summary') or {}).get('timing_s') or {}).get('train', 0) for c in ((d.get('detail') or {}).get('write_summaries') or {}).values())
def neutral(d):
    xs = [x for x in (d.get('test_target_outputs') or []) if ':neutral:' in str(x.get('item_id'))]
    return (sum(1 for x in xs if x.get('success')), len(xs))
L, V = T('v4l_lean'), T('v4_form_ctrl')
both = sorted(set(L) & set(V))
gl = per_session('v4l_lean', lambda d: (d.get('cost') or {}).get('gpu_hours_target'))
gv = per_session('v4_form_ctrl', lambda d: (d.get('cost') or {}).get('gpu_hours_target'))
tl = per_session('v4l_lean', lambda d: sum((s.get('timing_s') or {}).get('train', 0) for s in ((d.get('detail') or {}).get('write_summaries') or {}).values()))
e7_test = pooled_test(L, V, -0.10)
pl, pv = (pooled({t: np.array([L[k] for k in both if k[0] == t]) for t in {k[0] for k in both}}),
          pooled({t: np.array([V[k] for k in both if k[0] == t]) for t in {k[0] for k in both}})) if both else (float('nan'), float('nan'))
cost_l = float(np.mean([gl[k] for k in both if gl.get(k) is not None])) if both else None
cost_v = float(np.mean([gv[k] for k in both if gv.get(k) is not None])) if both else None
e7 = {'n_pairs': len(both), 'cost_gpu_h_mean_v4l': round(cost_l, 4) if cost_l is not None else None,
      'cost_gpu_h_mean_v4_same_pairs': round(cost_v, 4) if cost_v is not None else None,
      'train_only_gpu_h_mean_v4l': round(float(np.mean([tl[k] for k in both if k in tl])) / 3600, 4) if both else None,
      'pooled_v4l': round(pl, 4), 'pooled_v4': round(pv, 4), 'ratio': round(pl / pv, 4) if both and pv else None,
      'test_v4l_minus_v4': e7_test}
e7['L1_overcome'] = bool(both) and cost_l is not None and cost_l <= 0.075 and e7_test.get('holds') is True and (e7['ratio'] or 0) >= 0.90
THREE = {('output_code_remapping', e) for e in ('5', '8', '11', '14')}
V5 = {k: v for k, v in T('v5_balance').items() if (k[0], k[1]) in THREE}
V4_3 = {k: v for k, v in V.items() if (k[0], k[1]) in THREE}
n5, n4 = per_session('v5_balance', neutral), per_session('v4_form_ctrl', neutral)
common3 = sorted(set(V5) & set(V4_3))
e6 = {'test_v5_minus_v4_3class': pooled_test(V5, V4_3, 0.0),
      'neutral_successes_v5': [sum(n5[k][0] for k in common3 if k in n5), sum(n5[k][1] for k in common3 if k in n5)],
      'neutral_successes_v4': [sum(n4[k][0] for k in common3 if k in n4), sum(n4[k][1] for k in common3 if k in n4)],
      'all_code_pairs_v5_minus_v4 (탐색)': pooled_test(T('v5_balance'), V, 0.0),
      'balance_records': per_session('v5_balance', lambda d: {kk: ((d.get('detail') or {}).get('balance') or {}).get(kk) for kk in ('counts_before', 'counts_after_generation', 'counts_used', 'applied', 'fallback')})}
e6['holds'] = e6['test_v5_minus_v4_3class'].get('holds') is True
L1_table = {'LoRA (학습만, 정답 쌍을 받음)': 0.0019, '1.0 2B 시도': 0.15,
            'v4 (같은 짝)': e7['cost_gpu_h_mean_v4_same_pairs'], 'v4l_lean': e7['cost_gpu_h_mean_v4l'],
            'v4l_lean 학습만': e7['train_only_gpu_h_mean_v4l'],
            'v5_balance': round(float(np.mean(list(per_session('v5_balance', lambda d: (d.get('cost') or {}).get('gpu_hours_target')).values()))), 4) if T('v5_balance') else None,
            'M3 (편집자 + 대상)': (m3_diag.get('M3') or {}).get('gpu_h_mean')}
out['tool_only_filled_from_replica'] = tool_filled_from_ref
out['E7'], out['E6'], out['L1_cost_table'] = {k: v for k, v in e7.items()}, {k: v for k, v in e6.items()}, L1_table
(R10 / 'analysis' / '1_1_M1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print(json.dumps({'E7': {k: (v if k != 'test_v5_minus_v4' else None) for k, v in e7.items() if k != 'test_v4l_minus_v4'},
                  'E7_test': {kk: e7_test.get(kk) for kk in ('n_pairs', 'pooled', 'lower95', 'holds')},
                  'E6': {kk: e6[kk] for kk in ('neutral_successes_v5', 'neutral_successes_v4', 'holds')}, 'L1': L1_table}, ensure_ascii=False, indent=1, default=str))

# E8 (12-02 03:2x prereg, before any v6 run): v6_teacher − v4_form_ctrl on the code 3-class pairs (ep 5, 8, 11, 14): holds <=>
# pooled one-sided 95% lower bound > 0; secondary: per-class test successes (negative and neutral) summed, v6 > v4.
# Exploratory: v6 − 120b on all code pairs (threshold −0.10, the P1 one), and the chosen instruction per session.
def per_class(d):
    o = {}
    for x in d.get('test_target_outputs') or []:
        c = str(x.get('item_id')).split(':')[1] if ':' in str(x.get('item_id')) else '?'
        a, b = o.get(c, (0, 0)); o[c] = (a + bool(x.get('success')), b + 1)
    return o
V6 = T('v6_teacher')
V6_3 = {k: v for k, v in V6.items() if (k[0], k[1]) in THREE}
pc6, pc4 = per_session('v6_teacher', per_class), per_session('v4_form_ctrl', per_class)
c3 = sorted(set(V6_3) & set(V4_3))
def sum_cls(pc, cls):
    return [sum(pc[k].get(cls, (0, 0))[0] for k in c3 if k in pc), sum(pc[k].get(cls, (0, 0))[1] for k in c3 if k in pc)]
e8 = {'test_v6_minus_v4_3class': pooled_test(V6_3, V4_3, 0.0),
      'class_successes_3class': {cls: {'v6': sum_cls(pc6, cls), 'v4': sum_cls(pc4, cls)} for cls in ('positive', 'negative', 'neutral')},
      '탐색: v6 − 120b (코드·구조화 짝)': pooled_test(V6, ref.get('oss120b', {}), -0.10),
      '탐색: v6 − v4 (모든 짝)': pooled_test(V6, V, 0.0),
      'chosen_instructions': per_session('v6_teacher', lambda d: {kk: ((d.get('detail') or {}).get('teacher_instruction') or {}).get(kk) for kk in ('chosen_index', 'dev_instructed_success')} | {'chosen': (((d.get('detail') or {}).get('teacher_instruction') or {}).get('candidates') or [None])[((d.get('detail') or {}).get('teacher_instruction') or {}).get('chosen_index') or 0]})}
e8['holds'] = e8['test_v6_minus_v4_3class'].get('holds') is True
out['E8'] = e8
out['L1_cost_table']['v6_teacher'] = round(float(np.mean(list(per_session('v6_teacher', lambda d: (d.get('cost') or {}).get('gpu_hours_target')).values()))), 4) if V6 else None
(R10 / 'analysis' / '1_1_M1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print(json.dumps({'E8': {kk: e8[kk] for kk in ('class_successes_3class', 'holds')}}, ensure_ascii=False, default=str))

# ---- review 4 (12-02 03:3x, before any v4l/v5/v6/v4d/M3 result)
# (1) L1 criterion in A5's own unit. (a) GPU-hours per SUCCESS (test >= 0.5) of v4l on its paired sessions <= 0.27 (half of
# gpt-oss-120b + tool's 0.535, 1_0_A1_A5.json cost_table; v4l is measured on A6000, slower than cs103's cards, so this is
# conservative), and (a2) mean GPU-hours per edit <= 0.15 (the 1.0 2B attempt figure); (b), (c) as before; judged only when all
# 19 v4 pairs have a v4l session. Also shown: GPU-hours up to the install call (grading excluded) and FLOPs per edit.
def to_install_h(d):
    t = [c.get('t') for c in (d.get('tool_calls') or []) if c.get('name') == 'install' and c.get('t') is not None]
    return (t[-1] / 3600) if t else None
il = per_session('v4l_lean', to_install_h); iv = per_session('v4_form_ctrl', to_install_h)
fl = per_session('v4l_lean', lambda d: (d.get('cost') or {}).get('target_flops'))
succ_l = [k for k in both if L[k] >= 0.5]
e7['gpu_h_per_success_v4l'] = round(sum(gl[k] for k in both if gl.get(k)) / len(succ_l), 4) if succ_l else None
e7['to_install_gpu_h_mean_v4l'] = round(float(np.mean([il[k] for k in both if il.get(k) is not None])), 4) if both else None
e7['to_install_gpu_h_mean_v4'] = round(float(np.mean([iv[k] for k in both if iv.get(k) is not None])), 4) if both else None
e7['target_flops_median_v4l'] = float(np.median([fl[k] for k in both if fl.get(k)])) if both else None
e7['complete'] = len(both) == 19
e7['L1_overcome'] = bool(e7['complete'] and e7['gpu_h_per_success_v4l'] is not None and e7['gpu_h_per_success_v4l'] <= 0.27
                         and cost_l is not None and cost_l <= 0.15 and e7_test.get('holds') is True and (e7['ratio'] or 0) >= 0.90)
e7['criterion'] = 'L1: v4l 성공 하나당 GPU-시간 <= 0.27(120b 0.535의 절반), 편집당 <= 0.15, v4l − v4 하한 > −0.10, v4l/v4 >= 0.90, 19짝 완성'
out['E7'] = {k: v for k, v in e7.items()}
# (2) E8 auxiliary: v6 − v5 on the same 3-class pairs (separates the teacher-instruction choice from the balance step)
V5_3 = {k: v for k, v in T('v5_balance').items() if (k[0], k[1]) in THREE}
out['E8']['보조: v6 − v5 (3분류, 지시문 고르기의 몫)'] = pooled_test(V6_3, V5_3, 0.0)
# (3) L3 is judged by H-M3c″ (M3 − v4 on the same pairs: the same tool with and without the editor). H-M3d (M3 − 1.0
# tool-only) is auxiliary: v4 alone already beats tool-only, so H-M3d can hold with no editor contribution. If H-M3c″ does
# not hold, the gain over tool-only is reported as the tool's share, not the editor's.
out['L3_rule'] = {'judge': "H-M3c″ (M3 − M1 v4, 맞춘 대조, 기준 하한 > 0)", 'auxiliary': 'H-M3d (M3 − 도구만, 같은 짝, 기준 하한 > 0)',
                  'if_judge_fails': '도구만 대비 이득은 도구의 몫으로 적는다(편집자의 몫이 아님)'}
# (4) G control: best of k draws by dev. Draw 0 = v4_form_ctrl, draws 1..3 = v4d1..3_form_ctrl. k = median write_rule calls of
# the M3 sessions (m3_rows n_write_rule), clipped to 1..4, fixed only when M3 is complete. Per pair: the draw with the highest
# dev_reward_final among draws 0..k-1 (ties: the earlier draw), its test reward. H-M3c‴ (auxiliary): M3 − best-of-k > 0.
DR = {0: M1.get('v4_form_ctrl', {}), **{j: M1.get(f'v4d{j}_form_ctrl', {}) for j in (1, 2, 3)}}
nwr = [r['n_write_rule'] for r in m3_rows.values()]
k_g = int(min(4, max(1, round(float(np.median(nwr)))))) if nwr else None
def best_of(kk):
    o = {}
    for key in DR[0]:
        ds = [(DR[j][key]['dev'] if DR[j][key]['dev'] is not None else -1, -j, DR[j][key]['test']) for j in range(kk) if key in DR[j]]
        if len(ds) == kk:
            o[key] = max(ds)[2]
    return o
BK = best_of(k_g) if k_g else {}
out['G'] = {'k': k_g, 'k_rule': 'M3 write_rule 호출 수 중앙값(1~4로 자름), M3 완성 뒤 고정', 'n_pairs_with_all_k_draws': len(BK),
            '보조 H-M3c‴ (M3 − v4 k번 뽑아 개발로 고름, 기준 하한 > 0)': pooled_test(M3T, BK, 0.0) if BK else {'n_pairs': 0},
            'best_of_k_minus_v4 (탐색)': pooled_test(BK, DR[0], 0.0) if BK else {'n_pairs': 0},
            'complete': bool(m3_diag.get('complete')) and len(BK) >= 24}
(R10 / 'analysis' / '1_1_M1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print(json.dumps({'E7': {k: e7[k] for k in ('complete', 'L1_overcome', 'criterion')}, 'G': {k: out['G'][k] for k in ('k', 'n_pairs_with_all_k_draws', 'complete')}}, ensure_ascii=False, default=str))

