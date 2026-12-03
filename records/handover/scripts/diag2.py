import json, glob
import numpy as np
R = '/data/daehan/Flexible_WSP/1.0/runs'
res = {}
for arm in ['memit_chat05_ref', 'alphaedit_chat05_ref']:
    pc, tim, steps, nll, ratio_l, zerr, eff = [], {}, [], [], [], [], []
    for f in glob.glob(f'{R}/1.1_MEMIT_FC_c05*/sessions/*{arm}/result.json'):
        d = json.load(open(f))
        b = d['detail']['baseline']
        z = b['z_opt']
        if z.get('stop_reason') != 'loss':
            steps.append((d['task'], d['episode'], d['seed'], z.get('stop_reason'), z.get('steps_run'), d.get('test_reward')))
        for L in b.get('layers') or []:
            if L.get('post_norm_moved_cos_requested') is not None:
                pc.append(L['post_norm_moved_cos_requested'])
            ratio_l.append((L['layer'], L['z_err'] / L['post_norm_out_norm'] if L.get('post_norm_out_norm') else None,
                            (L.get('post_norm_moved_norm') or 0) / L['post_norm_out_norm'] if L.get('post_norm_out_norm') else None))
        for k, v in (b.get('timing_s') or {}).items():
            tim.setdefault(k, []).append(v)
        nll.append(((b.get('request_prompt_target_nll') or {}).get('after_install'), d.get('test_reward')))
        zerr.append(z.get('z_err_after_install', 0) / z['delta_norm'] if z.get('delta_norm') else None)
        eff.append(d['detail'].get('cost_parts', {}).get('gpu_hours_arm'))
    res[arm] = {'post_norm_moved_cos_median': round(float(np.median(pc)), 3),
                'post_norm_moved_over_postnorm_median': round(float(np.median([r[2] for r in ratio_l if r[2] is not None])), 3),
                'req_over_postnorm_by_layer_median': {L: round(float(np.median([r[1] for r in ratio_l if r[0] == L and r[1] is not None])), 2) for L in sorted({r[0] for r in ratio_l})},
                'timing_median_s': {k: round(float(np.median(v)), 1) for k, v in tim.items()},
                'not_loss_stop': steps,
                'nll_after_lt1_count': sum(1 for x, t in nll if x is not None and x < 1.0),
                'nll_after_lt1_test_success': sum(1 for x, t in nll if x is not None and x < 1.0 and (t or 0) >= 0.5),
                'gpu_hours_arm_median': round(float(np.median([e for e in eff if e is not None])), 4)}
# one-off covariance statistics: any session in any MEMIT run that computed it
mom = []
for f in glob.glob(f'{R}/1.1_MEMIT_*/sessions/*/result.json'):
    d = json.load(open(f))
    m = ((d.get('detail') or {}).get('baseline') or {}).get('mom2') or {}
    if m.get('computed_now'):
        mom.append((f.split('/')[-4], d.get('arm'), m.get('seconds'), m.get('n_tokens'), (d.get('cost') or {}).get('gpu_hours_target')))
res['mom2_computed_sessions'] = mom
print(json.dumps(res, ensure_ascii=False, indent=1))
