import json, glob, os, re, sys
R = '/data/daehan/Flexible_WSP/1.0/runs'
pairs = set()
for run in ['1.1_MEMIT_FC_c051', '1.1_MEMIT_FC_c052']:
    st = json.load(open(f'{R}/{run}/status.json'))
    a = st['job_argv']
    p = a[a.index('--pairs') + 1]
    for x in p.split(','):
        t, e, s = x.split(':')
        pairs.add((t, int(e), int(s)))
print('NPAIRS', len(pairs), file=sys.stderr)
pat = re.compile(r'__(counterfact_P\d+)__tes(\d+)__s(\d+)__(.+)$')
out = []
for d in glob.glob(f'{R}/*/sessions/*'):
    m = pat.search(os.path.basename(d))
    if not m:
        continue
    key = (m.group(1), int(m.group(2)), int(m.group(3)))
    if key not in pairs:
        continue
    rec = {'run': d.split('/')[-3], 'session': os.path.basename(d), 'task': key[0], 'ep': key[1], 'seed': key[2], 'arm': m.group(4)}
    f = os.path.join(d, 'result.json')
    if not os.path.exists(f):
        rec['missing'] = True
        out.append(rec)
        continue
    try:
        r = json.load(open(f))
    except Exception as ex:
        rec['bad'] = str(ex)
        out.append(rec)
        continue
    td = r.get('test_detail') or {}
    bg = td.get('by_group') or {}
    det = r.get('detail') or {}
    cp = det.get('cost_parts') or {}
    rec.update({
        'top_keys': sorted(r.keys()) if len(out) < 3 else None,
        'status': r.get('status'), 'error': (str(r.get('error'))[:200] if r.get('error') else None),
        'split': r.get('split'), 'task_r': r.get('task'), 'episode_r': r.get('episode'), 'seed_r': r.get('seed'),
        'started_at': r.get('started_at'), 'finished_at': r.get('finished_at'),
        'test_reward': r.get('test_reward'), 'test_target_success': r.get('test_target_success'),
        'test_control_kept': r.get('test_control_kept'), 'kl': r.get('control_next_token_kl'),
        'dev_reward_final': r.get('dev_reward_final'), 'final_edit_id': r.get('final_edit_id'),
        'tgt': bg.get('targets'), 'near': bg.get('nearby_controls'), 'gen': bg.get('general_controls'),
        'cost': r.get('cost'), 'cost_parts': {k: v for k, v in cp.items() if k != 'note'},
        'rule': (det.get('rule') or '')[:400], 'version': det.get('version'),
        'installed': det.get('installed'),
        'tto': [{k: (v[:400] if isinstance(v, str) else v) for k, v in x.items()} for x in (r.get('test_target_outputs') or [])],
        'near_examples': [{k: (v[:300] if isinstance(v, str) else v) for k, v in x.items()} for x in (r.get('example_outputs') or []) if x.get('group') == 'nearby_controls'],
    })
    b = det.get('baseline')
    if isinstance(b, dict):
        z = b.get('z_opt') or {}
        rec['memit'] = {
            'rewrite': b.get('requested_rewrite'),
            'z': {k: z.get(k) for k in ['delta_norm', 'clamp_norm', 'steps_run', 'stop_reason', 'converged', 'z_err_after_install', 'init_norm']},
            'nll': b.get('request_prompt_target_nll'),
            'layers': [{k: L.get(k) for k in ['layer', 'z_err', 'post_norm_out_norm', 'moved_norm', 'post_norm_moved_norm', 'moved_cos_requested', 'write_fraction_v_dot_k', 'null_dim']} for L in (b.get('layers') or [])],
            'timing': b.get('timing_s'), 'mom2_computed': (b.get('mom2') or {}).get('computed_now'), 'mom2_seconds': (b.get('mom2') or {}).get('seconds'),
            'mom2_ntok': (b.get('mom2') or {}).get('n_tokens'),
        }
    out.append(rec)
json.dump(out, sys.stdout)
