cd /data/daehan/Flexible_WSP/1.0/runs && python3 - <<'EOF'
import json, glob, os
rows = []
for d in sorted(glob.glob('*/sessions/*')):
    s = os.path.basename(d)
    if any(x in s for x in ('counterfact', 'selective_factual', 'factual_update')):
        continue
    f = os.path.join(d, 'result.json')
    if not os.path.exists(f):
        rows.append((d, 'NO_RESULT')); continue
    try:
        r = json.load(open(f))
    except Exception as e:
        rows.append((d, 'BAD', str(e)[:40])); continue
    arm = r.get('arm') or ''
    if not arm.startswith('v9'):
        continue
    wc = (r.get('budget_used') or {}).get('wall_clock_s')
    rows.append((d, r.get('task'), r.get('episode'), r.get('split'), r.get('seed'), arm, r.get('status'),
                 None if r.get('dev_reward_final') is None else round(r['dev_reward_final'], 3),
                 None if r.get('test_reward') is None else round(r['test_reward'], 3),
                 None if wc is None else round(wc), os.path.exists(os.path.join(d, 'edits.npz')),
                 (r.get('detail') or {}).get('layer_set') if isinstance(r.get('detail'), dict) else None))
for r in rows:
    print('\t'.join(str(x) for x in r))
EOF