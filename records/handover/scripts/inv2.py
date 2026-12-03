import json, collections, re
X = json.load(open('/data/daehan/Flexible_WSP/tmp/mscale_inv.json'))
v9 = [x for x in X if str(x['arm'] or '').startswith('v9')]
print('v9-family sessions', len(v9))
c = collections.Counter()
for x in v9:
    model = (x['eid'] or '').split('/')[3] if x['eid'] and len(x['eid'].split('/')) > 3 else '?'
    c[(x['arm'], model, str(x['nlayers']), x['npz'], x['status'])] += 1
for k, v in sorted(c.items(), key=lambda z: str(z)):
    print(k, v)
# runs by arm with model
rc = collections.Counter((x['run'], x['arm'], (x['eid'] or '').split('/')[3] if x['eid'] else '?', str(x['nlayers'])) for x in v9)
print('--- runs')
for k, v in sorted(rc.items()):
    print(k, v)
print('--- task families (gemma, 34 layers, npz, ok)')
g = [x for x in v9 if x['npz'] and x['status'] == 'ok' and x['eid'] and 'gemma-3-4b-it' in x['eid'] and x['nlayers'] == [34]]
tc = collections.Counter((x['task'], x['src']) for x in g)
for k, v in sorted(tc.items(), key=str):
    dv = [y['dev'] for y in g if (y['task'], y['src']) == k]
    print(k, v, 'dev>=0.5:', sum(1 for d in dv if d is not None and d >= 0.5), 'distinct eps(dev>=.5):',
          len({y['eid'] for y in g if (y['task'], y['src']) == k and (y['dev'] or 0) >= 0.5}),
          'test None:', sum(1 for y in g if (y['task'], y['src']) == k and y['test'] is None))
