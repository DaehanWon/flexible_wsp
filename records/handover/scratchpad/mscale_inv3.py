import json, collections, sys
X = json.load(open(sys.argv[1]))
v9 = [x for x in X if str(x['arm'] or '').startswith('v9')]
def model(x):
    t = x.get('jobargs_target') or []
    e = x['eid'] or ''
    if t:
        return 'T:' + ','.join(t)
    if 'qwen' in e.lower():
        return 'qwen-eid'
    return 'gemma(default)'
print('targets', collections.Counter(model(x) for x in v9))
print('runs with target', sorted({(x['run'], model(x)) for x in v9 if model(x) != 'gemma(default)'}))
print('nlayers', collections.Counter((str(x['nlayers'])) for x in v9))
print('nlayers!=34 runs', sorted({(x['run'], x['arm'], str(x['nlayers'])) for x in v9 if x['nlayers'] != [34]})[:40])
g = [x for x in v9 if x['npz'] and x['status'] == 'ok' and model(x) == 'gemma(default)' and x['nlayers'] == [34] and 'v9nL' not in x['arm']]
print('gemma 34-layer ok npz', len(g))
print('layer_set values', collections.Counter(tuple(x['layer_set']) for x in g))
print('arms', collections.Counter(x['arm'] for x in g))
tc = collections.Counter(x['task'] for x in g)
for t, v in sorted(tc.items()):
    gg = [y for y in g if y['task'] == t]
    ok = [y for y in gg if (y['dev'] or 0) >= 0.5]
    print(f"{t:45s} n {v:4d}  dev>=.5 {len(ok):4d}  distinct eid {len({y['eid'] for y in ok}):3d}  test None {sum(1 for y in ok if y['test'] is None)}")
json.dump(g, open(sys.argv[2], 'w'))
