import json, collections, sys, re
g = json.load(open(sys.argv[1]))
ARM_ORDER = {'v9_auto': 0, 'v9x_auto': 1, 'v9f_auto': 2}
def kind(t):
    t = str(t)
    return ('fact' if t.startswith('counterfact_') else 'withholding' if t == 'selective_factual_withholding' else
            'structured' if t == 'structured_response_default' else 'format' if t.startswith('ifeval_') else 'other')
ok = [x for x in g if (x['dev'] or 0) >= 0.5 and x['test'] is not None]
by = collections.defaultdict(list)
for x in ok:
    by[x['eid']].append(x)
pick = []
for eid, xs in sorted(by.items()):
    xs.sort(key=lambda x: (-(x['dev'] or 0), ARM_ORDER.get(x['arm'], 9), x['arm'], x['run'], x['sid']))
    pick.append(dict(xs[0], n_alt=len(xs)))
print('distinct episodes with dev>=0.5:', len(pick))
for k, v in sorted(collections.Counter((kind(x['task']), x['task'] if kind(x['task']) != 'fact' else '') for x in pick).items()):
    print(k, v)
print('--- non-fact rules')
for x in pick:
    if kind(x['task']) != 'fact':
        print(x['task'], x['ep'], x['arm'], x['run'], round(x['dev'], 3), 'test', round(x['test'], 3), '| nst', x['nst'], '|', len(' '.join(i or '' for i in x['instr'])), 'chars |', (x['instr'] or [''])[0][:260])
print('--- fact rule text lengths')
L = [len(' '.join(i or '' for i in x['instr'])) for x in pick if kind(x['task']) == 'fact']
print('n', len(L), 'mean chars', sum(L) / len(L), 'max', max(L), 'min', min(L))
for x in pick[:6]:
    print(x['task'], x['ep'], x['instr'][:2])
print('nst>1', [(x['task'], x['ep'], x['nst']) for x in pick if (x['nst'] or 0) > 1])
json.dump(pick, open(sys.argv[2], 'w'))
