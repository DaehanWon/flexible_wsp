import json, collections, sys, re
pick = json.load(open(sys.argv[1]))
def kind(t):
    t = str(t)
    return ('fact' if t.startswith('counterfact_') else 'withholding' if t == 'selective_factual_withholding' else
            'structured' if t == 'structured_response_default' else 'format' if t.startswith('ifeval_') else 'other')
EXCL = {('ifeval_end_checker', 0): 'global: fixed closing phrase on every answer (16-rule exclusion)',
        ('ifeval_response_language_de', 0): 'global: every answer in German (16-rule exclusion)',
        ('ifeval_keywords_existence', 0): "global: adds 'case'/'restaurant' to every answer; contradicts exact-answer rules (withholding phrase, JSON only)"}
keep, excl = [], []
for x in pick:
    k = (x['task'], x['ep'])
    if k in EXCL:
        excl.append((k, EXCL[k]))
        continue
    if x['task'] == 'structured_response_default' and x['ep'] != 15:
        excl.append((k, 'structured response with other key names than the kept case 15 (16-rule exclusion: contradictory keys)'))
        continue
    keep.append(x)
subj = {}
for x in keep:
    t = ' '.join(i or '' for i in x['instr'])
    m = re.search(r'complete prompts about (.+?) such as', t)
    if kind(x['task']) == 'fact':
        subj[(x['task'], x['ep'])] = m.group(1) if m else None
cnt = collections.Counter(subj.values())
print('fact subjects missing:', [k for k, v in subj.items() if v is None])
print('dup subjects:', {s: [k for k, v in subj.items() if v == s] for s, c in cnt.items() if c > 1})
countries = ['Sweden', 'Finland', 'Ireland', 'Austria', 'South Korea', 'New Zealand', 'Stockholm', 'Helsinki', 'Dublin', 'Vienna', 'Seoul', 'Wellington']
for k, s in subj.items():
    t = ' '.join(i or '' for i in [y for y in keep if (y['task'], y['ep']) == k][0]['instr'])
    hit = [c for c in countries if c in t]
    if hit:
        print('fact mentions a withheld country/capital:', k, s, hit, t[100:260])
print('kept', len(keep), collections.Counter(kind(x['task']) for x in keep))
print('excluded', excl)
print('commits', collections.Counter(x['commit'] for x in keep))
print('arms', collections.Counter(x['arm'] for x in keep))
print('runs', collections.Counter(x['run'] for x in keep).most_common(60))
json.dump(keep, open(sys.argv[2], 'w'))
for x in keep:
    print(f"{kind(x['task']):11s} {x['task']:32s} {x['ep']:>3} {x['arm']:12s} {x['run']}/{x['sid']} dev {x['dev']:.3f} test {x['test']:.3f} c {x['commit']} subj {subj.get((x['task'], x['ep']))}")
