import json, os, subprocess
os.chdir('/data/daehan/Flexible_WSP/1.0/runs')
print(subprocess.run(['date'], capture_output=True, text=True, env={'TZ': 'Asia/Seoul'}).stdout.strip())

def show(obj, depth=0, maxlen=1200):
    s = json.dumps(obj, ensure_ascii=False)
    print(s[:maxlen] + (' ...[%d chars]' % len(s) if len(s) > maxlen else ''))

for fn in ['decisions.json', 'sleep_decide.json', 'evidence.json']:
    p = '1.1_SLEEP_decide/' + fn
    d = json.load(open(p))
    print('\n==', p, type(d).__name__, (list(d.keys()) if isinstance(d, dict) else len(d)))
    if isinstance(d, dict):
        for k, v in d.items():
            print('--', k)
            show(v, maxlen=1500)
    else:
        show(d, maxlen=3000)
print('\n== log tail')
print(''.join(open('1.1_SLEEP_decide/log.txt').readlines()[-25:]))
s = json.load(open('1.1_STACK_check9/stack_check.json'))
print('\n== stack keys', list(s.keys()))
for k in s:
    if k in ('summary', 'verdict', 'retention', 'by_n', 'result'):
        show(s[k], maxlen=1500)
for d in ['1.1_CONS_smoke', '1.1_CONS_check8', '1.1_T2_check', '1.1_RANGE_prompt', '1.1_RANGE_v9_sfw', '1.1_M3pref_v9', '1.1_LORA_design11']:
    print(d, 'exists' if os.path.exists(d) else 'absent')
