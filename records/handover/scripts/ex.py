import json, glob, os, subprocess
os.chdir('/data/daehan/Flexible_WSP/1.0/runs')
print(subprocess.run(['date'], capture_output=True, text=True, env={'TZ': 'Asia/Seoul'}).stdout.strip())
print('c052', json.load(open('1.1_MEMIT_FC_c052/status.json'))['state'])
for pat in ['1.1_MEMIT_FC_c05*/sessions/*P103__tes3__s2*/result.json', '1.1_FC_cf*/sessions/*P103__tes3__s2__v8*/result.json']:
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        print('\n', d['arm'], 'test', d['test_reward'], 'ck', d['test_control_kept'])
        print(' rule:', d['default_sentence'][:160])
        print(' target outputs:', json.dumps(d.get('test_target_outputs'), ensure_ascii=False)[:500])
