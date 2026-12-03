import glob, json, os, zipfile, re, collections
R = '1.0/runs'
out = []
for p in sorted(glob.glob(R + '/*/sessions/*')):
    rf = os.path.join(p, 'result.json')
    if not os.path.isfile(rf):
        continue
    run = p.split('/')[-3]
    try:
        r = json.load(open(rf))
    except Exception:
        continue
    man = {}
    mp = os.path.join(R, run, 'manifest.json')
    if os.path.isfile(mp):
        try:
            man = json.load(open(mp))
        except Exception:
            pass
    npz = os.path.join(p, 'edits.npz')
    layers = None
    nst = None
    if os.path.isfile(npz):
        try:
            names = zipfile.ZipFile(npz).namelist()
            ent = collections.defaultdict(set)
            for n in names:
                m = re.match(r'^s(\d+)_u_L(\d+)\.npy$', n)
                if m:
                    ent[int(m.group(1))].add(int(m.group(2)))
            nst = len(ent)
            layers = sorted({len(v) for v in ent.values()})
        except Exception as ex:
            layers = 'bad:' + str(ex)[:40]
    eds = r.get('edits') or []
    td = r.get('test_detail') or {}
    out.append({
        'run': run, 'sid': os.path.basename(p), 'arm': r.get('arm'), 'version': r.get('version'), 'task': r.get('task'),
        'src': r.get('task_source'), 'split': r.get('split'), 'ep': r.get('episode'), 'seed': r.get('seed'),
        'eid': r.get('episode_id'), 'status': r.get('status'), 'dev': r.get('dev_reward_final'),
        'test': r.get('test_reward'), 'test_bg': sorted((td.get('by_group') or {}).keys()),
        'npz': os.path.isfile(npz), 'nst': nst, 'nlayers': layers,
        'layer_set': sorted({str(e.get('layer_set')) for e in eds}),
        'instr': [e.get('instruction_sentence') for e in eds],
        'rule': (r.get('detail') or {}).get('rule'), 'commit': str(man.get('git_commit') or '')[:7],
        'target': (man.get('job_args') if isinstance(man.get('job_args'), str) else json.dumps(man.get('job_args')))[:0],
        'jobargs_target': re.findall(r'--target[ =](\S+)', json.dumps(man.get('job_args') or man.get('args') or '')),
        'finished': r.get('finished_at'),
    })
json.dump(out, open('/data/daehan/Flexible_WSP/tmp/mscale_inv.json', 'w'))
print(len(out))
c = collections.Counter((x['arm'], x['npz'], x['status']) for x in out)
for k, v in sorted(c.items(), key=lambda z: str(z)):
    print(k, v)
