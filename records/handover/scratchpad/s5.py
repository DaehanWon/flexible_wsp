import json,glob,os,subprocess
R='/data/daehan/Flexible_WSP/1.0/runs'
d=json.load(open(R+'/1.1_STACK_check9/stack_check.json'))
for k in ['skipped','reproduction','summary_per_order','summary_by_N','reading','errors','warnings','gpu_hours']:
    print('STACK',k,json.dumps(d.get(k),ensure_ascii=False)[:1800])
for rd in sorted(glob.glob(R+'/1.1_*')):
    p=rd+'/status.json'
    if os.path.exists(p):
        try: s=json.load(open(p))
        except: continue
        if s.get('state')=='running' or (s.get('updated_at') or '')>='2026-12-03T00:05':
            print(os.path.basename(rd),s.get('state'),'|',str(s.get('stage'))[:70],'| k/n',s.get('k'),s.get('n'),'| start',(s.get('started_at') or '')[5:16],'upd',(s.get('updated_at') or '')[5:16])
    rp=rd+'/result.json'
    if 'M3p9b' in rd and os.path.exists(rp):
        r=json.load(open(rp)); c=r.get('cost') or {}
        if r.get('task'): print('   M3p9b',r.get('task'),r.get('episode'),'tr',r.get('test_reward'),'gT',c.get('gpu_hours_target'),'gE',c.get('gpu_hours_editor'))
for run in ['1.1_M1v9g_A','1.1_M1v9g_B','1.1_M1fast_A','1.1_M1fast_B','1.1_M1v9r_A','1.1_M1v9r_B']:
    for f in sorted(glob.glob(R+'/'+run+'/sessions/*/result.json')):
        r=json.load(open(f)); 
        if (r.get('finished_at') or '')>='2026-12-03T00:05': print('NEW',run,r.get('arm'),r.get('task'),r.get('episode'),'tr',r.get('test_reward'),'dev',r.get('dev_reward_final'),'g',(r.get('cost') or {}).get('gpu_hours_target'),r.get('finished_at')[11:16])
print('NOW', subprocess.run("TZ=Asia/Seoul date '+%m-%d %H:%M KST'",shell=True,capture_output=True,text=True).stdout.strip())
