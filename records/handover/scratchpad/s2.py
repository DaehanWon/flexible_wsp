import json,glob,os,subprocess
R='/data/daehan/Flexible_WSP/1.0/runs/'
def g(o,*ks,d=None):
    for k in ks:
        if isinstance(o,dict) and k in o: o=o[k]
        elif isinstance(o,list) and isinstance(k,int) and k<len(o): o=o[k]
        else: return d
    return o
runs=['1.1_M1v9g_A','1.1_M1v9g_B','1.1_M1fast_A','1.1_M1fast_B','1.1_LORA_lr2e4','1.1_M1v9d_devL','1.1_M1v10d_cfA','1.1_M1v10d_cfB']
for r in runs:
    print('#####',r)
    for f in sorted(glob.glob(R+r+'/sessions/*/result.json'),key=os.path.getmtime):
        j=json.load(open(f))
        print('\n==',j.get('arm'),j.get('task'),'ep',j.get('episode'),'seed',j.get('seed'),'status',j.get('status'))
        print(' dev',round(j.get('dev_reward_final') or 0,4),'test',round(j.get('test_reward') or 0,4),'tsucc',j.get('test_target_success'),'base',g(j,'test_detail','target_success_base'),'ckept',j.get('test_control_kept'),'kl',j.get('control_next_token_kl'),'gpu_h',g(j,'cost','gpu_hours_target'),'wall',g(j,'cost','wall_clock_s'),'tok',g(j,'budget_used','target_tokens'))
        print(' dev_tsucc',g(j,'dev_detail_final','target_success'),'dev_base',g(j,'dev_detail_final','target_success_base'),'dev_ckept',g(j,'dev_detail_final','control_kept'),'side',g(j,'dev_detail_final','side_effect_same_answer'),'ntest',g(j,'test_detail','target_count'),'ndev',g(j,'dev_detail_final','target_count'))
        print(' start',j.get('started_at'),'fin',j.get('finished_at'),'chosen',g(j,'detail','chosen'),'final',j.get('final_edit_id'),'teacher',g(j,'detail','teacher_v9','chosen'),'lean',json.dumps(g(j,'detail','lean')))
        for tc in j.get('tool_calls',[]):
            rs=tc.get('returned_summary',{})
            print('  call t',tc.get('t'),tc.get('name'),'sec',tc.get('seconds'),'best_k',rs.get('best_k'),'best_dev',rs.get('best_dev_reward'),'devs',rs.get('dev_rewards'),'matched',rs.get('matched'),'pos',rs.get('positives'),'timing',json.dumps(rs.get('timing_s')))
            ws=g(tc,'record','warm_start')
            if ws:
                w=dict(ws); 
                print('   WS',json.dumps(w))
            print('   two_stage',json.dumps(g(tc,'record','strength_two_stage')))
        for e in j.get('edits',[]):
            lc=g(e,'fit','loss_curve') or []
            if e.get('kind')!='lora': print('  edit',e.get('edit_id'),'k',e.get('strength_k'),'u_norm',e.get('u_norm'),'curve',[(x.get('step'),x.get('ce'),x.get('kl')) for x in lc])
        for k in ['write_summaries']:
            ws=g(j,'detail',k)
            if ws: print('  WSUM',{a:(b.get('best_dev_reward'),b.get('timing_s',{}).get('total')) for a,b in ws.items()})
        for k in g(j,'detail',d={}):
            if 'timing' in k or 'cost' in k or 'rescue' in k or 'pool' in k: print('  D.',k,json.dumps(g(j,'detail',k))[:1500])
        ce=g(j,'detail','contrast_examples') or []
        for c in ce[:6]: print('   CX',json.dumps(c,ensure_ascii=False)[:400])
        if r=='1.1_LORA_lr2e4':
            print('  ckpt',[(c['step'],c['dev_reward'],c['train_s'],c.get('dev_eval_s')) for c in g(j,'detail','lora','checkpoints')])
print('#### progress')
for r in ['1.1_M1v9g_A','1.1_M1v9g_B','1.1_M1fast_B']:
    print(r,open(R+r+'/progress.json').read()); print(open(R+r+'/log.txt').read()[-1500:])
print(subprocess.run('date; ls /data/daehan/Flexible_WSP/code/v9g_259e83c/1.0/tools/ | head -50; grep -n "warm_start\|def warm\|skipped\|pool_rescue\|second_below" /data/daehan/Flexible_WSP/code/v9g_259e83c/1.0/tools/write_tool.py /data/daehan/Flexible_WSP/code/v9g_259e83c/1.0/tools/run_1_1_auto.py | head -80',shell=True,capture_output=True,text=True).stdout)
