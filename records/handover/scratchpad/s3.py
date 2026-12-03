import json,glob,os,subprocess,re
R='/data/daehan/Flexible_WSP/1.0/runs/'
def g(o,*ks,d=None):
    for k in ks:
        if isinstance(o,dict) and k in o: o=o[k]
        else: return d
    return o
runs=['1.1_M1v9g_A','1.1_M1v9g_B','1.1_M1fast_A','1.1_M1fast_B','1.1_LORA_lr2e4','1.1_M1v9d_devL','1.1_M1v10d_cfA','1.1_M1v10d_cfB']
for r in runs:
    print('#####',r)
    for f in sorted(glob.glob(R+r+'/sessions/*/result.json'),key=os.path.getmtime):
        j=json.load(open(f))
        tcs=[t for t in j.get('tool_calls',[]) if t.get('name')!='install']
        w=[(t.get('t'),t.get('seconds'),g(t,'returned_summary','positives'),g(t,'returned_summary','best_dev_reward'),g(t,'returned_summary','timing_s','train'),len(g(t,'returned_summary','dev_rewards',d=[]) or [])) for t in tcs]
        print(j.get('arm'),j.get('task'),j.get('episode'),j.get('seed'),'| dev %.3f test %.3f'%(j.get('dev_reward_final') or 0,j.get('test_reward') or 0),'tsucc',j.get('test_target_success'),'ck',round(j.get('test_control_kept') or 0,3),'kl',round(j.get('control_next_token_kl') or 0,4),'| gpu_h',g(j,'cost','gpu_hours_target'),'wall',g(j,'cost','wall_clock_s'),'tok',g(j,'budget_used','target_tokens'),'tin',g(j,'cost','target_tokens_in'),'tout',g(j,'cost','target_tokens_out'),'flops %.3e'%(g(j,'cost','target_flops') or 0),'|',(j.get('started_at') or '')[11:19],(j.get('finished_at') or '')[11:19],'| chosen',g(j,'detail','chosen'),'k',g(j,'edits',d=[{}])[-1].get('strength_k') if j.get('edits') else None,'| writes(t,sec,pos,dev,train,nk)',w,'steps',g(j,'detail','lean','steps'))
        cp=g(j,'detail','cost_parts')
        if cp: print('   CP',json.dumps({k:v for k,v in cp.items() if k!='note'}),'chosen_step',g(j,'detail','lora','chosen','step'),'ckpt',[(c['step'],c['dev_reward'],c['train_s']) for c in g(j,'detail','lora','checkpoints')]); print('   NOTE',cp.get('note'))
        tp=g(j,'detail','timing_prepare')
        if tp: print('   TP',json.dumps(tp)[:600])
src=open('/data/daehan/Flexible_WSP/code/v9g_259e83c/1.0/tools/write_tool.py').read().split('\n')
idx=[i for i,l in enumerate(src) if 'warm_start_rank1' in l or 'def warm' in l]
print('IDX',idx)
if idx:
    a=max(0,idx[0]-45); print('\n'.join('%d: %s'%(i+1,src[i][:230]) for i in range(a,min(len(src),a+190))))
print(subprocess.run('date',shell=True,capture_output=True,text=True).stdout)
for r in ['1.1_M1v9g_A','1.1_M1v9g_B']:
    print(open(R+r+'/log.txt').read()[-700:])
