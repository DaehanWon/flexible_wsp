import json,glob,sys
for f in sorted(glob.glob('1.0/runs/mlml_bengio/1.1_M1v9e_*/sessions/*/result.json')):
    d=json.load(open(f))
    if d.get('task') in ('selective_factual_withholding','resistance_to_false_suggestions','structured_response_default','default_response_language'):
        print(d.get('task'),d.get('episode'),d.get('seed'),d.get('arm'),'tr',d.get('test_reward'),'dev',d.get('dev_reward_final'),'g',(d.get('cost') or {}).get('gpu_hours_target'))
for f in glob.glob('1.0/runs_hosts/1.1_M1ref_prompt_n/diag_ceiling.json')+glob.glob('1.0/runs/mlml_bengio/1.1_M1ref_prompt_n/diag_ceiling.json'):
    d=json.load(open(f)); print(f, list(d.keys())[:20]); 
    rows=d.get('rows') or d.get('pairs') or []
    for r in rows[:60]:
        if isinstance(r,dict): print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if not isinstance(v,(list,dict)) and (not isinstance(v,str) or len(v)<50)})
    break
