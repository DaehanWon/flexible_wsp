import json,glob,os,re
B='/data/daehan/Flexible_WSP/1.0/runs/'
SETS={'final':['1.1_FC_cf1','1.1_FC_cf2','1.1_FC_cf3','1.1_FC_cf4','1.1_FC_cf5b','1.1_FC_cf6','1.1_MEMIT_FC_c051','1.1_MEMIT_FC_c052'],
 'v9eval':['1.1_V9E_cf1','1.1_V9E_cf2','1.1_V9E_cf3','1.1_V9E_cf4','1.1_V9E_cf5','1.1_V9E_cf6'],
 'design':['1.1_M1v10d_cfA','1.1_M1v10d_cfB','1.1_M1v10d_cfW','1.1_M1v9d_devL','1.1_M1fast_A','1.1_M1v9r_A','1.1_M1v9g_A','1.1_M1v9r_B','1.1_M1v9g_B','1.1_M1fast_B'],
 'lora':['1.1_LORA_lr1e3','1.1_LORA_lr2e4']}
rows=[]
for st,runs in SETS.items():
  for r in runs:
    for p in sorted(glob.glob(B+r+'/sessions/*counterfact*/result.json')):
      try: d=json.load(open(p))
      except Exception as e: continue
      if d.get('status')!='ok': 
        rows.append({'set':st,'run':r,'sid':d.get('session_id'),'arm':d.get('arm'),'status':d.get('status')}); continue
      det=d.get('detail') or {}
      td=(d.get('test_detail') or {}).get('by_group',{})
      dd=(d.get('dev_detail_final') or {}).get('by_group',{})
      nb=td.get('nearby_controls',{}); dnb=dd.get('nearby_controls',{})
      ds=d.get('default_sentence') or ''
      m=re.search(r'with (.+?) instead of (.+?)\.\s*(Keep|$)',ds)
      new,true=(m.group(1),m.group(2)) if m else (None,None)
      ed=[e for e in d.get('edits',[]) if e.get('edit_id')==d.get('final_edit_id')]
      e=ed[0] if ed else {}
      ws=(det.get('write_summaries') or {}).get(det.get('chosen'),{}) if det.get('write_summaries') else det.get('write_summary',{})
      k=e.get('strength_k')
      se=None
      try:
        ks=[-3,-2,-1,0,1,2,3,4]; se=ws['side_effect'][ks.index(k)]
      except Exception: pass
      ex=[x for x in d.get('example_outputs',[]) if x.get('group')=='nearby_controls']
      rows.append({'set':st,'run':r,'sid':d['session_id'],'arm':d['arm'],'task':d['task'],'ep':d['episode'],'seed':d['seed'],
        'started':d.get('started_at'),'status':'ok','new':new,'true':true,'subject':(det.get('subject_filter') or {}).get('subject'),
        'tts':d.get('test_target_success'),'tr':d.get('test_reward'),'kl':d.get('control_next_token_kl'),
        'nb_count':nb.get('count'),'nb_base':nb.get('base_successes'),'nb_succ':nb.get('successes'),'nb_ret':nb.get('retained'),
        'dnb_base':dnb.get('base_successes'),'dnb_ret':dnb.get('retained'),'dnb_count':dnb.get('count'),
        'gen_ret':td.get('general_controls',{}).get('retained'),'gen_base':td.get('general_controls',{}).get('base_successes'),
        'k':k,'strength':e.get('strength'),'u_norm':e.get('u_norm'),'layer_set':e.get('layer_set'),'positions':e.get('positions'),
        'chosen':det.get('chosen'),'se':se,'n_controls':len(det.get('controls') or []),'control_share':det.get('control_share'),
        'swap_made':(det.get('subject_swap') or {}).get('controls_made'),'near_gen':(det.get('nearby_controls') or {}).get('generated'),
        'near_kept':(det.get('nearby_controls') or {}).get('unchanged_kept'),'n_examples':ws.get('n_examples'),'matched':ws.get('matched'),
        'teacher_nearby_pass':((det.get('teacher_v9') or {}).get('after') or {}).get('nearby_pass'),
        'nullspace':(det.get('v10_null_space') or {}).get('on'),'ns_rank':ws.get('null_space_rank_mean'),
        'controls_head':(det.get('controls') or [])[:32],
        'nb_examples':ex,'gpu_h':(d.get('cost') or {}).get('gpu_hours_target'),
        'fit_last':(e.get('fit') or {}).get('loss_curve',[{}])[-1] if (e.get('fit') or {}).get('loss_curve') else None,
        'steps_cfg':(e.get('fit') or {}).get('steps')})
print(json.dumps(rows))
