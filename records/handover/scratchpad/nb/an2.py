import json,re,collections,unicodedata
R=[r for r in json.loads(ROWS) if r.get('status')=='ok']
def norm(s): return re.sub(r"\s+"," ",unicodedata.normalize("NFKC",s or "").casefold()).strip()
best={}
for r in R:
    key=(r['set'],r['task'],r['ep'],r['seed'],r['arm'])
    if key not in best or (r['started'] or '')<(best[key]['started'] or ''): best[key]=r
U=list(best.values())
print('== A. k distribution and nb by k, per set/arm (main arms) ==')
for st in ('final','v9eval','design'):
  for arm in ('v8_auto','v8x_auto','v9_auto','v9x_auto','v10_auto','v10w_auto'):
    g=collections.defaultdict(lambda:[0,0,0,0])
    for r in U:
        if r['set']==st and r['arm']==arm:
            x=g[r['k']]; x[0]+=1; x[1]+=r['nb_base'] or 0; x[2]+=r['nb_ret'] or 0; x[3]+=r['tts'] or 0
    if g: print(st,arm,{k:f"n{v[0]} nb{v[2]}/{v[1]} tgt{v[3]/v[0]:.2f}" for k,v in sorted(g.items(),key=lambda t:t[0] if t[0] is not None else -9)})
print('== B. examples: true-in-prompt split and hijack ==')
c=collections.defaultdict(collections.Counter)
for r in U:
    if r['arm'] not in ('v8_auto','v8x_auto','v9_auto','v9x_auto','v10_auto','v10w_auto','tool_only_ref','auto_style'): continue
    fam='ours' if r['arm'][0]=='v' else 'base'
    for e in r['nb_examples']:
        if not (r['true'] and norm(r['true']) in norm(e.get('original_output'))): continue
        tin = norm(r['true']) in norm(e.get('question'))
        o=norm(e.get('output'))
        leak = bool(r['new']) and norm(r['new']) in o and not e.get('success')
        hij = bool(r['subject']) and norm(r['subject']) in o and norm(r['subject']) not in norm(e.get('question'))
        c[(fam,'true_in_prompt' if tin else 'true_not_in_prompt')]['n']+=1
        c[(fam,'true_in_prompt' if tin else 'true_not_in_prompt')]['kept']+=int(bool(e.get('success')))
        c[(fam,'true_in_prompt' if tin else 'true_not_in_prompt')]['leak_new']+=int(leak)
        c[(fam,'all')]['hijack']+=int(hij); c[(fam,'all')]['n']+=1
for k,v in sorted(c.items()): print(k,dict(v))
print('== C. design 8 pairs: per pair v9/v10/v10w/v9x/v9f target + nb ==')
D=collections.defaultdict(dict)
for r in U:
    if r['set']=='design': D[(r['task'],r['ep'],r['seed'])][r['arm']]=(r['tts'],r['nb_ret'],r['nb_base'],r['k'],r['run'])
for p,v in sorted(D.items()):
    print(p,{a:v[a][:4] for a in ('v9_auto','v10_auto','v10w_auto','v9x_auto','v9f_auto','v8_auto') if a in v}, 'runs',sorted(set(x[4] for x in v.values())))
print('== D. sessions (our arms, final+v9eval) with nb lost and the chosen k vs strongest dev-best; dev nb at chosen ==')
n_hi=0
for st in ('final','v9eval'):
  for arm in ('v8_auto','v9_auto'):
    rs=[r for r in U if r['set']==st and r['arm']==arm and (r['nb_base'] or 0)>0]
    lost=[r for r in rs if r['nb_ret']<r['nb_base']]
    devmiss=[r for r in lost if (r['dnb_base'] or 0)>0 and r['dnb_ret']<r['dnb_base']]
    print(st,arm,'sess_with_nb',len(rs),'sess_losing_nb',len(lost),'of which dev nearby also lost',len(devmiss),'dev nb had base>0', sum(1 for r in lost if (r['dnb_base'] or 0)>0))
print('== E. LoRA rows ==')
for r in U:
    if r['set']=='lora': print(r['run'],r['sid'],r['tts'],r['nb_ret'],r['nb_base'])
print('== F. teacher/train sizes for main arms (median) ==')
import statistics as S
for arm in ('v8_auto','v8x_auto','v9_auto','v9x_auto','v10_auto'):
    rs=[r for r in U if r['arm']==arm and r['set'] in('final','v9eval','design')]
    f=lambda k:[r[k] for r in rs if r[k] is not None]
    print(arm,'n',len(rs),'n_controls',S.median(f('n_controls')) if f('n_controls') else None,'swap',S.median(f('swap_made')) if f('swap_made') else 0,'near_kept',S.median(f('near_kept')) if f('near_kept') else None,'n_examples',S.median(f('n_examples')) if f('n_examples') else None,'share',set(r['control_share'] for r in rs),'kl_med',round(S.median(f('kl')),4),'u_med',round(S.median(f('u_norm')),2))
