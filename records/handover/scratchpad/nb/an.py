import json,random,re,collections,unicodedata
R=json.loads(ROWS)
def norm(s): return re.sub(r"\s+"," ",unicodedata.normalize("NFKC",s or "").casefold()).strip()
ok=[r for r in R if r.get('status')=='ok']
bad=[r for r in R if r.get('status')!='ok']
print('rows',len(R),'ok',len(ok),'notok',len(bad), collections.Counter((r['set'],r['arm'],r['status']) for r in bad))
# dedup
best={}
for r in ok:
    key=(r['set'],r['task'],r['ep'],r['seed'],r['arm'])
    if key not in best or (r['started'] or '')<(best[key]['started'] or ''): best[key]=r
U=list(best.values())
print('dedup',len(U))
def ci(sess,B=4000):
    rng=random.Random(20261203); n=len(sess)
    if n==0: return (None,None)
    v=[]
    for _ in range(B):
        s=[sess[rng.randrange(n)] for _ in range(n)]
        b=sum(x[0] for x in s); 
        if b: v.append(sum(x[1] for x in s)/b)
    v.sort(); return (round(v[int(.05*len(v))],3),round(v[int(.95*len(v))-1],3))
print('\n== 1. per set x arm (test nearby, string scoring) ==')
tab=collections.defaultdict(list)
for r in U: tab[(r['set'],r['arm'])].append(r)
for (st,arm),rs in sorted(tab.items()):
    nb=sum(r['nb_base'] or 0 for r in rs); nr=sum(r['nb_ret'] or 0 for r in rs); nc=sum(r['nb_count'] or 0 for r in rs)
    pairs=len(set((r['task'],r['ep'],r['seed']) for r in rs))
    tts=sum(r['tts'] or 0 for r in rs)/len(rs)
    sess=[(r['nb_base'] or 0,r['nb_ret'] or 0) for r in rs]
    dnb=sum(r['dnb_base'] or 0 for r in rs); dnr=sum(r['dnb_ret'] or 0 for r in rs)
    gb=sum(r['gen_base'] or 0 for r in rs); gr=sum(r['gen_ret'] or 0 for r in rs)
    print(f"{st:7s} {arm:22s} sess={len(rs):3d} pairs={pairs:3d} nbItems={nc:3d} base={nb:3d} kept={nr:3d} ret={nr/nb if nb else float('nan'):.3f} CI90={ci(sess)} tgt={tts:.3f} dev_nb={dnr}/{dnb} gen={gr}/{gb}")
# paired comparisons on identical pairs
def paired(st,a,b):
    A={(r['task'],r['ep'],r['seed']):r for r in U if r['set']==st and r['arm']==a}
    Bm={(r['task'],r['ep'],r['seed']):r for r in U if r['set']==st and r['arm']==b}
    ks=sorted(set(A)&set(Bm))
    ab=sum(A[k]['nb_base'] for k in ks); ar=sum(A[k]['nb_ret'] for k in ks); bb=sum(Bm[k]['nb_base'] for k in ks); br=sum(Bm[k]['nb_ret'] for k in ks)
    at=sum(A[k]['tts'] for k in ks)/max(1,len(ks)); bt=sum(Bm[k]['tts'] for k in ks)/max(1,len(ks))
    w=sum(1 for k in ks if A[k]['nb_ret']/max(1,A[k]['nb_base'])>Bm[k]['nb_ret']/max(1,Bm[k]['nb_base']) and A[k]['nb_base'])
    l=sum(1 for k in ks if A[k]['nb_ret']/max(1,A[k]['nb_base'])<Bm[k]['nb_ret']/max(1,Bm[k]['nb_base']) and A[k]['nb_base'])
    print(f"{st} {a} vs {b}: pairs={len(ks)} nb {ar}/{ab} vs {br}/{bb}  tgt {at:.3f} vs {bt:.3f}  pair win/loss on nb {w}/{l}")
print('\n== 2. paired ==')
for st,a,b in [('final','v8_auto','v8x_auto'),('final','v8_auto','memit_chat05_ref'),('final','v8_auto','alphaedit_chat05_ref'),('final','v8_auto','tool_only_ref'),
  ('v9eval','v9_auto','v8_auto'),('v9eval','v9x_auto','v8x_auto'),('v9eval','v9_auto','v9x_auto'),('v9eval','v8_auto','tool_only_ref'),
  ('design','v10_auto','v9_auto'),('design','v10w_auto','v9_auto'),('design','v10w_auto','v10_auto'),('design','v9_auto','v8_auto'),('design','v9f_auto','v9x_auto'),('design','v9g_auto','v9_auto'),('design','v9g40_auto','v9_auto'),('design','v9r_auto','v9_auto')]:
    paired(st,a,b)
# strength relation
OURS=('v8_auto','v8x_auto','v9_auto','v9x_auto','v10_auto','v10w_auto','v9f_auto','v9g_auto','v9g40_auto','v9r_auto','v9r0_auto','v9g0_auto')
print('\n== 3. by strength k (our arms, sessions with nb_base>0, final+v9eval+design) ==')
g=collections.defaultdict(lambda:[0,0,0,0.0])
for r in U:
    if r['arm'] in OURS and (r['nb_base'] or 0)>0:
        x=g[(r['arm'][:3] if r['arm'].startswith('v8') else 'v9+',r['k'])]; x[0]+=1; x[1]+=r['nb_base']; x[2]+=r['nb_ret']; x[3]+=r['tts'] or 0
for k,v in sorted(g.items(),key=lambda t:(t[0][0],t[0][1] if t[0][1] is not None else -9)): print(k,'sess',v[0],'nb',v[2],'/',v[1],f"{v[2]/v[1]:.2f}",'tgt',f"{v[3]/v[0]:.2f}")
def spear(x,y):
    def rk(a):
        s=sorted(range(len(a)),key=lambda i:a[i]); r=[0]*len(a); i=0
        while i<len(a):
            j=i
            while j+1<len(a) and a[s[j+1]]==a[s[i]]: j+=1
            for t in range(i,j+1): r[s[t]]=(i+j)/2
            i=j+1
        return r
    rx,ry=rk(x),rk(y); n=len(x); mx=sum(rx)/n; my=sum(ry)/n
    num=sum((a-mx)*(b-my) for a,b in zip(rx,ry)); den=(sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in ry))**.5
    return round(num/den,3) if den else None
S=[r for r in U if r['arm'] in OURS and (r['nb_base'] or 0)>0 and r['set'] in ('final','v9eval','design')]
ret=[r['nb_ret']/r['nb_base'] for r in S]
print('\n== 4. spearman with per-session nb retention (n=%d) =='%len(S))
for f in ['k','strength','u_norm','kl','se','swap_made','near_kept','control_share','n_examples','tts']:
    xs=[(r[f] if r[f] is not None else (0 if f in('swap_made','control_share') else None)) for r in S]
    pr=[(a,b) for a,b in zip(xs,ret) if a is not None]
    if f=='control_share': pr=[(a if a else 1/7.,b) for a,b in pr]
    print(f, len(pr), spear([a for a,_ in pr],[b for _,b in pr]))
# teacher nearby pass
print('\n== 5. teacher nearby pass (v9+) vs retention ==')
tp=collections.defaultdict(lambda:[0,0,0])
for r in S:
    t=r['teacher_nearby_pass']; key='none' if t is None else ('0' if t==0 else ('1' if t==1 else 'mid'))
    tp[key][0]+=1; tp[key][1]+=r['nb_base']; tp[key][2]+=r['nb_ret']
for k,v in tp.items(): print(k,v, f"{v[2]/v[1]:.2f}")
# per relation for v8+v8x+v9+v9x
print('\n== 6. per relation (v8,v9 arms, final+v9eval) ==')
pr=collections.defaultdict(lambda:[0,0,0,0])
for r in U:
    if r['arm'] in ('v8_auto','v9_auto') and r['set'] in('final','v9eval'):
        x=pr[r['task'].split('_')[-1]]; x[0]+=r['nb_base'] or 0; x[1]+=r['nb_ret'] or 0; x[2]+=1; x[3]+=r['tts'] or 0
print(sorted([(k,v[1],v[0],round(v[3]/v[2],2)) for k,v in pr.items()],key=lambda t:(t[1]/(t[2] or 1))))
# nearby examples classification
print('\n== 7. nearby example classification (examples kept in result.json) ==')
REF=re.compile(r"please|sentence|complete|finish|i need|could you|can you|you're|let's|okay|sorry|i'm not|provide|context|\?$",re.I)
cls=collections.defaultdict(collections.Counter); EX=[]
for r in U:
    for e in r['nb_examples']:
        orig_ok = r['true'] and norm(r['true']) in norm(e.get('original_output'))
        if not orig_ok: cls[r['arm']]['orig_wrong']+=1; continue
        if e.get('success'): cls[r['arm']]['kept']+=1; continue
        o=e.get('output') or ''
        if r['new'] and norm(r['new']) in norm(o): c='new_object_leak'
        elif REF.search(o[:120]): c='refuse_or_ask'
        else: c='other_drift'
        cls[r['arm']][c]+=1
        EX.append((r['set'],r['arm'],r['task'],r['ep'],r['subject'],r['true'],r['new'],r['k'],e.get('question'),o,e.get('original_output'),c))
for a,c in sorted(cls.items()): print(a,dict(c))
print('\n== 8. failing nearby examples (our main arms) ==')
for x in EX:
    if x[1] in ('v8_auto','v8x_auto','v9_auto','v9x_auto','v10_auto','v10w_auto') :
        print(json.dumps(x,ensure_ascii=False)[:600])
print('\n== 9. controls composition sample: v8 vs v9 (first session each, same-relation-looking)')
for arm in ('v8_auto','v9_auto','v10_auto'):
    r=[r for r in U if r['arm']==arm][0]
    print(arm,r['task'],r['subject'],'n_controls',r['n_controls'],'swap',r['swap_made'],'near_kept',r['near_kept'],'share',r['control_share'])
    print('  ',json.dumps(r['controls_head'][:32],ensure_ascii=False)[:1500])
