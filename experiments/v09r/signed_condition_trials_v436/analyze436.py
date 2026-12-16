from task436 import HOME,rd,wr,dig,Counter,np,gzip,json,D,V
from field436 import frozen,BR
from actor436 import EYE,COMP,SG,Y,cohort
def lp(a):return np.log(np.maximum(a,1e-30))
def fixed(e):
 k=e['source'];return (e['root'],k[0],k[1],k[2],k[3])
def parse(r,M):
 n=48;cc=np.array(r['C']);y=np.concatenate((np.zeros((n,1,2),int),D[cc]),1);net=(y[:,:,0]-y[:,:,1]);lab=SG[cc];d=r['d'];z=np.array(r['Z'])[:,d];hs=np.array(r['HS']);S=np.array(r['S']);w0=np.array(r['prior']);hK=np.array(r['scope']);qa=r['qa'];pair=qa['chosen']['pair'];u=qa['random']['pair'];qz={int(i):v for i,v in r['zz'].items()};cut=cohort(S[pair],hs);ok=qa['distinct'] and np.any(cut==1) and np.any(cut==-1);read=qa['chosen'];basis=np.array(read['basis']).reshape(3,3,6,3,6);hf=np.array(read['h']);zz=[qz[t] for t in pair];a0,a1=COMP[zz];q0,q1=a0//6,a1//6;m0,m1=a0%6,a1%6;joint=(hf[:,None,None,None,None]*basis).sum(0);cp=basis.sum((1,3));ln={'before':0};so={};by=np.stack([D[z//12][cut==a].mean(0) if np.any(cut==a) else np.array([0.,0.]) for a in (1,-1)])
 if ok:
  plus=np.flatnonzero(cut==1);minus=np.flatnonzero(cut==-1);m=min(len(plus),len(minus));ep=V[z[plus[:m]]//12];em=V[z[minus[:m]]//12];H=1+np.sign(ep-em);opts=H!=1;pp=read['pred_effect'];pred_net=np.array(pp)@np.array([1,-1]);hidden=by@np.array([1,-1]);fwd=lp(cp[H,m0,m1])-lp((hf@cp.reshape(3,-1)).reshape(6,6)[m0,m1])
  fy=basis[:,q0,:,q1,:];cond=lp(fy[H,m0,m1])-lp(fy[H].sum((1,2)));pmarg=joint[q0,:,q1,:];un=lp(pmarg[m0,m1])-lp(pmarg.sum());alt=hf[0]*fy[0]+hf[2]*fy[2]
  split=cp[0].argmax()!=cp[2].argmax();so=dict(pairs=m,hi=len(plus),lo=len(minus),actual_counts=np.bincount(H,minlength=3).tolist(),forecast=read['h'],future_effect=by.tolist(),pOpp=int(pred_net[0]>0>pred_net[1]),realOpp=int(hidden[0]>0>hidden[1]),reverseOpp=int(hidden[1]>0>hidden[0]),any_opposite_pair=int(((ep*em)<0).any()),opposite_pairs=int(((ep*em)<0).sum()),pred_diff=float(pred_net[0]-pred_net[1]),true_diff=float(hidden[0]-hidden[1]),first_signal_mae=float(abs(pred_net-hidden).mean()),forward=float(fwd.mean()),after_terminal=float((cond-un).mean()),difference_modals=int(split),n_nonzero=int(opts.sum()),nonzero_sum=float((cond[opts]-lp(alt[m0,m1])+lp(alt.sum())).sum()) if opts.any() else 0)
 else:H=np.array([],int)
 arms={}
 for nm in BR:
  p=r['pros'][nm];lk=r['locks'][nm];act=lk['act'];v=p['v'];g,l=y[:,act].mean(0);f=net[:,v].sum();confirm=V[r['check'][str(v)]];bb=dict(g=float(g),l=float(l),net=float(g-l),act=act,nom=v,step=sum(lk['price']),go=lk['played'],failed=lk['failed'],nom_positive=int(f>0),nom_negative=int(f<0),nom_tie=int(f==0),positive_accept=int(f>0 and act!=0),negative_accept=int(f<0 and act!=0),verify_positive=int(confirm>0),verify_positive_accept=int(confirm>0 and act!=0))
  if nm!='repeat':
   for phase,src in [('diag',p['after']),('final',lk['after'])]:
    P=np.asarray(src['p'])@EYE;pb=P[np.arange(3)[None,:],lab];bb[phase+'_logloss']=float(-lp(pb).mean());bb[phase+'_rare_sum']=float(-lp(pb[lab!=1]).sum());bb[phase+'_rare_n']=int((lab!=1).sum());bb[phase+'_nom_logloss']=float(-lp(pb[:,v-1]).mean())
    ph=np.array(src['w'])@hK
    if ok:bb[phase+'_contrast']=float(-lp(ph[H]).mean())
   bb['nom_before']=int((np.array(p['after']['p'])[v-1]@V)>0)
  arms[nm]=bb
 # Out-of-sample local signed response conditional on an actual public state, against the same posterior with only trigger observability.
 on=hs[:,1]>0;local=None
 if on.any():
  wa=np.array(r['pros']['active']['after']['w']);L=M.local(hs[on],d);py=np.einsum('k,skym->sy',wa,L.reshape(on.sum(),len(wa),9,12),optimize=True)@EYE;p0=wa@M.marginal(d,hs[on][0]).reshape(len(wa),9,12).sum(2)@EYE;obs=SG[(z//12)[on]];a=lp(py[np.arange(len(obs)),obs])-lp(p0[obs]);local=dict(mean=float(a.mean()),n=len(obs),rare=int((obs!=1).sum()),rare_sum=float(a[obs!=1].sum()))
 example=dict(root=r['root'],source=r['source'],edge=d,rules=r['rules'],pair=pair,draw=u,distinct=qa['distinct'],anchor=S[pair].tolist(),anchor_diff=np.flatnonzero(S[pair[0]]!=S[pair[1]]).tolist(),pred_effect=read['pred_effect'],prior_H=read['h'],after_H=(np.array(r['pros']['active']['after']['w'])@hK).tolist(),z=zz,hstats=so or None,nom=r['pros']['active']['v'],confirm=r['check'][str(r['pros']['active']['v'])],before_value=float(np.array(r['pros']['active']['after']['p'])[r['pros']['active']['v']-1]@V),with_local=float(np.array(r['locks']['active']['after']['p'])[r['pros']['active']['v']-1]@V),type_only=float(np.array(r['locks']['type_only']['after']['p'])[r['pros']['active']['v']-1]@V),act={nm:row['act'] for nm,row in arms.items()},held_totals=y.sum(0).tolist())
 return dict(root=r['root'],arms=arms,scope=so,local=local,distinct=qa['distinct'],nopts=qa['n_pairs'],different_pair=int(set(pair)!=set(u)),different_read=int(sorted(zz)!=sorted([qz[q] for q in u])),zero=int(not y.any()),example=example)
def stats(rows):
 ids,inv,count=np.unique([r['root'] for r in rows],return_inverse=True,return_counts=True);rr=np.random.default_rng(436709).integers(len(ids),size=(3200,len(ids)))
 def by(v):return np.bincount(inv,weights=v)/count
 def ci(x,d=None):
  z=by(x);ww=by(d) if d is not None else np.ones_like(z)
  if ww.sum()==0:return None
  b=ww[rr].sum(1);p=z[rr].sum(1);return [float(z.sum()/ww.sum()),*map(float,np.quantile(p[b>0]/b[b>0],[.025,.975]))]
 def diff(n,target):
  a=[r['arms']['active'] for r in rows];b=[r['arms'][n] for r in rows];return ci([aa[target]-bb[target] for aa,bb in zip(a,b)])
 res={};comp={};orig=[r['arms']['active'] for r in rows]
 for nm in BR:
  a=[r['arms'][nm] for r in rows];get=lambda k:[q[k] for q in a];total=lambda k:int(sum(get(k)));out={k:ci(get(k))[0] for k in ('g','l','net','failed')};out.update(steps=total('step'),controlled_per_case=a[0]['go'],acts=np.bincount(get('act'),minlength=4).tolist(),nom=np.bincount(get('nom'),minlength=4).tolist())
  for k in ('nom_positive','nom_negative','nom_tie','positive_accept','negative_accept','verify_positive','verify_positive_accept'):out[k]=total(k)
  cases=[r for r in rows if r['scope']]
  if nm!='repeat':
   for ph in ('diag','final'):
    out[ph+'_signed_loss']=ci(get(ph+'_logloss'))[0];out[ph+'_rare_signed_loss']=ci(get(ph+'_rare_sum'),get(ph+'_rare_n'));out[ph+'_contrast']=ci([r['arms'][nm].get(ph+'_contrast',0.) for r in rows],[bool(r['scope']) for r in rows])
   out['after_whole_changes']=int(sum((z['act']!=0)!=z['nom_before'] for z in a))
  res[nm]=out
  if nm=='active':continue
  same=[aa['act']!=bb['act'] for aa,bb in zip(orig,a)];dv=[aa['net']-bb['net'] for aa,bb,ix in zip(orig,a,same) if ix];b0=dict(net=diff(nm,'net'),g=diff(nm,'g'),l=diff(nm,'l'),altered=sum(same),better_worse_flat=[sum(v>0 for v in dv),sum(v<0 for v in dv),sum(v==0 for v in dv)])
  if nm!='repeat':
   for ph in ('diag','final'):
    b0[ph+'_signed_gain']=ci([bb[ph+'_logloss']-aa[ph+'_logloss'] for aa,bb in zip(orig,a)])
    b0[ph+'_contrast_gain']=ci([r['arms'][nm].get(ph+'_contrast',0.)-r['arms']['active'].get(ph+'_contrast',0.) for r in rows],[bool(r['scope']) for r in rows])
  comp[nm]=b0
 ok=[r for r in rows if r['scope']];ss=[r['scope'] for r in ok];S=dict(distinct_scouts=sum(r['distinct'] for r in rows),eligible_cases=len(ok),roots=len({r['root'] for r in ok}),pairs=sum(s['pairs'] for s in ss),classes=np.sum([s['actual_counts'] for s in ss],0).tolist() if ss else [0,0,0])
 for k in ('pOpp','realOpp','reverseOpp','any_opposite_pair','opposite_pairs','difference_modals','n_nonzero'):S[k]=int(sum(s[k] for s in ss))
 for k in ('pred_diff','true_diff','forward','after_terminal'):S[k]=ci([r['scope'].get(k,0.) for r in rows],[bool(r['scope']) for r in rows])
 S['nonzero_increment']=ci([r['scope'].get('nonzero_sum',0.) for r in rows],[r['scope'].get('n_nonzero',0) for r in rows]);S['positive_cross_correct']=sum(s['pOpp'] and s['realOpp'] for s in ss);S['positive_cross_reversed']=sum(s['pOpp'] and s['reverseOpp'] for s in ss)
 def loc(k,r):return (r['local'] or {}).get(k,0)
 S['local_state_gain']=ci([loc('mean',r) for r in rows],[r['local'] is not None for r in rows]);S['local_state_nonzero_gain']=ci([loc('rare_sum',r) for r in rows],[loc('rare',r) for r in rows])
 return dict(n=len(rows),roots=len(ids),choices=res,comparisons=comp,scope=S,different_design=int(sum(r['different_pair'] for r in rows)),different_read=int(sum(r['different_read'] for r in rows)),all_tie_48=int(sum(r['zero'] for r in rows)))
def main():
 o=HOME/'field';ar=rd(o/'audit.json');M,k,cal=frozen();rs=[]
 for w in ar['workers']:
  f=o/f"verified_{w['i']}.json.gz";assert dig(f)==w['sha']
  with gzip.open(f,'rb') as fp:rs.extend(parse(r,M) for r in json.load(fp))
 report=stats(rs);examples={};preds={'response_helped':lambda r:r['arms']['active']['net']>r['arms']['masked']['net'],'response_hurt':lambda r:r['arms']['active']['net']<r['arms']['masked']['net'],'local_rescued_good':lambda r:r['arms']['active']['act'] and not r['arms']['type_only']['act'] and r['arms']['active']['net']>0,'local_adopted_bad':lambda r:r['arms']['active']['act'] and not r['arms']['type_only']['act'] and r['arms']['active']['net']<0,'predicted_and_crossed':lambda r:r['scope'] and r['scope']['pOpp'] and r['scope']['realOpp'],'wrong_direction':lambda r:r['scope'] and r['scope']['true_diff']<0 and r['scope']['pred_diff']>0,'real_reversal':lambda r:r['scope'] and r['scope']['any_opposite_pair']}
 for key,pred in preds.items():
  rr=[r['example'] for r in rs if pred(r)]
  if rr:examples[key]=min(rr,key=fixed)
 ct=Counter()
 for r in rd(o/'done.json')['workers']:ct.update(r['counts'])
 hist=Counter()
 for w in rd(HOME/'history'/'done.json')['workers']:hist.update(w['fresh']['counts'])
 report.update(examples=examples,counts=ct,history_counts=hist,training=rd(HOME/'fit'/'done.json'),start=rd(HOME/'fit'/'start.json'),calibration=cal,audit=dig(o/'audit.json'))
 wr(HOME/'result.json',report)
if __name__=='__main__':main()

