"""Descriptive diagnostic motivated by the historical -1/+1 case, after fit, without fitting or running another policy.
How often is an apparently contrary positive result repeated, and does the same complete candidate have positive expected value?
One case is the unit; ordered pairs of different tapes estimate one-more-practice probabilities without adding independent cases."""
from report420 import *
from actor420 import inputs,mix,FOLD
def collectdev():
 M=oldactor(False);V=loader(False);data=P20/'practice1';z=[]
 for worker in read(data/'audit.json')['workers']:
  with np.load(data/f"data_{worker['i']}.npz") as D:
   sel=np.flatnonzero((D['fund']>0)&(D['inc']==0)&(D['window']%5==4)&(D['ask']==D['first'])&(DU[D['receipt']]<0))
   if not len(sel):continue
   s=D['first'][sel];j=D['ask'][sel];o=D['receipt'][sel];I=np.arange(len(sel));ctx=context(M,D['root'][sel],D['px'][sel],D['stats'][sel],D['inc'][sel]);d=inputs(ctx,D['inc'][sel],s,o,j);pn,cn=mix(d,V.ws);v=views(ctx[1],ctx[2],D['inc'][sel],[(s,o)]);null=(v['route']==v['old'][:,None,None]).all((1,2));Y=D['Y'][sel][I,:,j];ef=(Y[:,:,None]==VAL).mean(1)
   for a in I:z.append(dict(O=D['O'][sel[a]].tolist(),future=ef[a],old=d['c0'][a,:,0],new=cn[a,:,0],null=bool(null[a])))
 return z
def collectblind():
 z=[]
 for r in readrows(P20/'exam1'):
  c=r['card'];j=c['ask']
  if c['inc'] or j!=c['first'] or DU[c['firstobs']]>=0:continue
  Y=np.array(r['Yhalf']).sum(0)/32;z.append(dict(O=r['obs'],future=Y[j],old=np.array(c['old_c'])[:,j],new=np.array(c['new_c'])[:,j],null=c['old_null']))
 return z
def analyze(Z,primary):
 if not Z:return dict(n=0)
 O=np.array([r['O'] for r in Z]);n,K=O.shape;pos=DU[O]>0;m=pos.sum(1);U=np.asarray([r['future'] for r in Z]);E=U@VAL;pc={k:np.array([r[k] for r in Z]) for k in ('old','new')}
 def tab(w,cond=None):
  sw=w.sum();res=dict(weighted_events=float(sw),distinct_with_weight=int((w>0).sum()))
  if not sw:return res
  r=w/sw;res.update(effective_cases=float(1/(r@r)),future_signed_mean=float(r@E),mean_positive_fraction=float(r@U[:,3:].sum(1)),mean_negative_fraction=float(r@U[:,:2].sum(1)),positive_case_mean_fraction=float(r@(E>0)),negative_case_mean_fraction=float(r@(E<0)))
  if cond is not None:
   x=cond.sum();res['forecast_after_positive']={}
   for k,vals in pc.items():
    marg=np.einsum('no,noy->y',cond,vals)/x;res['forecast_after_positive'][k]=dict(positive=float(marg[3:].sum()),negative=float(marg[:2].sum()),mean=float(marg@VAL))
  return res
 allp=(O[:,:,None]==np.arange(8)).mean(1);f=allp.copy();f[:,:6]=0.;one=m/K;two=m*(m-1)/(K*(K-1));different=one-two
 out=dict(n=n,tapes=K,first_negative_then_positive_count_primary=int(pos[:,0].sum()),base_rate_retest_positive=float(one.mean()),next_positive_given_positive=float(two.sum()/one.sum()) if one.sum() else None,all=tab(np.ones(n)),after_one_positive_pooled=tab(one,f),after_positive_positive_pooled=tab(two),after_positive_not_positive_pooled=tab(different))
 if primary:
  f0=np.eye(8)[O[:,0]]*pos[:,0,None];out['primary_only_after_positive']=tab(pos[:,0].astype(float),f0);out['primary_positive_also_any_of_three_other_positive']=int((pos[:,0]&pos[:,1:].any(1)).sum());out['t5_positive_with_t4_positive']=int((pos[:,0]&pos[:,1]).sum())
 return out
if __name__=='__main__':
 blind=sys.argv[1]=='blind';z=collectblind() if blind else collectdev();out=P20/('exam1' if blind else 'fit1');r={n:analyze(z if n=='all_same_negative' else [a for a in z if a['null']],blind) for n in ('all_same_negative','old_unresponsive_same_negative')};dump(out/'repeatability.json',r);print([(n,v['n'],v.get('next_positive_given_positive')) for n,v in r.items()])

