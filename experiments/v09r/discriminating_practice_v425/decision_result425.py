# Bridge a mathematically identical follow-up policy to the original genuinely pre-sealed, executed arm.
from source425 import *
def assess(R,model):
 kap=model['kappa'];assert model['weights']==[1.,0.,0.];out={}
 for st,nm in ((1,'primary'),(2,'secondary')):
  rows=[r for r in R if r['stratum']==st];a=[r for r in rows if r['asked']==1];err=0.;changes=[];yh=[];cost=0
  for r in rows:
   direct=(kap*r['m']+DU[r['v6'][0]]+DU[r['v7']])/(kap+2);err=max(err,abs(direct-r['value']['repeat']));assert (direct>0)==bool(r['keep']['repeat']) and r['keep']['repeat']==r['keep']['direct_repeat'];changes.append(r['keep']['repeat']-r['keep']['active']);yh.append(np.array(r['halves'])/16);cost+=r['step6'][0]-r['step6'][r['asked']]
  assert err<1e-12 and all(r['keep']['active']==r['keep']['masked'] and abs(r['value']['active']-r['value']['masked'])<1e-12 for r in a)
  if not rows:continue
  h=np.array(yh)*np.array(changes)[:,None];v=h.mean(1);src=np.array([r['i'] for r in rows]);ids=np.array([r['id'] for r in rows]);_,inv,ns=np.unique(ids,return_inverse=True,return_counts=True)
  out[nm]=dict(n=len(rows),original_unused_sibling_queries=len(a),original_steps_spent_on_these_queries=sum(r['step6'][1] for r in a),reread_cases_equivalent_to_issued_repeat=len(rows),max_error_vs_issued_repeat=err,changed=int(np.count_nonzero(changes)),better=int((v>0).sum()),worse=int((v<0).sum()),tied_change=int(((v==0)&(np.array(changes)!=0)).sum()),new_minus_original=float(v.mean()),halves=h.mean(0).tolist(),by_source={str(i):float(v[src==i].mean()) for i in np.unique(src)},equal_root=float(np.average(v,weights=1/ns[inv])),actual_step_difference_new_minus_original=cost)
 pre=P25/'decision_value'/'pre.json';assert read(pre)['code']==sha(P25/'value425.py') and read(pre)['fit']==sha(P25/'fit1'/'model.json')
 out.update(complete=True,pre=sha(pre),holdout=read(P25/'decision_value'/'check.json')['checks'],D=sha(P25/'blind1'/'audit.json'),does_not_add_a_new_replication=True);dump(P25/'decision_value'/'blind_equivalence.json',out);return out
