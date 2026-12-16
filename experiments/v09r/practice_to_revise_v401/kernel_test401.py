"""Paired checkpoint replay, not an extra native workload. The repaired likelihood is estimated on practice alone."""
from pathlib import Path
from kernel401 import FamilyKernel
from policy401 import Belief
from collections import defaultdict,Counter
import json,gzip,pickle,sys,numpy as np
P=Path(__file__).resolve().parent
def main():
 r=P/sys.argv[1];audit=P/sys.argv[2];out=P/sys.argv[3];routes=defaultdict(lambda:{nm:FamilyKernel(l,u) for nm,l,u in [('original',False,False),('omit_alias',True,False),('unit',False,True),('one_real_family',True,True)]});blind=[];known={}
 for l in gzip.open(audit/'cases.jsonl.gz','rt',encoding='utf8'):
  c=json.loads(l);rt=c['src'],c['k']
  if c['ph']=='practice':
   for K in routes[rt].values():K.observe(c['root'],c['nom'],*map(np.array,c['joint']))
  if c['ph']=='blind':blind.append(c)
 for (i,k),m in routes.items():
  with (r/str(i)/(k+'_last.pkl')).open('rb') as f:v=pickle.load(f)
  assert np.array_equal(v['channel'],m['original'].count);known[i,k]=v['bank'].Y
 summary=defaultdict(lambda:defaultdict(Counter));by=defaultdict(Counter)
 for c in blind:
  rt=c['src'],c['k'];n=c['nom'];prior=np.array(c['prior']);w=np.array(c['weights'],dtype='f');oldY=known[rt][c['ix']];f=np.array(c['future']);s0,s1=np.array(c['joint']);q0=c['q'];dy0=s0[q0]-s0[5];target=f[:,q0]-f[:,5];base=None
  for nm,K in routes[rt].items():
   T=K.conditional();B=Belief(oldY,w,prior,T,n);q,_=B.query();w1=B.update(w,q,5,s0[q]-s0[5]);v=B.values(w1);p=max([a for a in [0,1,2,3,5] if a!=n],key=lambda a:v[a]);answer=s1[p]-s1[4];w2=B.update(w1,p,4,answer);op=p if B.values(w2)[p]>1e-10 else 4;val=f[:,op].mean()
   # Future generalisation on the ORIGINAL question, held fixed for all likelihoods.
   prob=T[dy0+2];lp=-np.log(prob[target+2]).mean();br=np.mean(np.sum((prob-np.eye(5)[target+2])**2,axis=1))
   if nm=='original':
    assert q==q0 and op==c['selection']['history'] and p==c['plan']['history'];base=(q,p,op,val)
   for k in ['all',c['k']]:
    z=summary[k][nm];z.update(n=1,changed_question=int(q!=base[0]),changed_nomination=int(p!=base[1]),changed_choice=int(op!=base[2]),better=int(val>base[3]),worse=int(val<base[3]));z['gain_vs_close']+=val;z['gain_vs_original']+=val-base[3];z['log_loss']+=lp;z['multiclass_brier']+=br
   by[rt][nm]+=val-base[3]
 for k,rows in summary.items():
  for nm,z in rows.items():
   for name in ['gain_vs_close','gain_vs_original','log_loss','multiclass_brier']:z[name]/=z['n']
 report=dict(group=summary,by_source={str(k):v for k,v in by.items()},families=sum(len(v['original'].seen) for v in routes.values()),count_per_family={k:(60 if k=='original' else 40 if k=='omit_alias' else 1) for k in next(iter(routes.values()))},independent_groups=len(routes),scope='all variants replayed on actually executed, same-root full slates; not a new native re-run nor a re-trained full controller')
 with out.open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,default=lambda v:v.item())
 print(summary['all'])
if __name__=='__main__':main()
