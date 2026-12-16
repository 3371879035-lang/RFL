"""Grade committed C predictions from physically verified A third outcomes. No new simulation."""
from read398 import P,J,W,target,K,store
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
def one(i):
 R=P/'trust1';A=P/'run1';d=R/str(i);S=defaultdict(lambda:defaultdict(Counter));costs={};ex={};mth=('learned_cond','learned_const','geometry_cond','swapped_cond','cond_source_only','const_source_only','split_box','split_raw','base_box','source_box')
 loss=lambda y,p:float(W@(p-y)**2)
 for k in K:
  model=J(d/(k+'_frozen_trust.json'));trained=set(model['training_roots']);model_rows=len(trained);used=set();roll=0
  for f in sorted(d.glob('*_committed.json')):
   rec=J(f);wi=rec['wave'];assert wi>=72;home=A/str(i)/f'{wi:03}_practice';data=J(home/'third_measured_and_next_learning.json')[k]['actual'];rows=rec['cases'][k];assert len(rows)==len(data);roll+=1
   for o,q in zip(data,rows):
    root=o['root'];assert root not in used and root not in trained and (root,o['h'],o['g'],o['b'],o['v'])==(q['root'],q['h'],q['g'],q['b'],q['v']);used.add(root);y=target(o);u=np.r_[0,y[:3]];pred={n:np.asarray(p) for n,p in q['pred'].items()};cmd=q['cmd'];losses={};truth={}
    for n in mth:
     p=pred[n];assert np.argmax(np.r_[0,p[:3]])==cmd[n];l=loss(y,p);losses[n]=l;v=truth[n]=int(u[cmd[n]]);invalid=int(np.any((p[3:]<-1e-8)|(p[3:]>1+1e-8)))
     if n!='split_raw':assert not invalid and np.max(abs(p[:3]))<=2.000001
     S['method'][k+'/'+n].update(n=1,invalid=invalid,net=v,help=int(v>0),harm=int(v<0),factual_loss=l,prob_loss=np.mean((y[3:]-p[3:])**2),utility_loss=np.mean((y[:3]-p[:3])**2),reachable_better=int(u.max()>0),attained=int(v==u.max()>0))
    assert np.isclose(np.max(abs(pred['split_box'][3:]-np.clip(pred['split_raw'][3:],0,1))),0) and losses['split_box']<=losses['split_raw']+1e-7
    for n in ['learned_cond','learned_const','geometry_cond','swapped_cond']:
     a0,a1=q['weights'][n];assert 0<=min(a0,a1)<=max(a0,a1)<=1
     S['trust'][k+'/'+n].update(n=1,source=a0,revision=a1,no_revision=int(a1<.001),full_revision=int(a1>.999))
    for n,controls in [('learned_cond',['split_box','learned_const','geometry_cond','swapped_cond','cond_source_only','base_box','source_box']),('split_box',['split_raw'])]:
     for a in controls:
      diff=truth[n]-truth[a];l=losses[a]-losses[n];S['paired'][k+'/'+n+':'+a].update(n=1,net=diff,help=int(diff>0),harm=int(diff<0),choice_change=int(cmd[n]!=cmd[a]),gain=l,pred_help=int(l>1e-8),pred_harm=int(l< -1e-8))
      if n=='learned_cond' and a=='geometry_cond' and diff:
       name=k+('/help' if diff>0 else '/harm')
       if name not in ex:ex[name]=dict(source=i,wave=wi,root=root,actual=y[:3].tolist(),no_answer=pred[a][:3].tolist(),revised=pred[n][:3].tolist(),no_answer_action=cmd[a],revised_action=cmd[n],observed_diff=diff,verified_A_ids=o['ids'])
  assert len(used)==J(d/'end.json')['counts'][k];costs[k]=dict(fit_roots=model_rows,suffix_roots=len(used),windows=roll)
 return i,{a:dict(b) for a,b in S.items()},ex,costs
def main():
 r=P/'trust1';assert J(r/'exit.json')['complete'] and (P/'run1/readout/all.json').is_file();o=r/'readout';o.mkdir();mt=defaultdict(lambda:defaultdict(Counter));ce={};t={}
 with ProcessPoolExecutor(max_workers=4) as exs:
  for i,s,e,c in exs.map(one,range(8)):
   store(o/(str(i)+'.json'),dict(metrics=s,cases=e,rows=c));ce.update({k:v for k,v in e.items() if k not in ce});t[i]=c
   for g,rr in s.items():
    for nm,val in rr.items():mt[g][nm].update(val)
 store(o/'all.json',dict(metrics=mt,cases=ce,counts=t,additional_episodes=0));print('8 sources, acquired A outcomes only.')
if __name__=='__main__':main()

