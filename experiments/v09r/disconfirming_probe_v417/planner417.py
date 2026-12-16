"""Checkpoint-independent decision code; prevents spurious information gain from roundoff."""
import numpy as np
from actor417 import posterior,decide
OPEN=('local','masked','random','terminal','classic')
SUP=('local','masked','random','terminal','recheck_old','check_other')
def query(pi,L,V,menu,terminal=False,which=None):
 p=np.asarray(pi,dtype=np.float64);p=p/p.sum();ll=np.asarray(L,np.float64);ll/=ll.sum(-1,keepdims=True);v=np.asarray(V,np.float64)
 joint=np.einsum('h,phko,phj->pkoj',p,ll,v);mass=np.einsum('h,phko->pko',p,ll);preval=np.einsum('h,phj->pj',p,v);pre=preval.argmax(-1);g=joint[:,:,:,1]-joint[:,:,:,0];route=(g>0).astype(int);gain=np.maximum(np.where(pre[:,None,None]==0,g,-g),0).sum(-1);best=preval.max(-1)[:,None]+gain
 probes=range(len(menu)) if which is None else [which];ks=[8] if terminal else range(8)
 j,k=max(((a,b) for a in probes for b in ks),key=lambda q:(float(gain[q]),float(best[q]),-q[0],-q[1]))
 return dict(probe=int(menu[j]),channel=int(k),pi=p.tolist(),L=ll[j,:,k].tolist(),V=v[j].tolist(),prior_values=preval[j].tolist(),mass=mass[j,k].tolist(),pre=int(pre[j]),route=route[j,k].tolist(),gain=float(gain[j,k]),expected=float(best[j,k]))
def make_plans(card,model,parent,seed,last):
 m=card['menu'];pi,L,V=model.distributions(card['root'],card['px']);a=query(pi,L,V,m);r=int(np.random.default_rng(seed).integers(len(m)))
 ps=dict(local=a,masked=a,random=query(pi,L,V,m,which=r),terminal=query(pi,L,V,m,terminal=True))
 if not card['inc']:
  z=parent.score(card['old'])['g'];v=z[:,0] if last else np.maximum(z[:,0],z[:,1:].max(1)/2);first=int(v.argmax());ps['classic']=dict(probe=card['targets'][first],first=first)
 else:
  ps['recheck_old']=dict(probe=card['targets'][0],side=0);ps['check_other']=dict(probe=card['targets'][0],side=1)
 return ps
def nomination(name,p,paid,card,parent):
 if name=='classic':return int(np.argmax(parent.score(card['old'],p['first'],paid['y'])['g'][:,0])),None
 if name in ('recheck_old','check_other'):return p['side'],None
 if name=='masked':return p['pre'],None
 o=paid['event'][p['channel']];return int(p['route'][o]),posterior(p,o)
def settled(card,plan,paid,j,confirmation):
 ps=card['targets'].index(plan['probe']) if plan['probe'] in card['targets'] else -1
 return decide(card['stats'],card['inc'],ps,paid['y'][1],j,confirmation['y'][1])
def choose_case(cards,assigned,reg,b):
 pool=[u for u,c in cards.items() if not c['inc'] and c['birth']<b and u not in assigned]
 return max(pool,key=lambda u:reg.value(u,[],'learn',b)[0])

