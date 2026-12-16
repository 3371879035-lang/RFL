from core417 import *
from actor417 import ProbeNet,decide
from planner417 import query
from exam417 import weights
def go(wire):
 o=D/('wire_practice' if wire else 'practice1');m=ProbeNet(weights(wire));st=Counter();bins={0:Counter(),1:Counter()};start=time.monotonic()
 label=lambda v:0 if max(v)<=0 else 1 if v[0]>v[1] else 2 if v[1]>v[0] else 3
 for f in sorted(o.glob('data_*.npz')):
  with np.load(f) as z:
   ix=np.arange(len(z['waves'])) if wire else np.flatnonzero(z['waves']%8==7)
   root,x,num,c,inc,obs,con,fut=[z[k][ix] for k in ('root','probes','num','stats','incumbent','obs','confirm','future')]
  for xx,pp,n,cc,ic,E,C,Y in zip(root,x,num,c,inc,obs,con,fut):
   U=Y.mean(0);b=bins[int(ic)];H=label(U);half=[label(Y[:4].mean(0)),label(Y[4:].mean(0))];b.update(roots=1,label_halves_match=half[0]==half[1],either_half_positive=max(half)>0,if_any_positive_disagree=max(half)>0 and half[0]!=half[1],target_opportunity=int(max(U)>0))
   ask=query(*m.distributions(xx,pp[:n]),list(range(n)));p=ask['probe'];k=ask['channel'];pre=ask['pre'];pay=lambda K: 0.0 if K<0 else float(U[K]);L=ask['route']
   for d in range(3):
    ev=int(E[d,p,k]);du=int(E[d,p,8])-2;route=L[ev];b.update(reads=1,reroutes=route!=pre)
    for t in range(3):
     kk=[decide(cc,bool(ic),p,du,j,int(C[t,j])) for j in (0,1)];us=[pay(z) for z in kk];lo=us[pre];hi=us[route];diff=hi-lo;ceiling=max(us)-lo;opt=max(us)-min(us)
     b.update(pairings=1,confirmations_differ=kk[0]!=kk[1],future_effect_differ=us[0]!=us[1],some_potential_gain=ceiling>0,ceiling_sum=ceiling,real_read_gain_sum=diff,read_better=diff>0,read_worse=diff<0,same_final_despite_reroute=route!=pre and kk[0]==kk[1],different_final_after_reroute=route!=pre and kk[0]!=kk[1],absolute_possible_spread=opt)
 out=D/('wire_fit' if wire else 'fit1');dump(out/'practice_opportunity.json',dict(complete=True,source='already collected model-selection practice validation panels; not blind, not independent pairs',wall=time.monotonic()-start,strata=bins));print(bins)
if __name__=='__main__':go(len(sys.argv)>1 and sys.argv[1]=='wire')



