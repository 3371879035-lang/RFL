"""Model-generated local exception from experienced, repeatable cross-intervention prediction errors."""
from learner448 import *
from world448 import time
NAMES=['joint_surprise','process_surprise','end_surprise','belief_motion','gap_of_competing_accounts']+['process_residual_'+str(i) for i in range(6)]+['end_residual_'+str(i-1) for i in range(3)]+['action_opinion_change_'+str(i) for i in range(4)]
def feature(H,q,c,s,wp):
 l=H['L'][:,q*J+c];pr=H['w']@l;pe=pr.reshape(6,3).sum(1);pt=pr.reshape(6,3).sum(0);u,v=H['u'],H['v'];lr=np.log(max(1.e-20,l[u,s]))-np.log(max(1.e-20,l[v,s]));return np.r_[-np.log(max(pr[s],1.e-20)),-np.log(max(pe[s//3],1.e-20)),-np.log(max(pt[s%3],1.e-20)),.5*abs(wp-H['w']).sum(),lr,np.eye(6)[s//3]-pe,np.eye(3)[s%3]-pt,(wp-H['w'])@H['mu']]
def correct(p,z):
 q=np.maximum(p+z,1.e-8);return q/q.sum(-1,keepdims=True)
class Amendment:
 def __init__(self):
  o=ROOT/'amendment';self.info=rd(o/'lock.json');assert dig(o/'node.npz')==self.info['data']
  with np.load(o/'node.npz') as f:self.delta=f['delta'];self.pay=f['pay']
 def update(self,net,H,q,c,s,wp,hold):
  info=self.info;ff=feature(H,q,c,s,wp);g=bool((ff[info['col']]>info['threshold'])==info['right']);pr=net.reserve(H,wp,hold);mu=wp@H['mu'];return g,correct(pr,self.delta[hold]) if g else pr,priority(mu+(self.pay if g else 0.),H['inc'])
 def sign(self,net,H,q,c,hold):
  laws=[];acts=[];used=[]
  for s in range(18):
   wp,_=net.update(H,q,c,s);on,p,nom=self.update(net,H,q,c,s,wp,hold);laws.append(p);acts.append(nom);used.append(on)
  import hashlib
  return dict(node=self.info['data'],active_by_observation=used,nominee_by_observation=acts,unbought_prediction_hash=hashlib.sha256(np.round(laws,8).astype('<f8').tobytes()).hexdigest())
def fitnode():
 o=ROOT/'amendment';o.mkdir();st=time.time();wr(o/'start.json',dict(utc=st,files={k:dig(ROOT/k) for k in ('amend448.py','REVISION.md','active_a/done.json','basis/lock.json')}));d=load_data('active_a',('rt','X','q','c','s','reserve','check','Y','F','after'));net=Planner('basis');ff=[];pred=[];pp=[]
 for x,q,c,s,re,f in zip(*[d[k] for k in ('X','q','c','s','reserve','F')]):
  H=net.context(x,f);wp,_=net.update(H,q,c,s);ff.append(feature(H,q,c,s,wp));pred.append(net.reserve(H,wp,re));pp.append(wp@H['mu'])
 pred=np.asarray(pred);assert np.allclose(pred,d['after'],atol=1e-7);p=np.asarray(ff);y=d['Y'].mean(1);y-=y.mean(1,keepdims=True);rp=y-pp;tar=np.stack([(d['check']//3==s).mean(1) for s in range(6)],-1);r=tar-pred;rs=d['reserve'];rt=d['rt'];_,ii,nn=np.unique(rt,return_inverse=True,return_counts=True);ww=1/nn[ii];fold=np.asarray([hh('amend448:'+str(u))%2 for u in rt]);best=None;considered=0
 for col,name in enumerate(NAMES):
  ts=np.unique(np.quantile(p[:,col],[.2,.5,.8]))
  for t in ts:
   for right in (False,True):
    g=(p[:,col]>t)==right
    if not np.any(g) or g.all():continue
    score=0.
    for q in EDGE:
     cols=relevant(q);R=r[:,cols];a=g&(rs==q)&(fold==0);b=g&(rs==q)&(fold==1)
     if not a.any() or not b.any():continue
     x=np.einsum('n,njc->jc',ww[a],R[a]);z=np.einsum('n,njc->jc',ww[b],R[b]);na=ww[a].sum();nb=ww[b].sum();ma=x/(na+12);mb=z/(nb+12)
     score+=(2*(ma*z+mb*x).sum()-(ma**2*nb+mb**2*na).sum())/24
    considered+=1;score/=ww.sum()
    if best is None or score>best[0]:best=(score,col,float(t),right)
 score,col,t,right=best;g=(p[:,col]>t)==right;delta=np.zeros((6,J,6));counts={};effect=[]
 for q in EDGE:
  s=g&(rs==q);w=ww[s];counts[q]=int(s.sum())
  if not len(w):continue
  delta[q]=np.einsum('n,njc->jc',w,r[s])/(w.sum()+12)
  for j in relevant(q):
   for u in range(6):effect.append((abs(delta[q,j,u]),q,j,u,float(np.average(pred[s,j,u],weights=w)),float(np.average(tar[s,j,u],weights=w))))
 pay=(ww[g,None]*rp[g]).sum(0)/(ww[g].sum()+12);np.savez_compressed(o/'node.npz',delta=delta,pay=pay);bestobs=max(effect)
 z=dict(utc=time.time(),seconds=time.time()-st,data=dig(o/'node.npz'),score_cross_A=score,col=col,name=NAMES[col],threshold=t,right=right,condition_count=int(g.sum()),considered=considered,n=len(rt),roots=len(set(rt)),support_per_reserved_edge=counts,largest_observable_residual=bestobs,action_value_amendment=pay,parent='basis',scope='conditional correction to the consequences of a paid action intervention; no hidden cause labels');wr(o/'lock.json',z);print(enc(z),flush=True)
if __name__=='__main__':fitnode()

