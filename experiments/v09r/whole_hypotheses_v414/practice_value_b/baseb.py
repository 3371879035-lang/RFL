from pathlib import Path
import sys
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
from common414 import *
from actor414 import Actor,DU,DG,observe,plan,kernel
AR=('direct','model','fixed','coin','v411')
def newworld(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];off=5000000000 if wire else 0;c['starts'].update(practice=201141400000+off,blind=202141400000+off);c['seed']=41438447 if wire else 41412667
 S,lb,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,head=front(i)
 return c,S,lb,ip,e,l,md,head,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def feats(X,law,w,z,a,q,uo,o):
 w1=observe(w,law,a,o);p=np.einsum('k,kjo->jo',w1,law);prob=w@law[:,a,o];vg=z['J'][a,o]/prob;m=len(X);ids=np.arange(m);mu=p@DU
 f=np.column_stack((ids==a,ids==q,X[:,-4],np.all(X[:,:26]==X[a,:26],1),(np.all(X[:,26:52]==X[a,26:52],1)&(X[:,-4]>0)&(X[a,-4]>0)),p[:,DU>0].sum(1),p[:,DU<0].sum(1),p[:,DG>0].sum(1),p[:,DG<0].sum(1),mu,8*vg))
 # The basis gives the learner candidate identity, visible context and receipt interactions, not an imposed sign.
 ctx=np.r_[1.,np.eye(16)[o],uo,float(mu[a]),float(p[a,DU>0].sum()),float(p[a,DU<0].sum())]
 return np.column_stack((X,(f[:,:,None]*ctx[None,None,:]).reshape(m,-1))),vg
def historical_keep(q,uq,a,ua,du):
 return kernel(len(du),q,uq)[a,ua+2,np.arange(len(du)),du+2]
def choose(beta,X,law,w,z,a,q,uq,o):
 b=int(z['branch'][a,o]);c=int(z['fixed'][a]);F,vg=feats(X,law,w,z,a,q,uq,o);gen=float(vg[b]-vg[c]);cal=float(gen+(F[b]-F[c])@beta)
 return (b if cal>0 else c),b,c,gen,cal

