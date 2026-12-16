from pathlib import Path
import sys
B=Path(__file__).resolve().parent;D=B.parent;sys.path.insert(0,str(D))
from infra410 import *
from reader410 import Head,Decision,sym
from learner407 import design
from rotation409 import payoff
from router410b import Router,view,retained
def models(i):
 d=D/'fit1'/'models'/str(i)
 return {k:(*previous(i,k),Head(d/(k+'_full.npz')),Head(d/(k+'_archive.npz'))) for k in 'UT'}
def decided(mod,tr,g,opts):
 bank,r,full,arch=mod;s=bank.from_public(tr,g,opts);q=query(s,r);return Decision(s,design(tr,g,opts),q,full,arch)
def calcrot(dec,plans,A):
 U=A[:,:,1];G=A[:,:,2];val=payoff(U,G);ii=np.arange(8);oc=(A[:,:,0]*5+A[:,:,1]+2)*3+A[:,:,2]+1;ans={};nom={}
 for k,tab in plans.items():
  q=dec.qs['direct3'] if k=='direct3' else dec.q
  nn=tab[oc[:,q]];nom[k]=nn;off=3*(nn==q).astype(int) if k not in ('self_two','cross_two') else np.zeros(8,int);ans[k]=val[ii,off,nn]
 return ans,nom,oc

