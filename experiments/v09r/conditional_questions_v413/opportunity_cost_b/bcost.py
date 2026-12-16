from pathlib import Path
import sys
H=Path(__file__).resolve().parent;PARENT=H.parent;sys.path.insert(0,str(PARENT))
from common413 import *
from actor413_stable import Actor,features,post,five,decision,category,info
ARMS=('active','forced','net','no_read','uniform','price','v411')
def worldb(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];ex=5000000000 if wire else 0;c['starts'].update(practice=171141300000+ex,blind=172141300000+ex);c['seed']=4135253 if wire else 4138249
 W,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,w=front(i)
 return c,W,lib,ip,e,l,md,w,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def plan(qs,target,b,rand,bqs):
 _,j,g,c=target;dg=float(g[j,6]-g[b,6]);dc=float(c[j,6]-c[b,6]);crit=[]
 for (_,jj,a,z),bq in zip(qs,bqs):
  iv,js=info(five(a[jj,:6]),five(z[jj,:6]),dg,dc);current=float((a[jj,6]-a[bq,6]+z[jj,6]-z[bq,6])/2)
  crit.append([iv,js,current,iv+current])
 def pick(col):return max(range(len(qs)),key=lambda m:(round(crit[m][col],14),crit[m][1]))
 ac=pick(0);fo=pick(3);co=fo if crit[fo][3]>1e-14 else -1;pr=pick(2);pr=pr if crit[pr][2]>1e-14 else -1
 return dict(indices=dict(active=ac,forced=fo,net=co,no_read=co,uniform=rand if co>=0 else -1,price=pr),dg=dg,dc=dc,criteria=crit,uniform_draw=int(rand))

