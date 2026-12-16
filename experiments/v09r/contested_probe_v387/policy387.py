"""Reusable third-step public policy. No hidden simulator, terminal or post-action marker enters the decision."""
from pathlib import Path
import sys,json
import numpy as np
E=Path(__file__).resolve().parent;D6=E.parent/'action_reversal_v386';D5=E.parent/'counterexample_inquiry_v385';sys.path[:0]=[str(D6),str(D5)]
import inquiry385_fixed as iq
from learn384 import Model,CATS,features
from learner387 import Learner,pick
def loadj(p):return json.loads(p.read_bytes())
def start_values(lib,x,allow,old,mass):
    z=iq.features(x);base=[];cmd={}
    for r in ('relative','crossover','retained385'):
        c,est,cv=iq.act(lib[r],z,allow,old,mass);cmd[r]=c
        if r!='retained385':base.append(np.where(allow&(cv>0),est,old@CATS))
    return np.stack(base,2),cmd
class PublicPolicy:
    def __init__(self,run,source,origin,role='inquire'):
        root=Path(run);d=root/str(source);t=origin+'_';self.mass=loadj(root/'start.json')['cfg']['prior_mass'];self.old=Model.restore(loadj(iq.D4/'run1'/str(source)/'frozen.json')[t+'focus']);old6=loadj(D6/'run1'/str(source)/'frozen386.json')
        self.oldlib={r:old6[t+r] for r in ('relative','crossover','retained385')};self.admitted=loadj(d/'adopt.json')[t+role];self.role=role
        ar=role if role in ('inquire','uniform','hard') else 'inquire'
        with np.load(d/'frozen387.npz') as f:self.m=Learner.restore({s:f[t+ar+'_'+s] for s in Learner.fields})
    def third(self,goal,public2,request2,public3,executed2,incumbent384,available,*,candidate=False):
        out=np.asarray(incumbent384,int).copy();ii=np.flatnonzero(np.asarray(available,bool)&(out<0))
        if not len(ii):return out
        b2,b3=np.asarray(public2)[ii],np.asarray(public3)[ii];x=features(np.asarray(goal)[ii],b2,np.asarray(request2)[ii],b3,np.asarray(executed2)[ii]);nom=b3[:,9];pr=self.old.predict(x,nom);allow=(pr['pre'][:,:,2]<=pr['pre'][:,:,0])&(pr['post'][:,:,2]<=pr['post'][:,:,0])&(np.arange(4)!=nom[:,None]);base,old=start_values(self.oldlib,x,allow,pr['mix'],self.mass)
        role=self.role if candidate or self.admitted else 'current'
        if role in ('relative386','narrow386','current'):c=old[{'relative386':'relative','narrow386':'crossover','current':'retained385'}[role]]
        elif role=='before_practice':c=pick(base.mean(2),allow)
        else:
            p=self.m.predict(x,base,allow);c=p['votes'][:,0] if role=='direct' else p['votes'][:,1] if role=='mediated' else pick(p['mu'].mean(1),allow) if role=='fixed_mix' else p['choice']
        out[ii]=c;return out
