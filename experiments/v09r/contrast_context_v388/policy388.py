"""Usable frozen whole third-step policy. Only time-0/1/2/3 public readings and receipts of completed actions are required."""
from pathlib import Path
import sys,json
import numpy as np
E=Path(__file__).resolve().parent;P7=E.parent/'contested_probe_v387';sys.path.insert(0,str(P7))
from policy387 import start_values,Model,D6,iq,features,Learner as Anchor
from learner388 import Learner
from channels388 import bank
def js(p):return json.loads(p.read_bytes())
class PublicPolicy:
    def __init__(self,root,source,history,role='contrast'):
        root=Path(root);d=root/str(source);p=P7/'run1'/str(source);t=history+'_';self.role=role;self.ok=js(d/'adopt.json')[t+role];self.ok7=js(p/'adopt.json')[t+'inquire'];self.mass=js(root/'start.json')['cfg']['prior_mass'];self.v4=Model.restore(js(iq.D4/'run1'/str(source)/'frozen.json')[t+'focus']);f6=js(D6/'run1'/str(source)/'frozen386.json')
        self.lib={r:f6[t+r] for r in ('relative','crossover','retained385')}
        with np.load(p/'frozen387.npz') as f:self.b=Anchor.restore({n:f[t+'inquire_'+n] for n in Anchor.fields})
        rr=role if role in ('contrast','uniform','present') else 'contrast';self.m=Learner.restore(js(d/'frozen388.json')[t+rr])
    def third(self,goal,public0,public1,executed0,public2,requested2,public3,executed2,incumbent384,available,*,candidate=False):
        out=np.asarray(incumbent384).copy();l=np.flatnonzero(np.asarray(available,bool)&(out<0));role=self.role if self.ok or candidate else 'current'
        if not len(l):return out
        gg=np.asarray(goal)[l];p2=np.asarray(public2)[l];p3=np.asarray(public3)[l];a2=np.asarray(executed2)[l];x=features(gg,p2,np.asarray(requested2)[l],p3,a2);nom=p3[:,9];b4=self.v4.predict(x,nom);allow=(b4['pre'][:,:,2]<=b4['pre'][:,:,0])&(b4['post'][:,:,2]<=b4['post'][:,:,0])&(np.arange(4)!=nom[:,None]);anchor,cmd=start_values(self.lib,x,allow,b4['mix'],self.mass);b=self.b.predict(x,anchor,allow)
        if role=='current' or (role=='retained387' and not self.ok7):v=cmd['retained385']
        elif role in ('fixed387','retained387'):v=b['choice']
        else:
            hh=bank(np.asarray(public0)[l],np.asarray(public1)[l],np.asarray(executed0)[l]);cc=bank(p2,p3,a2);v=self.m.predict(hh,cc,gg,b['v'],allow,role=='pooled')[1]
        out[l]=v;return out
