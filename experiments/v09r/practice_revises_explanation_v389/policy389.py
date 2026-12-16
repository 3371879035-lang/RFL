"""Frozen public third-decision API. No simulator, outcome, root ID or evaluator input."""
from pathlib import Path
import json,sys
import numpy as np
E=Path(__file__).resolve().parent;P8=E.parent/'contrast_context_v388';sys.path.insert(0,str(P8))
from policy388 import PublicPolicy as Prior
from policy387 import features,start_values
from learner389 import encode,Beliefs
def js(p):return json.loads(p.read_bytes())
class PublicPolicy:
    def __init__(self,run,source,history,stamp='frozen'):
        run=Path(run);self.p=Prior(P8/'run1',source,history,'contrast');cfg=js(run/'start.json')['cfg'];self.b=Beliefs(cfg);f=js(run/str(source)/(stamp+'.json'))[history]
        for k,m in self.b.h.items():m.co=f['hypotheses'][k]
        for k,m in self.b.tr.items():m.w=np.asarray(f['trust'][k]['w'])
        self.selected=js(run/str(source)/'adopt.json')[history]
    def third(self,goal,public_states,submitted,executed,incumbent384,available,role='selected'):
        # public_states[:,0..3] includes the present reading and three earlier public readings;
        # submitted/executed[:,0..2] are the three completed operations, not future guesses.
        out=np.asarray(incumbent384,int).copy();idx=np.flatnonzero(np.asarray(available,bool)&(out<0))
        if not len(idx):return out
        g=np.asarray(goal)[idx];o=np.asarray(public_states)[idx];q=np.asarray(submitted)[idx];e=np.asarray(executed)[idx];t=encode(o,q,e)
        nom=o[:,3,9];p=self.p;x=features(g,o[:,2],q[:,2],o[:,3],e[:,2]);v4=p.v4.predict(x,nom)
        allow=(v4['pre'][:,:,2]<=v4['pre'][:,:,0])&(v4['post'][:,:,2]<=v4['post'][:,:,0])&(np.arange(4)!=nom[:,None]);lib,cmd=start_values(p.lib,x,allow,v4['mix'],p.mass);base=p.b.predict(x,lib,allow)
        old,_=p.m.predict(t[:,:38],t[:,38:76],g,base['v'],allow);old[np.arange(len(old)),nom]=0.;inc=cmd['retained385']
        _,act,_=self.b.decisions(t,g,nom,old,allow,inc,base['choice'] if p.ok7 else inc)
        out[idx]=act[('checked_linked' if self.selected else 'current') if role=='selected' else role]
        return out
