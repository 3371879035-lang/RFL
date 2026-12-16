"""A fresh third request given current public information. The calling incumbent owns all previous decisions."""
from pathlib import Path
import json
import numpy as np
import inquiry385_fixed as iq
from learn384 import Model,CATS,features
class InquiryPolicy:
    def __init__(self,run,source,origin,role='group'):
        if role not in ('group','uniform','single','terminal_only','pooled'):raise ValueError(role)
        p=Path(run)/str(source);k=origin+'_';D4=iq.D4/'run1'/str(source)
        self.old=Model.restore(json.loads((D4/'frozen.json').read_text())[k+'focus'])
        self.lib=json.loads((p/'frozen385.json').read_text())['library'][k+(role if role in ('group','uniform','single') else 'group')]
        self.mode=role if role in ('pooled','terminal_only') else 'joint';self.keep=json.loads((p/'adopt.json').read_text())[k+role];self.mass=json.loads((p.parent/'start.json').read_text())['cfg']['prior_mass']
    def third(self,goal,public2,submitted2,public3,executed2,incumbent3,available,*,retained=True):
        out=np.asarray(incumbent3,int).copy();ii=np.flatnonzero(np.asarray(available,bool)&(out<0))
        if (retained and not self.keep) or not len(ii):return out
        b2,b3=np.asarray(public2)[ii],np.asarray(public3)[ii];x=features(np.asarray(goal)[ii],b2,np.asarray(submitted2)[ii],b3,np.asarray(executed2)[ii]);nom=b3[:,9];p=self.old.predict(x,nom)
        allow=((p['pre']@CATS)<=0)&((p['post']@CATS)<=0)&(np.arange(4)!=nom[:,None]);out[ii]=iq.act(self.lib,iq.features(x),allow,p['mix'],self.mass,self.mode)[0]
        return out
