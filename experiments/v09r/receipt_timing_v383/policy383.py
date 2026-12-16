"""Frozen deployment from already-available public context, with a real 'right to wait' rather than hindsight.
Caller applies (or declines) at most one change relative to its retained V382 actor, not a forced actuator override."""
from pathlib import Path
import json
import numpy as np
from learn383 import Timing,ROLES,obsvec,aug,pick
class OneEdit:
    def __init__(self,run,source,origin,role='timing',*,candidate=False):
        root=Path(run);d=root/str(source);t=origin+'_'
        if role not in ROLES:raise ValueError(role)
        cfg=json.loads((root/'start.json').read_bytes())['cfg'];self.role=role;self.admitted=json.loads((d/'adopt.json').read_bytes())[t+role];self.use=self.admitted or candidate
        with np.load(d/'frozen383.npz') as s:
            self.m=Timing(s[t+'wn'].shape[0],cfg)
            for n in self.m.snapshot():setattr(self.m,n,s[t+n])
    def decide(self,public_t2,base_request):
        """No t3 observation, true execution or terminal result accepted. Tickets: 0=keep, 1=now, 2=wait."""
        m=self.m;role=self.role;x=public_t2;b=m.begin(x,base_request);n=len(x)
        if not self.use:t=np.zeros(n,int)
        elif role=='now':t=np.ones(n,int)
        elif role in ('plan','state','receipt'):t=np.full(n,2,int)
        elif role=='structural':t=b['structural']
        else:t=b['when']
        immediate=np.where((t==1)&(b['now']>0),b['now']-1,-1)
        wait=np.flatnonzero(t==2)
        return dict(timing=t,now_request=immediate,wait=wait,pre_plan=b['plan'][wait],expected_state=b['m'][wait],plan_scores=b['p'][wait],x=x[wait])
    def after(self,decision,alive,*,public_t3=None,actual_t2=None):
        """Inputs only for the chosen-to-wait cases. A -1 request leaves the original behavior alone.
        A precommitted plan takes only a live flag; state-only does not need an execution receipt."""
        x=decision['x'];alive=np.asarray(alive,bool);r=self.role
        if not len(x):return np.empty(0,int)
        if r in ('plan','same_timing_plan'):return np.where(alive,decision['pre_plan']-1,-1)
        vec=obsvec(public_t3,alive);s=aug(vec-decision['expected_state'],x);z=decision['plan_scores']+s@self.m.ws
        if r!='state':
            h=np.maximum(0,np.c_[x,vec]@self.m.we)+1e-6;h/=h.sum(1,keepdims=True);z+=aug(np.eye(4)[np.asarray(actual_t2)]-h,x)@self.m.wr
        nom=np.where(alive,public_t3[:,9],0);q=pick(z,nom)[0];return np.where(alive,q-1,-1)
