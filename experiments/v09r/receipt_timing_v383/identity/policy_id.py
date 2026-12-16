"""Two-stage public actor with the measured identity repair. Never needs a terminal label or the expected-to-occur actual execution to choose a time."""
from pathlib import Path
import sys,json,numpy as np
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from policy383 import OneEdit
from learn383 import pick
class CorrectedTiming(OneEdit):
    def __init__(self,identity_run,main_run,source,origin,variant='refit',*,candidate=False):
        if variant not in ('original','mask','refit'):raise ValueError(variant)
        super().__init__(main_run,source,origin,'timing',candidate=True)
        old_adopted=self.admitted;d=Path(identity_run)/str(source);t=origin+'_';self.admitted=json.loads((d/'adopt.json').read_bytes())[t+variant]
        self.variant=variant if self.admitted or candidate else ('original' if old_adopted else 'keep')
        with np.load(d/'fits.npz') as f:self.beta=f[t+'B']
    def decide(self,public_t2,base_request):
        x=public_t2;b=self.m.begin(x,base_request);proposed=b['now'];v=b['used'][:,0];I=proposed!=0
        if self.variant=='refit':v=I*(b['prior'][:,0]+b['gx']@self.beta)
        elif self.variant=='mask':v=I*v
        when=pick(np.c_[v,b['used'][:,1]])[0] if self.variant!='keep' else np.zeros(len(x),int)
        req=np.where((when==1)&I,proposed-1,-1);ix=np.flatnonzero(when==2)
        return dict(timing=when,now_request=req,wait=ix,pre_plan=b['plan'][ix],expected_state=b['m'][ix],plan_scores=b['p'][ix],x=x[ix])
