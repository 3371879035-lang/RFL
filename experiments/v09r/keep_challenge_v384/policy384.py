"""Immediate request is sealed before real execution; only actually arrived, unspent, keep cases can be reopened."""
from pathlib import Path
import json,sys
import numpy as np
from learn384 import Model,features
E=Path(__file__).resolve().parent;D=E.parent/'receipt_timing_v383';sys.path.insert(0,str(D))
from policy383 import OneEdit
def load(p):return json.loads(p.read_bytes())
class Reconsider:
    def __init__(self,run,source,origin,role='focus',*,candidate=False):
        if role not in ('history','uniform','focus','focus_pre','focus_post'):raise ValueError(role)
        self.parent=OneEdit(D/'run1',source,origin,'timing')
        d=Path(run)/str(source);self.use=candidate or load(d/'adopt.json')[origin+'_'+role];self.role=role
        if role=='history':raw=load(d/'initial_models.json')[origin]
        else:raw=load(d/'frozen.json')[origin+'_'+role.split('_')[0]]
        self.model=Model.restore(raw)
    def decide(self,public_x,goal,public_t2,base_request):
        par=self.parent.decide(public_x,base_request);req=np.where(par['now_request']>=0,par['now_request'],base_request)
        allowed=np.flatnonzero(par['now_request']<0) if self.use else par['wait']
        return dict(req2=req,pending=allowed,parent=par,g=goal[allowed],t2=public_t2[allowed],sent=req[allowed])
    def after(self,dec,public_t3,actual_t2,live):
        """Inputs aligned to dec.pending only, never complete outcomes, root IDs, alternative clauses, or other roles' labels."""
        ids=dec['pending'];par=dec['parent'];loc=np.searchsorted(ids,par['wait']);out=np.full(len(ids),-1,int)
        out[loc]=self.parent.after(par,live[loc],public_t3=public_t3[loc],actual_t2=actual_t2[loc])
        open_idx=np.flatnonzero(live&(out<0)) if self.use else np.empty(0,int)
        if len(open_idx):
            j=open_idx;x=features(dec['g'][j],dec['t2'][j],dec['sent'][j],public_t3[j],actual_t2[j])
            p=self.model.predict(x,public_t3[j,9]);key={'focus_pre':'pre_choice','focus_post':'post_choice'}.get(self.role,'choose');out[j]=p[key]
        return out
