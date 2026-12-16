"""Use a frozen V382 policy with public time-1 input, its own paid answers, then the actually reached time-2 observation. No simulator or route bank imports."""
from dataclasses import dataclass
from pathlib import Path
import sys,json
import numpy as np
E=Path(__file__).resolve().parent;P1=E.parent/'prospective_sequence_v381';sys.path.insert(0,str(P1))
from policy381 import TemporalPolicy
from question382 import Ask,Book,keys,design,queries,ROLES

@dataclass
class Pending:
    early_input:dict
    no_read:np.ndarray
    by_answer:np.ndarray
    ask:np.ndarray
    early_before:np.ndarray
    predicted_read_advantage:np.ndarray

class FeedbackInquiry:
    def __init__(self,run,source,origin,role='active',*,candidate=False):
        root=Path(run);d=root/str(source);t=origin+'_'
        if role not in ROLES:raise ValueError(role)
        self.role=role;self.admitted=bool(json.loads((d/'adopt.json').read_bytes())[t+role]);self.use=candidate or self.admitted
        self.cfg=json.loads((root/'start.json').read_bytes())['cfg'];self.base=TemporalPolicy(P1/'run1'/str(source),origin,'rfl');self.hist=Book()
        with np.load(d/'frozen.npz') as w:
            self.model=Ask(w[t+'W'].shape[0],self.cfg)
            for a in ('W','Wplus','WG','delta','freq'):setattr(self.model,a,w[t+a])
            self.model.local={v.tobytes():c for v,c in zip(w[t+'signal_keys'],w[t+'signal_counts'])}
            self.hist.tab={v.tobytes():c for v,c in zip(w[t+'book_keys'],w[t+'book_counts'])}

    def propose(self,core,goal,already_read,slate_order,match_lottery,imagination_lottery):
        """Inputs and lotteries are action-time public data. No actual answer is accepted here."""
        old=self.base.begin(core,goal);n=len(core);ii=np.arange(n);kk=keys(core,goal);h=self.hist.read(kk)
        x,b=design(core,goal,old['conditional_p'],old['parent_p'],h)
        s=self.model.predict(x,b,h,kk,goal,imagination_lottery)
        elig=(~np.asarray(already_read,dtype=bool)) & self.use
        active,matched=queries(n,ii[elig],slate_order,match_lottery,s['value'],self.cfg['price'],self.cfg['slate'])
        buy=active if self.role=='active' else matched if self.role=='random' else np.zeros(n,bool)
        free=dict(practice=s['plain'],more=s['more'],never=s['c0']).get(self.role,s['free'])
        return Pending(old,np.where(elig,free,old['command']),s['cs'],buy,core[:,43].astype(int),s['value'])

    def commit(self,pending,paid_answers):
        """Caller supplies just the purchased public answers, in ascending batch-index order. Empty list is valid."""
        q=np.flatnonzero(pending.ask);a=np.asarray(paid_answers)
        if a.shape!=(len(q),) or (len(q) and (not np.issubdtype(a.dtype,np.integer) or np.any((a<3)|(a>7)))):raise ValueError('expected exactly the purchased announcements (3..7)')
        c=pending.no_read.copy();c[q]=pending.by_answer[q,a.astype(int)-3];plan=dict(x=pending.early_input['x'],goal=pending.early_input['goal'],command=c,early_offer=pending.early_before^(c==2))
        return plan

    def respond(self,plan,reached_public,original_response,local_forecast):
        """Only after actually taking the early action. No hypothetical successor is an input."""
        return self.base.respond(plan,reached_public,original_response,local_forecast)
