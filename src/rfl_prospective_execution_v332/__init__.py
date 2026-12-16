"""One factual marginal update and commitment at a real decision; no new parameters."""
from dataclasses import dataclass

import torch

from rfl_feedback_training_v331 import NAMES,kind,tensor
from rfl_own_choice_feedback_v328 import Question

def marginal_paid(policy,inp,fact):
    lo,q=policy.net(*tensor([inp]))
    y=kind(fact.changed,fact.native)
    logp=torch.logsumexp(lo.log_softmax(-1)+q[:,fact.q.action,:,:].log_softmax(-1)[:,:,y],dim=1)
    loss=-logp.mean()
    out=float(loss.detach())
    policy.step(loss)
    return out

@dataclass(frozen=True)
class Issued:
    question: object
    history: tuple
    marginal: tuple
    value: float
    method: str

class OnDecision:
    """Only an already reached frame and the visible prefix are in the learner API."""
    def __init__(self,policy,issue,method="live"):
        self.policy,self.issue,self.method=policy,issue,method
        self.issued=None
    def decide(self,frame,history,mode):
        action,belief=self.policy.decide(frame,history)
        if action is not None:
            assert self.issued is None
            self.issued=Issued(Question(frame,action),tuple(history),belief["probs"],belief["value"],self.method)
            self.issue(self.issued,None)
        return action,belief

def hindsight(policy,points,z,issue):
    choices=((Question(f,b),tuple(points[:i])) for i,f in enumerate(points) for b in range(4) if b!=f.now.action)
    def scored():
        for q,h in choices:
            s,p=policy.view(q.frame,h,q.action,z)
            yield s,q,h,p
    s,q,h,c=max(scored(),key=lambda record:record[0])
    m,p=policy.view(q.frame,h,q.action)  # also keep what was predictable without the terminal
    receipt=Issued(q,h,p,m,"hindsight")
    issue(receipt,dict(original_terminal=z,probs=c,value=s))
    return receipt

