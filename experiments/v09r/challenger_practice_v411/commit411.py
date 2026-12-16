"""Commit to a third trial before observing the second trial. No new environment observations."""
import numpy as np
from reader410 import C,U,G,sym
from decision411 import Question
def promised(ct,o0,bank_p,lookup,frozen):
 s,_=ct.first(o0);sc=ct.sc;w=sc.w*sc.p[:,ct.q,sym(o0)];w=w/w.sum()
 rows=np.array([lookup[int(r)] for r in sc.ids]);p=w@bank_p[rows,sc.align[:,s]];score=np.zeros(6)
 for obs in np.flatnonzero(p):
  h=Question(ct,o0,(int(C[obs]),int(U[obs]),int(G[obs])));score+=p[obs]*h.score(frozen,'full')
 return (s if score[s]==score.max() else int(score.argmax())),score,p

