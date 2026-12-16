"""Same third interaction for every role; each learns/reads only its legitimately obtained receipts."""
import numpy as np
from reader410 import sym
from decision411 import Question,samekeep
MATCH=('full','plain','mask_second','analytic','information','simple_switch','yoked','repeat','history_fit','half_fit')
ROLES=MATCH+('direct3','old_cross','legacy408')
def weights(path):
 with np.load(path,allow_pickle=False) as f:return {lev:{n:f[lev+'_'+n] for n in ('full','plain','mask')} for lev in ('history','half','full')}
def propose(h,W,o0,o1,perm):
 s=h.s;q=h.q;c=h.c
 a={tag:h.pick(h.score(W['full'],tag)) for tag in ('full','plain')};a['mask_second']=h.pick(h.score(W['full'],'mask'));a['analytic']=h.pick(h.adv);a['information']=h.pick(h.mi)
 if o1[1]+int(s==q)*o0[1]>0:a['simple_switch']=s
 else:
  score=h.ct.T['cross'][sym(o0)].copy();score[s]=-np.inf;a['simple_switch']=int(score.argmax())
 a['yoked']=int(next(z for z in perm if z not in (q,s,c))) if a['full'] not in (q,s,c) else a['full']
 a['repeat']=s;a['history_fit']=h.pick(h.score(W['history'],'full'));a['half_fit']=h.pick(h.score(W['half'],'full'));return a
def gate408(session,final,mean):
 from leave408 import empirical
 _,o0=session.H[0];a,oo=session.H[1];b=session.b;history_choice=session.after_second_whole(final);return history_choice if mean>0 else empirical(a,oo[1],b,final[1])

