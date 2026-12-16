"""Invite at most two local changes; real trial results alone may update factual memory."""
import numpy as np
from network import core,copy_memory
def slate(m,focal,order):
    d=core.contrasts(m.prediction()[2],focal)
    ids=core.top_guesses(d,order)
    cand=[int(focal)^int(core.MASKS[i]) for i in ids]
    return [int(focal),*cand,*([int(focal)]*(2-len(cand)))]
def select(m,opts,u):return core.choose_max(m.prediction()[2],opts,u)
def measured_only(real,opts,u):
    n=np.bincount(np.array(real)>>1,minlength=16)
    s=np.bincount(np.array(real)>>1,weights=np.array(real)%2,minlength=16)
    return core.choose_max((1+s)/(2+n),opts,u)
def trial(m,focal,inputs,execute):
    sl=slate(m,focal,inputs["order"]);opt=sorted(set(sl))
    before=select(m,opt,inputs["tie"])
    b,ordinary=copy_memory(m),copy_memory(m)
    balanced=[];greedy=[]
    for t in range(18):
        plan=sl[inputs["slots"][t]];v=execute(plan,t);b.observe(v>>1,v&1);balanced.append(v)
        plan=select(ordinary,opt,inputs["practice_tie"][t]);v=execute(plan,t);ordinary.observe(v>>1,v&1);greedy.append(v)
    assert b.num_real==ordinary.num_real==42
    dec=dict(history=before,updated=select(b,opt,inputs["tie"]),fresh_only=measured_only(balanced,opt,inputs["tie"]),ordinary=select(ordinary,opt,inputs["tie"]),anchor=int(focal))
    return dict(slate=sl,balanced=balanced,greedy=greedy,choice=dec)
