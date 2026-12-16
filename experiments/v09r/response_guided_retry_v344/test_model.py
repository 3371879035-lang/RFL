from pathlib import Path
import ast,sys
import numpy as np
import torch
E=Path(__file__).resolve().parent;sys.path.insert(0,str(E.parents[2]/'src'))
from rfl_response_guided_retry_v344 import *
def main():
    torch.set_num_threads(1)
    for f in (E/'run344.py',Path(sys.modules[Seeker.__module__].__file__)):ast.parse(f.read_text(encoding='utf8'))
    assert targets(1,2)==[2] and targets(1,3)==[] and targets(3,0)==[] and targets(0,2)==[1]
    a=[[[],2,2,0,2,2,0,0,[]]];b=a+[[[],2,3,0,3,3,0,0,[]]]
    assert route(a,a)==0 and route(a,b)==1 and route(b,b[1:])==2
    x=np.ones((5,11),dtype='f');z=np.arange(5)%4;k=np.ones(5,dtype=int)*2
    t,v=pack(x[0],3,1,1,observed(b),observed(a));XX=np.tile(t,(5,1));VV=np.tile(v[None],(5,1,1));VV2=VV.copy();VV2[:,1,3]+=.7
    for arm in ('F','T','I'):
        s=Seeker(arm,1);mp,py=s.tables(XX,VV);mm,yy=s.tables(XX,VV2);assert np.allclose(py.sum(-1),1.)
        if arm in ('T','I'):assert np.array_equal(yy,py)
        s.add([(t,v,1,0,2),(t,v,0,1,3)]);s.fit(1);q=choice(py[0],mp[0],2,3,1,1);assert q['b'] in (0,1) and q['g']==2
    n=Deploy(2);n.record(x,z,[3]*5,z,[-1,0,1,1,-1],[-1,1,2,0,-1]);n.learn(1)
    assert read_old_cond(n,x,z).shape==(5,4,4)
    print('synthetic modeling checks passed; no environment episodes')
if __name__=='__main__':main()

