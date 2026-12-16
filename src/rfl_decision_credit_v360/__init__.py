"""When experience changes an action, train on the measured value of that change."""
import numpy as np
from rfl_experience_scope_v359 import predict
ORDER=('Z','S','F','D','Y','H')
def alternatives(head,r):
    m,w,_,_=predict(head,r)
    z=m['Z'];f=z+w['R']@r['e']
    a0=z>0;a1=f>0
    direction=a1.astype(int)-a0.astype(int)
    return m['R'],z,f,direction
def design(r,z,f):
    d=r['z'];move=np.sign(f-z)[:,None]
    return np.column_stack([np.ones(len(d)),d,f,f-z,z>0,f>0,d*move]).astype('d')
def train(head,rows,ridge):
    fdim=1+38+4+38
    A={k:np.eye(fdim)*ridge for k in ('Y','H')}
    b={k:np.zeros(fdim) for k in A}
    count=np.zeros(2,int);total=np.zeros(2)
    stats=dict(targets=0,disagree=0,better=0,worse=0,neutral=0,turn_on=0,turn_off=0)
    for r in rows:
        s,z,f,di=alternatives(head,r);x=design(r,z,f);y=r['y'].astype('d')
        for k,sel in [('Y',np.ones(len(y),bool)),('H',di!=0)]:
            xx=x[sel];A[k]+=xx.T@xx;b[k]+=xx.T@y[sel]
        for j,which in enumerate((-1,1)):
            ix=di==which;count[j]+=ix.sum();total[j]+=y[ix].sum()
        actual=di*y
        for k,v in [('targets',len(y)),('disagree',(di!=0).sum()),('better',(actual>0).sum()),
            ('worse',(actual<0).sum()),('neutral',((di!=0)&(actual==0)).sum()),('turn_on',(di==1).sum()),('turn_off',(di==-1).sum())]:
            stats[k]+=int(v)
    return dict(D=total/(count+ridge),**{k:np.linalg.solve(A[k],b[k]) for k in A}),stats
def choose(head,gates,r):
    small,z,f,di=alternatives(head,r);x=design(r,z,f)
    margin={'Z':z,'S':small,'F':f}
    v={'D':np.where(di>0,gates['D'][1],gates['D'][0]),'Y':x@gates['Y'],'H':x@gates['H']}
    # Final actions agree with Z in a tie, even if a positive incumbent has predicted switch value exactly zero.
    send={k:m>0 for k,m in margin.items()}
    for k,w in v.items():
        send[k]=np.where(di*w>0.,f>0.,z>0.)
        margin[k]=np.where(di!=0,w,z)  # for ranking-only control; decisions are explicitly sealed above
    return margin,send,di,v
