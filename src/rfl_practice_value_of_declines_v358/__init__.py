"""Actual decision-transfer credit for a paid, previously declined proposal."""
import base64
import numpy as np

ARMS=('L','H','U')
DIM=69
META=DIM+6

def pack(x):
    return base64.b64encode(np.asarray(x,dtype='<f4',order='C').tobytes()).decode('ascii')

def unpack(s,n):
    return np.frombuffer(base64.b64decode(s),dtype='<f4').reshape(n,DIM).astype('d')

class Memory:
    def __init__(self,dim,ridge):
        self.P=np.eye(dim,dtype='d')/ridge
        self.theta=np.zeros(dim,dtype='d')

    def predict(self,x):
        return x@self.theta

    def add(self,x,label,w=1.):
        px=self.P@x
        gain=px/(1./w+x@px)
        self.theta+=gain*(label-x@self.theta)
        self.P-=np.outer(gain,px)

def meta_features(phi,q,m,mem):
    lev=np.sqrt(np.maximum(np.einsum('ni,ni->n',phi@mem.P,phi),0.))
    old=q[:,2]-q[:,0]
    return np.column_stack((phi,q[:,2],q[:,0],m,m-old,lev,lev*m))

def partition(cohort,goals,margins,priority,rng,group_size):
    n=len(goals)
    perm=rng.permutation(n)
    probes=perm[::3].tolist()
    reserved=set(probes)
    sets={}
    for j in perm.tolist():
        if j not in reserved and all(margins[a][j]<=0 for a in ARMS):
            sets.setdefault((int(cohort[j]),int(goals[j])),[]).append(j)
    groups=[v[j:j+group_size] for v in sets.values() for j in range(0,len(v),group_size)]
    groups=[groups[j] for j in rng.permutation(len(groups))]
    rows=[]
    for g in groups:
        u=int(rng.choice(g)); explore=bool(rng.integers(2))
        fav={'L':max(g,key=lambda j:priority[j]),'H':max(g,key=lambda j:margins['H'][j])}
        take={m:(u if explore else fav[m]) for m in ('L','H')}
        take['U']=u
        w={m:(2./(len(g)+1) if take[m]==fav[m] else 2.) for m in ('L','H')}
        w['U']=1.
        rows.append(dict(group=g,uniform=u,explore=explore,favorite=fav,take=take,weight=w))
    return probes,rows

def credits(traces,u):
    """Signed decisions are cast before subtraction, never boolean XOR."""
    d=np.diff(np.asarray(traces,dtype='i8'),axis=0)
    return d@np.asarray(u,dtype='i8')

def matched(cohort,goals,initial,target,ratings,perm):
    out={a:np.zeros(len(perm),dtype=bool) for a in ratings}
    for co in (0,1):
        for g in (1,2):
            for st in (False,True):
                js=perm[(cohort[perm]==co)&(goals[perm]==g)&(initial[perm]==st)]
                n=int(target[js].sum())
                for a,v in ratings.items():
                    out[a][js[np.argsort(-v[js],kind='stable')[:n]]]=True
    return out
