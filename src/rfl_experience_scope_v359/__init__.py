"""RFL V359: separate update strength from which measured experiences apply."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D=38
H=18
ORDER=('Z','G','A','N','E','R')

def descriptor(op,arr,goal,origin,offer,q,pre,lev):
    """All arguments are available before the proposed request is issued."""
    if len(pre)==0:return np.empty((0,D),np.float32)
    x=np.asarray([row[0] for row in op]); k0=np.asarray([row[1] for row in op])
    v=np.asarray([row[0] for row in arr]); k=np.asarray([row[1] for row in arr])
    eye=np.eye(4)
    return np.column_stack((np.tanh(x[:,1:8]/4),eye[k0],eye[k],
        np.tanh(v[:,1:8]/4),eye[v[:,8]],np.eye(2)[np.asarray(goal)-1],
        np.eye(2)[origin],eye[offer],q[:,0],q[:,2],pre,lev)).astype('f')

def influence(z,x,P):
    if len(x)==0:return np.zeros((len(z),0),'d')
    xp=x@P
    return np.linalg.solve(np.eye(len(x))+xp@x.T,(z@xp.T).T).T

def reallocate(b,logits):
    # Padding and absent parent evidence have zero coefficient, not pseudo-evidence.
    mag=b.abs(); active=mag>0
    rowmax=torch.where(active,logits,-torch.inf).amax(-1,keepdim=True)
    rowmax=torch.where(active.any(-1,keepdim=True),rowmax,0.)
    w=mag*torch.exp(torch.where(active,logits-rowmax,0.))
    denom=w.sum(-1,keepdim=True)
    return b.sign()*mag.sum(-1,keepdim=True)*w/torch.where(denom>0,denom,1.)

class Relation(nn.Module):
    def __init__(self):
        super().__init__()
        self.source=nn.Linear(D+2,H)
        self.target=nn.Linear(D,H)
        self.inter=nn.Linear(H,1,bias=False)
        self.quality=nn.Linear(H,1,bias=False)
        nn.init.zeros_(self.quality.weight)
        nn.init.zeros_(self.inter.weight)
    def forward(self,z,x,outcomes,residual):
        k=self.source(torch.cat((x,outcomes[...,None],residual[...,None]),-1)).tanh()
        t=self.target(z).tanh()
        return self.quality(k).squeeze(-1)[:,None,:]+torch.einsum('bth,bsh,h->bts',t,k,self.inter.weight[0])

class Scope(nn.Module):
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(seed)
        self.gain=nn.Sequential(nn.Linear(D,H),nn.Tanh(),nn.Linear(H,1))
        nn.init.zeros_(self.gain[-1].bias);nn.init.zeros_(self.gain[-1].weight)
        self.E=Relation();self.R=Relation()
        self.R.load_state_dict(self.E.state_dict())
    def forward(self,t,detail=False):
        z,x,b,u,e,p,mask=t
        gain=F.softplus(self.gain(z).squeeze(-1))/0.6931471805599453
        base=(b*e[:,None,:]).sum(-1)
        g=gain.detach()
        # E receives one and the same context proxy for all targets of the support bag.
        centroid=(x*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1.)
        le=self.E(centroid[:,None,:],x,u,e).expand_as(b)
        lr=self.R(z,x,u,e)
        ln=-(torch.cdist(z,x,p=2)**2)/4.
        ww={k:reallocate(b,l) for k,l in [('N',ln),('E',le),('R',lr)]}
        m={'Z':p,'G':p+base,'A':p+gain*base}
        for k,w in ww.items():m[k]=p+g*(w*e[:,None,:]).sum(-1)
        return (m,ww,gain,lr) if detail else m

def batch(rows):
    b=len(rows);n=max(1,max(len(r['pre']) for r in rows));m=max(1,max(len(r['u']) for r in rows))
    z=np.zeros((b,n,D),'f');x=np.zeros((b,m,D),'f');w=np.zeros((b,n,m),'f')
    u=np.zeros((b,m),'f');e=u.copy();p=np.zeros((b,n),'f');y=p.copy()
    target=p.copy();source=u.copy()
    for i,r in enumerate(rows):
        a=len(r['pre']);h=len(r['u'])
        z[i,:a]=r['z'];x[i,:h]=r['x'];w[i,:a,:h]=r['b'];u[i,:h]=r['u'];e[i,:h]=r['e'];p[i,:a]=r['pre']
        source[i,:h]=1;target[i,:a]=1
        if 'y' in r:y[i,:a]=r['y']
    conv=torch.from_numpy
    return tuple(map(conv,(z,x,w,u,e,p,source))),conv(y),conv(target)

def fit(rows,seed,epochs,bs,lr):
    net=Scope(seed)
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    rng=np.random.default_rng(seed)
    history=[]
    for epoch in range(epochs):
        order=rng.permutation(len(rows));total=np.zeros(3);count=0
        for block in range(0,len(rows),bs):
            t,y,valid=batch([rows[j] for j in order[block:block+bs]])
            pred=net(t);n=valid.sum()
            losses=torch.stack([((pred[k]-y).square()*valid).sum() for k in ('A','E','R')])
            opt.zero_grad();(losses.sum()/n).backward();opt.step()
            total+=losses.detach().numpy();count+=int(n)
        history.append((total/count).tolist())
    return net.eval(),history

def predict(model,row):
    with torch.no_grad():
        t,_,_=batch([row])
        m,w,g,l=model(t,True)
        n=len(row['pre']);h=len(row['u'])
        margins={k:v[0,:n].numpy().astype('d') for k,v in m.items()}
        # Use full precision for the locked incumbent and original RLS, including near ties.
        margins['Z']=row['pre'];margins['G']=row['pre']+row['b']@row['e']
        # All threshold decisions in one precision; relation heads provide only new weights.
        gain=g[0,:n].numpy().astype('d')
        margins['A']=row['pre']+gain*(row['b']@row['e'])
        weights={k:v[0,:n,:h].numpy().astype('d') for k,v in w.items()}
        for k,ww in weights.items():margins[k]=row['pre']+gain*(ww@row['e'])
        return margins,weights,gain,l[0,:n,:h].numpy()
