from arena449 import *
import torch
from torch import nn
import torch.nn.functional as fn
torch.set_num_threads(1)
M=12;KZ=6;S=KZ*5;N=16;BUD=252;sgn=np.arange(-2,3,dtype='f8')
def fitroots(rt):return np.array([hh('split449:'+str(int(x)))%5!=0 for x in rt])
def dist(x,c):return np.maximum((x*x).sum(-1)[:,None]+(c*c).sum(-1)-2*x@c.T,0)
def km(x,k,seed):
    rng=np.random.default_rng(seed);cent=[x[np.argmin((x*x).sum(-1))]];d=dist(x,np.stack(cent))[:,0]
    for _ in range(1,k):
        z=x[rng.choice(len(x),p=d.astype('f8')/d.sum(dtype='f8'))];cent.append(z);d=np.minimum(d,dist(x,z[None])[:,0])
    cent=np.stack(cent)
    for _ in range(45):
        idx=dist(x,cent).argmin(1);new=np.stack([x[idx==j].mean(0) if (idx==j).any() else x[dist(x,cent).min(1).argmax()] for j in range(k)])
        if np.allclose(new,cent):break
        cent=new
    return cent
def zcode(z,bank):
    shape=z.shape[:-1];x=z.reshape(-1,z.shape[-1]);active=(x[:,:3]!=0).any(1);a=np.zeros(len(x),'i1')
    ii=np.where(active)[0]
    for i in range(0,len(ii),12000):
        j=ii[i:i+12000];a[j]=1+dist((x[j]-bank['mz'])/bank['sz'],bank['zc']).argmin(1)
    return a.reshape(shape)
def joint(d,z):return 5*z.astype('i2')+d.astype('i2')+2
def profile(o):
    return np.concatenate([np.stack([(o//5==j).mean(1) for j in range(1,KZ)],-1),np.stack([(o%5<2).mean(1),(o%5>2).mean(1)],-1)],-1).astype('f4')
def bank0(d,ok):
    z=d['Z'];valid=d['valid'];zz=z[ok].reshape(-1,z.shape[-1]);ch=zz[(zz[:,:3]!=0).any(1)];rng=np.random.default_rng(449251);ch=ch[rng.choice(len(ch),min(90000,len(ch)),replace=False)].astype('f4');mz=ch.mean(0);sz=np.sqrt(ch.var(0)+.2**2);zc=km((ch-mz)/sz,KZ-1,449225);bank=dict(mz=mz,sz=sz,zc=zc)
    o=joint(d['D'],zcode(z,bank));l,r=profile(o[:,::2]),profile(o[:,1::2]);v=(l+r)/2;av=valid[ok];m=(v[ok]*av[:,:,None]).sum(0)/av.sum(0)[:,None].clip(1)
    lx=np.where(valid[:,:,None],l,m);rx=np.where(valid[:,:,None],r,m);v=(lx+rx)/2;scale=np.sqrt(v[ok].var(0)+.07**2)
    a=((lx-m)/scale).reshape(len(v),-1);b=((rx-m)/scale).reshape(len(v),-1);C=a[ok].T@b[ok]/ok.sum();ev,proj=np.linalg.eigh((C+C.T)/2);u=proj[:,-min(14,max(1,int(sum(ev>0)))):].copy();aa,bb=a@u,b@u;vec=(aa+bb)/2;cent=km(vec[ok],M,449104);label=dist(vec,cent).argmin(1)
    codeA=dist(aa[~ok],cent).argmin(1);codeB=dist(bb[~ok],cent).argmin(1)
    counts=np.zeros((M,N,S));yc=np.zeros((M,N,5))
    for a in range(N):
        take=ok&valid[:,a];h=label[take]
        counts[:,a]=np.bincount((h[:,None]*S+o[take,:,a]).ravel(),minlength=M*S).reshape(M,S)
        yc[:,a]=np.bincount((h[:,None]*5+d['Y'][take,:,a]+2).ravel(),minlength=M*5).reshape(M,5)
    def law(c):
        base=c.sum(0)+.25;base=base/base.sum(-1,keepdims=True);p=c+20*base;p/=p.sum(-1,keepdims=True);return np.log(base).astype('f4'),np.log(p/base).astype('f4')
    lb,lr=law(counts);yb,yr=law(yc);modes=np.bincount(label[ok],minlength=M)
    bank.update(mx=d['X'][ok].mean(0),sx=np.sqrt(d['X'][ok].var(0)+.04**2),pm=m,ps=scale,proj=u,mc=cent,logb=lb,logr=lr,yb=yb,yr=yr,pc=modes.astype('f4'),medroot=d['rt'][np.where(ok)[0][dist(vec[ok],cent).argmin(0)]])
    return bank,label,o,dict(mode_fit=modes,held_repeat_agree=float((codeA==codeB).mean()),held_marginal_match=float(np.bincount(codeA,minlength=M)@np.bincount(codeB,minlength=M)/len(codeA)**2))
def labels(d,bank,o):
    v=profile(o);z=np.where(d['valid'][:,:,None],v,bank['pm']);return dist(((z-bank['pm'])/bank['ps']).reshape(len(z),-1)@bank['proj'],bank['mc']).argmin(1)
def tf(x):return torch.as_tensor(x,dtype=torch.float32)
def ti(x):return torch.as_tensor(x,dtype=torch.long)
class Net(nn.Module):
    def __init__(self,bank,nf):
        super().__init__();self.h=nn.Sequential(nn.Linear(len(bank['mx']),80),nn.SiLU(),nn.Linear(80,56),nn.SiLU());self.pr=nn.Linear(56,M)
        self.f=nn.Sequential(nn.Linear(56+nf,72),nn.SiLU(),nn.Linear(72,48),nn.SiLU());self.l=nn.Linear(48,S);self.y=nn.Linear(48,5);self.b=nn.Linear(48,2);self.cost=nn.Linear(48,1)
        for k in ('mx','sx','logb','logr','yb','yr'):self.register_buffer(k,tf(bank[k]))
        with torch.no_grad():
            self.pr.bias.copy_(tf(np.log((bank['pc']+.5)/(sum(bank['pc'])+.5*M))));self.cost.weight.zero_();self.cost.bias.fill_(0);self.b.weight.zero_();self.b.bias.fill_(.54)
    def forward(self,x,a):
        h=self.h((x-self.mx)/self.sx);w=self.pr(h).log_softmax(-1);f=self.f(torch.cat([h[:,None,:].expand(-1,N,-1),a],-1));strength=fn.softplus(self.b(f))
        L=(self.logb[None,None]+self.l(f)[:,None]+strength[:,:,0][:,None,:,None]*self.logr[None]).log_softmax(-1)
        Y=(self.yb[None,None]+self.y(f)[:,None]+strength[:,:,1][:,None,:,None]*self.yr[None]).log_softmax(-1)
        return w,L,Y,(40+self.cost(f).squeeze(-1))
class Agent:
    def __init__(self,name):
        o=ROOT/name;lock=rd(o/'lock.json');assert dig(o/'model.pt')==lock['model'] and dig(o/'bank.npz')==lock['bank']
        with np.load(o/'bank.npz') as f:self.bank=dict(f)
        self.net=Net(self.bank,lock['nf']);self.net.load_state_dict(torch.load(o/'model.pt',map_location='cpu',weights_only=True));self.net.eval()
    @torch.inference_mode()
    def begin(self,x,a,F,valid):
        w0,L,Y,c=self.net(tf(x)[None],tf(a)[None]);w0=w0[0].double().exp().numpy();L=L[0].double().exp().numpy();yv=Y[0].double().exp().numpy();dv=L.reshape(M,N,KZ,5).sum(-2);mu=yv@sgn;mu[:,F]=0;cv=c[0].numpy().astype('f8').clip(1,42)
        # Physical terminal differences of repeated independent draws conditional on a mode.
        powers=[np.ones((M,N,1))]
        for k in range(1,5):
            prev=powers[-1];v=np.zeros((M,N,4*k+1))
            for j in range(5):v[:,:,j:j+prev.shape[-1]]+=prev*dv[:,:,j,None]
            powers.append(v)
        return SessionModel(self,w0,L,mu,yv,dv,cv,powers,F,valid)
class SessionModel:
    def __init__(self,agent,w,L,mu,yv,dv,c,powers,F,valid):
        self.agent=agent;self.w=w/w.sum();self.L=L;self.mu=mu;self.yv=yv;self.dv=dv;self.c=c;self.powers=powers;self.F=int(F);self.valid=np.asarray(valid,bool)
        self.base=np.stack([mu*(p[:,:,(2*k+1):].sum(-1)) for k,p in enumerate(powers) if k],1).reshape(M,4*N)
    def head(self,w):
        return (w@self.mu,w@self.dv.reshape(M,-1),w@self.yv.reshape(M,-1))
    def symbol(self,proc,d):return int(5*zcode(proc[None],self.agent.bank)[0]+d+2)
    def like(self,q,route):
        return self.dv[:,q] if route=='end' else self.L[:,q]
    def update(self,w,q,s,route):
        if route=='unread':return w.copy()
        v=w*self.like(q,route)[:,s%5 if route=='end' else s];return v/v.sum()
    def utility(self,W,spent,legal,fixed=0):
        W=np.atleast_2d(W);mat=(W@self.base).reshape(len(W),4,N);margin=np.maximum(0,1-(spent+np.arange(1,5)[:,None]*self.c)/BUD);mat=mat*margin[None,:,:];mat[:,:,~legal]=-1e6;mat[:,:,self.F]=-1e6
        if fixed:mat[:,np.arange(1,5)!=fixed,:]=-1e6
        flat=mat.reshape(len(W),-1);ix=flat.argmax(-1);v=flat[np.arange(len(W)),ix];return np.maximum(0,v),np.where(v>0,ix%N,self.F),ix//N+1
    def scout(self,w,spent,legal,route,ordinary=False,fixed=0):
        v,a,_=self.utility(w,spent,legal,fixed);nom=int(a[0]);v=float(v[0]);qs=[nom] if ordinary and nom!=self.F else [] if ordinary else list(np.where(legal & (np.arange(N)!=self.F))[0])
        best=None;value=-1.e8
        for q in qs:
            l=self.like(q,route);mix=w@l;W=(w[:,None]*l/mix).T;vals,acts,_=self.utility(W,spent+self.c[q],legal,fixed);bid=float(mix@vals)
            if bid>value:best=int(q);value=bid
        return best if best is not None and value>v+1e-12 else None,nom,v,value
    def gate(self,w,a,spent,s,left):
        if not left:return 0
        U=[(1-spent/BUD)*float(w@self.mu[:,a]) if s>0 else 0.]
        for k in range(1,left+1):
            p=self.powers[k][:,a,:];prob=p[:,(np.arange(4*k+1)-2*k+s)>0].sum(-1);U.append(max(0,1-(spent+k*self.c[a])/BUD)*float(w@(self.mu[:,a]*prob)))
        return int(np.argmax(U))
