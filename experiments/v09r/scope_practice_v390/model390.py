"""The learner only receives public pre-action vectors and paired terminal observations from paid trials."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[n]='1'
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree
B=np.arange(4);NEXP=3
def mix(x,w,axis):return np.sum(x*np.expand_dims(w,tuple(range(axis+1,x.ndim))),axis=axis)
def soft(x):
    u=np.exp(x-x.max(axis=-1,keepdims=True));return u/u.sum(axis=-1,keepdims=True)
def utility(g):
    b=B[None,:,None];z=B[None,None,:];return np.where((b&~z)!=0,-1,((z&~b)&np.asarray(g)[:,None,None])!=0).astype(float)
def yof(b,v,g):return np.where(b&~v,-1,((v&~b)&g)!=0).astype(int)
def default(x):return x[...,60:64].argmax(-1)
def pick(v,al):return np.c_[np.zeros(len(v)),np.where(al,v,-np.inf)].argmax(1)-1
def ds(pred):
    return dict(x=pred['x'],g=pred['g'],a=pred['a'],b=pred['b'],r=pred['r'],id=pred['id'])
def hist_np(src,k):
    return dict(x=np.stack([src[k+'_x0'],src[k+'_x1']],axis=1),g=src[k+'_g'].astype(int),a=src[k+'_a'].astype(int),b=np.stack([src[k+'_b0'],src[k+'_b1']],1).astype(int),r=np.stack([src[k+'_r0'],src[k+'_r1']],1).astype(int),id=src[k+'_id'])
class Net(nn.Module):
    def __init__(self,D,h,m):
        super().__init__();self.enc=nn.Sequential(nn.Linear(D+1,h),nn.SiLU(),nn.Linear(h,m),nn.Tanh());self.b=nn.Linear(m,4);self.r=nn.Linear(m,64);self.y=nn.Linear(m,4)
    def forward(self,x):
        z=self.enc(x);return z,self.b(z),self.r(z).reshape(-1,4,4,4),self.y(z).tanh()
class Weight:
    def __init__(self,eta):self.w=np.zeros((12,3));self.s=np.full((12,3),.01);self.eta=eta;self.n=0
    def __call__(self,phi):return soft(phi@self.w)
    def observe(self,phi,w,likes,weight):
        if not len(w):return
        # Gradient of the proper log score at the issued forecast, not a fit to a retrospective nearest-neighbor prediction.
        post=w*likes;post/=post.sum(1)[:,None];grad=phi.T@((w-post)*weight[:,None])/max(1,weight.sum());self.s+=grad*grad;self.w-=self.eta*grad/np.sqrt(self.s);self.n+=len(phi)
def gate_features(ps,g,dist):
    # Distribution tensors flattened into one categorical experiment per expert.
    ent=-(ps*np.log(np.maximum(ps,1e-12))).sum(2)/np.log(ps.shape[-1]);dn,dw,kn,kw=dist.T
    return np.c_[np.ones(len(g)),g==1,ent,*[np.abs(ps[:,i]-ps[:,j]).sum(1)/2 for i,j in ((0,1),(0,2),(1,2))],dn,dw,1/np.sqrt(kn+1),1/np.sqrt(kw+1)]
class Library:
    def __init__(self,z,ix):
        self.ix=ix;self.tree=cKDTree(z[ix]);n=len(np.unique(ix//2));self.wide=min(n,max(1,int(np.ceil(np.sqrt(n)))));self.near=max(1,int(np.ceil(np.sqrt(self.wide))))
    def get(self,z):
        k=min(len(self.ix),2*self.wide);d,ids=self.tree.query(z,k=k,workers=1)
        d=np.asarray(d).reshape(len(z),k);ids=self.ix[np.asarray(ids).reshape(len(z),k)]
        roots=ids//2;order=np.argsort(roots,axis=1,kind='stable');rr=np.take_along_axis(roots,order,axis=1);first=np.c_[np.ones(len(z),bool),rr[:,1:]!=rr[:,:-1]];valid=np.zeros_like(first);np.put_along_axis(valid,order,first,axis=1)
        pos=np.sort(np.where(valid,np.arange(k),k),axis=1)[:,:self.wide];idx=np.take_along_axis(ids,pos,axis=1);ds=np.take_along_axis(d,pos,axis=1)
        return (idx[:,:self.near],idx),np.c_[ds[:,:self.near].mean(1),ds.mean(1),np.full(len(z),self.near),np.full(len(z),self.wide)]
class Learner:
    def __init__(self,mem,cfg,seed):
        self.mem=ds(mem);self.cfg=cfg;self.lot=np.random.default_rng(seed);torch.manual_seed(seed);x=mem['x'].reshape(-1,mem['x'].shape[-1]);self.mean=x.mean(0).astype('f');self.std=np.maximum(x.std(0),.5).astype('f')
        self.net=Net(x.shape[1],cfg['hidden'],cfg['latent']);self.opt=torch.optim.Adam(self.net.parameters(),lr=cfg['lr']);self.bg=Weight(cfg['gate_lr']);self.rg=Weight(cfg['gate_lr']);self.pending=[];self.birth=len(mem['a'])
        for _ in range(cfg['warm_epochs']):
            order=self.lot.permutation(self.birth)
            for j in range(0,len(order),cfg['batch']):self.fitbatch(order[j:j+cfg['batch']])
        self.reindex()
    def inp(self,x,g):return torch.from_numpy(np.column_stack(((x-self.mean)/self.std,np.where(g==1,1.,-1.))).astype('f'))
    def fitbatch(self,ix):
        m=self.mem;x=m['x'][ix].reshape(-1,len(self.mean));g=np.repeat(m['g'][ix],2);a=np.repeat(m['a'][ix],2);bt=m['b'][ix].ravel();zt=m['r'][ix].ravel();row=torch.arange(len(a));a0=torch.from_numpy(a);b=torch.from_numpy(bt);z=torch.from_numpy(zt);active=torch.from_numpy(a!=default(x)).float()
        _,pb,rz,y=self.net(self.inp(x,g));L=F.cross_entropy(pb,b,reduction='none')+active*F.cross_entropy(rz[row,a0,b],z,reduction='none')+active*(y[row,a0]-torch.from_numpy(yof(bt,zt,g)).float())**2
        self.opt.zero_grad();L.reshape(-1,2).mean(1).mean().backward();self.opt.step()
    @torch.no_grad()
    def forward(self,x,g):
        H,b,r,y=self.net(self.inp(x,g));return H.numpy(),b.softmax(-1).numpy().astype(float),r.softmax(-1).numpy().astype(float),y.numpy().astype(float)
    def reindex(self):
        m=self.mem;xx=m['x'].reshape(-1,len(self.mean));g=np.repeat(m['g'],2);a=np.repeat(m['a'],2);zz=self.forward(xx,g)[0].astype(float);self.lib={};nom=default(xx)
        for goal in (1,2):
            for act in (-1,0,1,2,3):
                ix=np.flatnonzero((g==goal)&((act==-1)|((a==act)&(a!=nom))))
                if len(ix):self.lib[goal,act]=Library(zz,ix)
        self.nb=m['b'].ravel();self.nz=m['r'].ravel()
    def commit(self):
        if not self.pending:return
        new={n:np.concatenate([p[n] for p in self.pending]) for n in self.mem};n0=len(self.mem['a']);self.mem={n:np.concatenate((a,new[n])) for n,a in self.mem.items()};q=len(new['a']);batch=self.cfg['batch'];end=n0+q
        for _ in range(self.cfg['updates_per_panel']*len(self.pending)):
            ix=np.r_[self.lot.integers(n0,size=batch//2),self.lot.integers(n0,end,size=batch-batch//2)];self.fitbatch(ix)
        self.reindex();self.pending=[]
    def predict(self,x,g):
        g=np.asarray(g,int);x=np.asarray(x);n=len(g);z,broad,cond,scalar=self.forward(x,g);nom=default(x);ps=np.repeat(broad[:,None,:],3,1);rs=np.repeat(cond[:,:,None,:,:],3,2);dsb=np.zeros((n,4));dsr=np.zeros((n,4,4));eye=np.eye(4)
        for goal in (1,2):
            ii=np.flatnonzero(g==goal)
            if not len(ii):continue
            for a in (-1,0,1,2,3):
                lib=self.lib.get((goal,a))
                if lib is None:continue
                inds,dist=lib.get(z[ii]);dist[:,:2]/=np.sqrt(z.shape[1])
                if a<0:dsb[ii]=dist
                else:dsr[ii,a]=dist
                for e,ind in enumerate(inds,1):
                    if a<0:
                        f=eye[self.nb[ind]].sum(1);ps[ii,e]=(f+.5)/(f.sum(1,keepdims=True)+2.)
                    else:
                        f=np.eye(16)[self.nb[ind]*4+self.nz[ind]].sum(1).reshape(-1,4,4)
                        rs[ii,a,e]=(f+cond[ii,a])/(f.sum(-1,keepdims=True)+1)
        row=np.arange(n);rs[row,nom]=np.broadcast_to(eye,(n,3,4,4));scalar[row,nom]=0.
        phib=gate_features(ps,g,dsb);wb=self.bg(phib);pb=np.einsum('ne,neb->nb',wb,ps)
        distp=(rs*pb[:,None,None,:,None]).reshape(n*4,3,16);phir=gate_features(distp,np.repeat(g,4),dsr.reshape(n*4,4)).reshape(n,4,12);wr=self.rg(phir);r=np.einsum('nae,naebz->nabz',wr,rs)
        U=utility(g);sr=np.einsum('naebz,nbz->naeb',rs,U);ve=np.einsum('neb,naeb->nae',ps,sr);V=np.einsum('nb,nabz,nbz->na',pb,r,U);equal=np.einsum('nb,nabz,nbz->na',ps.mean(1),rs.mean(2),U)
        return dict(emb=z,ps=ps,rs=rs,cb=phib,cr=phir,wb=wb,wr=wr,pb=pb,r=r,sr=sr,ve=ve,v=V,equal=equal,net=ve[:,:,0],scalar=scalar)
    def observe_gates(self,cb,cr,wb,wr,ps,rs,b,z,nondefault):
        row=np.arange(len(b));weights=np.full(len(b),.5)
        self.bg.observe(cb,wb,ps[row,:,b],weights);m=nondefault
        self.rg.observe(cr[m],wr[m],rs[row,:,b,z][m],weights[m])
    def state(self):
        return dict(net=self.net.state_dict(),mem=self.mem,mean=self.mean,std=self.std,bw=self.bg.w,rw=self.rg.w,nb=self.bg.n,nr=self.rg.n)
    @classmethod
    def from_state(cls,s,cfg):
        obj=cls.__new__(cls);obj.mem=s['mem'];obj.cfg=cfg;obj.mean=s['mean'];obj.std=s['std'];obj.net=Net(len(obj.mean),cfg['hidden'],cfg['latent']);obj.net.load_state_dict(s['net']);obj.bg=Weight(cfg['gate_lr']);obj.rg=Weight(cfg['gate_lr']);obj.bg.w=s['bw'];obj.rg.w=s['rw'];obj.reindex();return obj
