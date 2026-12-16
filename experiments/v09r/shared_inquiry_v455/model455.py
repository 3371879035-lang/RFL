"""Forecast observable receipts and learn paired action advantages with one shared bank of real steps."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;PREV=HERE.parent/'earned_challenge_v454';sys.path.insert(0,str(PREV))
import model454 as prev
from model454 import p,w,m,np,torch,nn,tf,Counter
K=3; D=3; T=6; S=25; MD=52; SEED=4551210
ARMS=['self','ordinary','verify_only','no_history','probe_unread','same_dossier','delayed_read','delayed_unread','v454_once','v451_once','ordinary_fit']
BUDGETS=[378,504,630]
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.hs=prev.block(252,32);self.xs=prev.block(prev.X,24);self.item=prev.block(56,32)
        self.q=nn.Linear(32,24);self.key=nn.Linear(32,24);self.v=prev.block(32+MD,32);self.context=nn.Parameter(torch.zeros(2))
        self.mix=prev.block(32+32+MD+8,56);self.sign=nn.Linear(56,S);self.im=nn.Linear(56,5);self.act=nn.Linear(56,2*5)
        with torch.no_grad():
            for layer,repeat in [(self.im,1),(self.act,2)]:
                layer.weight.mul_(.12);layer.bias.copy_(tf([2,-1.5,-1.5,-3.5,-3.5]*repeat))
    def encode(self,h,x):
        h=self.hs(h)[:,:,None,:].expand(-1,-1,K,-1)
        return self.item(torch.cat([h,self.xs(x)],-1))
    def see(self,emb,cur,mem,attr):
        n=len(cur);ii=torch.arange(n);cur=torch.as_tensor(cur,dtype=torch.long)
        q=emb[ii,cur];e=emb.reshape(n,D*K,-1);ledger=tf(np.log1p(mem));L=ledger.reshape(n,D*K,MD)
        z=self.q(q)@self.key(e).transpose(1,2)/(24**.5)
        same=(torch.arange(D*K)[None,:]//K==cur[:,None])[:,None,:]
        ident=same&(torch.arange(D*K)[None,None,:]%K==torch.arange(K)[None,:,None])
        z=(z+self.context[0]*same+self.context[1]*ident).masked_fill((L.sum(-1)==0)[:,None,:],-1e8)
        wt=torch.cat([z,torch.zeros((n,K,1))],-1).softmax(-1)[:,:,:-1]
        hist=wt@self.v(torch.cat([e,L],-1))
        h=self.mix(torch.cat([q,hist,ledger[ii,cur],tf(attr)[:,None,:].expand(-1,K,-1)],-1))
        return self.act(h).reshape(n,K,2,5),self.sign(h),self.im(h)
def value(logits):
    pr=logits[...,:3].softmax(-1);mag=4*logits[...,3:].sigmoid()
    return pr[...,1]*mag[...,0]-pr[...,2]*mag[...,1]
def signed_loss(logits,y):
    y=tf(y);cat=torch.where(y>0,1,torch.where(y<0,2,0)).long()
    ls=-logits[...,:3].log_softmax(-1).gather(-1,cat[...,None]).squeeze(-1)
    mag=logits[...,3:].gather(-1,(cat-1).clamp_min(0)[...,None]).squeeze(-1)
    return ls+(cat!=0)*nn.functional.binary_cross_entropy_with_logits(mag,y.abs()/4,reduction='none')
class Env:
    def __init__(self,data,ix,budget,arms=None,live=None,log=None):
        self.z=data;self.i=np.array(ix);n=len(ix);self.u=np.arange(n);self.B=np.asarray(budget,'i4');self.b=self.B-data['spent'][self.i].sum(1)
        self.arm=np.array(arms) if arms is not None else np.full(n,-1,'i2') # negative denotes training
        self.live=live;self.log=log;self.mem=np.zeros((n,D,K,MD),'f4');self.curmem=self.mem.copy()
        self.ad=np.full((n,D),-1,'i2');self.pend=np.zeros(n,bool);self.order=data['order'][self.i];self.deps=np.full((n,T),-1,'i2')
        self.cost=np.zeros((n,T),'i2');self.track=np.full((n,T,2),-1,'i2');self.obs=np.full((n,T),-1,'i2');self.gs=np.zeros((n,T),'i2')
        self.sec=np.full((n,2),-1,'i2');self.diag=np.zeros((n,T,2,4),'i2')-1
        self.probs=np.zeros((n,T,K,S),'f4');self.predr=np.zeros((n,T,K,2),'f4')
    def expand(self,repeat):
        e=object.__new__(Env)
        for k,v in self.__dict__.items():
            if isinstance(v,np.ndarray) and k!='u':setattr(e,k,np.repeat(v,repeat,axis=0))
            else:setattr(e,k,v)
        e.u=np.arange(len(e.i));return e
    def state(self,tick):
        t,post=divmod(tick,2);cur=self.order[:,t];n=len(cur);idx=self.u;curdone=self.ad[idx,cur]>=0
        if not post:
            self.curmem.fill(0);self.pend[:]=False
            if t>=3:
                j=np.flatnonzero((self.arm==6)&(cur==0)&(self.sec[:,1]>=0))
                self.mem[j,0,self.sec[j,0],self.sec[j,1]]+=1
                self.sec[j,1]=-1
        mem=self.mem.copy();j=self.arm==3;mem[j]=self.curmem[j]
        j=np.flatnonzero(self.arm==5)
        if len(j):mem[j]*=(np.arange(D)[None,:]==cur[j,None])[:,:,None,None]
        attr=np.stack([self.b/630,self.B/630,np.full(n,(T-t)/T),np.full(n,t>=3),np.full(n,post),np.sum(self.ad>=0,1)/D,curdone,np.full(n,t/5)],1).astype('f4')
        active=~curdone&((self.pend) if post else True)
        can=np.ones((n,1+2*K),bool);can[:,1:K+1]=(active&(self.b>=168))[:,None]
        can[:,K+1:]=(active&(self.b>=42)&(not post))[:,None]
        # At the last appointment an enquiry still requires a real fee, even when it cannot lead to deployment.
        can[np.isin(self.arm,[1,10]),K+2:]=False;can[self.arm==2,K+1:]=False
        return cur,mem,attr,can
    def get(self,typ,rows,cur,visit,act):
        if self.live is not None:
            return self.live.get(typ,cur,visit,act)
        return tuple(self.z[k][self.i[rows],cur,visit,act] for k in (('ss','sc') if typ=='probe' else ('vs','vc')))
    def advance(self,tick,action,can):
        t,post=divmod(tick,2);cur=self.order[:,t];n=len(cur);visit=int(t>=3);act=action.astype(int);assert np.all(can[self.u,act])
        before=self.b.copy();self.track[:,t,post]=act
        for typ,rows in [('probe',np.flatnonzero(act>K)),('verify',np.flatnonzero((act>0)&(act<=K)))]:
            if not len(rows):continue
            c=cur[rows];a=(act[rows]-1)%K
            if self.log:self.log('purchase',[tick,typ,rows,c,a,self.b[rows]])
            sym,fee=self.get(typ,rows,c,visit,a)
            if typ=='probe':
                self.b[rows]-=fee;self.pend[rows]=True;self.obs[rows,t]=sym
                hidden=(self.arm[rows]==4)|((t==0)&np.isin(self.arm[rows],[6,7]))
                for mm in (self.mem,self.curmem):
                    mm[rows,c,a,50]+=1
                    j=~hidden;mm[rows[j],c[j],a[j],sym[j]]+=1
                keep=(t==0)&(self.arm[rows]==6)
                self.sec[rows[keep],0]=a[keep];self.sec[rows[keep],1]=sym[keep]
            else:
                self.b[rows]-=fee.sum(1);sg=(sym%5-2).sum(1)
                for mm in (self.mem,self.curmem):
                    mm[rows,c,a,51]+=1
                    for j in range(4):mm[rows,c,a,S+sym[:,j]]+=1
                self.ad[rows[sg>0],c[sg>0]]=a[sg>0];self.gs[rows,t]=sg
            if self.log:self.log('observed',[tick,typ,rows,sym,fee,self.b[rows]])
        assert np.all(self.b>=0)
        if post:
            self.deps[:,t]=self.ad[self.u,cur];self.cost[:,t]=self.B-self.b
        return before-self.b
    def outcomes(self):
        dep=self.deps;N=len(dep);y=np.zeros((N,T),'f4')
        for t in range(T):
            j=np.flatnonzero(dep[:,t]>=0);c=self.order[j,t]
            if len(j):y[j,t]=self.z['yy'][self.i[j],c,int(t>=3),dep[j,t],:].mean(-1)
        return y
def scores(net,emb,st):
    cur,mem,att,can=st;act,sy,im=net.see(emb,cur,mem,att);v=value(act).detach().numpy()
    v=np.column_stack([np.zeros(len(can)),v[:,:,0],v[:,:,1]])
    return np.where(can,v,-1e10),sy,im,act
def policy(v,can,rng,eps):
    out=v.argmax(1)
    if eps and rng is not None:
        j=np.flatnonzero(rng.random(len(out))<eps)
        if len(j):out[j]=np.where(can[j],rng.random((len(j),can.shape[1])),-1).argmax(1)
    return out
def save(f,net,step):prev.save(f,net,step)
def load(f):return prev.load(f,Net)
