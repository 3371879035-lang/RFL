"""Pay to distinguish an unresolved conditional action claim; only measured outcomes are evidence."""
from itertools import combinations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rfl_practiced_conditions_v338 import norm,sign
PAIRS=list(combinations(range(4),2))
ROLES=list(combinations(range(3),2))
def outcome(dst,src):
    s=sign(dst,src)
    return 2 if s>0 else 3 if s<0 else int(dst!=src) # equal, trade, dst strict, src strict
def encode(rows,mu,sd,labels=False):
    a=np.array([q['actions'] for q in rows]);z=norm([q['x'] for q in rows],mu,sd);xs=[];ps=[];ys=[]
    for j,k in ROLES:
        low=np.minimum(a[:,j],a[:,k]);high=np.maximum(a[:,j],a[:,k])
        ix=np.array([PAIRS.index((u,v)) for u,v in zip(low,high)])
        lo=np.where(a[:,j]==low,j,k);hi=j+k-lo
        xs.append(np.c_[z,np.eye(6)[ix],np.eye(3)[lo],np.eye(3)[hi],np.eye(4)[a[:,3-j-k]]])
        ps.append(ix)
        if labels:ys.append([outcome(q['ys'][h],q['ys'][l]) for q,h,l in zip(rows,hi,lo)])
    return np.stack(xs,1).astype('f'),np.stack(ps,1),np.array(ys,dtype=int).T
class Forecaster:
    def __init__(self,mu,sd,seed):
        self.mu,self.sd=mu,sd;self.rng=np.random.default_rng(seed);torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(len(mu)+16,32),nn.Tanh(),nn.Linear(32,4));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=.002,weight_decay=.0001)
        self.count=np.zeros((6,4),int);self.ids=set();self.X=self.p=self.y=None
    def add(self,rs):
        rs=[r for r in rs if all(y is not None for y in r['ys'])]
        if not rs:return
        ids=[r['id'] for r in rs];assert len(set(ids))==len(ids) and not self.ids.intersection(ids);self.ids.update(ids)
        x,p,y=encode(rs,self.mu,self.sd,True);np.add.at(self.count,(p.ravel(),y.ravel()),1)
        if self.X is None:self.X,self.p,self.y=x,p,y
        else:self.X=np.concatenate([self.X,x]);self.p=np.concatenate([self.p,p]);self.y=np.concatenate([self.y,y])
    def avg(self):return (1+self.count)/(4+self.count.sum(1,keepdims=True))
    def train(self,n):
        prior=torch.tensor(np.log(self.avg()),dtype=torch.float32);loss=[]
        for _ in range(n):
            i=self.rng.integers(len(self.y),size=32);y=torch.from_numpy(self.y[i]);logits=self.net(torch.from_numpy(self.X[i]))+prior[self.p[i]]
            l=F.cross_entropy(logits.reshape(-1,4),y.flatten());self.opt.zero_grad(set_to_none=True);l.backward();self.opt.step();loss.append(float(l.detach()))
        return float(np.mean(loss))
    def forecast(self,rs):
        x,p,_=encode(rs,self.mu,self.sd);flat=self.avg()[p]
        with torch.no_grad():context=(self.net(torch.from_numpy(x))+torch.from_numpy(np.log(flat)).float()).softmax(-1).numpy()
        return p,flat,context
def register(nodes,hs,born):
    key=lambda q:(q['src'],q['dst'],q['cut'],tuple(q['w']))
    seen={key(q):i for i,q in enumerate(nodes)};out=[]
    for h in hs:
        k=key(h)
        if k not in seen:seen[k]=len(nodes);nodes.append(dict(h,born=born))
        out.append(seen[k])
    return list(dict.fromkeys(out))
def row_arrays(rows,base):
    a=np.asarray([q['actions'] for q in rows]);z=norm([q['x'] for q in rows],base.mu,base.sd);b=base.batch(rows)
    return a,z,b
class Ledger:
    def __init__(self,nodes,base):
        self.nodes,self.base=nodes,base;shape=(len(nodes),2,4)
        self.n=np.zeros(shape,int);self.w=np.zeros(shape);self.w2=np.zeros(shape);self.cover=np.zeros(len(nodes),int)
    def domain(self,rows):
        a,z,b=row_arrays(rows,self.base); masks=[]
        for h in self.nodes:masks.append(((b==h['src'])&(a==h['dst']).any(1),(z@h['w']>=h['cut']).astype(int)))
        return masks
    def add(self,rows):
        rows=[q for q in rows if q.get('stamp',0)>0 and all(y is not None for y in q['ys'])]
        if not rows:return
        y=np.full((len(rows),4),-1);a=np.array([q['actions'] for q in rows]);y[np.arange(len(y))[:,None],a]=[q['ys'] for q in rows]
        born=np.array([q['stamp'] for q in rows]);wt=1/np.array([q['p'] for q in rows])
        for j,(h,(on,side)) in enumerate(zip(self.nodes,self.domain(rows))):
            ix=np.where(on&(born>=h['born']))[0]
            if not len(ix):continue
            cls=np.array([outcome(d,s) for d,s in zip(y[ix,h['dst']],y[ix,h['src']])]);key=side[ix],cls
            for v,val in ((self.n,1),(self.w,wt[ix]),(self.w2,wt[ix]**2)):np.add.at(v[j],key,val)
    def red(self):
        ws=self.w[:,:,2:].sum(2);ss=self.w2[:,:,2:].sum(2);n=ws**2/np.where(ss>0,ss,1.);up=self.w[:,:,2]/np.where(ws>0,ws,1)
        mu=(1+n*up)/(2+n);return mu*(1-mu)/(3+n)**2
    def quote(self,sites,fore,exposure):
        rs=list(sites.values());out={}
        if not rs:return out
        p,flat,context=fore.forecast(rs);best=np.full(len(rs),-1.);ids=np.full(len(rs),-1);sides=np.zeros(len(rs),int);red=self.red()
        for j,(on,side) in enumerate(self.domain(rs)):
            if exposure:self.cover[j]+=np.count_nonzero(on&(side==1))
            keep=on&(red[j,side]>best);best[keep]=red[j,side[keep]];ids[keep]=j;sides[keep]=side[keep]
        for i,r in enumerate(sites):
            j=ids[i]
            if j<0:out[r]=None;continue
            h=self.nodes[j];pair=sorted((h['src'],h['dst']));l=int(np.flatnonzero(p[i]==PAIRS.index(tuple(pair)))[0]);a,b=ROLES[l]
            out[r]=dict(h=h['id'],side=int(sides[i]),pair=pair,roles=[a,b],red=float(best[i]),flat=float(flat[i,l,2:].sum()),context=float(context[i,l,2:].sum()))
        return out
    def nominate(self,indices,den):
        red=self.red();rr=[];sc=[]
        for j in indices:
            w=self.w[j,1];ww=w.sum();ss=self.w2[j,1].sum();n=ww**2/ss if ss else 0;cov=self.cover[j]/den
            score=(w[2]-w[3])/ww*n/(2+n)*cov if ww else 0.;s=(float(score),float(red[j,1]*cov),self.nodes[j]['discovery_score'])
            rr.append(dict(h=self.nodes[j]['id'],coverage=int(self.cover[j]),counts=self.n[j].tolist(),w=self.w[j].tolist(),w2=self.w2[j].tolist(),rank=list(s)));sc.append(s)
        j=indices[max(range(len(indices)),key=lambda i:sc[i])] if indices else None
        return j,rr
def allocation(cells,quotes,method):
    probs={};picks=[]
    for cell,u in cells:
        sc=np.asarray([q['red']*q[method] if (q:=quotes[r]) is not None else 0. for r in cell])
        p=.5/len(cell)+.5*sc/sc.sum() if sc.sum()>0 else np.full(len(cell),1/len(cell))
        idx=min(len(p)-1,int(np.searchsorted(p.cumsum(),u,side='right')));picks.append(cell[idx]);probs.update(zip(cell,p.tolist()))
    return picks,probs
