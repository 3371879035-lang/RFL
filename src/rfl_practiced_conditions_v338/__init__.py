"""Falsifiable applicability conditions induced from real, opposite action effects."""
from itertools import combinations,product
from math import sqrt
from random import Random
import copy
import numpy as np
import torch
from rfl_path_feedback_v337 import Policy,Hazard,data,subset,combined,step

def sign(a,b):return int(a!=b and a&b==b)-int(a!=b and a&b==a)
def pick(sc):
    o,n,no=sc
    return max((1,0,2),key=lambda j:(-o-n,o-no,n+no)[j])
def norm(x,mu,sd):return np.tanh((np.asarray(x)-mu)/sd)
class Reader:
    def __init__(self,net):
        self.net=net;self.cache={}
    def predict(self,rows):
        ks=[(tuple(q['x']),tuple(q['actions'])) for q in rows];missing=list(dict.fromkeys(k for k in ks if k not in self.cache))
        with torch.no_grad():
            for s in range(0,len(missing),128):
                hh=missing[s:s+128];x=torch.tensor([k[0] for k in hh],dtype=torch.float32);a=torch.tensor([k[1] for k in hh],dtype=torch.long)
                pi,tm=self.net(x,a);ss=self.net.margins(x,pi,tm).tolist()
                for k,d in zip(hh,ss):self.cache[k]=(pick(d),d)
        return [self.cache[k] for k in ks]
    def choose(self,x,actions,binary=False):return self.predict([dict(x=x,actions=actions)])[0]
class Plan:
    def __init__(self,readers,mu,sd,base='old_end',rules=()):
        self.readers=readers;self.mu=mu;self.sd=sd;self.base=base;self.rules=tuple(rules)
    def obj(self):return dict(base=self.base,rules=[q['id'] for q in self.rules])
    def plus(self,q):return Plan(self.readers,self.mu,self.sd,self.base,self.rules+(q,))
    def choose(self,x,actions,binary=False):
        j,sc=self.readers[self.base].choose(x,actions);start=j;fired=[];z=norm(x,self.mu,self.sd)
        for q in self.rules:
            if actions[j]==q['src'] and q['dst'] in actions and z@q['w']>=q['cut']:
                j=actions.index(q['dst']);fired.append(q['id'])
        return j,dict(base=self.base,neural_pick=start,neural_margins=sc,fired=fired)
    def batch(self,rows):
        pred=self.readers[self.base].predict(rows);a=np.array([q['actions'] for q in rows]);ix=np.arange(len(a))
        current=a[ix,[v[0] for v in pred]].copy();z=norm([q['x'] for q in rows],self.mu,self.sd)
        for h in self.rules:
            yes=(current==h['src'])&(a==h['dst']).any(1)&(z@h['w']>=h['cut']);current[yes]=h['dst']
        return current
def propose(rows,parent,ident):
    # All actual observations, including null effects and harms, score a proposed switch.
    n=len(rows);x=norm([r['x'] for r in rows],parent.mu,parent.sd);a=np.array([r['actions'] for r in rows])
    y=np.full((n,4),-1,int)
    for l,r in enumerate(rows):
        for ac,t in zip(r['actions'],r['ys']):
            if t is not None:y[l,ac]=t
    curr=parent.batch(rows);pool=[];counts=dict(ordered_directions=0,witness_pairs=0,tested=0)
    for lo,hi in combinations(range(4),2):
        ob=(y[:,lo]>=0)&(y[:,hi]>=0);ix=np.flatnonzero(ob);effect=np.zeros(n,int)
        effect[ix]=[sign(q,w) for q,w in zip(y[ix,hi],y[ix,lo])]
        pos=np.where(effect>0)[0];neg=np.where(effect<0)[0]
        if not len(pos) or not len(neg):continue
        aa=x[pos];bb=x[neg];dd=np.maximum((aa*aa).sum(1)[:,None]+(bb*bb).sum(1)-2*aa@bb.T,0.)
        # Every informative history has a nearest opposite witness; remove duplicate pairs.
        matched=sorted(set(zip(pos.tolist(),neg[dd.argmin(1)].tolist()))|set(zip(pos[dd.argmin(0)].tolist(),neg.tolist())))
        u,v=np.asarray(matched).T;D=x[u]-x[v];dist=(D*D).sum(1);counts['witness_pairs']+=len(u)
        axis=np.linalg.solve(np.eye(x.shape[1])+D.T@D,D.sum(0));axis=axis/max(np.linalg.norm(axis),1.e-12)
        mat=np.vstack((np.eye(x.shape[1]),axis));g=x@mat.T
        for src,dst,sgn in ((lo,hi,1),(hi,lo,-1)):
            positive,negative=(u,v) if sgn==1 else (v,u)
            can=ob&(curr==src)
            if not np.any(can):continue
            counts['ordered_directions']+=1;best=None
            for col in range(mat.shape[0]):
                for direction in (1,-1):
                    vals=direction*g[:,col];front=vals[positive];back=vals[negative];visible=front>back+1.e-9
                    if not visible.any():continue
                    mids=((front+back)*.5)[visible]
                    for cut in np.unique(np.quantile(mids,[.25,.5,.75])):
                        span=(front>=cut)&(back<cut)
                        if not span.any():continue
                        on=can&(vals>=cut);pop=int(on.sum())
                        if not pop:continue
                        counts['tested']+=1;dy=sgn*effect[on];net=int(dy.sum());score=net/sqrt(pop+1)
                        if best is not None and score<=best['discovery_score']:continue
                        widx=int(np.argmin(np.where(span,dist,np.inf)))
                        best=dict(src=src,dst=dst,w=(direction*mat[col]).tolist(),cut=float(cut),axis=int(col),direction=direction,
                                  witness_for=rows[positive[widx]]['id'],witness_against=rows[negative[widx]]['id'],witness_distance=float(sqrt(dist[widx]/x.shape[1])),
                                  discovery_score=score,eligible_measured=int(can.sum()),historical_switch=pop,gain=int((dy>0).sum()),loss=int((dy<0).sum()))
            if best is not None:pool.append(best)
    pool.sort(key=lambda q:-q['discovery_score']);out=pool[:2]
    for j,h in enumerate(out):h['id']=ident+':'+str(j)
    return out,counts
def weights(num,ss):
    t=np.r_[0.,num]/sqrt(1.+ss);v=np.exp(t-t.max());return v/v.sum()
def slices(eligible,k,seed,quota):
    shuffled=list(eligible);rng=Random(seed*733+k);rng.shuffle(shuffled)
    n=min(quota,len(shuffled))
    return [] if not n else [(shuffled[j::n],rng.random()) for j in range(n)]
def buy(groups,choices,w,directed):
    out=[];pr={};pp={}
    for cell,u in groups:
        dis=[]
        for r in cell:
            mass=np.bincount(choices[r],weights=w,minlength=3);dis.append(max(0.,1-float(mass@mass)))
        if not directed or sum(dis)<1.e-12:prob=np.full(len(cell),1/len(cell))
        else:prob=.5/len(cell)+.5*np.asarray(dis)/sum(dis)
        j=min(int(np.searchsorted(np.cumsum(prob),u,side='right')),len(cell)-1)
        rr=cell[j];out.append(rr);pr[rr]=float(prob[j]);pp.update(zip(cell,prob.tolist()))
    return out,pr,pp
def partial_data(rows):
    # Embedding sees the three nominated actions; a root with only K observed labels only K.
    copied=[dict(x=q['x'],actions=q['actions'],ys=[0 if v is None else v for v in q['ys']]) for q in rows]
    ds=list(data(copied,'end'))
    for i,q in enumerate(rows):
        for j,v in enumerate(q['ys']):
            if v is None:ds[4][i,j]=False
    return tuple(ds)
def train_cycle(net,opt,oldpack,rows,seed):
    ds=partial_data(rows);gen=np.random.default_rng(seed);loss=[]
    for _ in range(72):
        a=gen.integers(len(oldpack[0]),size=16);b=gen.integers(len(rows),size=16)
        loss.append(step(net,opt,combined(subset(oldpack,a),subset(ds,b))))
    return dict(n=len(rows),steps=len(loss),mean_loss=float(np.mean(loss)),last=loss[-1])
