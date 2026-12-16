"""Inference state for an open inquiry only; no world/generator/evaluation import."""
import numpy as np
from mechanism import FULL,PLAN,EXEC

class Inquiry:
    def __init__(self,agent,mode):
        self.l=l=agent.lang;self.mode=mode;self.support=agent.support
        self.inc=agent.prog[0]*l.size+agent.prog[1]
        old,_=agent.fit();self.old=old
        f=agent.facts[-1];now=l.all[l.values(f.x,f.scope,l.all)==f.residual()]
        old=np.setdiff1d(old,[self.inc]);now=np.setdiff1d(now,[self.inc])
        groups=[("incumbent",np.array([self.inc]))]
        if mode!="current":groups.append(("history",old))
        if mode!="history":groups.append(("current",np.setdiff1d(now,old) if mode!="current" else now))
        self.fresh=[];self.reopens=0;self.reset(groups)
    def reset(self,groups):
        groups=[(label,ids) for label,ids in groups if len(ids)]
        ll=[];ww=[];gg=[]
        for label,ids in groups:
            c=self.l.cost[ids];levels,count=np.unique(c,return_counts=True)
            mass=2.**(-levels.astype(float));mass/=mass.sum()
            w=(mass/count)[np.searchsorted(levels,c)]
            ll.append(ids);ww.append(w/len(groups));gg.extend([label]*len(ids))
        self.ids=np.concatenate(ll);self.weights=np.concatenate(ww);self.source=np.asarray(gg,object)
    def sources(self):
        return {label:float(self.weights[self.source==label].sum()) for label in ("incumbent","history","current","reopened")}
    def ask(self,u,ambient):
        coords=[(x,s) for x in self.support for s in (FULL,PLAN,EXEC)]
        scores=[]
        for x,s in coords:
            vals=self.l.values(x,s,self.ids)
            p=np.bincount(vals,weights=self.weights,minlength=5)
            scores.append(float(1.-p@p))
        scores=np.asarray(scores);mx=scores.max()
        if mx<1e-12:i=int(ambient)%len(coords)
        else:
            ii=np.flatnonzero(scores>1e-12 if self.mode=="contest_random" else scores>=mx-1e-12)
            i=int(ii[min(len(ii)-1,int(u*len(ii)))])
        x,s=coords[i];return x,s,float(max(0,scores[i])),float(max(0,mx))
    def learn_from(self,f):
        l=self.l;self.fresh.append(f)
        alive=l.values(f.x,f.scope,self.ids)==f.residual()
        # Does this new real result contradict all *original* history explanations
        # still consistent with earlier fresh interventions? Check before any reopen.
        if alive.any():
            self.ids=self.ids[alive];self.source=self.source[alive]
            self.weights=self.weights[alive];self.weights/=self.weights.sum();return False
        ids=l.all
        for t in reversed(self.fresh):
            trial=ids[l.values(t.x,t.scope,ids)==t.residual()]
            if not len(trial):break
            ids=trial
        self.reopens+=1;self.reset([("reopened",ids)]);return True
    def nominate(self,u):
        w=self.weights.max();ix=np.flatnonzero(self.weights>=w*(1.-1e-12))
        j=int(ix[min(len(ix)-1,int(u*len(ix)))]);h=int(self.ids[j]);l=self.l
        return (int(l.left[h]),int(l.right[h])),str(self.source[j])
