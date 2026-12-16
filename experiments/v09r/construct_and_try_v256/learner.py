"""Handwritten conditional memory + executable program. No world, family, seed, or evaluator."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"evidence_to_revision_v255"))
from mechanism import Language,FULL,PLAN,EXEC
from program import BITS

@dataclass(frozen=True)
class Program:
    layers:tuple
    def commands(self,x):
        return (-self.layers[0][x]%5,-self.layers[1][x]%5)

class EvidenceNet(nn.Module):
    def __init__(self):
        super().__init__()
        lang=Language()
        self.old=lang.net
        self.register_buffer("public",torch.from_numpy(BITS).double())
        self.register_buffer("features",self.old.encoder(self.public)[:,1:5].clone())
        self.table=np.asarray(lang.tab).T.copy()
        self.cost=np.array([0]+[len(sh)+1 for sh in lang.shape for _ in range(4)])
        self.requires_grad_(False);self.eval()
    def forward(self,mask,representatives,values,incumbent,contested):
        u=self.features;g=torch.tensor([(mask>>i)&1 for i in range(u.shape[1])],dtype=u.dtype)
        rows=u[representatives]
        match=torch.relu(1.-((u[:,None,:]-rows[None,:,:]).abs()*g).sum(dim=-1))
        out=torch.where(match.sum(1)>0,match@torch.as_tensor(values,dtype=u.dtype),incumbent)
        if contested:out[contested]=incumbent[contested]
        return out

def refine_masks(cells):
    """Counterexample pairs generate new sets; there is no list of cause masks here."""
    sets=(0,);trace=[];done=set()
    items=sorted(cells.items(),key=lambda kv:kv[1][1])
    for i,(x,(v,e)) in enumerate(items):
        for y,(w,f) in items[:i]:
            if v==w:continue
            diff=x^y  # bit positions where the two real inputs differ, not an outcome rule
            if diff in done:continue
            done.add(diff);pool=set()
            for s in sets:
                if s&diff:pool.add(s);continue
                left=diff
                while left:
                    bit=left&-left;pool.add(s|bit);left-=bit
            nxt=[]
            for s in sorted(pool,key=lambda k:(k.bit_count(),k)):
                if not any((q&s)==q for q in nxt):nxt.append(s)
            if tuple(nxt)!=sets:
                trace.append([f,e,diff,list(sets),nxt]);sets=tuple(nxt)
    return sets,trace

class Space:
    def __init__(self,mode,kernel,cells,conflicted):
        self.cells=cells;self.block=sorted(conflicted);self.trace=[]
        xs=list(cells);vals=np.asarray([cells[x][0] for x in xs],np.int16)
        err=(kernel.table[:,xs]!=vals[None,:]).sum(1);self.m=int(err.min())
        ii=np.flatnonzero(err==self.m);ii=ii[kernel.cost[ii]==kernel.cost[ii].min()]
        self.oldcodes=tuple(map(int,ii));self.oldpred=kernel.table[ii,:].copy()
        self.oldpred[:,self.block]=-1
        if mode=="closed" or self.m<2:
            self.kind="old";self.codes=self.oldcodes;self.pred=self.oldpred;return
        if mode=="exact":self.codes=((1<<kernel.features.shape[1])-1,);self.kind="exact"
        else:self.codes,self.trace=refine_masks(cells);self.kind="built"
        self.pred=np.full((len(self.codes),len(BITS)),-1,dtype=np.int8)
        for i,m in enumerate(self.codes):
            seen={x&m:v for x,(v,e) in cells.items()}
            self.pred[i]=[seen.get(x&m,-1) for x in range(len(BITS))]
        self.pred[:,self.block]=-1
    def pick(self,u):
        ix=list(range(len(self.codes)))
        if self.kind=="built":
            mn=min(s.bit_count() for s in self.codes);ix=[i for i in ix if self.codes[i].bit_count()==mn]
        return ix[int(u*len(ix))]
    def compile(self,k,prev,u):
        ix=self.pick(u);h=self.codes[ix];desc=dict(kind=self.kind,code=h,old_min_distinct_misses=self.m,alternatives=list(self.codes),
            cells=[[x,r,e] for x,(r,e) in sorted(self.cells.items())],conflicts=self.block,witness_growth=self.trace)
        if self.kind=="old":out=np.where(self.pred[ix]>=0,self.pred[ix],prev);desc["rows"]=[]
        else:
            rows={}
            for x,(v,e) in sorted(self.cells.items(),key=lambda kv:kv[1][1]):rows.setdefault(x&h,(x,v,e))
            desc["rows"]=[[k,*row] for k,row in sorted(rows.items())]
            reps=[v[0] for v in rows.values()];vals=[v[1] for v in rows.values()]
            with torch.no_grad():out=k(h,reps,vals,torch.as_tensor(prev,dtype=torch.float64),self.block).numpy().astype(int)
            assert np.array_equal(out,np.where(self.pred[ix]>=0,self.pred[ix],prev))
        return tuple(map(int,out)),desc

class Learner:
    def __init__(self,k,support,mode,random_probe=False):
        self.k=k;self.mode=mode;self.support=tuple(support);self.random_probe=random_probe
        self.deployed=Program(((0,)*16,(0,)*16))
        self.obs=[[{} for _ in BITS] for _ in range(2)]
        self.count=np.zeros((2,len(BITS)),dtype=int);self.full=[set() for _ in BITS]
        self.cache=[None,None]
    def see(self,f):
        r=int(f.residual());x=f.x
        if f.scope==FULL:self.full[x].add(r);return
        j=f.scope-1;t=self.obs[j][x];self.count[j,x]+=1
        if r not in t:
            t[r]=f.event;self.cache[j]=None
    def space(self,j):
        s=self.cache[j]
        if s is None:
            obs=self.obs[j];cell={x:next(iter(z.items())) for x,z in enumerate(obs) if len(z)==1}
            s=self.cache[j]=Space(self.mode,self.k,cell,[x for x,z in enumerate(obs) if len(z)>1])
        return s
    def acquire(self,used,u,old=False):
        options=[];scores=[];visits=[]
        for j in (0,1):
            z=self.space(j);p=z.oldpred if old else z.pred
            # Uniform mass on unknown is for the cost of resolving an unobserved key only.
            dist=np.stack([(p==v).mean(axis=0) for v in range(5)])+(p<0).mean(axis=0)[None,:]/5.
            info=1.-(dist**2).sum(axis=0)
            for x in self.support:
                if (j,x) in used:continue
                options.append((j,x));scores.append(round(float(info[x]),10));visits.append(int(self.count[j,x]))
        mx=max(scores)
        if self.random_probe and not old and mx>0:
            inds=[i for i,s in enumerate(scores) if s>0]
        else:
            inds=[i for i,s in enumerate(scores) if s==mx]
            few=min(visits[i] for i in inds);inds=[i for i in inds if visits[i]==few]
        ix=inds[int(u*len(inds))];return options[ix],scores[ix]
    def predict(self,j,x):
        s=self.space(j);return dict(kind=s.kind,m=s.m,codes=list(s.codes),residual=[int(v) for v in s.pred[:,x]])
    def nominate(self,u):
        layers=[];descs=[]
        for j in (0,1):
            layer,desc=self.space(j).compile(self.k,self.deployed.layers[j],u[j])
            layers.append(layer);descs.append(desc)
        return Program(tuple(layers)),descs
    def whole_panel(self,prev,q,local,priority):
        """Only public observations; prioritize a changed historical success, then a repair witness."""
        risk={};fix={};changed={}
        for x in priority:
            ai=prev.commands(x);bi=q.commands(x);changed[x]=sum(a!=b for a,b in zip(ai,bi))
            rc=self.full[x]
            risk[x]=int(any((v+sum(ai))%5==0 and (v+sum(bi))%5!=0 for v in rc))
            fix[x]=int(any((v+sum(ai))%5!=0 and (v+sum(bi))%5==0 for v in rc))
            for j in (0,1):
                fix[x]+=int(any((v+ai[j])%5!=0 and (v+bi[j])%5==0 for v in self.obs[j][x]))
        left=list(priority);panel=[]
        for what in (risk,fix,changed):
            x=max(left,key=lambda v:(what[v],changed[v]>0,v not in local))
            panel.append(x);left.remove(x)
        return panel
def select_parts(prev,proposal,pairs):
    layers=[];notes=[]
    for j in (0,1):
        relevant=[(a,b) for a,b in pairs if a.scope==j+1 and prev.layers[j][a.x]!=proposal.layers[j][a.x]]
        yes=any(a.failed and not b.failed for a,b in relevant)
        no=any(b.failed for a,b in relevant)
        accept=yes and not no and proposal.layers[j]!=prev.layers[j];layers.append(proposal.layers[j] if accept else prev.layers[j])
        notes.append("unchanged" if proposal.layers[j]==prev.layers[j] else "supported" if accept else "contradicted" if no else "unwitnessed")
    layers=tuple(layers)
    return (prev if layers==prev.layers else proposal if layers==proposal.layers else Program(layers)),notes
def whole_verdict(prev,chosen,pairs):
    fixed=[a.event for a,b in pairs if a.failed and not b.failed];broke=[a.event for a,b in pairs if not a.failed and b.failed]
    reason="unchanged" if prev==chosen else "counterexample" if broke else "supported" if fixed else "unwitnessed"
    return reason,fixed,broke
