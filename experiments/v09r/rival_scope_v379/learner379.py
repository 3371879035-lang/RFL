"""Induce public-state conditions from observed consequences and choose experiments that separate explanations."""
import numpy as np

class Tree:
    def __init__(self,nodes=None):self.nodes=nodes or []
    @classmethod
    def fit(cls,X,Y,W,base):
        if not len(X):return cls()
        n,p=X.shape;res=Y-base;W=W/W.mean();minimum=max(8,int(np.sqrt(n)));cuts=[]
        for col in X.T:
            vals=np.unique(col)
            if len(vals)<=9:edge=(vals[1:]+vals[:-1])/2
            else:edge=np.unique(np.quantile(col,np.arange(1,8)/8))
            cuts.append(edge)
        bins=np.column_stack([np.searchsorted(c,X[:,i],side='left') for i,c in enumerate(cuts)])
        bins+=np.arange(p)*9
        nodes=[]
        def grow(idx):
            w=W[idx];mass=w.sum();neff=mass*mass/(w@w);resid=(w@res[idx])/mass*neff/(neff+4.)
            nd=len(nodes);node=dict(mean=resid.tolist(),n=len(idx),neff=float(neff));nodes.append(node)
            if len(idx)<2*minimum:return nd
            flat=bins[idx].ravel();sz=p*9
            def cum(ww=None):return np.bincount(flat,weights=ww,minlength=sz).reshape(p,9).cumsum(1)[:,:-1]
            ni=cum();good=(ni>=minimum)&(len(idx)-ni>=minimum)
            if not good.any():return nd
            ww=np.repeat(w,p);ml=cum(ww);mr=mass-ml;den=np.maximum(ml*mr,1e-12);gain=np.zeros_like(ml)
            for k in range(res.shape[1]):
                rr=res[idx,k];tot=w@rr;ll=cum(np.repeat(w*rr,p))
                gain+=(ll*mass-ml*tot)**2/(den*mass)*(0.25 if res.shape[1]>1 and k==0 else 1.)
            gain[~good]=-np.inf;j,z=np.unravel_index(np.argmax(gain),gain.shape)
            if gain[j,z]<=1e-12:return nd
            thr=float(cuts[j][z]);left=X[idx,j]<=thr
            node.update(feature=int(j),cut=thr,left=grow(idx[left]),right=grow(idx[~left]))
            return nd
        grow(np.arange(n));return cls(nodes)
    def predict(self,x,dim):
        out=np.zeros((len(x),dim));leaf=np.full(len(x),-1,int)
        if not self.nodes:return out,leaf
        def walk(n,idx):
            if not len(idx):return
            t=self.nodes[n]
            if 'feature' not in t:out[idx]=t['mean'];leaf[idx]=n;return
            z=x[idx,t['feature']]<=t['cut'];walk(t['left'],idx[z]);walk(t['right'],idx[~z])
        walk(0,np.arange(len(x)));return out,leaf

class Moderator:
    def __init__(self):self.x=[];self.y=[];self.tree=Tree();self.avg=.5
    def add(self,x,failed):
        self.x.append(x);self.y.append(failed.astype(float))
    def fit(self):
        x=np.vstack(self.x);y=np.concatenate(self.y)[:,None];self.avg=float(y.mean());self.tree=Tree.fit(x,y,np.ones(len(x)),np.full_like(y,self.avg))
    def predict(self,x):
        v,leaf=self.tree.predict(x,1);return (self.avg+v[:,0]).clip(0,1),leaf

EX=('direct','failed','not_failed');AR=('ordinary','failure_uniform','failure_duel')
class Evidence:
    def __init__(self):
        self.parts={e:[] for e in EX};self.trees={e:Tree() for e in EX}
        self.A=np.eye(4)*2.;self.cross=np.zeros(4);self.beta=np.zeros(4)
    def add(self,x,y,base,f,w,prospective):
        for e,ix in [('direct',np.ones(len(f),bool) if prospective else np.zeros(len(f),bool)),('failed',f),('not_failed',~f)]:
            if ix.any():self.parts[e].append((x[ix],y[ix],w[ix],base[ix]))
    def refit(self):
        for e in EX:
            ls=self.parts[e]
            if ls:self.trees[e]=Tree.fit(*(np.concatenate(v) for v in zip(*ls)))
    def gate(self,P,h):
        d=P['mix'][:,:,0]-P['direct'][:,:,0]
        return np.stack((np.ones_like(d),np.broadcast_to(2*h[:,None]-1,d.shape),np.clip(abs(d),0,2),np.sign(d)*np.minimum(abs(P['direct'][:,:,0]),1)),axis=-1)
    def predict(self,x,base,h,old=None):
        trees,beta=old if old is not None else (self.trees,self.beta);n=len(x);flat=x.reshape(-1,x.shape[-1]);p={}
        for e in EX:
            v,idx=trees[e].predict(flat,3);p[e]=np.clip(base+v.reshape(n,2,3),[-2,-1,-1],[2,1,1]);p[e+'_leaf']=idx.reshape(n,2)
        p['mix']=h[:,None,None]*p['failed']+(1-h[:,None,None])*p['not_failed']
        u=self.gate(p,h);alpha=np.clip(.5+u@beta,0,1);p['alpha']=alpha
        p['joined']=p['direct']+alpha[:,:,None]*(p['mix']-p['direct']);return p
    def learn_gate(self,P,h,sel,r,y,w):
        if not len(sel):return
        dr=P['direct'][sel,r,0];mi=P['mix'][sel,r,0];v=self.gate(P,h)[sel,r]*(mi-dr)[:,None];target=y[:,0]-(mi+dr)/2
        self.A+=v.T@(w[:,None]*v);self.cross+=v.T@(w*target);self.beta=np.linalg.solve(self.A,self.cross)
    def old(self):return self.trees.copy(),self.beta.copy()
def decide(pred,rivals,parent):
    s=pred[:,:,0];ii=np.arange(len(s));j=s.argmax(1)
    return np.where(s[ii,j]>0,rivals[ii,j],parent).astype(int)
def dispute(P):
    a=P['direct'][:,:,0];b=P['mix'][:,:,0]
    return np.abs((a-np.maximum(0,a[:,::-1]))-(b-np.maximum(0,b[:,::-1])))
def trial_tickets(P,perm,coins,uniform,m,active):
    n=len(perm);sg=[];rk=[];pr=[];block=[];score=dispute(P)
    if m:
        for j,ix in enumerate(np.array_split(perm,m)):
            N=2*len(ix);flat=int(uniform[j]*N);best=int(np.argmax(score[ix]));choice=best if active and coins[j]>=.5 else flat
            sg.append(ix[choice//2]);rk.append(choice%2);pr.append((.5/N+.5*(choice==best)) if active else 1/N);block.append(len(ix))
    return np.array(sg,int),np.array(rk,int),np.array(pr,float),np.array(block,int)
