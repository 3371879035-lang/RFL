from pathlib import Path
import os,sys,json,gzip
for s in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[s]='1'
E=Path(__file__).resolve().parent;D=E.parent;sys.path.insert(0,str(D))
from learn384 import Tree,learn_tree,bins,prob,public,CATS,winner,expit
import numpy as np
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
P=35;V=D.parent/'receipt_timing_v383'/'run1'
def js(p):return json.loads(p.read_bytes())
def write(p,s):
    with p.open('x',encoding='utf8') as f:json.dump(s,f,ensure_ascii=False,indent=2)
def pack(p):
    with np.load(p) as f:return dict(f)
def prefix(path):
    # First two *completed* steps; nothing at t=2, t=3, or after. Signature for ground-truth extraction is one trajectory, not its terminal label.
    return np.array([[*a,d,e] for a,d,e in path[:2]],dtype=int).ravel()
def fields(H):
    h=H.reshape(-1,2,11);return np.c_[public(h[:,0,:10]),np.eye(4)[h[:,0,10]],public(h[:,1,:10]),np.eye(4)[h[:,1,10]]]
def first_view(X):return X[:,:P]
def gather(i,oldids):
    lookup={};wantids={k:set(v) for k,v in oldids.items()};base=V/str(i)
    for w in range(js(V/'train_end.json')['waves']):
        q=base/f'{w:03}_practice';rt=pack(q/'before.npz')['root'];sel=pack(q/'before_read.npz')['sel'];kr=defaultdict(list)
        with np.load(q/'t1_issued.npz') as e,np.load(q/'t2_before_execution.npz') as b:
            for k in ('U','T'):
                aa=e[k+'_early'];u=b[k+'_base_submit']
                for l in sel:
                    r=int(rt[l])
                    if r in wantids[k]:kr[int(l),int(aa[l]),int(u[l]),-1].append((k,r))
        with gzip.open(q/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                l,e,u,v,_,tr=json.loads(line);key=l,e,u,v
                if key in kr:
                    hv=prefix(tr)
                    for key2 in kr.pop(key):lookup[key2]=hv
        assert not kr
    return lookup
def selection(bank,g,rg,avoid=None):
    out=np.empty((len(g),22),int);bankH,bankG,bankID=bank
    for gr in (0,1):
        src=np.flatnonzero(bankG==gr);who=np.flatnonzero(g==gr);pos=rg.integers(0,len(src),len(who))
        if avoid is not None:pos=np.where(bankID[src[pos]]==avoid[who],(pos+1)%len(src),pos)
        out[who]=bankH[src[pos]]
    return out
class Forecast:
    def __init__(self,data=None):self.data=[] if data is None else data
    def fit(self,X,H,S,A,Y,F):
        bases=(X,np.c_[X,fields(H)],np.c_[X,fields(S)])
        for a in range(4):
            z=A==a;G=z&(F<2);E=z&(F>=2)&(F<4);W=z&(F==4);rr=[];arr=[]
            for xx in bases:
                tree=learn_tree(xx[G],Y[G]);idx=bins(tree,xx[E]);c=np.full((len(tree.nodes),3),.5);np.add.at(c,(idx,Y[E]+1),1)
                pos=bins(tree,xx[W]);e=prob(c)[pos,Y[W]+1];od=np.zeros(len(c)) if not arr else np.bincount(pos,weights=np.log(e/arr[0]),minlength=len(c))
                arr.append(e);rr.append(dict(nodes=tree.nodes,counts=c.tolist(),odds=od.tolist()))
            self.data.append(rr)
        return self
    def predict(self,X,H,S):
        bases=(X,np.c_[X,fields(H)],np.c_[X,fields(S)]);p=np.empty((len(X),4,3,3));wt=np.empty((len(X),4,3))
        for a,rr in enumerate(self.data):
            for v,(r,xx) in enumerate(zip(rr,bases)):
                leaf=bins(Tree(r['nodes']),xx);p[:,a,v]=prob(np.array(r['counts']))[leaf];wt[:,a,v]=expit(np.asarray(r['odds'])[leaf])
        return dict(current=p[:,:,0],past=p[:,:,1],mix=(1-wt[:,:,1,None])*p[:,:,0]+wt[:,:,1,None]*p[:,:,1],placebo=(1-wt[:,:,2,None])*p[:,:,0]+wt[:,:,2,None]*p[:,:,2]),wt
def fit_one(args):
    i,r=args;source=D/'run1'/str(i);dat=pack(source/'initial_evidence.npz');ids={k:dat[k+'_root'] for k in ('U','T')};lut=gather(i,ids);out={};raw={}
    for k in ('U','T'):
        t=k+'_';X,A,Y,F,root=[dat[t+v] for v in ('x','a','y','fold','root')];uniq,first,ind=np.unique(root,return_index=True,return_inverse=True);H=np.array([lut[k,int(v)] for v in uniq]);G=X[first,0].astype(int);bank=(H,G,uniq);rg=np.random.default_rng(3840922+31*i);S=selection(bank,G,rg,uniq)
        f=Forecast().fit(X,H[ind],S[ind],A,Y,F);out[k]=f.data;raw.update({t+'root':uniq,t+'prefix':H,t+'goal':G})
    write(r/f'source{i}.json',out);np.savez_compressed(r/f'prefix{i}.npz',**raw);return i
def main():
    import hashlib,datetime
    r=E/'frozen';r.mkdir();inds=range(8);write(r/'registered.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files={v:hashlib.sha256((E/v).read_bytes()).hexdigest() for v in ('QUESTION.md','path384.py')},archive='V383 practice tickets only; no V384 new paired outcome loaded'))
    with ProcessPoolExecutor(max_workers=3) as ex:s=list(ex.map(fit_one,[(i,r) for i in inds]))
    write(r/'done.json',dict(sources=s,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
if __name__=='__main__':main()
