"""A crossed, fresh-source history intervention; no old test rows are loaded."""
from pathlib import Path
import json,sys,io,gzip,time,traceback,hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent;E=D.parent;sys.path.insert(0,str(E))
import run345 as v
import numpy as np
import torch
from rfl_future_practice_value_v345 import Student,Library,Basis,legal_options,revelation,priority
from rfl_response_guided_retry_v344 import targets
C=v.read(D/'contract.json');R=D/'run1'
def bank(st,name,ids,basis,f):
    rr=ids[name];X,k,_=st.observe(rr);phi,q=basis.encode(X);np.savez_compressed(R/f'{st.i}_{name}.npz',rr=rr,X=X,k=k,phi=phi,q=q)
    return rr,X,k,phi,q
def panel(st,name,ids,basis,f):
    rr,X,k,phi,q=bank(st,name,ids,basis,f);z=[];ys=[]
    for j,r in enumerate(rr):
        o=st.paths(name,r,int(k[j]),[None,*[b for b in range(4) if b!=k[j]]])
        z.append(o[None][0]);ys.append([z[-1] if k[j]==b else o[b][0] for b in range(4)])
    return phi,q,k,np.array(z),np.array(ys)
def source(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            # The previous native constructor creates a controller from its historical weights, not any episodes.
            # Replace the unplayed task allocation with the new experiment, keeping the exact same live dispatcher.
            st=v.Run(i,io.StringIO());assert not st.cost;st.f=f;ss=st.s;seed=C['seed']+i;ss.seed=seed
            ss.arena=v.v.ChangingArena(seed);ss.arena.set_world(ss.world);ss.modes={};ids={};rng=np.random.default_rng(seed*71)
            for idx,(name,(off,n)) in enumerate(C['banks'].items()):
                gr=[ss.arena.allocate(off+h*C['stride'],n,zone) for h,zone in enumerate(C['zones'])]
                rs=[r for row in zip(*gr) for r in row];ids[name]=rs
                ss.modes.update(zip(rs,v.m.old.prev.prev.old.old.prev.slots(seed*53+137*idx,len(rs)),strict=True))
            basis=object.__new__(Basis);basis.prior=st.q0
            with np.load(v.R/f'{i}_basis.npz') as file:basis.mean=file['mean'];basis.proj=file['proj']
            v.log(f,'origin',i=i,world=ss.world,seed=seed)
            lib={};ns={}
            for ph in ('left','right'):
                data=panel(st,ph,ids,basis,f);lib[ph]=Library(*data);learner=Student(data[0].shape[1],v.C['ridge'])
                learner.fit_memory(*data,v.C['ridge']);ns[ph]=learner;np.savez_compressed(R/f'{i}_{ph}_head.npz',P=learner.P,beta=learner.beta)
            rr,X,k,phi,q=bank(st,'query',ids,basis,f);one=st.first.ask(X,k)[0];used=0
            for j,r in enumerate(rr):
                kk=int(k[j]);b1=int(one[j]);alt=legal_options(kk,b1);v.log(f,'pre',r=r,b1=b1)
                o=st.paths('query',r,kk,[None,b1]);z,_,t0=o[None];y,_,t1=o[b1];gs=targets(z,y)
                if not gs:continue
                used+=1;py,fb,fg=st.know(X[j],kk,b1,z,y,t0,t1);u=int(rng.choice(alt));info={}
                for side,n0 in ns.items():
                    n=n0.copy();n.update(phi[j],q[j],b1,z,y,1.);into={}
                    for bname,hist in lib.items():
                        est=revelation(hist,n,phi[j],q[j],alt,z,py,'unit');ab,vs=priority(est,alt,0,fb,True)
                        into['same' if bname==side else 'other']=dict(b=ab,values=vs)
                    info[side]=into
                v.log(f,'nominate',r=r,b1=b1,z=z,y1=y,f=fb,u=u,alt=alt,py=py.tolist(),fit=info)
                st.paths('query',r,kk,alt)
            v.log(f,'sealed_queries',n=len(rr),eligible=used);panel(st,'judge',ids,basis,f)
            s=dict(i=i,world=ss.world,cost=st.cost,eligible=used);v.log(f,'end',**s)
        v.save(R/f'{i}.json',s);print('cross',i,s['cost'],flush=True);return i
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert v.read(v.R/'exit.json')['complete'];R.mkdir();ts=time.monotonic();ok=False
    paths=[Path(__file__),D/'contract.json',E/'run345.py',v.ROOT/'src/rfl_future_practice_value_v345/__init__.py']+[v.R/f'{i}_basis.npz' for i in C['sources']]
    v.save(R/'start.json',dict(utc=v.m.utc(),pins={p.relative_to(v.ROOT).as_posix():v.v.digest(p) for p in paths}))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as p:list(p.map(source,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];c=Counter()
        for i in done:c.update(v.read(R/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and c['episodes']<=C['max_paths'] and c['steps']<=C['max_steps']
        v.save(R/'exit.json',dict(complete=ok,done=done,cost=c,seconds=time.monotonic()-ts,utc=v.m.utc()));assert ok
if __name__=='__main__':main()
