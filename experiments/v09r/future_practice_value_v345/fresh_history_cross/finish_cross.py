"""Finish only the missing branches of the attempted crossover. No physical prefix path is rerun."""
from pathlib import Path
import gzip,io,json,time,traceback
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import run_cross as base
from run_cross import v,np,torch,Student,Library,Basis,targets,legal_options,revelation,priority,C,D
R0=base.R;R=D/'run2'
def load(p):
    with np.load(p) as a:return dict(a.items())
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        paths=defaultdict(dict);started={};prefix=Counter()
        with gzip.open(R0/f'{i}.jsonl.gz','rt',encoding='utf8') as g:
            for ln in g:
                l=json.loads(ln);ev=l['ev'];r=l.get('r')
                if ev=='pre':started[r]=l['b1']
                elif ev=='path':
                    assert l['phase'] in ('left','right','query');b=l['rc']['b'];assert b not in paths[r];tr=l['tr']
                    paths[r][b]=(l['z'],len(tr),tr if r in started else None);prefix.update(episodes=1,steps=len(tr))
                else:assert ev=='origin'
        assert 'multiple values' in (R0/f'{i}_failure.txt').read_text(encoding='utf8')
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            st=v.Run(i,io.StringIO());assert not st.cost;st.f=f;ss=st.s;seed=C['seed']+i;ss.seed=seed;ss.arena=v.v.ChangingArena(seed);ss.arena.set_world(ss.world);ss.modes={};ids={};rng=np.random.default_rng(seed*71)
            for idx,(name,(off,n)) in enumerate(C['banks'].items()):
                gr=[ss.arena.allocate(off+h*C['stride'],n,zone) for h,zone in enumerate(C['zones'])];rs=[r for row in zip(*gr) for r in row];ids[name]=rs;ss.modes.update(zip(rs,v.m.old.prev.prev.old.old.prev.slots(seed*53+137*idx,len(rs)),strict=True))
            basis=object.__new__(Basis);basis.prior=st.q0;basev=load(v.R/f'{i}_basis.npz');basis.mean=basev['mean'];basis.proj=basev['proj']
            hist={};ns={}
            for ph in ('left','right'):
                d=load(R0/f'{i}_{ph}.npz');rr=d['rr'];assert ids[ph]==rr.tolist();z=[];y=[]
                for r,k in zip(rr,d['k']):
                    o=paths[r];assert len(o)==4;z.append(o[None][0]);y.append([z[-1] if b==k else o[b][0] for b in range(4)])
                hist[ph]=Library(d['phi'],d['q'],d['k'],np.array(z),np.array(y));n=Student(d['phi'].shape[1],v.C['ridge']);cc=load(R0/f'{i}_{ph}_head.npz');n.P=cc['P'];n.beta=cc['beta'];ns[ph]=n
            rr=ids['query'];d=load(R0/f'{i}_query.npz');X,k,_=st.observe(rr);assert rr==d['rr'].tolist() and np.array_equal(X,d['X']) and np.array_equal(k,d['k']);phi=d['phi'];q=d['q'];one=st.first.ask(X,k)[0];used=0
            v.log(f,'resume',source=i,prefix=dict(prefix),count_started=len(started))
            for j,r in enumerate(rr):
                kk=int(k[j]);b1=int(one[j]);alt=legal_options(kk,b1)
                if r in started:
                    assert b1==started[r] and set(paths[r])=={None,b1};o=paths[r]
                else:
                    assert r not in paths;v.log(f,'pre',r=r,b1=b1);o=st.paths('query',r,kk,[None,b1])
                z,_,t0=o[None];y,_,t1=o[b1];gs=targets(z,y)
                if not gs:continue
                used+=1;py,fb,fg=st.know(X[j],kk,b1,z,y,t0,t1);u=int(rng.choice(alt));info={}
                for side,n0 in ns.items():
                    n=n0.copy();n.update(phi[j],q[j],b1,z,y,1.);res={}
                    for bn,L in hist.items():
                        est=revelation(L,n,phi[j],q[j],alt,z,py,'unit');b,vs=priority(est,alt,0,fb,True);res['same' if side==bn else 'other']=dict(b=b,values=vs)
                    info[side]=res
                v.log(f,'nominate',r=r,b1=b1,z=z,y1=y,immediate=fb,u=u,alt=alt,py=py.tolist(),fit=info);st.paths('query',r,kk,alt)
            v.log(f,'sealed_queries',n=len(rr),eligible=used)
            jj=ids['judge'];X,k,_=st.observe(jj);phi,q=basis.encode(X);np.savez_compressed(R/f'{i}_judge.npz',rr=jj,X=X,k=k,phi=phi,q=q)
            for j,r in enumerate(jj):
                assert r not in paths;st.paths('judge',r,k[j],[None,*[b for b in range(4) if k[j]!=b]])
            s=dict(i=i,world=ss.world,cost=prefix+st.cost,prefix=prefix,new=st.cost,eligible=used);v.log(f,'end',**s)
        v.save(R/f'{i}.json',s);print('completed',i,s['cost'],flush=True);return i
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert v.read(R0/'exit.json')['complete'] is False;R.mkdir();st=time.monotonic()
    paths=[Path(__file__),D/'continuation.md',D/'run_cross.py',D/'contract.json',R0/'exit.json',R0/'start.json']
    for i in C['sources']:paths.extend(R0/f'{i}{s}' for s in ('.jsonl.gz','_failure.txt','_left_head.npz','_right_head.npz','_left.npz','_right.npz','_query.npz'))
    v.save(R/'start.json',dict(utc=v.m.utc(),pins={p.relative_to(v.ROOT).as_posix():v.v.digest(p) for p in paths}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as p:list(p.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];sums={k:Counter() for k in ('prefix','new','cost')}
        for i in done:
            row=v.read(R/f'{i}.json')
            for k in sums:sums[k].update(row[k])
        ok=ok and done==C['sources'] and sums['cost']['episodes']<=C['max_paths'] and sums['cost']['steps']<=C['max_steps']
        v.save(R/'exit.json',dict(complete=ok,done=done,**sums,seconds=time.monotonic()-st,utc=v.m.utc()))
if __name__=='__main__':main()
