"""Prospective local experiment. Training, whole retention, and blind decisions never read a witness."""
from pathlib import Path
import sys,os,gzip,json,time,traceback,hashlib,copy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'response_guided_retry_v344'
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT/'src'))
import run344 as old
from rfl_response_guided_retry_v344 import Seeker,Model,Deploy,Verify,pack,observed,targets,choice
from rfl_future_practice_value_v345 import Basis,Library,Student,TARGET,decode,code,legal_options,revelation,priority
m,v,read,save,log=old.m,old.v,old.m.read,old.m.save,old.log
C=read(E/'contract.json');R=E/'run1';AR=('A','C','F','U')
def cnt(z,y,g):return (int(bool(g&y&~z) and not bool(z&~y)),int(bool(z&~y)))
class Run:
    parentplan=old.Study.parentplan;observe=old.Study.observe;play=old.Study.play
    def __init__(self,i,f):
        self.i=i;self.f=f;self.cost=Counter();self.bill={a:Counter() for a in AR}
        self.s=s=m.old.prev.prev.Study(i);p=read(m.old.P/'run1'/f'{i}.json')
        self.parent=dict(decision=p['kept']['context_full'],anchor=s.anchor,inst=s.inst)
        if self.parent['decision']=='draft':
            cf=p['final_plans']['context_full'];assert not cf['rules'];key=cf['base'];nn=copy.deepcopy(s.readers['old_end'].net)
            nn.load_state_dict(torch.load(m.old.P/'run1'/f'{i}_{key}.pt',map_location='cpu',weights_only=True));s.readers['served339']=m.old.Reader(nn);s.models['served339']=s.mkplan('served339')
        k=read(m.P/'run1'/f'{i}.json')['models']['served'];l=read(old.old.prev.P/'run1'/f'{i}.json')['models']['served']
        with np.load(m.P/'run1'/f'{i}_{k}.npz') as a:self.prior=m.Snapshot('paired',dict(a.items()),s.mu,s.sd,k)
        self.inst=None
        if l!='N':
            with np.load(old.old.prev.P/'run1'/f'{i}_{l}.npz') as a:self.inst=old.old.prev.Installed('paired',l,dict(a.items()),s.mu,s.sd)
        self.seed=C['seed']+i;s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(bank,(off,n)) in enumerate(C['banks'].items()):
            gr=[s.arena.allocate(off+h*C['stride'],n,zone) for h,zone in enumerate(C['zones'])]
            rr=[r for row in zip(*gr) for r in row];self.ids[bank]=rr
            s.modes.update(zip(rr,m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True))
        w=old.P/'run1';w4=P/'run1'
        self.first=old.loadmodel(Model(self.seed),w/f'{i}_D_final.npz')
        self.q0=old.loadmodel(Deploy(self.seed),w4/f'{i}_common.npz')
        self.ask=old.loadmodel(Seeker('F',self.seed),w4/f'{i}_ask_F.npz')
        self.inc=read(w4/f'{i}.json')['live']['F'];self.kmodel=None
        if self.inc=='F':self.kmodel=old.loadmodel(Model(self.seed),w4/f'{i}_F_opening.npz');fp=w4/f'{i}_F_verify.npz'
        if self.inc=='K' and read(w/f'{i}.json')['kept']['D']:self.kmodel=self.first;fp=w/f'{i}_D_verify.npz'
        if self.kmodel is not None:
            self.kcal=Verify(self.seed)
            with np.load(fp) as vv,torch.no_grad():self.kcal.w.copy_(torch.from_numpy(vv['w'].copy()))
        self.rng=np.random.default_rng(self.seed*71);self.snaps={}
        log(f,'origin',i=i,world=s.world,inc=self.inc,K_active=self.kmodel is not None,seed=self.seed)
    def charge(self,a,n):self.bill[a].update(episodes=1,steps=n)
    def data(self,ph):
        rr=self.ids[ph];X,k,pub=self.observe(rr);phi,q=self.basis.encode(X)
        np.savez_compressed(R/f'{self.i}_{ph}_public.npz',rr=rr,X=X,k=k,phi=phi,q=q)
        return rr,X,k,phi,q
    def paths(self,ph,r,k,choices):
        values={}
        for b in choices:
            if b not in values:values[b]=self.play(ph,r,'B' if b is None else str(b),b)
        return values
    def panel(self,ph):
        rr,X,k,phi,q=self.data(ph);z=[];ys=[]
        for j,r in enumerate(rr):
            o=self.paths(ph,r,k[j],[None,*[b for b in range(4) if b!=k[j]]])
            z0=o[None][0];y=[z0 if k[j]==b else o[b][0] for b in range(4)];z.append(z0);ys.append(y)
            if ph=='memory':
                for a in AR:
                    for _,n,_ in o.values():self.charge(a,n)
        z=np.asarray(z);ys=np.asarray(ys)
        np.savez_compressed(R/f'{self.i}_{ph}_outcomes.npz',z=z,y=ys)
        return Library(phi,q,k,z,ys),phi,q,k,z,ys
    def initialize(self):
        X0,k0,pub=self.observe(self.ids['memory']);self.basis=Basis(self.q0,X0,C['components'])
        self.L,phi,q,k,z,y=self.panel('memory');n=Student(phi.shape[1],C['ridge']);n.fit_memory(phi,q,k,z,y,C['ridge'])
        self.lo={a:n.copy() for a in AR};self.snapshot(0)
        np.savez_compressed(R/f'{self.i}_basis.npz',mean=self.basis.mean,proj=self.basis.proj)
    def snapshot(self,stage):
        self.snaps[stage]={a:n.copy() for a,n in self.lo.items()}
        np.savez_compressed(R/f'{self.i}_student_{stage}.npz',**{a+'_'+k:getattr(n,k) for a,n in self.lo.items() for k in ('P','beta')})
    def know(self,X,k,b1,z,y,t0,t1):
        h,S=pack(X,b1,z,y,observed(t0),observed(t1));mp,py=self.ask.tables(h[None],S[None]);d=choice(py[0],mp[0],k,b1,z,y)
        return py[0].astype(float),d['b'],d['g']
    def practice(self):
        rr,X,k,phi,q=self.data('practice');one=self.first.ask(X,k)[0]
        for j,r in enumerate(rr):
            b1=int(one[j]);kk=int(k[j]);alt=legal_options(kk,b1);blind=bool(self.rng.random()<C['blind_fraction']);uni=int(self.rng.choice(alt))
            log(self.f,'pre',r=r,b1=b1,blind=blind,uniform=uni)
            o=self.paths('practice',r,kk,[None,b1]);z,n0,t0=o[None];y,n1,t1=o[b1];eligible=bool(targets(z,y))
            for a,n in self.lo.items():
                self.charge(a,n0);self.charge(a,n1);n.update(phi[j],q[j],b1,z,y,1.)
            chosen={};score={};fav={};go={};ws={};py=None
            if eligible:
                py,bf,g0=self.know(X[j],kk,b1,z,y,t0,t1)
                for a,n in self.lo.items():
                    ab=bf
                    if a in 'AC':
                        v0=revelation(self.L,n,phi[j],q[j],alt,z,py,'mix')
                        ab,score[a]=priority(v0,alt,int(a=='C'),bf)
                    fav[a]=ab if a!='U' else None
                    b=uni if blind or a=='U' else ab
                    chosen[a]=b;ws[a]=1. if a=='U' else (.5/(.75 if b==ab else .25))
                    go[a]=choice(py,None,kk,b1,z,y,b)['g']
            elif blind:chosen={a:uni for a in AR};ws={a:2. for a in AR}
            log(self.f,'ask',r=r,elig=eligible,z=z,y1=y,alt=alt,fav=fav,score=score,b=chosen,w=ws,g=go,py=py.tolist() if eligible else None)
            for b in sorted(set(chosen.values())):o[b]=self.play('practice',r,str(b),b)
            for a,b in chosen.items():
                yy,ns,_=o[b];self.charge(a,ns);self.lo[a].update(phi[j],q[j],b,z,yy,ws[a])
            if j+1 in C['stages']:self.snapshot(j+1)
        log(self.f,'trained',bill=self.bill);assert len({c['episodes'] for c in self.bill.values()})==1
    def opening(self,ph):
        rr,X,k,f,q=self.data(ph);plans={}
        for stage,ns in self.snaps.items():
            if ph=='whole' and stage!=C['stages'][-1]:continue
            for a,n in ns.items():plans[a+str(stage)]=n.decide(f,q,k)
        plans['K']=np.zeros(len(rr),int)
        if self.kmodel is not None:
            p=old.predrows(self.kmodel,X,k,self.kcal)
            for j in range(len(rr)):
                row=old.at(p,j);plans['K'][j]=code(old.send(row,True),row['g'])
        log(self.f,'sealed',ph=ph,rr=rr,plans={a:c.tolist() for a,c in plans.items()})
        total={a:0 for a in ('B','K',*AR)};end=str(C['stages'][-1])
        for j,r in enumerate(rr):
            row={a:decode(p[j]) for a,p in plans.items()};o=self.paths(ph,r,k[j],[None,*[b for b,g in row.values()]])
            if ph=='whole':
                for a in ('K',*AR):
                    b,g=row[a if a=='K' else a+end];ca,h=cnt(o[None][0],o[b][0],g);total[a]+=ca-h
                    if a in AR:
                        for bb in (None,row['K'][0],b):self.charge(a,o[bb][1])
        if ph=='whole':
            self.kept={a:max(('K','B',a),key=total.get) for a in AR}
            log(self.f,'keep',score=total,kept=self.kept)
    def probe(self):
        rr,X,k,f,q=self.data('probe');one=self.first.ask(X,k)[0]
        for j,r in enumerate(rr):
            kk=int(k[j]);b1=int(one[j]);alt=legal_options(kk,b1)
            o=self.paths('probe',r,kk,[None,b1]);z,_,t0=o[None];y1,_,t1=o[b1];gs=targets(z,y1)
            if not gs:
                log(self.f,'probe_skip',r=r,b1=b1);continue
            py,bf,g=self.know(X[j],kk,b1,z,y1,t0,t1);info={}
            u=int(self.rng.choice(alt))
            for label,stage in [('early',0),('mature',C['stages'][-1])]:
                n=self.snaps[stage]['F'].copy();n.update(f[j],q[j],b1,z,y1,1.)
                est=revelation(self.L,n,f[j],q[j],alt,z,py,'unit');pa,va=priority(est,alt,0,bf,True);pc,vc=priority(est,alt,1,bf,True)
                info[label]=dict(A=pa,C=pc,F=bf,U=u,V=va,change=vc)
            log(self.f,'probe_ask',r=r,b1=b1,z=z,y1=y1,alt=alt,py=py.tolist(),info=info)
            self.paths('probe',r,kk,alt)
    def run(self):
        self.initialize();self.practice();self.opening('whole');self.opening('held');self.probe()
        self.panel('witness')
        assert len({z['episodes'] for z in self.bill.values()})==1
        out=dict(i=self.i,world=self.s.world,kept=self.kept,cost=self.cost,bill=self.bill);log(self.f,'end',**out);return out
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fp:row=Run(i,fp).run()
        save(R/f'{i}.json',row);print('done',i,row['cost'],flush=True);return i
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    R.mkdir();st=time.monotonic();paths=[E/'contract.json',E/'MODEL.md',Path(__file__),ROOT/'src/rfl_future_practice_value_v345/__init__.py',P/'run344.py',P/'run1/exit.json',old.P/'owner.py',old.P/'run343.py',ROOT/'src/rfl_response_guided_retry_v344/__init__.py',ROOT/'src/rfl_owner_referral_v343/__init__.py',Path(v.__file__)]
    for i in C['sources']:
        paths.extend([P/'run1'/f'{i}{ext}' for ext in ('.json','_common.npz','_ask_F.npz','_F_opening.npz','_F_verify.npz')]);paths.extend([old.P/'run1'/f'{i}{ext}' for ext in ('.json','_D_final.npz','_D_verify.npz')])
    save(R/'start.json',dict(utc=m.utc(),pins={p.relative_to(ROOT).as_posix():v.digest(p) for p in paths}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        ids=[i for i in C['sources'] if (R/f'{i}.json').exists()];total=Counter()
        for i in ids:total.update(read(R/f'{i}.json')['cost'])
        ok=ok and len(ids)==len(C['sources']) and total['episodes']<=C['max_physical_episodes'] and total['steps']<=C['max_physical_steps']
        save(R/'exit.json',dict(complete=ok,done=ids,cost=total,seconds=time.monotonic()-st,utc=m.utc()))
        if len(ids)==len(C['sources']):assert ok
if __name__=='__main__':main()
