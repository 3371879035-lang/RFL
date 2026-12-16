"""Only the actually reached public frame can be used to decide at tick 2."""
from pathlib import Path
import sys,os,io,time,json,gzip,traceback
from dataclasses import replace
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'scoped_contrast_feedback_v347'
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT/'src'))
import run347 as p
from run347 import m,v,log,read,save,npread,legacy_tight
from owner import OwnerEpisode,compact
from rfl_scoped_contrast_feedback_v347 import option,utility
from rfl_reached_feedback_scope_v348 import Learner,features,embed,rank_tests,update_book,dist,utility_menu
C=read(E/'contract.json');R=E/'run1';T=C['at'];B=C['block'];END=C['stages'][-1];AR=tuple(C['arms']);AC='AU'

class Reached(v.Episode):
    def __init__(self,*a):
        super().__init__(*a);self.req=None;self.receipt=None
    def inspect(self):
        q=v.Session.inspect(self)
        if q is None:return None
        at,j=q;nominal=at.base
        if at.t==T and self.req is not None:
            nominal=self.req;assert nominal!=at.base
        a=self.drive.act(at.t,at.x,nominal,self.trace)
        if at.t==T:self.receipt=dict(t=T,x=list(at.x),k=at.base,b=self.req,submitted=nominal,executed=a)
        return replace(at,action=a),j
    def reach(self):
        op,_=v.Session.inspect(self)
        for _ in range(T):self.step()
        now,_=v.Session.inspect(self)
        hist=[[s.at.action,s.made,s.heat-s.at.x[1],int(s.damaged),int(s.missed)] for s in self.trace]
        ret=dict(open=list(op.x),ko=op.base,now=list(now.x),k=now.base,h=hist)
        assert now.t==len(hist)==T
        return ret

def matched(k,z,ordinary,rng):
    nest=defaultdict(list)
    for j,(n,s,b) in enumerate(zip(k,z,ordinary)):
        if s!=3 and b is None:nest[int(n),int(s)].append(j)
    for key,js in sorted(nest.items()):
        rng.shuffle(js)
        for j in range(0,len(js),2):yield key,js[j:j+2]
def trials(menu,weights,rng):
    n=len(menu);idx=rng.permutation(n).tolist()
    a=max(idx,key=lambda j:(weights[j]['conflict'],weights[j]['score'],weights[j]['changes']))
    u=int(rng.integers(n));blind=bool(rng.random()<C['active_blind'])
    p0=C['active_blind']/n+(1-C['active_blind'])*((u if blind else a)==a)
    return idx,blind,dict(A=a,U=u),dict(A=u if blind else a,U=u),dict(A=(1/n)/p0,U=1.)

class Study(p.Study):
    def __init__(self,i,f):
        super().__init__(i,io.StringIO()) # restore frozen external policy; never execute its archived runs
        assert not self.cost
        self.f=f;self.seed=C['seed']+i;s=self.s;s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(ph,(off,n)) in enumerate(C['banks'].items()):
            rr=[r for tup in zip(*[s.arena.allocate(off+h*C['stride'],n,zone) for h,zone in enumerate(C['zones'])]) for r in tup]
            self.ids[ph]=rr;s.modes.update(zip(rr,m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True))
            cut=rr if ph.endswith('_tight') else rr[C['ordinary_roots']:] if ph=='practice' else []
            for r in cut:s.arena.specs[r]=legacy_tight(s.arena.specs[r])
        self.kept347=read(p.R/f'{i}.json')['keep']['A']
        if self.kept347=='A':
            q=npread(p.R/f'{i}_A_4608.npz');self.k347=self.models['A'];self.k347.w=q.pop('w');self.k347.counts=q.pop('counts');self.k347.net.load_state_dict({k:torch.from_numpy(x) for k,x in q.items()})
        self.learners={a:Learner(a[1],self.seed,C['lr']) for a in AR};self.bill={a:Counter() for a in AR}
        self.book={a:np.zeros((4,4,4,2,2),int) for a in AC};self.rng=np.random.default_rng(self.seed*79+2);self.ord=np.random.default_rng(self.seed*79+3)
        log(f,'origin',i=i,world=s.world,seed=self.seed,K347=self.kept347,K346=self.legacy,older=self.inc,d=sum(q.numel() for q in self.learners['AH'].net.parameters()))
    def native_args(self,r):
        tap=m.Tap(self.prior,self.inst);pl=self.parentplan(r).add(v.Layer('readout',tap))
        return self.s.arena.specs[r],r,self.s.ps,pl,self.s.act
    def pay_lanes(self,n,lanes=AC):
        for a in AR:
            if a[0] in lanes:self.bill[a].update(episodes=1,steps=n)
    def record(self,r,ph,tok,ep):
        end=ep.finish();tr=compact(end);rec=ep.receipt
        if rec.get('t') is None:rec=dict(t=0,**rec)
        log(self.f,'path',ph=ph,r=r,tok=tok,rc=rec,tr=tr,z=end.result)
        n=len(tr);self.cost.update(episodes=1,steps=n)
        return end.result,n,tr
    def branch(self,r,ph,b,before):
        ep=Reached(*self.native_args(r));assert ep.reach()==before
        ep.req=b
        return self.record(r,ph,str(b),ep)
    def early(self,r,ph,b):
        return self.record(r,ph,'early',OwnerEpisode(*self.native_args(r),b))
    def observe_live(self,ph,rr):
        e=[];points=[];Xs=[];ks=[]
        for r in rr:
            ep=Reached(*self.native_args(r));point=ep.reach();e.append(ep);points.append(point);ks.append(point['k'])
            Xs.append(features(point['open'],point['ko'],point['now'],point['k'],point['h']))
            log(self.f,'arrive',ph=ph,r=r,obs=point)
        X=np.stack(Xs);h,p0=embed(self.q0.net,X)
        return e,points,X,h,p0,np.array(ks)
    def save_slice(self,phase,rr,X,k):
        np.savez_compressed(R/f'{self.i}_{phase}.npz',rr=rr,X=X,k=k)
    def snapshot348(self,stage):
        for a,v0 in self.learners.items():
            np.savez_compressed(R/f'{self.i}_{a}_{stage}.npz',**{k:p.detach().numpy() for k,p in v0.net.state_dict().items()})
    def finish_block(self,tag,X,h,p0,k,z,obs,w,steps):
        metrics={}
        for a in AC:update_book(self.book[a],k,z,obs[a])
        for a,n in self.learners.items():
            n.add(X,h,p0,z,obs[a[0]],w[a[0]]);metrics[a]=n.fit(steps,C['batch'])
        log(self.f,'fit',step=tag,loss=metrics,bill=self.bill,books={a:v0.tolist() for a,v0 in self.book.items()})
    def warm(self):
        rr=self.ids['memory'];eps,pts,X,h,p0,k=self.observe_live('memory',rr);z=[]
        y=np.full((len(rr),4),-1,int);self.save_slice('memory',rr,X,k)
        log(self.f,'warm_paid',ids=rr)
        for j,r in enumerate(rr):
            Z,s,tr=self.record(r,'memory','B',eps[j]);self.pay_lanes(s);z.append(Z)
            if j==0:
                az,_,atr=self.early(r,'identity',None)
                assert az==Z and atr==tr
            for b in range(4):
                if k[j]!=b:
                    Y,n,_=self.branch(r,'memory',b,pts[j]);y[j,b]=Y;self.pay_lanes(n)
        self.finish_block(0,X,h,p0,k,np.array(z),{a:y for a in AC},{a:(y>=0).astype(float) for a in AC},C['fit_warm']);self.snapshot348(0)
    def train(self):
        rr=self.ids['practice'];Xs=[];ks=[]
        for end in range(B,len(rr)+1,B):
            ids=rr[end-B:end];eps,pts,X,h,p0,k=self.observe_live('practice',ids);Xs.append(X);ks.append(k)
            plan=[int((q+self.ord.integers(1,4))%4) if self.ord.random()<C['ordinary_probe_fraction'] else None for q in k]
            log(self.f,'practice_start',ids=ids,step=end,ordinary=plan)
            z=[];extra={}
            obs={a:np.full((len(ids),4),-1,int) for a in AC};w={a:np.zeros((len(ids),4),float) for a in AC}
            for j,r in enumerate(ids):
                Z,s,_=self.record(r,'practice','B',eps[j]);z.append(Z);self.pay_lanes(s)
                if plan[j] is not None:
                    b=plan[j];Y,n,_=self.branch(r,'practice',b,pts[j]);extra[j,b]=(Y,n);self.pay_lanes(n)
                    for a in AC:obs[a][j,b]=Y;w[a][j,b]=1
            t0=self.learners['AO'].tables(X,h,p0);t1=self.learners['AH'].tables(X,h,p0);menus=[]
            for (kk,zz),jj in matched(k,z,plan,self.rng):
                cand,scr=rank_tests(t0,t1,self.book['A'],jj,kk,zz)
                order,blind,fav,chosen,wt=trials(cand,scr,self.rng)
                forecasts=[[t0[1][j,b,zz].item(),t1[1][j,b,zz].item(),t0[2][j,b,zz].tolist(),t1[2][j,b,zz].tolist()] for j,b in cand]
                log(self.f,'ticket',topic=[kk,zz],index=jj,menu=[[ids[j],b] for j,b in cand],score=scr,forecast=forecasts,order=order,blind=blind,fav=fav,pick=chosen,weight=wt)
                menus.append((cand,chosen,wt))
            log(self.f,'practice_sealed',step=end,groups=len(menus))
            for cand,chosen,wt in menus:
                for a,x in chosen.items():
                    j,b=cand[x]
                    if (j,b) not in extra:
                        Y,n,_=self.branch(ids[j],'practice',b,pts[j]);extra[j,b]=(Y,n)
                    Y,n=extra[j,b];obs[a][j,b]=Y;w[a][j,b]=wt[a];self.pay_lanes(n,a)
            self.finish_block(end,X,h,p0,k,np.array(z),obs,w,C['fit_block'])
            if end in C['stages']:self.snapshot348(end)
        self.save_slice('practice',rr,np.concatenate(Xs),np.concatenate(ks))
    def early_choices(self,pts,X):
        Ko=np.array([q['ko'] for q in pts])
        if self.kept347=='A':return self.k347.predict(X[:,:11].copy(),Ko)
        if self.kept347=='K':return self.old_choice(X[:,:11].copy(),Ko)
        return np.zeros(len(pts),int)
    def plans(self,X,h,p0,k,held):
        d={}
        for j in C['stages'] if held else (END,):
            for a in AR:
                o=Learner(a[1],0,C['lr']);o.net.load_state_dict({k:torch.from_numpy(p) for k,p in npread(R/f'{self.i}_{a}_{j}.npz').items()})
                d[a+str(j)]=o.choices(X,h,p0,k)
        return d
    def evaluate(self,kind):
        pts0={a:0 for a in (*AR,'B','K')}
        for tier in ('near','tight'):
            ph=kind+'_'+tier;rr=self.ids[ph];held=kind=='held';eps,pts,X,h,p0,k=self.observe_live(ph,rr);self.save_slice(ph,rr,X,k)
            plans=self.plans(X,h,p0,k,held);plans['K']=self.early_choices(pts,X);plans['B']=np.zeros(len(rr),int)
            log(self.f,'opening_sealed',ph=ph,ids=rr,plans={a:v0.tolist() for a,v0 in plans.items()})
            for j,r in enumerate(rr):
                z,n,tr=self.record(r,ph,'B',eps[j]);paths={None:(z,n)}
                used={option(v0[j])[0] for a,v0 in plans.items() if a!='K'}
                if held:used.update(b for b in range(4) if b!=k[j])
                for b in sorted(v for v in used if v is not None):
                    Y,n,_=self.branch(r,ph,b,pts[j]);paths[b]=Y,n
                b0,g0=option(plans['K'][j])
                if b0 is None:old=paths[None]
                else:Y,n,_=self.early(r,ph,b0);old=Y,n
                if not held:
                    pts0['K']+=utility(z,old[0],g0)
                    for a in AR:
                        b,g=option(plans[a+str(END)][j]);pts0[a]+=utility(z,paths[b][0],g)
                        for price in (paths[None][1],paths[b][1],old[1]):self.bill[a].update(episodes=1,steps=price)
        if kind=='whole':
            self.kept={a:max(('K','B',a),key=pts0.get) for a in AR};log(self.f,'keep',scores=pts0,kept=self.kept)
    def run(self):
        self.warm();self.train();self.evaluate('whole');self.evaluate('held')
        assert len({a['episodes'] for a in self.bill.values()})==1
        out=dict(i=self.i,world=self.s.world,keep=self.kept,cost=self.cost,bill=self.bill)
        log(self.f,'end',**out);return out
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:o=Study(i,f).run()
        save(R/f'{i}.json',o);print('finished',i,o['cost'],flush=True);return i
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(p.R/'exit.json')['complete'];R.mkdir();st=time.monotonic()
    parents=read(p.R/'start.json')['pins'];oldpins=[ROOT/a for a in parents]
    paths=[Path(__file__),E/'contract.json',E/'MODEL.md',ROOT/'src/rfl_reached_feedback_scope_v348/__init__.py',p.R/'exit.json',Path(p.__file__),ROOT/'src/rfl_scoped_contrast_feedback_v347/__init__.py']
    paths.extend(oldpins)
    for i in C['sources']:paths.extend(p.R/f'{i}{s}' for s in ('.json','_A_4608.npz'))
    save(R/'start.json',dict(utc=m.utc(),pins={x.relative_to(ROOT).as_posix():v.digest(x) for x in paths}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];cost=Counter()
        for i in done:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cost,utc=m.utc(),seconds=time.monotonic()-st))
        if done==C['sources']:assert ok
if __name__=='__main__':main()
