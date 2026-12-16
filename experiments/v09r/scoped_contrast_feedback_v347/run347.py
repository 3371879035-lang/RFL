"""All investigation labels come from newly executed trajectories."""
from pathlib import Path
import sys,os,gzip,json,time,traceback,io
from dataclasses import replace
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'transfer_feedback_learner_v346'
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT/'src'))
import run346 as v346
from run346 import prev,m,v,log,read,save,npread
from run345 import Basis,Student
from rfl_response_guided_retry_v344 import observed,pack
from rfl_scoped_contrast_feedback_v347 import Scope,U,goals,option,encode,mix,dist,utility,row,seek,evidence,after_weight
C=read(E/'contract.json');R=E/'run1';AR='AFU';LAST=C['stages'][-1];BLOCK=C['block']
def legacy_tight(spec):
    first=spec.jobs[0];t,d,n=first
    return replace(spec,jobs=((t,max(2,d-1),n+1),*spec.jobs[1:]))
def buckets(k,b1,z,gs,rng):
    by=defaultdict(list)
    for i,(kk,b,zz,g) in enumerate(zip(k,b1,z,gs)):
        if g:by[int(kk),int(b),int(zz)].append(i)
    for key,arr in sorted(by.items()):
        rng.shuffle(arr)
        for j in range(0,len(arr),2):
            yield key,arr[j:j+2]
def selection(t,w,js,k,b1,z,gs,py,rng):
    moves=[b for b in range(4) if b not in (k,b1)]
    opts=[(j,b) for j in js for b in moves]
    dec=seek(t,w,js,moves,k,z,[gs[j] for j in js])
    fg={};score={}
    for j,b in opts:
        vv=[(sum(py[j][b,y] for y in range(4) if U[z,y,g-1]>0),-g) for g in gs[j]]
        score[j,b],g=max(vv);fg[j,b]=-g
    perm=rng.permutation(len(opts)).tolist()
    ixA=max(perm,key=lambda i:dec[opts[i]]);ixF=max(perm,key=lambda i:score[opts[i]])
    blind=bool(rng.random()<C['blind']);ixU=int(rng.integers(len(opts)))
    fav={'A':ixA,'F':ixF,'U':ixU}
    loc={a:(ixU if blind else fav[a]) for a in AR}
    ws={a:(1. if a=='U' else (1/len(opts))/(C['blind']/len(opts)+(1-C['blind'])*(loc[a]==fav[a]))) for a in AR}
    return opts,dec,fg,score,perm,blind,fav,loc,ws
class Study(prev.Run):
    def __init__(self,i,f):
        super().__init__(i,io.StringIO())  # no execution of old runs
        assert not self.cost
        self.f=f;self.seed=C['seed']+i;self.bill={a:Counter() for a in AR};s=self.s
        s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(name,(off,n)) in enumerate(C['banks'].items()):
            zones=[s.arena.allocate(off+h*C['stride'],n,zone) for h,zone in enumerate(C['zones'])]
            rr=[r for arr in zip(*zones) for r in arr];self.ids[name]=rr
            s.modes.update(zip(rr,m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True))
            trs=rr if name.endswith('_tight') else rr[C['ordinary_roots']:] if name=='practice' else []
            for r in trs:s.arena.specs[r]=legacy_tight(s.arena.specs[r])
        self.legacy=read(P/'run1'/f'{i}.json')['kept']['L']
        if self.legacy=='L':
            d=npread(P/'run1'/f'{i}_basis.npz')
            self.lbase=object.__new__(Basis);self.lbase.mean=d['mean'];self.lbase.proj=d['proj'];self.lbase.prior=self.q0
            self.lstudent=Student(d['proj'].shape[1]+1,24)
            self.lstudent.beta=npread(P/'run1'/f'{i}_student_2304.npz')['L_beta']
        self.models={a:Scope(self.q0.net,self.seed,C['topic_prior'],C['lr']) for a in AR}
        self.rng=np.random.default_rng(self.seed*73+5);self.proberng=np.random.default_rng(self.seed*73+6)
        log(f,'origin',i=i,world=s.world,seed=self.seed,K=self.legacy,older=self.inc)
    def array(self,ph):
        rr=self.ids[ph];X,k,_=self.observe(rr)
        np.savez_compressed(R/f'{self.i}_{ph}.npz',rr=rr,X=X,k=k)
        return rr,X,k
    def snap(self,tag):
        for a,n in self.models.items():
            np.savez_compressed(R/f'{self.i}_{a}_{tag}.npz',counts=n.counts,w=n.w,**{k:t.detach().numpy() for k,t in n.net.state_dict().items()})
    def initialize(self):
        rr,X,k=self.array('memory');z=[];ys=np.full((len(rr),4),-1,int)
        for j,r in enumerate(rr):
            out=self.paths('memory',r,k[j],[None,*[b for b in range(4) if b!=k[j]]])
            z.append(out[None][0])
            for b,(y,n,tr) in out.items():
                for a in AR:self.charge(a,n)
                if b is not None:ys[j,b]=y
        for a,n in self.models.items():
            n.remember(X,k,np.array(z),ys,(ys>=0).astype(float));n.fit(C['warm_steps'],C['batch'])
        self.snap(0)
    def batch(self,ph,rr,X,k,b1,level=None):
        training=ph=='practice';arms=AR if training else 'A'
        tables={a:self.models[a].tables(X,k) for a in arms}
        log(self.f,'batch_start',ph=ph,ids=rr,first=b1.tolist(),level=level)
        path={};z=[];y1=[];gs=[];px=[];ts=[];ej=[]
        for j,r in enumerate(rr):
            K=int(k[j]);b=int(b1[j]);Z,n0,t0=self.play(ph,r,'B',None)
            if training:
                forecasts={}
                for a,l in tables.items():
                    f,d=row(l,j,b,Z);forecasts[a]=[f.tolist(),d.tolist()]
                log(self.f,'first_forecast',r=r,z=Z,forecast=forecasts)
            Y,n1,t1=self.play(ph,r,str(b),b);path[j]={None:(Z,n0),b:(Y,n1)}
            z.append(Z);y1.append(Y);gg=goals(Z,Y);gs.append(gg)
            if gg:
                a,s=pack(X[j],b,Z,Y,observed(t0),observed(t1));px.append(a);ts.append(s);ej.append(j)
            if training:
                for ar in AR:self.charge(ar,n0);self.charge(ar,n1)
        py={}
        if ej:
            _,yy=self.ask.tables(np.stack(px),np.stack(ts));py={j:yy[a].astype(float) for a,j in enumerate(ej)}
        rng=self.rng if training else self.proberng;groups=list(buckets(k,b1,z,gs,rng))
        all_tix=[]
        for (kk,ff,zz),js in groups:
            opts,dec,goal,im,perm,blind,fav,chosen,ws=selection(tables['A'],self.models['A'].w,js,kk,ff,zz,gs,py,rng)
            forecasts={a:[[tables[a][1][j,b,zz].tolist(),tables[a][2][j,b,zz].tolist()] for j,b in opts] for a in arms}
            log(self.f,'tickets',topic=[kk,ff,zz],j=js,menu=[[rr[j],b] for j,b in opts],forecasts=forecasts,
                info=[list(dec[x]) for x in opts],immediate=[float(im[x]) for x in opts],goals=[int(goal[x]) for x in opts],
                perm=perm,blind=blind,fav=fav,pick=chosen,weights=ws)
            all_tix.append((opts,chosen,ws))
        log(self.f,'batch_sealed',ph=ph,ids=rr,eligible=len(ej),groups=len(groups))
        if training:
            obs={a:np.full((len(rr),4),-1,int) for a in AR};W={a:np.zeros((len(rr),4),float) for a in AR}
            for j,b in enumerate(b1):
                for a in AR:obs[a][j,b]=y1[j];W[a][j,b]=1
            for opts,chosen,ws in all_tix:
                for a,ix in chosen.items():
                    j,b=opts[ix]
                    if b not in path[j]:
                        y,n,_=self.play(ph,rr[j],str(b),b);path[j][b]=(y,n)
                    y,n=path[j][b];self.charge(a,n);obs[a][j,b]=y;W[a][j,b]=ws[a]
            for a,n in self.models.items():
                delta=np.zeros_like(n.w);T=tables[a];fcount=dcount=0
                for j,b in zip(*np.where(obs[a]>=0)):
                    Z=int(z[j]);Y=int(obs[a][j,b]);q,d=row(T,j,b,Z);delta[k[j],b,Z]+=W[a][j,b]*evidence(q,d,Z,Y)
                    fcount+=1;dcount+=Z!=Y
                n.observe_evidence(delta);n.remember(X,k,np.asarray(z),obs[a],W[a]);loss=n.fit(C['round_steps'],C['batch'])
                log(self.f,'updated',arm=a,rows=len(rr),freq=fcount,direction=dcount,loss=loss,w=n.w.tolist(),counts=n.counts.tolist())
            log(self.f,'billed',bill=self.bill)
        else:
            for j,r in enumerate(rr):
                for b in (b for b in range(4) if b not in (k[j],b1[j])):self.play(ph,r,str(b),b)
    def practice(self):
        rr,X,k=self.array('practice');b1=self.first.ask(X,k)[0]
        for i in range(0,len(rr),BLOCK):
            for n in self.models.values():n.refresh(C['refresh'])
            self.batch('practice',rr[i:i+BLOCK],X[i:i+BLOCK],k[i:i+BLOCK],b1[i:i+BLOCK],i+BLOCK)
            if i+BLOCK in C['stages']:self.snap(i+BLOCK)
    def old_choice(self,X,k):
        if self.legacy=='L':return self.lstudent.decide(*self.lbase.encode(X),k)
        if self.legacy=='B' or self.kmodel is None:return np.zeros(len(k),int)
        p=v346.prev.old.predrows(self.kmodel,X,k,self.kcal)
        return np.where(p["q"][:,0]>p["q"][:,1],1+2*p['b']+(p['g']==2),0)
    def predictions(self,ph,X,k):
        store={}
        for step in (LAST,) if ph.startswith('whole') else C['stages']:
            for a in AR:
                st=npread(R/f'{self.i}_{a}_{step}.npz');n=self.models[a]
                # Use a temporary reader, leaving final training and probe weights unchanged.
                o=Scope(self.q0.net,self.seed,C['topic_prior'],C['lr']);o.w=st.pop('w');o.counts=st.pop('counts');o.net.load_state_dict({x:torch.from_numpy(t) for x,t in st.items()})
                store[a+str(step)]=o.predict(X,k)
        store['K']=self.old_choice(X,k);store['B']=np.zeros(len(k),int)
        if ph.startswith('held'):
            for mm in ('pool','local'):store['A_'+mm]=self.models['A'].predict(X,k,mm)
        return store
    def evaluate(self,kind):
        score={a:0 for a in 'BK'+AR}
        for suffix in ('near','tight'):
            ph=kind+'_'+suffix;rr,X,k=self.array(ph);p=self.predictions(ph,X,k)
            log(self.f,'opening_sealed',ph=ph,ids=rr,plans={a:c.tolist() for a,c in p.items()})
            for j,r in enumerate(rr):
                row={a:option(cc[j]) for a,cc in p.items()};out=self.paths(ph,r,k[j],[None,*[b for b,g in row.values()]])
                if kind=='whole':
                    for a in score:
                        b,g=row[a+str(LAST) if a in AR else a];score[a]+=utility(out[None][0],out[b][0],g)
                        if a in AR:
                            for bb in (None,row['K'][0],b):self.charge(a,out[bb][1])
        if kind=='whole':
            self.kept={a:max(('K','B',a),key=score.get) for a in AR};log(self.f,'keep',points=score,kept=self.kept)
    def run(self):
        self.initialize();self.practice();self.evaluate('whole');self.evaluate('held')
        for ph in ('probe_near','probe_tight'):
            rr,X,k=self.array(ph);b=self.first.ask(X,k)[0]
            self.batch(ph,rr,X,k,b)
        log(self.f,'probe_done')
        for ph in ('judge_near','judge_tight'):
            rr,X,k=self.array(ph)
            for j,r in enumerate(rr):self.paths(ph,r,k[j],[None,*[b for b in range(4) if b!=k[j]]])
        assert len({c['episodes'] for c in self.bill.values()})==1
        out=dict(i=self.i,world=self.s.world,keep=self.kept,cost=self.cost,bill=self.bill);log(self.f,'end',**out)
        return out
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:s=Study(i,f).run()
        save(R/f'{i}.json',s);print('finished',i,s['cost'],flush=True);return i
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(P/'run1/exit.json')['complete'];R.mkdir();st=time.monotonic()
    paths=[Path(__file__),E/'contract.json',E/'MODEL.md',ROOT/'src/rfl_scoped_contrast_feedback_v347/__init__.py',P/'run346.py',P/'run1/exit.json',prev.P/'run344.py',Path(v.__file__)]
    for i in C['sources']:
        paths.extend([P/'run1'/f'{i}{ext}' for ext in ('.json','_basis.npz','_student_2304.npz')])
        for sub,exts in [(prev.P,('.json','_common.npz','_ask_F.npz','_F_opening.npz','_F_verify.npz')),(prev.old.P,('.json','_D_final.npz','_D_verify.npz'))]:
            paths.extend(sub/'run1'/f'{i}{e}' for e in exts)
    save(R/'start.json',dict(utc=m.utc(),pins={p.relative_to(ROOT).as_posix():v.digest(p) for p in paths}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as p:list(p.map(work,C['sources']))
        ok=True
    finally:
        ids=[i for i in C['sources'] if (R/f'{i}.json').exists()];cost=Counter()
        for i in ids:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and ids==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=ids,cost=cost,seconds=time.monotonic()-st,utc=m.utc()))
        if ids==C['sources']:assert ok
if __name__=='__main__':main()
