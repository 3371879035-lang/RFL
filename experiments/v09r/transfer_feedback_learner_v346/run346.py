"""Live curriculum: only observations of paid branches change the student or lesson chooser."""
from pathlib import Path
import sys,os,gzip,json,time,traceback,copy,io
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'future_practice_value_v345'
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT/'src'))
import run345 as prev
from run345 import Basis,Library,Student,decode,code,legal_options,targets,choice,revelation,priority
from rfl_transfer_feedback_learner_v346 import Credit,outcome,predict,values,panel,plan_prob
m,v=prev.m,prev.v
log,read,save=prev.log,prev.read,prev.save
C=read(E/'contract.json');R=E/'run1';AR='LNAFU';BEST=int(C['stages'][-1])
def utility(z,y,g):return -1 if z&~y else int(bool(y&g&~z))
def npread(p):
    with np.load(p) as o:return dict(o.items())
def dump(net,p):
    np.savez_compressed(p,**{k:t.detach().numpy() for k,t in net.state_dict().items()})

class Study(prev.Run):
    def __init__(self,i,f):
        super().__init__(i,io.StringIO())  # reuse only the inherited models and controller; no path runs
        assert not self.cost
        self.f=f;self.bill={a:Counter() for a in AR};self.seed=C['seed']+i;s=self.s
        s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(bank,(off,n)) in enumerate(C['banks'].items()):
            gr=[s.arena.allocate(off+h*C['stride'],n,zone) for h,zone in enumerate(C['zones'])]
            rr=[r for row in zip(*gr) for r in row];self.ids[bank]=rr
            s.modes.update(zip(rr,m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True))
        self.rng=np.random.default_rng(self.seed*71);self.slate_rng=np.random.default_rng(self.seed*71+1);self.probe_rng=np.random.default_rng(self.seed*71+2)
        self.meta=Credit(self.seed,C['lr'],C['pair_loss'])
        self.jlive=read(P/'run1'/f'{i}.json')['kept']['U'];self.jbasis=None
        if self.jlive=='U':
            d=npread(P/'run1'/f'{i}_basis.npz');self.jbasis=object.__new__(Basis);self.jbasis.prior=self.q0
            self.jbasis.mean=d['mean'];self.jbasis.proj=d['proj']
            self.jstudent=Student(len(d['proj'].T)+1,C['ridge'])
            self.jstudent.beta=npread(P/'run1'/f'{i}_student_{BEST}.npz')['U_beta']
        log(f,'origin',i=i,world=s.world,seed=self.seed,prior_K=self.inc,J=self.jlive)
    def data(self,ph):
        rr=self.ids[ph];X,k,pub=self.observe(rr);phi,q=self.basis.encode(X);p0=self.q0.table(X)[0]
        np.savez_compressed(R/f'{self.i}_{ph}_public.npz',rr=rr,X=X,k=k,phi=phi,q=q)
        return rr,X,k,phi,q,p0
    def snapshot(self,stage):
        self.snaps[stage]={a:n.copy() for a,n in self.lo.items()}
        np.savez_compressed(R/f'{self.i}_student_{stage}.npz',**{a+'_'+k:getattr(n,k) for a,n in self.lo.items() for k in ('P','beta')})
    def panel_run(self,ph):
        rr,X,k,f,q,p0=self.data(ph);zz=[];yy=[]
        for j,r in enumerate(rr):
            o=self.paths(ph,r,k[j],[None,*[b for b in range(4) if b!=k[j]]])
            z=o[None][0];y=[z if b==k[j] else o[b][0] for b in range(4)];zz.append(z);yy.append(y)
            if ph=='memory':
                for a in AR:
                    for _,n,_ in o.values():self.charge(a,n)
        return rr,X,k,f,q,p0,np.array(zz),np.array(yy)
    def init(self):
        X,_,_=self.observe(self.ids['memory']);self.basis=Basis(self.q0,X,C['components'])
        np.savez_compressed(R/f'{self.i}_basis.npz',mean=self.basis.mean,proj=self.basis.proj)
        self.memory=self.panel_run('memory');rr,X,k,f,q,p0,z,y=self.memory
        self.L=Library(f,q,k,z,y)
        nn=Student(f.shape[1],C['ridge']);nn.fit_memory(f,q,k,z,y,C['ridge'])
        self.lo={a:nn.copy() for a in AR};self.snapshot(0)
        labels=outcome(z[:,None],y);labels[np.arange(len(k)),k]=-1
        minus=np.full(len(k),-1,dtype=int)
        self.meta.record(X,p0,labels,minus,minus,np.zeros(len(k)))
        loss=self.meta.learn(C['initial_credit_steps'],C['batch'])
        self.frozen=copy.deepcopy(self.meta.net);dump(self.frozen,R/f'{self.i}_credit_0.npz')
        log(self.f,'init_credit',rows=len(k),loss=loss)
    def view(self,data,lo,hi):
        rr,X,k,f,q,p0=data[:6];ss=slice(lo,hi)
        lp=predict(self.meta.net,X[ss],p0[ss]);np0=predict(self.frozen,X[ss],p0[ss])
        return {'L':panel(f[ss],q[ss],k[ss],lp),'N':panel(f[ss],q[ss],k[ss],np0),'A':self.L},rr[ss]
    def question(self,st,x,q,alts,z,py,P,unit=False):
        return values(st,x,q,alts,z,py,P,(1.,) if unit else (2./3.,2.))
    def witness_result(self,j,pre,post,pr,bank):
        rr,X,k,f,q,p0=bank;r=rr[j];a0,g0=decode(pre);a1,g1=decode(post)
        o=self.paths('feedback',r,k[j],[None,a0,a1]);z=o[None][0];ya=o[a0][0];yb=o[a1][0]
        new=utility(z,yb,g1);old=utility(z,ya,g0);d=new-old
        labels=np.full((4,2),-1,dtype=np.int64)
        for b,(y,n,_t) in o.items():
            if b is not None:labels[b]=outcome(z,y)
            for arm,learner in self.lo.items():
                self.charge(arm,n)
                if b is not None:learner.update(f[j],q[j],b,z,y,1.)
        log(self.f,'feedback_measured',r=r,practice=pr,before=pre,after=post,z=z,old_y=ya,new_y=yb,delta=d)
        return j,labels,pre,post,d
    def practice(self):
        self.pr=self.data('practice');fb=self.data('feedback');rr,X,k,f,q,_=self.pr;wr,wX,wk,wf,wq,wp0=fb
        bfirst=self.first.ask(X,k)[0]
        B=C['block'];G=C['blind_fraction']
        for stage,start in enumerate(range(0,len(rr),B),1):
            look,look_ids=self.view(self.memory if start==0 else self.pr,0 if start==0 else max(0,start-2*B),None if start==0 else start)
            ww=slice(start,start+B);ix=np.arange(start,start+B);available=np.ones(B,bool);queued=[]
            pL=predict(self.meta.net,wX[ww],wp0[ww]);pN=predict(self.frozen,wX[ww],wp0[ww])
            log(self.f,'begin_round',j=stage,look=look_ids,practice=rr[ww],later=wr[ww])
            for j in range(start,start+B):
                r=rr[j];b1=int(bfirst[j]);k0=int(k[j]);alt=legal_options(k0,b1)
                blind=bool(self.rng.random()<G);uniform=int(self.rng.choice(alt));log(self.f,'pre',r=r,first=b1,blind=blind,uniform=uniform)
                o=self.paths('practice',r,k0,[None,b1]);z,n0,t0=o[None];y,n1,t1=o[b1];active=bool(targets(z,y))
                for a,n in self.lo.items():
                    self.charge(a,n0);self.charge(a,n1);n.update(f[j],q[j],b1,z,y,1.)
                favored={};chosen={};weights={};score={};goals={};py=None
                if active:
                    py,b,g=self.know(X[j],k0,b1,z,y,t0,t1)
                    for a,n in self.lo.items():
                        ab=b
                        if a in look:
                            res=self.question(n,f[j],q[j],alt,z,py,look[a])
                            ab,score[a]=priority(res,alt,0,b)
                        if a!='U':favored[a]=ab
                        move=uniform if blind or a=='U' else ab
                        chosen[a]=move;weights[a]=1. if a=='U' else .5/(.75 if ab==move else .25)
                        goals[a]=choice(py,None,k0,b1,z,y,move)['g']
                elif blind:chosen={a:uniform for a in AR};weights={a:2. for a in AR}
                log(self.f,'ask',r=r,z=z,y1=y,eligible=active,alt=alt,fav=favored,score=score,selected=chosen,weights=weights,gs=goals,py=None if py is None else py.tolist())
                if not chosen:continue
                old=self.lo['L'].decide(wf[ww],wq[ww],wk[ww]) if active else None
                for b in sorted(set(chosen.values())):o[b]=self.play('practice',r,str(b),b)
                for a,b in chosen.items():
                    yy,ns,_=o[b];self.charge(a,ns);self.lo[a].update(f[j],q[j],b,z,yy,weights[a])
                if active:
                    new=self.lo['L'].decide(wf[ww],wq[ww],wk[ww]);selected=np.flatnonzero((old!=new)&available)
                    if len(selected):
                        u=int(self.slate_rng.choice(selected));i0=int(ix[u]);c0=int(old[u]);c1=int(new[u]);available[u]=False
                        pr={a:[plan_prob(p[u],c).tolist() for c in (c0,c1)] for a,p in (('L',pL),('N',pN))}
                        log(self.f,'schedule',r=r,witness=wr[i0],before=c0,after=c1,among=len(selected),p=pr)
                        queued.append((i0,c0,c1,r))
            log(self.f,'round_sealed',j=stage,witnesses=[wr[w[0]] for w in queued])
            real=[self.witness_result(w,a0,a1,r,fb) for w,a0,a1,r in queued];loss=None
            if real:
                w,t,a0,a1,d=map(list,zip(*real))
                self.meta.record(wX[w],wp0[w],t,a0,a1,d);loss=self.meta.learn(C['round_credit_steps'],C['batch'])
            dump(self.meta.net,R/f'{self.i}_credit_{stage}.npz')
            log(self.f,'round_fit',j=stage,n=len(real),loss=loss,bill=self.bill)
            if start+B in C['stages']:self.snapshot(start+B)
        log(self.f,'trained',bill=self.bill);assert len({a['episodes'] for a in self.bill.values()})==1
    def opening(self,ph):
        rr,X,k,f,q,_=self.data(ph);plans={}
        for stage,ns in self.snaps.items():
            if ph=='whole' and stage!=BEST:continue
            for a,n in ns.items():plans[a+str(stage)]=n.decide(f,q,k)
        kp=np.zeros(len(rr),dtype=int)
        if self.kmodel is not None:
            p=prev.old.predrows(self.kmodel,X,k,self.kcal)
            kp=np.where(p['q'][:,0]>p['q'][:,1],1+2*p['b']+(p['g']==2),0)
        plans['K']=kp
        plans['J']=self.jstudent.decide(*self.jbasis.encode(X),k) if self.jbasis is not None else kp if self.jlive=='K' else np.zeros(len(k),int)
        log(self.f,'sealed',ph=ph,rr=rr,plans={a:x.tolist() for a,x in plans.items()})
        total={a:0 for a in ('B','K','J',*AR)}
        for j,r in enumerate(rr):
            row={a:decode(p[j]) for a,p in plans.items()};o=self.paths(ph,r,k[j],[None,*[b for b,g in row.values()]])
            if ph=='whole':
                for a in ('K','J',*AR):
                    b,g=row[a if a in ('K','J') else a+str(BEST)];total[a]+=utility(o[None][0],o[b][0],g)
                    if a in AR:
                        for bb in (None,row['K'][0],b):self.charge(a,o[bb][1])
        if ph=='whole':
            self.kept={a:max(('K','B',a),key=total.get) for a in AR}
            log(self.f,'keep',score=total,kept=self.kept)
    def probe(self):
        rr,X,k,f,q,_=self.data('probe');one=self.first.ask(X,k)[0];B=C['block']
        look,look_ids=self.view(self.pr,len(self.pr[0])-2*B,None)
        log(self.f,'probe_start',look=look_ids)
        for j,r in enumerate(rr):
            kk=int(k[j]);b1=int(one[j]);alt=legal_options(kk,b1)
            o=self.paths('probe',r,kk,[None,b1]);z,_,t0=o[None];y1,_,t1=o[b1]
            if not targets(z,y1):log(self.f,'probe_skip',r=r,first=b1);continue
            py,b,g=self.know(X[j],kk,b1,z,y1,t0,t1);fav={'F':b,'U':int(self.probe_rng.choice(alt))}
            n=self.snaps[BEST]['U'].copy();n.update(f[j],q[j],b1,z,y1,1.);vs={}
            for a in 'LNA':
                val=self.question(n,f[j],q[j],alt,z,py,look[a],True);fav[a],vs[a]=priority(val,alt,0,b,True)
            log(self.f,'probe_ask',r=r,first=b1,z=z,y1=y1,alt=alt,py=py.tolist(),fav=fav,score=vs)
            self.paths('probe',r,kk,alt)
        log(self.f,'probe_sealed',count=len(rr))
    def run(self):
        self.init();self.practice();self.opening('whole');self.opening('held');self.probe();self.panel_run('judge')
        assert len({c['episodes'] for c in self.bill.values()})==1
        o=dict(i=self.i,world=self.s.world,kept=self.kept,bill=self.bill,cost=self.cost);log(self.f,'end',**o)
        return o
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as ff:o=Study(i,ff).run()
        save(R/f'{i}.json',o);print('done',i,o['cost'],flush=True);return i
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(P/'run1/exit.json')['complete'];R.mkdir();st=time.monotonic()
    pp=[Path(__file__),E/'contract.json',E/'MODEL.md',ROOT/'src/rfl_transfer_feedback_learner_v346/__init__.py',P/'run345.py',P/'run1/exit.json',ROOT/'src/rfl_future_practice_value_v345/__init__.py',Path(v.__file__)]
    for i in C['sources']:
        for sub,exts in [(P,('.json','_basis.npz',f'_student_{BEST}.npz')),(prev.P,('.json','_common.npz','_ask_F.npz','_F_opening.npz','_F_verify.npz')),(prev.old.P,('.json','_D_final.npz','_D_verify.npz'))]:
            pp.extend(sub/'run1'/f'{i}{e}' for e in exts)
    save(R/'start.json',dict(utc=m.utc(),pins={x.relative_to(ROOT).as_posix():v.digest(x) for x in pp}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as p:list(p.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];cost=Counter()
        for i in done:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cost,utc=m.utc(),seconds=time.monotonic()-st))
        if done==C['sources']:assert ok
if __name__=='__main__':main()
