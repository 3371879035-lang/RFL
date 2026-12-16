"""Learn a challenge from purchased replies; prospectively run one suggestion at a fixed timing slot."""
from pathlib import Path
import sys,os,io,gzip,time,traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
for z in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[z]='1'
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'learned_observation_timing_v349'
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT/'src'))
import run349 as p
from run349 import v,m,read,save,log,playkey,load,snapshot,timer_x,legacy_tight
from rfl_scoped_contrast_feedback_v347 import utility,option
from rfl_verified_action_challenger_v350 import Challenger,ranked,prep,forecast,take,relation
C=read(E/'contract.json');R=E/'run1';B=C['block'];LAST=C['stages'][-1];AR='AU'
def present(c):return None if c<0 else int(c)
def second(n,k):return [b for b in range(4) if b not in (n,k)]
def score_response(z,p,y,g,t):
    c=relation(p[2],y[2],t);w=utility(z,y[0],g)
    if c==0:assert p[2]==y[2] and p[0]==y[0]
    return c,w
def claimed(z,y,g):return not(z&g) and utility(z,y,g)!=1
class Study(p.Study):
    def __init__(self,i,f):
        super().__init__(i,io.StringIO());assert not self.cost
        self.f=f;self.seed=C['seed']+i;s=self.s;s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(ph,(off,n)) in enumerate(C['banks'].items()):
            bags=[s.arena.allocate(off+h*C['stride'],n,zone) for h,zone in enumerate(C['zones'])]
            rr=[r for row in zip(*bags) for r in row];self.ids[ph]=rr
            s.modes.update(zip(rr,m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True))
            tighter=rr if ph.endswith('_tight') else rr[C['near_roots']:] if ph=='practice' else []
            for r in tighter:s.arena.specs[r]=legacy_tight(s.arena.specs[r])
        for a in ('N','W'):load(self.proposers[a].net,p.R/f'{i}_actor_{a}.npz')
        load(self.timers['A'].net,p.R/f'{i}_A_4608.npz')
        self.kept349=read(p.R/f'{i}.json')['keep']['A'];self.learners={a:Challenger(self.seed,C['lr']) for a in AR};self.bill={a:Counter() for a in AR}
        self.rng=np.random.default_rng(self.seed*67+1);self.heldrng=np.random.default_rng(self.seed*67+2)
        log(f,'origin',i=i,world=s.world,seed=self.seed,K349=self.kept349,K347=self.kept347,K346=self.legacy,older=self.inc,
            params=sum(q.numel() for q in self.learners['A'].net.parameters()))
    def stage(self,t,x,h,p0,k,g):
        b,adv,q,rr=ranked(self.proposers['N' if t==0 else 'W'],x,h,p0,k,g)
        return dict(b=b,adv=adv,q=q,r=rr,f=prep(x,h,np.full(len(k),t),g,b,q),k=k)
    def train(self,ph,ids,step):
        warm=ph=='memory';ep,op,ko,x,h,p0,g=self.open(ids);ts=(np.arange(len(ids))//3)%2
        log(self.f,'root_open',ph=ph,ids=ids,step=step,open=op,slot=ts.tolist(),goal=g.tolist())
        e=self.stage(0,x,h,p0,ko,g);arr,k1,X=self.reached(ep,op);l=self.stage(1,X,h,p0,k1,g)
        var={q:np.where(ts[:,None]>0,l[q],e[q]) if e[q].ndim>1 else np.where(ts>0,l[q],e[q]) for q in ('b','r','k')}
        xx,pp=[np.where(ts[:,None]>0,a,b) for a,b in zip(l['f'],e['f'])];k,p0b=var['k'],var['b']
        n=len(ids);opts=[second(int(p0b[j]),int(k[j])) for j in range(n)];ordinary=[]
        for bb in opts:ordinary.append(int(self.rng.choice(bb)) if not warm and self.rng.random()<C['ordinary'] else None)
        log(self.f,'practice_seal',step=step,arrived=arr,b=p0b.tolist(),r=var['r'].tolist(),ordinary=ordinary)
        base=[];first=[];lab=[];books=[]
        for j,r in enumerate(ids):
            z=self.path(r,ph,None,ep[j],op[j],arr[j])
            a=self.extra(r,ph,(int(ts[j]),int(p0b[j])),op[j],arr[j],z)
            rr,u=score_response(z[0],z,a,int(g[j]),int(ts[j]))
            lab.append((u+1)*3+rr);base.append(z);first.append(a)
            self.charge(z[1]);self.charge(a[1])
        prob=None
        if not warm:
            A,c,y=self.learners['A'].table(xx,pp);_,_,_,gain=forecast(A,c,y,k,p0b);prob=gain
        for j,r in enumerate(ids):
            z=base[j];a=first[j];gg=int(g[j]);t=int(ts[j]);bb=opts[j];elig=claimed(z[0],a[0],gg)
            rec={'r':r,'anchor':lab[j],'eligible':elig,'ord':ordinary[j]}
            if warm:
                rec.update(A=bb,U=bb,weights={'A':[1.,1.],'U':[1.,1.]})
            else:
                pA=None;un=None;blind=None;tie=[];chosen={};weights={}
                if elig:
                    # One RNG draw even when already promised ordinary practice; support calculation includes it.
                    tie=self.rng.permutation(bb).tolist();pA=max(tie,key=lambda b:prob[j,b,lab[j]])
                    un=int(self.rng.choice(bb));blind=bool(self.rng.random()<C['blind'])
                    if ordinary[j] is not None:chosen={a0:[ordinary[j]] for a0 in AR}
                    else:chosen=dict(A=[un if blind else pA],U=[un])
                    tot=C['ordinary']/2+(1-C['ordinary'])*(C['blind']/2+(1-C['blind'])*(chosen['A'][0]==pA))
                    weights=dict(A=[.5/tot],U=[1.])
                elif ordinary[j] is not None:
                    chosen={a0:[ordinary[j]] for a0 in AR};weights={a0:[1/C['ordinary']] for a0 in AR}
                else:
                    chosen={a0:[] for a0 in AR};weights={a0:[] for a0 in AR}
                rec.update(chosen,weights=weights,fav=pA,un=un,blind=blind,tie=tie,
                           prediction=None if not elig else [float(prob[j,b,lab[j]]) for b in bb])
            books.append(rec)
        log(self.f,'trial_seal',step=step,rows=books)
        results={a:[np.full((n,2),-1,int) for _ in range(3)]+[np.zeros((n,2),float)] for a in AR}
        for j,row in enumerate(books):
            fact={};t=int(ts[j]);r=ids[j];z=base[j];a=first[j]
            for arm in AR:
                for u,b in enumerate(row[arm]):
                    if b not in fact:fact[b]=self.extra(r,ph,(t,b),op[j],arr[j],z)
                    y=fact[b];c,w=score_response(z[0],a,y,int(g[j]),t)
                    for vv,datum in zip(results[arm],(b,c,w+1,row['weights'][arm][u])):vv[j,u]=datum
                    self.charge(y[1],arm)
        loss={}
        for a,n in self.learners.items():
            n.add(xx,pp,lab,*results[a]);loss[a]=n.fit(C['warm_steps'] if warm else C['steps'],C['batch'])
            if step in C['stages']:snapshot(n.net,R/f'{self.i}_{a}_{step}.npz')
        log(self.f,'fit',step=step,loss=loss,bill=self.bill)
    def revisions(self,models,j,stage):
        h,lp=stage['f'];k,b,rr=[stage[q] for q in ('k','b','r')]
        out=dict(P=b.copy() if j==0 else np.where(stage['adv']>0,b,-1))
        saved={}
        for (a,t),n in models.items():
            f,c,y=n.table(h,lp);u,q,q1,fs=forecast(f,c,y,k,b);d=take(b,q1,u,q[np.arange(len(q1)),q1])
            out[a+str(t)]=d;saved[a,t]=(f,c,y,u,q,q1,fs)
            if t==LAST:out[a+'c']=q1
            if a=='A' and t==LAST:
                out['S']=np.where(u>0,b,-1)
                out['R']=take(b,rr,u,q[np.arange(len(rr)),rr])
        return out,saved
    def diagnose(self,pred,j,la,alt,bb):
        a,c,y,_,_,best,fg=pred
        sa=fg[j,:,la];cond=a[j,la//3*3:la//3*3+3]
        terminal=fg[j,:,la//3*3:la//3*3+3]@(cond/cond.sum())
        return dict(F=int(max(alt,key=lambda b:(sa[b],-b))),T=int(max(alt,key=lambda b:(terminal[b],-b))),X=int(best[j]),U=int(self.heldrng.choice(alt)),R=int(bb))
    def evaluate(self,kind):
        held=kind=='held';total={a:0 for a in ('K','P','B',*AR)}
        models={}
        for step in C['stages'] if held else (LAST,):
            for a in AR:
                n=Challenger(self.seed,C['lr']);load(n.net,R/f'{self.i}_{a}_{step}.npz');models[a,step]=n
        for tier in ('near','tight'):
            ph=kind+'_'+tier;ids=self.ids[ph]
            ep,op,ko,x,h,p0,g=self.open(ids);e=self.stage(0,x,h,p0,ko,g)
            sc=self.timers['A'].guess(timer_x(x,h,g,e['b'],e['q']))[0];ts=sc-1
            e0,pe=self.revisions(models,0,e)
            ancestor=[option(v0)[0] for v0 in self.early_choices([dict(ko=v0) for _,v0 in op],x)]
            log(self.f,'early_seal',ph=ph,ids=ids,open=op,goal=g.tolist(),slot=ts.tolist(),
                primary=e['b'].tolist(),runner=e['r'].tolist(),ancestor=ancestor,early={a:b.tolist() for a,b in e0.items()})
            if self.kept349=='K':target=ancestor;Kt=[-1 if bb is None else 0 for bb in target]
            else:target=None;Kt=None
            arr,k1,X=self.reached(ep,op);l=self.stage(1,X,h,p0,k1,g);l0,pl=self.revisions(models,1,l)
            log(self.f,'arrival_seal',ph=ph,arrived=arr,primary=l['b'].tolist(),runner=l['r'].tolist(),late={a:b.tolist() for a,b in l0.items()})
            for j,r in enumerate(ids):
                t=int(ts[j]);ref=self.path(r,ph,None,ep[j],op[j],arr[j]);native={None:ref}
                def buy(key):
                    if key not in native:native[key]=self.extra(r,ph,key,op[j],arr[j],ref)
                    return native[key]
                if t==-1:slots={a:None for a in e0};allchosen=[]
                else:
                    ps=(e,l)[t];pp=(pe,pl)[t];k=int(ps['k'][j]);b=int(ps['b'][j]);bv=(t,b);slots={a:playkey(t,present(bb[j])) for a,bb in (e0,l0)[t].items()}
                    if held:
                        first=buy(bv);rr,u=score_response(ref[0],ref,first,int(g[j]),t);elig=claimed(ref[0],first[0],int(g[j]))
                        if elig:
                            diag=self.diagnose(pp['A',LAST],j,(u+1)*3+rr,second(b,k),ps['r'][j])
                            log(self.f,'held_trial_seal',r=r,anchor=(u+1)*3+rr,options=diag)
                        allchosen=[(t,b0) for b0 in range(4) if b0!=k]
                    else:allchosen=[]
                key=(None if self.kept349=='B' else playkey(Kt[j],target[j]) if target is not None else slots['P'])
                slots['K']=key;slots['B']=None
                pick=(slots[a] for a in ('K','P','B',*[a+str(LAST) for a in AR])) if not held else slots.values()
                picks={b for b in pick if b is not None}|set(allchosen)
                if held and j%C['oracle_stride']==0:picks|={(t0,b) for t0,kk in ((0,ko[j]),(1,k1[j])) for b in range(4) if b!=kk}
                for b0 in sorted(picks):buy(b0)
                if not held:
                    z=ref[0];gg=int(g[j]);total['K']+=utility(z,native[key][0],gg);total['P']+=utility(z,native[slots['P']][0],gg)
                    for a in AR:
                        bb=slots[a+str(LAST)];total[a]+=utility(z,native[bb][0],gg)
                        for kk in (key,slots['P'],None,bb):self.charge(native[kk][1],a)
        if kind=='validation':
            self.keep={a:max(('K','P','B',a),key=total.get) for a in AR};log(self.f,'keep',values=total,keep=self.keep)
    def run(self):
        self.train('memory',self.ids['memory'],0)
        rr=self.ids['practice']
        for j in range(0,len(rr),B):self.train('practice',rr[j:j+B],j+B)
        self.evaluate('validation');self.evaluate('held')
        assert self.bill['A']['episodes']==self.bill['U']['episodes']
        out=dict(i=self.i,world=self.s.world,keep=self.keep,bill=self.bill,cost=self.cost);log(self.f,'end',**out);return out
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:y=Study(i,f).run()
        save(R/f'{i}.json',y);print('done',i,y['cost'],flush=True);return i
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(p.R/'exit.json')['complete'];R.mkdir();st=time.monotonic()
    pp=[Path(__file__),E/'contract.json',E/'MODEL.md',ROOT/'src/rfl_verified_action_challenger_v350/__init__.py',p.R/'exit.json',*(ROOT/q for q in read(p.R/'start.json')['pins'])]
    for i in C['sources']:pp.extend(p.R/f'{i}{s}' for s in ('.json','_A_4608.npz','_actor_N.npz','_actor_W.npz'))
    save(R/'start.json',dict(utc=m.utc(),pins={x.relative_to(ROOT).as_posix():v.digest(x) for x in pp}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];cost=Counter()
        for i in done:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-st,utc=m.utc()))
        if done==C['sources']:assert ok
if __name__=='__main__':main()
