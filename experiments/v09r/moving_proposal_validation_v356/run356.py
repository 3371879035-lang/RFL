"""Moving proposals with separate, prospective validation practice."""
import gzip
import io
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import torch

E=Path(__file__).resolve().parent
ROOT=E.parents[2]
PRE=E.parent/'revisable_proposal_v355'
sys.path[:0]=[str(PRE),str(ROOT/'src')]
import run355 as previous
from run355 import ancestor,p,old,v352,v353,read,save,log,load,snapshot,legacy_tight,path_key
from rfl_verified_action_challenger_v350 import Challenger
from rfl_scoped_contrast_feedback_v347 import utility
from rfl_live_reopen_practice_v352 import Learner as XHead
from rfl_reopen_candidate_coverage_v353 import Learner as ProposalHead
from rfl_own_proposal_trial_v354 import Learner as Calibrator,features
from rfl_revisable_proposal_v355 import Learner,offers,value
from rfl_moving_proposal_validation_v356 import matching,practice_book

C=read(E/'contract.json')
R=E/'run1'
LAST=C['stages'][-1]
KEEP=('S','K','P','X','U4','R5','Z',*(a+str(LAST) for a in 'GVE'))

class Study(previous.Study):
    def __init__(self,i,f):
        p.Study.__init__(self,i,io.StringIO())
        self.f=f
        self.seed=C['seed']+i
        s=self.s
        s.seed=self.seed
        s.arena=old.v.ChangingArena(self.seed)
        s.arena.set_world(s.world)
        s.modes={}
        self.ids={}
        for j,(ph,(start,n)) in enumerate(C['banks'].items()):
            bags=[s.arena.allocate(start+h*C['stride'],n,z) for h,z in enumerate(C['zones'])]
            ids=self.ids[ph]=[r for row in zip(*bags) for r in row]
            s.modes.update(zip(ids,old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(ids)),strict=True))
            if ph.endswith('_tight'):
                for r in ids:
                    s.arena.specs[r]=legacy_tight(s.arena.specs[r])
        for a in ('N','W'):
            load(self.proposers[a].net,p.R/f'{i}_actor_{a}.npz')
        load(self.timers['A'].net,p.R/f'{i}_A_4608.npz')
        self.prior350=Challenger(self.seed,old.C['lr'])
        load(self.prior350.net,old.R/f'{i}_A_{old.LAST}.npz')
        self.kept349=read(p.R/f'{i}.json')['keep']['A']
        self.X352=XHead(self.seed,v352.C['lr'])
        load(self.X352.net,v352.R/f'{i}_X_{v352.LAST}.npz')
        self.priors={'A':ProposalHead(self.seed,v353.C['lr'])}
        load(self.priors['A'].net,v353.R/f'{i}_A_{v353.LAST}.npz')
        self.calibrators={a:Calibrator(self.seed,ancestor.C['lr']) for a in 'FU'}
        for a,q in self.calibrators.items():
            load(q.net,ancestor.R/f'{i}_{a}_{ancestor.LAST}.npz')
        self.G=Learner(self.seed,C['lr'])
        self.frozen={a:Learner(self.seed,C['lr']) for a in ('Z','R5')}
        for a,h in [('U',self.G),('U',self.frozen['Z']),('R',self.frozen['R5'])]:
            load(h.net,previous.R/f'{i}_{a}_{previous.LAST}.npz')
        self.checkers={a:Calibrator(self.seed,C['lr']) for a in 'VE'}
        self.rng=np.random.default_rng(self.seed*59+37)
        self.rank=np.random.default_rng(self.seed*67+7)
        self.bill={a:Counter() for a in 'BGVE'}
        log(f,'origin',i=i,world=s.world,seed=self.seed,kept349=self.kept349,
            parameters=dict(G=sum(q.numel() for q in self.G.net.parameters()),
                            V=sum(q.numel() for q in self.checkers['V'].net.parameters())))

    def train(self,ids,count):
        f=self.begin('practice',ids,True)
        x,b0,old_q,prior,_,_=self.beliefs(f)
        current=self.G.predict(x,old_q,prior,b0)[1]
        start=self.frozen['Z'].predict(x,old_q,prior,b0)[1]
        new=offers(current,f['k'],b0)
        starts=offers(start,f['k'],b0)
        rows=practice_book(f['cohort'][f['at']],f['g'][f['used'][f['at']]],f['k'],b0,new,self.rng)
        log(self.f,'practice_seal',ph='practice',ids=[ids[f['used'][q]] for q in f['at']],reference=b0.tolist(),safe=prior[:,:,2].tolist(),
            move=new.tolist(),initial=starts.tolist(),grid=current.tolist(),start_safe=start[:,:,2].tolist(),plan=rows)
        books={f['at'][r['G']]:r for r in rows if r['G'] is not None}
        checks={f['at'][r['V']]:r for r in rows if r['V'] is not None}
        y0,y1={},{}
        checked={a:{} for a in 'VE'}
        for q,j in enumerate(f['used']):
            r,op,arr=ids[j],f['op'][j],f['arr'][q]
            bg=self.path(r,'practice',None,f['ep'][j],op,arr)
            self.bill['B'].update(episodes=1,steps=bg[1])
            if q in books:
                row=books[q]
                k=row['G']
                y=self.extra(r,'practice',(1,int(b0[k])),op,arr,bg)
                z=self.extra(r,'practice',(1,row['alternate']),op,arr,bg)
                y0[k],y1[k]=utility(bg[0],y[0],f['g'][j]),utility(bg[0],z[0],f['g'][j])
                self.bill['G'].update(episodes=2,steps=y[1]+z[1],positions=1)
            if q in checks:
                row=checks[q]
                fact={k:self.extra(r,'practice',(1,k),op,arr,bg) for k in sorted({row['checked'],row['uniform']})}
                for a,key in [('V','checked'),('E','uniform')]:
                    y=fact[row[key]]
                    checked[a][row['V']]=utility(bg[0],y[0],f['g'][j])
                    self.bill[a].update(episodes=1,steps=y[1],positions=1)
        G=[r for r in rows if r['G'] is not None]
        V=[r for r in rows if r['V'] is not None]
        g=np.array([r['G'] for r in G],int)
        v=np.array([r['V'] for r in V],int)
        x0=np.array([y0[k] for k in g],int)
        x1=np.array([y1[k] for k in g],int)
        alt=np.array([r['alternate'] for r in G],int)
        n=C['updates']
        batch=C['batch']
        losses={'G':self.G.fit(x[g],old_q[g],prior[g],alt,x0,x1,np.ones(len(g),'f'),n,batch)}
        effects={'G0':np.bincount(x0+1,minlength=3).tolist(),'G1':np.bincount(x1+1,minlength=3).tolist()}
        for a,key in [('V','checked'),('E','uniform')]:
            m=np.array([r[key] for r in V],int)
            y=np.array([checked[a][k] for k in v],int)
            init=current[v,m]
            losses[a]=self.checkers[a].fit(features(f['x'][v],m,init),init,y,np.ones(len(m),'f'),n,batch)
            effects[a]=np.bincount(y+1,minlength=3).tolist()
        if count in C['stages']:
            for a,h in [('G',self.G),*self.checkers.items()]:
                snapshot(h.net,R/f'{self.i}_{a}_{count}.npz')
        log(self.f,'fit',count=count,effects=effects,loss=losses,bill=self.bill)

    def evaluate(self,stage):
        blind=stage=='blind'
        saved={}
        for t in (C['stages'] if blind else (LAST,)):
            for a,cls in [('G',Learner),('V',Calibrator),('E',Calibrator)]:
                h=cls(self.seed,C['lr'])
                load(h.net,R/f'{self.i}_{a}_{t}.npz')
                saved[a,t]=h
        canon=Counter()
        for tier in ('near','tight'):
            ph=stage+'_'+tier
            ids=self.ids[ph]
            f=self.begin(ph,ids,False)
            x,b0,old_q,prior,q,x354=self.beliefs(f)
            n=np.arange(len(b0))
            probs={'X':self.X352.predict(f['x']),'U4':self.calibrators['U'].predict(x354,q)}
            prop={'X':f['fixed'],'U4':b0}
            grids={}
            for a,h in self.frozen.items():
                d=h.predict(x,old_q,prior,b0)[1]
                m=offers(d,f['k'],b0)
                prop[a],probs[a],grids[a]=m,d[n,m],d
            for t in (C['stages'] if blind else (LAST,)):
                d=saved['G',t].predict(x,old_q,prior,b0)[1]
                m=offers(d,f['k'],b0)
                init=d[n,m]
                k='G'+str(t)
                grids[k],prop[k],probs[k]=d,m,init
                z=features(f['x'],m,init)
                for a in 'VE':
                    k=a+str(t)
                    prop[k]=m
                    probs[k]=saved[a,t].predict(z,init)
            ev={a:value(q) for a,q in probs.items()}
            use={a:z>0. for a,z in ev.items()}
            perm=None
            if blind:
                perm=self.rank.permutation(len(n))
                k=str(LAST)
                use.update(matching(f['cohort'][f['at']],use['V'+k],dict(GM=ev['G'+k],EM=ev['E'+k]),perm))
                prop.update(GM=prop['G'+k],EM=prop['G'+k])
            log(self.f,'seal',ph=ph,ids=[ids[q] for q in f['at']],reference=b0.tolist(),safe=prior[:,:,2].tolist(),
                grids={a:z.tolist() for a,z in grids.items()},prob={a:z.tolist() for a,z in probs.items()},
                offers={a:z.tolist() for a,z in prop.items()},chosen={a:z.tolist() for a,z in use.items()},
                perm=None if perm is None else perm.tolist())
            ix={j:i for i,j in enumerate(f['at'])}
            for j,r in enumerate(ids):
                t=f['ts'][j]
                op,arr=f['op'][j],f['arr'][j]
                S=None if t<0 else path_key(t,f['s0'][j] if t==0 else f['s1'][j])
                P=None if t<0 else path_key(t,f['primary0'][j] if t==0 else f['p1'][j])
                K=None if self.kept349=='B' else (p.playkey(0,f['older'][j]) if f['older'] is not None else P)
                q0=ix.get(j)
                picks={a:(1,int(prop[a][q0])) if q0 is not None and z[q0] else S for a,z in use.items()}
                picks.update(S=S,P=P,K=K)
                want=set(picks.values())-{None}
                if blind and q0 is not None:
                    want.update((1,a) for a in range(4) if a!=f['k'][q0])
                bg=self.path(r,ph,None,f['ep'][j],op,arr)
                facts={None:bg,**{key:self.extra(r,ph,key,op,arr,bg) for key in sorted(want)}}
                if not blind:
                    for a in KEEP:
                        canon[a]+=utility(bg[0],facts[picks[a]][0],f['g'][j])
        if not blind:
            self.keep=max(KEEP,key=canon.get)
            log(self.f,'keep',values=canon,keep=self.keep)

    def run(self):
        rr=[r for row in zip(self.ids['practice_near'],self.ids['practice_tight']) for r in row]
        for j in range(0,len(rr),C['block']):
            self.train(rr[j:j+C['block']],j+C['block'])
        self.evaluate('validation')
        self.evaluate('blind')
        y=dict(i=self.i,world=self.s.world,keep=self.keep,cost=self.cost,bill=self.bill)
        log(self.f,'end',**y)
        return y

def work(i):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            y=Study(i,f).run()
        save(R/f'{i}.json',y)
        print('done',i,y['cost'],flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise

def main():
    assert read(previous.R/'exit.json')['complete']
    R.mkdir()
    start=time.monotonic()
    pins=[Path(__file__),E/'contract.json',E/'MODEL.md',E/'test_model.py',
          ROOT/'src/rfl_moving_proposal_validation_v356/__init__.py',previous.R/'exit.json',
          *(ROOT/q for q in read(previous.R/'start.json')['pins']),
          *(previous.R/f'{i}_{a}_{previous.LAST}.npz' for i in C['sources'] for a in 'RU')]
    save(R/'start.json',dict(utc=old.m.utc(),pins={x.relative_to(ROOT).as_posix():old.v.digest(x) for x in pins}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:
            list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()]
        cost=Counter()
        for i in done:
            cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-start,utc=old.m.utc()))
    assert ok

if __name__=='__main__':
    main()
