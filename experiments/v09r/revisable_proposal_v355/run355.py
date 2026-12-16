"""Prospective old/challenger comparison, then actual proposal revision."""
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
PRE=E.parent/'own_proposal_trial_v354'
sys.path[:0]=[str(PRE),str(ROOT/'src')]
import run354 as ancestor
from run354 import p,old,v352,previous as v353,read,save,log,load,snapshot,legacy_tight,path_key
from rfl_verified_action_challenger_v350 import Challenger
from rfl_scoped_contrast_feedback_v347 import utility
from rfl_live_reopen_practice_v352 import Learner as XHead
from rfl_reopen_candidate_coverage_v353 import Learner as ProposalHead
from rfl_own_proposal_trial_v354 import Learner as Calibrator
from rfl_revisable_proposal_v355 import Learner,grid,inputs,matching,offers,plans,value

C=read(E/'contract.json')
R=E/'run1'
LAST=C['stages'][-1]
TYPES=('R','RF','U','UF')
KEEP=('S','K','P','X','F4','U4','Z',*(a+str(LAST) for a in TYPES))

class Study(ancestor.Study):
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
        self.heads={a:Learner(self.seed,C['lr']) for a in 'RU'}
        self.rng=np.random.default_rng(self.seed*59+37)
        self.rank=np.random.default_rng(self.seed*67+7)
        self.bill={a:Counter() for a in 'RU'}
        log(f,'origin',i=i,world=s.world,seed=self.seed,kept349=self.kept349,
            params=sum(q.numel() for q in self.heads['R'].net.parameters()))

    def beliefs(self,f):
        prior,b,q,x354=self.proposed(f)
        old_q=self.calibrators['F'].predict(x354,q)
        x=inputs(f['x'],b,old_q)
        return x,b,old_q,prior,q,x354

    def train(self,ids,count):
        f=self.begin('practice',ids,True)
        x,b,old_q,prior,_,_=self.beliefs(f)
        _,_,base=grid(np.zeros((len(b),39),dtype='f'),old_q,prior,b)
        gain=base if count==C['block'] else self.heads['R'].predict(x,old_q,prior,b)[2]
        rows=plans(f['cohort'][f['at']],f['g'][f['used'][f['at']]],f['k'],b,gain,base,self.rng)
        log(self.f,'practice_seal',ph='practice',ids=[ids[f['used'][q]] for q in f['at']],reference=b.tolist(),
            safe=prior[:,:,2].tolist(),gain=gain.tolist(),base=base.tolist(),plan=rows)
        book={f['at'][r['at']]:r for r in rows}
        Y0,Y1={}, {a:{} for a in 'RU'}
        for q,j in enumerate(f['used']):
            r,op,arr=ids[j],f['op'][j],f['arr'][q]
            bg=self.path(r,'practice',None,f['ep'][j],op,arr)
            for a in 'RU':
                self.bill[a].update(episodes=1,steps=bg[1])
            if q in book:
                pt=book[q]
                y=self.extra(r,'practice',(1,pt['b']),op,arr,bg)
                Y0[pt['at']]=utility(bg[0],y[0],f['g'][j])
                alts={c:self.extra(r,'practice',(1,c),op,arr,bg) for c in sorted({pt['R'],pt['U']})}
                for a in 'RU':
                    z=alts[pt[a]]
                    Y1[a][pt['at']]=utility(bg[0],z[0],f['g'][j])
                    self.bill[a].update(episodes=2,steps=y[1]+z[1],comparisons=1,requests=2)
        sample=np.array([r['at'] for r in rows],dtype=int)
        ref=np.array([Y0[i] for i in sample],dtype=int)
        losses,counts={}, {'old':np.bincount(ref+1,minlength=3).tolist()}
        for a,model in self.heads.items():
            move=np.array([r[a] for r in rows],dtype=int)
            observed=np.array([Y1[a][i] for i in sample],dtype=int)
            w=np.array([r['w'] if a=='R' else 1. for r in rows],dtype='f')
            losses[a]=model.fit(x[sample],old_q[sample],prior[sample],move,ref,observed,w,C['updates'],C['batch'])
            counts[a]=np.bincount(observed+1,minlength=3).tolist()
            if count in C['stages']:
                snapshot(model.net,R/f'{self.i}_{a}_{count}.npz')
        log(self.f,'fit',count=count,effects=counts,loss=losses,bill=self.bill)

    def evaluate(self,stage):
        blind=stage=='blind'
        snaps={}
        for t in (C['stages'] if blind else (LAST,)):
            for arm in 'RU':
                m=Learner(self.seed,C['lr'])
                load(m.net,R/f'{self.i}_{arm}_{t}.npz')
                snaps[arm+str(t)]=m
        totals=Counter()
        for tier in ('near','tight'):
            ph=stage+'_'+tier
            ids=self.ids[ph]
            f=self.begin(ph,ids,False)
            x,b,old_q,prior,q,x354=self.beliefs(f)
            ar=np.arange(len(b))
            stats={'X':self.X352.predict(f['x']),'F4':old_q,'U4':self.calibrators['U'].predict(x354,q)}
            prop={'X':f['fixed'],'F4':b,'U4':b}
            grids={'Z':grid(np.zeros((len(b),39),dtype='f'),old_q,prior,b)[1]}
            grids.update({arm:model.predict(x,old_q,prior,b)[1] for arm,model in snaps.items()})
            for arm,l in grids.items():
                v=offers(l,f['k'],b)
                prop[arm],stats[arm]=v,l[ar,v]
                if arm!='Z':
                    fix=arm[0]+'F'+arm[1:]
                    prop[fix],stats[fix]=b,l[ar,b]
            ev={a:value(q) for a,q in stats.items()}
            use={a:v>0. for a,v in ev.items()}
            perm=None
            if blind:
                perm=self.rank.permutation(len(b))
                k=str(LAST)
                use.update(matching(f['cohort'][f['at']],use['R'+k],
                    dict(RFm=ev['RF'+k],Um=ev['U'+k]),perm))
                prop.update(RFm=b,Um=prop['U'+k])
            log(self.f,'seal',ph=ph,ids=[ids[q] for q in f['at']],reference=b.tolist(),safe=prior[:,:,2].tolist(),
                grids={a:q.tolist() for a,q in grids.items()},prob={a:q.tolist() for a,q in stats.items()},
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
                        totals[a]+=utility(bg[0],facts[picks[a]][0],f['g'][j])
        if not blind:
            self.keep=max(KEEP,key=totals.get)
            log(self.f,'keep',values=totals,keep=self.keep)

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
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf-8',compresslevel=1) as f:
            y=Study(i,f).run()
        save(R/f'{i}.json',y)
        print('done',i,y['cost'],flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise

def main():
    assert read(ancestor.R/'exit.json')['complete']
    R.mkdir()
    start=time.monotonic()
    pins=[Path(__file__),E/'contract.json',E/'MODEL.md',E/'test_model.py',
          ROOT/'src/rfl_revisable_proposal_v355/__init__.py',ancestor.R/'exit.json',
          *(ROOT/q for q in read(ancestor.R/'start.json')['pins']),
          *(ancestor.R/f'{i}_{a}_{ancestor.LAST}.npz' for i in C['sources'] for a in 'FU')]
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
