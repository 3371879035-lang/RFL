"""Reopen a previously declined suggestion from an actual natural transition."""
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
    os.environ[k] = '1'
import numpy as np
import torch

E = Path(__file__).resolve().parent
ROOT = E.parents[2]
PRE = E.parent/'paired_revision_learning_v351'
sys.path[:0] = [str(PRE),str(ROOT/'src')]
import run351 as parent
from run351 import p, old, read, save, log, load, snapshot, timer_x, legacy_tight, path_key
from rfl_verified_action_challenger_v350 import Challenger, forecast
from rfl_scoped_contrast_feedback_v347 import option, utility
from rfl_live_reopen_practice_v352 import VIEWS, Learner, inputs, match, receipt, score

C = read(E/'contract.json')
R = E/'run1'
LAST = C['stages'][-1]
NAT = tuple(a+str(LAST) for a in VIEWS)
KEEP = ('K','P','S','O',*NAT)

class Study(p.Study):
    stage = old.Study.stage

    def __init__(self,i,f):
        super().__init__(i,io.StringIO())
        self.f = f
        self.seed = C['seed']+i
        s = self.s
        s.seed = self.seed
        s.arena = old.v.ChangingArena(self.seed)
        s.arena.set_world(s.world)
        s.modes = {}
        self.ids = {}
        for j,(ph,(start,n)) in enumerate(C['banks'].items()):
            bags = [s.arena.allocate(start+h*C['stride'],n,z) for h,z in enumerate(C['zones'])]
            ids = self.ids[ph] = [r for row in zip(*bags) for r in row]
            s.modes.update(zip(ids,old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(ids)),strict=True))
            if ph.endswith('_tight'):
                for r in ids:
                    s.arena.specs[r] = legacy_tight(s.arena.specs[r])
        for a in ('N','W'):
            load(self.proposers[a].net,p.R/f'{i}_actor_{a}.npz')
        load(self.timers['A'].net,p.R/f'{i}_A_4608.npz')
        self.prior350 = Challenger(self.seed,old.C['lr'])
        load(self.prior350.net,old.R/f'{i}_A_{old.LAST}.npz')
        self.kept349 = read(p.R/f'{i}.json')['keep']['A']
        self.heads = {a:Learner(self.seed,C['lr']) for a in VIEWS}
        self.match_rng = np.random.default_rng(self.seed*67+1)
        self.bill = Counter()
        log(f,'origin',i=i,world=s.world,seed=self.seed,kept349=self.kept349,
            parameters=sum(q.numel() for q in self.heads['L'].net.parameters()))

    def proposal(self,stage):
        a,c,y = self.prior350.table(*stage['f'])
        u,_,n,_ = forecast(a,c,y,stage['k'],stage['b'])
        pair = y[np.arange(len(n)),n]
        prob = np.einsum('nz,nzy->ny',a,pair)
        return np.where(u>0.,stage['b'],-1),n,prob

    def begin(self,ph,ids,practice):
        ep,op,k,x,h,p0,g = self.open(ids)
        early = self.stage(0,x,h,p0,k,g)
        ts = self.timers['A'].guess(timer_x(x,h,g,early['b'],early['q']))[0]-1
        s0,_,_ = self.proposal(early)
        older = None
        if not practice and self.kept349 == 'K':
            older = [option(v0)[0] for v0 in self.early_choices([dict(ko=ka) for _,ka in op],x)]
        log(self.f,'open',ph=ph,ids=ids,op=op,goal=g.tolist(),slot=ts.tolist(),primary=early['b'].tolist(),
            planned=s0.tolist(),older=older)
        used = np.flatnonzero((ts==1)|((ts==0)&(s0<0))) if practice else np.arange(len(ids))
        reached = [ep[j] for j in used]
        arr,k1,raw = self.reached(reached,[op[j] for j in used])
        prev = np.array([receipt(e.trace[-1]) for e in reached])
        late = self.stage(1,raw,h[used],p0[used],k1,g[used])
        s1,nom,prob = self.proposal(late)
        cohort = np.full(len(used),-1)
        cohort[(ts[used]==0)&(s0[used]<0)] = 0
        cohort[(ts[used]==1)&(s1<0)] = 1
        allow = cohort>=0
        jj = used[allow]
        xx = {v:inputs(raw[allow],h[jj],g[jj],nom[allow],cohort[allow],prev[allow],v) for v in VIEWS}
        log(self.f,'arrive',ph=ph,ids=[ids[j] for j in used],obs=arr,receipt=prev.tolist(),nominal=k1.tolist(),
            primary=late['b'].tolist(),choice_P=np.where(late['adv']>0.,late['b'],-1).tolist(),
            planned=s1.tolist(),nominee=nom.tolist(),cohort=cohort.tolist())
        return dict(ep=ep,op=op,g=g,ts=ts,s0=s0,primary0=early['b'],older=older,arr=arr,used=used,
                    cohort=cohort,allow=allow,s1=s1,p1=np.where(late['adv']>0.,late['b'],-1),
                    nom=nom,prob=prob[allow],x=xx)

    def train(self,ids,count):
        t = self.begin('practice',ids,True)
        Y = []
        for q,j in enumerate(t['used']):
            r,op,arr = ids[j],t['op'][j],t['arr'][q]
            z = self.path(r,'practice',None,t['ep'][j],op,arr)
            self.bill.update(episodes=1,steps=z[1])
            if t['allow'][q]:
                c = self.extra(r,'practice',(1,int(t['nom'][q])),op,arr,z)
                self.bill.update(episodes=1,steps=c[1],paired=1)
                Y.append(utility(z[0],c[0],t['g'][j]))
        Y = np.asarray(Y,dtype=int)
        losses = {}
        for v,head in self.heads.items():
            losses[v] = head.learn(t['x'][v],Y,C['updates'],C['batch'])
            if count in C['stages']:
                snapshot(head.net,R/f'{self.i}_{v}_{count}.npz')
        log(self.f,'fit',count=count,effects=np.bincount(Y+1,minlength=3).tolist(),loss=losses,bill=self.bill)

    def evaluate(self,kind):
        model = {}
        for t in (C['stages'] if kind=='held' else (LAST,)):
            for v in VIEWS:
                n = Learner(self.seed,C['lr'])
                load(n.net,R/f'{self.i}_{v}_{t}.npz')
                model[v+str(t)] = n
        total = Counter()
        for tier in ('near','tight'):
            ph = kind+'_'+tier
            ids = self.ids[ph]
            f = self.begin(ph,ids,False)
            jj = np.flatnonzero(f['allow'])
            g = f['cohort'][jj]
            prob = {'O':f['prob']}
            prob.update({a:n.predict(f['x'][a[0]]) for a,n in model.items()})
            vs = {a:score(z) for a,z in prob.items()}
            choices = {a:v>0. for a,v in vs.items()}
            perm = None
            if kind == 'held':
                perm = self.match_rng.permutation(len(jj))
                choices.update(match(g,choices['L'+str(LAST)],{v:vs[v+str(LAST)] for v in VIEWS},C['matched_fraction'],perm))
            log(self.f,'seal',ph=ph,ids=[ids[j] for j in jj],forecast={a:y.tolist() for a,y in prob.items()},
                choices={a:x.tolist() for a,x in choices.items()},perm=None if perm is None else perm.tolist())
            ix = {j:k for k,j in enumerate(jj)}
            for j,r in enumerate(ids):
                t = int(f['ts'][j])
                op,arr = f['op'][j],f['arr'][j]
                S = None if t<0 else path_key(t,f['s0'][j] if t==0 else f['s1'][j])
                P = None if t<0 else path_key(t,f['primary0'][j] if t==0 else f['p1'][j])
                K = None if self.kept349=='B' else (p.playkey(0,f['older'][j]) if f['older'] is not None else P)
                C1 = (1,int(f['nom'][j])) if f['allow'][j] else None
                picks = {a:(C1 if j in ix and take[ix[j]] else S) for a,take in choices.items()}
                picks.update(S=S,P=P,K=K)
                ref = self.path(r,ph,None,f['ep'][j],op,arr)
                keys = sorted(({*picks.values(),C1})-{None})
                facts = {None:ref,**{k:self.extra(r,ph,k,op,arr,ref) for k in keys}}
                if kind=='validation':
                    for a in KEEP:
                        total[a] += utility(ref[0],facts[picks[a]][0],f['g'][j])
        if kind=='validation':
            self.keep = max(KEEP,key=total.get)
            log(self.f,'keep',values=total,keep=self.keep)

    def run(self):
        rr = [r for row in zip(self.ids['practice_near'],self.ids['practice_tight']) for r in row]
        for k in range(0,len(rr),C['block']):
            self.train(rr[k:k+C['block']],k+C['block'])
        self.evaluate('validation')
        self.evaluate('held')
        y = dict(i=self.i,world=self.s.world,keep=self.keep,cost=self.cost,bill=self.bill)
        log(self.f,'end',**y)
        return y

def work(i):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf-8',compresslevel=1) as f:
            y = Study(i,f).run()
        save(R/f'{i}.json',y)
        print('done',i,y['cost'],flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise

def main():
    assert read(parent.R/'exit.json')['complete']
    R.mkdir()
    start = time.monotonic()
    pins = [Path(__file__),E/'contract.json',E/'MODEL.md',E/'test_model.py',
            ROOT/'src/rfl_live_reopen_practice_v352/__init__.py',parent.R/'exit.json',
            *(ROOT/q for q in read(parent.R/'start.json')['pins'])]
    save(R/'start.json',dict(utc=old.m.utc(),pins={x.relative_to(ROOT).as_posix():old.v.digest(x) for x in pins}))
    ok = False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:
            list(pool.map(work,C['sources']))
        ok = True
    finally:
        done = [i for i in C['sources'] if (R/f'{i}.json').exists()]
        cost = Counter()
        for i in done:
            cost.update(read(R/f'{i}.json')['cost'])
        ok = ok and done==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-start,utc=old.m.utc()))
    assert ok

if __name__=='__main__':
    main()
