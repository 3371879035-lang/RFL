"""Prospective learning plus a locked late-action panel in the existing dispatcher."""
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
PRE = E.parent/'live_reopen_practice_v352'
sys.path[:0] = [str(PRE),str(ROOT/'src')]
import run352 as prev
from run352 import p, old, read, save, log, load, snapshot, timer_x, legacy_tight, path_key
from rfl_verified_action_challenger_v350 import Challenger
from rfl_scoped_contrast_feedback_v347 import option, utility
from rfl_live_reopen_practice_v352 import Learner as SnapshotHead, inputs
from rfl_reopen_candidate_coverage_v353 import Learner, ambiguity, expectation, nominate, order_trial

C = read(E/'contract.json')
R = E/'run1'
LAST = C['stages'][-1]
METHODS = ('F','A2','A3','U3')
APP = ('S','K','P','X','O',*(a+str(LAST) for a in METHODS))

class Study(p.Study):
    stage = old.Study.stage
    proposal = prev.Study.proposal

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
        self.X352 = SnapshotHead(self.seed,prev.C['lr'])
        load(self.X352.net,prev.R/f'{i}_X_{prev.LAST}.npz')
        self.heads = {a:Learner(self.seed,C['lr']) for a in ('A','U')}
        self.rng = np.random.default_rng(self.seed*59+37)
        self.bill = {a:Counter() for a in ('A','U')}
        log(f,'origin',i=i,world=s.world,seed=self.seed,kept349=self.kept349,
            parameters=sum(q.numel() for q in self.heads['A'].net.parameters()))

    def begin(self,ph,ids,practice):
        panel = ids[::C['panel_stride']] if ph.startswith('held') else []
        ep,op,k,x,h,p0,g = self.open(ids)
        early = self.stage(0,x,h,p0,k,g)
        ts = self.timers['A'].guess(timer_x(x,h,g,early['b'],early['q']))[0]-1
        s0,_,_ = self.proposal(early)
        older = None
        if not practice and self.kept349=='K':
            older = [option(v0)[0] for v0 in self.early_choices([dict(ko=ka) for _,ka in op],x)]
        log(self.f,'open',ph=ph,ids=ids,panel=panel,op=op,goal=g.tolist(),slot=ts.tolist(),primary=early['b'].tolist(),
            planned=s0.tolist(),older=older)
        used = np.flatnonzero((ts==1)|((ts==0)&(s0<0))) if practice else np.arange(len(ids))
        arr,k1,raw = self.reached([ep[j] for j in used],[op[j] for j in used])
        late = self.stage(1,raw,h[used],p0[used],k1,g[used])
        s1,c,prob = self.proposal(late)
        cohort = np.full(len(used),-1)
        cohort[(ts[used]==0)&(s0[used]<0)] = 0
        cohort[(ts[used]==1)&(s1<0)] = 1
        at = np.flatnonzero(cohort>=0)
        j = used[at]
        x = inputs(raw[at],h[j],g[j],c[at],cohort[at],None,'X')
        pl = np.where(late['adv']>0.,late['b'],-1)
        log(self.f,'arrive',ph=ph,ids=[ids[j] for j in used],obs=arr,nominal=k1.tolist(),primary=late['b'].tolist(),
            choice_P=pl.tolist(),planned=s1.tolist(),fixed=c.tolist(),cohort=cohort.tolist())
        return dict(ep=ep,op=op,g=g,ts=ts,s0=s0,primary0=early['b'],older=older,arr=arr,used=used,
                    cohort=cohort,at=at,s1=s1,p1=pl,k=k1[at],primary=late['b'][at],fixed=c[at],
                    old=prob[at],x=x,panel=set(panel))

    def train(self,ids,count):
        f = self.begin('practice',ids,True)
        goodness = ambiguity(self.heads['A'].predict(f['x']))
        rows = [order_trial(q,int(k),self.rng) for q,k in zip(goodness,f['k'])]
        log(self.f,'trials',ph='practice',ids=[ids[f['used'][q]] for q in f['at']],directions=goodness.tolist(),plans=rows)
        ix = {q:j for j,q in enumerate(f['at'])}
        values = {a:[] for a in ('A','U')}
        for q,j in enumerate(f['used']):
            r,op,arr = ids[j],f['op'][j],f['arr'][q]
            b = self.path(r,'practice',None,f['ep'][j],op,arr)
            for a in self.bill:
                self.bill[a].update(episodes=1,steps=b[1])
            if q in ix:
                plan = rows[ix[q]]
                facts = {u:self.extra(r,'practice',(1,u),op,arr,b) for u in sorted({plan['A'],plan['U']})}
                for a in self.bill:
                    y = facts[plan[a]]
                    values[a].append(utility(b[0],y[0],f['g'][j]))
                    self.bill[a].update(episodes=1,steps=y[1],paired=1)
        effects, losses = {}, {}
        for a,head in self.heads.items():
            y = np.asarray(values[a],dtype=int)
            w = np.array([z['w'] if a=='A' else 1. for z in rows],dtype='f')
            moves = np.array([z[a] for z in rows],dtype=int)
            losses[a] = head.learn(f['x'],moves,y,w,C['updates'],C['batch'])
            effects[a] = np.bincount(y+1,minlength=3).tolist()
            if count in C['stages']:
                snapshot(head.net,R/f'{self.i}_{a}_{count}.npz')
        log(self.f,'fit',count=count,effects=effects,loss=losses,bill=self.bill)

    def evaluate(self,stage):
        snaps = {}
        for t in (C['stages'] if stage=='held' else (LAST,)):
            for a in ('A','U'):
                h = Learner(self.seed,C['lr'])
                load(h.net,R/f'{self.i}_{a}_{t}.npz')
                snaps[a,t] = h
        total = Counter()
        for tier in ('near','tight'):
            ph = stage+'_'+tier
            ids = self.ids[ph]
            f = self.begin(ph,ids,False)
            ix = {q:j for j,q in enumerate(f['at'])}
            c = f['fixed']
            X,O = self.X352.predict(f['x']),f['old']
            books = {k:v.tolist() for k,v in dict(X=X,O=O).items()}
            grid = {}
            offers = dict(X=c,O=c)
            do = dict(X=expectation(X)>0.,O=expectation(O)>0.)
            ar = np.arange(len(c))
            for t in (C['stages'] if stage=='held' else (LAST,)):
                for view in ('A','U'):
                    q = snaps[view,t].predict(f['x'])
                    grid[view+str(t)] = q.tolist()
                    val = expectation(q)
                    moves = {'U3':nominate(val,f['k'],c)} if view=='U' else dict(
                        F=c,A2=nominate(val,f['k'],c,f['primary']),A3=nominate(val,f['k'],c))
                    for a,b in moves.items():
                        key = a+str(t)
                        offers[key] = b
                        do[key] = val[ar,b]>0.
                    if view=='A' and t==LAST:
                        offers['Aplus'] = nominate(q[:,:,2],f['k'],c)
            log(self.f,'seal',ph=ph,ids=[ids[j] for j in f['at']],offers={a:b.tolist() for a,b in offers.items()},
                choose={a:b.tolist() for a,b in do.items()},old=books,grid=grid)
            for j,r in enumerate(ids):
                t = int(f['ts'][j])
                op,arr = f['op'][j],f['arr'][j]
                S = None if t<0 else path_key(t,f['s0'][j] if t==0 else f['s1'][j])
                P = None if t<0 else path_key(t,f['primary0'][j] if t==0 else f['p1'][j])
                K = None if self.kept349=='B' else (p.playkey(0,f['older'][j]) if f['older'] is not None else P)
                q = ix.get(j)
                picks = {a:(1,int(offers[a][q])) if q is not None and yes[q] else S for a,yes in do.items()}
                picks.update(S=S,P=P,K=K)
                keys = set(picks.values())-{None}
                if q is not None and r in f['panel']:
                    keys.update((1,b) for b in range(4) if b!=f['k'][q])
                base = self.path(r,ph,None,f['ep'][j],op,arr)
                facts = {None:base,**{k:self.extra(r,ph,k,op,arr,base) for k in sorted(keys)}}
                if stage=='validation':
                    for a in APP:
                        total[a] += utility(base[0],facts[picks[a]][0],f['g'][j])
        if stage=='validation':
            self.keep = max(APP,key=total.get)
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
    assert read(prev.R/'exit.json')['complete']
    R.mkdir()
    start = time.monotonic()
    pins = [Path(__file__),E/'contract.json',E/'MODEL.md',E/'test_model.py',
            ROOT/'src/rfl_reopen_candidate_coverage_v353/__init__.py',prev.R/'exit.json',
            *(ROOT/q for q in read(prev.R/'start.json')['pins']),
            *(prev.R/f'{i}_X_{prev.LAST}.npz' for i in C['sources'])]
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
