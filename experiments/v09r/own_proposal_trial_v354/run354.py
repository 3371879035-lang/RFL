"""One paid test of our own proposal; subsequent judgment and practice can change."""
import gzip
import io
import os
import sys
import time
import traceback
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np
import torch

E = Path(__file__).resolve().parent
ROOT = E.parents[2]
PRE = E.parent/'reopen_candidate_coverage_v353'
sys.path[:0] = [str(PRE),str(ROOT/'src')]
import run353 as previous
from run353 import p,old,prev as v352,read,save,log,load,snapshot,legacy_tight,path_key,nominate
from rfl_verified_action_challenger_v350 import Challenger
from rfl_scoped_contrast_feedback_v347 import utility
from rfl_live_reopen_practice_v352 import Learner as XHead
from rfl_reopen_candidate_coverage_v353 import Learner as ProposalHead
from rfl_own_proposal_trial_v354 import Learner,features,make_pairs,match,net_value

C = read(E/'contract.json')
R = E/'run1'
LAST = C['stages'][-1]
KEEP = ('S','K','P','X','A3','U3','Z','F'+str(LAST),'U'+str(LAST))

class Study(previous.Study):
    def __init__(self,i,f):
        p.Study.__init__(self,i,io.StringIO())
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
        self.X352 = XHead(self.seed,v352.C['lr'])
        load(self.X352.net,v352.R/f'{i}_X_{v352.LAST}.npz')
        self.priors = {a:ProposalHead(self.seed,previous.C['lr']) for a in 'AU'}
        for a,q in self.priors.items():
            load(q.net,previous.R/f'{i}_{a}_{previous.LAST}.npz')
        self.heads = {a:Learner(self.seed,C['lr']) for a in 'FU'}
        self.rng = np.random.default_rng(self.seed*59+37)
        self.rank = np.random.default_rng(self.seed*67+7)
        self.bill = {a:Counter() for a in 'FU'}
        log(f,'origin',i=i,world=s.world,seed=self.seed,kept349=self.kept349,
            params=sum(q.numel() for q in self.heads['F'].net.parameters()))

    def proposed(self,f):
        raw = self.priors['A'].predict(f['x'])
        a = nominate(raw[:,:,2],f['k'],f['fixed'])
        probs = raw[np.arange(len(a)),a]
        return raw,a,probs,features(f['x'],a,probs)

    def train(self,ids,count):
        f = self.begin('practice',ids,True)
        raw,a,init,x = self.proposed(f)
        current = init if count==C['block'] else self.heads['F'].predict(x,init)
        rows = make_pairs(f['cohort'][f['at']],f['g'][f['used'][f['at']]],a,current,init,self.rng)
        log(self.f,'practice_seal',ph='practice',ids=[ids[f['used'][q]] for q in f['at']],proposal=a.tolist(),
            safe=raw[:,:,2].tolist(),prior=init.tolist(),current=current.tolist(),plan=rows)
        purchases = defaultdict(list)
        for row in rows:
            for arm in 'FU':
                purchases[f['at'][row[arm]]].append(arm)
        loc = {q:j for j,q in enumerate(f['at'])}
        labels = {}
        for q,j in enumerate(f['used']):
            r,op,arr = ids[j],f['op'][j],f['arr'][q]
            b = self.path(r,'practice',None,f['ep'][j],op,arr)
            for arm in 'FU':
                self.bill[arm].update(episodes=1,steps=b[1])
            if q in purchases:
                j0 = loc[q]
                y = self.extra(r,'practice',(1,int(a[j0])),op,arr,b)
                labels[j0] = utility(b[0],y[0],f['g'][j])
                for arm in purchases[q]:
                    self.bill[arm].update(episodes=1,steps=y[1],paired=1)
        effects,loss = {},{}
        for arm,model in self.heads.items():
            at = np.array([r[arm] for r in rows],dtype=int)
            y = np.array([labels[j] for j in at],dtype=int)
            weights = np.array([r['w'] if arm=='F' else 1. for r in rows],dtype='f')
            loss[arm] = model.fit(x[at],init[at],y,weights,C['updates'],C['batch'])
            effects[arm] = np.bincount(y+1,minlength=3).tolist()
            if count in C['stages']:
                snapshot(model.net,R/f'{self.i}_{arm}_{count}.npz')
        log(self.f,'fit',count=count,effects=effects,loss=loss,bill=self.bill)

    def evaluate(self,stage):
        snaps = {}
        blind = stage=='blind'
        for t in (C['stages'] if blind else (LAST,)):
            for arm in 'FU':
                n = Learner(self.seed,C['lr'])
                load(n.net,R/f'{self.i}_{arm}_{t}.npz')
                snaps[arm+str(t)] = n
        valid = Counter()
        for tier in ('near','tight'):
            ph = stage+'_'+tier
            ids = self.ids[ph]
            f = self.begin(ph,ids,False)
            raw,a,init,x = self.proposed(f)
            ar = np.arange(len(a))
            prob = {'Z':init,'X':self.X352.predict(f['x'])}
            offers = {'Z':a,'X':f['fixed']}
            other = self.priors['U'].predict(f['x'])
            for arm,q in (('A3',raw),('U3',other)):
                b = nominate(net_value(q),f['k'],f['fixed'])
                prob[arm],offers[arm] = q[ar,b],b
            for arm,model in snaps.items():
                prob[arm],offers[arm] = model.predict(x,init),a
            values = {arm:net_value(q) for arm,q in prob.items()}
            chosen = {arm:v>0. for arm,v in values.items()}
            perm = None
            if blind:
                perm = self.rank.permutation(len(a))
                last = str(LAST)
                chosen.update(match(f['cohort'][f['at']],chosen['F'+last],dict(U=values['U'+last],Z=values['Z']),perm))
                offers.update({arm:a for arm in ('UM','ZM','RM')})
            log(self.f,'seal',ph=ph,ids=[ids[q] for q in f['at']],proposal=a.tolist(),
                offers={k:v.tolist() for k,v in offers.items()},p={k:v.tolist() for k,v in prob.items()},
                Agrid=raw.tolist(),Ugrid=other.tolist(),chosen={k:v.tolist() for k,v in chosen.items()},
                perm=None if perm is None else perm.tolist())
            ix = {j:i for i,j in enumerate(f['at'])}
            for j,r in enumerate(ids):
                t = f['ts'][j]
                op,arr = f['op'][j],f['arr'][j]
                S = None if t<0 else path_key(t,f['s0'][j] if t==0 else f['s1'][j])
                P = None if t<0 else path_key(t,f['primary0'][j] if t==0 else f['p1'][j])
                K = None if self.kept349=='B' else (p.playkey(0,f['older'][j]) if f['older'] is not None else P)
                q = ix.get(j)
                picks = {k:(1,int(offers[k][q])) if q is not None and take[q] else S for k,take in chosen.items()}
                picks.update(S=S,P=P,K=K)
                want = set(picks.values())-{None}
                if blind and q is not None:
                    want.add((1,int(a[q])))
                b = self.path(r,ph,None,f['ep'][j],op,arr)
                paths = {None:b,**{k:self.extra(r,ph,k,op,arr,b) for k in sorted(want)}}
                if not blind:
                    for arm in KEEP:
                        valid[arm] += utility(b[0],paths[picks[arm]][0],f['g'][j])
        if not blind:
            self.keep = max(KEEP,key=valid.get)
            log(self.f,'keep',values=valid,keep=self.keep)

    def run(self):
        rr = [r for row in zip(self.ids['practice_near'],self.ids['practice_tight']) for r in row]
        for j in range(0,len(rr),C['block']):
            self.train(rr[j:j+C['block']],j+C['block'])
        self.evaluate('validation')
        self.evaluate('blind')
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
    assert read(previous.R/'exit.json')['complete']
    R.mkdir()
    start = time.monotonic()
    pins = [Path(__file__),E/'contract.json',E/'MODEL.md',E/'test_model.py',
            ROOT/'src/rfl_own_proposal_trial_v354/__init__.py',previous.R/'exit.json',
            *(ROOT/q for q in read(previous.R/'start.json')['pins']),
            *(previous.R/f'{i}_{a}_{previous.LAST}.npz' for i in C['sources'] for a in 'AU')]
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
