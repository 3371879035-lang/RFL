"""Actual feedback to the choice of which 'keep' decision is worth an experiment."""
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
sys.path[:0]=[str(E.parent/'conditional_replacement_v357'),str(ROOT/'src')]
import run357 as v357
from run357 import v355,v356,ancestor,p,old,v353,read,save,log,load,legacy_tight,path_key
from run357 import Challenger,ProposalHead,Calibrator,features,Learner,Ranker,pick,utility
from rfl_practice_value_of_declines_v358 import ARMS,DIM,META,Memory,pack,meta_features,partition,credits,matched

C=read(E/'contract.json')
R=E/'run1'
LAST=C['stages'][-1]

class Study(v357.Study):
    def __init__(self,i,stream):
        p.Study.__init__(self,i,io.StringIO())
        self.f=stream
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
        self.priors={'A':ProposalHead(self.seed,v353.C['lr'])}
        load(self.priors['A'].net,v353.R/f'{i}_A_{v353.LAST}.npz')
        self.calibrators={'F':Calibrator(self.seed,ancestor.C['lr'])}
        load(self.calibrators['F'].net,ancestor.R/f'{i}_F_{ancestor.LAST}.npz')
        self.inc=Learner(self.seed,ancestor.C['lr'])
        self.chal=Learner(self.seed,ancestor.C['lr'])
        load(self.inc.net,v355.R/f'{i}_U_{v355.LAST}.npz')
        load(self.chal.net,v356.R/f'{i}_G_{v356.LAST}.npz')
        self.fr=Ranker(v357.C['rank_lr'],v357.C['prior_precision'])
        load(self.fr.net,v357.R/f'{i}_T_{v357.LAST}.npz')
        self.hist=Calibrator(self.seed,v357.C['gate_lr'])
        load(self.hist.net,v357.R/f'{i}_gate_{v357.LAST}.npz')
        self.response={a:Memory(DIM,C['action_ridge']) for a in (*ARMS,'O')}
        self.meta={a:Memory(META,C['meta_ridge']) for a in ARMS}
        self.rng=np.random.default_rng(self.seed*73+3)
        self.perm=np.random.default_rng(self.seed*79+1)
        self.bill={a:Counter() for a in ('B','ordinary',*ARMS)}
        log(self.f,'origin',i=i,world=s.world,seed=self.seed,kept349=self.kept349)

    def offer(self,f):
        inc,chal,pi,pc,args,fields=self.problem(f)
        n=np.arange(len(inc))
        s=self.fr.predict(*args)
        a=pick(s,inc,chal)
        prior=(pi[n,a]+pc[n,a])*.5
        x=features(f['x'],a,prior)
        q=self.hist.predict(x,prior).astype('d')
        with torch.no_grad():
            h=self.hist.net[:-1](torch.from_numpy(x)).numpy()
        phi=np.column_stack((np.ones(len(n),dtype='f'),h/8.,np.eye(4,dtype='f')[a])).astype('f')
        fields.update(delta=(s[n,chal]-s[n,inc]).tolist(),offer=a.tolist(),q0=q.tolist(),phi=pack(phi))
        return a,q,phi.astype('d'),q[:,2]-q[:,0],fields

    def train(self,ids,count):
        f=self.begin('practice',ids,True)
        a,q,phi,m0,fields=self.offer(f)
        margin={k:m0+h.predict(phi) for k,h in self.response.items()}
        mf={k:meta_features(phi,q,margin[k],self.response[k]) for k in ARMS}
        rank=self.meta['L'].predict(mf['L'])
        probes,plan=partition(f['cohort'][f['at']],f['g'][f['used'][f['at']]],margin,
                              rank,self.rng,C['group'])
        ix=np.array(probes,dtype=int)
        log(self.f,'practice_seal',ph='practice',ids=[ids[f['used'][z]] for z in f['at']],**fields,
            margins={k:v.tolist() for k,v in margin.items()},rank=rank.tolist(),probes=probes,plan=plan)
        tests={j for row in plan for j in row['take'].values()}
        reserved=set(probes)
        which={z:j for j,z in enumerate(f['at'])}
        facts={}
        def run(z,h,trial):
            r,op,arr=ids[h],f['op'][h],f['arr'][z]
            b=self.path(r,'practice',None,f['ep'][h],op,arr)
            self.bill['B'].update(episodes=1,steps=b[1])
            if trial is not None:
                y=self.extra(r,'practice',(1,int(a[trial])),op,arr,b)
                facts[trial]=(utility(b[0],y[0],f['g'][h]),y[1])
        for z,h in enumerate(f['used']):
            j=which.get(z)
            if j not in reserved:
                run(z,h,j if j in tests else None)
        traces={}
        for k in ARMS:
            model=self.response[k]
            path=[(m0[ix]+model.predict(phi[ix])>0.).astype(int)]
            for row in plan:
                j=row['take'][k]
                y,steps=facts[j]
                model.add(phi[j],y-m0[j])
                self.bill[k].update(episodes=1,steps=steps)
                path.append((m0[ix]+model.predict(phi[ix])>0.).astype(int))
            traces[k]=np.array(path,dtype=int)
        log(self.f,'probe_seal',ph='practice',ids=[ids[f['used'][f['at'][j]]] for j in probes],
            decisions={k:v.tolist() for k,v in traces.items()})
        for j in probes:
            z=f['at'][j]
            run(z,f['used'][z],j)
            self.bill['ordinary'].update(episodes=1,steps=facts[j][1])
        ys=np.array([facts[j][0] for j in probes],dtype=int)
        paid={k:credits(traces[k],ys) for k in ARMS}
        if len(probes):
            for k in ARMS:
                for row,h in zip(plan,paid[k]):
                    j=row['take'][k]
                    self.meta[k].add(mf[k][j],100.*h/len(probes),row['weight'][k])
        for j,y in zip(probes,ys):
            for model in self.response.values():
                model.add(phi[j],y-m0[j])
        if count in C['stages']:
            data={}
            for prefix,mem in [('action',self.response),('meta',self.meta)]:
                for k,m in mem.items():
                    data[prefix+k]=m.theta
                    data[prefix+k+'_inverse']=m.P
            np.savez_compressed(R/f'{self.i}_{count}.npz',**data)
        log(self.f,'learn',count=count,credit={k:v.tolist() for k,v in paid.items()},bill=self.bill)

    def evaluate(self,stage):
        blind=stage=='blind'
        stages=C['stages'] if blind else [LAST]
        saved={}
        for t in stages:
            with np.load(R/f'{self.i}_{t}.npz',allow_pickle=False) as d:
                for k in (*ARMS,'O'):
                    saved[k,t]=d['action'+k]
        valid=Counter()
        for tier in ('near','tight'):
            ph=stage+'_'+tier
            ids=self.ids[ph]
            f=self.begin(ph,ids,False)
            a,q,phi,m0,fields=self.offer(f)
            ratings={'Z':m0}
            for (k,t),w in saved.items():
                ratings[k+str(t)]=m0+phi@w
            use={k:v>0. for k,v in ratings.items()}
            order=None
            if blind:
                order=self.perm.permutation(len(a))
                rates={k+'M':ratings[k+str(LAST)] if k!='Z' else m0 for k in ('H','U','O','Z')}
                use.update(matched(f['cohort'][f['at']],f['g'][f['at']],use['Z'],use['L'+str(LAST)],rates,order))
            log(self.f,'seal',ph=ph,ids=[ids[z] for z in f['at']],**fields,
                margins={k:v.tolist() for k,v in ratings.items()},chosen={k:v.tolist() for k,v in use.items()},
                perm=None if order is None else order.tolist())
            which={z:j for j,z in enumerate(f['at'])}
            for h,r in enumerate(ids):
                slot=f['ts'][h]
                S=None if slot<0 else path_key(slot,f['s0'][h] if slot==0 else f['s1'][h])
                j=which.get(h)
                choices={k:(1,int(a[j])) if j is not None and v[j] else S for k,v in use.items()}
                choices['S']=S
                keys=set(choices.values())-{None}
                if blind and j is not None:
                    keys.add((1,int(a[j])))
                op,arr=f['op'][h],f['arr'][h]
                b=self.path(r,ph,None,f['ep'][h],op,arr)
                results={None:b,**{k:self.extra(r,ph,k,op,arr,b) for k in sorted(keys)}}
                if not blind:
                    for k in ('Z',*(a+str(LAST) for a in ARMS)):
                        valid[k]+=utility(b[0],results[choices[k]][0],f['g'][h])
        if not blind:
            self.keep={a:(a+str(LAST) if valid[a+str(LAST)]>valid['Z'] else 'Z') for a in ARMS}
            log(self.f,'keep',values=valid,keep=self.keep)

    def run(self):
        roots=[r for pair in zip(self.ids['practice_near'],self.ids['practice_tight']) for r in pair]
        for j in range(0,len(roots),C['block']):
            self.train(roots[j:j+C['block']],j+C['block'])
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
    assert read(v357.R/'exit.json')['complete']
    R.mkdir()
    start=time.monotonic()
    pins=[Path(__file__),E/'contract.json',E/'MODEL.md',E/'test_model.py',ROOT/'src/rfl_practice_value_of_declines_v358/__init__.py',
          v357.R/'exit.json',*(ROOT/k for k in read(v357.R/'start.json')['pins']),
          *(v357.R/f'{i}_{m}_{v357.LAST}.npz' for i in C['sources'] for m in ('T','gate'))]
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

if __name__=='__main__':main()
