"""Matched actual experiment: the same practiced histories, short versus delayed credit."""
import gzip
import io
import json
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
E=Path(__file__).resolve().parent
ROOT=E.parents[2]
sys.path[:0]=[str(E.parent/'practice_value_of_declines_v358'),str(ROOT/'src')]
import run358 as v358
from run358 import p,old,ancestor,v355,v356,v357,v353,read,save,log,load,legacy_tight,path_key,utility
from run358 import Challenger,ProposalHead,Calibrator,Learner,Ranker,Memory,DIM,META,meta_features,matched
from rfl_practice_value_of_declines_v358 import unpack
C=read(E/'contract.json')
R=E/'run1'
AR=('S1','D4','H','U')

def histories(i):
    response=Memory(DIM,C['action_ridge'])
    heads={a:Memory(META,C['meta_ridge']) for a in ('S1','D4')}
    stats=Counter()
    blocks=0
    records=[]
    with gzip.open(v358.R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);ev=r['ev']
            if ev=='open':
                if r['ph']!='practice':break
                goals=dict(zip(r['ids'],r['goal']))
            elif ev=='practice_seal':
                roots=r['ids'];index={rid:j for j,rid in enumerate(roots)};book=r
                phi=unpack(r['phi'],len(roots));q=np.asarray(r['q0']);m0=q[:,2]-q[:,0]
                paid=np.array([row['take']['L'] for row in r['plan']],int);v=np.array(r['probes'],int)
                need={roots[j] for j in np.r_[paid,v]};base={};observed={}
            elif ev=='path' and r['r'] in need:
                rid=r['r'];j=index[rid]
                if r['slot'] is None:base[rid]=r['z']
                elif r['slot']==[1,book['offer'][j]]:observed[j]=utility(base[rid],r['z'],goals[rid])
            elif ev=='learn':
                t=blocks%4;blocks+=1
                if t==0:
                    mf=meta_features(phi,q,m0+response.predict(phi),response)[paid]
                    w=[row['weight']['L'] for row in book['plan']]
                    ids=[roots[j] for j in paid]
                    path=[response.theta.copy()];N=0
                for j in paid:
                    response.add(phi[j],observed[j]-m0[j])
                    if t==0:path.append(response.theta.copy())
                y=np.array([observed[j] for j in v],int)
                d=m0[v][None,:]+np.asarray(path)@phi[v].T>0.
                credit=np.diff(d.astype('i8'),axis=0)@y
                if t==0:
                    assert credit.tolist()==r['credit']['L']
                    short=credit;ns=len(y);combo=credit.copy()
                else:combo+=credit
                N+=len(y)
                if t==3:
                    for a,h,tally,n in [('S1',heads['S1'],short,ns),('D4',heads['D4'],combo,N)]:
                        for z,target,weight in zip(mf,tally,w):
                            h.add(z,100.*target/n,weight)
                    records.append(dict(ids=ids,short=short.tolist(),combined=combo.tolist(),ns=ns,N=N))
                    stats.update(quartets=1,n=len(ids),short_nonzero=int(np.count_nonzero(short)),four_nonzero=int(np.count_nonzero(combo)))
                for j in v:response.add(phi[j],observed[j]-m0[j])
    assert blocks==v358.LAST//v358.C['block']
    np.savez_compressed(R/f'{i}_acquisition.npz',S1=heads['S1'].theta,D4=heads['D4'].theta)
    save(R/f'{i}_history.json',dict(stats=stats,records=records))
    return heads,stats

class Trial(v358.Study):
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
        self.acq,self.history=histories(i)
        self.rng=np.random.default_rng(self.seed*83+11)
        self.bill={k:Counter() for k in ('B',*AR)}
        log(self.f,'origin',i=i,world=s.world,seed=self.seed,history=self.history)

    def start_at(self,t):
        ms={k:Memory(DIM,C['action_ridge']) for k in AR}
        if t:
            with np.load(v358.R/f'{self.i}_{t}.npz',allow_pickle=False) as d:
                for m in ms.values():
                    m.theta=d['actionL'].copy();m.P=d['actionL_inverse'].copy()
        return ms

    def buy(self,ids,ms,bout,t):
        f=self.begin('buy',ids,True)
        a,q,x,m0,fields=self.offer(f);z=m0+ms['D4'].predict(x)
        mf=meta_features(x,q,z,ms['D4'])
        ranks={k:h.predict(mf) for k,h in self.acq.items()}
        co=f['cohort'][f['at']];gs=f['g'][f['used'][f['at']]]
        sets={}
        for j in self.rng.permutation(len(a)).tolist():
            if z[j]<=0:sets.setdefault((int(co[j]),int(gs[j])),[]).append(j)
        rows=[]
        for members in sets.values():
            for i0 in range(0,len(members),4):
                g=members[i0:i0+4]
                take={k:max(g,key=v.__getitem__) for k,v in ranks.items()}
                take.update(H=max(g,key=z.__getitem__),U=int(self.rng.choice(g)))
                rows.append(dict(group=g,take=take))
        log(self.f,'buy_seal',ph='buy',bout=bout,anchor=t,ids=[ids[f['used'][j]] for j in f['at']],**fields,
            baseline=z.tolist(),scores={k:v.tolist() for k,v in ranks.items()},plan=rows)
        who={z:j for j,z in enumerate(f['at'])}
        wanted={j for g in rows for j in g['take'].values()};returned={}
        for zi,h in enumerate(f['used']):
            rid=ids[h];op,arr=f['op'][h],f['arr'][zi]
            bg=self.path(rid,'buy',None,f['ep'][h],op,arr)
            self.bill['B'].update(episodes=1,steps=bg[1])
            j=who.get(zi)
            if j in wanted:
                yy=self.extra(rid,'buy',(1,int(a[j])),op,arr,bg)
                returned[j]=(utility(bg[0],yy[0],f['g'][h]),yy[1])
        for row in rows:
            for k,m in ms.items():
                j=row['take'][k];y,steps=returned[j]
                m.add(x[j],y-m0[j])
                self.bill[k].update(episodes=1,steps=steps)
        log(self.f,'learn',bout=bout,anchor=t,bill=self.bill)

    def apply_on(self,ids,ms,before,bout,t):
        f=self.begin('application',ids,False)
        a,q,x,m0,fields=self.offer(f)
        rating={'Z':m0+x@before,**{k:m0+m.predict(x) for k,m in ms.items()}}
        send={k:v>0. for k,v in rating.items()}
        perm=self.rng.permutation(len(a))
        send.update(matched(f['cohort'][f['at']],f['g'][f['at']],send['Z'],send['D4'],
                    {k+'M':rating[k] for k in ('S1','U','H','Z')},perm))
        log(self.f,'app_seal',ph='application',bout=bout,anchor=t,ids=[ids[j] for j in f['at']],**fields,
            margins={k:v.tolist() for k,v in rating.items()},chosen={k:v.tolist() for k,v in send.items()},perm=perm.tolist())
        whom={z:j for j,z in enumerate(f['at'])}
        for h,rid in enumerate(ids):
            t0=f['ts'][h]
            S=None if t0<0 else path_key(t0,f['s0'][h] if t0==0 else f['s1'][h])
            op,arr=f['op'][h],f['arr'][h]
            bg=self.path(rid,'application',None,f['ep'][h],op,arr)
            j=whom.get(h)
            if j is not None:
                assert S is None
                self.extra(rid,'application',(1,int(a[j])),op,arr,bg)
            elif S is not None:self.extra(rid,'application',S,op,arr,bg)
        log(self.f,'bout_end',bout=bout,anchor=t)

    def run(self):
        bags={s:[r for row in zip(self.ids[s+'_near'],self.ids[s+'_tight']) for r in row] for s in ('buy','application')}
        for b,t in enumerate(C['origins']):
            ms=self.start_at(t)
            before=ms['D4'].theta.copy()
            nb,ne=C['buy_per_bout'],C['application_per_bout']
            self.buy(bags['buy'][b*nb:(b+1)*nb],ms,b,t)
            self.apply_on(bags['application'][b*ne:(b+1)*ne],ms,before,b,t)
        y=dict(i=self.i,world=self.s.world,cost=self.cost,bill=self.bill,history=self.history)
        log(self.f,'end',**y)
        return y

def work(i):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:y=Trial(i,f).run()
        save(R/f'{i}.json',y)
        print('done',i,y['cost'],flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise

def main():
    assert read(v358.R/'exit.json')['complete']
    R.mkdir()
    st=time.monotonic()
    pins=[Path(__file__),E/'contract.json',E/'MODEL.md',v358.R/'exit.json',
        *(ROOT/k for k in read(v358.R/'start.json')['pins']),
        *(v358.R/f'{i}.jsonl.gz' for i in C['sources']),
        *(v358.R/f'{i}_{t}.npz' for i in C['sources'] for t in set(C['origins']) if t)]
    save(R/'start.json',dict(utc=old.m.utc(),pins={z.relative_to(ROOT).as_posix():old.v.digest(z) for z in pins}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()]
        cost=Counter()
        for i in done:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-st,utc=old.m.utc()))
    assert ok
if __name__=='__main__':main()
