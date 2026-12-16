"""Prospective native practice for the choice between the real incumbent and successor."""
import gzip
import io
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch

E=Path(__file__).resolve().parent
ROOT=E.parents[2]
sys.path[:0]=[str(E.parent/'moving_proposal_validation_v356'),str(ROOT/'src')]
import run356 as v356
from run356 import previous as v355,ancestor,p,old,v353,read,save,log,load,snapshot,legacy_tight,path_key
from run356 import Challenger,ProposalHead,Calibrator,features,Learner,offers,value,utility
from rfl_conditional_replacement_v357 import Ranker,context,logits,pick,purchases,same_switches

C=read(E/'contract.json')
R=E/'run1'
LAST=C['stages'][-1]
FINAL='T'+str(LAST)

class Study(v355.Study):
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
        self.inc=Learner(self.seed,C['gate_lr'])
        self.chal=Learner(self.seed,C['gate_lr'])
        load(self.inc.net,v355.R/f'{i}_U_{v355.LAST}.npz')
        load(self.chal.net,v356.R/f'{i}_G_{v356.LAST}.npz')
        self.lastv=Calibrator(self.seed,v356.C['lr'])
        load(self.lastv.net,v356.R/f'{i}_V_{v356.LAST}.npz')
        self.gate=Calibrator(self.seed,C['gate_lr'])
        self.rankers={m:Ranker(C['rank_lr'],C['prior_precision']) for m in 'TU'}
        self.rng=np.random.default_rng(self.seed*59+41)
        self.perm=np.random.default_rng(self.seed*67+11)
        self.bill={a:Counter() for a in ('B','T','U','gate')}
        log(self.f,'origin',i=i,world=s.world,seed=self.seed,kept349=self.kept349,
            params=dict(rank=sum(p0.numel() for p0 in self.rankers['T'].net.parameters()),
                        gate=sum(p0.numel() for p0 in self.gate.net.parameters())))

    def problem(self,f):
        x,ref,oldq,prior,_,_=self.beliefs(f)
        pi=self.inc.predict(x,oldq,prior,ref)[1]
        pc=self.chal.predict(x,oldq,prior,ref)[1]
        inc=offers(pi,f['k'],ref)
        chal=offers(pc,f['k'],ref)
        args=context(f['x']),logits(pi),logits(pc)
        return inc,chal,pi,pc,args,dict(reference=ref.tolist(),safe=prior[:,:,2].tolist(),
                safeI=pi[:,:,2].tolist(),safeC=pc[:,:,2].tolist(),I=inc.tolist(),C=chal.tolist())

    def train(self,ids,count):
        f=self.begin('practice',ids,True)
        inc,chal,pi,pc,args,fields=self.problem(f)
        ix=np.arange(len(inc))
        score={m:h.predict(*args) for m,h in self.rankers.items()}
        pref={m:pick(s,inc,chal) for m,s in score.items()}
        initial=pick(.5*(args[1]+args[2]),inc,chal)
        book=purchases(inc,chal,f['k'],pref['T'],pref['U'],self.rng)
        log(self.f,'practice_seal',ph='practice',ids=[ids[f['used'][j]] for j in f['at']],**fields,
            delta={m:(s[ix,chal]-s[ix,inc]).tolist() for m,s in score.items()},start=initial.tolist(),
            current={m:q.tolist() for m,q in pref.items()},plan=book)
        loc={j:k for k,j in enumerate(f['at'])}
        obs={'pair':[],'check':[]}
        for j,h in enumerate(f['used']):
            r,op,arr=ids[h],f['op'][h],f['arr'][j]
            bg=self.path(r,'practice',None,f['ep'][h],op,arr)
            self.bill['B'].update(episodes=1,steps=bg[1])
            if j not in loc:
                continue
            k=loc[j]
            row=book[k]
            if row[0]=='pair':
                left,right,other=int(inc[k]),int(chal[k]),row[1]
                moves=dict.fromkeys((int(pref['T'][k]),left,right,other))
                facts={a:self.extra(r,'practice',(1,a),op,arr,bg) for a in moves}
                outcomes=[utility(bg[0],facts[a][0],f['g'][h]) for a in (left,right,other)]
                obs['pair'].append((k,other,*outcomes))
                for m,a in [('T',right),('U',other)]:
                    self.bill[m].update(episodes=2,positions=1,steps=facts[left][1]+facts[a][1])
            elif row[0]=='check':
                a=row[2]
                h1=self.extra(r,'practice',(1,a),op,arr,bg)
                obs['check'].append((k,a,utility(bg[0],h1[0],f['g'][h])))
                self.bill['gate'].update(episodes=1,positions=1,steps=h1[1])
        j,other,yi,yc,yu=np.asarray(obs['pair'],dtype=int).reshape(-1,5).T
        stats={}
        for m,b,y in [('T',chal[j],yc),('U',other,yu)]:
            stats[m]=self.rankers[m].observe(*(a[j] for a in args),inc[j],b,yi,y,C['rank_steps'])
        j,b,y=np.asarray(obs['check'],dtype=int).reshape(-1,3).T
        avg=(pi[j,b]+pc[j,b])*.5
        if len(j):
            loss=self.gate.fit(features(f['x'][j],b,avg),avg,y,np.ones(len(j),'f'),C['gate_steps'],C['batch'])
        else:
            loss=None
        if count in C['stages']:
            for m,h in [*self.rankers.items(),('gate',self.gate)]:
                snapshot(h.net,R/f'{self.i}_{m}_{count}.npz')
        log(self.f,'fit',count=count,rank=stats,gate_loss=loss,
            gate_labels=np.bincount(y+1,minlength=3).tolist(),bill=self.bill)

    def evaluate(self,stage):
        blind=stage=='blind'
        stages=C['stages'] if blind else [LAST]
        saved={}
        for t in stages:
            for m in ('T','U','gate'):
                h=Calibrator(self.seed,C['gate_lr']) if m=='gate' else Ranker(C['rank_lr'],C['prior_precision'])
                load(h.net,R/f'{self.i}_{m}_{t}.npz')
                saved[m,t]=h
        validation=Counter()
        for tier in ('near','tight'):
            ph=stage+'_'+tier
            ids=self.ids[ph]
            f=self.begin(ph,ids,False)
            inc,chal,pi,pc,args,fields=self.problem(f)
            j=np.arange(len(inc))
            init=pick(.5*(args[1]+args[2]),inc,chal)
            prop={'Z':inc,'G6':chal,'V6':chal,'I':inc,'C':chal,'M0':init}
            pul=pc[j,chal]
            probs={'Z':pi[j,inc],'G6':pul,'V6':self.lastv.predict(features(f['x'],chal,pul),pul)}
            perm=None
            delta={}
            for t in stages:
                for m in 'TU':
                    tag=m+str(t)
                    sc=saved[m,t].predict(*args)
                    delta[tag]=sc[j,chal]-sc[j,inc]
                    prop[tag]=pick(sc,inc,chal)
                if t==LAST and blind:
                    perm=self.perm.permutation(len(inc))
                    prop['W']=same_switches(inc,chal,prop[FINAL],f['cohort'][f['at']],f['g'][f['at']],perm)
                # The same verification head supplies both predictions for every policy.
                pa,pb=(pi[j,inc]+pc[j,inc])*.5,(pi[j,chal]+pc[j,chal])*.5
                qi=saved['gate',t].predict(features(f['x'],inc,pa),pa)
                qc=saved['gate',t].predict(features(f['x'],chal,pb),pb)
                use=[m+str(t) for m in 'TU']+(['I','C','M0']+(['W'] if blind else []) if t==LAST else [])
                for m in use:
                    probs[m]=np.where((prop[m]==inc)[:,None],qi,qc)
            do={m:value(v)>0 for m,v in probs.items()}
            if blind:
                for m,src in [('I@T','I'),('C@T','C'),('U@T','U'+str(LAST))]:
                    prop[m]=prop[src]
                    do[m]=do[FINAL]
            log(self.f,'seal',ph=ph,ids=[ids[h] for h in f['at']],**fields,
                init=init.tolist(),delta={m:q.tolist() for m,q in delta.items()},offers={m:q.tolist() for m,q in prop.items()},
                prob={m:q.tolist() for m,q in probs.items()},chosen={m:q.tolist() for m,q in do.items()},
                perm=None if perm is None else perm.tolist())
            ix={h:k for k,h in enumerate(f['at'])}
            for h,r in enumerate(ids):
                t=f['ts'][h]
                S=None if t<0 else path_key(t,f['s0'][h] if t==0 else f['s1'][h])
                k=ix.get(h)
                plays={m:(1,int(prop[m][k])) if k is not None and d[k] else S for m,d in do.items()}
                plays['S']=S
                needed=set(plays.values())-{None}
                if blind and k is not None:
                    needed.update((1,a) for a in range(4) if a!=f['k'][k])
                op,arr=f['op'][h],f['arr'][h]
                bg=self.path(r,ph,None,f['ep'][h],op,arr)
                facts={None:bg,**{a:self.extra(r,ph,a,op,arr,bg) for a in sorted(needed)}}
                if not blind:
                    for m in ('I',FINAL):
                        validation[m]+=utility(bg[0],facts[plays[m]][0],f['g'][h])
        if not blind:
            self.keep=FINAL if validation[FINAL]>validation['I'] else 'I'
            log(self.f,'keep',values=validation,keep=self.keep)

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
    assert read(v356.R/'exit.json')['complete']
    R.mkdir()
    start=time.monotonic()
    pins=[Path(__file__),E/'contract.json',E/'MODEL.md',E/'test_model.py',ROOT/'src/rfl_conditional_replacement_v357/__init__.py',
          v356.R/'exit.json',*(ROOT/k for k in read(v356.R/'start.json')['pins']),
          *(v356.R/f'{i}_{m}_{v356.LAST}.npz' for i in C['sources'] for m in ('G','V'))]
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
