"""Fresh, real trials of the learner's already selected hypothesis."""
import copy,gzip,json,sys,time,traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from random import Random
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'live_reaction_v340';R=E/'run1'
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT/'src'))
import run340 as old
from run335 import Paused
from rfl_live_reaction_v340 import Snapshot,sha
from rfl_tried_intent_v341 import Learner,outcome,ROUTES
read,save,utc,v,sign=old.read,old.save,old.utc,old.v,old.sign
C=read(E/'contract.json')
def name(model):return 'N' if model is None else model.name
class Tap:
    def __init__(self,prior,model=None,force=None,emit=None):
        self.prior=prior;self.model=model;self.force=force;self.emit=emit;self.sites=[];self.elig=[];self.pick=None;self.actual=None;self.forecast=None
    def decide(self,f,h,mode=None):
        if len(self.sites)==2:return None,None
        t,a=f.now.tick,f.now.action;x=old.sensed(f.now.current,f.now.past).tolist()
        if not(x[8] or x[9]):return None,None
        self.elig.append([t,a]);p=self.prior.ask(x,a)
        if p['adv']<=0:return None,None
        site=dict(t=t,x=x,a=a,p=p);j=len(self.sites);self.sites.append(site)
        if j==0:
            self.forecast=self.model.ask(site) if self.model else None
            self.pick=self.force if self.force is not None else (self.forecast['route'] if self.forecast else 0)
            if self.emit:self.emit('intent',site=site,forecast=self.forecast,route=self.pick)
        if j==self.pick:
            self.actual=dict(t=t,b=p['b'],slot=j)
            if self.emit:self.emit('literal',choice=self.actual)
            return p['b'],None
        return None,None
class Study:
    parentplan=old.Study.parentplan
    def __init__(self,i,log):
        self.i=i;self.log=log;self.seq=0;self.count=Counter();self.bill={m:Counter() for m in ('paired','ordinary')};self.idx=0
        self.s=s=old.prev.prev.Study(i);p=read(old.P/'run1'/f'{i}.json')
        self.parent=dict(decision=p['kept']['context_full'],anchor=s.anchor,inst=s.inst)
        if self.parent['decision']=='draft':
            plan=p['final_plans']['context_full'];assert not plan['rules']
            n=copy.deepcopy(s.readers['old_end'].net);n.load_state_dict(torch.load(old.P/'run1'/f"{i}_{plan['base']}.pt",map_location='cpu',weights_only=True))
            s.readers['served339']=old.Reader(n);s.models['served339']=s.mkplan('served339')
            self.parent.update(base=plan['base'],weight_hash=old.prev.prev.old.netsha(n))
        key=read(P/'run1'/f'{i}.json')['models']['served']
        with np.load(P/'run1'/f'{i}_{key}.npz') as st:self.prior=Snapshot('paired',dict(st.items()),s.mu,s.sd,key)
        self.seed=C['seed']+i;s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.tasks={}
        for j,(split,(off,n)) in enumerate(C['banks'].items()):
            rr=[off+z*C['stride']+h for h in range(n) for z in range(3)]
            if split!='ordinary':
                for z,zone in enumerate(C['zones']):assert list(s.arena.allocate(off+z*C['stride'],n,zone))==rr[z::3]
            s.modes.update(zip(rr,old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True));self.tasks[split]=rr
        self.random=Random(self.seed*131+7);self.yr=Random(self.seed*139+13)
        self.mods={m:Learner(m,s.mu,s.sd,self.seed) for m in self.bill};self.raw={m:self.snap(m,0) for m in self.mods};self.ins={m:None for m in self.mods}
        self.emit('origin',seed=self.seed,world=s.world,parent=self.parent,proposer=key,proposer_sha=sha(self.prior.state),scale=[s.mu.tolist(),s.sd.tolist()],
                  parameters={m:sum(t.numel() for t in l.net.parameters()) for m,l in self.mods.items()})
    def emit(self,k,**v0):
        self.log.write(json.dumps(dict(seq=self.seq,event=k,**v0),allow_nan=False,separators=(',',':'))+'\n');self.seq+=1
    def snap(self,m,h):
        k=m[0]+str(h);f=self.mods[m].freeze(k);np.savez(R/f'{self.i}_{k}.npz',**f.state);self.emit('weights',key=k,sha=sha(f.state));return f
    def setup(self,r,ph,role,model=None,force=None):
        send=lambda k,**kw:self.emit(k,ph=ph,r=r,role=role,**kw)
        tap=Tap(self.prior,model,force,send)
        pl=self.parentplan(r).add(v.Layer('readout',tap))
        return tap,Paused(self.s.arena.specs[r],r,self.s.ps,pl,self.s.act)
    def done(self,r,ph,role,tap,ep,charge,model,force):
        done=ep.finish();tr=v.normalize(asdict(done)['trace']);z=done.result;assert z==old.mask(tr)
        self.emit('path',ph=ph,r=r,role=role,model=name(model),force=force,route=tap.pick,actual=tap.actual,elig=tap.elig,sites=tap.sites,z=z,trace=tr,charge=charge)
        self.count.update(episodes=1,steps=len(tr))
        for m in charge:self.bill[m].update(episodes=1,steps=len(tr))
        return z,tr,tap
    def act(self,r,ph,role,model=None,force=None,charge=()):
        tap,ep=self.setup(r,ph,role,model,force);return self.done(r,ph,role,tap,ep,charge,model,force)
    def train_one(self,r):
        live=self.act(r,'practice','live',self.raw['paired'],charge=('paired',));q=live[2]
        if not q.sites:return 1
        paths=[None]*3;paths[q.pick]=live
        for d in range(3):
            if paths[d] is None:paths[d]=self.act(r,'practice','alt'+ROUTES[d],force=d,charge=('paired',))
        ref=paths[2];site=q.sites[0];g=site['p']['g'];zs=[rec[0] for rec in paths]
        for d,(_,tr,tt) in enumerate(paths):
            assert tt.sites[0]==site
            if tt.actual:
                t=tt.actual['t'];assert tr[:t]==ref[1][:t] and tr[t]['at']['x']==ref[1][t]['at']['x'] and tr[t]['at']['action']==tt.actual['b']!=ref[1][t]['at']['action']
            else:assert tr==ref[1]
        labels=[outcome(zs[2],zs[d],g) for d in (0,1)]+[zs[2]]
        self.mods['paired'].add(site,labels);self.emit('triple',r=r,route=q.pick,g=g,zs=zs,labels=labels);return 3
    def ordinary(self):
        j=self.idx;r=self.tasks['ordinary'][j];self.idx+=1;assert self.s.arena.allocate(r,1,C['zones'][j%3])==(r,)
        force=self.random.randrange(3) if self.random.random()<.5 else None
        z,tr,q=self.act(r,'ordinary','own',self.raw['ordinary'],force,('ordinary',))
        if q.sites:self.mods['ordinary'].add(q.sites[0],[q.pick,z])
    def whole(self,cycle,roots):
        ballot={m:Counter(inc=0,prior=0,draft=0) for m in self.mods}
        for r in roots:
            prior=self.act(r,'whole','prior',force=0,charge=('paired','ordinary'))[0]
            for m in self.mods:
                inc=self.act(r,'whole',m+'_inc',self.ins[m],charge=(m,))[0]
                dra=self.act(r,'whole',m+'_draft',self.raw[m],charge=(m,))[0]
                ballot[m]['prior']+=sign(prior,inc);ballot[m]['draft']+=sign(dra,inc)
        for m in self.mods:
            win=max(('inc','prior','draft'),key=ballot[m].get);inc=self.ins[m]
            self.ins[m]={'inc':inc,'prior':None,'draft':self.raw[m]}[win]
            self.emit('inherit',cycle=cycle,arm=m,inc=name(inc),draft=name(self.raw[m]),ballot=ballot[m],winner=win,served=name(self.ins[m]))
    def sync(self,rr,model):
        eps={r:self.setup(r,'held','K',force=2) for r in rr};takes={k:{} for k in ('guided','random')};route={};dropped=set()
        for t in range(14):
            avail={}
            for r,(q,ep) in eps.items():
                if not ep.live:continue
                ep.prime()
                if not q.sites or q.sites[-1]['t']!=t:continue
                j=len(q.sites)-1;avail[r]=j
                if j==0:route[r]=model.ask(q.sites[0])['route'] if model else 0
            sm=[r for r,j in avail.items() if r not in takes['guided'] and r not in dropped and route[r]==j]
            pool=[r for r in avail if r not in takes['random']];n=min(len(sm),len(pool));ra=self.yr.sample(pool,n)
            dropped.update(sm[n:])
            self.emit('allocation',t=t,batch=rr[0],avail=list(avail.items()),request=sm,pool=pool,guided=sm[:n],random=ra)
            for k,rs in [('guided',sm[:n]),('random',ra)]:
                for r in rs:takes[k][r]=(t,avail[r],eps[r][0].sites[-1]['p']['b'])
            for _,ep in eps.values():
                if ep.live:ep.step()
        for r,(q,ep) in eps.items():
            _,base,_=self.done(r,'held','K',q,ep,(),None,2)
            for k in takes:
                ticket=takes[k].get(r);d=2 if ticket is None else ticket[1];_,tr,ta=self.act(r,'held',k,force=d)
                if ticket:
                    t,j,b=ticket;assert ta.actual==dict(t=t,b=b,slot=j) and tr[:t]==base[:t]
                else:assert ta.actual is None and tr==base
    def run(self):
        for c in range(1,C['cycles']+1):
            for j in range(4):
                h=(c-1)*4+j;first={m:len(l.x) for m,l in self.mods.items()};rs=self.tasks['train'][72*h:72*h+72]
                price=sum(self.train_one(r) for r in rs)
                for _ in range(price):self.ordinary()
                fit={m:l.fit(first[m],C['updates_per_tranche']) for m,l in self.mods.items()}
                self.raw={m:self.snap(m,h+1) for m in self.mods}
                assert self.bill['paired']['episodes']==self.bill['ordinary']['episodes']
                self.emit('fit',h=h+1,fit=fit,price=price,bill=self.bill)
            self.whole(c,self.tasks['whole'][(c-1)*48:c*48])
            if c==4:self.half=self.ins['paired'];self.half_d=self.raw['paired']
        pm=dict(served=self.ins['paired'],draft=self.raw['paired'],half=self.half,half_draft=self.half_d,ordinary=self.ins['ordinary'],ordinary_draft=self.raw['ordinary'],old=None)
        self.emit('freeze',models={m:name(f) for m,f in pm.items()},bill=self.bill)
        held=self.tasks['held']
        for j in range(0,len(held),C['matched_batch']):
            rr=held[j:j+C['matched_batch']]
            for r in rr:
                for m,f in pm.items():self.act(r,'held',m,f)
            self.sync(rr,pm['served'])
        self.emit('seal_held',roots=len(held))
        for r in held:self.act(r,'answer','L',force=1)
        final=dict(i=self.i,source=self.s.world,models={m:name(f) for m,f in pm.items()},cost=self.count,bill=self.bill)
        self.emit('end',**final);return final
def worker(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as log:
            result=Study(i,log).run()
        save(R/f'{i}.json',result);print('complete source',i,flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(P/'run1'/'exit.json')['complete'];R.mkdir()
    pins=[Path(__file__),E/'MODEL.md',E/'contract.json',ROOT/'src/rfl_tried_intent_v341/__init__.py',P/'run340.py',ROOT/'src/rfl_live_reaction_v340/__init__.py',P/'run1'/'start.json',P/'run1'/'exit.json']
    for i in C['sources']:
        k=read(P/'run1'/f'{i}.json')['models']['served'];pins += [P/'run1'/f'{i}.json',P/'run1'/f'{i}_{k}.npz']
    save(R/'start.json',dict(utc=utc(),contract=C,pins={a.relative_to(ROOT).as_posix():v.digest(a) for a in pins}))
    start=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['parallel_sources']) as ex:list(ex.map(worker,C['sources']))
        ok=True
    finally:
        ids=[i for i in C['sources'] if (R/f'{i}.json').exists()];count=Counter()
        for i in ids:count.update(read(R/f'{i}.json')['cost'])
        ok=ok and ids==C['sources'] and count['episodes']<=C['max_episodes'] and count['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=ids,cost=count,seconds=time.monotonic()-start,utc=utc()))
        if len(ids)==len(C['sources']):assert ok
if __name__=='__main__':main()
