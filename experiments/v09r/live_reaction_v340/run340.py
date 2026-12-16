"""New natural dispatch tasks; no hindsight window in a decision interface."""
from pathlib import Path
from collections import Counter
from random import Random
from concurrent.futures import ProcessPoolExecutor
import gzip,json,sys,time,copy,traceback
from dataclasses import asdict
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'consequence_memory_v339';H=P/'reaction_window';R=E/'run1'
sys.path.insert(0,str(P))
import run339 as prev
from rfl_live_reaction_v340 import Learner,utility,sha
from rfl_reopen_default_v336 import sensed
from rfl_practiced_conditions_v338 import Reader,sign
from review337 import mask,input_at
read,save,utc,v=prev.read,prev.save,prev.utc,prev.v;C=read(E/'contract.json');SCH=C['schedule']
class Tap:
    def __init__(self,how='pass',model=None,ticket=None,rng=None,oncommit=None):
        self.how=how;self.model=model;self.ticket=ticket;self.oncommit=oncommit;self.offers=[];self.choice=None
        if how=='practice':
            u=rng.random();self.explore='keep' if u<.10 else 'ticket' if u<.55 else 'greedy'
            if self.explore=='ticket':self.ticket=(int(rng.integers(1,14)),int(rng.integers(3)))
    def decide(self,f,h,mode=None):
        a=f.now.action;t=f.now.tick;x=sensed(f.now.current,f.now.past).tolist()
        if not (x[8] or x[9]):return None,None
        s=dict(t=t,x=x,a=a);self.offers.append(s);method=self.how;b=None;g=None
        if method=='practice':method=self.explore
        if method in ('greedy','no_wait') and self.model is not None:
            p=self.model.ask(x,a);s['pred']=p
            if (p['now'] if method=='no_wait' else p['adv'])>0:b=p['b'];g=p['g']
        if method=='fixed' and self.ticket is not None and t==self.ticket['t']:
            q=self.ticket;assert s['x']==q['x'] and a==q['a'];b=q['b'];g=q.get('g')
        if method=='ticket' and t>=self.ticket[0]:b=[j for j in range(4) if j!=a][self.ticket[1]]
        if b is not None:
            assert b!=a and self.choice is None;self.choice=dict(**s,b=b,g=g)
            if self.oncommit:self.oncommit(self.choice)
        return b,None
def warm(i,mods):
    n=0
    with gzip.open(H/'run2'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            e=json.loads(line)
            if e['event']=='path' and e['role']=='live':s=e['ask']
            if e['event']!='learn':continue
            x,a=s['x'],s['a'];ys=[e['ys'][str(j)] for j in range(4)];z=ys[a];p,o=mods
            p.add([p.pack(x,a,z,ys,0.,False)]);o.add([o.pack(x,a,j if j!=a else 4,ys[j]) for j in range(4)]);n+=1
    return n
class Study:
    def __init__(self,i,log):
        self.i=i;self.log=log;self.seq=0;self.count=Counter();self.bill={'paired':Counter(),'ordinary':Counter()};self.oid=0
        self.s=s=prev.prev.Study(i);parent=read(P/'run1'/f'{i}.json')
        self.parent=dict(decision=parent['kept']['context_full'],anchor=s.anchor,inst=s.inst)
        if self.parent['decision']=='draft':
            p=parent['final_plans']['context_full'];assert not p['rules']
            n=copy.deepcopy(s.readers['old_end'].net);n.load_state_dict(torch.load(P/'run1'/f"{i}_{p['base']}.pt",map_location='cpu',weights_only=True))
            s.readers['served339']=Reader(n);s.models['served339']=s.mkplan('served339')
            self.parent.update(base=p['base'],weight_hash=prev.prev.old.netsha(n))
        self.seed=C['seed']+i;s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);self.tasks={};s.modes={}
        slots=prev.prev.old.old.prev.slots
        for j,(name,(off,n)) in enumerate(C['banks'].items()):
            if name=='ordinary':rr=[off+z*C['stride']+h for h in range(n) for z in range(3)]
            else:
                gs=[s.arena.allocate(off+C['stride']*z,n,zone) for z,zone in enumerate(C['zones'])]
                rr=[gs[z][h] for h in range(n) for z in range(3)]
            self.tasks[name]=rr;s.modes.update(zip(rr,slots(self.seed*53+137*j,len(rr)),strict=True))
        self.P=Learner('paired',s.mu,s.sd,self.seed);self.O=Learner('ordinary',s.mu,s.sd,self.seed)
        self.explore=np.random.default_rng(self.seed*11+2);self.rng=Random(self.seed*391+33)
        n=warm(i,[self.P,self.O]);wf=[m.fit(SCH['warm_updates'],0) for m in (self.P,self.O)]
        self.warmP=self.snapshot(self.P,'p0');self.raw=self.warmP;self.ord=self.snapshot(self.O,'o0');self.inst={'paired':None,'ordinary':None}
        self.emit('origin',source=i,seed=self.seed,world=s.world,parent=self.parent,banks={k:t for k,t in self.tasks.items() if k!='ordinary'},
                  ordinary_start=self.tasks['ordinary'][:6],warm_roots=n,warm_fit=wf,scale=[s.mu.tolist(),s.sd.tolist()],parameters=[sum(x.numel() for x in k.net.parameters()) for k in (self.P,self.O)])
    def snapshot(self,learner,name):
        snap=learner.freeze(name);np.savez(R/f'{self.i}_{name}.npz',**snap.state);self.emit('weights',name=name,sha=sha(snap.state));return snap
    def emit(self,event,**data):
        self.log.write(json.dumps(dict(seq=self.seq,event=event,**data),allow_nan=False,ensure_ascii=False,separators=(',',':'))+'\n');self.seq+=1
    def parentplan(self,r):
        s=self.s
        if self.parent['decision']=='draft':m='served339'
        else:
            m=s.anchor
            if m=='incumbent':
                if s.inst=='prior':return s.plan.add(v.Layer('scan')) if s.inc is None else s.plan.add(v.Layer('readout',s.inc))
                m=s.inst
        return s.plan.add(v.Layer('readout',s.dec(r,m)))
    def native(self,r,tap,phase,role,charge=(),extra=None):
        plan=self.parentplan(r).add(v.Layer('readout',tap));q=v.execute(self.s.arena,[],r,self.s.ps,plan,self.s.act,role)
        tr=v.normalize(q['trace']);self.record(r,tap,phase,role,q['result'],tr,charge,extra)
        return q['result'],tr
    def record(self,r,tap,phase,role,z,tr,charge=(),extra=None):
        self.emit('path',phase=phase,root=r,role=role,Z=z,trace=tr,offers=tap.offers,choice=tap.choice,charge=charge,extra=extra)
        self.count.update(episodes=1,steps=len(tr))
        for m in charge:self.bill[m].update(episodes=1,steps=len(tr))
        assert z==mask(tr)
    def actor(self,r,m,phase,role,charge=(),how='greedy'):
        def commit(q):self.emit('commit',root=r,phase=phase,role=role,model=m.name if m else None,choice=q)
        tap=Tap(how,m,rng=self.explore,oncommit=commit);z,tr=self.native(r,tap,phase,role,charge,dict(model=m.name if m else None))
        return z,tr,tap
    def fork(self,r,z,tr,site,b,ph,charge):
        q=dict(**{j:site[j] for j in ('x','a','t')},b=b);tap=Tap('fixed',ticket=q)
        y,path=self.native(r,tap,ph,'fork',charge,dict(t=q['t'],b=b))
        t=q['t'];assert tap.choice and path[:t]==tr[:t] and path[t]['at']['x']==tr[t]['at']['x'] and path[t]['at']['action']==b and tr[t]['at']['action']==site['a']
        return y
    def practice(self,r,snap):
        zlive,live,app=self.actor(r,snap,'practice','live',('paired',));tap=Tap();z,tr=self.native(r,tap,'practice','native',('paired',))
        tables=[];chosen=app.choice
        for s in tap.offers:
            assert s['x']==input_at(tr,s['t']);a=s['a'];ys=[z if j==a else self.fork(r,z,tr,s,j,'practice',('paired',)) for j in range(4)]
            tables.append(ys)
        if chosen is None:assert live==tr
        else:
            ix=next(j for j,s in enumerate(tap.offers) if s['t']==chosen['t']);assert zlive==tables[ix][chosen['b']]
        wait=0;rec=[];labels=[]
        for s,ys in reversed(list(zip(tap.offers,tables))):
            pred=snap.ask(s['x'],s['a']);rec.append(self.P.pack(s['x'],s['a'],z,ys,wait,True));labels.append(wait)
            if pred['adv']>0:wait=utility(z,ys[pred['b']],pred['g'])
        self.P.add(rec[::-1]);self.emit('feedback',phase='practice',root=r,policy=snap.name,z=z,sites=tap.offers,ys=tables,wait=labels[::-1])
        return 2+3*len(tables)
    def ordinary(self,snap):
        u=self.oid;rr=self.tasks['ordinary'][u];self.oid+=1;ar=self.s.arena.allocate(rr,1,C['zones'][u%3]);assert ar[0]==rr
        z,_,ta=self.actor(rr,snap,'ordinary','sample',('ordinary',),'practice');chs=ta.choice
        rec=[self.O.pack(s['x'],s['a'],chs['b'] if chs and s['t']==chs['t'] else 4,z) for s in ta.offers];self.O.add(rec)
    def whole(self,ep,roots):
        gain={m:Counter(inc=0,parent=0,draft=0) for m in self.inst}
        for r in roots:
            z=self.actor(r,None,'whole','parent',('paired','ordinary'))[0]
            for m,dr in [('paired',self.raw),('ordinary',self.ord)]:
                live=self.inst[m];u=self.actor(r,live,'whole',m+'_inc',(m,))[0];w=self.actor(r,dr,'whole',m+'_draft',(m,))[0]
                gain[m]['parent']+=sign(z,u);gain[m]['draft']+=sign(w,u)
        for m,dr in [('paired',self.raw),('ordinary',self.ord)]:
            sel=max(('inc','parent','draft'),key=gain[m].get);old=self.inst[m];self.inst[m]={'inc':old,'draft':dr,'parent':None}[sel]
            self.emit('inherit',cycle=ep,arm=m,old=old.name if old else None,draft=dr.name,gains=gain[m],winner=sel,served=self.inst[m].name if self.inst[m] else None)
        assert self.bill['paired']['episodes']==self.bill['ordinary']['episodes']
    def sync(self,rr):
        # A root not yet committed in an arm follows the unaltered parent, so its live prefix is shared.
        from run335 import Paused
        episodes={};engines={};takes={k:{} for k in ('yoke_smart','yoke_random')};base={};eligible={}
        for r in rr:
            ta=Tap();engines[r]=ta;episodes[r]=Paused(self.s.arena.specs[r],r,self.s.ps,self.parentplan(r).add(v.Layer('readout',ta)),self.s.act)
        for t in range(14):
            avail={}
            for r,ep in episodes.items():
                if not ep.live:continue
                ep.prime();fo=engines[r].offers
                if fo and fo[-1]['t']==t:avail[r]=fo[-1]
            proposals={r:self.raw.ask(s['x'],s['a']) for r,s in avail.items()}
            sm=[r for r in avail if r not in takes['yoke_smart'] and proposals[r]['adv']>0]
            ra=[r for r in avail if r not in takes['yoke_random']];size=min(len(sm),len(ra))
            sm=sorted(sm,key=lambda r:-proposals[r]['adv']);rand=self.rng.sample(ra,size)
            self.emit('risk_set',batch=rr[0],t=t,eligible=list(avail),wanted=sm,pool=ra,smart=sm[:size],random=rand)
            for arm,ids in [('yoke_smart',sm[:size]),('yoke_random',rand)]:
                for r in ids:
                    p=proposals[r];q=dict(**avail[r],b=p['b'],g=p['g'],pred=p);takes[arm][r]=q
                    self.emit('yoked_commit',role=arm,root=r,choice=q,t=t)
            for ep in episodes.values():
                if ep.live:ep.step()
        for r,ep in episodes.items():
            assert not ep.live;res=ep.finish();z=res.result;tr=v.normalize(asdict(res)['trace']);self.record(r,engines[r],'held','parent',z,tr)
            base[r]=(z,tr,engines[r].offers);eligible[r]=engines[r].offers
        for m,accepted in takes.items():
            for r in rr:
                q=accepted.get(r);ta=Tap('fixed',ticket=q)
                y,tr=self.native(r,ta,'held',m,extra={'ticket':q})
                if q:assert ta.choice and q['t']==ta.choice['t'] and tr[:q['t']]==base[r][1][:q['t']]
                else:assert tr==base[r][1]
        return base
    def run(self):
        for ep in range(1,7):
            for j in range(4):
                h=4*(ep-1)+j;startp=len(self.P.groups);starto=len(self.O.groups);rs=self.tasks['practice'][12*h:12*h+12]
                cost=sum(self.practice(r,self.raw) for r in rs)
                for _ in range(cost):self.ordinary(self.ord)
                pf=self.P.fit(72,startp);of=self.O.fit(72,starto);self.raw=self.snapshot(self.P,'p'+str(h+1));self.ord=self.snapshot(self.O,'o'+str(h+1))
                self.emit('train',cycle=ep,h=h+1,fit=[pf,of],bill=self.bill,ordinary_roots=self.oid,cost=cost)
            self.whole(ep,self.tasks['whole'][(ep-1)*48:ep*48])
            if ep==3:self.half=self.inst['paired'];self.halfraw=self.raw
        policies={'served':self.inst['paired'],'draft':self.raw,'half_served':self.half,'half_draft':self.halfraw,'warm':self.warmP,
                  'no_wait':self.raw,'ordinary':self.inst['ordinary'],'ordinary_draft':self.ord}
        self.emit('freeze',models={k:m.name if m else None for k,m in policies.items()},ordinary_count=self.oid)
        base={}
        for j in range(0,len(self.tasks['held']),24):
            rr=self.tasks['held'][j:j+24]
            for r in rr:
                for k,m in policies.items():self.actor(r,m,'held',k,how='no_wait' if k=='no_wait' else 'greedy')
            base.update(self.sync(rr))
        self.emit('all_held_choices_closed',roots=len(base))
        for r,(z,tr,ss) in base.items():
            ys=[[z if a==s['a'] else self.fork(r,z,tr,s,a,'diagnostic',()) for a in range(4)] for s in ss]
            self.emit('field_answer',root=r,z=z,sites=ss,ys=ys)
        out=dict(source=self.i,world=self.s.world,counts=self.count,bill=self.bill,ordinary_episodes=self.oid,models={k:m.name if m else None for k,m in policies.items()})
        self.emit('end',**out);return out
def worker(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as f:
            s=Study(i,f);result=s.run()
        save(R/f'{i}.json',result);print('finished',i,flush=True)
    except Exception:
        (R/f'{i}_error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(P/'run1'/'exit.json')['complete'] and read(H/'run2'/'exit.json')['complete'];R.mkdir()
    files=[E/'MODEL.md',E/'contract.json',Path(__file__),ROOT/'src/rfl_live_reaction_v340/__init__.py',P/'run1'/'start.json',P/'run1'/'exit.json',H/'run2'/'start.json',H/'run2'/'exit.json',
           *(H/'run2'/f'{i}.jsonl.gz' for i in range(8)),*(P/'run1'/f'{i}.json' for i in range(8)),*(P/'run1'/f'{i}_{a}.pt' for i,a in ((1,'context@7'),(6,'context@8')))]
    save(R/'start.json',dict(utc=utc(),contract=C,pins={p.relative_to(ROOT).as_posix():v.digest(p) for p in files}));tt=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(worker,range(8)))
        ok=True
    finally:
        ids=[i for i in range(8) if (R/f'{i}.json').exists()];cost=Counter()
        for i in ids:cost.update(read(R/f'{i}.json')['counts'])
        ok=ok and len(ids)==8 and cost['episodes']<=SCH['max_episodes'] and cost['steps']<=SCH['max_steps']
        save(R/'exit.json',dict(complete=ok,done=ids,cost=cost,seconds=time.monotonic()-tt,utc=utc()))
        if len(ids)==8:assert ok
if __name__=='__main__':main()
