"""A prospective learner can raise its own question before the previous policy alarms."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from dataclasses import asdict
from random import Random
import sys,copy,time,traceback,gzip,json
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'tried_intent_v341';R=E/'run1';sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT/'src'))
import run341 as m
from rfl_tried_intent_v341 import Frozen as Installed
from rfl_pre_alarm_v342 import Learner
v,read,save,utc=m.v,m.read,m.save,m.utc;C=read(E/'contract.json')
arms=('directed','random','ordinary')
def nm(net):return 'B' if net is None else net.name
class Tap:
    def __init__(self,prior,installed,how,net,ticket,rng,book):
        self.old=m.Tap(prior,installed);self.how=how;self.net=net;self.tk=ticket;self.rng=rng;self.book=book;self.early=[];self.choice=None
    def decide(self,f,h,mode=None):
        ret=self.old.decide(f,h,mode);x=m.old.sensed(f.now.current,f.now.past).tolist()
        if self.old.sites or not(x[8] or x[9]):return ret
        assert ret==(None,None);s=dict(t=f.now.tick,a=f.now.action,x=x);self.early.append(s);ty=self.how
        if ty=='base' or (ty=='defer' and s['t']<=self.tk['t']):return None,None
        if ty=='fixed':
            if self.tk is None or s['t']!=self.tk['t']:return None,None
            assert s['x']==self.tk['x'] and s['a']==self.tk['a'];b=self.tk['b'];g=self.tk.get('g');q=None
        else:
            if self.net is None:return None,None
            q=self.net.ask(s)
            if ty=='explore':
                if self.rng.random()>=1/3:return None,None
                b=self.rng.choice([b for b in range(4) if b!=s['a']]);g=q['g']
            else:
                if q['adv']<=0:return None,None
                b,g=q['b'],q['g']
        assert b!=s['a'];self.choice=dict(t=s['t'],a=s['a'],b=b,g=g,x=x)
        if self.book:self.book(self.choice,q)
        return b,None
class Study:
    parentplan=m.Study.parentplan
    def __init__(self,i,log):
        self.i=i;self.log=log;self.seq=0;self.count=Counter();self.bill={k:Counter() for k in arms};self.oid=0
        self.s=s=m.old.prev.prev.Study(i);old339=read(m.old.P/'run1'/f'{i}.json')
        self.parent=dict(decision=old339['kept']['context_full'],anchor=s.anchor,inst=s.inst)
        if self.parent['decision']=='draft':
            plan=old339['final_plans']['context_full'];assert not plan['rules']
            nn=copy.deepcopy(s.readers['old_end'].net);nn.load_state_dict(torch.load(m.old.P/'run1'/f"{i}_{plan['base']}.pt",map_location='cpu',weights_only=True))
            self.parent.update(base=plan['base'],weight_hash=m.old.prev.prev.old.netsha(nn));s.readers['served339']=m.old.Reader(nn);s.models['served339']=s.mkplan('served339')
        k=read(m.P/'run1'/f'{i}.json')['models']['served'];l=read(P/'run1'/f'{i}.json')['models']['served']
        with np.load(m.P/'run1'/f'{i}_{k}.npz') as st:self.prior=m.Snapshot('paired',dict(st.items()),s.mu,s.sd,k)
        self.inst=None
        if l!='N':
            with np.load(P/'run1'/f'{i}_{l}.npz') as st:self.inst=Installed('paired',l,dict(st.items()),s.mu,s.sd)
        self.seed=C['seed']+i;s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.tasks={}
        for j,(bank,(off,n)) in enumerate(C['banks'].items()):
            rr=[off+z*C['stride']+h for h in range(n) for z in range(3)]
            if bank!='ordinary':
                for z,zone in enumerate(C['zones']):assert list(s.arena.allocate(off+z*C['stride'],n,zone))==rr[z::3]
            s.modes.update(zip(rr,m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True));self.tasks[bank]=rr
        self.rq,self.rr,self.rc,self.oh,self.yoke=[Random(self.seed*179+k) for k in (11,12,13,14,15)]
        self.lrn={k:Learner(k,self.prior,self.seed) for k in arms};self.raw={k:self.snap(k,0) for k in arms};self.live={k:None for k in arms}
        self.emit('origin',world=s.world,seed=self.seed,parent=self.parent,original=[k,l],hashes=[m.sha(self.prior.state),m.sha(self.inst.state) if self.inst else None],
                  scale=[s.mu.tolist(),s.sd.tolist()],parameters=sum(p.numel() for p in self.lrn['directed'].net.parameters()))
    def emit(self,event,**data):
        self.log.write(json.dumps(dict(seq=self.seq,event=event,**data),allow_nan=False,separators=(',',':'))+'\n');self.seq+=1
    def snap(self,k,j):
        key=k[0]+str(j);f=self.lrn[k].freeze(key);np.savez(R/f'{self.i}_{key}.npz',**f.state);self.emit('weights',key=key,sha=m.sha(f.state));return f
    def setup(self,r,ph,role,ty,net=None,tk=None):
        def commit(c,p):self.emit('commit',ph=ph,r=r,role=role,c=c,p=p)
        ta=Tap(self.prior,self.inst,ty,net,tk,self.oh,commit)
        ep=m.Paused(self.s.arena.specs[r],r,self.s.ps,self.parentplan(r).add(v.Layer('readout',ta)),self.s.act)
        return ta,ep
    def finish(self,r,ph,role,ta,ep,ch):
        res=ep.finish();tr=v.normalize(asdict(res)['trace']);z=res.result
        self.emit('path',ph=ph,r=r,role=role,net=nm(ta.net),how=ta.how,tk=None if not ta.tk else {k:v0 for k,v0 in ta.tk.items() if k!='x'},charge=ch,
                 pre=[[x['t'],x['a']] for x in ta.early],early=ta.choice,alarm=[(s['t'],s['a'],s['p']['b'],s['p']['g']) for s in ta.old.sites],old_route=ta.old.pick,old_act=ta.old.actual,z=z,tr=tr)
        self.count.update(episodes=1,steps=len(tr))
        for k in ch:self.bill[k].update(episodes=1,steps=len(tr))
        assert z==m.old.mask(tr);return z,tr,ta
    def play(self,r,ph,role,ty='policy',net=None,tk=None,ch=()):
        ta,ep=self.setup(r,ph,role,ty,net,tk);return self.finish(r,ph,role,ta,ep,ch)
    def synchronized(self,rr,practice):
        ph='practice' if practice else 'held';eps={r:self.setup(r,ph,'base','base') for r in rr}
        D=self.raw['directed'] if practice else self.live['directed'];other=self.raw['random'] if practice else D
        tags=('directed','random') if practice else ('matched','shuffled');picks={k:{} for k in tags};xx,yy=(picks[k] for k in tags)
        for t in range(14):
            avail={}
            for r,(ta,ep) in eps.items():
                if not ep.live:continue
                ep.prime()
                if ta.early and ta.early[-1]['t']==t:avail[r]=ta.early[-1]
            left=[r for r in avail if r not in xx];right=[r for r in avail if r not in yy];pr={r:D.ask(avail[r]) for r in left} if D else {}
            if practice:
                demand=[r for r in left if self.rq.random()<pr[r]['rescue']+pr[r]['harm']];demand.sort(key=lambda r:-pr[r]['rescue'])
                n=min(len(demand),len(right),C['practice_pairs_max_batch']-len(xx));chooser=self.rr
            else:
                demand=[r for r in pr if pr[r]['adv']>0];n=min(len(demand),len(right));chooser=self.yoke
            sel=chooser.sample(right,n)
            self.emit('allocation',ph=ph,batch=rr[0],t=t,avail=list(avail),left=left,right=right,demand=demand,chosen=demand[:n],random=sel)
            for tag,accepted,net in ((tags[0],demand[:n],D),(tags[1],sel,other)):
                for r in accepted:
                    s=avail[r];q=net.ask(s);ch=self.rc.choice([b for b in range(4) if b not in (s['a'],q['b'])]) if practice else None
                    ticket=dict(**s,g=q['g'],b=q['b'],challenger=ch);picks[tag][r]=ticket
                    self.emit('ticket',ph=ph,batch=rr[0],t=t,arm=tag,r=r,net=nm(net),ticket=ticket,forecast=q)
            for _,ep in eps.values():
                if ep.live:ep.step()
        base={r:self.finish(r,ph,'base',*v0,('directed','random') if practice else ()) for r,v0 in eps.items()}
        return base,picks
    def practice(self,rr):
        base,picks=self.synchronized(rr,True)
        for k,kk in picks.items():
            net=self.raw[k]
            for r,ticket in kk.items():
                z,tr,_=base[r];t=ticket['t'];ys=[];ds=[]
                for key in ('b','challenger'):
                    b=ticket[key];q=dict(ticket,b=b);y,at,ta=self.play(r,'practice',k+'_'+key,'fixed',tk=q,ch=(k,))
                    assert at[:t]==tr[:t] and ta.choice['b']==b!=tr[t]['at']['action'] and at[t]['at']['x']==tr[t]['at']['x'];ys.append(y);ds.append(b)
                w,path,ta=self.play(r,'practice',k+'_wait','defer',net,ticket,ch=(k,))
                assert path[:t+1]==tr[:t+1] and (not ta.choice or ta.choice['t']>t);ys.append(w);ds.append(4)
                self.lrn[k].add([self.lrn[k].item(ticket,z,ds,ys)]);self.emit('answer',arm=k,r=r,t=t,g=ticket['g'],z=z,ds=ds,ys=ys)
        return len(rr)+3*len(picks['directed'])
    def ordinary(self):
        j=self.oid;self.oid+=1;r=self.tasks['ordinary'][j];assert self.s.arena.allocate(r,1,C['zones'][j%3])==(r,)
        u=self.oh.random();ty='policy' if u<.5 else 'base' if u<.75 else 'explore'
        final,_,tap=self.play(r,'ordinary','own',ty,self.raw['ordinary'],ch=('ordinary',))
        c=tap.choice;self.lrn['ordinary'].add([self.lrn['ordinary'].item(s,-1,[c['b'] if c and s['t']==c['t'] else 4],[final]) for s in tap.early])
    def whole(self,cy,rr):
        ballot={k:Counter(inc=0,base=0,draft=0) for k in arms}
        for r in rr:
            z=self.play(r,'whole','base','base',ch=arms)[0]
            for k in arms:
                u=self.play(r,'whole',k+'_inc',net=self.live[k],ch=(k,))[0];y=self.play(r,'whole',k+'_draft',net=self.raw[k],ch=(k,))[0]
                ballot[k]['base']+=m.sign(z,u);ballot[k]['draft']+=m.sign(y,u)
        for k in arms:
            old=self.live[k];win=max(('inc','base','draft'),key=ballot[k].get);self.live[k]=dict(inc=old,base=None,draft=self.raw[k])[win]
            self.emit('inherit',arm=k,cycle=cy,old=nm(old),draft=nm(self.raw[k]),counts=ballot[k],winner=win,served=nm(self.live[k]))
    def run(self):
        for cy in range(1,C['cycles']+1):
            for j in range(C['tranches']):
                h=(cy-1)*4+j;rs=self.tasks['train'][144*h:144*h+144];first={k:len(l.data) for k,l in self.lrn.items()}
                price=sum(self.practice(rs[u:u+48]) for u in range(0,len(rs),48))
                for _ in range(price):self.ordinary()
                fit={k:l.fit(first[k],C['updates']) for k,l in self.lrn.items()};self.raw={k:self.snap(k,h+1) for k in arms}
                assert len({v0['episodes'] for v0 in self.bill.values()})==1
                self.emit('fit',h=h+1,price=price,fit=fit,bill=self.bill)
            self.whole(cy,self.tasks['whole'][(cy-1)*72:cy*72])
            if cy==4:self.half=self.live['directed'];self.halfraw=self.raw['directed']
        pol={**self.live,**{k+'_raw':n for k,n in self.raw.items()},'half':self.half,'half_raw':self.halfraw};names={k:nm(n) for k,n in pol.items()}
        self.emit('freeze',pol=names,oid=self.oid,bill=self.bill);base={};observed={};held=self.tasks['held']
        def store(r,row,tag):
            z,tr,ta=row
            if ta.choice:
                c=ta.choice;key=(r,c['t'],c['b']);assert key not in observed or observed[key][0]==z;observed.setdefault(key,(z,tag))
        for j in range(0,len(held),48):
            rs=held[j:j+48]
            for r in rs:
                for k,n in pol.items():store(r,self.play(r,'held',k,net=n),k)
            bs,picks=self.synchronized(rs,False);base.update(bs)
            for k,kk in picks.items():
                for r in rs:
                    row=self.play(r,'held',k,'fixed',tk=kk.get(r));store(r,row,k)
                    if r in kk:
                        c=kk[r];assert row[2].choice and row[1][:c['t']]==bs[r][1][:c['t']]
                    else:assert row[1]==bs[r][1]
        self.emit('seal',n=len(held),used=len(observed))
        for r,(z,tr,ta) in base.items():
            for s in ta.early:
                table={}
                for b in range(4):
                    if b==s['a']:continue
                    key=(r,s['t'],b);entry=observed.get(key)
                    if entry is None:
                        y,at,tap=self.play(r,'diagnostic','fork','fixed',tk=dict(**s,b=b))
                        assert tap.choice and at[:s['t']]==tr[:s['t']] and at[s['t']]['at']['x']==tr[s['t']]['at']['x'];entry=(y,'fork')
                    table[b]=entry
                self.emit('field',r=r,t=s['t'],a=s['a'],table=table)
        final=dict(i=self.i,world=self.s.world,pol=names,bill=self.bill,cost=self.count);self.emit('end',**final);return final
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as f:ans=Study(i,f).run()
        save(R/f'{i}.json',ans);print('complete',i,flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(P/'run1'/'exit.json')['complete'];R.mkdir();files=[Path(__file__),E/'contract.json',E/'MODEL.md',ROOT/'src/rfl_pre_alarm_v342/__init__.py',P/'run341.py',m.P/'run340.py',P/'run1'/'exit.json',ROOT/'src/rfl_tried_intent_v341/__init__.py',ROOT/'src/rfl_live_reaction_v340/__init__.py']
    for i in C['sources']:
        k=read(m.P/'run1'/f'{i}.json')['models']['served'];l=read(P/'run1'/f'{i}.json')['models']['served']
        files.extend([m.P/'run1'/f'{i}.json',m.P/'run1'/f'{i}_{k}.npz',P/'run1'/f'{i}.json'])
        if l!='N':files.append(P/'run1'/f'{i}_{l}.npz')
    save(R/'start.json',dict(utc=utc(),pins={p.relative_to(ROOT).as_posix():v.digest(p) for p in files}));start=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['parallel']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        ids=[i for i in C['sources'] if (R/f'{i}.json').exists()];cost=Counter()
        for i in ids:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and len(ids)==8 and cost['episodes']<=C['max_physical_paths'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=ids,cost=cost,seconds=time.monotonic()-start,utc=utc()))
        if len(ids)==8:assert ok
if __name__=='__main__':main()
