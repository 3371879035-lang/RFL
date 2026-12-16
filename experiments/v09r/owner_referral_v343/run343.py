"""Prospective, single nominal-owner experiment; no historical case IDs or verdicts are loaded."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import copy,json,gzip,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from owner import E,ROOT,P,prev,m,v,OwnerEpisode,public,compact
from rfl_owner_referral_v343 import Model,Verify,encode,tag
R=E/'run1';C=m.read(E/'contract.json');ARMS=('D','R','O')
def log(f,ev,**q):f.write(json.dumps(dict(ev=ev,**q),separators=(',',':'),allow_nan=False)+'\n')
def predrows(model,X,k,ver=None):
    b,g,p,u=model.ask(X,k);out={'b':b,'g':g,'p':p,'u':u}
    if ver is not None:out['q']=ver.predict(X,b,g,p)
    return out
def at(q,j):return {k:(a[j].tolist() if isinstance(a[j],np.ndarray) else a[j].item()) for k,a in q.items()}
def send(q,check=False):return q['b'] if (q['q'][0]>q['q'][1] if check else q['u']>0) else None
class Study:
    parentplan=m.Study.parentplan
    def __init__(self,i,f):
        self.i=i;self.f=f
        self.s=s=m.old.prev.prev.Study(i);p=m.read(m.old.P/'run1'/f'{i}.json')
        self.parent=dict(decision=p['kept']['context_full'],anchor=s.anchor,inst=s.inst)
        if self.parent['decision']=='draft':
            key=p['final_plans']['context_full']['base'];assert not p['final_plans']['context_full']['rules']
            n=copy.deepcopy(s.readers['old_end'].net);n.load_state_dict(torch.load(m.old.P/'run1'/f'{i}_{key}.pt',weights_only=True,map_location='cpu'))
            s.readers['served339']=m.old.Reader(n);s.models['served339']=s.mkplan('served339');self.parent['weights']=m.old.prev.prev.old.netsha(n)
        key=m.read(m.P/'run1'/f'{i}.json')['models']['served'];ki=m.read(prev.P/'run1'/f'{i}.json')['models']['served']
        with np.load(m.P/'run1'/f'{i}_{key}.npz') as st:self.prior=m.Snapshot('paired',dict(st.items()),s.mu,s.sd,key)
        self.inst=None
        if ki!='N':
            with np.load(prev.P/'run1'/f'{i}_{ki}.npz') as st:self.inst=prev.Installed('paired',ki,dict(st.items()),s.mu,s.sd)
        self.seed=C['seed']+i;s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(bank,(off,n)) in enumerate(C['banks'].items()):
            gr=[s.arena.allocate(off+h*C['stride'],n,zone) for h,zone in enumerate(C['zones'])]
            rr=[r for z in zip(*gr) for r in z];self.ids[bank]=rr
            s.modes.update(zip(rr,m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True))
        self.model={k:Model(self.seed,k=='O') for k in ARMS};self.vf={k:Verify(self.seed) for k in ('D','R')}
        self.rng={k:np.random.default_rng(self.seed*37+j) for j,k in enumerate((*ARMS,'match'))};self.oi=0;self.cost=Counter();self.bill={k:Counter() for k in ARMS}
        self.wm={};self.half={};self.snap('initial')
        log(f,'origin',i=i,seed=self.seed,world=s.world,parent=self.parent,proposer=key,old_served=ki,scale='tanh(public/4)',params=sum(p.numel() for p in self.model['D'].net.parameters()),verifier_params=self.vf['D'].w.numel())
    def snap(self,stage):
        for k,n in self.model.items():np.savez_compressed(R/f'{self.i}_{k}_{stage}.npz',**n.dump())
    def observe(self,rr):
        pub=[public(self.s.arena.specs[r]) for r in rr];return encode(pub),np.array([q[1] for q in pub]),pub
    def play(self,phase,r,token,b,native=False):
        tap=m.Tap(self.prior,self.inst);plan=self.parentplan(r).add(v.Layer('readout',tap));args=(self.s.arena.specs[r],r,self.s.ps,plan,self.s.act)
        ep=v.Episode(*args) if native else OwnerEpisode(*args,b)
        done=ep.finish();tr=compact(done)
        a=tr[0];rec=dict(x=a[0],k=a[1],submitted=a[1],executed=a[2],b=None) if native else ep.receipt
        log(self.f,'path',phase=phase,r=r,tok=token,rc=rec,tr=tr,z=done.result,old=[(s['t'],s['p']['g']) for s in tap.sites],late=tap.actual)
        self.cost.update(episodes=1,steps=len(tr))
        return done.result,len(tr),tr
    def pay(self,k,steps):self.bill[k].update(episodes=1,steps=steps)
    def paired(self,phase,rr,idx):
        X,k,pub=self.observe(rr);mvs={};gs={}
        for arm in ('D','R'):
            n=self.model[arm];pred=predrows(n,X,k);b=pred['b'].copy()
            if phase=='discovery':
                rand=self.rng[arm];unif=(rand.integers(1,4,size=len(rr))+k)%4
                b=np.where(rand.random(len(rr))<.5,b,unif) if arm=='D' else unif
                g=n.ask(X,k,b)[1]
            else:g=pred['g']
            mvs[arm]=b;gs[arm]=g
        zz=[];yy={arm:[] for arm in ('D','R')}
        for j,r in enumerate(rr):
            moves={arm:[int(mvs[arm][j]),int(gs[arm][j])] for arm in ('D','R')}
            log(self.f,'trial_plan',r=r,phase=phase,round=idx,pub=pub[j],moves=moves)
            z,ns,tr=self.play(phase,r,'B',None);zz.append(z);outs={}
            if phase=='discovery' and idx==0 and j==0:
                an=self.play('identity',r,'V341_native',None,True);assert an[0]==z and an[2]==tr
            for arm,(b,g) in moves.items():
                if b not in outs:outs[b]=self.play(phase,r,str(b),b)[:2]
                y,nt=outs[b];yy[arm].append(y);self.pay(arm,ns);self.pay(arm,nt)
        losses={}
        for arm in ('D','R'):
            n=self.model[arm];b=mvs[arm];g=gs[arm]
            if phase=='discovery':
                n.observe(X,b,zz,yy[arm]);losses[arm]=n.fit(C['discover_steps'])
            else:
                _,gg,p,_=n.ask(X,k,b);assert np.array_equal(gg,g)
                self.vf[arm].add(X,b,g,p,[tag(z,y,int(g0)) for z,y,g0 in zip(zz,yy[arm],g)])
                losses[arm]=self.vf[arm].fit(C['verify_steps'])
        # Two separate natural tasks for every paid original+trial; no paired outcomes exposed.
        rr0=self.ids['ordinary'][self.oi:self.oi+2*len(rr)];self.oi+=len(rr0)
        Xo,ko,pubo=self.observe(rr0);b,g,pp,u=self.model['O'].ask(Xo,ko);rand=self.rng['O'];coin=rand.random(len(b));unif=(ko+rand.integers(1,4,size=len(b)))%4
        codes=np.where(coin<.25,-1,np.where(coin<.5,unif,np.where(u>0,b,-1)))
        oo=[]
        for j,r in enumerate(rr0):
            bb=int(codes[j]);log(self.f,'ordinary_plan',phase=phase,r=r,round=idx,pub=pubo[j],b=bb)
            y,nt,_=self.play('ordinary',r,'O',bb if bb>=0 else None);oo.append(y);self.pay('O',nt)
        self.model['O'].observe(Xo,codes,[-1]*len(oo),oo);losses['O']=self.model['O'].fit(C['discover_steps'])
        log(self.f,'fit',phase=phase,round=idx,losses=losses,bill=self.bill)
    def whole(self):
        rr=self.ids['whole'];X,k,pub=self.observe(rr);pred={arm:predrows(self.model[arm],X,k,self.vf.get(arm)) for arm in ARMS}
        totals={arm:Counter(rescue=0,harm=0) for arm in ARMS}
        for j,r in enumerate(rr):
            q={a:at(p,j) for a,p in pred.items()};msgs={a:send(q[a],a!='O') for a in ARMS}
            log(self.f,'whole_plan',r=r,pub=pub[j],forecast=q,msgs=msgs)
            z,ns,_=self.play('whole',r,'B',None)
            for arm in ARMS:
                y,nt,_=self.play('whole',r,arm,msgs[arm]);self.pay(arm,ns);self.pay(arm,nt)
                lab=tag(z,y,q[arm]['g']);totals[arm].update(rescue=lab==0,harm=lab==1)
        self.kept={a:c['rescue']>c['harm'] for a,c in totals.items()}
        log(self.f,'retain',ballot=totals,kept=self.kept)
    def held(self):
        rr=self.ids['test'];X,k,pub=self.observe(rr);pred={a:predrows(self.model[a],X,k,self.vf.get(a)) for a in ARMS}
        hp={a:self.half[a].predict(X,pred[a]['b'],pred[a]['g'],pred[a]['p']) for a in ('D','R')}
        batch=C['held_match_block'];dec={}
        for start in range(0,len(rr),batch):
            sub=rr[start:start+batch];before=[]
            for j,r in enumerate(sub,start):
                q={a:at(p,j) for a,p in pred.items()};msgs={}
                for a in ARMS:
                    raw=send(q[a]);m0=send(q[a],a!='O')
                    msgs[a]=m0 if self.kept[a] else None;msgs[a+'_candidate']=m0
                    if a!='O':
                        msgs[a+'_raw']=raw;msgs[a+'_half']=q[a]['b'] if hp[a][j,0]>hp[a][j,1] else None
                        q[a]['qh']=hp[a][j].tolist()
                before.append((q,msgs))
            n=sum(msgs['D'] is not None for q,msgs in before)
            sel=set(self.rng['match'].choice(len(sub),n,replace=False).tolist())
            for jj,r in enumerate(sub):
                q,msgs=before[jj];msgs['matched_random']=q['D']['b'] if jj in sel else None
                log(self.f,'held_plan',r=r,pub=pub[start+jj],forecast=q,msgs=msgs)
                dec[r]=msgs
        log(self.f,'seal',n=len(dec),kept=self.kept)
        for j,r in enumerate(rr):
            self.play('test',r,'B',None)
            for b in range(4):
                if b!=k[j]:self.play('test',r,str(b),b)
    def run(self):
        for phase in ('discovery','verify'):
            rr=self.ids[phase]
            for idx,x in enumerate(range(0,len(rr),C['block'])):
                self.paired(phase,rr[x:x+C['block']],idx)
                if phase=='verify' and idx==2:self.half=copy.deepcopy(self.vf)
            if phase=='discovery':self.snap('discovered')
        self.snap('final')
        for a,n in self.vf.items():np.savez(R/f'{self.i}_{a}_verify.npz',w=n.w.detach().numpy(),half=self.half[a].w.detach().numpy())
        assert self.oi==len(self.ids['ordinary']);self.whole();self.held()
        assert {b['episodes'] for b in self.bill.values()}=={9216}
        return dict(i=self.i,world=self.s.world,kept=self.kept,cost=self.cost,bill=self.bill,ordinary_roots=self.oi)
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            a=Study(i,f).run();log(f,'end',**a)
        m.save(R/f'{i}.json',a);print('complete',i,a['cost'],flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    R.mkdir();files=[Path(__file__),E/'owner.py',E/'MODEL.md',E/'contract.json',ROOT/'src/rfl_owner_referral_v343/__init__.py',P/'run342.py',prev.P/'run341.py',m.P/'run340.py',Path(v.__file__)]
    for i in C['sources']:
        k=m.read(m.P/'run1'/f'{i}.json')['models']['served'];l=m.read(prev.P/'run1'/f'{i}.json')['models']['served'];files += [m.P/'run1'/f'{i}.json',m.P/'run1'/f'{i}_{k}.npz',prev.P/'run1'/f'{i}.json']
        if l!='N':files.append(prev.P/'run1'/f'{i}_{l}.npz')
    m.save(R/'start.json',dict(utc=m.utc(),pins={a.relative_to(ROOT).as_posix():v.digest(a) for a in files}));ok=False;st=time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=C['parallel']) as p:
            list(p.map(work,C['sources']))
        ok=True
    finally:
        ids=[i for i in C['sources'] if (R/f'{i}.json').exists()];total=Counter()
        for i in ids:total.update(m.read(R/f'{i}.json')['cost'])
        ok=ok and len(ids)==8 and total['episodes']<=C['max_native_episodes'] and total['steps']<=C['max_native_steps']
        m.save(R/'exit.json',dict(complete=ok,done=ids,total=total,seconds=time.monotonic()-st,utc=m.utc()))
        if len(ids)==8:assert ok
if __name__=='__main__':main()

