"""Fresh task execution. The opening-only actor is separate from the post-practice questioner."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy,gzip,sys,time,traceback,json,hashlib
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'owner_referral_v343'
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT/'src'))
import run343 as old
from rfl_response_guided_retry_v344 import Seeker,Deploy,Model,Verify,encode,observed,route,pack,targets,choice,tag,read_old_cond
m,v,log,at,predrows,send=old.m,old.v,old.log,old.at,old.predrows,old.send
C=m.read(E/'contract.json');R=E/'run1';BR=('F','T','U');AR=(*BR,'O')
def loadmodel(n,p):
    with np.load(p) as a:n.net.load_state_dict({k:torch.from_numpy(a[k].copy()) for k in a})
    return n
def dump(n,p):np.savez_compressed(p,**{k:t.detach().numpy() for k,t in n.net.state_dict().items()})
def flatq(model,X,k):
    b,g,p,u=model.ask(X,k);return dict(b=b,g=g,p=p,u=u)
class Study:
    parentplan=old.Study.parentplan;observe=old.Study.observe;play=old.Study.play;pay=old.Study.pay
    def __init__(self,i,f):
        self.i=i;self.f=f;self.s=s=m.old.prev.prev.Study(i);p=m.read(m.old.P/'run1'/f'{i}.json')
        self.parent=dict(decision=p['kept']['context_full'],anchor=s.anchor,inst=s.inst)
        if self.parent['decision']=='draft':
            conf=p['final_plans']['context_full'];assert not conf['rules'];key=conf['base']
            nn=copy.deepcopy(s.readers['old_end'].net)
            nn.load_state_dict(torch.load(m.old.P/'run1'/f'{i}_{key}.pt',map_location='cpu',weights_only=True))
            s.readers['served339']=m.old.Reader(nn);s.models['served339']=s.mkplan('served339');self.parent['weights']=m.old.prev.prev.old.netsha(nn)
        k=m.read(m.P/'run1'/f'{i}.json')['models']['served'];l=m.read(old.prev.P/'run1'/f'{i}.json')['models']['served']
        with np.load(m.P/'run1'/f'{i}_{k}.npz') as a:self.prior=m.Snapshot('paired',dict(a.items()),s.mu,s.sd,k)
        self.inst=None
        if l!='N':
            with np.load(old.prev.P/'run1'/f'{i}_{l}.npz') as a:self.inst=old.prev.Installed('paired',l,dict(a.items()),s.mu,s.sd)
        self.seed=C['seed']+i;s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(bank,(off,n)) in enumerate(C['banks'].items()):
            rr=[off+h*C['stride']+g for g in range(n) for h in range(3)]
            if bank!='ordinary':
                for h,zone in enumerate(C['zones']):assert list(s.arena.allocate(off+h*C['stride'],n,zone))==rr[h::3]
            s.modes.update(zip(rr,m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True));self.ids[bank]=rr
        w=P/'run1';self.first=loadmodel(Model(self.seed),w/f'{i}_D_final.npz');self.ov=Verify(self.seed)
        with np.load(w/f'{i}_D_verify.npz') as o:
            with torch.no_grad():self.ov.w.copy_(torch.from_numpy(o['w'].copy()))
        self.klive=m.read(w/f'{i}.json')['kept']['D'];self.shared=loadmodel(Deploy(self.seed),w/f'{i}_D_final.npz')
        self.mods={'O':loadmodel(Model(self.seed,True),w/f'{i}_O_final.npz')}
        self.asker={a:Seeker(a,self.seed) for a in ('F','I','T')};self.vf={a:Verify(self.seed) for a in BR}
        self.rng={k:np.random.default_rng(self.seed*71+j) for j,k in enumerate(('common','U','O','testU'))}
        self.cost=Counter();self.bill={a:Counter() for a in AR};self.oi=0;self.mid={}
        log(f,'origin',i=i,world=s.world,parent=self.parent,proposer=k,l=l,K343=self.klive,params={a:sum(p.numel() for p in n.net.parameters()) for a,n in self.asker.items()},opening_params=sum(p.numel() for p in self.shared.net.parameters()))
    def ordinary(self,n,phase,h):
        rr=self.ids['ordinary'][self.oi:self.oi+n];assert len(rr)==n
        for j,r in enumerate(rr,self.oi):self.s.arena.allocate(r,1,C['zones'][j%3])
        self.oi+=n;X,k,pub=self.observe(rr);net=self.mods['O'];b,g,p,u=net.ask(X,k)
        rng=self.rng['O'];p0=rng.random(n)
        codes=np.where(p0<.25,-1,np.where(p0<.5,(k+rng.integers(1,4,n))%4,np.where(u>0,b,-1)))
        ys=[]
        for j,r in enumerate(rr):
            code=int(codes[j]);log(self.f,'single',r=r,b=code,ph=phase,h=h)
            y,ns,_=self.play('ordinary',r,'O',None if code<0 else code);ys.append(y);self.pay('O',ns)
        net.observe(X,codes,[-1]*n,ys);return net.fit(C['train_steps'])
    def openings(self,X,k,mid=False):
        q={a:predrows(self.mods[a],X,k,self.vf.get(a)) for a in AR}
        q['K']=predrows(self.first,X,k,self.ov)
        if mid:
            for a,n in self.mid.items():q[a+'_mid']=flatq(n,X,k)
        return q
    def opening_msgs(self,qr,extra=False):
        p={a:send(qr[a],a!='O') for a in AR};p['K']=send(qr['K'],True) if self.klive else None;p['B']=None
        if extra:
            for a in AR:p[a+'_raw']=send(qr[a]);p[a+'_mid']=send(qr[a+'_mid'])
        return p
    def questionblock(self,phase,rr,h,anchor=None):
        X,k,pub=self.observe(rr);b1,g1,_,_=self.first.ask(X,k)
        if anchor is not None:assert all(anchor[r]==(int(b1[j]),int(g1[j])) for j,r in enumerate(rr))
        log(self.f,'initial_questions',ph=phase,h=h,rr=rr,b=b1.tolist(),g=g1.tolist())
        # Only these two paid paths exist until alternatives are committed.
        base=[];one=[];EJ=[];hh=[];ss=[]
        for j,r in enumerate(rr):
            z0=self.play(phase,r,'B',None);ya=self.play(phase,r,'first',int(b1[j]));base.append(z0);one.append(ya)
            if phase!='held':
                for a in BR:self.pay(a,z0[1]);self.pay(a,ya[1])
            if phase=='common' and h==0 and j==0:
                nc=self.play('identity',r,'native',None,True);assert nc[2]==z0[2] and nc[0]==z0[0]
            if targets(z0[0],ya[0]):
                EJ.append(j);x,s=pack(X[j],b1[j],z0[0],ya[0],observed(z0[2]),observed(ya[2]));hh.append(x);ss.append(s)
        sel={};labels=[];rows={a:([],[]) for a in BR};zs=[p[0] for p in base];y1=[q[0] for q in one]
        if phase!='common' and EJ:
            inp,seq=np.stack(hh),np.stack(ss);tables={a:self.asker[a].tables(inp,seq) for a in (('F','T','I') if phase=='held' else ('F','T'))}
            if phase=='held':oldy=read_old_cond(self.first,X[EJ],np.array(zs)[EJ])
        for l,j in enumerate(EJ):
            r=rr[j];z=zs[j];a1=int(b1[j]);k0=int(k[j]);y=y1[j];rem=[b for b in range(4) if b not in (k0,a1)]
            if phase=='common':
                rng=self.rng['common'];d=int(rng.choice(rem));g=int(rng.choice(targets(z,y)));q={'common':{'b':d,'g':g}}
            else:
                q={a:choice(py[l],mp[l],k0,a1,z,y) for a,(mp,py) in tables.items()}
                d=int(self.rng['testU' if phase=='held' else 'U'].choice(rem));mp,py=tables['T'];q['U']=choice(py[l],mp[l],k0,a1,z,y,d)
                if phase=='held':q['K_next']=choice(oldy[l],None,k0,a1,z,y)
            sel[j]=q
        log(self.f,'next_questions',ph=phase,h=h,rr=rr,eligible=EJ,q=[sel[j] for j in EJ])
        loc={j:l for l,j in enumerate(EJ)}
        for j,r in enumerate(rr):
            zz=zs[j];a1=int(b1[j]);ys={}
            if j in sel:
                q=sel[j]
                for a,fq in q.items():
                    b=fq['b']
                    if phase=='held':continue
                    if b not in ys:ys[b]=self.play(phase,r,str(b),b)
                    if phase=='common':
                        y,ns,tr=ys[b]
                        for arm in BR:self.pay(arm,ns)
                        l=loc[j];labels.append((hh[l],ss[l],b,route(base[j][2],tr),y))
                    else:self.pay(a,ys[b][1])
            if phase=='held':
                for b in range(4):
                    if b not in (k[j],a1):self.play(phase,r,str(b),b)
            else:
                for a in BR:
                    b=sel[j]['common' if phase=='common' else a]['b'] if j in sel else -1
                    rows[a][0].append(b);rows[a][1].append(-1 if b==-1 else ys[b][0])
        if phase=='held':return
        losses={}
        if phase=='common':
            for a,n in self.asker.items():n.add(labels);losses[a+'_ask']=n.fit(C['train_steps'])
            self.shared.record(X,zs,b1,y1,*rows['F']);losses['opening_shared']=self.shared.learn(C['train_steps'])
        else:
            for a in BR:
                n=self.mods[a];n.record(X,zs,b1,y1,*rows[a]);losses[a+'_opening']=n.learn(C['train_steps'])
        price=2*len(rr)+len(EJ);losses['ordinary']=self.ordinary(price,phase,h)
        assert len({c['episodes'] for c in self.bill.values()})==1
        log(self.f,'fit',ph=phase,h=h,n=len(rr),priced=price,losses=losses,bill=self.bill)
    def verify(self,rr,h):
        X,k,pub=self.observe(rr);q={a:flatq(self.mods[a],X,k) for a in BR};labels={a:[] for a in BR}
        log(self.f,'verify_ask',rr=rr,h=h,bs={a:p['b'].tolist() for a,p in q.items()},gs={a:p['g'].tolist() for a,p in q.items()})
        for j,r in enumerate(rr):
            z,ns,_=self.play('verify',r,'B',None);store={}
            for a,p in q.items():
                b=int(p['b'][j]);g=int(p['g'][j])
                if b not in store:store[b]=self.play('verify',r,str(b),b)[:2]
                y,nt=store[b];self.pay(a,ns);self.pay(a,nt);labels[a].append(tag(z,y,g))
        loss={}
        for a,p in q.items():
            cal=self.vf[a];cal.add(X,p['b'],p['g'],p['p'],labels[a]);loss[a]=cal.fit(C['verify_steps'])
        loss['O']=self.ordinary(2*len(rr),'verify',h);log(self.f,'fit',ph='verify',h=h,n=len(rr),priced=2*len(rr),losses=loss,bill=self.bill)
    def whole(self):
        rr=self.ids['whole'];X,k,pub=self.observe(rr);ps=self.openings(X,k)
        ballot={a:Counter(rescue=0,harm=0) for a in ('K',*AR)}
        for j,r in enumerate(rr):
            q={a:at(p,j) for a,p in ps.items()};msgs=self.opening_msgs(q)
            log(self.f,'whole_choices',r=r,pub=pub[j],goals={n:row['g'] for n,row in q.items()},msgs=msgs)
            store={None:self.play('whole',r,'B',None)[:2]};z,ns=store[None]
            for a in ('K',*AR):
                b=msgs[a]
                if b not in store:store[b]=self.play('whole',r,str(b),b)[:2]
                y,nt=store[b];l=tag(z,y,q[a]['g']);ballot[a].update(rescue=l==0,harm=l==1)
            for a in AR:
                for t in (None,msgs['K'],msgs[a]):self.pay(a,store[t][1])
        score={a:v0['rescue']-v0['harm'] for a,v0 in ballot.items()};score['B']=0
        self.live={a:max(('K','B',a),key=score.get) for a in AR};log(self.f,'retain',ballot=ballot,live=self.live)
    def run(self):
        for phase in ('common','practice','verify'):
            rs=self.ids[phase]
            for j,k in enumerate(range(0,len(rs),C['block'])):
                rr=rs[k:k+C['block']]
                if phase=='verify':self.verify(rr,j)
                else:self.questionblock(phase,rr,j)
                if phase=='practice' and k+C['block']==len(rs)//2:
                    for a in AR:
                        self.mid[a]=Model(self.seed,a=='O');self.mid[a].net.load_state_dict(self.mods[a].net.state_dict());dump(self.mid[a],R/f'{self.i}_{a}_mid.npz')
            if phase=='common':
                for a in BR:self.mods[a]=copy.deepcopy(self.shared)
                for a,n in self.asker.items():dump(n,R/f'{self.i}_ask_{a}.npz')
                dump(self.shared,R/f'{self.i}_common.npz')
            if phase=='practice':
                for a in BR:dump(self.mods[a],R/f'{self.i}_{a}_opening.npz')
        dump(self.mods['O'],R/f'{self.i}_O_opening.npz')
        for a,n in self.vf.items():np.savez(R/f'{self.i}_{a}_verify.npz',w=n.w.detach().numpy())
        self.whole();rr=self.ids['held'];X,k,pub=self.observe(rr);p=self.openings(X,k,True);anchor={}
        for j,r in enumerate(rr):
            q={a:at(vv,j) for a,vv in p.items()};msgs=self.opening_msgs(q,True)
            log(self.f,'held_opening',r=r,pub=pub[j],q=q,msgs=msgs);anchor[r]=(q['K']['b'],q['K']['g'])
        log(self.f,'sealed_openings',n=len(rr),live=self.live)
        for j,k in enumerate(range(0,len(rr),C['block'])):self.questionblock('held',rr[k:k+C['block']],j,anchor)
        assert len({c['episodes'] for c in self.bill.values()})==1
        return dict(i=self.i,world=self.s.world,cost=self.cost,bill=self.bill,ordinary_roots=self.oi,klive=self.klive,live=self.live)
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            result=Study(i,f).run();log(f,'end',**result)
        m.save(R/f'{i}.json',result);print('done',i,result['cost'],flush=True);return i
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert m.read(P/'run1/exit.json')['complete'];R.mkdir()
    paths=[Path(__file__),E/'MODEL.md',E/'contract.json',ROOT/'src/rfl_response_guided_retry_v344/__init__.py',P/'run343.py',P/'owner.py',ROOT/'src/rfl_owner_referral_v343/__init__.py',Path(v.__file__),P/'run1/exit.json']
    for i in C['sources']:
        for n in (f'{i}.json',f'{i}_D_final.npz',f'{i}_D_verify.npz',f'{i}_O_final.npz'):paths.append(P/'run1'/n)
        k=m.read(m.P/'run1'/f'{i}.json')['models']['served'];l=m.read(old.prev.P/'run1'/f'{i}.json')['models']['served']
        paths.extend([m.P/'run1'/f'{i}.json',m.P/'run1'/f'{i}_{k}.npz',old.prev.P/'run1'/f'{i}.json'])
        if l!='N':paths.append(old.prev.P/'run1'/f'{i}_{l}.npz')
    m.save(R/'start.json',dict(utc=m.utc(),pins={p.relative_to(ROOT).as_posix():v.digest(p) for p in paths}))
    st=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        ids=[i for i in C['sources'] if (R/f'{i}.json').exists()];tot=Counter()
        for i in ids:tot.update(m.read(R/f'{i}.json')['cost'])
        ok=ok and len(ids)==len(C['sources']) and tot['episodes']<=C['max_paths'] and tot['steps']<=C['max_steps']
        m.save(R/'exit.json',dict(complete=ok,done=ids,cost=tot,seconds=time.monotonic()-st,utc=m.utc()))
        if len(ids)==len(C['sources']):assert ok
if __name__=='__main__':main()

