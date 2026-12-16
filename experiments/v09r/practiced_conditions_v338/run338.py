"""A real sequence of history -> proposed condition -> distinguishing trials -> whole-practice decision."""
import sys,json,gzip,time,copy,traceback,hashlib
from pathlib import Path
from dataclasses import asdict
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
E=Path(__file__).resolve().parent;P=E.parent/'path_feedback_v337';Q=P/'action_assignment';ROOT=E.parents[2];R=E/'run1'
sys.path.insert(0,str(P))
import run337 as old
from rfl_practiced_conditions_v338 import Reader,Plan,sign,propose,weights,slices,buy,partial_data,train_cycle
read,save,utc,v=old.read,old.save,old.utc,old.v
C=read(E/'contract.json');Families=('uniform','directed');G='online'
def history(i,arc):
    rows=[dict(id='336:'+str(q['r']),x=q['x'],actions=q['actions'],ys=q['ys']) for q in arc if q['stage']==336 and q['i']==i]
    with gzip.open(P/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            e=json.loads(line)
            if e['event']=='receipt':
                q=e['record'];rows.append(dict(id='337:'+str(q['r']),x=q['x'],actions=q['actions'],ys=q['ys']))
            if e['event']=='update' and e['k']==12:break
    assert len(rows)==144 and len({q['id'] for q in rows})==len(rows)
    return rows
class Family:
    def __init__(self,ex,m,pre):
        self.m=m;self.ex=ex;self.current=ex.mkplan('old_end');self.baseline=self.current;self.draft=self.current
        self.net=copy.deepcopy(ex.readers['old_end'].net);self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0015,weight_decay=.0001)
        self.pre=list(pre);self.fresh=[];self.oldpack=partial_data([q for q in ex.arc if q['i']==ex.i]+pre[48:])
    def open(self,ep):
        self.hy,desc=propose(self.pre+self.fresh,self.current,self.m+':'+str(ep))
        self.hyplans=[self.current.plus(q) for q in self.hy];self.num=np.zeros(len(self.hy));self.ss=0.
        self.ex.emit('hypotheses',arm=self.m,cycle=ep,parent=self.current.obj(),rules=self.hy,search=desc,history=len(self.pre)+len(self.fresh))
    def choices(self,site):
        ps=[self.current,*self.hyplans]
        return [p.choose(site['x'],site['actions'])[0] for p in ps]
    def learn(self,ep):
        key=('net_u' if self.m=='uniform' else 'net_d')+'@'+str(ep);seed=self.ex.seed*697+ep
        fitted=train_cycle(self.net,self.opt,self.oldpack,self.fresh,seed)
        self.ex.readers[key]=Reader(copy.deepcopy(self.net));self.baseline=self.ex.mkplan(key)
        torch.save(self.net.state_dict(),R/f'{self.ex.i}_{key}.pt')
        self.lead=int(np.argmax(self.num)) if len(self.num) else None
        self.draft=self.hyplans[self.lead] if self.lead is not None else self.current
        self.ex.emit('nominate',arm=self.m,cycle=ep,lead=self.lead,weighted_gain=self.num.tolist(),weight2=self.ss,
                     draft=self.draft.obj(),net=key,weight_hash=old.netsha(self.net),fit=fitted)
class Study(old.Experiment):
    def __init__(self,i):
        arc=read(P/'run1'/'archive.json');super().__init__(i,arc);self.arc=arc;self.seed=C['seed']+i
        prev=read(P/'run1'/f'{i}.json');follow=read(Q/'run1'/f'{i}.json')
        self.anchor='path' if prev['kept']['path']=='draft' else 'incumbent'
        for m in ('end','path'):
            self.nets[m].load_state_dict(torch.load(P/'run1'/f'{i}_{m}.pt',weights_only=True,map_location='cpu'))
            assert old.netsha(self.nets[m])==prev['hash'][m]
        if follow['kept']=='draft':
            net=copy.deepcopy(self.nets['end']);net.load_state_dict(torch.load(Q/'run1'/f'{i}_relative.pt',weights_only=True,map_location='cpu'))
            self.models['prevrel']=Reader(net);self.anchor='prevrel'
        assert follow['anchor']==prev['kept']['path']
        self.online.net.load_state_dict(torch.load(P/'run1'/f'{i}_online.pt',weights_only=True,map_location='cpu'))
        self.online.updates=0;self.online.cache.clear();assert self.online.weights()==prev['online']
        self.readers={'old_end':Reader(self.nets['end'])}
        with np.load(P/'run1'/'scale.npz') as s:self.mu,self.sd=s['center'],s['scale']
        self.hist=history(i,arc);self.fs={m:Family(self,m,self.hist) for m in Families};self.bill={m:Counter() for m in (*Families,G)}
        self.arena=v.ChangingArena(self.seed);self.arena.set_world(self.world);self.bank={};self.modes={};self.at96={}
        for j,(k,(off,n)) in enumerate(C['banks'].items()):
            gr=[self.arena.allocate(off+C['stride']*l,n,z) for l,z in enumerate(C['zones'])];roots=[gr[l][h] for h in range(n) for l in range(3)]
            self.bank[k]=roots;self.modes.update(zip(roots,old.old.prev.slots(self.seed*53+137*j,len(roots)),strict=True))
    def mkplan(self,key):return Plan(self.readers,self.mu,self.sd,key)
    def actual(self,r,pl,ph,arm,tag='policy',k=None,charge=()):
        self.models['experiment_plan']=pl
        return self.run(r,'experiment_plan',ph,tag,k,charge,give=True,label=arm)
    def arm(self,m):
        if m in Families:return self.fs[m].current
        if m in ('net_d','net_u'):return self.fs['directed' if m=='net_d' else 'uniform'].baseline
        if m=='old_end':return self.mkplan('old_end')
        if m=='draft_d':return self.fs['directed'].draft
        return self.at96.get(m)
    def play(self,r,m,ph,tag='policy',k=None,label=None):
        arm=m if label is None else label;plan=self.arm(m)
        if plan is not None:return self.actual(r,plan,ph,arm,tag,k)[0]
        return self.run(r,self.anchor if m=='anchor' else m,ph,tag,k,label=arm)
    def resumed(self,r,ep,k):
        e=ep.finish();row=dict(case=r,role='K',route=ep.drive.route,fork=ep.drive.fork,**asdict(e));n=len(row['trace'])
        self.count.update(episodes=1,steps=n)
        for m in Families:self.bill[m].update(episodes=1,steps=n)
        self.emit('path',root=r,phase='practice',k=k,arm='shared',tag='K',charged=Families,Z=row['result'],trace=row['trace'])
        return row
    def block338(self,k,roots):
        scans={r:self.pause(r) for r in roots};available={r:d.site for r,(s,d) in scans.items() if d.site}
        cells=slices(available,k,self.seed,C['quota']);picks={};prob={};quote={};pp={};ww={}
        for m,f in self.fs.items():
            quote[m]={r:f.choices(s) for r,s in available.items()};ww[m]=weights(f.num,f.ss).tolist()
            picks[m],prob[m],pp[m]=buy(cells,quote[m],ww[m],m=='directed')
        self.emit('request',k=k,roots=roots,sites={r:dict(t=s['t'],x=s['x'],actions=s['actions'],steps_so_far=len(scans[r][0].trace)) for r,s in available.items()},
                  cells=cells,weights=ww,predictions=quote,probabilities=pp,bought=picks)
        bases={r:self.resumed(r,s,k) for r,(s,d) in scans.items()}
        for r,site in available.items():
            owners=[m for m in Families if r in picks[m]]
            y=[bases[r]['result'],None,None]
            if owners:
                for j,mode in enumerate(('closed','alt'),1):
                    q,d=self.run(r,mode,'practice',k=k,charge=owners,give=True)
                    assert (site['t'],site['x'],site['actions'])==(d.site['t'],d.site['x'],d.site['actions'])
                    v.observed(v.Question(d.frame,site['actions'][j]),bases[r],q);y[j]=q['result']
            for m,f in self.fs.items():
                ys=y.copy() if m in owners else [y[0],None,None]
                f.fresh.append(dict(id='p:'+str(r),x=site['x'],actions=site['actions'],ys=ys))
                if m in owners:
                    ix=quote[m][r];p=prob[m][r]
                    for j in range(len(f.hy)):f.num[j]+=sign(y[ix[j+1]],y[ix[0]])/p
                    f.ss+=(1/p)**2
            self.emit('observation',k=k,root=r,buyers=owners,ys=y)
        ne=len(roots)+2*len(picks['uniform']);assert len(picks['uniform'])==len(picks['directed']) and ne%2==0
        for r in roots[:ne//2]:self.ordinary(r,None,k)
    def whole(self,ep,roots):
        for m,f in self.fs.items():
            gains=Counter(current=0,condition=0,neural=0);incoming=[];candidates={'current':f.current,'condition':f.draft,'neural':f.baseline}
            for r in roots:
                zz={};yy=[None]*3;site=None
                for role,pl in candidates.items():
                    q,d=self.actual(r,pl,'whole',m,role,ep,(m,));zz[role]=q['result']
                    if not d.site:continue
                    s=d.site
                    if site is None:site=s
                    assert site['x']==s['x'] and site['actions']==s['actions']
                    j=s['d'];assert yy[j] in (None,q['result']);yy[j]=q['result']
                if site is not None:incoming.append(dict(id='w:'+str(r),x=site['x'],actions=site['actions'],ys=yy))
                for role in ('condition','neural'):gains[role]+=sign(zz[role],zz['current'])
            kept=max(('current','neural','condition'),key=lambda name:gains[name]);f.current=candidates[kept]
            self.emit('inherit',cycle=ep,arm=m,gains=gains,winner=kept,kept=f.current.obj(),added=len(incoming))
            f.fresh.extend(incoming)
        # Three trials per whole root per feedback learner; original ordinary learner gets the same episode budget.
        own=roots+self.bank['online_extra'][(ep-1)*24:ep*24]
        for r in own:self.ordinary(r,None,100+ep)
        assert len({b['episodes'] for b in self.bill.values()})==1
    def curve338(self,ep):
        for r in self.bank['curve']:
            for m in C['retain']:self.play(r,m,'curve',k=ep)
        self.emit('checkpoint',cycle=ep,bill=old.old.names(self.bill))
    def conduct(self):
        self.emit('origin',i=self.i,seed=self.seed,world=self.world,anchor=self.anchor,banks=self.bank,modes=self.modes,old_history=[q['id'] for q in self.hist])
        self.curve338(0)
        for ep in range(1,C['cycles']+1):
            for f in self.fs.values():f.open(ep)
            for j in range(6):
                off=((ep-1)*6+j)*24;self.block338(6*(ep-1)+j+1,self.bank['train'][off:off+24])
            for f in self.fs.values():f.learn(ep)
            self.whole(ep,self.bank['whole'][(ep-1)*48:ep*48])
            if ep==2:self.at96={'d96':self.fs['directed'].current,'net96':self.fs['directed'].baseline}
            if ep in C['checks']:self.curve338(ep)
        profiles={m:dict(current=[],draft=[]) for m in C['retain']};cost={m:Counter() for m in profiles};verdict={}
        for r in self.bank['panel']:
            anc=self.play(r,'anchor','panel')
            for m in profiles:
                q=self.play(r,m,'panel');profiles[m]['current'].append(anc['result']);profiles[m]['draft'].append(q['result'])
                cost[m].update(current=len(anc['trace']),draft=len(q['trace']))
        for m,vs in profiles.items():
            vct=v.select({n:tuple(a) for n,a in vs.items()},dict(cost[m]),('draft','current'))
            self.emit('retain',arm=m,verdict=vct);verdict[m]=vct['role']
        for r in self.bank['held']:
            raw={m:self.play(r,m,'held') for m in C['held']}
            for m,d in verdict.items():
                src=m if d=='draft' else 'anchor';q=self.play(r,src,'held','installed',label=m);assert q['trace']==raw[src]['trace']
        o=dict(i=self.i,world=self.world,counts=self.count,bill=self.bill,kept=verdict,
               final_plans={m:self.arm(m).obj() for m in ('directed','uniform','net_d','net_u','d96','net96','draft_d')},online=self.online.weights())
        torch.save(self.online.net.state_dict(),R/f'{self.i}_online.pt');self.emit('end',**o);return o
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as f:
            e=Study(i);e.log=f;res=e.conduct()
        save(R/f'{i}.json',res);print('source',i,'complete',flush=True)
    except Exception:
        (R/f'{i}_error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    R.mkdir();assert read(P/'run1'/'exit.json')['complete'] and read(Q/'run1'/'exit.json')['complete']
    files=[Path(__file__),E/'contract.json',E/'MODEL.md',ROOT/'src/rfl_practiced_conditions_v338/__init__.py',P/'run337.py',P/'run1'/'archive.json',P/'run1'/'scale.npz',P/'run1'/'start.json',Q/'run1'/'start.json',
           *(P/'run1'/(str(i)+s) for i in C['sources'] for s in ('.json','.jsonl.gz','_end.pt','_path.pt','_online.pt')),*(Q/'run1'/f'{i}.json' for i in C['sources'])]
    save(R/'start.json',dict(utc=utc(),contract=C,inputs={p.relative_to(ROOT).as_posix():v.digest(p) for p in files}));t=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['limits']['parallel']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        complete=[i for i in C['sources'] if (R/f'{i}.json').is_file()];counts=Counter()
        for i in complete:counts.update(read(R/f'{i}.json')['counts'])
        ok=ok and len(complete)==8 and counts['episodes']<=C['limits']['max_episodes'] and counts['steps']<=C['limits']['max_steps']
        save(R/'exit.json',dict(complete=ok,done=complete,counts=counts,seconds=time.monotonic()-t,utc=utc()))
        if len(complete)==8:assert ok
if __name__=='__main__':main()
