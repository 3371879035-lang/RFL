"""V339 real environment work: issue, buy, learn, requalify, try the complete plan, keep or decline."""
import sys,copy,time,traceback,gzip,json
from pathlib import Path
from dataclasses import asdict
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'practiced_conditions_v338';R=E/'run1'
sys.path.insert(0,str(P))
import run338 as prev
from rfl_consequence_memory_v339 import Forecaster, Ledger, register, allocation
from rfl_practiced_conditions_v338 import propose,Reader,slices,partial_data,sign
from rfl_path_feedback_v337 import step,subset,combined
read,save,utc,v=prev.read,prev.save,prev.utc,prev.v
C=read(E/'contract.json');F=('flat','context');A=('full','fresh');G='online';ALL=tuple(f+'_'+a for f in F for a in A)
def training_history(i):
    records=[];rules=[];hashes={}
    with gzip.open(P/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for s in f:
            e=json.loads(s);t=e['event']
            if t=='hypotheses' and e['arm']=='directed':
                rules.extend((6*(e['cycle']-1)+1,dict(h,id='338:'+h['id'])) for h in e['rules'])
            elif t=='request':req=e
            elif t=='observation':
                r=str(e['root']);site=req['sites'][r];b='directed' in e['buyers']
                records.append(dict(id='338:'+r,x=site['x'],actions=site['actions'],stamp=e['k'],p=req['probabilities']['directed'][r] if b else None,ys=e['ys'] if b else [e['ys'][0],None,None]))
            elif t=='nominate' and e['arm']=='directed':hashes[e['net']]=e['weight_hash']
            elif t=='checkpoint' and e['cycle']==6:break
    assert len({q['id'] for q in records})==len(records) and len(hashes)==6
    return records,rules,hashes
class Family:
    def __init__(self,ex,m,rs,issues):
        self.ex,self.m=ex,m;self.base=ex.startnet;self.live={a:ex.startpolicy for a in A};self.draft=self.live.copy()
        self.nodes=[];self.old=list(ex.hist)+rs;self.new=[];self.tracehead=Forecaster(ex.mu,ex.sd,ex.seed)
        self.tracehead.add(self.old);self.warm=self.tracehead.train(120)
        for b,h in issues:register(self.nodes,[h],b)
        self.oldpack=partial_data([q for q in ex.arc if q['i']==ex.i]+ex.hist[48:]+rs)
        self.net=copy.deepcopy(ex.readers[self.base.base].net);self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0015,weight_decay=.0001)
    def open(self,ep):
        k=36+9*(ep-1)+1;hs,search=propose(self.old+self.new,self.base,f'339:{self.m}:{ep}');self.fresh=register(self.nodes,hs,k)
        self.led=Ledger(self.nodes,self.base);self.led.add(self.old+self.new);self.cur=Ledger(self.nodes,self.base)
        self.ex.emit('issued',arm=self.m,ep=ep,base=self.base.obj(),rules=hs,fresh=[self.nodes[j]['id'] for j in self.fresh],nodes=self.nodes,prior=self.led.n.tolist(),search=search)
    def feedback(self,rows,k):
        self.new.extend(rows);self.led.add(rows);self.cur.add(rows);self.tracehead.add(rows)
        loss=self.tracehead.train(6)
        self.ex.emit('forecast_fit',arm=self.m,k=k,records=len(self.tracehead.ids),counts=self.tracehead.count.tolist(),updates=6,loss=loss)
    def finish(self,ep):
        self.cur.cover=self.led.cover
        for a,l,ix in (('full',self.led,list(range(len(self.nodes)))),('fresh',self.cur,self.fresh)):
            j,rank=l.nominate(ix,9*24);self.draft[a]=self.base.plus(self.nodes[j]) if j is not None else self.base
            self.ex.emit('nominate',ep=ep,arm=self.m+'_'+a,comparison=rank,draft=self.draft[a].obj(),previous=self.live[a].obj())
        ds=partial_data(self.new);g=np.random.default_rng(self.ex.seed*697+ep);loss=[]
        for _ in range(108):
            a=g.integers(len(self.oldpack[0]),size=16);b=g.integers(len(self.new),size=16)
            loss.append(step(self.net,self.opt,combined(subset(self.oldpack,a),subset(ds,b))))
        key=self.m+'@'+str(ep);self.ex.readers[key]=Reader(copy.deepcopy(self.net));self.base=self.ex.mkplan(key)
        torch.save(self.net.state_dict(),R/f'{self.ex.i}_{key}.pt')
        self.ex.emit('end_fit',ep=ep,arm=self.m,base=key,hash=prev.old.netsha(self.net),updates=len(loss),loss=float(np.mean(loss)))
class Study(prev.Study):
    def __init__(self,i):
        super().__init__(i)
        rs,issues,hashes=training_history(i);o=read(P/'run1'/f'{i}.json')
        key=o['final_plans']['directed']['base'];final=o['final_plans']['net_d']['base']
        for k in {key,final}-{'old_end'}:
            n=copy.deepcopy(self.readers['old_end'].net);n.load_state_dict(torch.load(P/'run1'/f'{i}_{k}.pt',map_location='cpu',weights_only=True))
            assert prev.old.netsha(n)==hashes[k];self.readers['338:'+k]=Reader(n)
        nm=lambda k:k if k=='old_end' else '338:'+k
        self.startnet=self.mkplan(nm(final));self.startpolicy=self.mkplan(nm(key))
        known={h['id']:h for b,h in issues}
        for u in o['final_plans']['directed']['rules']:self.startpolicy=self.startpolicy.plus(known['338:'+u])
        assert o['kept']['directed']=='current'
        self.online.net.load_state_dict(torch.load(P/'run1'/f'{i}_online.pt',map_location='cpu',weights_only=True))
        self.online.cache.clear();self.online.updates=0;assert self.online.weights()==o['online']
        self.seed=C['seed']+i;self.fs={m:Family(self,m,rs,issues) for m in F};self.bill={m:Counter() for m in (*ALL,G)};self.half={}
        self.bank={};self.modes={};self.arena=v.ChangingArena(self.seed);self.arena.set_world(self.world)
        for j,(b,(off,n)) in enumerate(C['banks'].items()):
            sets=[self.arena.allocate(off+C['stride']*l,n,z) for l,z in enumerate(C['zones'])]
            rr=[sets[l][h] for h in range(n) for l in range(3)];self.bank[b]=rr;self.modes.update(zip(rr,prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True))
    def arm(self,m):
        if m in self.half:return self.half[m]
        if m in ('start_net','start_policy'):return self.startnet if m=='start_net' else self.startpolicy
        for name,f in self.fs.items():
            if m==name+'_net':return f.base
            for a in A:
                if m==name+'_'+a:return f.live[a]
        return None
    def block339(self,k,roots):
        paused={r:self.pause(r) for r in roots};sites={r:d.site for r,(ep,d) in paused.items() if d.site}
        cells=slices(sites,k,self.seed,C['quota']);focus={};bought={};pp={}
        for m,f in self.fs.items():
            focus[m]=f.led.quote(sites,f.tracehead,True);dd={u:allocation(cells,focus[m],u) for u in F}
            bought[m]=dd[m][0];pp[m]={u:dd[u][1] for u in F}
        self.emit('request',k=k,roots=roots,sites={r:dict(x=s['x'],t=s['t'],actions=s['actions'],steps_so_far=len(paused[r][0].trace)) for r,s in sites.items()},
                  cells=cells,focus=focus,propensity=pp,bought=bought)
        bases={};new={m:[] for m in F}
        for r,(ep,d) in paused.items():
            row=dict(case=r,role='K',route=ep.drive.route,fork=ep.drive.fork,**asdict(ep.finish()));bases[r]=row;steps=len(row['trace'])
            self.count.update(episodes=1,steps=steps)
            for m in ALL:self.bill[m].update(episodes=1,steps=steps)
            self.emit('path',phase='practice',root=r,arm='shared',tag='K',k=k,charged=ALL,Z=row['result'],trace=row['trace'])
        for r,s in sites.items():
            buyers=[m for m in F if r in bought[m]];ys=[bases[r]['result'],None,None]
            if buyers:
                for j,u in enumerate(('closed','alt'),1):
                    q,d=self.run(r,u,'practice',k=k,charge=[m+'_'+a for m in buyers for a in A],give=True)
                    assert (s['x'],s['actions'],s['t'])==(d.site['x'],d.site['actions'],d.site['t'])
                    v.observed(v.Question(d.frame,s['actions'][j]),bases[r],q);ys[j]=q['result']
            for m in F:new[m].append(dict(x=s['x'],actions=s['actions'],ys=ys.copy() if m in buyers else [ys[0],None,None],
                                           stamp=k+36,p=pp[m][m][r] if m in buyers else None,id='339:'+str(r)))
            self.emit('answer',k=k,root=r,buyers=buyers,ys=ys)
        for m,f in self.fs.items():f.feedback(new[m],k)
        ne=len(roots)+2*len(bought['flat']);assert len(bought['flat'])==len(bought['context'])
        for r in roots[:ne//2]:self.ordinary(r,None,k)
    def whole339(self,ep,roots):
        for m,f in self.fs.items():
            ps={a+'_current':f.live[a] for a in A}|{a+'_draft':f.draft[a] for a in A}|{'neural':f.base}
            gain={a:Counter(current=0,neural=0,draft=0) for a in A}
            for r in roots:
                y={}
                for tag,pl in ps.items():
                    charge=[m+'_'+a for a in A if tag=='neural' or tag.startswith(a+'_')];y[tag]=self.actual(r,pl,'whole',m,tag,ep,charge)[0]['result']
                for a in A:
                    for u,src in (('draft',a+'_draft'),('neural','neural')):gain[a][u]+=sign(y[src],y[a+'_current'])
            for a in A:
                u=max(('current','neural','draft'),key=gain[a].get);f.live[a]=ps['neural' if u=='neural' else a+'_'+u]
                self.emit('inherit',arm=m+'_'+a,ep=ep,gains=gain[a],winner=u,kept=f.live[a].obj())
        for r in roots+self.bank['online_extra'][(ep-1)*24:ep*24]:self.ordinary(r,None,100+ep)
        assert len({b['episodes'] for b in self.bill.values()})==1
    def curve339(self,ep):
        for r in self.bank['curve']:
            for m in C['policies']:self.play(r,m,'curve',k=ep)
        self.emit('checkpoint',ep=ep,bill=self.bill)
    def conduct(self):
        self.emit('origin',i=self.i,world=self.world,seed=self.seed,banks=self.bank,modes=self.modes,anchor=self.anchor,startnet=self.startnet.obj(),startpolicy=self.startpolicy.obj(),
                  warm={m:dict(history=len(f.old),paired=len(f.tracehead.ids),loss=f.warm,updates=120) for m,f in self.fs.items()})
        self.curve339(0)
        for ep in range(1,9):
            for f in self.fs.values():f.open(ep)
            for j in range(9):
                k=(ep-1)*9+j+1;self.block339(k,self.bank['train'][(k-1)*24:k*24])
            for f in self.fs.values():f.finish(ep)
            self.whole339(ep,self.bank['whole'][(ep-1)*48:ep*48])
            if ep==4:self.half={'half_'+a:self.arm('context_'+a) for a in ('full','fresh','net')}
            if ep in C['checks']:self.curve339(ep)
        pv={m:{'current':[],'draft':[]} for m in C['policies']};cost={m:Counter() for m in pv};verdict={}
        for r in self.bank['panel']:
            base=self.play(r,'anchor','panel')
            for m in pv:
                d=self.play(r,m,'panel');pv[m]['current'].append(base['result']);pv[m]['draft'].append(d['result'])
                cost[m].update(current=len(base['trace']),draft=len(d['trace']))
        for m in pv:
            vs=v.select({u:tuple(z) for u,z in pv[m].items()},dict(cost[m]),('draft','current'));verdict[m]=vs['role'];self.emit('retain',arm=m,verdict=vs)
        for m,f in self.fs.items():
            torch.save(f.tracehead.net.state_dict(),R/f'{self.i}_{m}_head.pt')
            self.emit('frozen',arm=m,base=f.led.base.obj(),rules=f.nodes,n=f.led.n.tolist(),red=f.led.red().tolist(),pair_count=f.tracehead.count.tolist(),weights=prev.old.netsha(f.tracehead.net))
        for j in range(0,len(self.bank['held']),24):
            roots=self.bank['held'][j:j+24];sites={};br={}
            # Run factual K first: quotes use ONLY its reached pre-action prefix plus frozen memory.
            for r in roots:
                q,d=self.run(r,'veto','held',give=True);br[r]=q
                if d.site:sites[r]=d.site
            cells=slices(sites,1000+j,self.seed,C['quota'])
            for m,f in self.fs.items():
                q=f.led.quote(sites,f.tracehead,False);pp={u:allocation(cells,q,u)[1] for u in F}
                self.emit('held_questions',arm=m,ix=j,focus=q,cells=cells,prob=pp)
            for r in roots:
                raw={m:self.play(r,m,'held') for m in C['held'] if m!='veto'}|{'veto':br[r]}
                for m,u in verdict.items():
                    src=m if u=='draft' else 'anchor';d=self.play(r,src,'held','installed',label=m);assert raw[src]['trace']==d['trace']
        out=dict(i=self.i,world=self.world,counts=self.count,bill=self.bill,kept=verdict,final_plans={m:self.arm(m).obj() for m in C['held'] if self.arm(m) is not None},online=self.online.weights())
        torch.save(self.online.net.state_dict(),R/f'{self.i}_online.pt');self.emit('end',**out);return out
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf-8',compresslevel=2) as f:
            s=Study(i);s.log=f;o=s.conduct()
        save(R/f'{i}.json',o);print('complete source',i,flush=True)
    except Exception:
        (R/f'{i}_error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(P/'run1'/'exit.json')['complete'];R.mkdir()
    pins=[E/'contract.json',E/'MODEL.md',Path(__file__),ROOT/'src/rfl_consequence_memory_v339/__init__.py',ROOT/'src/rfl_practiced_conditions_v338/__init__.py',P/'run338.py',P/'run1'/'start.json',P/'run1'/'exit.json']
    for i in C['sources']:pins.extend([P/'run1'/f'{i}.jsonl.gz',P/'run1'/f'{i}.json',P/'run1'/f'{i}_online.pt',*sorted((P/'run1').glob(f'{i}_net_d@*.pt'))])
    t=time.monotonic();save(R/'start.json',dict(utc=utc(),pins={p.relative_to(ROOT).as_posix():v.digest(p) for p in pins},contract=C,torch=torch.__version__));ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['limits']['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];c=Counter()
        for i in done:c.update(read(R/f'{i}.json')['counts'])
        ok=ok and len(done)==8 and c['episodes']<=C['limits']['max_episodes'] and c['steps']<=C['limits']['max_steps']
        save(R/'exit.json',dict(utc=utc(),started=read(R/'start.json')['utc'],seconds=time.monotonic()-t,complete=ok,done=done,counts=c))
        if len(done)==8:assert ok
if __name__=='__main__':main()
