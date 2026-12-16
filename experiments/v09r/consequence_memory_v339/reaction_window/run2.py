import sys,json,gzip,time,traceback
from pathlib import Path
from dataclasses import asdict
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
E=Path(__file__).resolve().parent;P=E.parent;R=E/'run2'
sys.path.insert(0,str(P))
import run339 as main
from review337 import first,input_at,mask
from rfl_reopen_default_v336 import sensed
v=main.v;read,save,utc=main.read,main.save,main.utc
def manifest(i):
    nodes={};items=[]
    with gzip.open(P/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            e=json.loads(line);t=e['event']
            if t=='origin':org=e
            if t=='issued' and e['arm']=='context':
                for h in e['nodes']:nodes[h['id']]=h
            if t=='request':rq=e;paths={}
            if t=='path' and e['phase']=='practice':paths[e['root'],e['arm']]=e
            if t=='answer' and 'context' in e['buyers']:
                r=e['root'];foc=rq['focus']['context'][str(r)]
                if not foc:continue
                s=rq['sites'][str(r)];h=nodes[foc['h']];a=[s['actions'].index(h[j]) for j in ('src','dst')]
                arms=[('shared','closed','alt')[j] for j in a];branches=[paths[r,b] for b in arms]
                if branches[0]['Z']!=branches[1]['Z']:continue
                tt=s['t'];loss=[first(b['trace'],tt)[0] for b in branches];valid=[(min(ll),g,max(ll),int(ll[1]>ll[0])) for g,ll in enumerate(zip(*loss)) if min(ll)>=0 and ll[0]!=ll[1]]
                if not valid:continue
                lo,g,hi,j=min(valid);row=dict(root=r,question=h['id'],practice_block=e['k'],oldseq=e['seq'],t=tt,compared_roles=arms,
                                               from_roles=a,delayed_index=j,goal=1<<g,lo=tt+lo+1,hi=tt+hi,z=branches[j]['Z'],old_loss_lag=loss,
                                               slow=branches[j]['trace'],other=branches[1-j]['trace'])
                items.append(row)
                if len(items)==24:break
            if t=='end_fit' and e['ep']==8:break
    assert len({q['root'] for q in items})==len(items)
    return org,items
def val(z,y,g):return -1 if z&~y else int(bool((y&~z)&g))
class Memory:
    def __init__(self,mu,sd):self.mu=mu;self.sd=sd;self.items=[]
    def key(self,x):return np.tanh((np.array(x)-self.mu)/self.sd)
    def predict(self,x,a,g):
        z=self.key(x);ds={j:0. for j in range(4)};sw=0.;count=0
        for h,w,old,goal,ys,root in self.items:
            if a!=old or g!=goal:continue
            k=1/(1+np.square(z-w).mean());sw+=k;count+=1
            for b in range(4):ds[b]+=float(k)*val(ys[old],ys[b],g)
        ds={b:s/(1+sw) for b,s in ds.items()};rc=max((a,*sorted(set(range(4))-{a})),key=lambda b:ds[b])
        return rc,ds,count
class Window:
    def __init__(self,q,learner,role):self.q=q;self.memory=learner;self.role=role;self.ask=None
    def decide(self,f,h,mode=None):
        t=f.now.tick
        if self.ask is not None or not self.q['lo']<=t<=self.q['hi']:return None,None
        a=f.now.action;x=sensed(f.now.current,f.now.past).tolist()
        if self.role=='live':b,ds,ct=self.memory.predict(x,a,self.q['goal'])
        else:b=sorted(set(range(4))-{a})[int(self.role)];ds=None;ct=None
        self.ask=dict(t=t,x=x,a=a,b=b,model_scores=ds,prior_matching=ct)
        return (b if b!=a else None),None
def run(i):
    torch.set_num_threads(1);org,items=manifest(i)
    with gzip.open(E/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:sealed=json.loads(next(f))['roots']
    assert [q['root'] for q in sealed]==[q['root'] for q in items];skipped=items[0]['root'];items=items[1:]
    s=main.prev.Study(i);s.seed=org['seed'];s.arena=v.ChangingArena(s.seed);s.arena.set_world(org['world'])
    off,n=main.C['banks']['train'];sets=[s.arena.allocate(off+2000*l,n,z) for l,z in enumerate(main.C['zones'])]
    assert org['banks']['train']==[sets[l][j] for j in range(n) for l in range(3)]
    s.modes={q['root']:org['modes'][str(q['root'])] for q in items};mem=Memory(s.mu,s.sd);out=Counter();tally=Counter()
    with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as log:
        def emit(name,**k):log.write(json.dumps(dict(event=name,**k),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        emit('manifest',roots=[{k:v for k,v in q.items() if k not in ('slow','other')} for q in items],source=i,seed=s.seed,excluded_first_attempt=skipped)
        for seq,q in enumerate(items):
            rr=q['root'];old=q['slow'];z=q['z'];g=q['goal'];assert not z&g;row={};ask={};out['windows']+=1
            emit('issue',q=q,prior_count=len(mem.items))
            for role in ('live','0','1','2'):
                w=Window(q,mem,role);delayed=q['compared_roles'][q['delayed_index']];ori=s.dec(rr,'scout' if delayed=='shared' else delayed)
                pl=s.plan.add(v.Layer('readout',ori)).add(v.Layer('readout',w))
                rr0=v.execute(s.arena,[],rr,s.ps,pl,s.act,'reaction_'+role);tr=v.normalize(rr0['trace']);y=rr0['result'];emit('path',root=rr,role=role,ask=w.ask,Z=y,trace=tr);assert mask(tr)==y
                assert ori.site and ori.site['t']==q['t'] and tr[:q['t']+1]==old[:q['t']+1];assert ori.site['d']==q['from_roles'][q['delayed_index']]
                if w.ask is None:assert tr==old
                else:
                    t=w.ask['t'];a,b=w.ask['a'],w.ask['b']
                    assert tr[:t]==old[:t] and tr[t]['at']['x']==old[t]['at']['x'] and input_at(tr,t)==w.ask['x']
                    assert old[t]['at']['action']==a and tr[t]['at']['action']==b
                    if b==a:assert tr==old
                row[role]=(y,tr);ask[role]=w.ask;tally.update(episodes=1,steps=len(tr))
            h=ask['live']
            if h is None:
                assert all(x is None for x in ask.values());out['closed']+=1;continue
            out['open']+=1;a,b=h['a'],h['b'];ys={a:z};others={}
            for role in ('0','1','2'):
                r=ask[role];assert r and all(r[k]==h[k] for k in ('t','a','x'));ys[r['b']]=row[role][0];others[r['b']]=row[role][1]
            assert len(ys)==4 and row['live'][1]==(old if a==b else others[b]);effect=val(z,row['live'][0],g)
            out.update(any_preserving_rescue=int(any(val(z,y,g)>0 for y in ys.values())),any_harm=int(any(z&~y for y in ys.values())),
                       live_switched=int(b!=a),live_won=int(effect>0),live_harmed=int(effect<0),live_other=int(row['live'][0]!=z and effect==0),
                       live_no_change_goal=int(row['live'][0]==z),matching_past_available=int(h['prior_matching']>0))
            mem.items.append((h['x'],mem.key(h['x']),a,g,ys,rr));emit('learn',root=rr,goal=g,ys=ys,after=len(mem.items))
        emit('end',source=i,cost=tally,measured=out)
    result=dict(source=i,cost=tally,measured=out);save(R/f'{i}.json',result);return result
def work(i):
    try:return run(i)
    except Exception:
        (R/f'{i}_error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def go():
    assert read(P/'run1'/'exit.json')['complete'];R.mkdir();start=time.monotonic()
    pins=[E/'wire_correction.json',E/'run1'/'exit.json',E/'contract.json',Path(__file__),P/'run339.py',P/'process_evidence.json',P/'run1'/'exit.json']+[P/'run1'/f'{i}.jsonl.gz' for i in range(8)]
    save(R/'start.json',dict(utc=utc(),sha={str(p.relative_to(P)):v.digest(p) for p in pins}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(work,range(8)))
        ok=True
    finally:
        done=[i for i in range(8) if (R/f'{i}.json').exists()];c=Counter();ws=Counter()
        for i in done:
            d=read(R/f'{i}.json');c.update(d['cost']);ws.update(d['measured'])
        ok=ok and len(done)==8 and c['episodes']==4*ws['windows']<=768 and c['steps']<=10752
        save(R/'exit.json',dict(utc=utc(),seconds=time.monotonic()-start,complete=ok,done=done,cost=c,measured=ws))
        if len(done)==8:assert ok
if __name__=='__main__':go()
