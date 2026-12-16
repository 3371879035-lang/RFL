"""New actions only; the three V341 branches remain sealed. Read-back tally uses captured traces."""
import sys,json,gzip,time,traceback,hashlib,copy
from pathlib import Path
from collections import Counter,defaultdict
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
E=Path(__file__).resolve().parent;P=E.parent;R=E/'run1';sys.path.insert(0,str(P))
import run341 as m
from read341 import events,mask,category
from rfl_live_reaction_v340 import feat,soft,GAIN,HARM
C=m.read(E/'contract.json');V=m.v
def historical(i):
    rows=defaultdict(dict);org=None
    for e in events(P/'run1'/f'{i}.jsonl.gz'):
        if e['event']=='origin':org=e
        if e['event']=='path' and ((e['ph']=='held' and e['role'] in ('old','K')) or e['ph']=='answer'):
            rows[e['r']][e['role']]=e
    assert len(rows)==384
    return org,{r:u['K'] for r,u in rows.items() if u['K']['sites']
                and not(u['K']['z'] & (g:=u['K']['sites'][0]['p']['g'])) and
                all(category(u['K']['z'],u[role]['z'],g)!=2 for role in ('old','L'))}
def scores(w,x,a,mu,sd,g):
    h=feat(x,a,mu,sd)
    for j in (0,2):h=np.tanh(w[f'{j}.weight']@h+w[f'{j}.bias'])
    q=w['4.weight']@h+w['4.bias'];alive=int(x[8])+2*int(x[9]);bad=(np.arange(4)&~alive)!=0
    k=soft(np.where(bad,-1e9,q[:4]));y=soft(np.where(bad[None,None,:],-1e9,q[4:68].reshape(4,4,4)))
    joint=k[None,:,None]*y
    return (joint*(GAIN[0 if g==1 else 1]-HARM)[None,:,:]).sum((1,2))
class Replay:
    parentplan=m.Study.parentplan
    def __init__(self,i,org):
        self.s=s=m.old.prev.prev.Study(i);self.parent=org['parent'];seed=m.C['seed']+i
        if self.parent['decision']=='draft':
            nn=copy.deepcopy(s.readers['old_end'].net)
            nn.load_state_dict(torch.load(m.old.P/'run1'/f"{i}_{self.parent['base']}.pt",map_location='cpu',weights_only=True))
            assert m.old.prev.prev.old.netsha(nn)==self.parent['weight_hash']
            s.readers['served339']=m.old.Reader(nn);s.models['served339']=s.mkplan('served339')
        s.seed=seed;s.arena=V.ChangingArena(seed);s.arena.set_world(s.world);off,n=m.C['banks']['held']
        rr=[off+z*m.C['stride']+h for h in range(n) for z in range(3)]
        for z,zone in enumerate(m.C['zones']):s.arena.allocate(off+z*m.C['stride'],n,zone)
        s.modes=dict(zip(rr,m.old.prev.prev.old.old.prev.slots(seed*53+137*list(m.C['banks']).index('held'),len(rr)),strict=True))
        with np.load(m.P/'run1'/f"{i}_{org['proposer']}.npz") as st:self.w=dict(st.items())
        assert m.sha(self.w)==org['proposer_sha']
    def run(self,r,site,b):
        tap=m.old.Tap('fixed',ticket=dict(x=site['x'],t=site['t'],a=site['a'],b=b))
        ep=m.Paused(self.s.arena.specs[r],r,self.s.ps,self.parentplan(r).add(V.Layer('readout',tap)),self.s.act)
        done=ep.finish();tr=V.normalize(asdict(done)['trace']);assert tap.choice and tap.choice['t']==site['t']
        return done.result,tr
def work(i):
    torch.set_num_threads(1);org,roots=historical(i);es=Replay(i,org);c=Counter(roots=len(roots),episodes=0,steps=0)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as f:
            emit=lambda **x:f.write(json.dumps(x,allow_nan=False,separators=(',',':'))+'\n')
            for r,row in roots.items():
                first=row['sites'][0];g=first['p']['g'];z=row['z'];todo=[]
                for j,s in enumerate(row['sites']):
                    al=[u for u in range(4) if u not in (s['a'],s['p']['b'])];assert len(al)==2
                    item=dict(slot=j,t=s['t'],a=s['a'],b=s['p']['b'],alts=al)
                    if not j:
                        val=scores(es.w,s['x'],s['a'],es.s.mu,es.s.sd,g)
                        assert np.isclose(val[s['p']['b']],s['p']['now'],atol=2e-6)
                        item.update(net=val.tolist(),rank=max(al,key=lambda u:val[u]))
                    todo.append(item)
                emit(event='commit',r=r,g=g,z=z,sites=todo)
                for j,q in enumerate(todo):
                    t=q['t'];s=row['sites'][j]
                    for b in q['alts']:
                        y,tr=es.run(r,s,b);emit(event='attempt',r=r,slot=j,t=t,action=b,z=y,trace=tr)
                        assert y==mask(tr) and tr[:t]==row['trace'][:t] and tr[t]['at']['x']==row['trace'][t]['at']['x'] and tr[t]['at']['action']==b
                        c.update(episodes=1,steps=len(tr))
        m.save(R/f'{i}.json',c);return c
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def audit(i):
    org,hist=historical(i);c=Counter(roots=len(hist));raw=defaultdict(dict);issued={};examples={}
    for e in events(R/f'{i}.jsonl.gz'):
        r=e['r'];base=hist[r];z=base['z'];g=base['sites'][0]['p']['g']
        if e['event']=='commit':
            assert r not in issued and e['g']==g and e['z']==z
            assert len(base['sites'])==len(e['sites'])
            for s,qq in zip(base['sites'],e['sites']):
                assert set(qq['alts'])==set(range(4))-{s['a'],s['p']['b']}
            q=e['sites'][0];assert q['rank']==max(q['alts'],key=lambda j:q['net'][j])
            issued[r]=e;continue
        q=issued[r]['sites'][e['slot']];t=q['t'];tr=e['trace'];y=e['z'];b=e['action']
        assert b in q['alts'] and tr[:t]==base['trace'][:t] and tr[t]['at']['x']==base['trace'][t]['at']['x'] and tr[t]['at']['action']==b and mask(tr)==y
        k=(e['slot'],b);assert k not in raw[r];raw[r][k]=y;c.update(episodes=1,steps=len(tr))
        cat=category(z,y,g);c['rescue_branches']+=cat==2;c['harm_branches']+=cat==3
    assert set(hist)==set(issued)==set(raw)
    for r,out in raw.items():
        e=issued[r];z=e['z'];g=e['g'];ss=e['sites'];arr=[]
        for j,q in enumerate(ss):
            yy=[out[j,b] for b in q['alts']];cats=[category(z,y,g) for y in yy];arr.append(2 in cats)
            if j==0:
                result=category(z,out[j,q['rank']],g)
                c['rank_first_rescues']+=result==2;c['rank_first_harms']+=result==3
                c['uniform_first_rescues_expected']+=cats.count(2)/2;c['uniform_first_harms_expected']+=cats.count(3)/2
        assert len(out)==2*len(ss);c['first_safe']+=arr[0];c['second_available']+=len(ss)==2
        s2=len(arr)==2 and arr[1];c['second_safe']+=s2;c['both_safe']+=arr[0] and s2;c['any_safe']+=any(arr);c['unresolved']+=not any(arr)
        label='alternate_safe' if any(arr) else 'none_at_these_times'
        if label not in examples:examples[label]=dict(source=i,root=r,goal=g,K=z,sites=ss,alternatives=[dict(slot=j,b=b,y=y) for (j,b),y in out.items()])
    assert {k:c[k] for k in ('roots','episodes','steps')}==m.read(R/f'{i}.json')
    return dict(i=i,counts=c,examples=examples)
def main():
    mainreport=m.read(P/'results.json');assert mainreport['pooled']['breakdown']['risk_but_neither']==C['expected_roots'];R.mkdir();files=[Path(__file__),E/'contract.json',P/'results.json',P/'run1'/'exit.json',*(P/'run1'/f'{i}.jsonl.gz' for i in range(8))]
    m.save(R/'start.json',dict(utc=m.utc(),pins={p.relative_to(m.ROOT).as_posix():V.digest(p) for p in files}));ok=False;start=time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=C['parallel_sources']) as pool:list(pool.map(work,range(8)))
        ok=True
    finally:
        done=[i for i in range(8) if (R/f'{i}.json').exists()];cost=Counter()
        for i in done:cost.update(m.read(R/f'{i}.json'))
        ok=ok and len(done)==8 and cost['roots']==C['expected_roots'] and cost['episodes']<=C['max_new_episodes'] and cost['steps']<=C['max_steps']
        m.save(R/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-start,utc=m.utc()))
        if len(done)==8:assert ok
    aa=[audit(i) for i in range(8)];total=Counter()
    for s in aa:total.update(s['counts'])
    m.save(E/'results.json',dict(total=total,sources=aa));print('stored options',dict(total),flush=True)
if __name__=='__main__':main()
