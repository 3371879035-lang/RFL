from pathlib import Path
import sys,time,json,gzip,traceback
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import torch
E=Path(__file__).resolve().parent;P=E.parents[1]/'tried_intent_v341';U=P/'untried_actions';sys.path.insert(0,str(U))
import check_options as alt
from read341 import events,category,mask,input_at
m=alt.m;R=E/'run1';C=m.read(E/'contract.json')
def rows(i):
    org,rows0=alt.historical(i);good=set()
    for e in events(U/'run1'/f'{i}.jsonl.gz'):
        if e['event']=='attempt':
            r=e['r'];q=rows0[r]
            if category(q['z'],e['z'],q['sites'][0]['p']['g'])==2:good.add(r)
    return org,{r:q for r,q in rows0.items() if r not in good}
def worker(i):
    torch.set_num_threads(1);org,rs=rows(i);co=Counter(roots=len(rs),paths=0,steps=0);a=alt.Replay(i,org)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as raw:
            def emit(**e):raw.write(json.dumps(e,separators=(',',':'))+'\n')
            for r,q in rs.items():
                s=q['sites'][0];t0=s['t'];g=s['p']['g'];z=q['z'];sites=[(t,b) for t,b in q['elig'] if t<t0]
                emit(ev='commit',r=r,t0=t0,g=g,z=z,sites=sites)
                for t,base in sites:
                    site=dict(t=t,a=base,x=input_at(q['trace'],t))
                    for b in range(4):
                        if b==base:continue
                        y,tr=a.run(r,site,b);emit(ev='path',r=r,t=t,b=b,y=y,tr=tr);co.update(paths=1,steps=len(tr))
                        assert mask(tr)==y and tr[:t]==q['trace'][:t] and tr[t]['at']['x']==q['trace'][t]['at']['x'] and tr[t]['at']['action']==b!=q['trace'][t]['at']['action']
        m.save(R/f'{i}.json',co);return co
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def audit(i):
    _,rs=rows(i);c=Counter();cases={};running={};examples={}
    for e in events(R/f'{i}.jsonl.gz'):
        r=e['r'];q=rs[r];alarm=q['sites'][0];g=alarm['p']['g'];z=q['z'];t0=alarm['t']
        if e['ev']=='commit':
            assert r not in running and e['g']==g and e['z']==z and e['t0']==t0 and e['sites']==[s for s in q['elig'] if s[0]<t0]
            running[r]={};continue
        t,b,y,tr=[e[k] for k in ('t','b','y','tr')];assert mask(tr)==y and tr[:t]==q['trace'][:t] and tr[t]['at']['x']==q['trace'][t]['at']['x'] and tr[t]['at']['action']==b and (t,b) not in running[r]
        running[r][t,b]=y;c.update(paths=1,steps=len(tr));cat=category(z,y,g);c['branch_safe']+=cat==2;c['branch_harm']+=cat==3
    assert set(running)==set(rs)
    for r,yy in running.items():
        q=rs[r];s=q['sites'][0];t0=s['t'];g=s['p']['g'];z=q['z'];ss=[(t,a) for t,a in q['elig'] if t<t0]
        assert set(yy)=={(t,b) for t,a in ss for b in range(4) if b!=a}
        sol=[(t,b) for (t,b),y in yy.items() if category(z,y,g)==2];lags=sorted({t0-t for t,b in sol})
        c.update(roots=1,early_sites=len(ss),no_site=not ss,eligible_no_solution=bool(ss) and not sol,can_rescue=bool(sol),one_tick=1 in lags,must_be_more_than_one=bool(lags) and 1 not in lags)
        cases[str(r)]={'g':g,'t0':t0,'n':len(ss),'sol':sol}
        if sol and 'first' not in examples:examples['first']=dict(source=i,r=r,K=z,alarm=t0,g=g,solutions=[(t,b,yy[t,b]) for t,b in sol])
    assert all(c[k]==n for k,n in m.read(R/f'{i}.json').items());return dict(i=i,stats=c,cases=cases,examples=examples)
def main():
    assert m.read(U/'results.json')['total']['unresolved']==C['expected'];R.mkdir()
    files=[E/'contract.json',Path(__file__),P/'results.json',U/'results.json',*(P/'run1'/f'{i}.jsonl.gz' for i in range(8)),*(U/'run1'/f'{i}.jsonl.gz' for i in range(8))]
    m.save(R/'start.json',dict(utc=m.utc(),pins={p.relative_to(m.ROOT).as_posix():m.v.digest(p) for p in files}));start=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(worker,range(8)))
        ok=True
    finally:
        ids=[i for i in range(8) if (R/f'{i}.json').exists()];cost=Counter()
        for i in ids:cost.update(m.read(R/f'{i}.json'))
        ok=ok and len(ids)==8 and cost['roots']==C['expected'] and cost['paths']<=C['max_new_paths'] and cost['steps']<=C['max_steps']
        m.save(R/'exit.json',dict(complete=ok,done=ids,cost=cost,seconds=time.monotonic()-start,utc=m.utc()))
        if len(ids)==8:assert ok
    sources=[audit(i) for i in range(8)];tot=Counter()
    for a in sources:tot.update(a['stats'])
    m.save(E/'results.json',dict(total=tot,sources=sources));print('verified historical',dict(tot))
if __name__=='__main__':main()
