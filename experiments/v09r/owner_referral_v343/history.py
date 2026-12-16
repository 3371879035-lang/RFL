"""Previously untested initial owner messages on exactly the fixed no-early-slot set."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip,json,traceback,time,sys
from owner import E,P,m,v,OwnerEpisode,compact
sys.path.insert(0,str(P/'historical'));import diagnose as hist
R=E/'history1'
def work(i):
    m.torch.set_num_threads(1);org,allq=hist.rows(i);re=hist.alt.Replay(i,org)
    wanted={int(k) for k,c in m.read(P/'historical'/'results.json')['sources'][i]['cases'].items() if c['n']==0}
    c=Counter();examples={}
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as f:
            for r in sorted(wanted):
                u=allq[r];t=u['sites'][0]['t'];g=u['sites'][0]['p']['g'];z=u['z'];old=u['trace'];at=old[0]['at'];k=at['base'];a=at['action']
                assert t>=1 and not any(tt<t for tt,_ in u['elig'])
                def run(b):
                    ep=OwnerEpisode(re.s.arena.specs[r],r,re.s.ps,re.parentplan(r),re.s.act,b)
                    ans=ep.finish();assert ep.receipt['x']==at['x'] and ep.receipt['k']==k
                    c.update(paths=1,steps=len(ans.trace))
                    return ep,ans
                if not c['roots']:
                    no,done=run(None);assert v.normalize(asdict(done)['trace'])==old and done.result==z
                    c['no_message_checks']+=1
                    f.write(json.dumps(dict(ev='keep_check',r=r,z=z,tr=compact(done)),separators=(',',':'))+'\n')
                vals=[]
                for b in range(4):
                    if b==k:continue
                    ep,rr=run(b);y=rr.result;actual=ep.receipt['executed']
                    rec=dict(ev='trial',r=r,t=t,g=g,z=z,a=a,receipt=ep.receipt,y=y,tr=compact(rr))
                    f.write(json.dumps(rec,separators=(',',':'))+'\n')
                    safe=bool(g&y&~z) and not z&~y;harm=bool(z&~y)
                    vals.append((b,actual,y,safe,harm))
                    c.update(trials=1,initial_changed=(a!=actual),literal_heard_changed=(actual==b and a!=actual),rescue_trials=safe,harm_trials=harm)
                safe=any(s for _,_,_,s,_ in vals);trade=not safe and any(y&g for _,_,y,_,_ in vals)
                c.update(roots=1,changeable=any(act!=a for _,act,_,_,_ in vals),safe=safe,trade_only=trade,no_target=not safe and not trade,tick1_safe=t==1 and safe,later_safe=t>1 and safe)
                cat='safe' if safe else 'trade' if trade else 'not_rescued'
                if cat not in examples:examples[cat]=dict(i=i,r=r,t=t,g=g,z=z,k=k,a=a,trials=vals)
        ans=dict(i=i,count=c,examples=examples)
        m.save(R/f'{i}.json',ans);return ans
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    R.mkdir();pp=[E/'owner.py',Path(__file__),E/'MODEL.md',E/'contract.json',P/'historical'/'results.json',P/'historical'/'diagnose.py'];m.save(R/'start.json',dict(utc=m.utc(),pins={p.relative_to(m.ROOT).as_posix():v.digest(p) for p in pp}))
    ok=False;start=time.monotonic();ids=[];cnt=Counter()
    try:
        with ProcessPoolExecutor(max_workers=4) as pool:
            for s in pool.map(work,range(8)):print('history',s['i'],s['count'],flush=True)
        co=[m.read(R/f'{i}.json') for i in range(8)]
        for s in co:cnt.update(s['count']);ids.append(s['i'])
        assert cnt['roots']==284 and cnt['trials']==852 and cnt['paths']==860 and cnt['safe']+cnt['trade_only']+cnt['no_target']==284
        ok=True
    finally:m.save(R/'exit.json',dict(complete=ok,done=ids,total=cnt,seconds=time.monotonic()-start,utc=m.utc()))
if __name__=='__main__':main()

