"""Two physically executed receiver banks: A teaches, B diagnoses; never future test roots."""
from base362 import *
def work(i):
    try:
        setup_cpu();sc,pr=models(i);summary={}
        with gzip.open(RE/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            s=Base(i,f,sc,pr,receiver=True);m=state(i,0)
            for phase in ('teachA','checkB'):
                ids=s.ids_for(phase);assert len(ids)==C['receiver_per_source_per_bank']
                cols={k:[] for k in ('phi','desc','q','goal','co','offer','root','u','z0','z1','steps')};c=Counter()
                for start in range(0,len(ids),C['receiver_chunk']):
                    rr=ids[start:start+C['receiver_chunk']]
                    ff,a,q,phi,fields,gs,co,pre,d=s.get(phase,rr,True,m);pos=ff['at']
                    roots=[rr[ff['used'][j]] for j in pos]
                    log(f,'receiver_seal',ph=phase,ids=roots,**fields)
                    y=[];z0=[];z1=[];steps=[]
                    for j,z in enumerate(pos):
                        h=ff['used'][z];rid=rr[h];op,arr=ff['op'][h],ff['arr'][z]
                        bg=s.path(rid,phase,None,ff['ep'][h],op,arr);alt=s.extra(rid,phase,(1,int(a[j])),op,arr,bg)
                        y.append(utility(bg[0],alt[0],gs[j]));z0.append(bg[0]);z1.append(alt[0]);steps.append(bg[1]+alt[1])
                    for k,v in zip(cols,(phi,d,q,gs,co,a,roots,y,z0,z1,steps)):cols[k].append(np.asarray(v))
                    c.update(scheduled=len(rr),pairs=len(y),episodes=2*len(y),path_steps=sum(steps),
                        screen_only=len(ff['used'])-len(y))
                summary[phase]=dict(c);np.savez_compressed(RE/f'{i}_{phase}.npz',**{k:np.concatenate(v) for k,v in cols.items()})
        save(RE/f'{i}.json',summary);print('receiver done',i,summary,flush=True)
    except Exception:
        (RE/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(prev361.R/'exit.json')['complete'];R.mkdir();RE.mkdir()
    save(RE/'start.json',dict(utc=old.m.utc(),pins=pin([Path(__file__),E/'base362.py',E/'contract.json',E/'MODEL.md',prev361.R/'start.json',prev361.R/'exit.json'])))
    st=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        rows=[i for i in C['sources'] if (RE/f'{i}.json').exists()];cs=Counter()
        for i in rows:
            for c in read(RE/f'{i}.json').values():cs.update(c)
        ok=ok and rows==C['sources'] and cs['episodes']<=C['max_receiver_episodes'] and cs['path_steps']+cs['screen_only']<=C['max_receiver_steps']
        save(RE/'exit.json',dict(complete=ok,done=rows,cost=cs,seconds=time.monotonic()-st,utc=old.m.utc()))
    assert ok
if __name__=='__main__':main()
