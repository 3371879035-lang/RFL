from arena458 import *
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone,timedelta
import os,sys,ctypes,traceback,shutil,copy
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def nr(o,phase,**k):stamp(o,phase,local=now(),**k)
def archive():
    xs=[];seen=set()
    for od in (OLD,RUN):
        for d in sorted(od.glob('train_[0-9][0-9][0-9]')):
            z=data(d,p.rd(d/'manifest.json')['shards'])
            if z:
                ids=set(map(int,z['roots'].ravel()));assert not ids.intersection(seen) and len(ids)==z['roots'].size
                seen|=ids;xs.append(z)
    assert len(seen)==2*(2315+12338)
    for od in (OLD,RUN,OLD.parent/'optional_B_20261211'):
        for d in sorted(od.glob('field_[0-9][0-9][0-9]')):
            for x in p.rd(d/'manifest.json')['shards']:
                with np.load(d/x['file']) as a:
                    if 'roots' in a:seen.update(map(int,a['roots'].ravel()))
    return cat(xs),seen
def run(out):
    out.mkdir();(out/'ck').mkdir();(out/'source').mkdir()
    torch.set_num_threads(1);torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    cf=p.rd(RUN/'freeze.json')['checkpoint_sha256']
    for fn in (READ,ORD):assert p.dig(fn)==cf[fn.name]
    files=['PROTOCOL.md','SIX_QUESTION_AUDIT.md','credit458.py','arena458.py','run458.py','report458.py']
    for f in files:shutil.copyfile(HERE/f,out/'source'/f)
    p.wr(out/'contract.json',dict(train_seconds=2700,workers=8,field_windows=24,field_limit_per_source=12,seed=SEED,primary_budget=BUD,
        queue_size=BATCH,unrestricted_primary=True,arms=ARM,base=BASES,initial_weights={f.name:p.dig(f) for f in (READ,ORD)},
        source={f:p.dig(HERE/f) for f in files},parents={f:p.dig(OLD.parent/f) for f in ['model456.py','world456.py','optional456.py']},
        optimizer='AdamW lr .0005 wd .0004; 960 historical warm-up, then max(72,3*new streams) minibatches of 64/window, half at most from new paid practice',
        intervention='learning before the trial only; after-observation reader and nominal prices held fixed'))
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        nr(out,'archive');old,past=archive();nets=[Credit()];nets.append(copy.deepcopy(nets[0]))
        opts=[torch.optim.AdamW(x.parameters(),lr=.0005,weight_decay=.0004) for x in nets]
        steps=0;windows=0;counts=Counter();roots=set();xs=[];buf=None;gd=0.;frozen=out/'ck'/'final.pt'
        costtime=0.;start=time.monotonic();stop=start+2700;start_date=now()
        nr(out,'train',warmup=True,inherited=len(old['roots']),budget_seconds=2700)
        for _ in range(960):update(nets,opts,old,None,rng);steps+=1
        gd+=time.monotonic()-start;last=out/'ck'/'after_archive.pt';save(last,nets,steps)
        with ProcessPoolExecutor(8) as pool:
            while time.monotonic()<stop-2:
                od=out/f'train_{windows:03}';(od/'world').mkdir(parents=True);s=time.monotonic()
                meta=list(pool.map(worker,[('c_train',i,windows,str(od),str(last),16,stop) for i in range(8)]))
                costtime+=time.monotonic()-s;z=data(od,meta);loss=[];n=0
                for r in meta:counts.update(r['counts'])
                if z:
                    ids=set(map(int,z['roots'].ravel()));assert len(ids)==z['roots'].size and not ids.intersection(roots|past);roots|=ids;n=len(z['roots'])
                    paid=z['chosen']>=0
                    if paid.any():
                        assert np.isfinite(z['targets'][paid]).all() and np.isnan(z['targets'][~paid]).all()
                        xs.append({k:v[paid] for k,v in z.items() if k in (*PUB,'chosen','sym','targets')});buf=cat(xs)
                    s=time.monotonic()
                    for _ in range(max(72,3*n)):
                        if time.monotonic()>=stop:break
                        loss.append(update(nets,opts,old,buf,rng));steps+=1
                    gd+=time.monotonic()-s
                    if loss:
                        assert np.isfinite(loss).all()
                        last=out/'ck'/f'window_{windows:03}.pt';save(last,nets,steps)
                p.wr(od/'manifest.json',dict(shards=meta,steps=steps,loss=np.mean(loss,axis=0).tolist() if loss else None))
                windows+=1;nr(out,'train',windows=windows,streams=len(roots)//2,steps=steps,purchased=counts['purchased'],voluntary=counts['voluntary_asks'],seconds=time.monotonic()-start)
            assert len(roots) and steps>960 and buf is not None
            save(frozen,nets,steps)
            p.wr(out/'train_done.json',dict(start=start_date,end=now(),seconds=time.monotonic()-start,update_seconds=gd,native_worker_seconds=costtime,
                steps_per_head=steps,warmup_steps=960,parameter_count_per_head=sum(t.numel() for t in nets[0].parameters()),reader_updates=0,
                old_streams=len(old['roots']),new_streams=len(roots)//2,train_targets=len(buf['sym']),windows=windows,counts=dict(counts),final_sha256=p.dig(frozen)))
            del old,xs,buf;seen=set();start=time.monotonic();nr(out,'field',windows=0,planned=24)
            for win in range(24):
                od=out/f'field_{win:03}';(od/'world').mkdir(parents=True)
                meta=list(pool.map(worker,[('c_field',i,win,str(od),str(frozen),12,float('inf')) for i in range(8)]));z=data(od,meta)
                if z:
                    ids=set(map(int,z['roots'][::2].ravel()));assert len(ids)==len(z['roots']) and np.array_equal(z['roots'][::2],z['roots'][1::2])
                    assert (z['switch'][::2]==0).all() and (z['switch'][1::2]==1).all() and not ids.intersection(past|roots|seen);seen|=ids
                p.wr(od/'manifest.json',dict(shards=meta));nr(out,'field',windows=win+1,planned=24,streams=len(seen)//2)
            p.wr(out/'field_done.json',dict(seconds=time.monotonic()-start,streams=len(seen)//2,settings=len(seen),windows=24))
        from report458 import report
        report(out);nr(out,'finished',report='findings.md')
    except BaseException:
        nr(out,'failed',error=traceback.format_exc());raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
