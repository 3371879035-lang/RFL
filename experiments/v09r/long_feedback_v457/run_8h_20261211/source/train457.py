from arena457 import *
import argparse,ctypes,shutil,os,time,traceback
from datetime import datetime,timedelta,timezone
from concurrent.futures import ProcessPoolExecutor

PARENT=PREV/'run_45m_20261211';OLD_EXTRA=PREV/'optional_B_20261211'
def shanghai():return datetime.now(timezone(timedelta(hours=8)))
def stamp8(out,phase,**info):stamp(out,phase,local=shanghai().isoformat(timespec='seconds'),**info)
def held_roots(o):
    roots=set()
    for d in sorted(o.glob('field_[0-9][0-9][0-9]')):
        for s in p.rd(d/'manifest.json')['shards']:
            with np.load(d/s['file'],allow_pickle=False) as z:
                if 'roots' in z:roots.update(map(int,z['roots'].ravel()))
    return roots
def inherited():
    chunks=[]
    for d in sorted(PARENT.glob('train_[0-9][0-9][0-9]')):
        z=data(d,p.rd(d/'manifest.json')['shards'])
        if z:chunks.append(z)
    return chunks
def training(out,wiring=False):
    out.mkdir();(out/'ck').mkdir();(out/'source').mkdir()
    torch.set_num_threads(1);torch.manual_seed(4571211);rng=np.random.default_rng(4571211)
    name=('self','ordinary');startfiles=[];base_steps=p.rd(PARENT/'train_done.json')['steps_per_net']
    hlist=(0,8) if wiring else HOURS;prefix='wiring8' if wiring else 'h8'
    budget=28800;workers=1 if wiring else 8;field_windows=1 if wiring else 16
    def sf(k,h):return out/'ck'/f'{k}_{h:02}h.pt'
    for k in name:
        origin=PARENT/'ck'/f'{k}_final.pt'
        assert p.dig(origin)==p.rd(PARENT/'status.json')['checkpoints'][origin.name]
        shutil.copyfile(origin,sf(k,0));startfiles.append(sf(k,0))
    src=['PROTOCOL.md','arena457.py','train457.py','report457.py']
    for k in src:shutil.copyfile(HERE/k,out/'source'/k)
    p.wr(out/'contract.json',dict(wiring=wiring,additional_training_seconds=0 if wiring else budget,
        parent_steps_per_model=base_steps,optimizer='same AdamW settings; moment state reset for both; V456 retained weights only',
        snapshots_hours=hlist,field_windows=field_windows,workers=workers,roots=BASES,primary_budget=504,
        train_replay='all inherited training-only streams plus all newly acquired training streams, uniform by stream',
        source={k:p.dig(HERE/k) for k in src},inputs={f.name:p.dig(f) for f in startfiles},
        parent_source={f:p.dig(PREV/f) for f in ['world456.py','model456.py','optional456.py','report456.py']},
        historical_protocol=p.dig(PARENT/'contract.json'),optional_protocol=p.dig(OLD_EXTRA/'contract.json')))
    if os.name=='nt' and not wiring:ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        stamp8(out,'loading_training_history');nets=[m.loadnet(q).train() for q in startfiles]
        opts=[torch.optim.AdamW(n.parameters(),lr=.0006,weight_decay=.0004) for n in nets]
        chunks=inherited();old_n=sum(len(c['roots']) for c in chunks);assert old_n==p.rd(PARENT/'train_done.json')['streams']
        oldroots=set(map(int,np.concatenate([c['roots'] for c in chunks]).ravel()))
        held=held_roots(PARENT)|held_roots(OLD_EXTRA);assert not oldroots&held
        roots=set();ct=Counter();elapsed_gd=0.;newsteps=0;win=0
        with ProcessPoolExecutor(workers) as pool:
            start=time.monotonic();at=shanghai()
            endtime=(at+timedelta(seconds=budget)).isoformat(timespec='seconds') if not wiring else None
            limit=start+budget if not wiring else float('inf');milestones={}
            stamp8(out,'train',start_local=at.isoformat(timespec='seconds'),expected_train_end_local=endtime,inherited_streams=old_n,
                    parent_steps_per_net=base_steps,added_steps=0)
            while (not wiring and time.monotonic()<limit-1) or (wiring and win<1):
                od=out/f'train_{win:03}';(od/'world').mkdir(parents=True)
                args=[(prefix+'_train',i,win,str(od),12 if wiring else 16,limit,()) for i in range(workers)]
                rec=list(pool.map(train_shard,args));z=data(od,rec);loss=[];nrow=0
                for x in rec:ct.update(x['counts'])
                if z:
                    ids=set(map(int,z['roots'].ravel()));assert len(ids)==z['roots'].size and not ids.intersection(oldroots|held|roots)
                    roots.update(ids);chunks.append(z);buf=cat(chunks);nrow=len(z['roots']);n=len(buf['roots']);upt=time.monotonic()
                    for _ in range(3 if wiring else max(54,3*nrow)):
                        if time.monotonic()>=limit:break
                        ix=rng.integers(n,size=48);d=rng.integers(6,size=48);q=rng.integers(6,size=48);t=rng.integers(2,size=48)
                        loss.append([m.learn(net,opt,buf,ix,d,q if j==0 else np.zeros_like(q),t) for j,(net,opt) in enumerate(zip(nets,opts))])
                        newsteps+=1
                    elapsed_gd+=time.monotonic()-upt
                av=np.mean(loss,axis=0).tolist() if loss else None
                if av is not None:assert np.isfinite(av).all()
                p.wr(od/'manifest.json',dict(shards=rec,added_steps=newsteps,loss=av,acquired_rows=nrow))
                win+=1;elapsed=time.monotonic()-start
                for h in hlist[1:-1]:
                    if elapsed>=3600*h and h not in milestones:
                        for k,net in zip(name,nets):m.save(sf(k,h),net,base_steps+newsteps)
                        milestones[h]=dict(seconds=elapsed,additional_steps=newsteps,new_streams=len(roots)//2)
                # One atomic latest full-state recovery point at the last completed window; no automatic restarts.
                tmp=out/'ck'/'recovery.next.pt'
                torch.save(dict(nets=[v.state_dict() for v in nets],optimizers=[v.state_dict() for v in opts],
                     rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),next_window=win,elapsed_seconds=elapsed,
                     parent_steps=base_steps,added_steps=newsteps,update_seconds=elapsed_gd,milestones=milestones),tmp)
                tmp.replace(out/'ck'/'recovery.pt')
                stamp8(out,'train',expected_train_end_local=endtime,windows=win,seconds=round(elapsed,1),new_streams=len(roots)//2,
                    new_roots=len(roots),inherited_streams=old_n,added_steps=newsteps,total_steps_per_model=base_steps+newsteps,
                    update_seconds=round(elapsed_gd,2),last_losses=[round(l[0],5) for l in av] if av else None)
            assert roots and newsteps
            for k,net in zip(name,nets):m.save(sf(k,8),net,base_steps+newsteps)
            elapsed=time.monotonic()-start;milestones[8]=dict(seconds=elapsed,additional_steps=newsteps,new_streams=len(roots)//2)
            assert all(h in milestones for h in hlist[1:])
            p.wr(out/'train_done.json',dict(start_local=at.isoformat(timespec='seconds'),end_local=shanghai().isoformat(timespec='seconds'),
                 seconds=elapsed,update_seconds=elapsed_gd,workers=workers,windows=win,new_streams=len(roots)//2,
                 inherited_streams=old_n,added_steps=newsteps,total_steps_per_model=base_steps+newsteps,milestones=milestones,counts=dict(ct)))
            paths=tuple(tuple(str(sf(k,h)) for k in name) for h in hlist)
            p.wr(out/'freeze.json',dict(hours=hlist,checkpoint_sha256={Path(f).name:p.dig(Path(f)) for pair in paths for f in pair}))
            del chunks,buf
            seen=set();fstart=time.monotonic();stamp8(out,'field',start=True,planned_windows=field_windows)
            for win in range(field_windows):
                od=out/f'field_{win:03}';(od/'world').mkdir(parents=True)
                args=[(prefix+'_field',i,win,str(od),paths,hlist,12) for i in range(workers)]
                rec=list(pool.map(field_shard,args));z=data(od,rec)
                if z:
                    ids=set(map(int,z['roots'][::2].ravel()))
                    assert len(ids)==len(z['roots']) and np.array_equal(z['roots'][::2],z['roots'][1::2])
                    assert (z['switch'][::2]==0).all() and (z['switch'][1::2]==1).all() and not ids.intersection(seen|roots|oldroots|held)
                    seen.update(ids)
                p.wr(od/'manifest.json',dict(shards=rec));stamp8(out,'field',windows=win+1,planned_windows=field_windows,streams=len(seen)//2)
            assert seen
            p.wr(out/'field_done.json',dict(seconds=time.monotonic()-fstart,windows=field_windows,streams=len(seen)//2,scenarios=len(seen)))
        from report457 import report
        report(out)
        stamp8(out,'finished',report='findings.md',field_streams=len(seen)//2,added_steps=newsteps)
    except BaseException:
        stamp8(out,'failed',error=traceback.format_exc());raise
    finally:
        if os.name=='nt' and not wiring:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--wiring',action='store_true');a=ap.parse_args();training(a.out.resolve(),a.wiring)
