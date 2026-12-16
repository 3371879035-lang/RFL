"""Resume only the empty source-6, panel-3 frozen measurement after the user paused the native run."""
import hashlib,os,time
from arena382 import *
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    root=E/'run1';rec=E/'resume_panel_6_3';rec.mkdir()
    cfg=read(root/'start.json')['cfg'];end=read(root/'train_end.json');src=6;w=3;old=root/str(src);dst=old/'003_blind'
    assert dst.is_dir() and not list(dst.iterdir()) and not (root/'exit.json').exists()
    seen=[(i,j) for i in cfg['sources'] for j in range(cfg['blind_panels']) if (root/str(i)/f'{j:03}_blind'/'done.json').exists()]
    assert len(seen)==31 and (src,w) not in seen and all((root/str(i)/'000_trial'/'done.json').exists() for i in cfg['sources'])
    registered=read(root/'start.json')['pins']
    hashes={p.name:digest(p) for p in (E/'run382.py',E/'arena382.py',E/'question382.py',E/'contract.json',old/'frozen.npz',old/'adopt.json')}
    for p in ('run382.py','arena382.py','question382.py','contract.json'):
        assert hashes[p] in str(registered)
    save(rec/'before.json',dict(utc=utc(),source=src,phase='blind',panel=w,previous_completed_panels=seen,unwritten_directory_files=0,hashes=hashes,restored_from=str(old/'frozen.npz'),note='Original suspended PIDs no longer exist. No fit, no new choice of task or seed, no repetition of completed panels.'))
    B.setup_cpu();s=Study(src,cfg,rec);weights=rd(old/'frozen.npz');adopt=read(old/'adopt.json');s.ap={(k,a):adopt[k+'_'+a] for k in K for a in ROLES}
    for k in K:
        t=k+'_';model=s.learn382[k]
        for nm in ('W','Wplus','delta','WG','prev','freq'):setattr(model,nm,weights[t+nm])
        s.books[k].tab={key.tobytes():v for key,v in zip(weights[t+'book_keys'],weights[t+'book_counts'])}
        model.local={key.tobytes():v for key,v in zip(weights[t+'signal_keys'],weights[t+'signal_counts'])};s.balance[k]=int(weights[t+'credit'])
    s.freeze('restored');wr=rd(s.d/'restored.npz');assert weights.keys()==wr.keys() and all(np.array_equal(x,wr[key]) for key,x in weights.items())
    ts=time.monotonic();physical,_=s.block('blind',w);seconds=time.monotonic()-ts;block=s.d/'003_blind'
    assert physical['opened']==cfg['phases']['blind'] and (block/'done.json').exists()
    for p in sorted(block.iterdir()):os.link(p,dst/p.name)
    co={'practice':end['physical']}
    for ph,nn in [('trial',1),('blind',cfg['blind_panels'])]:
        cc=Counter()
        for i in cfg['sources']:
            for j in range(nn):cc.update(read(root/str(i)/f'{j:03}_{ph}'/'done.json')['physical'])
        co[ph]=cc
    save(rec/'completed.json',dict(utc=utc(),block_seconds=seconds,complete_native_block=True,files={p.name:digest(p) for p in block.iterdir()},retrained=False))
    save(root/'completion_after_pause.json',dict(complete=True,utc=utc(),waves=end['waves'],train_seconds=end['seconds'],physical=co,original_worker_exit_status=None,original_exit_file_absent=True,recovery='resume_panel_6_3/completed.json',newly_completed_blind_panels=1,unchanged_old_blind_panels=31))
    print('Completed only the original final blind panel; assembled native block totals without claiming original process exit.')
if __name__=='__main__':main()
