from model459 import *
import copy,shutil,ctypes
def start(out):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert p.dig(ALLOC)==p.rd(ALLOC.parent.parent/'train_done.json')['final_sha256']
    assert p.dig(out/'train_cache.npz')==p.rd(out/'archive.json')['cache']
    for name in ('model459.py','train459.py','METHOD.md'):shutil.copyfile(HERE/name,out/'source'/name)
    (out/'ck').mkdir()
    with np.load(out/'train_cache.npz') as f:z={k:f[k] for k in f.files}
    comp=compiled(z);n=len(z['roots']);sc=np.maximum(z['traces'].reshape(-1,D).std(0,dtype='f8'),.05).astype('f4')
    nets=[];opts=[];rngs=[np.random.default_rng(s) for s in SEEDS]
    for s in SEEDS:
        torch.manual_seed(s);a=Reader();a.scale.copy_(m.T(sc))
        for mode in MODES:
            v=copy.deepcopy(a);nets.append(v);opts.append(torch.optim.AdamW(v.parameters(),lr=.00045,weight_decay=.0003))
    steps=0;track=[];budget=1800.;stamp(out,'optimizing',seconds_budget=budget,old_streams=n)
    save(out/'ck'/'start.pt',nets,0);start=time.monotonic();half=False;lwin=[]
    while time.monotonic()-start<budget:
        los=[]
        for j,r in enumerate(rngs):
            ix=r.integers(n,size=96);q0=int(r.integers(6));q=np.full(96,q0);t=r.integers(2,size=96)
            # Nonzero cyclic offset of rows from that very question, fixed for the matched triplet.
            perm=np.roll(np.arange(96),int(r.integers(1,96)));batch=data_batch(z,comp,ix,q,t,perm)
            for k,mode in enumerate(MODES):
                s=3*j+k;op=opts[s];op.zero_grad();l=loss(nets[s],mode,batch);l.backward();op.step();los.append(float(l.detach()))
        lwin.append(los);steps+=1;sec=time.monotonic()-start
        if not half and sec>=budget/2:save(out/'ck'/'middle.pt',nets,steps);half=True
        if steps%100==0:
            avg=np.asarray(lwin).mean(0);assert np.isfinite(avg).all();track.append([steps,sec,avg.tolist()]);lwin=[]
            stamp(out,'optimizing',steps_each=steps,seconds=sec)
    save(out/'ck'/'final.pt',nets,steps);secs=time.monotonic()-start
    if lwin:track.append([steps,secs,np.mean(lwin,axis=0).tolist()])
    p.wr(out/'training.json',dict(seconds=secs,steps_each=steps,updates_all=steps*len(nets),archive_streams=n,heads=len(nets),params_each=sum(x.numel() for x in nets[0].parameters()),batch_size=96,loss_windows=track,
        checks={k:p.dig(out/'ck'/k) for k in ('start.pt','middle.pt','final.pt')},frozen_allocator=p.dig(ALLOC),source={v.name:p.dig(v) for v in (out/'source').iterdir()}))
    stamp(out,'weights_frozen',steps_each=steps,seconds=secs)
if __name__=='__main__':
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:start(Path(sys.argv[1]).resolve())
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
