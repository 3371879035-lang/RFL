from collect460 import *
from concurrent.futures import ProcessPoolExecutor
import shutil,copy,ctypes
def train(out):
    out.mkdir();(out/'ck').mkdir();(out/'source').mkdir()
    source=['PROTOCOL.md','native460.py','shallow460.py','collect460.py','train460.py']
    for nm in source:shutil.copyfile(HERE/nm,out/'source'/nm)
    torch.set_num_threads(1);nets=[];opts=[];rngs=[np.random.default_rng(s+100) for s in SEEDS]
    for seed in SEEDS:
        torch.manual_seed(seed);a=Reader()
        for _ in MODES:
            n=copy.deepcopy(a);nets.append(n);opts.append(torch.optim.AdamW(n.parameters(),lr=.0005,weight_decay=.0003))
    ck=out/'ck'/'start.pt';saveck(ck,nets,0);start=time.monotonic();stop=start+1800;win=steps=0;info=[];rows=[];z={};counts=Counter();sample=optim=0.
    stamp(out,'collecting',window=win)
    with ProcessPoolExecutor(max_workers=8) as pool:
        while time.monotonic()<stop-8:
            fold=out/f'w_{win:03}';(fold/'world').mkdir(parents=True)
            now=time.monotonic();stamp(out,'collecting',window=win,steps_each=steps,train_rows=len(z.get('h',[])))
            manifest=list(pool.map(worker,[(i,win,str(fold),str(ck),16,stop,'sh460_train') for i in range(8)]))
            sample+=time.monotonic()-now
            for m in manifest:
                counts.update(m['counts'])
                if m['rows']:
                    with np.load(fold/m['file']) as r:rows.append({k:r[k] for k in r.files})
            p.wr(fold/'index.json',manifest)
            if rows:z={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
            now=time.monotonic();los=[]
            if z:
                stamp(out,'learning',window=win,steps_each=steps,train_rows=len(z['h']))
                for j in range(max(96,sum(m['rows'] for m in manifest)*3)):
                    if time.monotonic()>=stop:break
                    ll=train_batch(nets,opts,z,rngs);assert np.isfinite(ll).all();los.append(ll);steps+=1
            optim+=time.monotonic()-now
            info.append(dict(window=win,new_rows=sum(m['rows'] for m in manifest),steps_each=steps,loss_mean=np.mean(los,0).tolist() if los else None,seconds=time.monotonic()-start))
            if los:ck=out/'ck'/f'w{win:03}.pt';saveck(ck,nets,steps)
            win+=1
    assert steps and np.array_equal(z['roots'][::2],z['roots'][1::2]);assert len(np.unique(z['roots'][::2]))==z['roots'][::2].size
    final=out/'ck'/'final.pt';saveck(final,nets,steps)
    p.wr(out/'training.json',dict(seconds=time.monotonic()-start,seconds_budget=1800,sample_seconds=sample,optimizer_seconds=optim,steps_each=steps,total_optimizer_updates=steps*len(nets),total_rows=len(z['h']),streams=len(z['h'])//2,random_native_streams=int(z['explore'][::2].sum()),native_outside_fixed=int(z['novel'][1::2].sum()),counts=dict(counts),params_each=sum(a.numel() for a in nets[0].parameters()),windows=info,source={nm:p.dig(out/'source'/nm) for nm in source},start_sha=p.dig(out/'ck'/'start.pt'),final_sha=p.dig(final)))
    stamp(out,'weights_frozen',steps_each=steps,streams=len(z['h'])//2)
if __name__=='__main__':
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:train(Path(sys.argv[1]).resolve())
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
