from model456 import *
import argparse,copy,ctypes,traceback
from concurrent.futures import ProcessPoolExecutor
def run(out,smoke=False):
    out.mkdir();(out/'ck').mkdir();torch.set_num_threads(1);torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    n=Net();nets=[n,copy.deepcopy(n)];steps=0;opts=[torch.optim.AdamW(k.parameters(),lr=.0006,weight_decay=.0004) for k in nets]
    files=['PROTOCOL.md','world456.py','model456.py','study456.py','run456.py']
    p.wr(out/'contract.json',dict(seconds=0 if smoke else 2700,field_windows=1 if smoke else 8,shards=2 if smoke else 8,seed=SEED,budgets=BUD,
        data_bases={k:v for k,v in W.BASES.items() if k.startswith('d_')},source={k:p.dig(HERE/k) for k in files},
        inherited={str(f):p.dig(f) for f in [Path(W.__file__),Path(W.w.__file__),Path(W.prev.__file__),W.prev.OLD,
        W.PREV/'run_45m_20261210'/'ck'/'reader_final.pt',W.PREV/'run_45m_20261210'/'ck'/'bidder_final.pt']},params=sum(t.numel() for t in n.parameters())))
    for k in files:(out/'contract_sources').mkdir(exist_ok=True);(out/'contract_sources'/k).write_bytes((HERE/k).read_bytes())
    save(out/'ck'/'start.pt',n,steps);past=set();ck=();nw=2 if smoke else 8
    if os.name=='nt' and not smoke:ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with ProcessPoolExecutor(nw) as pool:
            for phase in ('train','field'):
                tr=phase=='train';start=time.monotonic();until=start+2700 if tr and not smoke else float('inf')
                win=0;chunks=[];ct=Counter();roots=set();rows=0;gdsec=0
                stamp(out,phase,start=True)
                while not ((smoke and win>=1) or (tr and win and time.monotonic()>=until-2) or (not tr and win>=8)):
                    od=out/f'{phase}_{win:03}';(od/'world').mkdir(parents=True);part='d_'+('smoke_' if smoke else '')+phase
                    jobs=[(part,i,win+int(smoke)*3,str(od),10 if smoke else 16 if tr else 12,until,ck) for i in range(nw)]
                    meta=list(pool.map(work,jobs));z=data(od,meta);loss=[]
                    for r in meta:ct.update(r['counts'])
                    if z:
                        rr=z['roots'] if tr else z['roots'][::2]
                        if not tr:assert np.array_equal(z['roots'][::2],z['roots'][1::2]) and (z['switch'][::2]==0).all() and (z['switch'][1::2]==1).all()
                        ids=set(map(int,rr.ravel()));assert len(ids)==rr.size and not ids.intersection(roots|past)
                        roots|=ids;rows+=len(z['roots'])
                        if tr:
                            chunks.append(z);buf=cat(chunks);sz=len(buf['roots']);s0=time.monotonic()
                            # Same samples, rivals, replicas and update count. Only ordinary model's question support differs.
                            for _ in range(5 if smoke else max(54,3*len(rr))):
                                ix=rng.integers(sz,size=48);d=rng.integers(6,size=48);q=rng.integers(6,size=48);t=rng.integers(2,size=48)
                                loss.append([learn(net,opt,buf,ix,d,q if j==0 else np.zeros_like(q),t) for j,(net,opt) in enumerate(zip(nets,opts))])
                                steps+=1
                                if time.monotonic()>=until:break
                            gdsec+=time.monotonic()-s0
                            if win%4==0:
                                for k,net in zip(('self','ordinary'),nets):save(out/'ck'/f'{k}_{win:03}.pt',net,steps)
                    p.wr(od/'manifest.json',dict(shards=meta,steps=steps,loss=np.mean(loss,axis=0).tolist() if loss else None))
                    win+=1;stamp(out,phase,windows=win,seconds=round(time.monotonic()-start,1),streams=len(roots)//2,updates=steps if tr else 0)
                assert rows>0
                if tr:
                    paths=[]
                    for k,net in zip(('self','ordinary'),nets):
                        f=out/'ck'/(k+'_final.pt');save(f,net,steps);paths.append(str(f))
                    ck=tuple(paths)
                p.wr(out/(phase+'_done.json'),dict(seconds=time.monotonic()-start,update_seconds=gdsec,steps_per_net=steps if tr else 0,
                      windows=win,streams=len(roots)//2,rows=rows,roots=len(roots),counts=dict(ct)))
                past.update(roots)
        stamp(out,'finished',checkpoints={Path(k).name:p.dig(Path(k)) for k in ck})
    except BaseException:
        stamp(out,'failed',error=traceback.format_exc());raise
    finally:
        if os.name=='nt' and not smoke:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--smoke',action='store_true');x=ap.parse_args();run(x.out.resolve(),x.smoke)
