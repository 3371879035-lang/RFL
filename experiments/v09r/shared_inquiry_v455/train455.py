from world455 import *
from learn455 import learn
from train453 import stamp,data,cat
from concurrent.futures import ProcessPoolExecutor
import time,copy,ctypes,os,argparse,traceback
def run(out,smoke):
    out.mkdir();(out/'ck').mkdir();nw=2 if smoke else 8
    torch.manual_seed(SEED);torch.set_num_threads(1);rng=np.random.default_rng(SEED)
    nets=[Net()];nets.append(copy.deepcopy(nets[0]));opts=[torch.optim.AdamW(n.parameters(),lr=.00065,weight_decay=.0003) for n in nets]
    source=['PROTOCOL.md','MATCHED_CONTROL.md','model455.py','learn455.py','world455.py','field455.py','train455.py']
    p.wr(out/'contract.json',dict(seed=SEED,base=BASES,train_seconds=0 if smoke else 2700,field_windows=1 if smoke else 8,budgets=BUDGETS,arms=ARMS,sources={k:p.dig(HERE/k) for k in source},
        parent={str(f):p.dig(f) for f in [PREV/'model454.py',PREV/'run_45m_20261210'/'ck'/'reader_final.pt',PREV/'run_45m_20261210'/'ck'/'bidder_final.pt',prev.OLD,prev.PREV/'world453.py',w.v.V451,p.BASE/'arena449.py',Path(w.physical.__file__)]}))
    save(out/'ck'/'common_initial.pt',nets[0],0);cp=();steps=0;past=set()
    if os.name=='nt' and not smoke:ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with ProcessPoolExecutor(nw) as pool:
            for phase in ('train','field'):
                train=phase=='train';start=time.monotonic();until=start+2700 if train and not smoke else float('inf')
                chunks=[];ct=Counter();roots=set();nstreams=0;win=0;gdsec=0.;labeled=[0,0];different=[0,0]
                stamp(out,phase,starting=True,training_budget=2700 if train and not smoke else 0)
                while not ((smoke and win>=1) or (not train and win>=8) or (train and win and time.monotonic()>=until-3)):
                    d=out/f'{phase}_{win:03}';(d/'world').mkdir(parents=True)
                    part=('smoke_' if smoke else '')+phase;args=[(part,i,win,str(d),cp,10 if smoke else 16,until) for i in range(nw)]
                    rec=list(pool.map(worker,args));a=data(d,rec);loss=[];tup=time.monotonic()
                    for item in rec:ct.update(item['counts'])
                    if a:
                        rr=list(map(int,a['roots'].ravel()));assert len(set(rr))==len(rr) and not roots.intersection(rr) and not past.intersection(rr)
                        roots.update(rr);nstreams+=len(a['roots'])
                        if train:
                            chunks.append(a);buf=cat(chunks);up=4 if smoke else max(42,3*len(a['roots']))
                            for _ in range(up):
                                r=int(rng.integers(2**32));row=[learn(net,opt,buf,np.random.default_rng(r),batch=12 if smoke else 32,ordinary=bool(j)) for j,(net,opt) in enumerate(zip(nets,opts))]
                                steps+=1;loss.append(row)
                                for j in range(2):labeled[j]+=int(row[j][-2]);different[j]+=int(row[j][-1])
                                if time.monotonic()>=until:break
                            for k,n in zip(('self','ordinary'),nets):save(out/'ck'/f'{k}_{win:03}.pt',n,steps)
                    gdsec+=time.monotonic()-tup if train else 0
                    p.wr(d/'manifest.json',dict(shards=rec,steps=steps,loss=np.mean(loss,axis=0).tolist() if loss else None))
                    win+=1;stamp(out,phase,windows=win,seconds=round(time.monotonic()-start,1),streams=nstreams,roots=len(roots),steps=steps if train else 0)
                assert nstreams>0
                if train:
                    cfiles=[]
                    for k,n in zip(('self','ordinary'),nets):
                        f=out/'ck'/(k+'_final.pt');save(f,n,steps);cfiles.append(str(f))
                    cp=tuple(cfiles)
                p.wr(out/(phase+'_done.json'),dict(seconds=time.monotonic()-start,update_block_seconds=gdsec,steps_per_network=steps if train else 0,streams=nstreams,roots=len(roots),windows=win,candidate_decision_labels=labeled,nonzero_paired_returns=different,counts=dict(ct)))
                past.update(roots)
        stamp(out,'finished',models={str(Path(f).name):p.dig(Path(f)) for f in cp})
    except BaseException:
        stamp(out,'failed',error=traceback.format_exc());raise
    finally:
        if os.name=='nt' and not smoke:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--smoke',action='store_true');st=a.parse_args();run(st.out.resolve(),st.smoke)
