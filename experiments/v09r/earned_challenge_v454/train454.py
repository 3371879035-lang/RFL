from practice454 import *
from train453 import stamp,data,cat,weights
from concurrent.futures import ProcessPoolExecutor
import time,argparse,ctypes,traceback
def run(o,smoke):
    o.mkdir();(o/'ck').mkdir();nw=2 if smoke else 8;nc=5 if smoke else 16
    p.wr(o/'contract.json',dict(seed=SEED,roots=ROOTS,workers=nw,seconds=[1200,1500] if not smoke else [0,0],field_windows=1 if smoke else 6,arms=ARMS,
          source={k:p.dig(HERE/k) for k in ('PROTOCOL.md','model454.py','practice454.py','train454.py')},parent={str(k):p.dig(k) for k in (OLD,PREV/'model453.py',PREV/'world453.py',p.BASE/'arena449.py',Path(w.physical.__file__),w.v.V451)}))
    rng=np.random.default_rng(SEED);torch.manual_seed(SEED);torch.set_num_threads(1)
    models=dict(reader=Reader(),bidder=Bidder());cp={k:o/'ck'/(k+'_init.pt') for k in models}
    for k in models:save(cp[k],models[k],0)
    past=set()
    if os.name=='nt' and not smoke:ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with ProcessPoolExecutor(nw) as pool:
            for phase in ('reader','bidder','field'):
                part=('smoke_' if smoke else '')+phase;train=phase!='field';ct=Counter();chunks=[];roots=set();seen=set();w0=0;step=0
                if train:
                    net=models[phase];opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.00025)
                limit={'reader':1200,'bidder':1500,'field':0}[phase]
                start=time.monotonic();end=start+limit if train and not smoke else float('inf')
                stamp(o,phase,starting=True,seconds_limit=limit if train and not smoke else None)
                while not ((smoke and w0==1) or (phase=='field' and w0>=6) or (train and w0 and time.monotonic()>=end-2)):
                    d=o/f'{phase}_{w0:03}';(d/'world').mkdir(parents=True)
                    a=str(cp['reader']) if phase!='reader' else '';b=str(cp['bidder']) if phase!='reader' else ''
                    rec=list(pool.map(worker,[(part,i,w0,str(d),a,b,nc,end) for i in range(nw)]));z=data(d,rec);ls=[]
                    for q in rec:ct.update(q['counts'])
                    if z:
                        keys=[(int(r),str(k),*map(int,loc)) for r,k,loc in zip(z['root'],z['k'],z['loc'])]
                        if train:keys=[(*u,int(j)) for u,j in zip(keys,z['a'])]
                        assert len(keys)==len(set(keys)) and not seen.intersection(keys);seen.update(keys)
                        rs=set(map(int,z['root']));assert not past.intersection(rs);roots|=rs;chunks.append(z)
                        if train:
                            buf=cat(chunks);rw=weights(buf);net.train()
                            for it in range(5 if smoke else max(12,int(np.ceil(5*len(keys)/96)))):
                                ls.append(learn(net,opt,buf,rw,rng,phase));step+=1
                            net.eval();cp[phase]=o/'ck'/f'{phase}_{w0:03}.pt';save(cp[phase],net,step)
                    p.wr(d/'manifest.json',dict(shards=rec,steps=step,mean_loss=float(np.mean(ls)) if ls else None))
                    w0+=1;stamp(o,phase,windows=w0,seconds=round(time.monotonic()-start,1),roots=len(roots),contexts=ct['contexts'],rows=len(seen),steps=step)
                assert chunks
                if train:cp[phase]=o/'ck'/(phase+'_final.pt');save(cp[phase],models[phase],step)
                p.wr(o/(phase+'_done.json'),dict(seconds=time.monotonic()-start,windows=w0,roots=len(roots),counts=dict(ct),steps=step,rows=len(seen)));past|=roots
            stamp(o,'finished',models={k:p.dig(v) for k,v in cp.items()})
    except BaseException:
        stamp(o,'failed',error=traceback.format_exc());raise
    finally:
        if os.name=='nt' and not smoke:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--smoke',action='store_true');v0=a.parse_args();run(v0.out.resolve(),v0.smoke)
