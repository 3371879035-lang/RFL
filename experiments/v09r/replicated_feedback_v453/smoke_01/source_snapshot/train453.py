from practice453 import *
from report453 import analyze,publish
from concurrent.futures import ProcessPoolExecutor
import os,argparse,ctypes,traceback
from datetime import datetime,timezone
def stamp(o,phase,**v):
    row=dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),pid=os.getpid(),**v)
    q=o/'status.next';q.write_text(p.enc(row),encoding='utf8');q.replace(o/'status.json')
    with (o/'events.jsonl').open('a',encoding='utf8') as f:f.write(p.enc(row)+'\n')
    print(p.enc(row),flush=True)
def data(d,rec):
    c={}
    for a in rec:
        path=d/a['file'];assert p.dig(path)==a['data']
        with np.load(path,allow_pickle=False) as z:
            for k in z:c.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(a) for k,a in c.items()}
def cat(z):return {k:np.concatenate([a[k] for a in z]) for k in z[0]}
def weights(z):
    r=z['root'];key=np.column_stack([r,z['k']=='T',z['loc']]);ids,ix,n=np.unique(key,axis=0,return_inverse=True,return_counts=True)
    u,j,nr=np.unique(ids[:,0],return_inverse=True,return_counts=True);ww=1./(n[ix]*nr[j[ix]]);return ww/ww.sum()
def run(o,smoke):
    o.mkdir();(o/'ck').mkdir();nw=2 if smoke else 8;budget=0 if smoke else 1800
    contract=dict(seed=SEED,roots=ROOTS,workers=nw,seconds=budget,field_windows=1 if smoke else 6,questions=R,practice_future=NY,field_future=32,
        arms=ARMS,source={s:p.dig(HERE/s) for s in ['PROTOCOL.md','world453.py','model453.py','practice453.py','report453.py','train453.py']},
        native_parent={str(f):p.dig(f) for f in [PV/'practice452.py',K.HERE/'model451.py',v.V451,K.OLD,p.BASE/'arena449.py',p.BASE/'learned'/'model.pt',p.BASE/'learned'/'bank.npz',Path(physical.__file__)]})
    p.wr(o/'contract.json',contract);torch.manual_seed(SEED);net=Latent();opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.0003)
    cp=o/'ck'/'initial.pt';save(cp,net,0);rng=np.random.default_rng(SEED);steps=0;train_roots=set();awake=os.name=='nt' and not smoke
    try:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        with ProcessPoolExecutor(nw) as pool:
            for phase in ('train','field'):
                part=('smoke_' if smoke else '')+phase;ct=Counter();allrows=[];roots=set();ids=set();w=0
                n=5 if smoke else 16;start=time.monotonic();end=start+budget if phase=='train' and not smoke else float('inf')
                stamp(o,phase,starting=True,policy=p.dig(cp),budget_seconds=budget if phase=='train' else None)
                while True:
                    if (smoke and w==1) or (phase=='field' and w>=6) or (phase=='train' and not smoke and w and time.monotonic()>=end-2):break
                    d=o/f'{phase}_{w:03}';(d/'world').mkdir(parents=True);old=p.dig(cp)
                    rec=list(pool.map(worker,[(part,i,w,str(d),str(cp),n,end) for i in range(nw)]))
                    a=data(d,rec);loss=None
                    for z in rec:ct.update(z['counts'])
                    if a:
                        rr=set(map(int,a['root']));assert phase!='field' or not train_roots.intersection(rr);roots|=rr
                        keys=[(int(r),str(k),*map(int,loc)) for r,k,loc in zip(a['root'],a['k'],a['loc'])]
                        if phase=='train':keys=[(*k,int(q)) for k,q in zip(keys,a['q'])]
                        assert len(keys)==len(set(keys)) and not ids.intersection(keys);ids.update(keys)
                        allrows.append(a)
                        if phase=='train':
                            z=cat(allrows);weight=weights(z);up=6 if smoke else max(12,int(np.ceil(6*len(a['root'])/32)))
                            ls=[];net.train()
                            for u in range(up):
                                ls.append(trainstep(net,opt,z,rng,weight));steps+=1
                            net.eval();loss=float(np.mean(ls));cp=o/'ck'/f'w{w:03}.pt';save(cp,net,steps)
                    p.wr(d/'manifest.json',dict(shards=rec,pre=old,steps=steps,train_loss=loss));w+=1
                    stamp(o,phase,windows=w,seconds=round(time.monotonic()-start,1),roots=len(roots),contexts=ct['contexts'],steps=steps,loss=loss)
                assert allrows
                tm=time.monotonic()-start
                p.wr(o/(phase+'_done.json'),dict(seconds=tm,windows=w,roots=len(roots),counts=dict(ct),optimizer_steps=steps if phase=='train' else 0))
                if phase=='train':train_roots=roots;traintime=tm;cp=o/'ck'/'final.pt';save(cp,net,steps)
                else:
                    rs=analyze(cat(allrows));p.wr(o/'result.json',rs);publish(o,rs,traintime)
                    stamp(o,'finished',cases=rs['cases'],roots=rs['roots'],training_seconds=traintime,field_seconds=tm,steps=steps,model=p.dig(cp))
    except BaseException:
        stamp(o,'failed',error=traceback.format_exc());raise
    finally:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--smoke',action='store_true');v0=a.parse_args();run(v0.out.resolve(),v0.smoke)
