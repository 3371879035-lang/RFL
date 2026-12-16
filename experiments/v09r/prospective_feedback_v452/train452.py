from practice452 import *
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import argparse,ctypes,traceback
def gather(folder,recs):
    a={}
    for v in recs:
        f=folder/v['file'];assert p.dig(f)==v['data']
        with np.load(f,allow_pickle=False) as z:
            for k in z:a.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(v) for k,v in a.items()}
def cat(ds):return {k:np.concatenate([v[k] for v in ds]) for k in ds[0]}
def stamp(o,phase,**v):
    row=dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),pid=os.getpid(),**v)
    q=o/'status.next';q.write_text(p.enc(row),encoding='utf8');q.replace(o/'status.json')
    with (o/'events.jsonl').open('a',encoding='utf8') as f:f.write(p.enc(row)+'\n')
    print(p.enc(row),flush=True)
def setup(o,phase,i):
    d=o/f'{phase}_{i:03d}';(d/'world').mkdir(parents=True,exist_ok=False);return d
def rootprob(d):
    r=d['root'];u,ix,n=np.unique(r,return_inverse=True,return_counts=True);w=1/n[ix];return w/w.sum()
def tensors(d,ids,rng):
    x=d['x'][ids];a=d['a0'][ids];mask=d['mask'][ids];ii=np.arange(len(a))
    ol=d['obs'][ids];q=np.where(ol>=0,rng.random(ol.shape),-1.).argmax(1);s=ol[ii,q];assert np.all(s>=0)
    aff=d['af'][ids];co=d['cost'][ids]/BUD;y=d['Y'][ids];g=aff[ii,1+q];g0=aff[:,0];c=co[ii,1+q];c0=co[:,0]
    def desired(f,b):
        yy=y[ii[:,None],f];diff=(f!=f[ii,a,None]);old=yy[ii,a,None]
        return np.stack([diff,(1-b)*(yy-old),(b[ii,a,None]-b)*old],-1)
    by=(1-c[ii,a])*y[ii,g[ii,a]]-(1-c0[ii,a])*y[ii,g0[ii,a]]
    return tf(x),torch.as_tensor(a,dtype=torch.long),tf(d['lp'][ids]),torch.as_tensor(q,dtype=torch.long),torch.as_tensor(s,dtype=torch.long),tf(desired(g,c)),tf(desired(g0,c0)),tf(by),tf(mask&(np.arange(N)!=a[:,None]))
def update(net,opt,rng,d,weights,n,end):
    steps=0;lossall=[];net.train()
    def score(pred,t,m):
        e=t[:,:,0];nm=m.sum();count=(m*e).sum()
        return (fn.binary_cross_entropy_with_logits(pred[:,:,0],e,reduction='none')*m).sum()/nm + ((4*torch.tanh(pred[:,:,1])-t[:,:,1]).square()*m*e).sum()/count.clamp_min(1)+((pred[:,:,2]-t[:,:,2]).square()*m).sum()/nm
    for j in range(n):
        if time.monotonic()>=end:break
        ids=rng.choice(len(d['root']),size=48,replace=True,p=weights)
        x,a,lp,q,s,post,direct,by,m=tensors(d,ids,rng);z,z0,b,pr=net.sampled(x,a,lp,q,s)
        loss=.5*(score(z,post,m)+score(z0,direct,m))+(b-by).square().mean()+.30*fn.cross_entropy(pr,s)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();steps+=1
        if j%40==0:lossall.append(float(loss.detach()))
    net.eval();return steps, (float(np.mean(lossall)) if lossall else None)
def run(o,smoke):
    if V451.name!='final.pt' or p.dig(V451)!=p.rd(PRE/'run_30m_20261210'/'training.json')['sha256']:raise RuntimeError('V451 base mismatch')
    o.mkdir();(o/'ck').mkdir();workers=2 if smoke else 8;budget=0 if smoke else 1800
    json0=dict(seed=SEED,roots=ROOTS,budget_each_seconds=budget,field_windows=1 if smoke else 6,workers=workers,smoke=smoke,
        old450=p.dig(K.OLD),old451=p.dig(V451),earlier_representation={n:p.dig(p.BASE/n) for n in ['net449.py','arena449.py','learned/model.pt','learned/bank.npz']},
        inherited={str(f):p.dig(f) for f in [PRE/'model451.py',K.V450/'practice450.py']},
        code={name:p.dig(HERE/name) for name in ['PROTOCOL.md','model452.py','practice452.py','train452.py','report452.py']},
        arms=ARMS)
    p.wr(o/'contract.json',json0)
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED);net=Planner();opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.0005)
    cp=o/'ck'/'initial.pt';actor_save(cp,net,0);cal=Calibration();stats={};rootsets={};steps=0
    awake=os.name=='nt' and not smoke
    try:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        with ProcessPoolExecutor(workers) as pool:
            for stage in ('actor','critic','field'):
                name=('smoke_' if smoke else '')+stage;ct=Counter();ds=[];rset=set();keys=set();w=0;fits=0
                start=time.monotonic();end=start+budget if stage!='field' and not smoke else float('inf')
                stamp(o,stage,starting=True,model=p.dig(cp),budget_seconds=None if stage=='field' else budget)
                while True:
                    if smoke and w>=1:break
                    if stage=='field' and w>=6:break
                    if stage=='actor' and w and time.monotonic()>=end-26:break
                    if stage=='critic' and time.monotonic()>=end:break
                    d=setup(o,stage,w);current=p.dig(cp)
                    rec=list(pool.map(worker,[(name,i,w,str(d),str(cp),cal.data,9 if smoke else 20,end-8 if stage=='actor' else end) for i in range(workers)]))
                    z=gather(d,rec);loss=None
                    for row in rec:ct.update(row['counts'])
                    if z:
                        rset.update(map(int,z['root']));newkeys=[(int(r),str(k),*map(int,loc)) for r,k,loc in zip(z['root'],z['kind'],z['loc'])]
                        if stage=='critic':newkeys=[(*k,int(q)) for k,q in zip(newkeys,z['q'])]
                        assert len(set(newkeys))==len(newkeys) and not keys.intersection(newkeys);keys.update(newkeys)
                        assert all(not rset.intersection(old) for old in rootsets.values())
                        ds.append(z)
                        if stage=='actor':
                            allz=cat(ds);ww=rootprob(allz);st,loss=update(net,opt,rng,allz,ww,8 if smoke else 230,end);steps+=st
                            cp=o/'ck'/f'actor_{w:03d}.pt';actor_save(cp,net,steps)
                        if stage=='critic':
                            cal=Calibration.fit(cat(ds));fits+=1
                    p.wr(d/'manifest.json',dict(shards=rec,pre_actor=current,loss=loss));w+=1
                    stamp(o,stage,windows=w,seconds=round(time.monotonic()-start,2),steps=steps,calibration_fits=fits,roots=len(rset),counts=dict(ct))
                if not ds:raise RuntimeError('No eligible '+stage+' data')
                if stage=='actor':
                    if not smoke:
                        for g in opt.param_groups:g['lr']*=.3
                        rem,_=update(net,opt,rng,allz,ww,10**7,end);steps+=rem
                    cp=o/'ck'/'actor_final.pt';actor_save(cp,net,steps)
                if stage=='critic':
                    p.wr(o/'ck'/'calibration.json',dict(model=cal.data,actor=p.dig(cp),fits=fits,features=10,response=['delta_J','delta_steps_over_252','receipt_specific_delta_J']))
                rootsets[stage]=rset
                stats[stage]=dict(seconds=time.monotonic()-start,roots=len(rset),windows=w,counts=dict(ct),gradient_steps=steps if stage=='actor' else 0,ridge_fits=fits)
                p.wr(o/(stage+'_done.json'),stats[stage]);stamp(o,stage+'_complete',**stats[stage])
                if stage=='field':
                    from report452 import report
                    rs=report(o,cat(ds),stats);stamp(o,'finished',cases=rs['cases'],roots=rs['roots'],training_seconds=stats['actor']['seconds']+stats['critic']['seconds'])
    except BaseException:
        stamp(o,'failed',detail=traceback.format_exc());raise
    finally:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();run(a.out.resolve(),a.smoke)
