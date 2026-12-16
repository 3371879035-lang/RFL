"""Fit proper conditional forecasts from prequential histories with physically disjoint target and history draws."""
from net449 import *
import math
def rootsample(rt,ix,rng,n):
    _,idx,ct=np.unique(rt[ix],return_inverse=True,return_counts=True);p=1./ct[idx];return rng.choice(ix,n,replace=True,p=p/p.sum())
def future(Y):
    return np.stack([(Y==v).mean(1) for v in range(-2,3)],-1).astype('f4')
def prep(d,bank,kind):
    d['yf']=future(d['Y']);d['nonF']=d['valid']&(np.arange(N)!=d['F'][:,None]);d['id']=kind
    if kind=='disc':
        if 'O' not in d:d['O']=joint(d['D'],zcode(d['Z'],bank))
        d['label']=labels(d,bank,d['O'])
        del d['Z']
    else:
        d['obs']=joint(d['hd'],zcode(d['hp'],bank));d['tar']=joint(d['td'],zcode(d['tp'],bank))
    return d
def batch(d,i,rng):
    Z=len(i);a=np.arange(Z);disc=d['id']=='disc';hval=d['nonF'][i];x=d['X'][i];A=d['A'][i];limit=6
    if disc:
        n=rng.integers(0,limit+1,Z);depth=np.arange(limit)[None,:]<n[:,None];q=np.stack([(rng.random((Z,N))-2*~hval).argmax(1) for _ in range(limit)],1);tr=np.sort(np.argsort(rng.random((Z,7)),axis=1)[:,:limit],axis=1)
        # Include repeated tests of the same whole, as well as changed nominations.
        repeat=rng.random((Z,limit))<.38
        for k in range(1,limit):q[:,k]=np.where(repeat[:,k],q[:,k-1],q[:,k])
        hs=d['O'][i[:,None],tr,q];tar=d['O'][i,7];tc=d['C'][i,7];tq=np.tile(np.arange(N),(Z,1));mask=hval;lab=d['label'][i]
    else:
        n=np.array([rng.integers(0,int(t)+1) for t in d['nh'][i]]);depth=np.arange(limit)[None,:]<n[:,None];q=d['hq'][i].clip(0);hs=d['obs'][i];tq=d['tq'][i];tar=d['tar'][i];tc=d['tc'][i];mask=np.ones_like(tq,bool);lab=None
    return tf(x),tf(A),ti(q),ti(hs),tf(depth),ti(tq),ti(tar),tf(tc),tf(mask),tf(hval),tf(d['yf'][i]),None if lab is None else ti(lab)
def objective(net,b,train,rng):
    x,A,q,s,take,tq,tar,tc,tm,ym,yf,lab=b;w,L,Y,c=net(x,A);ix=torch.arange(len(x));logw=w
    # Each slot is a different real disturbance; repeated action on a fresh trial is not replay of the same receipt.
    for j in range(q.shape[1]):
        l=L[ix,:,q[:,j],s[:,j]];logw=(logw+l*take[:,j,None]).log_softmax(-1)
    predy=torch.logsumexp(logw[:,:,None,None]+Y,1);lossy=(-(predy*yf).sum(-1)*ym).sum()/ym.sum()
    ii=ix[:,None];cm=L[ii,:,tq,tar];pl=torch.logsumexp(logw[:,None,:]+cm,-1);lossq=-(pl*tm).sum()/tm.sum()
    cf=c.gather(1,tq);cost=(((cf-tc)/10)**2*tm).sum()/tm.sum();score=lossy+.60*lossq
    if train and lab is not None:
        cc=cm.gather(-1,lab[:,None,None].expand(-1,cm.shape[1],1)).squeeze(-1);anch=(-(Y[ix,lab]*yf).sum(-1)*ym).sum()/ym.sum();score=score+.20*anch-.20*(cc*tm).sum()/tm.sum()+.11*fn.nll_loss(w,lab)
    return score+.035*cost,lossy,lossq
def main(stage):
    o=ROOT/('prior' if stage==0 else 'learned');o.mkdir();srcs=['arena449.py','collect449.py','net449.py','fit449.py','MODEL.md','discovery/done.json']+(['active/done.json','prior/lock.json'] if stage else []);st=time.time();wr(o/'start.json',dict(utc=st,files={s:dig(ROOT/s) for s in srcs}))
    torch.manual_seed(449206+stage);torch.set_num_threads(2);rng=np.random.default_rng(449225+stage);d=read('discovery',('rt','X','A','F','valid','Z','D','Y','C'));ok=fitroots(d['rt'])
    if not stage:
        bank,l,ob,bs=bank0(d,ok);d['O']=ob
    else:
        with np.load(ROOT/'prior'/'bank.npz') as f:bank=dict(f)
        bs=rd(ROOT/'prior'/'lock.json')['dictionary']
    np.savez_compressed(o/'bank.npz',**bank);d=prep(d,bank,'disc');datasets=[d]
    if stage:datasets.append(prep(read('active',('rt','X','A','F','valid','Y','hq','hp','hd','nh','tq','tp','td','tc')),bank,'live'))
    tr=[np.where(fitroots(u['rt']))[0] for u in datasets];va=[np.where(~fitroots(u['rt']))[0] for u in datasets];nf=d['A'].shape[-1];net=Net(bank,nf)
    if stage:net.load_state_dict(torch.load(ROOT/'prior'/'model.pt',map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.00125 if not stage else .00065,weight_decay=.0004);best=None;log=[];epochs=32 if not stage else 26;updates=28 if not stage else 26
    for ep in range(epochs):
        net.train();trainloss=[]
        for j in range(updates):
            k=0 if not stage else j%2;u=datasets[k];i=rootsample(u['rt'],tr[k],rng,64);batch0=batch(u,i,rng);loss,*_=objective(net,batch0,True,rng);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step();trainloss.append(float(loss.detach()))
        net.eval();vr=np.random.default_rng(449599);met=[]
        with torch.no_grad():
            for k,u in enumerate(datasets):
                vals=[]
                for i in np.array_split(vr.choice(va[k],min(500,len(va[k])),replace=False),6):
                    z=objective(net,batch(u,i,vr),False,vr);vals.append([float(t) for t in z])
                met.append(np.mean(vals,0).tolist())
        val=np.mean([z[0] for z in met]);log.append([ep+1,np.mean(trainloss),met])
        if best is None or val<best[0]:
            best=(val,ep+1);torch.save(net.state_dict(),o/'model.pt')
    res=dict(utc=time.time(),seconds=time.time()-st,parameters=sum(q.numel() for q in net.parameters()),nf=nf,model=dig(o/'model.pt'),bank=dig(o/'bank.npz'),dictionary=bs,selected_epoch=best[1],epochs=epochs,updates=updates*epochs,fit_roots=[len(np.unique(u['rt'][j])) for u,j in zip(datasets,tr)],held_roots=[len(np.unique(u['rt'][j])) for u,j in zip(datasets,va)],fit_rows=[len(u['rt']) for u in datasets],curve=log)
    wr(o/'lock.json',res);print(enc({k:v for k,v in res.items() if k not in ('curve','model','bank')}),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
