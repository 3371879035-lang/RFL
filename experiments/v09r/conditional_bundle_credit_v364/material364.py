from base364 import *
from rfl_conditional_bundle_credit_v364 import V,refits,observable,interactions
def rd(file):
    with np.load(file) as f:return {k:f[k] for k in f}
def one(i):
    try:
        setup_cpu();rng=np.random.default_rng(C['train_seed']+100+i);c=Counter();xx=[];yy=[];root=[];bout=[];wave=[];peak=0.
        H=rd(back.TE/f'{i}_paid.npz')
        for b in range(8):
            rr=rd(last.D/f'{i}_{b}_receiver.npz');hr,m0,xr,tr,rids=[rr[k] for k in ('h','m','x','y','r')]
            WW=rd(prev361.R/f'{i}_{b}_responses.npz')['U']
            for w in range(6):
                ix=np.flatnonzero((H['bout']==b)&(H['wave']<=w));wv=H['wave'][ix]
                Y=H['classes'][ix];x=context(H['features'][ix],H['features'][ix,40]<0)
                hist=dict(h=H['h'][ix],l=H['base'][ix],y=Y,x=x,wave=wv,W=WW[w+1])
                B=refits(hist,C['online_ridge']);peak=max(peak,float(B['peak']))
                X,m,ms,flip=observable(hist,B,hr,m0,xr);avail=flip.any(1);single=flip[:,(B['kind']&1)!=0].any(1)
                target=(1-2*(m>0).astype(int))*tr
                targetix=np.flatnonzero(avail);sel=np.sort(rng.choice(targetix,C['max_train_rows_per_scene'],replace=False)) if len(targetix)>C['max_train_rows_per_scene'] else targetix
                xx.append(X[sel]);yy.append(target[sel]);root.append(rids[sel]);wave.append(np.full(len(sel),w));bout.append(np.full(len(sel),b))
                c.update(contexts=1,receivers=len(avail),reachable=int(avail.sum()),single_reachable=int(single.sum()),only_group=int((avail&~single).sum()),distinct_refits=len(ms.T),
                    sampled=len(sel),reverse_witness_rows=int(flip.sum()),singletons=int(((B['kind']&1)!=0).sum()),retained_positive=int((target[sel]>0).sum()),
                    retained_zero=int((target[sel]==0).sum()),retained_negative=int((target[sel]<0).sum()))
                c.update(interactions(B,ms,m,tr))
                # Compare the old "add alone" label to leave-one-out conditional on all of this wave.
                old1=rd(last.D/f'{i}_{b}_{w}.npz');jj=np.flatnonzero(wv==w)
                first=m0+hr@old1['pre_Wv'];withone=first[:,None]+hr@old1['single'].T
                previously=((withone>0).astype('i1')-(first>0).astype('i1')[:,None])*tr[:,None]
                inds=[int(np.flatnonzero(B['mask'][:,j]&((B['kind']&1)!=0))[0]) for j in jj]
                now=((m>0).astype('i1')[:,None]-(ms[:,inds]>0).astype('i1'))*tr[:,None]
                c.update(old_informative=int((previously!=0).sum()),conditional_informative=int((now!=0).sum()),old_now_zero=int(((previously!=0)&(now==0)).sum()),
                    appeared_only_conditional=int(((previously==0)&(now!=0)).sum()),opposite=int((previously*now<0).sum()),same_nonzero=int((previously*now>0).sum()))
        X=np.concatenate(xx);Y=np.concatenate(yy);root=np.concatenate(root);ids,inv,num=np.unique(root,return_inverse=True,return_counts=True)
        mass=1./num[inv];assert np.allclose(np.bincount(inv,weights=mass),1.)
        np.savez_compressed(D/f'{i}_rows.npz',X=X,target=Y,r=root,bout=np.concatenate(bout),wave=np.concatenate(wave),weight=mass)
        save(D/f'{i}.json',dict(i=i,counts=c,unique_receivers=int(len(ids)),peak=peak));print('made',i,len(X),len(ids),flush=True)
    except Exception:
        (D/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(last.D/'exit.json')['complete'];R.mkdir();D.mkdir();st=time.monotonic();ok=False
    files=[E/'contract.json',E/'MODEL.md',E/'base364.py',Path(__file__),ROOT/'src/rfl_conditional_bundle_credit_v364/__init__.py',
        last.D/'start.json',last.D/'exit.json',*(back.TE/f'{i}_paid.npz' for i in C['sources']),*last.D.glob('*.npz'),
        *(prev361.R/f'{i}_{b}_responses.npz' for i in C['sources'] for b in range(8))]
    save(D/'start.json',dict(utc=old.m.utc(),pins=pin(files)))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as p0:list(p0.map(one,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (D/f'{i}.json').exists()];cc=Counter()
        for i in done:cc.update(read(D/f'{i}.json')['counts'])
        save(D/'exit.json',dict(complete=ok and len(done)==8,done=done,counts=cc,seconds=time.monotonic()-st))
if __name__=='__main__':main()
