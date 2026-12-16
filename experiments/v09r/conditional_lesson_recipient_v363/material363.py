"""Receiver alternatives have physically measured outcomes; learn from teachA only."""
from base363 import *
from rfl_conditional_lesson_recipient_v363 import prob
def one(i):
    try:
        setup_cpu();counts=Counter();peak=0.
        with np.load(back.TE/f'{i}_paid.npz') as f:H={k:f[k] for k in ('features','classes','base','h','root','bout','wave')}
        with np.load(back.RE/f'{i}_teachA.npz') as f:rr,xx,u,z0,z1,goal=[f[k] for k in ('root','desc','u','z0','z1','goal')]
        phys=np.where((z0&~z1)!=0,-1,((~z0&z1&goal)!=0).astype(int))
        assert np.array_equal(phys,u) and not set(rr)&set(H['root'])
        rridx={int(v):j for j,v in enumerate(rr)};h,l,y=H['h'],H['base'],H['classes']
        x=context(H['features'],H['features'][:,40]<0);assert np.array_equal(x[:,-1],2*(H['features'][:,36]>0).astype(int)-1)
        for b in range(len(C['origins'])):
            with np.load(prev361.R/f'{i}_{b}_responses.npz') as f:WW=f['U']
            with np.load(back.TE/f'{i}_{b}_teachA_readout.npz') as f:hr,m,orig,yr,rid=[f[k] for k in ('h','base','orig','y','rid')]
            ix=np.array([rridx[k] for k in rid],int);assert np.array_equal(yr,label(orig,u[ix]))
            xr=context(xx[ix],orig)
            np.savez_compressed(D/f'{i}_{b}_receiver.npz',h=hr,m=m,y=yr,x=xr,r=rid)
            for w in range(C['waves']):
                mask=H['bout']==b;pre=np.flatnonzero(mask&(H['wave']<w));this=np.flatnonzero(mask&(H['wave']==w))
                prefix=np.r_[pre,this];assert np.array_equal(prefix,np.flatnonzero(mask&(H['wave']<=w)))
                before=WW[w];W=WW[w+1];hist=history(h[prefix],l[prefix],x[prefix],y[prefix],W,C['online_ridge'])
                residual=np.max(np.abs(decomp(hist,hr).sum(1)-hr@(W@V)));peak=max(peak,float(residual));assert residual<2e-4
                single=[];es=[]
                for j in this:
                    jj=np.r_[pre,j]
                    wa,_=adapt(h[jj],l[jj],y[jj],C['online_ridge'])
                    single.append((wa-before)@V)
                    es.append(evidence(y[j:j+1],l[j:j+1],prob(l[j:j+1]+h[j:j+1]@wa))[0])
                pre_m=m+hr@(before@V);single=np.stack(single);delta=hr@single.T
                flip=(pre_m[:,None]+delta>0.).astype('i1')-(pre_m>0.).astype('i1')[:,None]
                outcomes=flip*yr[:,None];rj,tj=np.nonzero(outcomes);sb=outcomes[rj,tj].astype('i1')
                counts.update(archived_tickets=len(this),waves=1,helped_pairs=int((sb>0).sum()),hurt_pairs=int((sb<0).sum()),
                    changed_neutral_pairs=int(((flip!=0)&(outcomes==0)).sum()),zero_pairs_waves=int(not len(sb)))
                np.savez_compressed(D/f'{i}_{b}_{w}.npz',xd=x[prefix],donor_h=h[prefix],e=hist['e'],coef=hist['coef'],
                    root=H['root'][prefix],Wv=W@V,pre_Wv=before@V,offset=len(pre),single=single,single_e=np.array(es),
                    rj=rj.astype('i4'),tj=tj.astype('i2'),b=sb)
        print('material',i,counts,flush=True);save(D/f'{i}.json',dict(i=i,counts=counts,peak=peak))
    except Exception:
        (D/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(back.TE/'exit.json')['complete'] and read(back.RE/'exit.json')['complete']
    R.mkdir();D.mkdir();st=time.monotonic();ok=False
    files=[E/'contract.json',E/'MODEL.md',E/'base363.py',Path(__file__),ROOT/'src/rfl_conditional_lesson_recipient_v363/__init__.py',
        *(back.TE/f'{i}_paid.npz' for i in C['sources']),*(back.RE/f'{i}_teachA.npz' for i in C['sources']),
        *(back.TE/f'{i}_{b}_teachA_readout.npz' for i in C['sources'] for b in range(8)),
        *(prev361.R/f'{i}_{b}_responses.npz' for i in C['sources'] for b in range(8))]
    save(D/'start.json',dict(utc=old.m.utc(),pins=pin(files)))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(one,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (D/f'{i}.json').exists()];c=Counter()
        for i in done:c.update(read(D/f'{i}.json')['counts'])
        save(D/'exit.json',dict(complete=ok and done==C['sources'],done=done,counts=c,seconds=time.monotonic()-st))
if __name__=='__main__':main()
