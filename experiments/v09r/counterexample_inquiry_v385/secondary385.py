"""Disjoint uses of already-paid receipts and observed propensities. Before seeing blind outcomes; no admission or native rerun."""
from audit385 import E,K,js,save,pack,delta,stats,eq
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from scipy.special import expit
import numpy as np
import inquiry385_fixed as iq
MODES=('all','random_effect','weighted_effect','targeted_effect')
def estimate(lib,rec,Z,allow,p,mass,mode):
    num=mass*(p@iq.CATS);den=np.full(num.shape,float(mass));hit=np.zeros(num.shape,bool)
    for e,qs in enumerate(lib):
        for a,q in enumerate(qs):
            if not iq.eligible(q):continue
            ok=allow[:,a]&iq.inside(Z,q);ts=rec[e,a]
            ref=1 if mode=='targeted_effect' else 0;other=1-ref
            lod=ts[other,0];w=expit(lod)
            if mode=='weighted_effect':
                _,cnt,net,sw,sw2,swy=ts[ref];n=sw*sw/sw2 if sw2>0 else 0.;mu=swy/sw if sw else 0.
            else:
                _,n,sy,_,_,_=ts[ref];mu=sy/n if n else 0.
            if n>0:hit[ok,a]=True;num[ok,a]+=w*n*mu;den[ok,a]+=w*n
    return np.c_[np.zeros(len(Z)),np.where(hit,num/den,-2)].argmax(1)-1
def run(i):
    root=E/'run2';d=root/str(i);cfg=js(root/'start.json')['cfg'];nw=js(root/'train_end.json')['waves'];lib=js(d/'frozen385.json')['library'];data={k:defaultdict(lambda:np.zeros((2,6))) for k in K};summ=defaultdict(Counter);dest=root/'role_separation'
    for j in range(nw//cfg['epoch']*cfg['epoch']):
        ep=j//cfg['epoch'];w=d/f'{j:03}_practice'
        with np.load(w/'predictions_before_outcomes.npz') as pr,np.load(w/'terminal.npz') as z:
            for k in K:
                tag=k+'_group_';a=pr[tag+'a'];sel=pr[tag+'sel'];ok=pr[k+'_allow'];y=z[tag+'y'];s=z[tag+'scope'];lj=z[tag+'log_joint'];r=(len(sel)+1)//2
                idx=np.arange(len(a));part=(idx>=r).astype(int);wt=len(ok)*ok[sel].sum(1)/r if r else np.zeros(0)
                # First half: uniformly ranked distinct roots and uniformly chosen allowed request.
                if r:
                    at=pr[k+'_elig'];lot=pr['lot'][at];tie=pr['tie'][at];eq(sel[:r],np.argsort(lot,kind='stable')[:r]);eq(a[:r],np.where(ok,tie,-1).argmax(1)[sel[:r]])
                for u in range(4):
                    tab=data[k][ep,u]
                    for half in (0,1):
                        use=(a==u)&(part==half);ins=use&(s==1);wgt=wt[ins];out=y[ins]
                        tab[half]+=[lj[use].sum(),ins.sum(),out.sum(),wgt.sum(),(wgt*wgt).sum(),(wgt*out).sum()]
    for j in range(cfg['blind_panels']):
        p=d/f'{j:03}_blind';before=pack(p/'predictions_before_outcomes.npz');task=pack(p/'before.npz');issue={}
        for k in K:
            t=k+'_';X=iq.features(before[t+'features']);allow=before[t+'allow'];prior=before[t+'prior'];L=lib[t+'group'];mass=cfg['prior_mass']
            issue[t+'all']=iq.act(L,X,allow,prior,mass)[0];eq(issue[t+'all'],before[t+'group_candidate'])
            for mode in MODES[1:]:issue[t+mode]=estimate(L,data[k],X,allow,prior,mass,mode)
        f=dest/f'{i}_{j}_actions.npz'
        with f.open('xb') as w:np.savez_compressed(w,**issue)
        z=pack(p/'terminal.npz')
        for k in K:
            t=k+'_';at=before[t+'elig'];root=task['root'][at];ii=np.arange(len(at));Y=delta(z[t+'base_z'][at,None],z[t+'measured_z'],task['goal'][at,None]);H={}
            for mode in MODES:
                a=issue[t+mode];y=np.where(a<0,0,Y[ii,a.clip(0)]);H[mode]=y
                if mode=='all':eq(y,z[t+'group_y'])
                c=summ[t+mode];c.update(stats(y));c.update(requests=int((a>=0).sum()),different_from_all=int((a!=issue[t+'all']).sum()),better_than_all=int((y>H['all']).sum()),worse_than_all=int((y<H['all']).sum()))
            c=summ[t+'weights_vs_random'];c.update(stats(H['weighted_effect']-H['random_effect']));c.update(different=int((issue[t+'weighted_effect']!=issue[t+'random_effect']).sum()))
    return dict(source=i,counts=summ)
def main():
    r=E/'run2';dest=r/'role_separation';dest.mkdir();su=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for row in ex.map(run,js(r/'start.json')['cfg']['sources']):
            save(dest/(str(row['source'])+'.json'),row)
            for k,v in row['counts'].items():su[k].update(v)
    save(dest/'summary.json',su);print('Checked all supplementary issued requests against real archived branches.',flush=True)
if __name__=='__main__':main()
