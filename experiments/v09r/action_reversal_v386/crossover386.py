"""Search for a real decision worth testing, not just a statistical separation."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import betaincc
D5=Path(__file__).resolve().parent.parent/'counterexample_inquiry_v385';sys.path.insert(0,str(D5))
import inquiry385_fixed as iq
from history385 import concat
from inquiry385_fixed import features
def positive_part(pos,neg,n):
    a=pos+.5;b=neg+.5
    return np.maximum(0.,(2*a*betaincc(a+1,b,.5)-(a+b)*betaincc(a,b,.5))/(n+1.5))
def propose_split(Z,y,root,mode):
    n=len(y);mp=max(5,int(np.ceil(np.sqrt(n))));sel=np.arange(n);rule=[];score=0.;sy=y.sum();posit=int((y>0).sum())
    if n<2*mp or not posit or not (y<0).any():return None
    while len(sel)>=2*mp:
        v=Z[sel];order=np.argsort(v,axis=0,kind='stable');v=np.take_along_axis(v,order,axis=0)
        sums=y[sel][order].cumsum(0)[:-1];pos=(y[sel][order]>0).cumsum(0)[:-1];m=len(sel);nn=np.arange(1,m)[:,None];cutok=(v[1:]>v[:-1])&(nn>=mp)&(m-nn>=mp)
        best=None
        for gt,(sz,net,yes) in enumerate([(nn,sums,pos),(m-nn,y[sel].sum()-sums,int((y[sel]>0).sum())-pos)]):
            other=n-sz;dd=(net/(sz+2)-(sy-net)/(other+2))*np.sqrt(sz*other/n)
            if mode=='crossover':dd=sz/n*positive_part(yes,yes-net,sz)
            dd=np.where(cutok&(yes>0)&(other-posit+yes>0),dd,-np.inf);ind=np.unravel_index(dd.argmax(),dd.shape);s=float(dd[ind]);j=int(ind[1]);i=int(ind[0]);cut=float((v[i,j]+v[i+1,j])/2)
            if s>score+1e-9 and (best is None or s>best[0]):best=(s,j,gt,cut)
        if best is None:break
        score,j,gt,cut=best;rule.append([j,gt,cut]);sel=sel[(Z[sel,j]>cut) if gt else (Z[sel,j]<=cut)]
    if not rule:return None
    b=np.zeros(n,bool);b[sel]=True;outs=np.flatnonzero(~b&(y<0))
    if not len(outs):return None
    rin=sel[np.flatnonzero(y[sel]>0)[0]];v=Z[rin];rout=outs[np.argmin(((Z[outs]-v)**2).sum(1))]
    return rule,b,score,[int(root[rin]),int(root[rout])]
def discover_mode(data,mode):
    X,A,Y,M,ids=data;Z=features(X);qs=[]
    for a in range(4):
        u=A==a;x=Z[u];y=Y[u];m=M[u];r=ids[u];fit=propose_split(x,y,r,mode)
        if fit is None:qs.append(None);continue
        rule,s,score,cases=fit;yes=s&(y>0);no=s&(y<=0);h0=m[yes].mean(0)
        if no.any():
            h1=m[no].mean(0);signal=np.abs(h0-h1);mark=int(signal.argmax()) if signal.max()>0 else -1
        else:mark=-1
        q=dict(a=a,when=rule,marker=mark,discover_score=score,anchor=cases,reg_n=[int((~s).sum()),int(s.sum())],reg_y=[int(y[~s].sum()),int(y[s].sum())])
        obs=m[:,mark].astype(int) if mark>=0 else np.zeros(len(y),int);cnt=np.full((2,2,3),.5)
        np.add.at(cnt,(s.astype(int),obs,y+1),1);joint=cnt/cnt.sum((1,2))[:,None,None];pooled=cnt.sum(0);pooled/=pooled.sum(0)
        q.update(joint=joint.tolist(),m_y=pooled.tolist(),observed=np.zeros((2,2,3),int).tolist(),log_joint=0.,log_y=0.,paired_sites=0)
        qs.append(q)
    return qs
def read_data(parent,k,nw):
    import json
    with np.load(parent/'initial_history.npz') as f:h=tuple(f[k+'_'+n] for n in ('X','A','Y','M','root'))
    rows=[];pri=[];t=k+'_';r=t+'uniform_'
    for j in range(nw):
        d=parent/f'{j:03}_practice'
        with np.load(d/'predictions_before_outcomes.npz') as p,np.load(d/'terminal.npz') as z:
            s=p[r+'sel'];a=p[r+'a'];rows.append((p[t+'features'][s],a,z[r+'y'],z[r+'M'],z[r+'ids']));pri.append(p[t+'prior'][s,a])
    return h,rows,pri
def learn(parent,k,out):
    import json
    h,rows,pri=read_data(parent,k,109);lib={'relative':[],'crossover':[]};buds={}
    for j in (64,79,94):
        hist=concat([h]+rows[:j]);future=concat(rows[j:j+15]);p=np.concatenate(pri[j:j+15]);X,A,Y,M,R=future;Z=features(X)
        assert not np.intersect1d(hist[-1],R).size
        for ar in lib:
            f=discover_mode(hist,ar);buds[ar+str(j)]=json.loads(json.dumps(f))
            if ar=='relative':assert f==iq.discover(hist)
            for a,q in enumerate(f):
                mask=A==a
                if q is not None and mask.any():iq.report_one(q,Z[mask],Y[mask],M[mask],p[mask],R[mask],np.full(mask.sum(),-1,int))
            lib[ar].append(f)
    (out/f'{k}_proposals_before_validation.json').write_text(json.dumps(buds),encoding='utf8')
    return lib
