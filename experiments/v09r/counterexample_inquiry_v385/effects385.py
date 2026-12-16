"""Frozen held-case diagnostics: the future route is used for scoring, never for a proposal."""
import numpy as np
from scipy.special import expit
import inquiry385_fixed as iq
from learn384 import CATS
def mask(x,q):return iq.inside(x,q)
def card_stats(lib,Z,allow,prior,YY,MM):
    out={}
    for ei,qs in enumerate(lib):
        for a,q in enumerate(qs):
            if not iq.eligible(q):continue
            rows=np.flatnonzero(allow[:,a]);v=Z[rows];s=mask(v,q).astype(int);y=YY[rows,a];yc=y+1
            m=MM[rows,a,q['marker']].astype(int) if q['marker']>=0 else np.zeros(len(rows),int)
            jp=np.asarray(q['joint']);po=np.asarray(q['m_y']);pr=prior[rows,a,yc]
            m0=np.log(jp.sum(1)[s,yc]/pr);m1=np.log(jp[s,m,yc]/(po[m,yc]*pr)) if q['marker']>=0 else m0
            counts=np.zeros((2,2,3),int);np.add.at(counts,(s,m,yc),1)
            out[f'{ei}:{a}']=(counts,m1.sum(),m0.sum())
    return out
def surgery(k,i,lib,hist,Z,allow,prior,YY,zb,measured,goal,ids,base_choice,examples,mass):
    # Compute an exact deletion with the rest of the learned library fixed.
    num=mass*(prior@CATS);den=np.full((len(Z),4),float(mass));cover=np.zeros((len(Z),4),int);cache=[]
    for j,qs in enumerate(lib):
        for a,q in enumerate(qs):
            if not iq.eligible(q):continue
            use=allow[:,a]&mask(Z,q);ct=np.asarray(q['observed']);n=ct.sum((1,2));w=expit(q['log_joint']);cy=ct[1].sum(0)@CATS
            num[use,a]+=w*cy;den[use,a]+=w*n[1];cover[use,a]+=1;cache.append((j,a,q,use,n,w,cy))
    scores=np.where(allow&(cover>0),num/den,-2);take=lambda d:np.c_[np.zeros(len(Z)),d].argmax(1)-1
    assert np.array_equal(take(scores),base_choice)
    ix=np.arange(len(Z));vy=lambda a:np.where(a>=0,YY[ix,a.clip(0)],0)
    cnt=0;possible=np.zeros(len(Z),bool);orig=vy(base_choice)
    for j,a,q,use,n,w,cy in cache:
        if not use.any():continue
        records=hist[j][a];by={}
        for s,m,y,dlog,r in records:
            key=s,y
            if key not in by:by[key]=[(s,m,y,dlog,r)]*2
            if dlog<by[key][0][3]:by[key][0]=(s,m,y,dlog,r)
            if dlog>by[key][1][3]:by[key][1]=(s,m,y,dlog,r)
        for v in by.values():
            for s,m,y,dlog,r in set(v):
                nn=n.copy();nn[s]-=1;still=nn[1]>=2 and nn[0]>=1
                ww=expit(q['log_joint']-dlog) if still else 0.;nc=cy-(y if s else 0)
                temp=scores.copy();old=num[use,a]-w*cy;od=den[use,a]-w*n[1]
                temp[use,a]=np.where(cover[use,a]-1+still>0,(old+ww*nc)/(od+ww*nn[1]),-2.)
                new=take(temp);diff=new!=base_choice;possible|=diff
                if not diff.any():continue
                ov=vy(new);cnt+=1
                for kind,p in [('improves',orig>ov),('harms',orig<ov)]:
                    if kind in examples:continue
                    hit=np.flatnonzero(p&diff)
                    if not len(hit):continue
                    # Verify the claimed witness by literally removing its outcome and evidence from the card.
                    test=[v.copy() for v in lib];qc=q.copy();tc=np.asarray(q['observed']).copy();tc[s,m,y+1]-=1
                    qc.update(observed=tc.tolist(),log_joint=float(q['log_joint']-dlog));test[j][a]=qc
                    actual=iq.act(test,Z[hit],allow[hit],prior[hit],mass)[0];hit=hit[actual==new[hit]]
                    if not len(hit):continue
                    l=int(hit[0]);cur=int(base_choice[l]);alt=int(new[l])
                    examples[kind]=dict(origin=k,source=i,epoch_index=j,action=a,conditions=[[iq.FN[f],op,cut] for f,op,cut in q['when']],post_observation=iq.MN[q['marker']] if q['marker']>=0 else None,anchor=q['anchor'],new_practice_root=int(r),practice_scope=int(s),practice_marker=int(m),practice_value=int(y),receipt_log_evidence=float(dlog),with_log_evidence=float(q['log_joint']),without_log_evidence=float(q['log_joint']-dlog),card_survives_min_tests=bool(still),held_root=int(ids[l]),goal=int(goal[l]),with_request=cur,without_request=alt,old_signed_expectation_for_card=float((prior[l,a]@CATS)),base_outcome=int(zb[l]),with_outcome=int(measured[l,cur] if cur>=0 else zb[l]),without_outcome=int(measured[l,alt] if alt>=0 else zb[l]),with_value=int(orig[l]),without_value=int(ov[l]))
    return int(possible.sum())
