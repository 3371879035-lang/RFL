"""Create questions from observed paired surprises; counterfactual consequences enter only record(), never action or allocation."""
import numpy as np
from scipy.special import expit
from pathlib import Path
import sys
D4=Path(__file__).resolve().parent.parent/'keep_challenge_v384';sys.path.insert(0,str(D4))
from learn384 import NAMES,CATS
DIFF=[(i,j) for i in range(7) for j in range(i+1,7)]
FN=list(NAMES)+[f't3_minus_t2_field{j+1}' for j in range(7)]+[f't{t}_field{i+1}_minus_{j+1}' for t in (2,3) for i,j in DIFF]+['t2_sent_was_executed','t2_executed_is_t3_default']
MN=['t3_actual_diff']
for tt in (4,5):
    MN += [f't{tt}_only_alternative_alive',f't{tt}_only_keep_alive']+[f't{tt}_both_field{j}_{s}' for j in range(1,8) for s in ('higher','lower')]+[f't{tt}_both_flag{j}_diff' for j in (0,1)]+[f't{tt}_both_default_diff',f't{tt}_both_actual_diff']
def features(x):
    # The state channels are integer sensor readings previously expressed in sixths.
    # Construct the contrast in sensor units, not by subtracting two rounded quotients.
    early=np.rint(6*x[:,1:8]).astype(int);late=np.rint(6*x[:,18:25]).astype(int);return np.c_[x,late-early,*[v[:,i]-v[:,j] for v in (early,late) for i,j in DIFF],x[:,14:18].argmax(1)==x[:,31:35].argmax(1),x[:,31:35].argmax(1)==x[:,27:31].argmax(1)]
def markers(base,test):
    result=[base[3][2]!=test[3][2]]
    for t in (4,5):
        b=t<len(base);a=t<len(test);result.extend([a and not b,b and not a])
        if b and a:
            lo,ho=base[t],test[t]
            for j in range(1,8):result.extend([ho[0][j]>lo[0][j],ho[0][j]<lo[0][j]])
            result.extend([bool((ho[0][8]^lo[0][8])&(1<<j)) for j in (0,1)] + [ho[1]!=lo[1],ho[2]!=lo[2]])
        else:result.extend([False]*18)
    assert len(result)==len(MN);return result
def inside(z,q):
    s=np.ones(len(z),bool)
    for j,gt,cut in q['when']:s &= (z[:,j]>cut) if gt else (z[:,j]<=cut)
    return s
def split(Z,y,root):
    n=len(y);mp=max(5,int(np.ceil(np.sqrt(n))));sel=np.arange(n);rule=[];score=0.;sy=y.sum();posit=int((y>0).sum())
    if n<2*mp or not posit or not (y<0).any():return None
    while len(sel)>=2*mp:
        v=Z[sel];order=np.argsort(v,axis=0,kind='stable');v=np.take_along_axis(v,order,axis=0)
        sums=y[sel][order].cumsum(0)[:-1];pos=(y[sel][order]>0).cumsum(0)[:-1];m=len(sel);nn=np.arange(1,m)[:,None];cutok=(v[1:]>v[:-1])&(nn>=mp)&(m-nn>=mp)
        best=None
        for gt,(sz,net,yes) in enumerate([(nn,sums,pos),(m-nn,y[sel].sum()-sums,int((y[sel]>0).sum())-pos)]):
            other=n-sz;dd=(net/(sz+2)-(sy-net)/(other+2))*np.sqrt(sz*other/n)
            dd=np.where(cutok&(yes>0)&(other-posit+yes>0),dd,-np.inf);ind=np.unravel_index(dd.argmax(),dd.shape);s=float(dd[ind]);j=int(ind[1]);i=int(ind[0]);cut=float((v[i,j]+v[i+1,j])/2)
            if s>score+1e-9 and (best is None or s>best[0]):best=(s,j,gt,cut)
        if best is None:break
        score,j,gt,cut=best;rule.append([j,gt,cut]);sel=sel[(Z[sel,j]>cut) if gt else (Z[sel,j]<=cut)]
    if not rule:return None
    b=np.zeros(n,bool);b[sel]=True;outs=np.flatnonzero(~b&(y<0))
    if not len(outs):return None
    rin=sel[np.flatnonzero(y[sel]>0)[0]];v=Z[rin];rout=outs[np.argmin(((Z[outs]-v)**2).sum(1))]
    return rule,b,score,[int(root[rin]),int(root[rout])]
def discover(data):
    X,A,Y,M,ids=data;Z=features(X);qs=[]
    for a in range(4):
        u=A==a;x=Z[u];y=Y[u];m=M[u];r=ids[u];fit=split(x,y,r)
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
def report_one(q,z,yy,marks,prior,roots,pair_id):
    s=inside(z,q).astype(int);tag=q['marker'];obs=marks[:,tag].astype(int) if tag>=0 else np.zeros(len(yy),int);ii=np.arange(len(yy));yc=yy+1;joint=np.array(q['joint']);h0=np.array(q['m_y']);ct=np.array(q['observed']);np.add.at(ct,(s,obs,yc),1);q['observed']=ct.tolist()
    ly=np.log(joint.sum(1)[s,yc]/prior[ii,yc]);lj=np.log(joint[s,obs,yc]/(prior[ii,yc]*h0[obs,yc])) if tag>=0 else ly
    q['log_joint']+=float(lj.sum());q['log_y']+=float(ly.sum());q['paired_sites']+=int((pair_id>=0).sum())
    return s,obs,lj,ly
def eligible(q):
    if q is None:return False
    c=np.array(q['observed']).sum((1,2));return c[0]>=1 and c[1]>=2
def act(lib,Z,allow,prior,mass,mode='joint'):
    n=len(Z);num=mass*(prior@CATS);den=np.full((n,4),float(mass));cover=np.zeros((n,4),int)
    for qs in lib:
        for a,q in enumerate(qs):
            if not eligible(q):continue
            s=allow[:,a] if mode=='pooled' else allow[:,a]&inside(Z,q)
            if not s.any():continue
            ct=np.asarray(q['observed']);c=ct.sum((0,1)) if mode=='pooled' else ct[1].sum(0)
            w=expit(q['log_y'] if mode=='terminal_only' else q['log_joint']);num[s,a]+=w*(c@CATS);den[s,a]+=w*c.sum();cover[s,a]+=1
    d=num/den;d=np.where(allow&(cover>0),d,-2);choice=np.c_[np.zeros(n),d].argmax(1)-1
    return choice,d,cover
def guess(qs,Z,allow):
    n=len(Z);v=np.full((n,4),-2.)
    for a,q in enumerate(qs):
        if q is not None:
            hit=allow[:,a]&inside(Z,q);v[hit,a]=np.asarray(q['joint'])[1].sum(0)@CATS
    return np.c_[np.zeros(n),v].argmax(1)-1
def trials(ar,qs,Z,X,allow,J,prior,ties,lot,budget):
    N=len(X);valid=np.any(allow,1);ordering=np.argsort(lot,kind='stable');ordering=ordering[valid[ordering]];q=min(len(ordering),budget);part=q if ar=='uniform' else (q+1)//2
    left=valid.copy();rows=[];actions=[];pairs=[];dire=[];rid=0
    def take(l,a,p=-1,sd=-1):rows.append(int(l));actions.append(int(a));pairs.append(p);dire.append(sd);left[l]=False
    rand=np.where(allow,ties,-1).argmax(1)
    for l in ordering[:part]:take(l,rand[l])
    if ar=='single':
        jj=np.where(allow,J,-2);v=jj.max(1);a=np.where(allow&(np.abs(jj-v[:,None])<1e-12),ties,-1).argmax(1);order=ordering[left[ordering]]
        for l in order[np.argsort(-v[order].round(12),kind='stable')[:q-part]]:take(l,a[l])
    if ar=='group':
        masks=[];priority=[];times=[]
        for a,card in enumerate(qs):
            if card is None:masks.append(np.zeros(N,bool));priority.append(0);times.append([0,0]);continue
            s=inside(Z,card);masks.append(s);joint=np.asarray(card['joint']);h0=np.asarray(card['m_y']);obs=np.asarray(card['observed']);cnt=obs.sum((1,2));mu=joint.sum(1)@CATS
            now=(obs.sum(1)@CATS+2*mu)/(cnt+2);tv=0.
            for v in (0,1):
                g=allow[:,a]&(s==v)
                if g.any():tv+=np.abs(joint[v]-h0*prior[g,a].mean(0)[None,:]).sum()/4
            priority.append(tv+abs(mu[1]-mu[0])+np.abs(now-mu).mean());times.append(cnt.astype(int).tolist())
        while len(rows)+2<=q:
            designs=[]
            for a,(s,w) in enumerate(zip(masks,priority)):
                if w<=0:continue
                u=np.flatnonzero(left&allow[:,a]&s);v=np.flatnonzero(left&allow[:,a]&~s)
                if not len(u) or not len(v):continue
                l=int(u[np.argmin(lot[u])]);dist=((X[v]-X[l])**2).sum(1);o=int(v[np.argmin(dist+1e-9*lot[v])]);a0,a1=times[a]
                designs.append((w*(1/(a0+1)+1/(a1+1)),a,l,o))
            if not designs:break
            _,a,l,o=max(designs);take(l,a,rid,1);take(o,a,rid,0);rid+=1;times[a][0]+=1;times[a][1]+=1
        for l in ordering[left[ordering]][:q-len(rows)]:take(l,rand[l])
    return tuple(np.asarray(v,int) for v in (rows,actions,pairs,dire))
