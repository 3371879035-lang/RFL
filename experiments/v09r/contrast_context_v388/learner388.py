"""A hypothesis is born from conflicting experiences. Its downstream action effect must be earned by fresh prospective experience."""
import numpy as np
from scipy.spatial.distance import cdist
from channels388 import side,pick
ACTIONS=range(4);GOALS=(1,2)
def key(g,a):return f'{g}:{a}'
def identity(g,a,f,c,s):return f'{g}:{a}:{f}:{c}:{s}'
def join(hist,rows,view):
    new=[(r['x'],r[view],r['a'],r['g'],r['y'],r['id']) for r in [hist]+rows]
    return tuple(np.concatenate(z) for z in zip(*new))
def matches(X,p,n):
    if not len(p) or not len(n):return []
    D=cdist(X[p],X[n],'sqeuclidean');u=set();v=set();out=[]
    for i in np.argsort(D.ravel(),kind='stable'):
        j,l=divmod(int(i),len(n));x,y=int(p[j]),int(n[l])
        if x in u or y in v:continue
        out.append((x,y,float(D[j,l])));u.add(x);v.add(y)
        if len(out)==min(len(p),len(n)):break
    return out
def empty():return {'n':[0,0],'s':[0.,0.],'pos':0,'neg':0,'tie':0}
class Learner:
    def __init__(self,h,view,cfg):
        self.hist=h;self.view=view;self.lam=cfg['lam'];self.pm=cfg['prior_mass'];self.rows=[];self.cards={};self.evidence={};self.pools={key(g,a):[0,0.] for g in GOALS for a in ACTIONS};self.generations=0;self.discover()
    def discover(self):
        x,z,act,goal,Y,ids=join(self.hist,self.rows,self.view);cards={};self.generations+=1
        for g in GOALS:
            for a in ACTIONS:
                group=key(g,a);ix=np.flatnonzero((act==a)&(goal==g));pairs=matches(x,ix[Y[ix]>0],ix[Y[ix]<0])
                if not pairs:continue
                pi,ni,ds=map(np.asarray,zip(*pairs));w=1/(1+ds);best=0.;card=None
                for f in range(z.shape[1]):
                    vals=np.unique(z[np.r_[pi,ni],f])
                    if len(vals)<=1:continue
                    cuts=vals[:-1];u=z[pi,f,None]>cuts;v=z[ni,f,None]>cuts;W=w[:,None]*(u.astype(float)-v);tot=W.sum(0);sc=np.abs(tot)/np.sqrt(1+(W*W).sum(0))
                    for j in range(len(cuts)):
                        s=1 if tot[j]>=0 else -1;c=int(cuts[j]);id0=identity(g,a,f,c,s);ev=self.evidence.get(id0);n=0 if ev is None else ev['pos']+ev['neg']+ev['tie']
                        verify=1. if not n else max(0.,(self.pm+ev['pos']-ev['neg'])/(self.pm+n));score=float(sc[j]*verify)
                        if score<=best:continue
                        best=score;usable=np.flatnonzero(W[:,j]*s>0);p=int(usable[0]);u0=int(pi[p]);v0=int(ni[p]);card=dict(id=id0,f=f,cut=c,sg=s,score=score,raw=float(sc[j]),pairs=len(pairs),distance=float(ds[p]),nearest_median=float(np.median(ds)),roots=[int(ids[u0]),int(ids[v0])],issued_after_pairs=n)
                if card is None:continue
                s=side(z[ix],card);card['old_side_n']=[int((~s).sum()),int(s.sum())];card['old_side_y']=[float(Y[ix[~s]].mean()),float(Y[ix[s]].mean())];cards[group]=card
        self.cards=cards
    def pack(self):
        return dict(view=self.view,lam=self.lam,pm=self.pm,cards=self.cards,evidence=self.evidence,pools=self.pools,generations=self.generations)
    @classmethod
    def restore(cls,o):
        m=cls.__new__(cls);m.__dict__.update(o);return m
    def predict(self,h,c,g,b,allow,pooled=False):
        z=h if self.view=='h' else c;v=b.copy()
        for goal in GOALS:
            mask=g==goal
            for a in ACTIONS:
                n,s=self.pools[key(goal,a)];eta=s/(self.lam+n);v[mask,a]+=eta
                if pooled:continue
                rule=self.cards.get(key(goal,a));ev=None if rule is None else self.evidence.get(rule['id'])
                if ev is None or min(ev['n'])==0:continue
                sidebits=side(z[mask],rule);shift=[(sx+self.lam*eta)/(q+self.lam)-eta for q,sx in zip(ev['n'],ev['s'])]
                v[mask,a]+=np.asarray(shift)[sidebits.astype(int)]
        v=v.clip(-1,1);return v,pick(v,allow)
    def confirm(self,data,base,sel,ac,y,duos):
        h,c,g=data['h'],data['c'],data['g'];z=h if self.view=='h' else c;res=y-base[sel,ac]
        for goal in GOALS:
            for a in ACTIONS:
                take=(g[sel]==goal)&(ac==a);k=key(goal,a);pool=self.pools[k];pool[0]+=int(take.sum());pool[1]+=float(res[take].sum())
                card=self.cards.get(k)
                if card is None:continue
                ev=self.evidence.setdefault(card['id'],empty());ss=side(z[sel[take]],card)
                for s0 in (0,1):
                    m=ss==s0;ev['n'][s0]+=int(m.sum());ev['s'][s0]+=float(res[take][m].sum())
        for p,n in duos:
            a=int(ac[p]);goal=int(g[sel[p]]);assert a==ac[n] and goal==g[sel[n]]
            card=self.cards[key(goal,a)];ev=self.evidence[card['id']];d=int(y[p]-y[n]);ev['pos' if d>0 else 'neg' if d<0 else 'tie']+=1
        self.rows.append({**{nm:data[nm][sel].copy() for nm in ('x','c','h','g','id')},'a':ac.copy(),'y':y.copy()})
def paired(md,data,sel,ac,first=()):
    z=data[md.view];X=data['x'][sel];g=data['g'][sel];out=[(int(u),int(v)) for u,v in first];used={i for uv in out for i in uv}
    for goal in GOALS:
        for a in ACTIONS:
            r=md.cards.get(key(goal,a))
            if r is None:continue
            idx=np.array([i for i in np.flatnonzero((g==goal)&(ac==a)) if i not in used],dtype=int);s=side(z[sel[idx]],r);out.extend((p,n) for p,n,_ in matches(X,idx[s],idx[~s]))
    return np.array(out,int).reshape(-1,2)
def purchases(mode,md,data,allow,lot,tie,q):
    n=len(allow);q=min(q,n);ordering=np.argsort(lot,kind='stable');rand=np.where(allow,tie,-1).argmax(1);common=q if mode=='uniform' else (q+1)//2
    rows=ordering[:common].tolist();aa=rand[rows].tolist();why=[0]*len(rows);used=set(rows);design=[];rank=[];X=data['x'];g=data['g'];z=data[md.view]
    if q>common:
        for goal in GOALS:
            for a in ACTIONS:
                r=md.cards.get(key(goal,a))
                if r is None:continue
                avail=np.array([i for i in np.flatnonzero((g==goal)&allow[:,a]) if i not in used],int);s=side(z[avail],r);ev=md.evidence.get(r['id'],empty());cnt=ev['pos']+ev['neg']+ev['tie'];importance=(r['score']/np.sqrt(r['pairs'])+abs(r['old_side_y'][1]-r['old_side_y'][0]))/np.sqrt(1+cnt)
                for p in avail[s]:
                    neg=avail[~s]
                    if not len(neg):continue
                    dd=((X[neg]-X[p])**2).sum(1);rank.extend((float(importance/(1+delta)),float(tie[p,a]+tie[v,a]),int(p),int(v),a) for v,delta in zip(neg,dd))
        for w,t,p,n0,a in sorted(rank,reverse=True):
            if len(rows)+2>q:break
            if p in used or n0 in used:continue
            design.append([len(rows),len(rows)+1]);rows.extend([p,n0]);aa.extend([a,a]);why.extend([1,1]);used.update((p,n0))
        for j in ordering:
            if len(rows)>=q:break
            if j not in used:rows.append(int(j));aa.append(int(rand[j]));why.append(2);used.add(int(j))
    return np.array(rows,int),np.array(aa,int),np.array(why,int),np.array(design,int).reshape(-1,2)
def validation(md,data,allow):
    i,a=np.where(allow);ij=paired(md,data,i,a)
    return np.stack((i[ij[:,0]],i[ij[:,1]],a[ij[:,0]]),1)
