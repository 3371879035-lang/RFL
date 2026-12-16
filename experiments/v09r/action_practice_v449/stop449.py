"""Learn the value of buying another *actual* whole test, using disjoint-root downstream policies."""
from net449 import *
def inputs(H,w,a,b,j,dd,proc):
    d=np.array(dd,'f8');u=H.mu[:,a];pm=w@H.dv[:,a,:];mu=float(w@u);wh=-(w*np.log(w.clip(1e-20))).sum()/np.log(M);s=int(d.sum())
    stop=(1-b/BUD)*mu*int(s>0);vals=[]
    for k in range(1,5):
        p=H.powers[k][:,a];pp=p[:,(np.arange(4*k+1)-2*k+s)>0].sum(-1);vals.append((1-(b+k*H.c[a])/BUD)*float(w@(u*pp))-stop)
    return np.r_[b/BUD,j/4,s/4,float(d[-1])/2,np.mean(d>0),np.mean(d==0),np.mean(d<0),wh,mu,np.sqrt(w@((u-mu)**2)),pm,vals,digit(a)[0]/3,digit(a)[1]/3,np.asarray(proc)[[0,1,2]]/14,np.asarray(proc)[3:].reshape(4,9).mean(0)/4].astype('f4')
def ridge(X,y,rt):
    _,ix,n=np.unique(rt,return_inverse=True,return_counts=True);w=1./n[ix];m=np.average(X,0,weights=w);sd=np.sqrt(np.average((X-m)**2,0,weights=w)+.05**2);f=np.c_[np.ones(len(X)),(X-m)/sd]
    pen=np.full(f.shape[1],35.);pen[0]=1.;v=np.linalg.solve((f.T*w)@f+np.diag(pen),f.T@(w*y));return [m.tolist(),sd.tolist(),v.tolist()]
def pred(model,x):
    m,sd,v=map(np.asarray,model);return v[0]+((x-m)/sd)@v[1:]
def rootmean(rt,y):
    _,ix,n=np.unique(rt,return_inverse=True,return_counts=True);return float(np.average(y,weights=1./n[ix]))
def fit():
    o=ROOT/'stop_head';o.mkdir();t0=time.time();wr(o/'start.json',dict(utc=t0,files={k:dig(ROOT/k) for k in ('PRACTICE_VALUE.md','active/done.json','stop449.py')}));d=read('active',('rt','F','nom','cs','cf_d','cf_c','cf_x','Y'));z=d['nom'][:,0]!=d['F'];n=np.flatnonzero(z);rt=d['rt'][n];nom=d['nom'][n,0];y=d['Y'].mean(1)[n,nom];X=d['cf_x'][n];cost=d['cs'][n,0,None]+np.cumsum(d['cf_c'][n],1);T=(np.cumsum(d['cf_d'][n],1)>0)*(1-cost/BUD)*y[:,None];train=np.array([hh('outerstop449:'+str(int(u)))%4!=0 for u in rt]);freq=[rootmean(rt[train],T[train,j]) for j in range(4)];fixed=int(np.argmax(freq)+1);fold=np.array([hh('stopping449:'+str(int(u)))%3 for u in rt]);models=[];activity=[]
    for f in range(3):
        policy={};counts=[]
        for j in (3,2,1):
            g=train&(fold==(f+3-j)%3);ii=np.flatnonzero(g);later=np.full(len(ii),j+1)
            for h in range(j+1,4):
                want=(later==h)&(pred(policy[str(h)],X[ii,h-1])>0);later[want]=h+1
            value=T[ii,later-1]-T[ii,j-1];policy[str(j)]=ridge(X[ii,j-1],value,rt[ii])
            counts.append(dict(stage=j,roots=len(set(rt[ii])),cases=len(ii),nonzero_targets=int(np.sum(value!=0)),mean_advantage=rootmean(rt[ii],value)))
        models.append(policy);activity.append(counts)
    held=np.flatnonzero(~train);hl=np.ones(len(held),int)
    for j in (1,2,3):
        adv=np.mean([pred(m[str(j)],X[held,j-1]) for m in models],0);hl[(hl==j)&(adv>0)]=j+1
    dif=T[held,hl-1]-T[held,fixed-1];distinct=int((hl!=fixed).sum());gain=rootmean(rt[held],dif);gate=dict(fit_roots=len(set(rt[train])),held_roots=len(set(rt[held])),held_cases=len(held),different_lengths=distinct,whole_area_advantage_x1000=1000*gain,average_steps= rootmean(rt[held],cost[held,hl-1]-cost[held,fixed-1]),adopted=bool(distinct>0 and gain>0))
    out=dict(utc=time.time(),selection=gate,seconds=time.time()-t0,roots=len(set(rt)),n=len(rt),fixed=fixed,fixed_values=freq,models=models,folds=activity);wr(o/'lock.json',out);print(enc({k:v for k,v in out.items() if k!='models'}))
class StopHead:
    def __init__(self):self.lock=rd(ROOT/'stop_head'/'lock.json')
    def gain(self,j,x):return float(np.mean([pred(m[str(j)],x) for m in self.lock['models']]))
if __name__=='__main__':fit()
