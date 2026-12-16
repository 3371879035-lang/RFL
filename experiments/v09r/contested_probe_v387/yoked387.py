"""Same actual decisions, states and signed terminal feedback. Only the assignment/availability of process facts varies."""
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from learner387 import Learner,cat,pick
class ScoreLearner(Learner):
    fields=('center','radius','centers','active','anchor_ids','anchor_y','W','gxx','gxy','gw')
    def refresh(self,birth):
        assert self.hist[3].shape[1]==0
        X=self.hist[0];fresh=cat(self.rows) if self.rows else None;D=self.dim
        if birth:
            self.centers=np.zeros((4,12,X.shape[1]));self.active=np.zeros((4,12),bool);self.anchor_ids=np.full((4,12),-1,np.int64);self.anchor_y=np.zeros((4,12),int)
            for a in range(4):
                self.choose_anchors(self.hist,a,0)
                if fresh is not None:self.choose_anchors(fresh[:6],a,6)
        self.W=np.zeros((4,2,D));lam=self.cfg['lam']
        if fresh is not None:
            x,actions,y,m,_,_,b=fresh;assert m.shape[1]==0
            for a in range(4):
                loc=actions==a
                for j,scale in enumerate((1.,.25)):
                    f=self.enc(x[loc],a,scale);S=cho_factor(lam*np.eye(D)+f.T@f,check_finite=False);self.W[a,j]=cho_solve(S,np.eye(D),check_finite=False)@(f.T@(y[loc]-b[loc,j]))
        self.gw=cho_solve(cho_factor(self.gxx,check_finite=False),self.gxy,check_finite=False)
    def predict(self,x,base,allow,draw=None):
        mu=np.stack([np.stack([base[:,a,h]+self.enc(x,a,fac)@self.W[a,h] for a in range(4)],1) for h,fac in enumerate((1.,.25))],1).clip(-1,1)
        g=np.clip(.5+self.psi(x)@self.gw,0,1);v=(1-g[:,None])*mu[:,0]+g[:,None]*mu[:,1]
        return dict(mu=mu,gate=g,v=v,choice=pick(v,allow))
def exchange(aa,yy,mm,ids):
    a,b=np.where(aa>=0);measured=mm[a,b];act=aa[a,b];val=yy[a,b];roots=ids[a];perm=np.arange(len(a))
    for u in range(4):
        for v in (-1,0,1):
            row=np.flatnonzero((act==u)&(val==v));ix=row[np.argsort(roots[row],kind='stable')]
            if len(ix)>1:perm[ix]=np.roll(ix,1)
    m=mm.copy();m[a,b]=measured[perm];assert np.array_equal(act[perm],act) and np.array_equal(val[perm],val)
    return m,a,b,perm
def rebuild(source,origin,cfg,pack,fin):
    tag=origin+'_';raw=pack(source/'initial_memory.npz');h=tuple(raw[tag+k] for k in ('X','A','Y','M','root','res'));del raw;yonly=h[:3]+(h[3][:,:0],)+h[4:]
    ali=Learner(h,cfg);sh=Learner(h,cfg);sc=ScoreLearner(yonly,cfg);cnt=dict(queries=0,tickets=0,steps=0,nontrivial_permutation=0,changed_vector=0,changed_current_marker=0);log=[];r=tag+'inquire_'
    for j in range(fin):
        d=source/f'{j:03}_practice'
        with np.load(d/'predictions_before_outcomes.npz') as p,np.load(d/'terminal.npz') as z,np.load(d/'before.npz') as b:
            X=p[tag+'features'];base=p[tag+'base_heads'];al=p[tag+'allow'];at=p[tag+'elig'];sel=p[r+'sel'];aa=p[r+'aa'];yy=z[r+'y'];mm=z[r+'M'];ids=b['root'][at];root=ids[sel];m2,li,si,perm=exchange(aa,yy,mm,root);marks=sh.marker[aa[li,si]];row=np.arange(len(li));old=mm[li,si];mock=m2[li,si];selmark=int((old[row,marks]!=mock[row,marks]).sum())
            cnt['queries']+=len(sel);cnt['tickets']+=len(li);cnt['steps']+=int(z[r+'steps'].sum());cnt['nontrivial_permutation']+=int((row!=perm).sum());cnt['changed_vector']+=int((old!=mock).any(1).sum());cnt['changed_current_marker']+=selmark
            rr={}
            for nm,md,obs in [('aligned',ali,mm),('mispaired',sh,m2),('score_only',sc,mm[:,:,:0])]:
                pred=md.predict(X,base,al)
                if nm=='aligned':assert np.allclose(pred['mu'],p[r+'mu']) and np.allclose(pred['gate'],p[r+'gate'])
                if nm=='score_only':assert np.allclose(pred['mu'][:,0],p[r+'mu'][:,0])
                dp,dt=md.record(X,base,pred,sel,aa,yy,obs,ids);loss=((1-pred['gate'][sel])*dp[:,0]+pred['gate'][sel]*dp[:,1]-dt)**2
                rr[nm]=float(loss.sum());md.refresh((j+1)%cfg['epoch']==0)
            log.append(dict(wave=j,paired=len(sel),moved=int((row!=perm).sum()),changed_current_marker=selmark,mse_sum=rr,marker_aligned=ali.marker.tolist(),marker_null=sh.marker.tolist()))
    ref=pack(source/'frozen387.npz')
    for key,v in ali.pack().items():assert np.allclose(ref[r+key],v,atol=1e-9,rtol=1e-10)
    return dict(aligned=ali,score_only=sc,mispaired=sh),cnt,log
