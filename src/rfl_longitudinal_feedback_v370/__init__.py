"""Equal-dimensional factual outcome models, different attribution of neutral experience."""
import numpy as np
from scipy.special import softmax,logsumexp,expit,xlogy
from scipy.optimize import minimize
s2=np.sqrt(2.);s3=np.sqrt(1.5)
contr=np.array([[1/np.sqrt(6),-1/s2],[-2/np.sqrt(6),0.],[1/np.sqrt(6),1/s2]])
def initial():return 0,np.zeros((33,2))
def offsets(l):
    return np.logaddexp(l[:,0],l[:,2])-l[:,1],l[:,2]-l[:,0]
def pred(f,l,head):
    kind,w=head
    if kind==0:return softmax(l,axis=1)
    z=f@w
    if kind==1:return softmax(l+z@contr.T,axis=1)
    o,d=offsets(l);r=expit(o+s3*z[:,0]);q=expit(d+s2*z[:,1])
    return np.column_stack((r*(1-q),1-r,r*q))
def objective(kind,f,l,y,wt,lam):
    ix=np.arange(len(y));h=f.shape[1];o,d=offsets(l);event=(y!=1).astype(float);sign=(y==2).astype(float)
    def fun(w):
        a=w.reshape(h,2);z=f@a
        if kind==1:
            logits=l+z@contr.T;nrm=logsumexp(logits,axis=1);p=np.exp(logits-nrm[:,None]);p[ix,y]-=1
            loss=wt@(nrm-logits[ix,y]);grad=f.T@((p@contr)*wt[:,None])
        else:
            zo=o+s3*z[:,0];zd=d+s2*z[:,1]
            loss=wt@(np.logaddexp(0.,zo)-event*zo+event*(np.logaddexp(0.,zd)-sign*zd))
            grad=f.T@(np.column_stack((s3*(expit(zo)-event),s2*event*(expit(zd)-sign)))*wt[:,None])
        return loss+.5*lam*(w@w),grad.ravel()+lam*w
    return fun
def learn(kind,f,l,y,wt,start,lam=2):
    f=np.asarray(f,float);fn=objective(kind,f,l,y,wt,lam)
    fit=minimize(fn,start.ravel(),jac=True,method='L-BFGS-B',options=dict(ftol=2e-15,gtol=3e-7,maxiter=260,maxls=40))
    g=float(abs(fit.jac).max());return (kind,fit.x.reshape(f.shape[1],2)),dict(maxgrad=g,iterations=int(fit.nit),converged=bool(fit.success),loss=float(fit.fun))
def entropy(p):return -np.sum(xlogy(p,p),axis=-1)
def info(p):
    # p: candidate contexts x executable opinions x signed outcomes
    q=p.mean(1);joint=np.maximum(0.,entropy(q)-entropy(p).mean(1));r=p[:,:,0]+p[:,:,2];rb=q[:,0]+q[:,2]
    def h(x):return -(xlogy(x,x)+xlogy(1-x,1-x))
    occ=np.maximum(0.,h(rb)-h(r).mean(1));return joint,occ,np.maximum(0.,joint-occ)
def ask(p,method,coin):
    n=len(p);joint,occ,direct=info(p);v=joint if method=='joint_info' else direct
    q=np.full(n,1/n)
    if method!='uniform' and v.sum()>1.e-13:q=.5*(q+v/v.sum())
    c=np.cumsum(q);c[-1]=1.;j=int(np.searchsorted(c,coin,'right'))
    return j,float(q[j]),float(joint[j]),float(direct[j])
def encode(h):return np.vstack([h[0]*np.ones((1,2)),h[1]])
def decode(m):return int(m[0,0]),m[1:]
