"""A factual trial fits an executable update; a separate trial decides whether to keep it."""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

V=np.array([-1.,0.,1.])
def action(P,W):
    return P['orig']^(P['ok']&((P['l']@V+P['h']@(W@V))>0))
def fit(h,l,W,orig,u,weight,ridge):
    h=np.asarray(h,float);base=l+h@W;y=(1-2*orig.astype(int))*u+1;ix=np.arange(len(u))
    def obj(d):
        z=base+h@d.reshape(W.shape);logz=logsumexp(z,axis=1)
        p=np.exp(z-logz[:,None]);p[ix,y]-=1
        return weight@(logz-z[ix,y])+.5*ridge*(d@d),(h.T@(p*weight[:,None])).ravel()+ridge*d
    opt=minimize(obj,np.zeros(W.size),jac=True,method='L-BFGS-B',options=dict(maxiter=100,ftol=1e-13,gtol=1e-7))
    g=float(abs(opt.jac).max())
    if g>2e-5:raise ArithmeticError((opt.message,g))
    return W+opt.x.reshape(W.shape),dict(iterations=int(opt.nit),maxgrad=g,move=float(np.linalg.norm(opt.x)),loss=float(opt.fun))
def misbind(orig,goal,u):
    a=u.copy()
    for o in np.unique(orig):
        for g in np.unique(goal):
            ix=np.flatnonzero((orig==o)&(goal==g));a[ix]=u[np.roll(ix,1)]
    return a
def catalog(M,I,j,u,p,size):
    acts=M[j].astype(int);v=(acts-acts[:,[I]]).T@(u/p)
    top=np.flatnonzero(np.isclose(v,v.max(),rtol=0,atol=1e-10))
    return I if I in top else int(top[np.argmin(size[top])])
def checks(seq,ticket,delta,ncaps,scaps):
    u=np.array([ticket[j][0] for j in seq],int);cost=np.array([ticket[j][1]+ticket[j][2]-1 for j in seq],int)
    v=np.array([delta[j] for j in seq],int)*u;c=np.r_[0,np.cumsum(cost)];s=np.r_[0,np.cumsum(v)]
    def snap(n,spent):
        z=v[:n];return dict(n=int(n),cost=int(spent),relevant=int(np.count_nonzero([delta[j] for j in seq[:n]])),
            positive=int((z>0).sum()),negative=int((z<0).sum()),gain=int(s[n]),take=int(s[n]>0),
            flips=int(np.count_nonzero((s[1:n+1]>0)!=(s[:n]>0))))
    out={}
    for cap,n in ncaps.items():
        n=min(n,len(seq));out['n'+str(cap)]=snap(n,c[n])
    for cap in scaps:
        n=int(np.searchsorted(c,cap,side='right')-1);out['s'+str(cap)]=snap(n,min(cap,c[-1]))
    return out
